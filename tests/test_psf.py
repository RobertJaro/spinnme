"""Spatial PSF: kernel sub-samples around each pixel, summed after synthesis."""
import numpy as np
import pytest
import torch
from astropy.io import fits

from _training_helpers import _module, _physical_batch
from loader_helpers import frame_batch
from spinnme import load, run
from spinnme.configuration import resolve_config
from spinnme.data.dataset import SphericalDataset
from spinnme.data.geometry import load_map_data
from spinnme.forward.psf import (apply_psf, expand_psf_batch, jitter_psf_samples, load_psf_kernel, psf_pixels,
                                 psf_samples)
from spinnme.instruments.hmi.wavelengths import hmi_wavelength_config
from spinnme.synthetic.generate import generate_circular
from test_observer_geometry import _map


def test_kernel_sources_are_normalized_and_validated(tmp_path):
    gaussian = load_psf_kernel({'fwhm': 2.0, 'size': 5})
    assert gaussian.shape == (5, 5)
    assert gaussian.sum() == pytest.approx(1)
    assert gaussian[2, 2] == gaussian.max()
    np.testing.assert_allclose(gaussian[2, 3] / gaussian[2, 2], 2 ** -1.0, rtol=1e-6)  # half maximum at fwhm / 2
    assert load_psf_kernel({'fwhm': 2.0}).shape[0] % 2 == 1

    stored = np.arange(49, dtype=np.float32).reshape(7, 7)
    np.save(tmp_path / 'psf.npy', stored)
    np.savez(tmp_path / 'psf.npz', PSF=stored)
    fits.writeto(tmp_path / 'psf.fits', stored)
    expected = stored[2:-2, 1:-1] / stored[2:-2, 1:-1].sum()
    for name in ('psf.npy', 'psf.npz', 'psf.fits'):
        kernel = load_psf_kernel({'file': str(tmp_path / name), 'crop': [2, -2, 1, -1]})
        np.testing.assert_allclose(kernel, expected, rtol=1e-6)

    for invalid in ({'fwhm': 2.0, 'size': 4}, {'fwhm': -1}, {'size': 3}, {'file': 'psf.txt'},
                    {'file': str(tmp_path / 'psf.npy'), 'crop': [0, 6, 0, 7]}, [[1., -1., 1.]], 'psf.fits'):
        with pytest.raises(ValueError):
            load_psf_kernel(invalid)


def test_bundled_instrument_kernels_are_centred_and_cropped():
    from spinnme.instruments.hmi.psf import hmi_psf
    for name, full in (('hinode', 61), ('hmi', 65)):
        assert load_psf_kernel({'instrument': name}).shape == (full, full)
        kernel = load_psf_kernel({'instrument': name, 'size': 5})
        assert kernel.shape == (5, 5)
        assert kernel.sum() == pytest.approx(1)
        assert kernel[2, 2] == kernel.max()
    np.testing.assert_allclose(load_psf_kernel({'instrument': 'hmi', 'size': 7}),
                               load_psf_kernel(np.clip(hmi_psf(size=7, grid=512), 0, None)), atol=2e-4)
    for invalid in ({'instrument': 'phi'}, {'instrument': 'hmi', 'size': 4}, {'instrument': 'hmi', 'size': 67},
                    {'instrument': 'hmi', 'crop': [1, -1, 1, -1]}):
        with pytest.raises(ValueError):
            load_psf_kernel(invalid)


def test_samples_mirror_the_kernel_and_start_at_the_centre():
    kernel = np.zeros((3, 3), dtype=np.float32)
    kernel[0, 2] = 0.75  # light from one row below and one column right of the source
    offsets, weights = psf_samples(kernel)
    np.testing.assert_array_equal(offsets, [[0, 0], [1, -1]])
    np.testing.assert_array_equal(weights, [0, 0.75])


def test_jittered_samples_interpolate_the_kernel_within_each_cell():
    row, column = np.indices((5, 5))
    kernel = (1 + row + 2 * column).astype(np.float32)  # bilinear interpolation is exact on a ramp
    cells, cell_weights = psf_samples(kernel)

    class Still:
        @staticmethod
        def uniform(low, high, shape):
            return np.zeros(shape)

    offsets, weights = jitter_psf_samples(kernel, cells, 3, Still())
    np.testing.assert_array_equal(offsets, np.broadcast_to(cells, (3, 25, 2)))
    np.testing.assert_allclose(weights, np.broadcast_to(cell_weights, (3, 25)))

    offsets, weights = jitter_psf_samples(kernel, cells, 4, np.random.default_rng(0))
    assert offsets.shape == (4, 25, 2) and np.abs(offsets - cells).max() <= 0.5 and np.ptp(offsets - cells) > 0.9
    position = np.clip(2 - offsets, 0, 4)  # edge value beyond the kernel
    np.testing.assert_allclose(weights, 1 + position[..., 0] + 2 * position[..., 1], rtol=1e-5)
    pixels, flat = psf_pixels(np.arange(4), offsets)
    np.testing.assert_array_equal(pixels, np.repeat(np.arange(4), 25))
    np.testing.assert_array_equal(flat.reshape(4, 25, 2), offsets)

    # A flat 3 x 3 kernel averages dy**2 over [-1.5, 1.5] (3/4) instead of the three pixel centres (2/3).
    flat_kernel = np.ones((3, 3), dtype=np.float32)
    offsets, weights = jitter_psf_samples(flat_kernel, psf_samples(flat_kernel)[0], 20000, np.random.default_rng(1))
    estimate = (weights * offsets[..., 0] ** 2).sum(1) / weights.sum(1)
    assert estimate.mean() == pytest.approx(0.75, abs=5e-3)


def test_dataset_jitter_moves_sub_samples_but_not_the_pixel(tmp_path):
    map_data = load_map_data(_map())
    kernel = np.array([[0, 1, 0], [2, 4, 3], [0, 5, 0]], dtype=np.float32)

    def dataset(name, psf):
        return SphericalDataset(
            stokes=np.ones((7, 7, 4, 6), dtype=np.float32), map_data=dict(map_data),
            wavelength_config=hmi_wavelength_config(), ds_id=name, instrument_id='HMI', seconds_per_dt=3600.,
            Rs_per_ds=2., ref_time=map_data['time'], stokes_normalization=1., work_directory=str(tmp_path),
            raster=True, psf=psf)

    fwhm = {'fwhm': 2.0, 'size': 3}
    fixed = frame_batch(dataset('fixed', fwhm))
    frame = dataset('jitter', {**fwhm, 'jitter': True})
    assert frame.observation['psf'] == dataset('off', {**fwhm, 'jitter': False}).observation['psf']
    first, second = frame_batch(frame), frame_batch(frame)
    interior = 3 * 7 + 3
    for key in ('coords', 'rtp_to_img_transform'):
        torch.testing.assert_close(first[key], fixed[key], equal_nan=True)
    assert first['psf_coords'].shape == fixed['psf_coords'].shape
    assert not torch.allclose(first['psf_coords'][interior], fixed['psf_coords'][interior])
    assert not torch.allclose(first['psf_coords'][interior], second['psf_coords'][interior])
    assert not torch.allclose(first['psf_weights'][interior], second['psf_weights'][interior])
    # Sub-samples stay within half a pixel of their cell: closer to it than to the next pixel.
    step = (fixed['psf_coords'][interior, 1:, :3] - fixed['coords'][interior, :3]).norm(dim=-1).min()
    assert (first['psf_coords'][interior, :, :3] - fixed['psf_coords'][interior, :, :3]).norm(dim=-1).max() < 0.8 * step
    valid = torch.isfinite(first['coords']).all(-1)
    torch.testing.assert_close(first['psf_weights'][valid].sum(-1), torch.ones(int(valid.sum())))
    with pytest.raises(ValueError):
        dataset('invalid', {**fwhm, 'jitter': 1})


def test_dataset_sub_samples_are_the_neighbouring_pixel_geometry(tmp_path):
    solar_map = _map()
    map_data = load_map_data(solar_map)
    stokes = np.ones((7, 7, 4, 6), dtype=np.float32)
    kernel = np.array([[0, 1, 0], [2, 4, 3], [0, 5, 0]], dtype=np.float32)

    def dataset(name, **options):
        return SphericalDataset(
            stokes=stokes.copy(), map_data=dict(map_data), wavelength_config=hmi_wavelength_config(),
            ds_id=name, instrument_id='HMI', seconds_per_dt=3600., Rs_per_ds=2.,
            ref_time=map_data['time'], stokes_normalization=1., work_directory=str(tmp_path),
            raster=True, **options)

    plain = frame_batch(dataset('plain'))
    frame = dataset('psf', psf=kernel.tolist())
    assert frame.observation['psf'] == (kernel / kernel.sum()).tolist()
    batch = frame_batch(frame)
    offsets, weights = psf_samples(frame.psf_kernel)
    assert batch['psf_coords'].shape == (49, 5, 4)
    assert batch['psf_weights'].shape == (49, 5)
    for key in ('coords', 'rtp_to_img_transform', 'stokes'):
        torch.testing.assert_close(batch[key], plain[key], equal_nan=True)

    valid = torch.isfinite(plain['coords']).all(-1).numpy()
    row, column = np.divmod(np.arange(49), 7)
    checked = dropped = 0
    for pixel in np.flatnonzero(valid):
        for k, (dy, dx) in enumerate(offsets.astype(int)):
            y, x = row[pixel] + dy, column[pixel] + dx
            neighbour = y * 7 + x
            on_disk = 0 <= y < 7 and 0 <= x < 7 and valid[neighbour]
            if on_disk:
                for key in ('coords', 'cartesian_to_spherical_transform', 'rtp_to_img_transform'):
                    torch.testing.assert_close(batch['psf_' + key][pixel, k], plain[key][neighbour], atol=1e-6, rtol=0)
                # The observer's line-of-sight velocity follows the sub-sample ray.
                torch.testing.assert_close(batch['psf_v_obs_los'][pixel, k], plain['v_obs_los'][neighbour], atol=1e-3, rtol=0)
                checked += 1
            elif 0 <= y < 7 and 0 <= x < 7:
                # Off-disk samples carry no weight and fall back to the centre geometry.
                assert batch['psf_weights'][pixel, k] == 0
                torch.testing.assert_close(batch['psf_coords'][pixel, k], plain['coords'][pixel])
                dropped += 1
    assert checked > 20 and dropped > 0
    torch.testing.assert_close(batch['psf_weights'][valid].sum(-1), torch.ones(int(valid.sum())))
    interior = 3 * 7 + 3
    torch.testing.assert_close(batch['psf_weights'][interior], torch.from_numpy(weights))
    assert torch.isnan(batch['psf_coords'][~valid]).all()


def _with_psf(batch, count, weights=None):
    """Attach K sub-samples per pixel; by default all equal to the pixel itself."""
    inputs = dict(batch)
    for key in ('coords', 'cartesian_to_spherical_transform', 'rtp_to_img_transform', 'v_obs_los'):
        inputs['psf_' + key] = inputs[key][:, None].repeat(1, count, *([1] * (inputs[key].ndim - 1)))
    pixels = len(inputs['coords'])
    inputs['psf_weights'] = torch.full((pixels, count), 1 / count) if weights is None else weights
    return inputs


def test_training_and_validation_sum_profiles_over_the_kernel():
    torch.manual_seed(0)
    module = _module()
    batch = _physical_batch()
    plain = module.training_step(batch, 0)
    # Identical sub-samples leave the objective unchanged.
    uniform = module.training_step({'HMI': _with_psf(batch['HMI'], 3)}, 0)
    torch.testing.assert_close(uniform['loss'], plain['loss'], rtol=1e-5, atol=1e-8)

    # The reduction is the weighted sum of the individually synthesized profiles.
    inputs = _with_psf(batch['HMI'], 2, weights=torch.tensor([[0.25, 0.75]]).repeat(16, 1))
    inputs['psf_coords'][:, 1, 3] = 1 - inputs['coords'][:, 3]  # the other of two model epochs
    expanded, count = expand_psf_batch(inputs)
    assert count == 2 and expanded['coords'].shape == (32, 4) and expanded['wavelength_grid'].shape[0] == 32
    stokes = torch.arange(32 * 4 * 6, dtype=torch.float32).reshape(32, 4, 6)
    torch.testing.assert_close(apply_psf(stokes, inputs['psf_weights']), 0.25 * stokes[0::2] + 0.75 * stokes[1::2])

    validation = {**inputs, 'instrument_id': 'HMI', 'lin_idx': torch.tensor([0])}
    reference = {**batch['HMI'], 'instrument_id': 'HMI', 'lin_idx': torch.tensor([0])}
    swapped = {**reference, 'coords': inputs['psf_coords'][:, 1]}
    with torch.no_grad():
        mixed = module.validation_step(validation, 0)
        first = module.validation_step(reference, 0)
        second = module.validation_step(swapped, 0)
    assert mixed['stokes_pred'].shape == first['stokes_pred'].shape == (16, 4, 6)
    # Parameter maps stay at the pixel centre; only the profiles are mixed.
    torch.testing.assert_close(mixed['b_field'], first['b_field'])
    assert mixed['mu'].shape == (16, 1)
    assert not torch.allclose(first['b_field'], second['b_field'])


@pytest.mark.integration
def test_psf_run_trains_and_evaluates_convolved_profiles(tmp_path):
    data = tmp_path / 'data'
    generate_circular(data, shape=(4, 4), n_time_steps=1)
    config = resolve_config('synthetic/circular', input_path=str(data / 'circular_000.fits'),
                            output=str(tmp_path / 'run'))
    config['data'].update(batch_size=16)
    psf = {'fwhm': 1.5, 'size': 3}
    # Jitter resamples the training offsets; validation and export keep the pixel-centre kernel.
    for dataset in config['data']['train_configs']:
        dataset['psf'] = {**psf, 'jitter': True}
    validations = config['data']['valid_config']
    for dataset in validations if isinstance(validations, list) else [validations]:
        dataset['psf'] = {**psf, 'jitter': True}
    config['model'].update(dim=8, n_layers=2)
    config['training'].update(max_steps=1, accelerator='cpu', devices=1,
                              plot_validation=False, enable_model_summary=False, enable_progress_bar=False)
    _, _, trainer = run(config, reload=True)
    assert trainer.global_step == 1
    assert not trainer.datamodule.valid_dataset.psf_jitter
    with load(tmp_path / 'run' / 'inversion.pme', device='cpu') as snapshot:
        row = snapshot.observations[0]
        np.testing.assert_allclose(row['psf'], load_psf_kernel(psf), rtol=1e-6)
        convolved = snapshot.evaluate(row['id'], parameters=['I', 'B'])
        # Without the stored kernel the same grid yields the unconvolved model profiles.
        snapshot.observations[0].pop('psf')
        intrinsic = snapshot.evaluate(row['id'], parameters=['I', 'B'])
    mask = convolved.mask
    assert mask.any() and np.isfinite(convolved.arrays['I'][mask]).all()
    np.testing.assert_allclose(convolved.arrays['B'][mask], intrinsic.arrays['B'][mask])
    assert not np.allclose(convolved.arrays['I'][mask], intrinsic.arrays['I'][mask])


def test_slit_raster_sub_samples_interpolate_between_slits():
    from astropy.wcs import WCS

    from spinnme.data.geometry import spherical_geometry_from_pixels

    wcs = WCS(naxis=2)
    wcs.wcs.ctype = ['HPLN-TAN', 'HPLT-TAN']
    wcs.wcs.cunit = ['arcsec', 'arcsec']
    columns = np.arange(5)
    # Slits step 0.3 arcsec west with a slight tilt; pixels are 0.32 arcsec along the slit.
    slits = np.stack([100 + 0.3 * columns, -50 + 0.01 * columns, np.full(5, 0.02), np.full(5, 0.32)])
    observers = {'obs_lon': np.full(5, 0.1), 'obs_lat': np.full(5, 0.05), 'pAng': np.zeros(5),
                 'observer_distance': np.full(5, 215.), 'observer_velocity': np.zeros((5, 3))}

    def geometry(index, offset=None):
        return spherical_geometry_from_pixels(index, (4, 5), wcs, 0., 0., 0., 215., np.zeros(3), 1., 0.,
                                              slit_pixel_world=slits, slit_geometry=observers, pixel_offset=offset)

    index = np.arange(20)
    row, column = np.divmod(index, 5)
    plain = geometry(index)
    for dy, dx in ((1, 0), (0, 1), (-1, -1)):
        inside = (row + dy >= 0) & (row + dy < 4) & (column + dx >= 0) & (column + dx < 5)
        shifted = geometry(index, np.tile([dy, dx], (20, 1)))
        np.testing.assert_allclose(shifted['coords'][inside], plain['coords'][index[inside] + dy * 5 + dx], atol=1e-12)
        assert np.isfinite(shifted['coords']).all()  # samples beyond the scan are extrapolated
        np.testing.assert_array_equal(shifted['pix'], plain['pix'])
