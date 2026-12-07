from datetime import datetime

import numpy as np
import pytest
import torch
from astropy.io import fits
from astropy.time import Time

from spinnme.data.dataset import _summarize_physics_coordinates
from spinnme.data.module import SphericalDataModule
from spinnme.instruments.hmi.dataset import HMISphericalDataset
from spinnme.instruments.hmi.detector import load_hmi_detector_coords
from spinnme.instruments.hmi.response import sample_hmi_spectral_response
from spinnme.data.segments import group_stokes_segments


def _create_segment_files(directory, acquisition, num_wl=6):
    for stokes_id in 'IQUV':
        for wavelength_index in range(num_wl):
            (directory / f'{acquisition}.{stokes_id}{wavelength_index}.fits').touch()

def test_physics_coordinate_summary_is_seam_safe():
    longitude = np.deg2rad(np.array([179.0, -179.0]))
    spherical = np.stack([
        np.ones(2),
        np.full(2, np.pi / 2),
        longitude,
    ], axis=-1)

    bounds = _summarize_physics_coordinates(spherical)

    assert abs(abs(np.rad2deg(bounds['longitude_center_rad'])) - 180) < 1e-10
    assert np.rad2deg(bounds['longitude_offset_rad']) == pytest.approx((-1.0, 1.0))

def test_iquv_files_are_grouped_by_acquisition(tmp_path):
    _create_segment_files(tmp_path, 'hmi.S_720s.20240507_120000_TAI.1')
    _create_segment_files(tmp_path, 'hmi.S_720s.20240507_121200_TAI.1')

    loader = SphericalDataModule.__new__(SphericalDataModule)
    files = group_stokes_segments(str(tmp_path))

    assert files.shape == (2, 4, 6)
    assert files[0, 0, 0].endswith('20240507_120000_TAI.1.I0.fits')
    assert files[1, 3, 5].endswith('20240507_121200_TAI.1.V5.fits')

def test_iquv_loader_rejects_a_missing_timestamp_segment(tmp_path):
    acquisition = 'hmi.S_720s.20240507_120000_TAI.1'
    _create_segment_files(tmp_path, acquisition)
    (tmp_path / f'{acquisition}.U3.fits').unlink()

    loader = SphericalDataModule.__new__(SphericalDataModule)
    with pytest.raises(ValueError, match=r"missing=.*\('U', 3\)"):
        group_stokes_segments(str(tmp_path))

def test_training_time_range_is_inclusive(monkeypatch):
    files = np.asarray([[[name]] for name in ('before', 'start', 'center', 'end', 'after')], dtype=object)
    observation_times = {
        'before': datetime(2024, 5, 5, 0),
        'start': datetime(2024, 5, 5, 12),
        'center': datetime(2024, 5, 7, 12),
        'end': datetime(2024, 5, 9, 12),
        'after': datetime(2024, 5, 10, 0),
    }
    monkeypatch.setattr(
        SphericalDataModule,
        '_observation_time_for_file_group',
        lambda file_group, ds_type, config=None: observation_times[np.asarray(file_group).reshape(-1)[0]],
    )

    selected = SphericalDataModule._filter_files_by_time_range(
        files,
        ['2024-05-05T12:00:00', '2024-05-09T12:00:00'],
        'hmi',
    )

    assert [group.reshape(-1)[0] for group in selected] == ['start', 'center', 'end']


def test_hmi_training_time_comes_from_fits_header(tmp_path):
    segment_path = tmp_path / 'sample.I0.fits'
    fits.PrimaryHDU(
        header=fits.Header({
            'T_REC': '2024.05.07_12:00:00.000_TAI',
            'T_OBS': '2024.05.07_12:00:00.000_TAI',
            'DATE-OBS': '2024-05-07T11:58:09.400',
            'HCAMID': 3,
        })
    ).writeto(segment_path)

    observation_time = SphericalDataModule._observation_time_for_file_group(
        np.asarray([[segment_path]], dtype=object), 'hmi'
    )

    assert observation_time == datetime(2024, 5, 7, 11, 59, 23)


def _write_hmi_wcs_segment(path, *, crpix1=1.5, date_obs='2024-05-07T11:58:09.400'):
    header = fits.Header({
        'TELESCOP': 'SDO/HMI',
        'INSTRUME': 'HMI_SIDE1',
        'CTYPE1': 'HPLN-TAN',
        'CTYPE2': 'HPLT-TAN',
        'CUNIT1': 'arcsec',
        'CUNIT2': 'arcsec',
        'CRPIX1': crpix1,
        'CRPIX2': 1.5,
        'CRVAL1': 0.0,
        'CRVAL2': 0.0,
        'CDELT1': 0.5,
        'CDELT2': 0.5,
        'DATE-OBS': date_obs,
        'T_OBS': Time(date_obs).tai.isot + '_TAI',
        'DSUN_OBS': 1.5e11,
        'RSUN_REF': 6.957e8,
        'HGLN_OBS': 0.0,
        'HGLT_OBS': 0.0,
        'CCD_X0': 100.0,
        'CCD_Y0': 200.0,
    })
    fits.PrimaryHDU(np.zeros((2, 2), dtype=np.float32), header=header).writeto(path)


def test_hmi_segment_alignment_rejects_date_obs_mismatch(tmp_path):
    reference_path = tmp_path / 'sample.I0.fits'
    segment_path = tmp_path / 'sample.Q0.fits'
    _write_hmi_wcs_segment(reference_path)
    _write_hmi_wcs_segment(segment_path, date_obs='2024-05-07T11:58:10.400')

    with pytest.raises(ValueError, match=r'Misaligned HMI segments.*T_OBS'):
        HMISphericalDataset._validate_segment_alignment([reference_path, segment_path])


@pytest.mark.parametrize(('available', 'requested', 'expected'), [
    (5, 2, [0, 4]),
    (7, 3, [0, 3, 6]),
    (4, 4, [0, 1, 2, 3]),
])
def test_n_samples_selects_exact_evenly_spaced_count(available, requested, expected):
    files = np.arange(available)
    selected = SphericalDataModule._select_evenly_spaced_samples(files, requested)
    np.testing.assert_array_equal(selected, expected)


def test_hmi_quality_check_rejects_nonzero_quality(tmp_path):
    paths = []
    for index, quality in enumerate((0, 0x20)):
        path = tmp_path / f'segment_{index}.fits'
        image = fits.ImageHDU(np.zeros((1, 1)))
        image.header['T_REC'] = '2024.05.07_12:00:00_TAI'
        image.header['QUALITY'] = quality
        fits.HDUList([fits.PrimaryHDU(), image]).writeto(path)
        paths.append(path)

    with pytest.raises(ValueError, match='nonzero-quality'):
        HMISphericalDataset._validate_quality(np.asarray(paths, dtype=object))


def test_hmi_cutout_uses_preserved_detector_origin():
    data = np.zeros((2, 3), dtype=np.float32)
    header = fits.Header({'CRPIX1': 1.0, 'CRPIX2': 1.0, 'CCD_X0': 1200.0, 'CCD_Y0': 800.0})
    hmi_map = type('MapStub', (), {'data': data, 'meta': header})()

    coords = load_hmi_detector_coords(hmi_map)

    np.testing.assert_allclose(coords[0, 0], [1200 / 4095, 800 / 4095])
    np.testing.assert_allclose(coords[-1, -1], [1202 / 4095, 801 / 4095])


def test_dataset_samples_spatial_response_for_current_pixels(tmp_path):
    offsets = np.broadcast_to(np.array([-0.01, 0.01], dtype=np.float32), (6, 2)).copy()
    weights = np.zeros((2, 2, 6, 2), dtype=np.float32)
    first_weight = np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32)
    weights[..., 0] = first_weight[..., None]
    weights[..., 1] = 1 - weights[..., 0]
    profile_path = tmp_path / 'spatial_response.npz'
    np.savez(
        profile_path,
        offsets=offsets,
        weights=weights,
        continuum_weights=np.zeros(weights.shape[:-1], dtype=np.float32),
    )

    sampled = sample_hmi_spectral_response(
        profile_path,
        torch.tensor([[0.0, 0.0], [0.5, 0.5], [1.0, 1.0]]),
    )

    assert sampled['spectral_offsets'].shape == (3, 6, 2)
    assert sampled['spectral_weights'].shape == (3, 6, 2)
    assert sampled['continuum_weights'].shape == (3, 6)
    torch.testing.assert_close(sampled['spectral_weights'][0, :, 0], torch.ones(6))
    torch.testing.assert_close(sampled['spectral_weights'][1], torch.full((6, 2), 0.5))
    torch.testing.assert_close(sampled['spectral_weights'][2, :, 1], torch.zeros(6))
    torch.testing.assert_close(
        sampled['spectral_weights'].sum(-1) + sampled['continuum_weights'],
        torch.ones(3, 6),
    )


def test_hmi_response_cache_reloads_replaced_calibration(tmp_path, monkeypatch):
    import os

    from spinnme.instruments.hmi import response as spherical
    profile = tmp_path/'response.npz'
    def write(values):
        np.savez(profile, offsets=np.tile([-.1, .1], (6, 1)).astype('f4'),
                 weights=np.tile(values, (6, 1)).astype('f4'),
                 continuum_weights=np.zeros(6, dtype='f4'))
    write([1, 0])
    original_stat = profile.stat()
    load = spherical.load_hmi_transmission_profile
    calls = []
    def counted(path):
        calls.append(path)
        return load(path)
    monkeypatch.setattr(spherical, 'load_hmi_transmission_profile', counted)
    coords = torch.tensor([[.5, .5]])
    first = sample_hmi_spectral_response(profile, coords)
    sample_hmi_spectral_response(profile, coords)
    assert len(calls) == 1  # Batches reuse the tensors without rereading the NPZ.
    write([0, 1])
    os.utime(profile, ns=(original_stat.st_atime_ns, original_stat.st_mtime_ns))
    second = sample_hmi_spectral_response(profile, coords)
    assert len(calls) == 2
    torch.testing.assert_close(first['spectral_weights'][0, 0], torch.tensor([1., 0.]))
    torch.testing.assert_close(second['spectral_weights'][0, 0], torch.tensor([0., 1.]))


def test_stokes_loading_preserves_component_and_wavelength_order(tmp_path):
    from spinnme.data.segments import load_stokes_data
    files = []
    expected = np.empty((3, 5, 4, 2), dtype='float32')
    for component in range(4):
        row = []
        for wavelength in range(2):
            image = np.arange(15).reshape(3, 5)+component*100+wavelength*10
            path = tmp_path/f'{component}_{wavelength}.fits'
            fits.writeto(path, image.astype('float64'))
            row.append(path)
            expected[..., component, wavelength] = image
        files.append(row)
    actual = load_stokes_data(files)
    assert actual.dtype == np.float32
    np.testing.assert_array_equal(actual, expected)
