import json
from datetime import datetime
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from astropy import units as u
from astropy.coordinates import SkyCoord
from astropy.io import fits
from astropy.wcs import WCS
from sunpy.map import make_fitswcs_header

import spinnme
from spinnme.exports import EvaluationResult, read_npz
from spinnme.snapshots import save_snapshot
from spinnme.training.module import MESphericalModule


@pytest.fixture
def saved_snapshot(tmp_path):
    torch.manual_seed(3)
    shape = (7, 9)
    reference = SkyCoord(0 * u.arcsec, 0 * u.arcsec, observer="earth", obstime="2024-03-23T01:00:00", frame="helioprojective")
    header = fits.Header(make_fitswcs_header(np.zeros(shape), reference, scale=[100, 100] * u.arcsec / u.pix))
    header["OBS_VR"] = header["OBS_VW"] = header["OBS_VN"] = 0.
    wavelengths = {"USER": {"wavelength_center": 6173.3433 * u.AA, "wavelength_grid": np.array([-.2, -.07, .01, .1, .3]) * u.AA}}
    config = {"model": {"type": "mlp", "dim": 16, "n_layers": 2, "encoding_config": {"type": "identity"}},
              "instrument": [{"type": "generic", "instrument_id": "USER", "line_id": "fe-i-6173", "artifact_correction": True}],
              "stokes_loss": {"type": "mse", "continuum_normalization": True}, "data": {}, "training": {"max_steps": 2}}
    module = MESphericalModule(image_shape=shape, wavelength_config=wavelengths, gauss_per_dB=1000,
                               Rs_per_ds=1., seconds_per_dt=3600, model_config=config["model"],
                               instrument_config=config["instrument"], stokes_loss_config=config["stokes_loss"])
    observation = {"id": "example", "instrument_id": "USER", "line_id": "fe-i-6173", "shape": list(shape),
                   "header": dict(header), "time": {"model_time": "2024-03-23T01:00:00"}}
    calibration = tmp_path / 'response.npz'
    np.savez(calibration, example=np.arange(6))
    data = SimpleNamespace(image_shape=shape, wavelength_config=wavelengths, gauss_per_dB=1000,
                           Rs_per_ds=1., seconds_per_dt=3600, ref_time=datetime(2024, 3, 23, 1),
                           times=[datetime(2024, 3, 23, 1)], observations=[observation],
                           spectral_response_files={'USER': [str(calibration)]}, spectral_response_by_acquisition={})
    path = save_snapshot(module, data, config, tmp_path / "inversion.pme")
    calibration.unlink()
    return path, module, header


def test_portable_snapshot_maps_and_all_writers(saved_snapshot, tmp_path):
    path, module, header = saved_snapshot
    with spinnme.load(path, device="cpu") as snapshot:
        with np.load(snapshot.spectral_response_files['USER'][0]) as asset:
            np.testing.assert_array_equal(asset['example'], np.arange(6))
        for key, tensor in module.state_dict().items():
            torch.testing.assert_close(snapshot.module.state_dict()[key], tensor)
        result = snapshot.evaluate(parameters=["Brtp", "Blos", "Vdop", "vmac", "damping"])
        assert result.arrays["Br"].shape == (7, 9)
        assert result.mask.all()
        assert np.isfinite(result.arrays["Br"]).all()
        first = snapshot.evaluate(parameters=["Br"], batch_size=8)
        np.testing.assert_allclose(first.arrays["Br"], result.arrays["Br"], atol=1e-4)
        files = result.write_fits(tmp_path / "fits")
        assert len(files) == len(result.arrays)
        with fits.open(files[0], checksum=True) as hdus:
            assert hdus[0].header["BUNIT"] == "G"
            assert hdus["VALID_MASK"].data.all()
            original = WCS(header).celestial.pixel_to_world_values([0, 4, 8], [0, 3, 6])
            exported = WCS(hdus[0].header).celestial.pixel_to_world_values([0, 4, 8], [0, 3, 6])
            np.testing.assert_allclose(original, exported, rtol=0, atol=1e-10)
        npz = result.write_npz(tmp_path / "npz")[0]
        recovered = read_npz(npz)
        np.testing.assert_array_equal(recovered.arrays["Br"], result.arrays["Br"])
        assert recovered.units == result.units
        assert first.write_jpg(tmp_path / "jpg")[0].is_file()
        with pytest.raises(FileExistsError):
            result.write_npz(npz)


def test_spectral_fits_tab_wcs_and_artifact_gate(saved_snapshot, tmp_path):
    path, _, _ = saved_snapshot
    with spinnme.load(path) as snapshot:
        result = snapshot.evaluate(parameters=["I", "Q", "U", "V", "artifact_gate", "stokes"])
        assert result.arrays["I"].shape == (7, 9, 5)
        np.testing.assert_allclose(result.arrays["artifact_gate"], .5)
        # A correction parameter vector is not a spectral axis; export scalar gate separately.
        result.arrays.pop("artifact_gate")
        result.write_fits(tmp_path / "spectra")
        with fits.open(tmp_path / "spectra" / "I.fits") as hdus:
            wcs = WCS(hdus[0].header, hdus)
            _, _, wave = wcs.pixel_to_world_values(np.zeros(5), np.zeros(5), np.arange(5))
            np.testing.assert_allclose(wave, (6173.3433 + np.array([-.2, -.07, .01, .1, .3])) * 1e-10, rtol=1e-12)
        with fits.open(tmp_path / "spectra" / "stokes.fits") as hdus:
            assert hdus[0].data.shape == (4, 5, 7, 9)
            assert WCS(hdus[0].header, hdus).pixel_n_dim == 4


def test_reject_snapshot_without_format_metadata(tmp_path):
    path = tmp_path / "unsupported.pme"
    torch.save({"coordinate_order": "xyzt"}, path)
    with pytest.raises(ValueError, match="Unsupported"):
        spinnme.load(path)


def test_external_grid_requires_explicit_observer_metadata(saved_snapshot, tmp_path):
    path = tmp_path/'grid.fits'
    header = saved_snapshot[2].copy()
    fits.writeto(path, np.zeros((7,9), dtype=np.float32), header)
    with spinnme.load(saved_snapshot[0]) as snapshot:
        result = snapshot.evaluate(path, parameters=['Br'])
        assert result.mask.all()
        del header['DSUN_OBS']
        fits.writeto(path, np.zeros((7,9), dtype=np.float32), header, overwrite=True)
        with pytest.raises(ValueError, match='Explicit observer geometry'):
            snapshot.evaluate(path, parameters=['Br'])


def test_native_raster_times_masks_and_explicit_epoch(saved_snapshot, tmp_path):
    import base64

    from astropy.time import Time
    payload = torch.load(saved_snapshot[0], weights_only=True)
    metadata = json.loads(payload['metadata_json'])
    observation = metadata['observations'][0]
    offsets = np.arange(9) * 120.
    observation.update(time_offsets_seconds=offsets.tolist(), time_offset_axis='x')
    mask = np.ones((7, 9), dtype=bool)
    mask[2, 4] = False
    observation['valid_mask_bits'] = base64.b64encode(np.packbits(mask).tobytes()).decode()
    payload['metadata_json'] = json.dumps(metadata)
    path = tmp_path / 'raster.pme'
    torch.save(payload, path)
    with spinnme.load(path) as snapshot:
        raster = snapshot.evaluate(parameters=['B_los'])
        assert not raster.mask[2, 4]
        assert np.isnan(raster.arrays['B_los'][2, 4])
        for column in [0, 3, 8]:
            epoch = Time('2024-03-23T01:00:00') + offsets[column] * u.s
            simultaneous = snapshot.evaluate(parameters=['B_los'], time=epoch)
            np.testing.assert_allclose(raster.arrays['B_los'][:, column], simultaneous.arrays['B_los'][:, column], atol=1e-4)
        assert raster.metadata['raster_time_offsets_applied']
        raster.write_fits(tmp_path/'native-raster')
        with fits.open(tmp_path/'native-raster/B_los.fits') as hdus:
            np.testing.assert_array_equal(hdus['TIME_OFFSETS'].data, np.broadcast_to(offsets, (7, 9)))
            assert hdus['TIME_OFFSETS'].header['BUNIT'] == 's'
            assert Time(hdus['TIME_OFFSETS'].header['DATEREF']) == Time('2024-03-23T01:00:00')
        simultaneous.write_fits(tmp_path/'simultaneous')
        with fits.open(tmp_path/'simultaneous/B_los.fits') as hdus:
            assert 'TIME_OFFSETS' not in hdus


def test_vector_potential_and_physics_domain_serialization(saved_snapshot, tmp_path):
    from spinnme.snapshots import decode
    from spinnme.training.collocation import LongitudeInterval, SphericalCollocationDomain
    payload = torch.load(saved_snapshot[0], weights_only=True)
    metadata = decode(json.loads(payload['metadata_json']))
    init = dict(metadata['init'])
    init['model_config'] = {**init['model_config'], 'vector_potential': True}
    init['physics_domain'] = SphericalCollocationDomain((0, 1), (-.1, .1), LongitudeInterval(0, .2), (1, 1.1))
    module = MESphericalModule(**init)
    data = SimpleNamespace(ref_time=metadata['ref_time'], times=metadata['times'], observations=metadata['observations'],
                           spectral_response_files={}, spectral_response_by_acquisition={})
    path = save_snapshot(module, data, metadata['config'], tmp_path / 'vector.pme')
    with spinnme.load(path) as snapshot:
        result = snapshot.evaluate(parameters=['Brtp', 'I'])
        assert np.isfinite(result.arrays['Br']).all()
        assert isinstance(snapshot.metadata['init']['physics_domain'], SphericalCollocationDomain)


def test_reference_metrics_match_and_wrap_angles(saved_snapshot):
    from spinnme.evaluation import evaluate_result
    with spinnme.load(saved_snapshot[0]) as snapshot:
        result = snapshot.evaluate(parameters=["B_los", "azimuth"])
    reference = EvaluationResult({name: array.copy() for name, array in result.arrays.items()}, result.units, result.header, result.mask, {})
    reference.arrays["B_los"] -= 5
    reference.arrays["azimuth"] += 180
    metrics = evaluate_result(result, reference)["metrics"]
    assert metrics[0]["bias"] == pytest.approx(5, abs=1e-5)
    assert metrics[1]["mae"] == pytest.approx(0, abs=2e-5)


def test_explicit_blos_vdop_keys_match_physical_maps_and_export_names(saved_snapshot, tmp_path):
    path, _, _ = saved_snapshot
    with spinnme.load(path, device='cpu') as snapshot:
        result = snapshot.evaluate(parameters=['Brtp', 'Vdop', 'Blos', 'vmac', 'damping'])
        reference = snapshot.evaluate(parameters=['B_los', 'v_los'])
    assert set(result.arrays) == {'Br', 'Btheta', 'Bphi', 'Vdop', 'Blos', 'vmac', 'damping'}
    np.testing.assert_array_equal(result.arrays['Blos'], reference.arrays['B_los'])
    np.testing.assert_array_equal(result.arrays['Vdop'], reference.arrays['v_los'])
    assert result.units['Blos'] == 'G'
    assert result.units['Vdop'] == 'm / s'
    files = result.write_fits(tmp_path/'fits')
    assert {p.stem for p in files} == set(result.arrays)
    with fits.open(tmp_path/'fits/Vdop.fits') as hdus:
        assert hdus[0].header['BUNIT'] == 'm / s'
        assert 'positive redshift' in str(hdus[0].header['HISTORY'])
    recovered = read_npz(result.write_npz(tmp_path/'maps.npz')[0])
    np.testing.assert_array_equal(recovered.arrays['Vdop'], result.arrays['Vdop'])
    previews = result.write_jpg(tmp_path/'jpg')
    assert any(p.name == 'Blos.jpg' for p in previews)
    assert any(p.name == 'Vdop.jpg' for p in previews)


def test_public_grid_map_and_coordinate_interfaces_agree(saved_snapshot, tmp_path):
    from sunpy.map import Map
    with spinnme.load(saved_snapshot[0], device='cpu') as snapshot:
        result = snapshot.evaluate(parameters=['Brtp', 'Vrtp', 'Vlos'])
        assert snapshot.config == snapshot.metadata['config']
        assert snapshot.times == snapshot.metadata['times']
        for name, map_ in result.maps.items():
            np.testing.assert_array_equal(map_.data, result.arrays[name])
            assert map_.unit == u.Unit(result.units[name])
        grid = snapshot.grid(Map(np.zeros((7, 9)), saved_snapshot[2]), shape=(5, 6))
        resized = snapshot.evaluate(grid, parameters=['Brtp', 'Vrtp', 'Vlos', 'I'])
        assert resized.mask.shape == (5, 6)
        assert resized.arrays['I'].shape == (5, 6, 5)
        context = Map(np.zeros((5, 6)), grid['header'])
        y, x = np.indices((5, 6))
        coordinates = context.pixel_to_world(x*u.pix, y*u.pix)
        points = snapshot.sample(coordinates, observation=grid, parameters=['Brtp', 'Vrtp', 'Vlos', 'I'], batch_size=11)
        assert points.header is None
        for name in resized.arrays:
            np.testing.assert_allclose(points.arrays[name], resized.arrays[name], atol=.02, rtol=2e-5)
        restored = read_npz(points.write_npz(tmp_path/'points.npz')[0])
        np.testing.assert_array_equal(restored.arrays['Br'], points.arrays['Br'])
        assert restored.header is None
        assert restored.metadata['coordinates']['shape'] == [5, 6]
        with pytest.raises(ValueError, match='no image WCS'):
            restored.write_fits(tmp_path/'invalid')
        single = snapshot.sample(coordinates[2, 3], observation=grid, parameters=['B'])
        assert single.mask.shape == () and single.arrays['B'].shape == ()


def test_exported_fits_grid_preserves_mask_timing_and_model_epoch(saved_snapshot, tmp_path):
    import base64
    with spinnme.load(saved_snapshot[0], device='cpu') as snapshot:
        row = snapshot.grid()
        mask = np.ones((7, 9), dtype=bool)
        mask[0, 0] = False
        row.update(valid_mask_bits=base64.b64encode(np.packbits(mask).tobytes()).decode(),
                   time_offsets_seconds=(np.arange(9)*30.).tolist(), time_offset_axis='x')
        raster = snapshot.evaluate(row, parameters=['Br'])
        path = raster.write_fits(tmp_path/'raster')[0]
        loaded = snapshot.evaluate(path, parameters=['Br'])
        np.testing.assert_allclose(loaded.arrays['Br'], raster.arrays['Br'], equal_nan=True)
        assert loaded.metadata['raster_time_offsets_applied']
        instant = snapshot.evaluate(row, time='2024-03-23T01:15:00', parameters=['Br'])
        reloaded = snapshot.evaluate(instant.write_fits(tmp_path/'instant')[0], parameters=['Br'])
        np.testing.assert_allclose(reloaded.arrays['Br'], instant.arrays['Br'], equal_nan=True)
        assert reloaded.metadata['model_time'] == instant.metadata['model_time']


def test_multinstrument_state_and_explicit_instrument_selection(saved_snapshot, tmp_path):
    from copy import deepcopy
    with spinnme.load(saved_snapshot[0], device='cpu') as original:
        init = deepcopy(original.metadata['init'])
        init['wavelength_config']['OTHER'] = deepcopy(init['wavelength_config']['USER'])
        init['instrument_config'].append({'type': 'generic', 'instrument_id': 'OTHER', 'line_id': 'fe-i-6173'})
        module = MESphericalModule(**init)
        data = SimpleNamespace(ref_time=original.ref_time, times=original.times,
            observations=original.observations, spectral_response_files=original.spectral_response_files,
            spectral_response_by_acquisition={})
        path = save_snapshot(module, data, original.config, tmp_path/'multi.pme')
    with spinnme.load(path, device='cpu') as snapshot:
        assert set(snapshot.instrument_ids) == {'USER', 'OTHER'}
        assert snapshot.instrument_id is None
        for key, value in module.state_dict().items():
            torch.testing.assert_close(snapshot.module.state_dict()[key], value)
        result = snapshot.evaluate('example', instrument_id='OTHER', parameters=['Brtp', 'IQUV'])
        assert result.metadata['instrument_id'] == 'OTHER'
        assert result.arrays['I'].shape == (7, 9, 5)


@pytest.mark.parametrize('explicit_distance', [False, True])
def test_scanned_point_geometry_matches_sunpy(saved_snapshot, explicit_distance, monkeypatch):
    from astropy.time import Time
    from sunpy.coordinates import frames
    from spinnme.grids import GridGeometry
    from spinnme.data.coordinates import (cartesian_to_spherical_matrix, image_to_spherical_matrix,
                                   observer_ray_and_mu, spherical_to_cartesian)

    times = Time('2024-03-23T01:00:00') + np.array([0., 0., 37.123, 37.123, 37.123, 100., 100.])*u.s
    # Include distinct observers at the same epoch, repeated slits and an
    # off-disk ray. Explicit 3-D points also exercise non-surface radii.
    observer = SkyCoord(np.array([0., 0., .01, .01, .02, .03, .03])*u.deg,
                        np.full(7, 6.)*u.deg, np.full(7, 1.49e11)*u.m,
                        frame=frames.HeliographicStonyhurst(obstime=times))
    kwargs = {'distance': np.linspace(1.48e11, 1.485e11, 7)*u.m} if explicit_distance else {}
    coordinates = SkyCoord(np.array([-200., -50., 0., 50., 300., 1200., -300.])*u.arcsec,
                           np.linspace(-200, 200, 7)*u.arcsec,
                           frame=frames.Helioprojective(observer=observer, obstime=times), **kwargs)
    physical = SkyCoord(coordinates.make_3d())
    central = observer.transform_to(frames.HeliographicCarrington(observer=observer, obstime=times))
    carrington = physical.transform_to(frames.HeliographicCarrington(observer=observer, obstime=times))
    lon, lat = carrington.lon.to_value(u.rad), carrington.lat.to_value(u.rad)
    radius = carrington.radius.to_value(u.Rsun)
    spherical = np.stack([radius, np.pi/2-lat, lon], axis=-1)
    with spinnme.load(saved_snapshot[0], device='cpu') as snapshot:
        context = GridGeometry(snapshot.grid())
        normalized_time = snapshot._normalize_time(times)
        actual = context.points(coordinates, Rs_per_ds=1., normalized_time=normalized_time, include_pixels=False)
        expected_xyz = spherical_to_cartesian(spherical)
        np.testing.assert_allclose(actual['coords'][:, :3], expected_xyz, atol=2e-12)
        np.testing.assert_array_equal(actual['coords'][:, 3], normalized_time)
        np.testing.assert_allclose(actual['cartesian_to_spherical_transform'],
                                   cartesian_to_spherical_matrix(spherical), atol=2e-12)
        distance = (observer.radius/context.map.rsun_meters).to_value(u.one)
        expected_matrix = image_to_spherical_matrix(lon, lat, central.lon.to_value(u.rad),
                                                    central.lat.to_value(u.rad), context.angle,
                                                    observer_distance=distance, radius=radius)
        np.testing.assert_allclose(actual['rtp_to_img_transform'], np.swapaxes(expected_matrix, -1, -2), atol=2e-12)
        _, expected_mu = observer_ray_and_mu(lon, lat, central.lon.to_value(u.rad),
                                            central.lat.to_value(u.rad), distance, radius=radius)
        np.testing.assert_allclose(actual['mu'][:, 0], expected_mu, atol=2e-12)
        assert 'pix' not in actual and 'detector_coords' not in actual

        maps_only = snapshot.sample(physical, time=times, parameters=['B_los'])
        with_spectra = snapshot.sample(physical, time=times, parameters=['B_los', 'I'])
        np.testing.assert_array_equal(maps_only.mask, with_spectra.mask)
        np.testing.assert_allclose(maps_only.arrays['B_los'], with_spectra.arrays['B_los'], atol=1e-4)

        transform = SkyCoord.transform_to
        transformed_observers = []
        def track(self, frame, *args, **kwargs):
            if isinstance(self.frame, frames.Helioprojective):
                pytest.fail('Magnetic scan sampling must not reproject every point with SunPy.')
            if isinstance(getattr(frame, 'frame', frame), frames.HeliographicCarrington):
                transformed_observers.append(self.size)
            return transform(self, frame, *args, **kwargs)
        monkeypatch.setattr(SkyCoord, 'transform_to', track)
        sampled = snapshot.sample(physical, time=times, parameters=['B', 'B_los', 'azimuth'])
        assert sampled.mask.sum() == (7 if explicit_distance else 6)
        assert [size for size in transformed_observers if size > 1] == [4]
