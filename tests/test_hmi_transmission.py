import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from astropy.io import fits

from spinnme.instruments.hmi.transmission import DEFAULT_BLOCKER_FWHM, DEFAULT_BLOCKER_TAIL_SIGMA, DEFAULT_CONTINUUM_PANEL_NODES, DEFAULT_CONTINUUM_PANEL_WIDTH, DEFAULT_PROFILE_HALF_WIDTH, DEFAULT_PROFILE_SAMPLES, HMI_UNTUNED_CENTER, build_hmi_transmission_profiles, discover_hmi_acquisitions, load_hmi_transmission_manifest, prepare_hmi_transmission_directory, resolve_hmi_phase_map, write_transmission_file

PHASE_METADATA = {
    'T_REC': '2023.10.10_19:26:26_TAI',
    'FSN_REC': 230562565,
    'HCAMID': 2,
    'NX': 128,
    'HCMNB': 78,
    'HCMWB': 46,
    'HCMPOL': 0,
    'HCME1': 38,
    'FSRNB': 0.1689,
    'FSRWB': 0.33685,
    'FSRE1': 0.695,
    'FSRE2': 1.417,
    'FSRE3': 2.779,
    'FSRE4': 5.682,
    'FSRE5': 11.354,
    'CBLOCKER': 2.7,
    'PHASENBM': -116.0,
    'PHASEWBM': 77.0,
    'PHASELYO': -124.0,
    'COMMENT': 'test phase map',
}


def test_constructed_profiles_are_normalized_and_wavelength_ordered():
    phases = np.array([-116.0, 77.0, -124.0])
    profiles = build_hmi_transmission_profiles(phases, PHASE_METADATA, samples=40)

    assert profiles['offsets'].shape == (6, 40)
    assert profiles['weights'].shape == (6, 40)
    assert profiles['continuum_weights'].shape == (6,)
    np.testing.assert_allclose(
        profiles['weights'].sum(axis=-1) + profiles['continuum_weights'], 1.0, atol=1e-6
    )
    assert np.all(profiles['continuum_weights'] > 0)
    assert np.all(profiles['weights'] >= 0)

    wavelength = profiles['wavelength_grid'][:, None] + profiles['offsets']
    # Every filter must synthesize the same global interval around the line
    # center. Offsets differ because each is relative to its nominal channel.
    np.testing.assert_allclose(wavelength, np.broadcast_to(wavelength[0], wavelength.shape), atol=1e-7)
    assert wavelength.min() > -0.65
    assert wavelength.max() < 0.65
    assert wavelength.min() < -0.64
    assert wavelength.max() > 0.64
    assert not np.allclose(profiles['offsets'][0], profiles['offsets'][-1])

    inner_weights = profiles['weights'] / profiles['weights'].sum(axis=-1, keepdims=True)
    centroids = (wavelength * inner_weights).sum(axis=-1)
    assert np.all(np.diff(centroids) < 0)


def test_calibrated_profile_defaults():
    assert DEFAULT_PROFILE_HALF_WIDTH == pytest.approx(0.65)
    assert DEFAULT_PROFILE_SAMPLES >= 81
    assert DEFAULT_BLOCKER_FWHM == pytest.approx(8.43)
    assert DEFAULT_BLOCKER_TAIL_SIGMA >= 7
    assert DEFAULT_CONTINUUM_PANEL_WIDTH <= 0.1
    assert DEFAULT_CONTINUUM_PANEL_NODES >= 8
    assert HMI_UNTUNED_CENTER == pytest.approx(0.016)


def test_transmission_file_contains_profiles_and_provenance(tmp_path):
    profiles = build_hmi_transmission_profiles(
        np.array([-116.0, 77.0, -124.0]), PHASE_METADATA, samples=16
    )
    path = write_transmission_file(
        tmp_path / 'profiles.npz', profiles, {'format': 'spinnme.hmi_transmission.v1', 'HCAMID': 2}
    )

    with np.load(path, allow_pickle=False) as data:
        assert data['offsets'].shape == (6, 16)
        assert data['continuum_weights'].shape == (6,)
        metadata = json.loads(str(data['metadata']))
    assert metadata['format'] == 'spinnme.hmi_transmission.v1'
    assert metadata['HCAMID'] == 2


class _FakeExportRequest:
    def __init__(self, source):
        self.source = Path(source)

    def download(self, directory, fname_from_rec=False):
        target = Path(directory) / 'phases.fits'
        target.write_bytes(self.source.read_bytes())
        return pd.DataFrame([{'record': 'record', 'url': 'url', 'download': str(target)}])


class _FakeClient:
    def __init__(self, phase_fits=None):
        self.phase_fits = phase_fits
        self.export_call = None

    def query(self, record, key=None, seg=None):
        if record.startswith('hmi.ME_720s_fd10'):
            return pd.DataFrame([{'T_REC': '2024.05.07_12:00:00_TAI', 'INVPHMAP': '230562565'}])
        if record == 'hmi.phasemaps_extended[230562565]':
            keys = pd.DataFrame([
                {**PHASE_METADATA, 'HCAMID': 2},
                {**PHASE_METADATA, 'HCAMID': 3},
            ])
            segments = pd.DataFrame([
                {'phases': '/SUM/cam2/phases.fits'},
                {'phases': '/SUM/cam3/phases.fits'},
            ])
            return keys, segments
        raise AssertionError(f'Unexpected query: {record}')

    def export(self, record, method, protocol):
        self.export_call = (record, method, protocol)
        return _FakeExportRequest(self.phase_fits)


def test_resolve_phase_map_follows_invphmap_and_camera():
    client = _FakeClient()
    metadata = resolve_hmi_phase_map(client, '2024-05-07T12:00:00', hcamid=2)

    assert metadata['phase_map_fsn'] == 230562565
    assert metadata['HCAMID'] == 2
    assert metadata['segment'] == '/SUM/cam2/phases.fits'
    assert metadata['record'] == 'hmi.phasemaps_extended[230562565][][2][128]'


def _write_hmi_segment(path, t_rec, hcamid=2):
    primary = fits.PrimaryHDU()
    image = fits.ImageHDU(np.zeros((2, 2), dtype=np.int16))
    image.header['T_REC'] = t_rec
    image.header['HCAMID'] = hcamid
    fits.HDUList([primary, image]).writeto(path)


def test_series_pipeline_deduplicates_profiles_and_writes_manifest(tmp_path):
    input_directory = tmp_path / 'fits'
    input_directory.mkdir()
    _write_hmi_segment(
        input_directory / 'hmi.S_720s.20240507_120000_TAI.1.I0.fits',
        '2024.05.07_12:00:00_TAI',
    )
    _write_hmi_segment(
        input_directory / 'hmi.S_720s.20240507_121200_TAI.1.I0.fits',
        '2024.05.07_12:12:00_TAI',
    )
    phase_cube = np.zeros((128, 128, 5), dtype=np.float32)
    phase_cube[..., :3] = np.array([-116.0, 77.0, -124.0])
    phase_source = tmp_path / 'source.fits'
    fits.writeto(phase_source, phase_cube)
    output_directory = tmp_path / 'profiles'

    manifest_path = prepare_hmi_transmission_directory(
        inputs=[str(input_directory)],
        output_directory=output_directory,
        email='registered@example.com',
        client=_FakeClient(phase_source),
        samples=16,
        continuum_panel_width=0.2,
        continuum_panel_nodes=4,
    )

    assert manifest_path == output_directory / 'manifest.json'
    manifest = load_hmi_transmission_manifest(output_directory)
    assert len(manifest['acquisitions']) == 2
    assert len(manifest['profiles']) == 1
    assert len(discover_hmi_acquisitions([input_directory])) == 2
