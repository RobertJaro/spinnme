"""Generic FITS crops preserve cube axes, HDUs, WCS and detector coordinates."""

import numpy as np
import pytest
from astropy.io import fits
from astropy.wcs import WCS
from test_fits_observations import header

from spinnme.cli import main
from spinnme.data.crop import crop_fits
from spinnme.instruments.hmi.time import load_hmi_map
from spinnme.instruments.hmi.detector import load_hmi_detector_coords
from spinnme.data.segments import group_stokes_segments


def acquisition(tmp_path, kind='primary', roll=0.):
    source = tmp_path/'source'
    source.mkdir()
    h = header((10, 12))
    for key in ('OBS_VR', 'OBS_VW', 'OBS_VN'):
        del h[key]
    h.update(T_REC='2024.03.23_00:00:37_TAI', T_OBS='2024.03.23_00:00:37_TAI', HCAMID=2, QUALITY=0,
             TELESCOP='SDO/HMI', INSTRUME='HMI_SIDE1', CCD_X0=100., CCD_Y0=200.)
    angle = np.deg2rad(roll)
    h.update(PC1_1=np.cos(angle), PC1_2=-np.sin(angle),
             PC2_1=np.sin(angle), PC2_2=np.cos(angle))
    for channel, component in enumerate('IQUV'):
        for wavelength in range(6):
            data = np.arange(120, dtype=np.float32).reshape(10, 12)+10*(6*channel+wavelength)
            path = source/f'hmi.S_720s.20240323_000037_TAI.1.{component}{wavelength}.fits'
            if kind == 'compressed':
                fits.HDUList([fits.PrimaryHDU(), fits.CompImageHDU(data, h)]).writeto(path)
            else:
                image = fits.PrimaryHDU(data, h)
                if kind == 'scaled':
                    image.scale('int16', bscale=.25, bzero=100)
                image.writeto(path)
    return source


@pytest.mark.parametrize('kind', ['primary', 'compressed', 'scaled'])
def test_cli_pixel_crop_preserves_stokes_wcs_and_detector_origin(tmp_path, kind):
    source = acquisition(tmp_path, kind)
    output = tmp_path/'crop'
    assert main(['crop', '--input', str(source), '--output', str(output),
                 '--pixels', '2', '3', '9', '8']) == 0
    assert len(list(output.glob('*.fits'))) == 24
    for original in source.glob('*.fits'):
        reference = fits.getdata(original)
        cropped = output/original.name
        np.testing.assert_array_equal(fits.getdata(cropped), reference[3:8, 2:9])
        meta = fits.getheader(cropped, 1 if kind == 'compressed' else 0)
        assert meta['CCD_X0'] == 102.
        assert meta['CCD_Y0'] == 203.
        assert meta['T_REC'] == '2024.03.23_00:00:37_TAI'
        assert meta['HCAMID'] == 2
        assert meta['QUALITY'] == 0
        assert 'OBS_VR' not in meta
        # Compressed inputs store image WCS in extension 1.
        original_header = fits.getheader(original, 1 if kind == 'compressed' else 0)
        x, y = np.array([0., 3., 6.]), np.array([0., 2., 4.])
        expected = WCS(original_header).celestial.pixel_to_world_values(x+2, y+3)
        actual = WCS(meta).celestial.pixel_to_world_values(x, y)
        np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-10)
    grouped = group_stokes_segments(str(output))
    assert grouped.shape == (1, 4, 6)
    image = load_hmi_map(next(output.glob('*.I0.fits')))
    detector = load_hmi_detector_coords(image)
    np.testing.assert_allclose(detector[0, 0], np.array([102, 203])/4095, atol=1e-7)


def test_nested_crop_accumulates_original_detector_origin(tmp_path):
    source = acquisition(tmp_path)
    first = crop_fits(source, tmp_path/'first', pixels=[2, 3, 9, 8])
    output = tmp_path/'second'
    crop_fits(first, output, pixels=[1, 1, 5, 4])
    path = next(output.glob('*.I0.fits'))
    h = fits.getheader(path)
    assert (h['CCD_X0'], h['CCD_Y0']) == (103., 204.)
    original = next(source.glob('*.I0.fits'))
    np.testing.assert_array_equal(fits.getdata(path), fits.getdata(original)[4:7, 3:7])


def test_arcsec_crop_handles_rotated_wcs(tmp_path):
    source = acquisition(tmp_path, roll=31.)
    output = tmp_path/'sky'
    assert main(['crop', '--input', str(source), '--output', str(output),
                 '--bounds', '-3', '-3', '3', '3']) == 0
    path = next(output.glob('*.I0.fits'))
    h = fits.getheader(path)
    shape = fits.getdata(path).shape
    assert 0 < shape[0] < 10 and 0 < shape[1] < 12
    x, y = WCS(h).celestial.world_to_pixel_values(np.array([-3, 3, 3, -3])/3600,
                                                np.array([-3, -3, 3, 3])/3600)
    assert x.min() >= -1e-6 and x.max() <= shape[1]-1+1e-6
    assert y.min() >= -1e-6 and y.max() <= shape[0]-1+1e-6


def test_cube_preserves_spectral_grid_table_mask_and_scan_times(tmp_path):
    source = tmp_path/'raster.fits'
    values = np.arange(4*6*8*10).reshape(4, 6, 8, 10).astype(np.float32)
    h = header((8, 10))
    for index in range(6):
        h[f'WAVELN{index+1:02d}'] = 6301.+index*.02
    times = np.broadcast_to(np.arange(10)*3, (8, 10)).copy()
    mask = np.ones((8, 10), dtype=np.uint8)
    wave = np.arange(6)*.02
    table = fits.BinTableHDU.from_columns([fits.Column(name='VALUE', format='D', array=[1., 2.])], name='CALIBRATION')
    fits.HDUList([fits.PrimaryHDU(values, h), fits.ImageHDU(times, name='TIME_OFFSETS'),
                  fits.ImageHDU(mask, name='VALID_MASK'), fits.ImageHDU(wave, name='WAVELENGTH'), table]).writeto(source)
    output = tmp_path/'cropped'
    crop_fits(source, output, pixels=[2, 1, 8, 7])
    with fits.open(output/source.name) as hdus:
        assert [hdu.name for hdu in hdus] == ['PRIMARY', 'TIME_OFFSETS', 'VALID_MASK', 'WAVELENGTH', 'CALIBRATION']
        np.testing.assert_array_equal(hdus[0].data, values[:, :, 1:7, 2:8])
        np.testing.assert_array_equal(hdus['TIME_OFFSETS'].data, times[1:7, 2:8])
        np.testing.assert_array_equal(hdus['VALID_MASK'].data, mask[1:7, 2:8])
        np.testing.assert_array_equal(hdus['WAVELENGTH'].data, wave)
        np.testing.assert_array_equal(hdus['CALIBRATION'].data['VALUE'], [1., 2.])
        for index in range(6):
            assert hdus[0].header[f'WAVELN{index+1:02d}'] == h[f'WAVELN{index+1:02d}']
