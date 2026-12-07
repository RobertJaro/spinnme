"""HMI Stokes segments (hmi.S_720s and compatible series) as training frames."""
import os

import numpy as np
from astropy import units as u
from astropy.io import fits
from astropy.wcs import WCS

from spinnme.data.dataset import SphericalDataset
from spinnme.data.fits import observation_header
from spinnme.data.geometry import load_map_data
from spinnme.data.polarization import polarization_selection
from spinnme.data.segments import block_mean_factor, group_stokes_segments, load_stokes_data
from spinnme.instruments.hmi.detector import hmi_detector_mapping
from spinnme.instruments.hmi.response import sample_hmi_spectral_response
from spinnme.instruments.hmi.time import hmi_observation_time, hmi_time_metadata, load_hmi_map
from spinnme.instruments.hmi.transmission import (
    load_hmi_transmission_profile,
    read_hmi_fits_acquisition,
    resolve_hmi_transmission_profile,
)
from spinnme.instruments.hmi.wavelengths import hmi_wavelength_config


class HMISphericalDataset(SphericalDataset):
    """One HMI acquisition: 24 aligned I/Q/U/V segments and its calibrated transmission profile."""

    time_keyword = 'T_OBS'

    @classmethod
    def find_files(cls, data_path):
        return group_stokes_segments(data_path)

    @classmethod
    def observation_time(cls, files, config=None):
        # T_OBS is the effective measurement epoch; T_REC only identifies the record.
        return hmi_observation_time(cls.metadata_header(files, config))

    def spectral_response_shape(self):
        return load_hmi_transmission_profile(self.spectral_response_file)['offsets'].shape

    def __init__(self, data, transmission_profile_directory, resolution=None,
                 require_quality_zero=True, polarization_filter=None, *args, **kwargs):
        if polarization_filter is not None and resolution is not None:
            raise ValueError('Polarization sampling requires native-resolution training images.')
        wavelength_config = hmi_wavelength_config()
        stokes_i_files, _, _, _ = data
        ref_file = stokes_i_files[0]
        acquisition = read_hmi_fits_acquisition(ref_file)
        self.acquisition_key = acquisition['acquisition_key']
        if require_quality_zero:
            self._validate_quality(data)
        self._validate_segment_alignment(data)
        self.spectral_response_file = os.fspath(
            resolve_hmi_transmission_profile(transmission_profile_directory, ref_file)
        )
        source_map = load_hmi_map(ref_file)
        s_map = source_map
        if resolution is not None:
            factor = block_mean_factor(s_map.data.shape, resolution)
            s_map = s_map.superpixel(factor[::-1] * u.pix, func=np.mean)
        map_data = load_map_data(s_map)
        # The WCS and model share the effective T_OBS epoch.
        # T_REC remains only the JSOC/calibration record identity.
        map_data['time'] = self.observation_time(ref_file)
        map_data['detector_mapping'] = hmi_detector_mapping(source_map, output_shape=s_map.data.shape)
        stokes = load_stokes_data(data, resolution)

        if polarization_filter is not None:
            # Work on the image before flattening; training targets remain unsmoothed.
            yy, xx = np.ogrid[:stokes.shape[0], :stokes.shape[1]]
            radius = np.hypot(
                (xx + 1 - s_map.meta['CRPIX1']) * s_map.scale.axis1.to_value(u.arcsec/u.pix),
                (yy + 1 - s_map.meta['CRPIX2']) * s_map.scale.axis2.to_value(u.arcsec/u.pix),
            ) / s_map.rsun_obs.to_value(u.arcsec)
            valid = np.isfinite(map_data['spherical_coords']).all(axis=-1)
            valid &= np.isfinite(map_data['mu']) & (map_data['mu'] >= kwargs.get('mu_limit', 1e-3))
            valid &= np.isfinite(map_data['v_obs_los'])
            mask, _, stats = polarization_selection(stokes, radius, valid, **polarization_filter)

            self.polarization_stats = stats
            kwargs['pixel_mask'] = mask

        # The optional filter is applied before flattening and cache shuffling.
        native_header = self.metadata_header(ref_file)
        timing = hmi_time_metadata(native_header)
        kwargs['observation_metadata'] = {'source_paths': [str(os.path.abspath(p)) for p in np.asarray(data).ravel()],
                                          'dataset_type': 'hmi', 'time': timing,
                                          'original_header': native_header.tostring(sep='\n', endcard=False, padding=False)}
        super().__init__(stokes, map_data, wavelength_config, *args, **kwargs)

    def sample(self, *args, **kwargs):
        out = super().sample(*args, **kwargs)
        detector_coords = out.pop('detector_coords')
        # Calibration files are fixed for a run: stat once per process, not per chunk.
        out.update(sample_hmi_spectral_response(self.spectral_response_file, detector_coords, revalidate=False))
        return out

    @staticmethod
    def _validate_quality(data):
        bad_segments = []
        missing_quality = []
        for path in np.asarray(data, dtype=object).reshape(-1):
            with fits.open(path, memmap=False) as hdus:
                header = next((hdu.header for hdu in hdus if 'T_REC' in hdu.header), None)
            if header is None or 'QUALITY' not in header:
                missing_quality.append(os.fspath(path))
                continue
            try:
                quality = int(header['QUALITY'])
            except (TypeError, ValueError) as error:
                raise ValueError(f'Invalid HMI QUALITY value in {path!r}: {header["QUALITY"]!r}.') from error
            if quality != 0:
                bad_segments.append((os.fspath(path), quality))
        if missing_quality:
            raise ValueError(f'HMI segments are missing the QUALITY keyword: {missing_quality[:3]}')
        if bad_segments:
            summary = ', '.join(f'{os.path.basename(path)}={quality:#x}' for path, quality in bad_segments[:5])
            raise ValueError(f'Refusing nonzero-quality HMI acquisition: {summary}')

    @staticmethod
    def _validate_segment_alignment(data, tolerance_pixels=1e-3):
        """Reject HMI segments that cannot be stacked on one pixel grid."""
        paths = np.asarray(data, dtype=object).reshape(-1)
        if paths.size == 0:
            raise ValueError('Cannot validate an empty HMI acquisition.')
        if tolerance_pixels < 0:
            raise ValueError('Segment-alignment tolerance must be non-negative.')

        def metadata(path):
            # HDU headers expose the image dimensions even for compressed FITS;
            # accessing .data here would decompress every plane before loading.
            with fits.open(path, memmap=False) as hdus:
                index = next((i for i, hdu in enumerate(hdus)
                              if hdu.header.get('NAXIS') == 2), None)
                if index is None:
                    raise ValueError(f'HMI segment has no 2D image HDU: {path}.')
                header = observation_header(hdus, index)
            shape = (header['NAXIS2'], header['NAXIS1'])
            origin = tuple(None if header.get(key) is None else float(header[key])
                           for key in ('CCD_X0', 'CCD_Y0'))
            return shape, hmi_observation_time(header), origin, WCS(header, naxis=2)

        reference_path = paths[0]
        reference_shape, reference_time, reference_origin, reference_wcs = metadata(reference_path)
        height, width = reference_shape
        x = np.array([0., width-1., 0., width-1., (width-1)/2])
        y = np.array([0., 0., height-1., height-1., (height-1)/2])
        world = reference_wcs.pixel_to_world_values(x, y)
        errors = []
        for path in paths[1:]:
            shape, segment_time, segment_origin, wcs = metadata(path)
            segment_name = os.path.basename(os.fspath(path))
            if shape != reference_shape:
                errors.append(f'{segment_name}: shape {shape} != {reference_shape}')
                continue
            if segment_time != reference_time:
                errors.append(f'{segment_name}: T_OBS {segment_time.isoformat()} != {reference_time.isoformat()}')
            if (None in reference_origin) != (None in segment_origin) or None not in reference_origin and not np.allclose(
                    segment_origin, reference_origin, rtol=0, atol=tolerance_pixels):
                errors.append(f'{segment_name}: detector origin {segment_origin} != {reference_origin}')
            sx, sy = wcs.world_to_pixel_values(*world)
            error = np.hypot(np.asarray(sx)-x, np.asarray(sy)-y)
            if not np.isfinite(error).all() or np.any(error > tolerance_pixels):
                errors.append(f'{segment_name}: spatial WCS differs by more than {tolerance_pixels} pixels')

        if errors:
            reference_name = os.path.basename(os.fspath(reference_path))
            details = '; '.join(errors[:5])
            if len(errors) > 5:
                details += f'; ... and {len(errors) - 5} more'
            raise ValueError(
                f'Misaligned HMI segments relative to {reference_name}: {details}'
            )
