"""Georeferenced Stokes FITS cubes from any instrument."""
import numpy as np
from astropy.io import fits
from sunpy.map import Map

from spinnme.data.dataset import SphericalDataset
from spinnme.data.fits import read_fits_observation
from spinnme.data.geometry import load_map_data


class FITSSphericalDataset(SphericalDataset):
    """A generic correctly-georeferenced FITS cube projected onto the Sun."""

    def __init__(self, data, *, data_hdu=0, spatial_header_hdu=None,
                 axis_order=None, stokes_order='IQUV', stokes_signs=None,
                 wavelength_center=None, wavelength_grid=None, wavelength_unit='Angstrom',
                 wavelength_grid_is_offsets=True, wavelength_hdu=None, wavelength_range=None,
                 spatial_wcs_axes=None, observer=None, time_reference='observation',
                 time_scale=None, line_id='custom', continuum_index=None,
                 time_hdu=None, **kwargs):
        spec = {'data_hdu': data_hdu, 'spatial_header_hdu': spatial_header_hdu,
                    'axis_order': axis_order, 'stokes_order': stokes_order, 'stokes_signs': stokes_signs,
                    'wavelength_center': wavelength_center, 'wavelength_grid': wavelength_grid,
                    'wavelength_unit': wavelength_unit, 'wavelength_grid_is_offsets': wavelength_grid_is_offsets,
                    'wavelength_hdu': wavelength_hdu, 'wavelength_range': wavelength_range, 'spatial_wcs_axes': spatial_wcs_axes,
                    'observer': observer, 'time_reference': time_reference, 'time_scale': time_scale,
                    'line_id': line_id, 'continuum_index': continuum_index}
        observation = read_fits_observation(data, **spec)
        observation['metadata']['reader'].update({k: v for k, v in spec.items() if v is not None})
        observation['metadata']['dataset_type'] = 'fits'
        self._init_observation(observation, line_id, kwargs, data, time_hdu)

    @staticmethod
    def native_detector_mapping(header):
        """Return normalized detector ``(origin, step)`` read from native header cards, if any."""
        return None

    def _init_observation(self, observation, line_id, kwargs, path, time_hdu=None):
        reference = Map(observation['stokes'][..., 0, 0], observation['header'])
        map_data = load_map_data(reference)
        map_data['time'] = observation['model_time']
        if time_hdu is not None:
            offsets = np.asarray(fits.getdata(path, time_hdu), dtype=np.float64)
            if offsets.shape != observation['stokes'].shape[:2] or not np.isfinite(offsets).all():
                raise ValueError('time_hdu must contain a finite per-pixel time-offset map in seconds.')
            map_data['pixel_time_offsets'] = offsets
            observation['metadata']['reader']['time_hdu'] = time_hdu
        detector_shape = kwargs.pop('detector_shape', None)
        detector_origin = kwargs.pop('detector_origin', [0, 0])
        detector_step = np.asarray(kwargs.pop('detector_step', [1, 1]), dtype=float)
        if detector_shape is not None:
            shape = np.asarray(detector_shape, dtype=float)
            origin = np.asarray(detector_origin, dtype=float)
            if shape.shape != (2,) or np.any(shape < 2) or origin.shape != (2,) or detector_step.shape != (2,) or np.any(detector_step <= 0):
                raise ValueError('detector_shape is [height,width] >=2, detector_origin is [x,y].')
            denominator = shape[::-1]-1
            extent = origin + (np.asarray(observation['stokes'].shape[1::-1])-1)*detector_step
            if np.any(origin < 0) or np.any(extent > denominator):
                raise ValueError('The observed image extends outside the configured physical detector.')
            map_data['detector_mapping'] = origin/denominator, detector_step/denominator
        else:
            mapping = self.native_detector_mapping(observation['header'])
            if mapping is not None:
                map_data['detector_mapping'] = mapping
        SphericalDataset.__init__(self, observation['stokes'], map_data,
                       observation['wavelength_config'], line_id=line_id,
                       observation_metadata=observation['metadata'], **kwargs)
