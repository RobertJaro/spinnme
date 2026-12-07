"""Hinode/SOT-SP Level-1 slit scans and prepared rasters."""
import glob
import os

import numpy as np
from astropy import units as u
from astropy.io import fits
from sunpy.map import Map

from spinnme.data.dataset import SphericalDataset
from spinnme.data.geometry import load_map_data, spherical_geometry_from_pixels
from spinnme.data.segments import find_fits_files
from spinnme.instruments.generic.dataset import FITSSphericalDataset
from spinnme.instruments.hinode.slits import read_hinode_slits


class HinodeSphericalDataset(FITSSphericalDataset):
    """Assemble calibrated slit scans in memory, retaining native positions/times."""

    @classmethod
    def find_files(cls, data_path):
        files = find_fits_files(data_path)
        # Raw Level-1 slits of one scan form a single acquisition.
        header = fits.getheader(files[0])
        if 'SLITINDX' in header and 'SPNAXES' not in header:
            return [files]
        return files

    @classmethod
    def metadata_header(cls, files, config=None):
        header = super().metadata_header(files, config)
        if 'DATE-OBS' not in header and 'DATE_OBS' in header:
            header['DATE-OBS'] = header['DATE_OBS']
        return header

    def __init__(self, data, **kwargs):
        kwargs.setdefault('line_id', 'fe-i-6302')
        if isinstance(data, (list, tuple)) or os.path.isdir(os.fspath(data)):
            files = sorted(glob.glob(os.path.join(data, '*.fits'))) if isinstance(data, (str, os.PathLike)) else data
            line_id = kwargs.pop('line_id')
            # Raw slits carry their own axes, wavelengths and scan timing.
            options = {key: kwargs.pop(key) for key in ('wavelength_center', 'wavelength_range') if key in kwargs}
            for key in ('data_hdu', 'axis_order', 'stokes_order', 'wavelength_grid', 'wavelength_unit',
                        'wavelength_grid_is_offsets', 'wavelength_hdu', 'time_reference', 'time_hdu'):
                kwargs.pop(key, None)
            observation = read_hinode_slits(files, line_id=line_id, **options)
            reference = Map(observation['stokes'][..., 0, 0], observation['header'])
            y, _ = np.indices(observation['stokes'].shape[:2])
            x0, y0, dx, dy = observation['slit_pixel_world']
            world = (x0[None, :]+dx[None, :]*y, y0[None, :]+dy[None, :]*y)
            map_data = load_map_data(reference, world_coordinates=world)
            map_data.update(time=observation['model_time'],
                            pixel_time_offsets=observation['pixel_time_offsets'])
            self.slit_pixel_world = observation['slit_pixel_world']
            self.slit_geometry = observation['slit_geometry']
            # Bounds and masks must use the same per-slit physical frames as batches.
            shape = observation['stokes'].shape[:2]
            geometry = spherical_geometry_from_pixels(np.arange(np.prod(shape)), shape, map_data['wcs'],
                map_data['obs_lon'].to_value(u.rad), map_data['obs_lat'].to_value(u.rad),
                map_data['pAng'].to_value(u.rad), map_data['observer_distance'], map_data['observer_velocity'],
                1., 0., slit_pixel_world=self.slit_pixel_world, slit_geometry=self.slit_geometry)
            xyz = geometry['coords'][:, :3]
            spherical = np.stack([np.ones(len(xyz)), np.arctan2(np.hypot(xyz[:, 0], xyz[:, 1]), xyz[:, 2]),
                                  np.arctan2(xyz[:, 1], xyz[:, 0])], axis=-1)
            map_data.update(spherical_coords=spherical.reshape((*shape, 3)),
                            mu=geometry['mu'].reshape(shape), v_obs_los=geometry['v_obs_los'].reshape(shape))
            SphericalDataset.__init__(self, observation['stokes'], map_data,
                observation['wavelength_config'], line_id=line_id,
                observation_metadata=observation['metadata'], **kwargs)
        else:
            kwargs.setdefault('axis_order', ['stokes', 'wavelength', 'y', 'x'])
            with fits.open(data) as hdus:
                if 'TIME_OFFSETS' in hdus:
                    kwargs.setdefault('time_hdu', 'TIME_OFFSETS')
            super().__init__(data, **kwargs)
        self.observation['dataset_type'] = 'hinode'
