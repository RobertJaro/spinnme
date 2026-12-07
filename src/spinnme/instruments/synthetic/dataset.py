"""Synthetic per-segment test frames written by ``spinnme.synthetic``."""
import os

import numpy as np
from sunpy.map import Map

from spinnme.data.dataset import SphericalDataset
from spinnme.data.geometry import load_map_data
from spinnme.data.segments import group_stokes_segments, load_stokes_data
from spinnme.instruments.hmi.wavelengths import hmi_wavelength_config


class TestSphericalDataset(SphericalDataset):
    """Noiseless or noise-injected synthetic segments on the nominal HMI wavelength grid."""

    __test__ = False  # not a pytest class
    time_keyword = 'DATE-OBS'

    @classmethod
    def find_files(cls, data_path):
        return group_stokes_segments(data_path)

    def __init__(self, data, noise=0, *args, **kwargs):
        wavelength_config = hmi_wavelength_config()

        stokes_i_files, _, _, _ = data
        ref_file = stokes_i_files[0]
        s_map = Map(ref_file)
        map_data = load_map_data(s_map)
        stokes = load_stokes_data(data)

        kwargs['observation_metadata'] = {'source_paths': [str(os.path.abspath(p)) for p in np.asarray(data).ravel()], 'dataset_type': 'test'}
        # add noise
        normal_noise = np.random.normal(size=stokes.shape, scale=noise)
        stokes += normal_noise

        super().__init__(stokes, map_data, wavelength_config, *args, **kwargs)
