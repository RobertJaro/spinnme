"""SO/PHI HRT and FDT Level-2 Stokes cubes."""
import numpy as np

from spinnme.instruments.generic.dataset import FITSSphericalDataset
from spinnme.instruments.phi.reader import read_phi_observation


class PHIHRTSphericalDataset(FITSSphericalDataset):
    def __init__(self, data, *, time_reference='observation', line_id='fe-i-6173', **kwargs):
        read_keys = {'data_hdu', 'spatial_header_hdu', 'axis_order', 'stokes_order', 'stokes_signs',
                     'wavelength_center', 'wavelength_grid', 'wavelength_unit',
                     'wavelength_grid_is_offsets', 'wavelength_hdu', 'wavelength_range', 'spatial_wcs_axes',
                     'observer', 'time_scale', 'continuum_index'}
        spec = {k: kwargs.pop(k) for k in list(kwargs) if k in read_keys}
        observation = read_phi_observation(data, telescope=self.telescope,
                      time_reference=time_reference, line_id=line_id, **spec)
        observation['metadata']['dataset_type'] = 'phi-' + self.telescope
        observation['metadata']['reader'].update(time_reference=time_reference,
                                                 continuum_index=observation['continuum_index'])
        self._init_observation(observation, line_id, kwargs, data)

    telescope = 'hrt'
    detector_size = 2048

    @classmethod
    def native_detector_mapping(cls, header):
        # PXBEG are one-based full-detector pixels, before binning.
        if 'PXBEG1' not in header or 'PXBEG2' not in header:
            return None
        step = np.array([header.get('NBIN1', 1), header.get('NBIN2', 1)], dtype=float)
        origin = np.array([header['PXBEG1']-1, header['PXBEG2']-1]) + (step-1)/2
        return origin/(cls.detector_size-1), step/(cls.detector_size-1)


class PHIFDTSphericalDataset(PHIHRTSphericalDataset):
    telescope = 'fdt'
