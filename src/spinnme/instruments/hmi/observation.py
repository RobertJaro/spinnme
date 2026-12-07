"""HMI conventions for saved observing grids: acquisition, T_OBS epoch, detector."""
import numpy as np
from sunpy.map import Map

from spinnme.instruments.hmi.detector import hmi_detector_mapping
from spinnme.instruments.hmi.time import hmi_coordinate_header
from spinnme.instruments.hmi.transmission import read_hmi_fits_acquisition


def matches(header):
    return 'HMI' in str(header.get('INSTRUME', '')).upper()


def observation_metadata(path):
    """Acquisition identity selecting the transmission profiles of a reference FITS."""
    try:
        acquisition = read_hmi_fits_acquisition(path)
    except (ValueError, KeyError):
        acquisition = {}
    return {'acquisition_key': acquisition.get('acquisition_key')}


def coordinate_header(header, epoch=None):
    """Use T_OBS as the coordinate epoch; ``epoch`` replaces it with saved geometry time."""
    if not header.get('T_OBS'):
        return header
    if epoch is not None:
        header['T_OBS'] = epoch.tai.isot.replace('-', '.').replace('T', '_') + '_TAI'
    return hmi_coordinate_header(header)


def detector_calibration(shape, header):
    """Detector mapping of a native HMI grid, or nothing for remapped products."""
    map_ = Map(np.broadcast_to(np.zeros((1, 1), dtype=np.uint8), shape), header)
    try:
        origin, step = hmi_detector_mapping(map_)
    except ValueError:
        return {}
    return {'detector_mapping': [origin.tolist(), step.tolist()], 'pix_convention': 'detector'}
