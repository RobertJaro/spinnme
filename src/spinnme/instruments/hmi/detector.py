"""Normalized full-CCD detector coordinates of HMI images and cutouts."""
import numpy as np


def hmi_detector_mapping(s_map, output_shape=None, ccd_size=4096):
    """Compact affine map from output [column,row] to normalized CCD coordinates."""
    if ccd_size < 2:
        raise ValueError('ccd_size must be at least 2.')
    height, width = s_map.data.shape[-2:]
    output_height, output_width = (height, width) if output_shape is None else output_shape[-2:]
    if height == ccd_size and width == ccd_size:
        origin = np.zeros(2, dtype=np.float64)
    elif 'CCD_X0' in s_map.meta and 'CCD_Y0' in s_map.meta:
        origin = np.array([float(s_map.meta['CCD_X0']), float(s_map.meta['CCD_Y0'])])
    else:
        raise ValueError('HMI cutouts require CCD_X0 and CCD_Y0 metadata. '
                         'Prepare the cutout with validated WCS and original CCD detector coordinates.')
    if not np.isfinite(origin).all():
        raise ValueError('HMI detector origin must be finite.')
    # SunPy resample maps pixel centers, not the outermost native centers.
    # A two-pixel view of a 4096-pixel detector samples centers 1023.5 and
    # 3071.5 rather than the detector endpoints 0 and 4095.
    step = np.array([width/output_width, height/output_height], dtype=np.float64)
    origin += (step-1)/2
    return origin / (ccd_size - 1), step / (ccd_size - 1)


def load_hmi_detector_coords(s_map, output_shape=None, ccd_size=4096):
    """Map an HMI image or cutout to normalized full-detector [x,y] coordinates."""
    shape = s_map.data.shape[-2:] if output_shape is None else output_shape[-2:]
    origin, step = hmi_detector_mapping(s_map, output_shape, ccd_size)
    row, column = np.indices(shape)
    coords = np.stack([column, row], axis=-1) * step + origin
    return np.clip(coords, 0, 1).astype(np.float32)
