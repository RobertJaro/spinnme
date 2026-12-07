"""Per-pixel sampling of acquisition-calibrated HMI transmission profiles."""
import os

import torch
import torch.nn.functional as F

from spinnme.instruments.hmi.transmission import load_hmi_transmission_profile

_HMI_RESPONSE_CACHE = {}


def sample_hmi_spectral_response(profile_file, detector_coords, revalidate=True):
    """Interpolate one CPU-side HMI response map for the current dataset batch.

    ``revalidate=False`` reuses a map this process already loaded without a
    filesystem metadata call; training reads use it for every chunk.
    """
    profile_file = os.path.abspath(os.fspath(profile_file))
    cached = _HMI_RESPONSE_CACHE.get(profile_file)
    identity = None
    if cached is None or revalidate:
        stat = os.stat(profile_file)
        identity = (stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)
    if cached is None or (revalidate and cached[0] != identity):
        arrays = load_hmi_transmission_profile(profile_file)
        response = {
            'spectral_offsets': torch.from_numpy(arrays['offsets'] * 1e-10),
            'spectral_weights': torch.from_numpy(arrays['weights']),
            'continuum_weights': torch.from_numpy(arrays['continuum_weights']),
        }
        _HMI_RESPONSE_CACHE[profile_file] = identity, response
    else:
        response = cached[1]

    flat_coords = detector_coords.reshape(-1, 2).to(dtype=torch.float32, device='cpu')
    weights = response['spectral_weights']
    continuum_weights = response['continuum_weights']
    height, width, n_filters, n_samples = weights.shape
    grid = flat_coords.reshape(1, -1, 1, 2) * 2 - 1
    profile_grid = weights.permute(2, 3, 0, 1).reshape(1, n_filters * n_samples, height, width)
    sampled_weights = F.grid_sample(
        profile_grid, grid, mode='bilinear', padding_mode='border', align_corners=True
    ).reshape(n_filters, n_samples, -1).movedim(-1, 0)
    continuum_grid = continuum_weights.permute(2, 0, 1).unsqueeze(0)
    sampled_continuum = F.grid_sample(
        continuum_grid, grid, mode='bilinear', padding_mode='border', align_corners=True
    ).reshape(n_filters, -1).movedim(-1, 0)
    sampled_offsets = response['spectral_offsets'].unsqueeze(0).expand(flat_coords.shape[0], -1, -1)

    spatial_shape = detector_coords.shape[:-1]
    return {
        'spectral_offsets': sampled_offsets.reshape(*spatial_shape, n_filters, n_samples),
        'spectral_weights': sampled_weights.reshape(*spatial_shape, n_filters, n_samples),
        'continuum_weights': sampled_continuum.reshape(*spatial_shape, n_filters),
    }
