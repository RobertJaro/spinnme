"""Spatial point-spread function applied as a weighted sum of neighbouring model profiles.

The continuous model is evaluated at every kernel offset around a detector
pixel. The synthesized Stokes profiles are then summed with the kernel weights,
so the fitted atmosphere is the scene before instrumental smearing.
"""
import os
from importlib.resources import files

import numpy as np

BUNDLED_PSFS = ('hinode', 'hmi')

GEOMETRY_KEYS = ('coords', 'cartesian_to_spherical_transform', 'rtp_to_img_transform', 'v_obs_los')
PER_PIXEL_KEYS = ('wavelength_grid', 'image_p_angle', 'spectral_offsets', 'spectral_weights', 'continuum_weights')


def load_psf_kernel(config):
    """Return a normalized ``[y, x]`` kernel in units of this dataset's pixels.

    ``config`` is ``{file, crop}`` (FITS, ``.npy`` or ``.npz`` with a ``PSF``
    array; ``crop`` is ``[y0, y1, x0, x1]`` slice bounds), a bundled kernel
    ``{instrument, size}`` (``hinode`` or ``hmi`` at native sampling, centre
    cropped to an odd ``size``), or a Gaussian ``{fwhm, size}`` with the FWHM in
    pixels and an odd kernel width. A nested list is taken as the kernel itself.
    """
    if isinstance(config, (list, tuple, np.ndarray)):
        kernel = np.asarray(config, dtype=np.float64)
    elif not isinstance(config, dict):
        raise ValueError('psf must be a mapping with file/crop, instrument/size or fwhm/size.')
    elif 'instrument' in config:
        name = config['instrument']
        if set(config) - {'instrument', 'size'} or name not in BUNDLED_PSFS:
            raise ValueError(f'psf.instrument must be one of {BUNDLED_PSFS} with an optional size.')
        from astropy.io import fits
        with files('spinnme').joinpath('instruments', name, 'psf.fits').open('rb') as file:
            kernel = np.asarray(fits.getdata(file), dtype=np.float64)
        size = config.get('size', kernel.shape[0])
        if isinstance(size, bool) or not isinstance(size, int) or size < 1 or size % 2 == 0 or size > kernel.shape[0]:
            raise ValueError(f'psf.size must be an odd number of pixels up to {kernel.shape[0]} for {name}.')
        margin = (kernel.shape[0] - size) // 2
        kernel = kernel[margin:margin + size, margin:margin + size]
    elif 'file' in config:
        unknown = set(config) - {'file', 'crop'}
        if unknown:
            raise ValueError(f'Unknown psf settings: {sorted(unknown)}')
        path = os.fspath(config['file'])
        if path.endswith('.npz'):
            kernel = np.load(path)['PSF']
        elif path.endswith('.npy'):
            kernel = np.load(path)
        elif path.endswith(('.fits', '.fits.gz', '.fit')):
            from astropy.io import fits
            kernel = fits.getdata(path)
        else:
            raise ValueError(f'Unsupported PSF file {path!r}; use .fits, .npy or .npz.')
        kernel = np.asarray(kernel, dtype=np.float64)
        crop = config.get('crop')
        if crop is not None:
            if len(crop) != 4:
                raise ValueError('psf.crop must be [y0, y1, x0, x1].')
            kernel = kernel[crop[0]:crop[1], crop[2]:crop[3]]
    else:
        unknown = set(config) - {'fwhm', 'size'}
        if unknown or 'fwhm' not in config:
            raise ValueError('psf requires either file (with optional crop) or fwhm (with optional size).')
        fwhm = float(config['fwhm'])
        if not np.isfinite(fwhm) or fwhm <= 0:
            raise ValueError('psf.fwhm must be a positive width in pixels.')
        sigma = fwhm / (2 * np.sqrt(2 * np.log(2)))
        size = config.get('size', 2 * int(np.ceil(2 * sigma)) + 1)
        if isinstance(size, bool) or not isinstance(size, int) or size < 1 or size % 2 == 0:
            raise ValueError('psf.size must be a positive odd number of pixels.')
        axis = np.arange(size) - size // 2
        kernel = np.exp(-(axis[:, None] ** 2 + axis[None, :] ** 2) / (2 * sigma ** 2))
    if kernel.ndim != 2 or kernel.shape[0] % 2 == 0 or kernel.shape[1] % 2 == 0:
        raise ValueError(f'The PSF kernel must be two-dimensional with odd side lengths, got {kernel.shape}.')
    if not np.isfinite(kernel).all() or np.any(kernel < 0) or kernel.sum() <= 0:
        raise ValueError('The PSF kernel must be finite, nonnegative and nonzero.')
    return (kernel / kernel.sum()).astype(np.float32)


def psf_samples(kernel):
    """Return pixel offsets ``[K, (dy, dx)]`` and weights ``[K]``; the pixel centre comes first.

    An observed pixel collects ``sum_k kernel[k] * scene(pixel - (k - centre))``,
    so offsets are the mirrored kernel indices. Zero-weight samples are dropped,
    except the centre, whose model parameters label the pixel.
    """
    kernel = np.asarray(kernel, dtype=np.float32)
    center = np.array(kernel.shape) // 2
    index = np.stack(np.indices(kernel.shape), axis=-1).reshape(-1, 2)
    offsets, weights = (center - index).astype(np.float32), kernel.reshape(-1)
    is_center = (offsets == 0).all(axis=-1)
    order = np.concatenate([np.flatnonzero(is_center), np.flatnonzero(~is_center & (weights > 0))])
    return offsets[order], weights[order]


def jitter_psf_samples(kernel, offsets, pixels, rng):
    """Shift every sub-sample of every pixel within its kernel cell.

    Returns ``[pixels, K, 2]`` offsets and ``[pixels, K]`` weights. Each offset
    moves by an independent uniform draw of up to half a pixel and takes the
    bilinearly interpolated kernel value at its new position (the edge value
    beyond the kernel). Over many draws the weighted sum approaches the
    continuous convolution rather than a sum over pixel centres.
    """
    kernel = np.asarray(kernel, dtype=np.float32)
    offsets = offsets[None] + rng.uniform(-0.5, 0.5, (pixels, len(offsets), 2)).astype(np.float32)
    position = np.array(kernel.shape) // 2 - offsets
    low = np.floor(position).astype(np.int64)
    fraction = position - low
    weights = np.zeros(offsets.shape[:2], dtype=np.float32)
    for dy, wy in ((0, 1 - fraction[..., 0]), (1, fraction[..., 0])):
        for dx, wx in ((0, 1 - fraction[..., 1]), (1, fraction[..., 1])):
            weights += wy * wx * kernel[np.clip(low[..., 0] + dy, 0, kernel.shape[0] - 1),
                                        np.clip(low[..., 1] + dx, 0, kernel.shape[1] - 1)]
    return offsets, weights


def psf_pixels(pixel_index, offsets):
    """Repeat pixel IDs K times alongside their ``[K, 2]`` shared or ``[pixels, K, 2]`` own offsets."""
    if offsets.ndim == 3:
        return np.repeat(pixel_index, offsets.shape[1]), offsets.reshape(-1, 2)
    return np.repeat(pixel_index, len(offsets)), np.tile(offsets, (len(pixel_index), 1))


def psf_geometry(center, samples, weights, mu_limit=0.0):
    """Group flat sub-sample geometry as ``[pixels, K, ...]`` with per-pixel weights.

    ``samples`` holds ``pixels * K`` rows, K consecutive rows per pixel, and
    ``weights`` is ``[K]`` or ``[pixels, K]``. Samples that miss the visible disk
    take the centre geometry with zero weight; the remaining weights are
    renormalized.
    """
    count = np.shape(weights)[-1]
    pixels = len(center['coords'])
    mu = samples['rtp_to_img_transform'][..., 2, 0].reshape(pixels, count)
    with np.errstate(invalid='ignore'):
        valid = np.isfinite(samples['coords']).all(axis=-1).reshape(pixels, count) & np.isfinite(mu) & (mu >= mu_limit)
    grouped = {}
    for key in GEOMETRY_KEYS:
        value = np.asarray(samples[key]).reshape(pixels, count, *np.shape(samples[key])[1:])
        mask = valid.reshape(pixels, count, *([1] * (value.ndim - 2)))
        grouped[key] = np.where(mask, value, np.asarray(center[key])[:, None])
    sample_weights = np.where(valid, weights, 0).astype(np.float32)
    total = sample_weights.sum(axis=1, keepdims=True)
    # A masked centre pixel stays invalid through its (NaN) centre geometry.
    grouped['weights'] = np.divide(sample_weights, total, out=np.zeros_like(sample_weights), where=total > 0)
    return grouped


def expand_psf_batch(batch):
    """Flatten a batch to its ``pixels * K`` sub-samples; returns ``(batch, K)``.

    Without PSF sub-samples the batch is returned unchanged with ``K = 1``.
    """
    if 'psf_coords' not in batch:
        return batch, 1
    count = batch['psf_weights'].shape[1]
    expanded = dict(batch)
    for key in GEOMETRY_KEYS:
        value = batch['psf_' + key]
        expanded[key] = value.reshape(-1, *value.shape[2:])
    for key in PER_PIXEL_KEYS:
        if key in batch:
            expanded[key] = batch[key].repeat_interleave(count, dim=0)
    return expanded, count


def apply_psf(stokes, weights):
    """Sum ``[pixels * K, 4, wavelengths]`` sub-sample profiles with ``[pixels, K]`` weights."""
    pixels, count = weights.shape
    return (stokes.reshape(pixels, count, *stokes.shape[1:]) * weights[..., None, None].to(stokes)).sum(dim=1)
