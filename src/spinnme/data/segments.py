"""Per-segment Stokes FITS collections: one 2D image per Stokes component and wavelength."""
import glob
import os
import re
from collections.abc import Iterable

import numpy as np
from astropy.io import fits


def find_fits_files(data_path):
    """Return the sorted FITS files matched by paths, directories or globs."""
    paths = [data_path] if isinstance(data_path, (str, os.PathLike)) else data_path
    files = []
    for path in paths:
        path = os.fspath(path)
        if os.path.isdir(path):
            files.extend(glob.glob(os.path.join(path, '*.fits')))
            files.extend(glob.glob(os.path.join(path, '*.fits.gz')))
        else:
            files.extend(glob.glob(path))
    if not files:
        raise ValueError(f'No FITS files matched {data_path!r}.')
    return sorted(set(files))


def group_stokes_segments(data_path, num_wl=6):
    """Group ``<acquisition>.<I|Q|U|V><wavelength>.fits`` files as [time, stokes, wavelength]."""
    if isinstance(data_path, str):
        if os.path.isdir(data_path):
            candidate_files = sorted(glob.glob(os.path.join(data_path, '*.fits')))
        else:
            candidate_files = sorted(glob.glob(data_path))
    elif isinstance(data_path, Iterable):
        candidate_files = []
        for path in data_path:
            if os.path.isdir(path):
                candidate_files.extend(sorted(glob.glob(os.path.join(path, '*.fits'))))
            else:
                candidate_files.extend(sorted(glob.glob(path)))
    else:
        raise ValueError(f'Unknown data path type: {type(data_path)}. Expected str or Iterable[str].')

    if len(candidate_files) == 0:
        raise ValueError(f'No FITS files matched data_path={data_path!r}.')
    candidate_files = sorted(set(candidate_files))

    # Group by the complete acquisition prefix, rather than sorting each
    # Stokes/wavelength stream independently. This makes a missing segment
    # an explicit error instead of silently pairing different timestamps.
    segment_pattern = re.compile(r'^(?P<prefix>.+)\.(?P<stokes>[IQUV])(?P<wl>\d+)\.fits$')
    acquisitions = {}
    for file in candidate_files:
        match = segment_pattern.match(file)
        if match is None:
            continue
        wavelength_index = int(match.group('wl'))
        if wavelength_index >= num_wl:
            continue
        key = match.group('prefix')
        segment = (match.group('stokes'), wavelength_index)
        if segment in acquisitions.setdefault(key, {}):
            raise ValueError(f'Duplicate segment {segment} for acquisition {key!r}.')
        acquisitions[key][segment] = file

    if not acquisitions:
        raise ValueError(
            f'No I/Q/U/V FITS segments matched data_path={data_path!r}. '
            f'Expected filenames ending in .I0.fits ... .V{num_wl - 1}.fits.'
        )

    expected_segments = {(stokes_id, wavelength_index)
                         for stokes_id in 'IQUV' for wavelength_index in range(num_wl)}
    grouped_files = []
    for acquisition, segments in sorted(acquisitions.items()):
        missing = sorted(expected_segments - segments.keys())
        unexpected = sorted(segments.keys() - expected_segments)
        if missing or unexpected:
            raise ValueError(
                f'Incomplete I/Q/U/V file set for acquisition {acquisition!r}: '
                f'missing={missing}, unexpected={unexpected}.'
            )
        grouped_files.append([
            [segments[(stokes_id, wavelength_index)] for wavelength_index in range(num_wl)]
            for stokes_id in 'IQUV'
        ])

    return np.asarray(grouped_files)  # time, stokes, wavelength


def block_mean_factor(shape, resolution):
    """Return the integer (y, x) block size that bins ``shape`` to ``resolution``.

    ``resolution`` uses SunPy ordering ``[nx, ny]``. Downsampling averages whole
    native pixels, which reduces noise and avoids aliasing; interpolation would
    instead keep roughly one native sample per output pixel.
    """
    height, width = (int(value) for value in shape[-2:])
    nx, ny = (int(value) for value in np.asarray(resolution).reshape(-1))
    if nx < 1 or ny < 1 or width % nx or height % ny:
        raise ValueError(f'resolution {[nx, ny]} must evenly divide the native image [{width}, {height}] '
                         '(block-mean binning).')
    return np.array([height // ny, width // nx])


def block_mean(image, factor):
    """Average ``factor``-sized blocks, ignoring NaNs (e.g. off-disk pixels)."""
    fy, fx = (int(value) for value in factor)
    height, width = image.shape
    blocks = np.asarray(image, dtype=np.float64).reshape(height // fy, fy, width // fx, fx)
    with np.errstate(invalid='ignore', divide='ignore'):
        finite = np.isfinite(blocks)
        total = np.where(finite, blocks, 0).sum(axis=(1, 3))
        count = finite.sum(axis=(1, 3))
        return np.where(count > 0, total / count, np.nan)


def load_stokes_data(files, resolution: tuple[int, int] | None = None):
    """Read each plane once into the float32 training cube, without stack copies.

    With ``resolution``, each plane is block-averaged to ``[nx, ny]``.
    """
    files = np.asarray(files)
    if files.ndim != 2 or files.shape[0] != 4 or not files.shape[1]:
        raise ValueError('Stokes files must contain four equally sampled I/Q/U/V rows.')
    stokes = None
    for index, path in enumerate(files.ravel()):
        image = np.asarray(fits.getdata(path, memmap=False))
        if resolution is not None and image.ndim == 2:
            image = block_mean(image, block_mean_factor(image.shape, resolution))
        if image.ndim != 2:
            raise ValueError(f'Stokes segment must be a 2D image: {path}.')
        if stokes is None:
            stokes = np.empty((*image.shape, 4, files.shape[1]), dtype=np.float32)
        elif image.shape != stokes.shape[:2]:
            raise ValueError(f'Misaligned Stokes segment shape {image.shape}: {path}.')
        component, wavelength = divmod(index, files.shape[1])
        stokes[..., component, wavelength] = image
    return stokes
