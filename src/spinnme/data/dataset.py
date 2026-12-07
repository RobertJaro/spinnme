"""One observed frame: metadata, a one-time shuffled row file, and per-batch geometry."""
import base64
import copy
import os

import numpy as np
import torch
from astropy import units as u
from astropy.io import fits

from spinnme.data.fits import observation_header, observation_times
from spinnme.data.geometry import spherical_geometry_from_pixels
from spinnme.data.polarization import polarization_selection
from spinnme.data.segments import find_fits_files
from spinnme.forward.psf import jitter_psf_samples, load_psf_kernel, psf_geometry, psf_pixels, psf_samples


def _summarize_physics_coordinates(spherical_coords):
    """Return compact, seam-safe bounds for continuous collocation sampling."""
    flat_coords = np.asarray(spherical_coords).reshape(-1, 3)
    flat_coords = flat_coords[np.isfinite(flat_coords).all(axis=-1)]
    if flat_coords.size == 0:
        raise ValueError('Cannot build a physics domain from an empty spherical footprint.')

    latitude = np.pi / 2 - flat_coords[:, 1]
    longitude = flat_coords[:, 2]
    sin_sum = np.sin(longitude).sum(dtype=np.float64)
    cos_sum = np.cos(longitude).sum(dtype=np.float64)
    longitude_center = float(np.arctan2(sin_sum, cos_sum))
    longitude_offset = np.arctan2(
        np.sin(longitude - longitude_center),
        np.cos(longitude - longitude_center),
    )

    return {
        'radius_Rs': (float(flat_coords[:, 0].min()), float(flat_coords[:, 0].max())),
        'latitude_rad': (float(latitude.min()), float(latitude.max())),
        'longitude_center_rad': longitude_center,
        'longitude_offset_rad': (
            float(longitude_offset.min()), float(longitude_offset.max()),
        ),
        'longitude_vector_sum': (float(sin_sum), float(cos_sum)),
        'n_points': int(flat_coords.shape[0]),
    }


class SphericalDataset:
    """One frame: metadata, a one-time shuffled row file, and per-batch geometry.

    Instrument datasets subclass this, read their files into a Stokes cube
    ``[y, x, stokes, wavelength]`` plus map geometry, and override the class
    hooks below where their file layout or time metadata differ.
    """

    time_keyword = None
    """Read time metadata from the first HDU carrying this keyword instead of ``data_hdu``."""

    @classmethod
    def find_files(cls, data_path):
        """Return the acquisitions matched by ``data_path``; each entry builds one dataset."""
        return find_fits_files(data_path)

    @classmethod
    def metadata_header(cls, files, config=None):
        """Return the header that defines the observation time of one acquisition."""
        config = config or {}
        path = np.asarray(files, dtype=object).reshape(-1)[0]
        with fits.open(path, memmap=False) as hdus:
            data_hdu = config.get('data_hdu', 0)
            if cls.time_keyword is not None:
                data_hdu = next((i for i, h in enumerate(hdus) if cls.time_keyword in h.header), None)
                if data_hdu is None:
                    raise ValueError(f'Missing {cls.time_keyword} in {path!r}.')
            return observation_header(hdus, data_hdu, config.get('spatial_header_hdu'))

    @classmethod
    def observation_time(cls, files, config=None):
        """Model epoch of one acquisition in UTC, from metadata only; shared by selection and ingestion."""
        config = config or {}
        header = cls.metadata_header(files, config)
        header.update(config.get('observer') or {})
        return observation_times(header, config.get('time_reference', 'observation'),
                                 config.get('time_scale'))[1]

    def spectral_response_shape(self):
        """Quadrature shape of an acquisition-calibrated response file, when the instrument has one."""
        raise NotImplementedError(f'{type(self).__name__} has no acquisition-calibrated spectral response.')

    def __init__(self, stokes, map_data, wavelength_config, ds_id, instrument_id, seconds_per_dt, Rs_per_ds, ref_time,
                 stokes_normalization, work_directory, mu_limit=1e-3,
                 pixel_mask=None, line_id="fe-i-6173", observation_metadata=None,
                 polarization_filter=None, loss_weight=1.0, raster=False, psf=None):
        self.ds_id = ds_id
        self.line_id = line_id
        self.instrument_id = instrument_id
        self.loss_weight = float(loss_weight)
        if not np.isfinite(self.loss_weight) or self.loss_weight <= 0:
            raise ValueError("loss_weight must be finite and positive.")

        # Optional spatial PSF: kernel offsets (in pixels) sampled around every observed pixel.
        # ``jitter`` moves the offsets within their kernel cell on every read (training only).
        self.psf_jitter = False
        if isinstance(psf, dict) and 'jitter' in psf:
            psf = dict(psf)
            self.psf_jitter = psf.pop('jitter')
            if not isinstance(self.psf_jitter, bool):
                raise ValueError('psf.jitter must be true or false.')
        self.psf_kernel = None if psf is None else load_psf_kernel(psf)
        if self.psf_kernel is not None:
            self.psf_offsets, self.psf_weights = psf_samples(self.psf_kernel)

        self.wavelength_config = wavelength_config  # lambda grid and reference wavelength
        self.stokes_normalization = float(stokes_normalization)
        if not np.isfinite(self.stokes_normalization) or self.stokes_normalization <= 0:
            raise ValueError("stokes_normalization must be finite and positive.")
        if not np.isfinite(seconds_per_dt) or seconds_per_dt <= 0 or not np.isfinite(Rs_per_ds) or Rs_per_ds <= 0:
            raise ValueError('seconds_per_dt and Rs_per_ds must be finite and positive.')
        if not np.isfinite(mu_limit) or not 0 <= mu_limit < 1:
            raise ValueError('mu_limit must be finite and in [0,1).')

        # load coordinates
        self.num_wl = stokes.shape[-1]
        self.Rs_per_ds = Rs_per_ds
        self.seconds_per_dt = seconds_per_dt
        self.ref_time = ref_time

        # normalize time
        time = map_data['time']  # datetime
        self.normalized_time = (time - ref_time).total_seconds() / seconds_per_dt

        # observer info
        self.obs_lat = map_data['obs_lat']
        self.obs_lon = map_data['obs_lon']
        self.pAng = map_data['pAng']
        self.observer_distance = map_data['observer_distance']
        self.observer_velocity = np.asarray(map_data['observer_velocity'], dtype=np.float64)
        self.detector_mapping = map_data.get('detector_mapping')
        self.mu_limit = mu_limit
        self.time = map_data['time']
        self.wcs = map_data['wcs']


        # Full-frame geometry is temporary: keep one mask for filtering and bounds.
        mu = map_data['mu']
        spherical_coords = map_data['spherical_coords']
        v_obs_los = map_data['v_obs_los']
        stokes = np.asarray(stokes, dtype=np.float32) / self.stokes_normalization
        valid = np.isfinite(stokes).all(axis=(-2, -1))
        valid &= np.isfinite(spherical_coords).all(axis=-1)
        valid &= np.isfinite(mu) & (mu >= mu_limit) & np.isfinite(v_obs_los)
        native_valid = valid.copy()
        if pixel_mask is not None and not hasattr(self, 'polarization_stats'):
            native_valid &= pixel_mask
        if polarization_filter is not None:
            radius = np.sqrt(np.maximum(0, 1 - np.asarray(mu) ** 2))
            selected, _, self.polarization_stats = polarization_selection(stokes, radius, valid, **polarization_filter)
            valid &= selected
        if pixel_mask is not None:
            valid &= pixel_mask
        stokes[~valid] = np.nan
        spherical_coords = np.where(valid[..., None], spherical_coords, np.nan)
        self.physics_bounds = _summarize_physics_coordinates(spherical_coords[valid])
        self.physics_bounds['normalized_time'] = float(self.normalized_time)
        if 'pixel_time_offsets' in map_data:
            offsets = np.asarray(map_data['pixel_time_offsets'])[native_valid] / seconds_per_dt
            self.physics_bounds['normalized_time_range'] = [float(self.normalized_time + offsets.min()),
                                                            float(self.normalized_time + offsets.max())]

        # image info
        self.value_range = np.stack([np.nanmin(stokes, (0, 1, -1)), np.nanmax(stokes, (0, 1, -1))], -1)
        self.image_shape = stokes.shape[:2]  # y, x
        header = map_data.get('header', self.wcs.to_header())
        header_dict = {key: value if isinstance(value, (str, int, float, bool)) else str(value)
                       for key, value in header.items() if key not in ('', 'COMMENT', 'HISTORY')}
        metadata = copy.deepcopy(observation_metadata or {})
        self.observation = {
            **metadata, 'id': ds_id, 'instrument_id': instrument_id, 'line_id': line_id,
            'shape': list(self.image_shape), 'header': header_dict,
            'valid_mask_bits': base64.b64encode(np.packbits(native_valid).tobytes()).decode('ascii'),
            'time': {**metadata.get('time', {'model_time': self.time.isoformat(), 'time_reference': 'observation'}),
                     'geometry_time': map_data.get('geometry_time', self.time.isoformat())},
            'source_paths': metadata.get('source_paths', []),
            'obs_lon': float(self.obs_lon.to_value(u.rad)),
            'obs_lat': float(self.obs_lat.to_value(u.rad)), 'pAng': float(self.pAng.to_value(u.rad)),
            'observer_distance': float(self.observer_distance),
            'observer_velocity': self.observer_velocity.tolist(), 'normalized_time': float(self.normalized_time),
            'wavelength_center_m': float(wavelength_config['wavelength_center'].to_value(u.m)),
            'wavelength_grid_m': wavelength_config['wavelength_grid'].to_value(u.m).tolist(),
            'stokes_normalization': self.stokes_normalization,
            'detector_mapping': None if self.detector_mapping is None else [np.asarray(v).tolist() for v in self.detector_mapping],
            'pix_convention': 'image' if self.detector_mapping is None else 'detector',
            'pix_axes': 'yx', 'pix_range': [-1, 1],
        }
        if self.psf_kernel is not None:
            self.observation['psf'] = self.psf_kernel.tolist()
        self.observation['geometry'] = {key: self.observation[key] for key in ('obs_lon', 'obs_lat', 'pAng', 'observer_distance', 'observer_velocity', 'normalized_time')}
        if 'pixel_time_offsets' in map_data:
            offsets = np.asarray(map_data['pixel_time_offsets'])
            if np.all(offsets == offsets[0:1]):
                self.observation['time_offsets_seconds'] = offsets[0].tolist()
                self.observation['time_offset_axis'] = 'x'
            elif np.all(offsets == offsets[:, 0:1]):
                self.observation['time_offsets_seconds'] = offsets[:, 0].tolist()
                self.observation['time_offset_axis'] = 'y'
            else:
                self.observation['time_offsets_seconds'] = offsets.tolist()
                self.observation['time_offset_axis'] = 'yx'
        for name in ('spectral_response_file', 'acquisition_key'):
            if hasattr(self, name):
                self.observation[name] = str(getattr(self, name))
        self.data_range = np.array(
            [[np.nanmin(spherical_coords[..., i]), np.nanmax(spherical_coords[..., i])] for i in range(3)])

        # lambda grid
        self.wavelength_grid = torch.tensor(wavelength_config['wavelength_grid'].to_value(u.m),
                                            dtype=torch.float32).reshape(
            (1, -1))

        # Persist once: raster order for validation, otherwise the valid pixels in random order.
        pixels = np.arange(valid.size) if raster else np.random.permutation(np.flatnonzero(valid))
        rows = {'stokes': stokes.reshape(-1, *stokes.shape[-2:])[pixels], 'pixel_index': pixels.astype(np.int32)}
        if 'pixel_time_offsets' in map_data:
            offsets = np.asarray(map_data['pixel_time_offsets'], dtype=np.float32).ravel()[pixels]
            rows['time_offset'] = offsets / seconds_per_dt
        os.makedirs(work_directory, exist_ok=True)
        self.row_files = {}
        for key, value in rows.items():
            self.row_files[key] = os.path.join(work_directory, f'{ds_id}_{key}.npy')
            np.save(self.row_files[key], value, allow_pickle=False)

    def sample(self, stokes, pixel_index, time_offset=None):
        """Attach this frame's geometry to stored profiles."""
        pixel_index = pixel_index.astype(np.int64)
        out = {'stokes': torch.from_numpy(stokes),
               'sample_weight': torch.full((len(stokes), 1), self.loss_weight, dtype=torch.float32)}

        def pixel_geometry(index, pixel_offset=None, offset=time_offset):
            geometry = spherical_geometry_from_pixels(
                index, self.image_shape, self.wcs,
                self.obs_lon.to_value(u.rad), self.obs_lat.to_value(u.rad),
                self.pAng.to_value(u.rad), self.observer_distance, self.observer_velocity,
                self.Rs_per_ds, self.normalized_time,
                slit_pixel_world=getattr(self, 'slit_pixel_world', None),
                slit_geometry=getattr(self, 'slit_geometry', None), pixel_offset=pixel_offset,
            )
            if offset is not None:
                geometry['coords'][..., -1] += offset
            return geometry

        geometry = pixel_geometry(pixel_index)
        valid = np.isfinite(stokes).all(axis=(-2, -1))
        valid &= np.isfinite(geometry['mu'][..., 0]) & (geometry['mu'][..., 0] >= self.mu_limit)
        if self.psf_kernel is not None:
            # The PSF acts on the scene at the pixel's own exposure time.
            count = len(self.psf_weights)
            offsets, weights = self.psf_offsets, self.psf_weights
            if self.psf_jitter:
                offsets, weights = jitter_psf_samples(self.psf_kernel, offsets, len(pixel_index),
                                                      np.random.default_rng())
            samples = pixel_geometry(*psf_pixels(pixel_index, offsets),
                                     offset=None if time_offset is None else np.repeat(time_offset, count))
            for key, value in psf_geometry(geometry, samples, weights, self.mu_limit).items():
                value[~valid] = np.nan
                out['psf_' + key] = torch.from_numpy(value.astype(np.float32))
        for key, value in geometry.items():
            value[~valid] = np.nan
            out[key] = torch.from_numpy(value.astype(np.float32))
        out['wavelength_grid'] = self.wavelength_grid.expand(len(pixel_index), -1)
        if self.detector_mapping is not None:
            row, column = np.divmod(pixel_index, self.image_shape[1])
            origin, step = self.detector_mapping
            detector = np.stack([column, row], axis=-1) * step + origin
            detector = np.clip(detector, 0, 1).astype(np.float32)
            detector[~valid] = np.nan
            out['detector_coords'] = torch.from_numpy(detector)
            out['pix'] = torch.from_numpy((detector[..., ::-1].copy() * 2 - 1).astype(np.float32))
        return out
