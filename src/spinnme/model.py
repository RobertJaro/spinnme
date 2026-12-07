import math
import warnings
from collections.abc import Iterable
from copy import deepcopy

import torch
import torch.nn.functional as F
from torch import nn


def _per_dimension(value, in_dim, name, cast):
    values = list(value) if isinstance(value, Iterable) and not isinstance(value, (str, bytes)) \
        else [value] * in_dim
    if len(values) != in_dim:
        raise ValueError(f'{name} must contain one value per input dimension ({in_dim}); got {values}.')
    return [cast(item) for item in values]


# Default isotropic encoding for [x, y, z, time] in solar radii and hours
# (data.Rs_per_ds = 1, data.seconds_per_dt = 3600). Phases are pi * 2**e * coord.
# Spatial: 512 directions with exponents 0..12 (wavelength 2 R_sun .. 2**-11 R_sun).
# Time: 32 frequencies with exponents -1.5..4.5 (periods ~5.7 h .. ~5.3 min).
DEFAULT_SPATIAL_FREQUENCIES = 512
DEFAULT_SPATIAL_EXPONENTS = (0.0, 12.0)
DEFAULT_TEMPORAL_FREQUENCIES = 32
DEFAULT_TEMPORAL_EXPONENTS = (-1.5, 4.5)


class IsotropicPositionalEncoding(nn.Module):
    """SuNeRF spatial Fourier features for [x, y, z, time].

    Frequency settings contain one entry for space, then one per remaining
    nonspatial axis. Bounds are base-2 exponents; phases include pi.
    Spatial directions are sampled once, uniformly on the sphere, and saved.
    Each spatial direction receives one frequency of the log-spaced ladder, so
    the projected frequency is isotropic and free of axis-aligned artifacts.

    ``annealing`` optionally opens the frequency ladders coarse-to-fine during
    training (BARF-style). It maps a block name (``space``, ``time``) to
    ``{start_exponent, end_step[, start_step]}``. The window exponent rises
    linearly from ``start_exponent`` at ``start_step`` to the block's maximum
    exponent at ``end_step``. A frequency with exponent ``e`` is fully active
    once ``e <= window`` and fades in smoothly over the octave above it.
    Blocks without a schedule are always fully active. The current window is a
    persistent buffer, so checkpoints, validation and snapshots use the value
    reached in training.
    """

    def __init__(self, in_dim, num_frequencies=None, min_frequencies=None,
                 max_frequencies=None, spatial_dim=3, include_input=False, seed=None,
                 annealing=None):
        super().__init__()
        if not isinstance(spatial_dim, int) or not 1 <= spatial_dim <= in_dim:
            raise ValueError('spatial_dim must be an integer between 1 and in_dim.')
        n_other = in_dim - spatial_dim
        n_blocks = 1 + n_other
        if num_frequencies is None:
            num_frequencies = [DEFAULT_SPATIAL_FREQUENCIES, *([DEFAULT_TEMPORAL_FREQUENCIES] * n_other)]
        if min_frequencies is None:
            min_frequencies = [DEFAULT_SPATIAL_EXPONENTS[0], *([DEFAULT_TEMPORAL_EXPONENTS[0]] * n_other)]
        if max_frequencies is None:
            max_frequencies = [DEFAULT_SPATIAL_EXPONENTS[1], *([DEFAULT_TEMPORAL_EXPONENTS[1]] * n_other)]
        counts = _per_dimension(num_frequencies, n_blocks, 'num_frequencies', int)
        minima = _per_dimension(min_frequencies, n_blocks, 'min_frequencies', float)
        maxima = _per_dimension(max_frequencies, n_blocks, 'max_frequencies', float)
        if any(count < 1 for count in counts):
            raise ValueError('num_frequencies must be positive.')
        if any(not math.isfinite(lo) or not math.isfinite(hi) or hi < lo
               for lo, hi in zip(minima, maxima)):
            raise ValueError('Frequency exponents must be finite with min <= max.')
        ladders = [2 ** torch.linspace(lo, hi, count) * torch.pi
                   for count, lo, hi in zip(counts, minima, maxima)]
        generator = None if seed is None else torch.Generator().manual_seed(seed)
        directions = torch.randn(counts[0], spatial_dim, generator=generator)
        directions = F.normalize(directions, dim=-1)
        self.register_buffer('B', ladders[0][:, None] * directions)
        self.frequencies = nn.ParameterList(
            nn.Parameter(ladder, requires_grad=False) for ladder in ladders[1:]
        )
        self.in_dim = in_dim
        self.spatial_dim = spatial_dim
        self.include_input = bool(include_input)
        self.out_dim = 2 * sum(counts) + (in_dim if self.include_input else 0)
        self.block_names = ('space', *(('time',) if n_other == 1 else
                                       (f'axis_{i}' for i in range(n_other))))
        self._configure_annealing(annealing, counts, minima, maxima)

    def _configure_annealing(self, annealing, counts, minima, maxima):
        annealing = dict(annealing or {})
        unknown = annealing.keys() - set(self.block_names)
        if unknown:
            raise ValueError(f'Unknown annealing blocks {sorted(unknown)}; use {list(self.block_names)}.')
        self.annealing = {}
        for index, name in enumerate(self.block_names):
            if name not in annealing:
                continue
            schedule = dict(annealing[name])
            extra = schedule.keys() - {'start_exponent', 'start_step', 'end_step'}
            if extra or 'start_exponent' not in schedule or 'end_step' not in schedule:
                raise ValueError(f'annealing.{name} requires start_exponent and end_step '
                                 f'(optional start_step); got {sorted(schedule)}.')
            start_exponent = float(schedule['start_exponent'])
            start_step, end_step = int(schedule.get('start_step', 0)), int(schedule['end_step'])
            if not math.isfinite(start_exponent) or not minima[index] - 1 <= start_exponent <= maxima[index]:
                raise ValueError(f'annealing.{name}.start_exponent must lie in '
                                 f'[{minima[index] - 1}, {maxima[index]}].')
            if not 0 <= start_step < end_step:
                raise ValueError(f'annealing.{name} requires 0 <= start_step < end_step.')
            self.annealing[name] = {'start_exponent': start_exponent, 'start_step': start_step,
                                    'end_step': end_step, 'end_exponent': maxima[index]}
            # Ladder exponents are derived data; the window is training state.
            self.register_buffer(f'_exponents_{name}',
                                 torch.linspace(minima[index], maxima[index], counts[index]),
                                 persistent=False)
            self.register_buffer(f'window_{name}', torch.tensor(start_exponent))

    def set_step(self, step):
        """Open the annealed frequency windows for an optimizer step."""
        for name, schedule in self.annealing.items():
            fraction = (step - schedule['start_step']) / (schedule['end_step'] - schedule['start_step'])
            fraction = min(max(fraction, 0.0), 1.0)
            window = schedule['start_exponent'] + fraction * (schedule['end_exponent'] - schedule['start_exponent'])
            getattr(self, f'window_{name}').fill_(window)

    def window_exponents(self):
        return {name: getattr(self, f'window_{name}') for name in self.annealing}

    def frequency_weights(self, name):
        """Per-frequency weights in [0, 1]; ``None`` when the block is not annealed."""
        if name not in self.annealing:
            return None
        distance = getattr(self, f'window_{name}') - getattr(self, f'_exponents_{name}')
        return 0.5 * (1 - torch.cos(torch.pi * (distance + 1).clamp(0, 1)))

    def forward(self, coords):
        if coords.shape[-1] != self.in_dim:
            raise ValueError(f'Expected {self.in_dim} input coordinates.')
        features = [coords] if self.include_input else []
        phases = [F.linear(coords[..., :self.spatial_dim], self.B)]
        for i, frequencies in enumerate(self.frequencies):
            phases.append(coords[..., self.spatial_dim + i:self.spatial_dim + i + 1] * frequencies)
        for name, phase in zip(self.block_names, phases):
            weights = self.frequency_weights(name)
            sin, cos = phase.sin(), phase.cos()
            if weights is not None:
                weights = weights.to(phase)
                sin, cos = sin * weights, cos * weights
            features.extend((sin, cos))
        return torch.cat(features, dim=-1)


# Instant-NGP spatial hash primes (Teschner et al. 2003; Mueller et al. 2022).
_HASH_PRIMES = (1, 2654435761, 805459861, 3674653429)


def _geometric_levels(start, stop, count):
    if count == 1:
        return [float(stop)]
    return [float(start) * (float(stop) / float(start)) ** (i / (count - 1)) for i in range(count)]


class HashGridEncoding(nn.Module):
    """Multi-resolution hash-grid encoding for [x, y, z, time] (pure PyTorch).

    Each level is a 4D grid over ``[-spatial_bound, spatial_bound]^3 x time_bounds``
    whose corners hold learned ``features_per_level`` vectors. A point's
    features are the quadrilinear interpolation of its 16 surrounding corners,
    concatenated over levels. Levels with at most ``2**log2_table_size``
    corners are stored densely; finer levels use the Instant-NGP XOR hash into
    a table of that size. The table budget is fixed; larger domains share
    entries (hash collisions) rather than growing memory.

    ``surface_radius`` declares that the data lie on a sphere of that radius
    (coordinate units) rather than filling the box. A hashed level's table is
    then also capped at twice the number of corners such a sphere can touch
    (about ``12 pi R^2`` spatial corners for a radius of ``R`` cells, times
    the time nodes), so middle levels stop reserving slots that no sample
    reaches and a larger ``log2_table_size`` only grows the levels that need
    it. Dense levels are unchanged. Points off the sphere still work but
    share entries.

    Spatial resolution grows geometrically over levels. Temporal resolution
    rises geometrically from ``temporal_resolution[0]`` to
    ``temporal_resolution[1]`` at ``temporal_peak_level`` and then falls
    geometrically to ``fine_temporal_resolution`` at the finest level, so the
    finest spatial structure varies smoothly in time and the number of
    occupied corners stays bounded. An explicit per-level list may be given
    instead. With a zero-length time interval (one acquisition), the time axis
    collapses to one cell.

    Coordinates outside the bounds are clamped to the boundary. Derivatives
    are piecewise constant (linear interpolation). ``annealing`` optionally
    fades levels in coarse-to-fine; it is off unless configured.
    """

    def __init__(self, in_dim=4, levels=16, features_per_level=2, log2_table_size=22,
                 spatial_bound=1.05, spatial_resolution=(16, 4096), time_bounds=None,
                 temporal_resolution=(2, 64), temporal_peak_level=None,
                 fine_temporal_resolution=None, surface_radius=None, init_scale=1e-4,
                 annealing=None):
        super().__init__()
        if in_dim != 4:
            raise ValueError('hash_grid encodes [x, y, z, time] coordinates (in_dim=4).')
        levels, features_per_level = int(levels), int(features_per_level)
        log2_table_size = int(log2_table_size)
        if levels < 1 or features_per_level < 1 or not 4 <= log2_table_size <= 30:
            raise ValueError('hash_grid requires levels >= 1, features_per_level >= 1 '
                             'and 4 <= log2_table_size <= 30.')
        if not math.isfinite(spatial_bound) or spatial_bound <= 0:
            raise ValueError('spatial_bound must be finite and positive.')
        spatial_lo, spatial_hi = (float(v) for v in spatial_resolution)
        if not 1 <= spatial_lo <= spatial_hi:
            raise ValueError('spatial_resolution must be [min, max] with 1 <= min <= max.')
        if time_bounds is None:
            time_bounds = (0.0, 0.0)
        t0, t1 = (float(v) for v in time_bounds)
        if not math.isfinite(t0) or not math.isfinite(t1) or t1 < t0:
            raise ValueError('time_bounds must be finite [start, end] with start <= end.')

        if (isinstance(temporal_resolution, (list, tuple)) and len(temporal_resolution) == levels
                and levels != 2):
            temporal = [float(v) for v in temporal_resolution]
        else:
            t_lo, t_hi = (float(v) for v in temporal_resolution)
            fine = min(4.0, t_hi) if fine_temporal_resolution is None else float(fine_temporal_resolution)
            if not 1 <= t_lo <= t_hi or not 1 <= fine <= t_hi:
                raise ValueError('temporal_resolution must be [min, max] with 1 <= min <= max, '
                                 'and 1 <= fine_temporal_resolution <= max.')
            peak = (levels - 1) // 2 if temporal_peak_level is None else int(temporal_peak_level)
            if not 0 <= peak < levels:
                raise ValueError('temporal_peak_level must index a level.')
            temporal = (_geometric_levels(t_lo, t_hi, peak + 1)
                        + _geometric_levels(t_hi, fine, levels - peak)[1:])
        if len(temporal) != levels or any(not math.isfinite(v) or v < 1 for v in temporal):
            raise ValueError('temporal resolutions must be >= 1, one per level.')
        if t1 == t0:
            temporal = [1.0] * levels

        spatial = _geometric_levels(spatial_lo, spatial_hi, levels)
        resolution = torch.tensor([[round(r)] * 3 + [max(1, round(t))]
                                   for r, t in zip(spatial, temporal)], dtype=torch.int64)
        corners = (resolution + 1).prod(dim=-1)
        dense = corners <= 2 ** log2_table_size
        sizes = corners.clamp_max(2 ** log2_table_size)
        if surface_radius is not None:
            surface_radius = float(surface_radius)
            if not math.isfinite(surface_radius) or not 0 < surface_radius <= spatial_bound:
                raise ValueError('surface_radius must be positive and at most spatial_bound.')
            # A sphere of radius R cells touches about 3 * 4 pi R^2 grid corners
            # (measured 2.97-3.03 for 16-256 cells per axis). Twice that keeps
            # a fully observed sphere at half load.
            radius_cells = resolution[:, 0].double() * surface_radius / (2 * spatial_bound)
            reachable = (3 * 4 * math.pi * radius_cells.square()).ceil().long() * (resolution[:, 3] + 1)
            sizes = torch.where(dense, sizes, torch.minimum(sizes, 2 * reachable))
        offsets = torch.cat([torch.zeros(1, dtype=torch.int64), sizes.cumsum(0)[:-1]])
        strides = torch.cumprod(torch.cat([torch.ones(levels, 1, dtype=torch.int64),
                                           resolution[:, :-1] + 1], dim=-1), dim=-1)

        self.levels, self.features_per_level = levels, features_per_level
        self.log2_table_size = log2_table_size
        self.spatial_bound = float(spatial_bound)
        self.time_bounds = (t0, t1)
        self.surface_radius = surface_radius
        self.out_dim = levels * features_per_level
        # Saved with the tables: the same weights mean something else under a
        # different coordinate normalization or level layout, so loading checks it.
        self.register_buffer('geometry', torch.tensor(
            [self.spatial_bound, t0, t1, *resolution.flatten().tolist()], dtype=torch.float32))
        self.register_buffer('resolution', resolution, persistent=False)
        self.register_buffer('dense', dense, persistent=False)
        self.register_buffer('sizes', sizes, persistent=False)
        self.register_buffer('offsets', offsets, persistent=False)
        self.register_buffer('strides', strides, persistent=False)
        self.register_buffer('primes', torch.tensor(_HASH_PRIMES, dtype=torch.int64), persistent=False)
        corner_offsets = torch.tensor([[(c >> d) & 1 for d in range(4)] for c in range(16)],
                                      dtype=torch.int64)
        self.register_buffer('corner_offsets', corner_offsets, persistent=False)
        self.embeddings = nn.Parameter(
            torch.empty(int(sizes.sum()), features_per_level).uniform_(-init_scale, init_scale))
        self._configure_annealing(annealing)

    def _configure_annealing(self, annealing):
        self.annealing = None
        if not annealing:
            return
        schedule = dict(annealing)
        extra = schedule.keys() - {'start_level', 'start_step', 'end_step'}
        if extra or 'end_step' not in schedule:
            raise ValueError('hash_grid annealing takes end_step and optional start_level/start_step.')
        start_level = float(schedule.get('start_level', 0))
        start_step, end_step = int(schedule.get('start_step', 0)), int(schedule['end_step'])
        if not 0 <= start_level <= self.levels - 1 or not 0 <= start_step < end_step:
            raise ValueError('hash_grid annealing requires 0 <= start_level < levels and '
                             '0 <= start_step < end_step.')
        self.annealing = {'start_level': start_level, 'start_step': start_step, 'end_step': end_step}
        self.register_buffer('window_levels', torch.tensor(start_level))

    def set_step(self, step):
        if self.annealing is None:
            return
        a = self.annealing
        fraction = min(max((step - a['start_step']) / (a['end_step'] - a['start_step']), 0.0), 1.0)
        self.window_levels.fill_(a['start_level'] + fraction * (self.levels - 1 - a['start_level']))

    def window_exponents(self):
        return {} if self.annealing is None else {'levels': self.window_levels}

    def level_weights(self):
        if self.annealing is None:
            return None
        distance = self.window_levels - torch.arange(self.levels, device=self.window_levels.device)
        return 0.5 * (1 - torch.cos(torch.pi * (distance + 1).clamp(0, 1)))

    def _load_from_state_dict(self, state_dict, prefix, local_metadata, strict,
                              missing_keys, unexpected_keys, error_msgs):
        saved = state_dict.get(prefix + 'geometry')
        if saved is not None and saved.shape == self.geometry.shape and not torch.allclose(
                saved.to(self.geometry), self.geometry, rtol=1e-6, atol=1e-6):
            error_msgs.append(
                'hash_grid geometry differs from the saved one (spatial_bound, time_bounds or '
                f'per-level resolution): saved {saved.tolist()[:3]}, current '
                f'{self.geometry.tolist()[:3]}. The tables are only valid for the '
                'normalization they were trained with.')
        super()._load_from_state_dict(state_dict, prefix, local_metadata, strict,
                                      missing_keys, unexpected_keys, error_msgs)

    def normalize(self, coords):
        spatial = (coords[..., :3] + self.spatial_bound) / (2 * self.spatial_bound)
        t0, t1 = self.time_bounds
        span = t1 - t0
        time = (coords[..., 3:4] - t0) / span if span > 0 else torch.zeros_like(coords[..., 3:4])
        return torch.cat([spatial, time], dim=-1).clamp(0, 1)

    def forward(self, coords):
        if coords.shape[-1] != 4:
            raise ValueError('Expected [x, y, z, time] coordinates.')
        batch_shape = coords.shape[:-1]
        unit = self.normalize(coords.reshape(-1, 4))                       # [N, 4]
        position = unit[:, None, :] * self.resolution.to(unit)             # [N, L, 4]
        cell = position.floor().long()
        cell = torch.minimum(cell, self.resolution - 1).clamp_min(0)
        fraction = position - cell.to(position)                            # [N, L, 4]
        corner = cell[:, :, None, :] + self.corner_offsets                 # [N, L, 16, 4]
        dense_index = (corner * self.strides[:, None, :]).sum(-1)
        hashed = corner * self.primes
        hashed = hashed[..., 0] ^ hashed[..., 1] ^ hashed[..., 2] ^ hashed[..., 3]
        # Sums and XORs of non-negative int64 stay non-negative; for a
        # power-of-two table the remainder equals the Instant-NGP bit mask.
        hashed = hashed % self.sizes[:, None]
        index = torch.where(self.dense[:, None], dense_index, hashed) + self.offsets[:, None]
        select = self.corner_offsets.to(fraction)                          # [16, 4]
        weights = (fraction[:, :, None, :] * select + (1 - fraction[:, :, None, :]) * (1 - select)).prod(-1)
        values = self.embeddings[index]                                    # [N, L, 16, F]
        features = (weights[..., None] * values).sum(dim=2)                # [N, L, F]
        level_weights = self.level_weights()
        if level_weights is not None:
            features = features * level_weights.to(features)[:, None]
        return features.reshape(*batch_shape, self.out_dim)


class Swish(nn.Module):
    """Element-wise Swish activation with fixed beta=1."""

    def forward(self, x):
        return x * torch.sigmoid(x)


class MLPModel(nn.Module):
    """Coordinate MLP with configurable input encoding."""

    def __init__(self, in_dim, out_dim, dim=512, n_layers=6,
                 encoding_config=None, activation='silu'):
        super().__init__()
        if n_layers < 1:
            raise ValueError('n_layers must be at least one.')

        encoding_config = deepcopy(encoding_config) if encoding_config is not None else {}
        encoding_type = encoding_config.pop('type', 'positional_isotropic').lower()
        if encoding_type == 'positional_isotropic':
            self.encoding = IsotropicPositionalEncoding(in_dim, **encoding_config)
            encoded_dim = self.encoding.out_dim
        elif encoding_type == 'hash_grid':
            self.encoding = HashGridEncoding(in_dim, **encoding_config)
            encoded_dim = self.encoding.out_dim
        elif encoding_type in ('identity', 'none'):
            # Raw coordinates; used by the small learned correction models.
            if encoding_config:
                raise TypeError(f'Identity encoding does not accept options: {sorted(encoding_config)}')
            self.encoding = nn.Identity()
            encoded_dim = in_dim
        else:
            raise ValueError(f'Unknown MLP encoding: {encoding_type!r}; use positional_isotropic or hash_grid.')

        activations = {
            'swish': Swish,
            'silu': nn.SiLU,
            'relu': nn.ReLU,
            'gelu': nn.GELU,
            'tanh': nn.Tanh,
        }
        try:
            activation_class = activations[activation.lower()]
        except KeyError as error:
            raise ValueError(f'Unknown MLP activation: {activation!r}.') from error

        self.in_layer = nn.Linear(encoded_dim, dim)
        self.hidden_layers = nn.ModuleList(nn.Linear(dim, dim) for _ in range(n_layers - 1))
        self.activations = nn.ModuleList(activation_class() for _ in range(n_layers))
        self.out_layer = nn.Linear(dim, out_dim)

    def features(self, coords):
        """Return the shared coordinate representation."""
        x = self.activations[0](self.in_layer(self.encoding(coords)))
        for layer, activation in zip(self.hidden_layers, self.activations[1:]):
            x = activation(layer(x))
        return x

    def forward(self, coords):
        return self.out_layer(self.features(coords))

    def set_training_step(self, step):
        """Advance a coarse-to-fine encoding schedule, if configured."""
        if hasattr(self.encoding, 'set_step'):
            self.encoding.set_step(step)

    def encoding_windows(self):
        """Current annealing window exponents by block (empty when inactive)."""
        windows = getattr(self.encoding, 'window_exponents', None)
        return {} if windows is None else windows()


class SineLayer(nn.Module):
    """SIREN layer with the initialization from Sitzmann et al. (2020)."""

    def __init__(self, in_dim, out_dim, omega_0=1.0, is_first=False):
        super().__init__()
        if omega_0 <= 0:
            raise ValueError('SIREN omega_0 must be positive.')
        self.omega_0 = float(omega_0)
        self.linear = nn.Linear(in_dim, out_dim)
        bound = 1 / in_dim if is_first else math.sqrt(6 / in_dim) / self.omega_0
        with torch.no_grad():
            self.linear.weight.uniform_(-bound, bound)
            self.linear.bias.uniform_(-bound, bound)

    def forward(self, x):
        return torch.sin(self.omega_0 * self.linear(x))


class SirenModel(nn.Module):
    """SIREN with independent angular input frequencies per coordinate."""

    def __init__(self, in_dim, out_dim, dim=256, n_layers=8,
                 input_omegas=None, hidden_omega_0=1.0,
                 output_init_scale=1.0):
        super().__init__()
        if n_layers < 1:
            raise ValueError('n_layers must be at least one.')
        if hidden_omega_0 <= 0:
            raise ValueError('SIREN hidden_omega_0 must be positive.')
        if output_init_scale <= 0:
            raise ValueError('SIREN output_init_scale must be positive.')
        if input_omegas is None:
            input_omegas = [30.0] * in_dim
        input_omegas = torch.tensor(
            _per_dimension(input_omegas, in_dim, 'input_omegas', float), dtype=torch.float32
        )
        if torch.any(input_omegas <= 0):
            raise ValueError('SIREN input_omegas must be positive.')
        self.register_buffer('input_omegas', input_omegas)

        self.in_layer = SineLayer(in_dim, dim, omega_0=1.0, is_first=True)
        self.hidden_layers = nn.ModuleList(
            SineLayer(dim, dim, omega_0=hidden_omega_0)
            for _ in range(n_layers - 1)
        )
        self.out_layer = nn.Linear(dim, out_dim)
        # The standard SIREN bound is appropriate for another sine layer, but
        # is unnecessarily broad for physical outputs. Keep its dependence on
        # the hidden frequency while allowing a smaller linear readout.
        output_bound = (
            math.sqrt(6 / dim) / float(hidden_omega_0) * float(output_init_scale)
        )
        with torch.no_grad():
            self.out_layer.weight.uniform_(-output_bound, output_bound)
            self.out_layer.bias.zero_()

    def features(self, coords):
        """Return the shared coordinate representation."""
        x = self.in_layer(coords * self.input_omegas)
        for layer in self.hidden_layers:
            x = layer(x)
        return x

    def forward(self, coords):
        return self.out_layer(self.features(coords))


# Snodgrass (1983) differential rotation and the Carrington rate, in rad/s;
# identical to spinnme.data.differential_rotation.
_SNODGRASS_A = 14.713 * math.pi / 180 / 86400
_SNODGRASS_B = -2.396 * math.pi / 180 / 86400
_SNODGRASS_C = -1.787 * math.pi / 180 / 86400
_CARRINGTON_RATE = 2 * math.pi / (25.38 * 86400)


class _BaseMESphericalModel:

    def __init__(self, vector_potential=False, b_sinh_scale=None, v_sinh_scale=None,
                 source_function='independent', differential_rotation=True,
                 seconds_per_dt=3600.0):
        if not isinstance(differential_rotation, bool):
            raise ValueError('differential_rotation must be a boolean.')
        if not math.isfinite(seconds_per_dt) or seconds_per_dt <= 0:
            raise ValueError('seconds_per_dt must be finite and positive.')
        self.differential_rotation = differential_rotation
        self.seconds_per_dt = float(seconds_per_dt)
        if b_sinh_scale is not None and b_sinh_scale <= 0:
            raise ValueError('b_sinh_scale must be positive or None.')
        if v_sinh_scale is not None and v_sinh_scale <= 0:
            raise ValueError('v_sinh_scale must be positive or None.')
        if vector_potential and b_sinh_scale is not None:
            raise ValueError(
                'b_sinh_scale cannot be used with vector_potential because a nonlinear '
                'post-curl mapping would no longer guarantee a divergence-free field.'
            )
        if source_function not in ('independent', 'ratio'):
            raise ValueError('source_function must be independent or ratio.')
        self.source_function = source_function
        self.vector_potential = vector_potential
        self.b_sinh_scale = b_sinh_scale
        self.v_sinh_scale = v_sinh_scale

    def _encoder_coords(self, coords):
        """Map Carrington [x, y, z, t] to the differentially rotating frame.

        Only the encoder input changes: a feature carried by Snodgrass
        differential rotation keeps fixed encoder coordinates over time, so
        the time encoding need not represent the rotational shear. Outputs
        (field and velocity vectors) remain in the Carrington frame.
        """
        if not self.differential_rotation:
            return coords
        x, y, z, t = coords.unbind(dim=-1)
        radius = torch.sqrt(x.square() + y.square() + z.square()).clamp_min(1e-12)
        sin_lat2 = (z / radius).square()
        # rad per normalized time unit, relative to the Carrington rate.
        omega = (_SNODGRASS_A + _SNODGRASS_B * sin_lat2 + _SNODGRASS_C * sin_lat2.square()
                 - _CARRINGTON_RATE) * self.seconds_per_dt
        angle = -omega * t
        cos_angle, sin_angle = torch.cos(angle), torch.sin(angle)
        return torch.stack([x * cos_angle - y * sin_angle,
                            x * sin_angle + y * cos_angle, z, t], dim=-1)

    def _decode_vmac(self, raw):
        # Log-parameterized Doppler-width velocity in m/s: scale-free updates
        # across 0.1-10 km/s. The clamp keeps it within ~6.7 m/s .. ~148 km/s:
        # the upper bound avoids overflow, the lower bound keeps the normalized
        # wavelength offsets (offset / Doppler width) finite.
        return torch.exp(raw.clamp(min=-5.0, max=5.0)) * 1000.0

    def _decode_kl(self, raw):
        # Log-parameterized line-to-continuum opacity ratio (eta_0): scale-free
        # updates across the ~1-100 range; the clamp bounds it at ~2.2e4.
        return torch.exp(raw.clamp(max=10.0))

    def _scale_magnetic_vector(self, b):
        if self.b_sinh_scale is None:
            return b
        return torch.sinh(b) * float(self.b_sinh_scale)

    def _scale_velocity_vector(self, v):
        if self.v_sinh_scale is None:
            return v
        return torch.sinh(v) * float(self.v_sinh_scale)

    def _decode_output(self, params, x):
        ratio_source = self.source_function == 'ratio'
        n_outputs = 10 if ratio_source else 11
        if params.shape[-1] != n_outputs:
            raise RuntimeError(
                f'Expected {n_outputs} spherical atmosphere outputs, '
                f'received {params.shape[-1]}.'
            )
        if self.vector_potential:
            a = params[..., 0:3]
            a_jac_matrix = jacobian(a, x)
            dAy_dx = a_jac_matrix[:, 1, 0]
            dAz_dx = a_jac_matrix[:, 2, 0]
            dAx_dy = a_jac_matrix[:, 0, 1]
            dAz_dy = a_jac_matrix[:, 2, 1]
            dAx_dz = a_jac_matrix[:, 0, 2]
            dAy_dz = a_jac_matrix[:, 1, 2]
            b_x = (dAz_dy - dAy_dz)[..., None]
            b_y = (dAx_dz - dAz_dx)[..., None]
            b_z = (dAy_dx - dAx_dy)[..., None]
        else:
            b = self._scale_magnetic_vector(params[..., 0:3])
            b_x, b_y, b_z = b.split(1, dim=-1)
            a_jac_matrix = None

        b1 = torch.sigmoid(params[..., 5:6] if ratio_source else params[..., 6:7])
        b0 = 1 - b1 if ratio_source else torch.sigmoid(params[..., 5:6])
        velocity_start = 6 if ratio_source else 7
        v = self._scale_velocity_vector(params[..., velocity_start:velocity_start + 3])
        output = {
            'b_x': b_x,
            'b_y': b_y,
            'b_z': b_z,
            'vmac': self._decode_vmac(params[..., 3:4]),
            'damping': torch.sigmoid(params[..., 4:5]),
            'b0': b0,
            'b1': b1,
            'v_x': v[..., 0:1],
            'v_y': v[..., 1:2],
            'v_z': v[..., 2:3],
            'kl': self._decode_kl(params[..., -1:]),
            'a_jac_matrix': a_jac_matrix,
        }
        return output


class _LineAtmospheres:
    """Line-specific nuisance readouts over one shared magnetic/velocity trunk.

    A single spectral line keeps the original numerical parameterization. When
    multiple line identifiers are configured, each has its own thermodynamic
    readout; magnetic and velocity outputs always use the shared readout.
    """

    def _configure_line_heads(self, line_ids=None, instrument_lines=None):
        self.line_ids = tuple(dict.fromkeys(line_ids or ()))
        self.instrument_lines = dict(instrument_lines or {})
        if any(not isinstance(key, str) or not key or '.' in key for key in self.line_ids):
            raise ValueError('Line identifiers must be nonempty strings without dots.')
        self.line_heads = nn.ModuleDict()
        self._nuisance_columns = (3, 4, 5, 9) if self.source_function == 'ratio' else (3, 4, 5, 6, 10)
        if len(self.line_ids) > 1:
            for line in self.line_ids:
                head = nn.Linear(self.out_layer.in_features, len(self._nuisance_columns))
                with torch.no_grad():
                    head.weight.copy_(self.out_layer.weight[list(self._nuisance_columns)])
                    head.bias.copy_(self.out_layer.bias[list(self._nuisance_columns)])
                self.line_heads[line] = head

    def _line_forward(self, coords, instrument_id=None, line_id=None):
        if instrument_id is not None:
            if instrument_id not in self.instrument_lines:
                raise KeyError(f'Unknown instrument {instrument_id!r}.')
            selected = self.instrument_lines[instrument_id]
            if line_id is not None and line_id != selected:
                raise ValueError('instrument_id and line_id select different spectral lines.')
            line_id = selected
        if line_id is None and self.line_ids:
            line_id = self.line_ids[0]
        if line_id is not None and line_id not in self.line_ids:
            raise KeyError(f'Unknown spectral line {line_id!r}; available: {self.line_ids}.')
        features = self.features(self._encoder_coords(coords))
        params = self.out_layer(features)
        if self.line_heads:
            params = params.clone()
            params[..., list(self._nuisance_columns)] = self.line_heads[line_id](features)
        return self._decode_output(params, coords)


class MESphericalModel(MLPModel, _BaseMESphericalModel, _LineAtmospheres):

    def __init__(self, vector_potential=False, b_sinh_scale=None,
                 v_sinh_scale=None, source_function='independent', line_ids=None,
                 instrument_lines=None, differential_rotation=True, seconds_per_dt=3600.0, **kwargs):
        _BaseMESphericalModel.__init__(
            self, vector_potential=vector_potential,
            b_sinh_scale=b_sinh_scale, v_sinh_scale=v_sinh_scale,
            source_function=source_function, differential_rotation=differential_rotation,
            seconds_per_dt=seconds_per_dt,
        )
        MLPModel.__init__(self, in_dim=4, out_dim=10 if source_function == 'ratio' else 11, **kwargs)
        if vector_potential and isinstance(self.encoding, HashGridEncoding):
            warnings.warn('vector_potential with a hash_grid encoding: B = curl A is piecewise '
                          'constant and jumps at every grid-cell face.', UserWarning, stacklevel=2)
        self._configure_line_heads(line_ids, instrument_lines)

    def forward(self, x, instrument_id=None, line_id=None):
        return self._line_forward(x, instrument_id=instrument_id, line_id=line_id)


class MESphericalSirenModel(SirenModel, _BaseMESphericalModel, _LineAtmospheres):

    def __init__(self, vector_potential=False, b_sinh_scale=None,
                 v_sinh_scale=None, source_function='independent', line_ids=None,
                 instrument_lines=None, differential_rotation=True, seconds_per_dt=3600.0, **kwargs):
        _BaseMESphericalModel.__init__(
            self, vector_potential=vector_potential,
            b_sinh_scale=b_sinh_scale, v_sinh_scale=v_sinh_scale,
            source_function=source_function, differential_rotation=differential_rotation,
            seconds_per_dt=seconds_per_dt,
        )
        SirenModel.__init__(self, in_dim=4, out_dim=10 if source_function == 'ratio' else 11, **kwargs)
        self._configure_line_heads(line_ids, instrument_lines)

    def forward(self, x, instrument_id=None, line_id=None):
        return self._line_forward(x, instrument_id=instrument_id, line_id=line_id)


def jacobian(output, coords):
    jac_matrix = [torch.autograd.grad(output[:, i], coords,
                                      grad_outputs=torch.ones_like(output[:, i]).to(output),
                                      retain_graph=True, create_graph=True, allow_unused=True)[0]
                  for i in range(output.shape[1])]
    return torch.stack(jac_matrix, dim=1)


class NormalizationModule(nn.Module):

    def __init__(self, asinh_alphas=None, stokes_scales=None):
        super().__init__()

        if stokes_scales is not None:
            if asinh_alphas is not None:
                raise ValueError('Use either stokes_scales or asinh_alphas, not both.')
            if isinstance(stokes_scales, dict):
                stokes_scales = [stokes_scales[k] for k in ('I', 'Q', 'U', 'V')]
            stokes_scales = torch.as_tensor(stokes_scales, dtype=torch.float32)
            if (stokes_scales.numel() != 4 or not torch.isfinite(stokes_scales).all()
                    or not (stokes_scales > 0).all()):
                raise ValueError('stokes_scales must contain four finite positive I/Q/U/V scales.')
            stokes_scales = stokes_scales.reshape(4, 1)
        self.register_buffer('stokes_scales', stokes_scales)

        if isinstance(asinh_alphas, dict):
            asinh_alphas = [asinh_alphas[k] for k in ('Q', 'U', 'V')]
        elif isinstance(asinh_alphas, (float, int)):
            asinh_alphas = [asinh_alphas] * 3

        if asinh_alphas is not None:
            if len(asinh_alphas) != 3:
                raise ValueError('asinh_alphas must contain the Q, U, and V transition scales')
            if any(not math.isfinite(alpha) or alpha <= 0 for alpha in asinh_alphas):
                raise ValueError('asinh_alphas must be finite and strictly positive')
            asinh_alphas = torch.tensor(asinh_alphas, dtype=torch.float32).reshape(1, 3, 1)

        self.register_buffer('asinh_alphas', asinh_alphas)

    def forward(self, stokes):
        if self.stokes_scales is not None:
            return stokes / self.stokes_scales
        stokes_i = stokes[..., 0:1, :]
        stokes_q = stokes[..., 1:2, :]
        stokes_u = stokes[..., 2:3, :]
        stokes_v = stokes[..., 3:4, :]

        if self.asinh_alphas is not None:
            polarization = torch.cat([stokes_q, stokes_u, stokes_v], dim=-2)
            polarization = torch.asinh(polarization / self.asinh_alphas) / torch.asinh(1 / self.asinh_alphas)
            stokes_q, stokes_u, stokes_v = polarization.split(1, dim=-2)

        return torch.cat([stokes_i, stokes_q, stokes_u, stokes_v], dim=-2)


class VelocityCorrectionModel(MLPModel):

    def __init__(self, **kwargs):
        super().__init__(in_dim=1, out_dim=1, dim=16, n_layers=3,
                         encoding_config={'type': 'identity'}, **kwargs)

    def forward(self, x):
        return super().forward(x) * 1e3


class LimbCorrectionModel(MLPModel):

    def __init__(self, **kwargs):
        super().__init__(in_dim=1, out_dim=4, dim=16, n_layers=3,
                         encoding_config={'type': 'identity'}, **kwargs)
        with torch.no_grad():
            self.out_layer.weight[3].zero_()
            self.out_layer.bias[3] = torch.logit(torch.tensor(0.99))

    def forward(self, mu):
        x = super().forward(mu)
        return {
            'c_b0': torch.sigmoid(x[..., 0:1]),
            'c_b1': torch.sigmoid(x[..., 1:2]),
            'c_vdop': x[..., 2:3] * 100,
            'filling_factor': torch.sigmoid(x[..., 3:4]),
        }
