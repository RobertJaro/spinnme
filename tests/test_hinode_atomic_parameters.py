"""Physical levels and independently tabulated Zeeman patterns for Hinode/SP."""

import numpy as np
import pytest
from astropy import units as u

from spinnme.configuration import read_config
from spinnme.instruments.lines import SPECTRAL_LINES, resolve_instrument_line
from spinnme.forward.atmosphere import MEAtmosphere


@pytest.mark.parametrize('line_id,center,expected', [
    ('fe-i-6301', 6301.5012, {'j_low': 2., 'j_up': 2., 'g_low': 11 / 6, 'g_up': 1.5}),
    ('fe-i-6302', 6302.4931, {'j_low': 1., 'j_up': 0., 'g_low': 2.49, 'g_up': 0.}),
])
def test_hinode_preset_resolves_physical_levels(line_id, center, expected):
    config = read_config('hinode/sp')
    instrument = next(row for row in config['instrument'] if row['line_id'] == line_id)
    dataset = next(row for row in config['data']['train_configs'] if row['line_id'] == line_id)
    assert dataset['wavelength_center'] == center
    resolved, atomic = resolve_instrument_line(
        instrument, {'wavelength_center': dataset['wavelength_center'] * u.AA})
    assert resolved == line_id
    assert atomic == expected


@pytest.mark.parametrize('line_id,expected', [
    ('fe-i-6301', {
        'b': ([7 / 6, 3 / 2, 11 / 6, 13 / 6], [.2, .3, .3, .2]),
        'p': ([-2 / 3, -1 / 3, 0, 1 / 3, 2 / 3], [.4, .1, 0, .1, .4]),
        'r': ([-13 / 6, -11 / 6, -3 / 2, -7 / 6], [.2, .3, .3, .2]),
    }),
    ('fe-i-6302', {'b': ([2.49], [1.]), 'p': ([0.], [1.]), 'r': ([-2.49], [1.])}),
])
def test_hinode_full_zeeman_patterns(line_id, expected):
    atmosphere = MEAtmosphere(**SPECTRAL_LINES[line_id]).double()
    for component, (splittings, strengths) in expected.items():
        indices = [i for i, (name, _) in enumerate(atmosphere._transitions) if name == component]
        actual_strengths = [float(atmosphere.zeeman_strength_lookup[atmosphere._transitions[i][1]])
                            for i in indices]
        np.testing.assert_allclose(atmosphere._transition_splittings[indices], splittings, atol=3e-7)
        np.testing.assert_allclose(actual_strengths, strengths, atol=2e-8)
        np.testing.assert_allclose(sum(actual_strengths), 1., atol=3e-8)
        effective_g = 5 / 3 if line_id == 'fe-i-6301' else 2.49
        centroid = np.dot(splittings, actual_strengths)
        np.testing.assert_allclose(centroid, {'b': effective_g, 'p': 0., 'r': -effective_g}[component],
                                   atol=5e-8)
