"""Passband quadrature and reuse in spherical observations."""

import numpy as np
import pytest
import torch
from _training_helpers import physical_inputs
from astropy import units as u
from scipy.integrate import trapezoid

from spinnme.instruments.phi.atmosphere import PHIMEAtmosphere
from spinnme.forward.spectral_response import InstrumentSpectralResponse


@pytest.mark.parametrize('config', [
    {'type': 'gaussian', 'fwhm': .08, 'unit': 'Angstrom', 'samples': 7},
    {'type': 'airy', 'fwhm': .106, 'free_spectral_range': 3.01, 'unit': 'Angstrom', 'samples': 161},
])
def test_integration_matches_explicit_monochromatic_sum_and_gradients(config):
    response = InstrumentSpectralResponse(config).double()
    samples = response(4, 6)
    parameters, grid = physical_inputs(4, 6, 'cpu', torch.float64)
    atmosphere = PHIMEAtmosphere(wavelength_center=6173.3433 * u.AA).double()
    actual = atmosphere(wavelength_grid=grid, **parameters, **samples)
    manual = [torch.zeros_like(grid) for _ in range(4)]
    for i in range(samples['spectral_offsets'].shape[-1]):
        components = atmosphere(wavelength_grid=grid + samples['spectral_offsets'][..., i], **parameters)
        for channel, value in enumerate(components):
            manual[channel] = manual[channel] + value * samples['spectral_weights'][..., i]
    for left, right in zip(actual, manual):
        torch.testing.assert_close(left, right, atol=1e-12, rtol=1e-10)
    actual_grad = torch.autograd.grad(sum(v.square().sum() for v in actual), tuple(parameters.values()), retain_graph=True)
    manual_grad = torch.autograd.grad(sum(v.square().sum() for v in manual), tuple(parameters.values()))
    for left, right in zip(actual_grad, manual_grad):
        torch.testing.assert_close(left, right, atol=1e-11, rtol=1e-9)
    # One global response supports different observation wavelength counts.
    assert response(3, 11)['spectral_offsets'].shape == (3, 11, config['samples'])


def test_nominal_phi_airy_matches_dense_single_order_integral():
    # Independent uniform-grid reference, including line absorption in the
    # passband wings (the +/-300 mA continuum channel also needs convolution).
    x = np.linspace(-1.505, 1.505, 100001)
    transmission = 1 / (1 + (np.sin(np.pi * x / 3.01) / np.sin(np.pi * .106 / (2 * 3.01))) ** 2)
    area = trapezoid(transmission, x)
    previous = None
    for samples in (161, 321):
        response = InstrumentSpectralResponse({'type': 'airy', 'fwhm': .106,
            'free_spectral_range': 3.01, 'unit': 'Angstrom', 'samples': samples})
        offsets = response.offsets.numpy()[0] / 1e-10
        weights = response.weights.numpy()[0]
        assert np.all(weights > 0)
        np.testing.assert_allclose(weights.sum(), 1, atol=1e-7)
        np.testing.assert_allclose(offsets, -offsets[::-1], atol=1e-7)
        assert np.max(np.abs(offsets)) < 1.505
        values = []
        for shift in (0, -.14, .14, -.3, .3, .7):
            reference = trapezoid(transmission * np.exp(-((x - shift) / .03) ** 2), x) / area
            actual = np.sum(weights * np.exp(-((offsets - shift) / .03) ** 2))
            np.testing.assert_allclose(actual, reference, atol=1e-6, rtol=1e-5)
            values.append(actual)
        if previous is not None:
            np.testing.assert_allclose(values, previous, atol=1e-6, rtol=1e-5)
        previous = values


def test_tabulated_per_filter_profiles_and_continuum_are_normalized():
    response = InstrumentSpectralResponse({'type': 'tabulated', 'unit': 'mAngstrom',
        'offsets': [-20, 0, 20], 'weights': [[1, 2, 1], [1, 1, 1]], 'continuum_weights': [0, 1]})
    values = response(5, 2)
    torch.testing.assert_close(values['spectral_weights'].sum(-1) + values['continuum_weights'], torch.ones(5, 2))
    torch.testing.assert_close(values['spectral_offsets'][0, 0], torch.tensor([-2e-12, 0., 2e-12]))
    with pytest.raises(ValueError, match='observation has'):
        response(5, 6)


@pytest.mark.parametrize('line_id', ['fe-i-6301', 'fe-i-6302'])
def test_hinode_preset_response_matches_dense_gaussian_convolution(tmp_path, line_id):
    from spinnme.configuration import resolve_config
    from spinnme.instruments.lines import SPECTRAL_LINES
    from spinnme.forward.atmosphere import MEAtmosphere

    config = resolve_config('hinode/sp', input_path='unused', output=str(tmp_path/'run'))
    instrument = next(entry for entry in config['instrument'] if entry['line_id'] == line_id)
    response = InstrumentSpectralResponse(instrument['spectral_response']).double()
    atmosphere = MEAtmosphere(**SPECTRAL_LINES[line_id]).double()
    parameters, _ = physical_inputs(8, 29, 'cpu', torch.float64)
    parameters['vmac'] = torch.linspace(950, 3500, 8, dtype=torch.float64)[:, None].requires_grad_()
    parameters['b_field'] = parameters['b_field'] * 2.5  # through 5 kG
    grid = torch.linspace(-.30, .30, 29, dtype=torch.float64)[None].expand(8, -1)*1e-10
    actual = torch.stack(atmosphere(wavelength_grid=grid, **parameters, **response(8, 29)), dim=-2)

    # Independent, uniformly sampled convolution of the emergent Stokes spectra.
    sigma = .0248e-10 / np.sqrt(8*np.log(2))
    offsets = torch.linspace(-6*sigma, 6*sigma, 601, dtype=torch.float64)
    weights = torch.exp(-.5*(offsets/sigma).square())
    weights[[0, -1]] *= .5  # trapezoidal integration
    weights /= weights.sum()
    with torch.no_grad():
        dense_grid = (grid[..., None] + offsets).reshape(8, -1)
        dense = atmosphere(wavelength_grid=dense_grid, **parameters)
        expected = torch.stack([(value.reshape(8, 29, -1)*weights).sum(-1) for value in dense], dim=-2)
        monochromatic = torch.stack(atmosphere(wavelength_grid=grid, **parameters), dim=-2)
    torch.testing.assert_close(actual, expected, atol=2e-6, rtol=0)
    assert (actual-monochromatic).abs().max() > 1e-4
    gradients = torch.autograd.grad(actual.square().sum(), tuple(parameters.values()))
    assert all(torch.isfinite(value).all() for value in gradients)
