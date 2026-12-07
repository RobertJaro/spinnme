"""Compiler capture/autograd regressions; SPINNME_TEST_INDUCTOR=1 tests native kernels."""
import os

import pytest
import torch
from _training_helpers import physical_inputs

from spinnme.instruments.hmi.wavelengths import HMI_WAVELENGTH_CENTER
from spinnme.forward.atmosphere import MEAtmosphere
from spinnme.instruments.hmi.atmosphere import HMIMEAtmosphere


@pytest.fixture(scope='module')
def compiled_solver():
    # The default exercises full graph capture and compiled autograd without
    # requiring a C++ toolchain on every developer machine. CI/GPU benchmarks
    # can exercise actual Inductor kernels with the environment flag.
    backend = 'inductor' if os.environ.get('SPINNME_TEST_INDUCTOR') == '1' else 'aot_eager'
    return torch.compile(MEAtmosphere._solve_profiles, backend=backend, fullgraph=True)


@pytest.mark.parametrize('dtype', [torch.float32, torch.float64])
def test_compiled_synthesis_values_gradients_and_changing_batch_size(monkeypatch, compiled_solver, dtype):
    import spinnme.forward.atmosphere as atmosphere_module
    monkeypatch.setattr(atmosphere_module, 'compiled_profile_solver', lambda mode: compiled_solver)
    atmosphere = HMIMEAtmosphere(wavelength_center=HMI_WAVELENGTH_CENTER).to(dtype)
    for size in (4, 7):
        parameters, grid = physical_inputs(size, 9, 'cpu', dtype)
        atmosphere._compile_solver_mode = None
        expected = atmosphere(wavelength_grid=grid, **parameters)
        expected_grad = torch.autograd.grad(sum(x.square().sum() for x in expected), tuple(parameters.values()))
        atmosphere._compile_solver_mode = 'default'
        actual = atmosphere(wavelength_grid=grid, **parameters)
        actual_grad = torch.autograd.grad(sum(x.square().sum() for x in actual), tuple(parameters.values()))
        for a, b in zip((*actual, *actual_grad), (*expected, *expected_grad)):
            torch.testing.assert_close(a, b, rtol=3e-4 if dtype == torch.float32 else 1e-9,
                                       atol=1e-7 if dtype == torch.float32 else 1e-11)
