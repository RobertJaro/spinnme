"""Supported optimizer selection, parameter coverage, schedules and resume guards."""
import pytest
import torch

from spinnme.training.module import MESphericalModule
from spinnme.training.soap import SOAP


def _module(model_type='mlp', optimizer_config=None):
    return MESphericalModule(
        image_shape=(1, 1), wavelength_config={}, instrument_config=[],
        gauss_per_dB=1000, Rs_per_ds=1, seconds_per_dt=36000,
        model_config={'type': model_type, 'dim': 8, 'n_layers': 3},
        lr_params={'start': .001, 'end': .0001, 'iterations': 10},
        optimizer_config=optimizer_config,
    )


@pytest.mark.parametrize('model_type', ['mlp', 'siren'])
@pytest.mark.parametrize('optimizer_type', ['soap', 'adamw'])
def test_optimizer_covers_trainable_parameters_once(model_type, optimizer_type):
    module = _module(model_type, {'type': optimizer_type})
    module.velocity_correction_models['test'] = torch.nn.Linear(2, 1)
    module.parameter_model.in_layer.requires_grad_(False)
    optimizer = module.configure_optimizers()['optimizer']
    actual = [id(p) for group in optimizer.param_groups for p in group['params']]
    assert len(actual) == len(set(actual))
    assert set(actual) == {id(p) for p in module.parameters() if p.requires_grad}


@pytest.mark.parametrize('optimizer_type', ['soap', 'adamw'])
def test_default_optimizer_and_schedule(optimizer_type):
    assert isinstance(_module().configure_optimizers()['optimizer'], SOAP)
    setup = _module(optimizer_config={'type': optimizer_type}).configure_optimizers()
    optimizer = setup['optimizer']
    scheduler = setup['lr_scheduler']['scheduler']
    assert all(group['weight_decay'] == 0 for group in optimizer.param_groups)
    for _ in range(15):
        optimizer.step()
        scheduler.step()
    assert [group['lr'] for group in optimizer.param_groups] == pytest.approx([.0001])
