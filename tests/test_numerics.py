import json
from types import SimpleNamespace

import pytest
import torch
from _training_helpers import _module


def attach_report_directory(module, directory):
    module._trainer = SimpleNamespace(default_root_dir=str(directory), checkpoint_callback=None,
                                      global_step=12, global_rank=2)


def test_bad_gradients_are_reported_without_clipping_or_updating(tmp_path):
    module = _module(None)
    attach_report_directory(module, tmp_path)
    optimizer = module.configure_optimizers()['optimizer']
    parameter = module.parameter_model.out_layer.weight
    original = parameter.detach().clone()
    parameter.grad = torch.ones_like(parameter)
    parameter.grad[0, 0] = float('nan')
    original_grad = parameter.grad.clone()
    with pytest.raises(RuntimeError, match='optimizer update aborted'):
        module.configure_gradient_clipping(optimizer, .5, 'norm')
    torch.testing.assert_close(parameter, original)
    torch.testing.assert_close(parameter.grad, original_grad, equal_nan=True)
    assert len(optimizer.state) == 0
    report = json.loads((tmp_path / 'numerical_failures/rank2-step12-backward.json').read_text())
    assert report['gradients']['parameter_model.out_layer.weight']['nan'] == 1
    assert report['parameters']['parameter_model.out_layer.weight']['nonfinite'] == 0
