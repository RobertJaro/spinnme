from types import SimpleNamespace
from unittest.mock import Mock

import torch
from _training_helpers import _module

from spinnme.training.metrics import TrainingMetricWindow


def test_window_detaches_and_averages_in_one_collective(monkeypatch):
    import spinnme.training.metrics as metrics_module
    window = TrainingMetricWindow()
    leaf = torch.tensor(2., requires_grad=True)
    window.add({'loss': leaf.square(), 'weights.I': torch.tensor(1.)})
    window.add({'weights.I': torch.tensor(1.), 'loss': leaf * 4})
    assert window.total.grad_fn is None
    monkeypatch.setattr(metrics_module.dist, 'is_initialized', lambda: True)
    calls = []
    def reduce(packed, op):
        calls.append(packed.clone())
        # A second rank contributes two batches, losses 10 and 14.
        packed.add_(torch.tensor([24., 2., 2.]))
    monkeypatch.setattr(metrics_module.dist, 'all_reduce', reduce)
    result = window.drain()
    assert len(calls) == 1
    assert result['loss'] == 9
    assert result['weights.I'] == 1
    assert window.count == 0
    assert window.drain() == {}


def test_module_logs_only_at_interval_and_flushes_short_epoch(monkeypatch):
    module = _module(None)
    module.metric_log_interval = 2
    monkeypatch.setattr(module, 'optimizers', lambda: SimpleNamespace(param_groups=[{'lr': .001}]))
    logger = Mock()
    monkeypatch.setattr(module, 'log_dict', logger)
    for i in range(3):
        module.on_train_batch_end({'loss': torch.tensor(float(i + 1)), 'weights.I': torch.tensor(1.)}, {}, i)
        assert logger.call_count == (i + 1) // 2
    assert logger.call_args.args[0]['train.loss'] == 1.5
    assert logger.call_args.kwargs['sync_dist'] is False
    module.on_train_epoch_end()
    assert logger.call_count == 2
    assert logger.call_args.args[0]['train.loss'] == 3
    assert logger.call_args.kwargs['on_epoch'] is True
    module.on_train_epoch_end()
    assert logger.call_count == 2
