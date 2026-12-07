"""Render validation figures through the trainer logger, without a W&B service."""
from loader_helpers import frame_batch
from pathlib import Path
from types import SimpleNamespace

import matplotlib.pyplot as plt
import numpy as np
import pytest
import torch
from _training_helpers import _module, _physical_batch
from PIL import Image
from pytorch_lightning import Trainer
from pytorch_lightning.loggers import WandbLogger
from torch.utils.data import DataLoader

from spinnme.training.module import MESphericalModule


class ImageRecorder(WandbLogger):
    """Exercise the WandbLogger contract without an optional W&B installation."""
    def __init__(self):
        self.images = []
        self.metrics = []

    @property
    def name(self):
        return 'validation-test'

    @property
    def version(self):
        return '0'

    @property
    def save_dir(self):
        return None

    def log_hyperparams(self, params):
        pass

    def log_metrics(self, metrics, step=None):
        self.metrics.append((metrics, step))

    def log_image(self, key, images, step=None, **kwargs):
        for path in images:
            with Image.open(path) as image:
                image.verify()
        self.images.append((key, step, [Path(path) for path in images]))

    def save(self):
        pass

    def finalize(self, status):
        pass


def validation_batch():
    batch = _physical_batch()['HMI']
    batch['instrument_id'] = 'HMI'
    batch['lin_idx'] = torch.tensor([0])
    batch['pix'] = torch.zeros(16, 2)
    return batch


@pytest.mark.parametrize('enabled', [True, False])
def test_validation_images_follow_interval_and_training_steps(tmp_path, enabled):
    config = _module().snapshot_init
    config['plot_validation'] = enabled
    config['instrument_config'][0].update(limb_correction=True, artifact_correction=True)
    module = MESphericalModule(**config)
    logger = ImageRecorder()
    trainer = Trainer(default_root_dir=tmp_path, accelerator='cpu', devices=1,
                      max_steps=4, max_epochs=-1, check_val_every_n_epoch=None,
                      val_check_interval=2, logger=logger, enable_checkpointing=False,
                      enable_model_summary=False, enable_progress_bar=False, num_sanity_val_steps=0)
    train = DataLoader([{'HMI': validation_batch()} for _ in range(4)], batch_size=None)
    valid = DataLoader([validation_batch()], batch_size=None)
    trainer.fit(module, train_dataloaders=train, val_dataloaders=valid)
    assert trainer.global_step == 4
    if enabled:
        expected = {'Parameter Overview', 'B', 'B_rtp', 'v', 'Limb Correction Factors',
                    'Artifact leakage and correction gate', 'Integrated Stokes vector - Comparison',
                    'Stokes profiles - Comparison'}
        for step in (2, 4):
            assert {key for key, value, _ in logger.images if value == step} == expected
        assert len(logger.images) == 2*len(expected)
        assert all(not path.exists() for _, _, paths in logger.images for path in paths)
    else:
        assert not logger.images
    assert module.val_outputs == []
    assert not plt.get_fignums()


def test_hinode_validation_plot_contains_both_native_line_windows(tmp_path, monkeypatch):
    from test_hinode_slits import config, scan
    from spinnme.data.module import SphericalDataModule

    settings = config(scan(tmp_path), tmp_path)
    settings['data']['num_workers'] = 0
    dm = SphericalDataModule(work_directory=str(tmp_path/'cache'), **settings['data'])
    module = MESphericalModule(image_shape=dm.image_shape, wavelength_config=dm.wavelength_config,
        instrument_config=settings['instrument'], gauss_per_dB=1000, Rs_per_ds=1, seconds_per_dt=3600,
        model_config={'type': 'mlp', 'dim': 4, 'n_layers': 1, 'encoding_config': {'type': 'identity'}})
    module._trainer = SimpleNamespace(global_step=2, sanity_checking=False, loggers=[ImageRecorder()])
    metrics, figures, parameter_lines = {}, [], []
    monkeypatch.setattr(module, 'log_dict', lambda values: metrics.update(values))
    monkeypatch.setattr(module, 'plot_parameter_overview',
                        lambda values: parameter_lines.append(module._validation_image_suffix))
    for name in ('plot_limb_correction', 'plot_stokes'):
        monkeypatch.setattr(module, name, lambda *args: None)
    monkeypatch.setattr(module, '_log_validation_image', lambda figure, name:
                        figures.append((figure, name + module._validation_image_suffix)))
    module.on_validation_epoch_start()
    # Two lines have different channel counts. Repeated batches emulate DDP.
    for index, batch in enumerate(dm.val_dataloader()):
        output = module.validation_step(batch, index)
        module.on_validation_batch_end(output, batch, index)
        module.on_validation_batch_end(output, batch, index)
    module.on_validation_epoch_end()
    assert {'valid.objective', 'valid.HINODE_6301.objective'} <= metrics.keys()
    assert parameter_lines == [' (HINODE_6302)', ' (HINODE_6301)']
    assert [name for _, name in figures] == ['B', 'B_rtp', 'v', 'Stokes profiles - Comparison']
    figure, name = figures[-1]
    assert len(figure.axes) == 24
    for column, instrument in ((0, 'HINODE_6301'), (3, 'HINODE_6302')):
        axis = figure.axes[column]
        assert instrument in axis.get_title()
        dataset = next(ds for ds in dm.valid_datasets if ds.instrument_id == instrument)
        wavelength = (dataset.wavelength_config['wavelength_center'] +
                      dataset.wavelength_config['wavelength_grid']).to_value('Angstrom')
        np.testing.assert_allclose(axis.lines[0].get_xdata(), wavelength, rtol=0, atol=1e-6)
        np.testing.assert_allclose(axis.lines[0].get_ydata(), frame_batch(dataset, dm)['stokes'][:, 0].mean(0))
    figure.savefig(tmp_path/'both-hinode-lines.png')
    assert not plt.fignum_exists(figure.number)
