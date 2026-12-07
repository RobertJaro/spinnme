"""Import-safe training orchestration for the public CLI and Python API."""
from __future__ import annotations

import copy
import json
import os
import platform
import subprocess
import time
from datetime import UTC, datetime
from importlib import metadata
from pathlib import Path

import numpy as np
import torch
from pytorch_lightning import Trainer
from pytorch_lightning.callbacks import LambdaCallback, ModelCheckpoint
from pytorch_lightning.strategies import DDPStrategy
from pytorch_lightning.utilities import rank_zero_only

from spinnme.data.cache import load_or_prepare_data_module
from spinnme.distributed import is_primary_process
from spinnme.training.module import MESphericalModule
from spinnme.training.physics_regularization import build_spherical_collocation_domain, split_stokes_and_physics_config

TRAINER_OPTIONS = {
    'accelerator', 'devices', 'num_nodes', 'precision', 'limit_train_batches',
    'limit_val_batches', 'enable_progress_bar', 'enable_model_summary',
    'gradient_clip_val', 'deterministic', 'log_every_n_steps',
    'accumulate_grad_batches', 'check_val_every_n_epoch', 'val_check_interval',
    'num_sanity_val_steps', 'strategy',
}



def _logger(configuration, directory):
    configuration = copy.deepcopy(configuration or {})
    configuration.setdefault('project', 'spinnme')
    if configuration['project'] != 'spinnme':
        raise ValueError('logging.project must be spinnme.')
    configuration.setdefault('name', Path(directory).parent.name)
    mode = configuration.pop('mode', 'disabled')
    if mode == 'disabled':
        return False
    if mode not in ('offline', 'online'):
        raise ValueError('logging.mode must be disabled, offline, or online.')
    try:
        from pytorch_lightning.loggers import WandbLogger
    except ImportError as error:
        raise ImportError('Install spinnme[wandb] to enable Weights & Biases logging.') from error
    logger = WandbLogger(save_dir=str(directory), offline=mode == 'offline', **configuration)
    # Initialize before data preparation, whose diagnostics use an active run.
    _ = logger.experiment
    return logger



@rank_zero_only
def _write_manifest(path, manifest):
    if not is_primary_process():
        return
    temporary = path.with_suffix('.json.tmp')
    temporary.write_text(json.dumps(manifest, indent=2, default=str, allow_nan=False))
    temporary.replace(path)


def _environment():
    versions = {}
    for package in ('spinnme', 'torch', 'pytorch-lightning', 'numpy', 'astropy', 'sunpy'):
        try:
            versions[package] = metadata.version(package)
        except metadata.PackageNotFoundError:
            versions[package] = None
    source = Path(__file__).resolve().parents[3]
    revision, dirty = None, None
    try:
        revision = subprocess.run(['git', 'rev-parse', 'HEAD'], cwd=source, capture_output=True,
                                  text=True, check=True, timeout=3).stdout.strip()
        dirty = bool(subprocess.run(['git', 'status', '--porcelain'], cwd=source, capture_output=True,
                                    text=True, check=True, timeout=3).stdout.strip())
    except (OSError, subprocess.SubprocessError):
        pass
    return {'python': platform.python_version(), 'platform': platform.platform(), 'versions': versions,
            'git_revision': revision, 'git_dirty': dirty,
            'hardware': {'cpu_count': os.cpu_count(), 'cuda_available': torch.cuda.is_available(),
                         'cuda_version': torch.version.cuda,
                         'gpus': [torch.cuda.get_device_name(index) for index in range(torch.cuda.device_count())]}}


def _resume_configuration(config, resolved_path):
    """Compare scientific settings before replacing a run's resolved YAML."""
    from spinnme.configuration import config_hash, read_config
    if not resolved_path.is_file():
        raise FileNotFoundError(f'Cannot validate resume settings: {resolved_path} does not exist.')
    def scientific(configuration):
        selected = {key: copy.deepcopy(configuration.get(key)) for key in
                    ('data', 'instrument', 'model', 'normalization', 'stokes_loss', 'weights', 'physics')}
        # Diagnostic selections do not alter the fitted model or training loss.
        if selected['data'] is not None:
            selected['data'].pop('valid_config', None)
        runtime = TRAINER_OPTIONS | {'epochs', 'max_steps', 'compile_config', 'plot_validation', 'metric_log_interval'}
        selected['training'] = {key: value for key, value in configuration.get('training', {}).items()
                                if key not in runtime}
        return selected
    if config_hash(scientific(read_config(resolved_path))) != config_hash(scientific(config)):
        raise ValueError('Resume changes scientific/data/objective configuration. Use a fresh output directory.')


def _input_inventory(data_module):
    observations = (data_module.get_observations() if hasattr(data_module, 'get_observations')
                    else getattr(data_module, 'observations', []))
    paths = set()
    for row in observations:
        paths.update(row.get('source_paths', row.get('metadata', {}).get('source_paths', [])))
    return [{'path': value} for value in sorted(paths)]


def resolve_hash_grid_time(model_config, datasets):
    """Fill hash-grid time bounds and finest temporal resolution from the data.

    Bounds span the earliest and latest training times (including raster
    per-pixel offsets). The peak temporal resolution defaults to one cell per
    cadence interval, so for a regular sequence every acquisition falls on a
    time node of that level; with acquisitions at cell centres instead, the
    alternating node pattern would be invisible to the data. Explicit settings
    are kept. Resolved values are stored with the model so snapshots reproduce
    the same normalization.
    """
    model_config = copy.deepcopy(model_config or {})
    encoding = model_config.get('encoding_config') or {}
    if str(encoding.get('type', '')).lower() != 'hash_grid':
        return model_config
    if callable(datasets):  # Read the training data only for hash grids.
        datasets = datasets()
    times, lower, upper = [], [], []
    for dataset in datasets:
        times.append(float(dataset.normalized_time))
        start, end = getattr(dataset, 'physics_bounds', {}).get(
            'normalized_time_range', (dataset.normalized_time, dataset.normalized_time))
        lower.append(float(start))
        upper.append(float(end))
    if not times:
        raise ValueError('hash_grid time bounds require at least one training dataset.')
    unique = sorted(set(times))
    cadence = float(np.median(np.diff(unique))) if len(unique) > 1 else 0.0
    encoding = dict(encoding)
    if 'time_bounds' not in encoding:
        encoding['time_bounds'] = [min(lower), max(upper)]
    if 'temporal_resolution' not in encoding:
        span = encoding['time_bounds'][1] - encoding['time_bounds'][0]
        steps = max(1, int(round(span / cadence))) if cadence > 0 else 2
        encoding['temporal_resolution'] = [min(2, steps), steps]
        encoding.setdefault('fine_temporal_resolution', min(4, steps))
    model_config['encoding_config'] = encoding
    return model_config

def run(config, profile=False, reload=False):
    """Prepare data, train for a finite budget, and save ``inversion.pme``.

    A run whose output directory already holds ``last.ckpt`` continues from that
    checkpoint; its scientific settings must match the saved ``resolved.yaml``.
    Logging is disabled unless explicitly configured. Returns
    ``(module, data_module, trainer)`` for callers that need in-memory results.
    """
    from spinnme.configuration import config_hash, training_budget, write_config
    from spinnme.snapshots import save_snapshot

    primary = is_primary_process()
    config = copy.deepcopy(config)
    output = Path(config.get('path', config.get('output', 'results'))).expanduser()
    work = Path(config.get('work_path', output / 'cache')).expanduser()
    training = copy.deepcopy(config.get('training', {}))
    epochs, max_steps = training_budget(training)
    training.pop('epochs', None)
    training.pop('max_steps', None)
    checkpoint_path = output / 'last.ckpt'
    resume = checkpoint_path.is_file()
    if resume:
        _resume_configuration(config, output / 'resolved.yaml')
    output.mkdir(parents=True, exist_ok=True)
    work.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    manifest_path = output / 'run_manifest.json'
    manifest = {'schema_version': 1, 'status': 'preparing',
                'started_utc': datetime.now(UTC).isoformat(),
                'config_hash': config_hash(config),
                'budget': {'epochs': epochs, 'max_steps': max_steps}, 'resume': resume,
                'environment': _environment() if primary else None, 'inputs': []}
    _write_manifest(manifest_path, manifest)
    if primary:
        write_config(config, output / 'resolved.yaml')
    try:
        logger = _logger(config.get('logging'), work) if primary else False
        if logger:
            logger.log_hyperparams(config)
        data_module = load_or_prepare_data_module(copy.deepcopy(config['data']), work_directory=str(work), reload=reload)
        manifest['preparation'] = {'cache_signature': getattr(data_module, 'cache_signature', None),
                                   'cache_reused': getattr(data_module, 'cache_reused', False),
                                   'cache_manifest': str(getattr(data_module, 'cache_manifest', ''))}
        if primary:
            manifest['inputs'] = _input_inventory(data_module)
        manifest['status'] = 'training'
        _write_manifest(manifest_path, manifest)
        trainer_options = {key: training.pop(key) for key in list(training) if key in TRAINER_OPTIONS}
        weights_config, physics_config = split_stokes_and_physics_config(
            copy.deepcopy(config.get('weights', {})), copy.deepcopy(config.get('physics')))
        physics_domain = None
        if physics_config is not None:
            physics_domain = build_spherical_collocation_domain(
                data_module.train_datasets, data_module.Rs_per_ds,
                physics_config.get('radius_range_Rs'))
        module = MESphericalModule(
            image_shape=data_module.image_shape, wavelength_config=data_module.wavelength_config,
            model_config=resolve_hash_grid_time(config.get('model', {}), lambda: data_module.train_datasets),
            instrument_config=copy.deepcopy(config.get('instrument', [])),
            normalization_config=copy.deepcopy(config.get('normalization', {})),
            stokes_loss_config=copy.deepcopy(config.get('stokes_loss', {})),
            physics_config=physics_config, physics_domain=physics_domain,
            Rs_per_ds=data_module.Rs_per_ds, seconds_per_dt=data_module.seconds_per_dt,
            gauss_per_dB=data_module.gauss_per_dB, weights_config=weights_config, **training)

        @rank_zero_only
        def persist(*args, **kwargs):
            save_snapshot(module, data_module, config, output / 'inversion.pme')

        callbacks = [ModelCheckpoint(dirpath=str(output), save_last=True),
                     LambdaCallback(on_validation_epoch_end=persist)]
        profiler = None
        if profile:
            from spinnme.training.diagnostics import training_diagnostics
            profiler, monitor = training_diagnostics(str(output / 'profiling'))
            callbacks.append(monitor)
        options = {'accelerator': 'auto', 'devices': 'auto', 'num_sanity_val_steps': 0,
                       'gradient_clip_val': .5, 'use_distributed_sampler': False,
                       'check_val_every_n_epoch': 1}
        options.update(trainer_options)
        if options.get('check_val_every_n_epoch') is None and 'val_check_interval' not in options:
            raise ValueError('val_check_interval is required when check_val_every_n_epoch is null.')
        # Separate line/instrument branches need unused-parameter detection in DDP.
        devices = options.get('devices')
        device_count = (len(devices) if isinstance(devices, (list, tuple)) else
                        devices if isinstance(devices, int) else max(1, torch.cuda.device_count()))
        if 'strategy' not in options and (int(options.get('num_nodes', 1)) > 1 or device_count > 1):
            options['strategy'] = DDPStrategy(find_unused_parameters=True)
        trainer = Trainer(max_epochs=epochs, max_steps=max_steps, logger=logger,
                          callbacks=callbacks, profiler=profiler, **options)
        trainer.fit(module, data_module, ckpt_path=str(checkpoint_path) if resume else None)
        # Validation may not coincide with max_steps. All ranks participate in
        # Lightning's strategy-aware save; final resume and inference state agree.
        trainer.save_checkpoint(str(checkpoint_path))
        persist()
        manifest.update(status='complete', completed_utc=datetime.now(UTC).isoformat(),
                        elapsed_seconds=time.perf_counter() - started, steps=int(trainer.global_step))
        _write_manifest(manifest_path, manifest)
        return module, data_module, trainer
    except BaseException as error:
        manifest.update(status='failed', completed_utc=datetime.now(UTC).isoformat(),
                        elapsed_seconds=time.perf_counter() - started,
                        error={'type': type(error).__name__, 'message': str(error)})
        _write_manifest(manifest_path, manifest)
        raise
