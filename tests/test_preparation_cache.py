from loader_helpers import frame_batch, store_files
import random

import numpy as np
import torch
from test_fits_observations import cube

from spinnme.data.cache import load_or_prepare_data_module


def configuration(path):
    dataset={'type': 'fits','data_path': str(path),'instrument_id': 'A',
                 'axis_order': ['stokes','wavelength','y','x'],'line_id': 'fe-i-6173'}
    return {'train_configs': [dataset],'valid_config': {**dataset,'sample_idx':0},
                'batch_size': 8,'num_workers': 0,'num_dataset_workers': 0}


paths = store_files


def test_prep_then_run_reuses_same_arrays_and_preserves_rng(tmp_path, capsys):
    path,_=cube(tmp_path)
    config=configuration(path)
    np.random.seed(31)
    random.seed(31)
    torch.manual_seed(31)
    np_state,py_state,torch_state=np.random.get_state(),random.getstate(),torch.get_rng_state()
    expected=(np.random.random(),random.random(),torch.rand(1))
    np.random.set_state(np_state)
    random.setstate(py_state)
    torch.set_rng_state(torch_state)
    first=load_or_prepare_data_module(config,tmp_path/'cache')
    assert not first.cache_reused
    actual=(np.random.random(),random.random(),torch.rand(1))
    assert actual[0:2] == expected[0:2]
    torch.testing.assert_close(actual[2],expected[2])
    stored=list((tmp_path/'cache').rglob('*.zarr'))
    second=load_or_prepare_data_module(config,tmp_path/'cache')
    assert second is first
    assert second.cache_reused
    assert paths(first) == paths(second)
    assert list((tmp_path/'cache').rglob('*.zarr')) == stored
    torch.testing.assert_close(frame_batch(first.train_datasets[0], first)['coords'],frame_batch(second.train_datasets[0], second)['coords'])
    torch.testing.assert_close(frame_batch(first.train_datasets[0], first)['stokes'],frame_batch(second.train_datasets[0], second)['stokes'])
    assert second.get_observations() == first.get_observations()
    output = capsys.readouterr().err
    assert 'Loading training data' in output
    assert 'Loading validation data' in output
    assert 'Writing stokes cache' not in output
    assert 'Indexing prepared observations' not in output


def test_rerun_skips_restore_and_explicit_reload_rebuilds(tmp_path, monkeypatch):
    from spinnme.data import cache

    path, _ = cube(tmp_path)
    config = configuration(path)
    first = load_or_prepare_data_module(config, tmp_path/'cache')

    def unexpected_restore(*args, **kwargs):
        raise AssertionError('Already loaded datamodule should be reused')

    monkeypatch.setattr(cache, '_restore', unexpected_restore)
    assert load_or_prepare_data_module(config, tmp_path/'cache') is first
    reloaded = load_or_prepare_data_module(config, tmp_path/'cache', reload=True)
    assert reloaded is not first
    assert not reloaded.cache_reused
    assert paths(reloaded) != paths(first)
    assert load_or_prepare_data_module(config, tmp_path/'cache') is reloaded


def test_follower_waits_instead_of_preparing_missing_cache(tmp_path, monkeypatch):
    from spinnme.data import cache

    path, _ = cube(tmp_path)
    config = configuration(path)
    monkeypatch.setenv('RANK', '1')

    def rank_zero_prepares(_):
        cache._load_or_prepare_data_module(config, tmp_path/'cache')

    monkeypatch.setattr(cache.time, 'sleep', rank_zero_prepares)
    restored = load_or_prepare_data_module(config, tmp_path/'cache', reload=True)
    assert restored.cache_reused
    assert len(list((tmp_path/'cache').glob('data-*'))) == 1


def test_preparation_seed_changes_cache_and_is_deterministic(tmp_path):
    path,_=cube(tmp_path)
    config=configuration(path)
    config['preparation_seed']=27
    first=load_or_prepare_data_module(config,tmp_path/'one')
    second=load_or_prepare_data_module(config,tmp_path/'two')
    torch.testing.assert_close(frame_batch(first.train_datasets[0], first)['stokes'],frame_batch(second.train_datasets[0], second)['stokes'])
    config['preparation_seed']=28
    third=load_or_prepare_data_module(config,tmp_path/'one',reload=True)
    assert first.cache_signature != third.cache_signature


def test_spawn_workers_prepare_and_read_same_profiles_as_serial(tmp_path):
    import shutil
    path, _ = cube(tmp_path)
    shutil.copy2(path, tmp_path/'second.fits')
    config = configuration(str(tmp_path/'*.fits'))
    serial = load_or_prepare_data_module(config, tmp_path/'serial')
    config.update(num_dataset_workers=2, num_workers=1)
    parallel = load_or_prepare_data_module(config, tmp_path/'parallel')
    assert len(parallel.train_datasets) == 2
    for expected, actual in zip(serial.train_datasets, parallel.train_datasets):
        torch.testing.assert_close(frame_batch(expected, serial)['stokes'], frame_batch(actual, parallel)['stokes'])
        torch.testing.assert_close(frame_batch(expected, serial)['coords'], frame_batch(actual, parallel)['coords'])
    # Exercise actual spawned training/validation workers.
    loader = parallel.train_dataloader()
    assert next(iter(loader))
    validation = parallel.val_dataloader()
    batch = next(iter(validation))
    expected = frame_batch(parallel.valid_dataset, parallel)['stokes']
    torch.testing.assert_close(batch['stokes'], expected[:len(batch['stokes'])], equal_nan=True)
    del loader, validation
