"""Interleaved profile stores, runtime loader options and lightweight cache reloads."""
from loader_helpers import frame_batch

import numpy as np
import pytest
import torch

from spinnme.data import cache
from test_hinode_slits import scan, config


def test_hinode_lines_and_validation_keep_spectra_and_timing(tmp_path):
    folder = scan(tmp_path)
    c = config(folder, tmp_path)['data']
    c.update(num_workers=0)
    dm = cache.load_or_prepare_data_module(c, tmp_path/'cache')
    one, two = dm.train_datasets
    assert set(dm.stores['train']) == {one.instrument_id, two.instrument_id}
    pixels = np.arange(12)
    for ds in (one, two, dm.valid_dataset):
        batch = frame_batch(ds, dm)
        assert batch['stokes'].shape == (12, 4, ds.num_wl)
        np.testing.assert_array_equal(batch['stokes'][:, 0, 0], 101 + pixels % 3)
        np.testing.assert_allclose(batch['coords'][:, 3], (pixels % 3)*4/ds.seconds_per_dt)
    # Training rows are stored shuffled, validation rows in native raster order.
    validation = next(iter(dm.val_dataloader()))
    np.testing.assert_array_equal(validation['stokes'][:, 0, 0], np.tile([101, 102, 103], 4))
    training = next(iter(dm.train_dataloader()))
    assert {key: len(value['stokes']) for key, value in training.items()} == {one.instrument_id: 6, two.instrument_id: 6}
    expected = {ds.ds_id: frame_batch(ds, dm) for ds in (one, two, dm.valid_dataset)}
    for path in folder.glob('*.fits'):
        path.unlink()
    cache._LOADED_MODULES.clear()
    restored = cache.load_or_prepare_data_module(c, tmp_path/'cache')
    for ds in (*restored.train_datasets, restored.valid_dataset):
        torch.testing.assert_close(frame_batch(ds, restored)['stokes'], expected[ds.ds_id]['stokes'])
        torch.testing.assert_close(frame_batch(ds, restored)['coords'], expected[ds.ds_id]['coords'])


def test_multiple_validation_frames_reload(tmp_path):
    folder = scan(tmp_path)
    c = config(folder, tmp_path)['data']
    c['num_workers'] = 0
    single = {**c, 'valid_config': c['valid_config'][0]}
    cache.load_or_prepare_data_module(single, tmp_path/'cache')
    with pytest.raises(ValueError, match='--reload'):
        cache.load_or_prepare_data_module(c, tmp_path/'cache')
    prepared = cache.load_or_prepare_data_module(c, tmp_path/'cache', reload=True)
    assert len(prepared.valid_datasets) == 2
    assert prepared.valid_dataset is prepared.valid_datasets[0]
    for path in folder.glob('*.fits'):
        path.unlink()
    cache._LOADED_MODULES.clear()
    restored = cache.load_or_prepare_data_module(c, tmp_path/'cache')
    assert restored.cache_reused
    assert len(restored.valid_datasets) == 2
    assert len([row for row in restored.observations if row['role'] == 'validation']) == 2
    for expected, actual in zip(prepared.valid_datasets, restored.valid_datasets):
        torch.testing.assert_close(frame_batch(actual, restored)['stokes'], frame_batch(expected, prepared)['stokes'])
        torch.testing.assert_close(frame_batch(actual, restored)['coords'], frame_batch(expected, prepared)['coords'])
    batches = list(restored.val_dataloader())
    assert {batch['instrument_id'] for batch in batches} == {'HINODE_6301', 'HINODE_6302'}
    assert {int(batch['validation_index'][0]) for batch in batches} == {0, 1}
