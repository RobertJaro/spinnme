"""Shared helpers for tests that inspect prepared profiles."""
import numpy as np


def frame_batch(frame, module=None):
    """All stored profiles of one frame in native pixel order, with geometry.

    A frame built on its own still owns its row files; inside a data module
    its rows are looked up in the instrument's interleaved store.
    """
    if module is None:
        paths, number, times = frame.row_files, 0, 1
    elif any(frame is dataset for dataset in module.valid_datasets):
        index = next(i for i, dataset in enumerate(module.valid_datasets) if dataset is frame)
        paths, number, times = module.stores['validation'][index], 0, 1
    else:
        store = module.stores['train'][frame.instrument_id]
        paths, times = store['paths'], len(store['frames'])
        number = next(n for n, i in enumerate(store['frames']) if module.train_datasets[i] is frame)
    arrays = {key: np.load(path)[number::times] for key, path in paths.items()}  # row r belongs to frame r % times
    rows = np.unique(arrays['pixel_index'], return_index=True)[1]  # pixel order, padding dropped
    return frame.sample(**{key: value[rows] for key, value in arrays.items()})


def store_files(module):
    return [str(path) for store in module.stores['train'].values() for path in store['paths'].values()] + [
        str(path) for paths in module.stores['validation'] for path in paths.values()]
