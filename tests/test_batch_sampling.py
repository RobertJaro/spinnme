import numpy as np
import pytest
import torch

from spinnme.data import batches as data_loader
from spinnme.data.batches import ProfileStore, ShuffledBatches, TrainingBatches, interleave, read_rows


class Frame:
    def __init__(self, number):
        self.number = number

    def sample(self, stokes, pixel_index, time_offset=None):
        out = {'stokes': torch.from_numpy(stokes), 'pixel': torch.from_numpy(pixel_index.astype(np.int64)),
               'frame': torch.full((len(stokes),), self.number)}
        if time_offset is not None:
            out['time_offset'] = torch.from_numpy(time_offset)
        return out


def write_frames(directory, counts, offsets=()):
    frames = []
    for number, count in enumerate(counts):
        # The profile value encodes its origin: frame * 1000 + row.
        rows = {'stokes': np.full((count, 4, 2), number * 1000, np.float32) + np.arange(count, dtype=np.float32)[:, None, None],
                'pixel_index': np.arange(count, dtype=np.int32)}
        if number in offsets:
            rows['time_offset'] = np.full(count, .5, np.float32)
        frames.append({})
        for key, value in rows.items():
            frames[-1][key] = str(directory / f'frame{number}_{key}.npy')
            np.save(frames[-1][key], value)
    return frames


def store_paths(directory):
    return {key: str(directory / f'store_{key}.npy') for key in ('stokes', 'pixel_index', 'time_offset')}


def test_equal_frames_are_stacked_along_time_and_flattened(tmp_path):
    paths = interleave(write_frames(tmp_path, [50] * 6), store_paths(tmp_path))
    assert set(paths) == {'stokes', 'pixel_index'}
    # Row r holds row r // 6 of frame r % 6.
    assert np.array_equal(np.load(paths['pixel_index']), np.repeat(np.arange(50), 6))
    assert np.array_equal(np.load(paths['stokes'])[:, 0, 0], np.tile(np.arange(6), 50) * 1000 + np.repeat(np.arange(50), 6))


def test_shorter_frames_are_padded_by_repeating_their_rows(tmp_path, monkeypatch):
    monkeypatch.setattr(data_loader, 'BLOCK_BYTES', 4096)  # several merge blocks
    counts = [400, 100, 399, 7]
    paths = interleave(write_frames(tmp_path, counts, offsets={1}), store_paths(tmp_path), workers=3)
    pixel, stokes = np.load(paths['pixel_index']).reshape(400, 4), np.load(paths['stokes'])[:, 0, 0].reshape(400, 4)
    assert np.array_equal(pixel, np.arange(400)[:, None] % np.array(counts))
    assert np.array_equal(stokes, np.arange(4) * 1000 + pixel)
    assert np.array_equal(np.load(paths['time_offset']).reshape(400, 4), np.tile(np.float32([0, .5, 0, 0]), (400, 1)))
    with pytest.raises(ValueError, match='no valid profiles'):
        interleave(write_frames(tmp_path, [3, 0]), store_paths(tmp_path))


def test_store_reads_fixed_contiguous_batches(tmp_path):
    paths = interleave(write_frames(tmp_path, [30, 30, 30]), store_paths(tmp_path))
    store = ProfileStore(paths, [Frame(0), Frame(1), Frame(2)], batch_size=24)
    assert len(store) == 4 and [len(store[i]['stokes']) for i in range(4)] == [24, 24, 24, 18]
    stored = np.load(paths['stokes'])
    for index in range(4):
        batch = store[index]
        expected = stored[index * 24:(index + 1) * 24]
        assert sorted(batch['stokes'][:, 0, 0].tolist()) == sorted(expected[:, 0, 0].tolist())
        assert torch.equal(batch['stokes'][:, 0, 0], batch['frame'] * 1000 + batch['pixel'])
        assert torch.equal(batch['frame'].unique(), torch.arange(3))
    assert np.array_equal(read_rows(paths['stokes'], 5, 17), stored[5:17])
    assert read_rows(paths['stokes'], 5, 5).shape == (0, 4, 2)
    with pytest.raises(IndexError):
        store[4]


def test_single_frame_store_keeps_raster_order(tmp_path):
    store = ProfileStore(write_frames(tmp_path, [40])[0], [Frame(0)], batch_size=16)  # a frame's files are a store
    assert torch.equal(torch.cat([store[i]['pixel'] for i in range(len(store))]), torch.arange(40))


def test_training_batches_share_rows_by_store_size(tmp_path):
    large, small = tmp_path / 'large', tmp_path / 'small'
    large.mkdir(), small.mkdir()
    stores = {'A': ProfileStore(interleave(write_frames(large, [300, 300]), store_paths(large)), [Frame(0), Frame(1)], 1),
              'B': ProfileStore(interleave(write_frames(small, [200]), store_paths(small)), [Frame(0)], 1)}
    batches = TrainingBatches(stores, batch_size=80)
    assert (stores['A'].batch_size, stores['B'].batch_size) == (60, 20) and len(batches) == 10
    assert {key: len(value['stokes']) for key, value in batches[9].items()} == {'A': 60, 'B': 20}


def test_shuffled_batches_visit_each_batch_once_per_epoch():
    sampler = ShuffledBatches(11)
    first, second = list(sampler), list(sampler)
    assert sorted(first) == sorted(second) == list(range(11)) and first != second and len(sampler) == 11
