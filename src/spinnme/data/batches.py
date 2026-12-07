"""Profile stores: shuffled once on disk, then read as fixed contiguous batches.

Preparation workers shuffle every frame on its own. ``interleave`` pads the
frames to equal length, stacks them along time, flattens and writes one
``.npy`` file per tensor, so row ``r`` belongs to frame ``r % len(frames)``.
Training only ever reads ``data[i * batch_size:(i + 1) * batch_size]``; no row
is selected at random.
"""
import math
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch
import torch.distributed as dist
from torch.utils.data import Dataset, Sampler

from spinnme.progress import progress

BLOCK_BYTES = 2 ** 31  # stacked profiles held in memory at a time


def read_header(path):
    """Data type, shape and data offset of an ``.npy`` file."""
    array = np.load(path, mmap_mode='r', allow_pickle=False)
    return array.dtype, array.shape, array.offset


def read_rows(path, start, stop, header=None):
    """Copy rows ``[start, stop)`` of an ``.npy`` file with one positional read.

    Faulting a mapped network file in page by page costs one round trip per
    page; a single read fetches the whole slice. Pass the file's ``header`` to
    skip parsing it again.
    """
    dtype, shape, offset = header or read_header(path)
    row_bytes = dtype.itemsize * math.prod(shape[1:])
    shape = (stop - start, *shape[1:])
    return np.fromfile(path, dtype=dtype, count=math.prod(shape), offset=offset + start * row_bytes).reshape(shape)


def interleave(frames, paths, workers=1):
    """Pad the frames to equal length, stack them along time, flatten and store.

    ``frames`` holds one ``{key: path}`` mapping of shuffled row files per frame;
    ``paths`` names the output file per key. Row ``slot * len(frames) + j`` of
    the result is row ``slot`` of frame ``j``. Shorter frames repeat their rows
    from the start. The stack is built block by block to bound memory;
    ``workers`` threads merge blocks concurrently and share that bound.
    """
    headers = [{key: read_header(path) for key, path in frame.items()} for frame in frames]
    counts = [header['pixel_index'][1][0] for header in headers]
    if not min(counts):
        raise ValueError('A frame has no valid profiles to store.')
    slots, times = max(counts), len(frames)
    keys = [key for key in paths if any(key in frame for frame in frames)]
    templates = {key: next(header[key] for header in headers if key in header) for key in keys}  # dtype and row shape
    stores = {key: np.lib.format.open_memmap(paths[key], mode='w+', dtype=dtype, shape=(slots * times, *shape[1:]))
              for key, (dtype, shape, _) in templates.items()}

    def read(number, key, rows):
        if key not in frames[number]:
            return np.zeros((len(rows), *templates[key][1][1:]), templates[key][0])
        block = read_rows(frames[number][key], rows.min(), rows.max() + 1, headers[number][key])
        contiguous = rows[-1] - rows[0] == len(rows) - 1  # no wrap-around inside this block
        return block if contiguous else block[rows - rows.min()]

    row_bytes = max(dtype.itemsize * math.prod(shape[1:]) for dtype, shape, _ in templates.values())
    workers = max(1, workers)
    step = max(1, BLOCK_BYTES // (times * row_bytes * workers))

    def merge(first):
        rows = np.arange(first, min(slots, first + step))
        for key in keys:
            stack = np.stack([read(number, key, rows % count) for number, count in enumerate(counts)], axis=1)
            stores[key][first * times:(rows[-1] + 1) * times] = stack.reshape(-1, *stack.shape[2:])

    # Reads and copies release the GIL, and every block writes its own slice of the store.
    blocks = range(0, slots, step)
    with ThreadPoolExecutor(workers) as pool:
        for _ in progress(pool.map(merge, blocks), total=len(blocks), desc='Interleaving frames'):
            pass
    for store in stores.values():
        store.flush()
    return {key: paths[key] for key in keys}


class ProfileStore(Dataset):
    """Contiguous batches of one interleaved store; frames add geometry per batch."""

    def __init__(self, paths, frames, batch_size):
        self.paths, self.frames, self.batch_size = dict(paths), list(frames), batch_size
        self.headers = {key: read_header(path) for key, path in self.paths.items()}  # parsed once, not per batch
        self.rows = self.headers['pixel_index'][1][0]

    def __len__(self):
        return math.ceil(self.rows / self.batch_size)

    def __getitem__(self, index):
        if not 0 <= index < len(self):
            raise IndexError(index)
        start = index * self.batch_size
        stop = min(start + self.batch_size, self.rows)
        values = {key: read_rows(path, start, stop, self.headers[key]) for key, path in self.paths.items()}
        frame = np.arange(start, stop) % len(self.frames)
        parts = [self.frames[number].sample(**{key: value[frame == number] for key, value in values.items()})
                 for number in np.unique(frame)]
        return {key: torch.cat([part[key] for part in parts]) for key in parts[0]}


class TrainingBatches(Dataset):
    """One optimizer batch: a fixed share of rows from every instrument's store."""

    def __init__(self, stores, batch_size):
        total = sum(store.rows for store in stores.values())
        for store in stores.values():
            store.batch_size = max(1, round(batch_size * store.rows / total))
        self.stores = stores

    def __len__(self):
        return max(len(store) for store in self.stores.values())

    def __getitem__(self, index):
        return {key: store[index % len(store)] for key, store in self.stores.items()}


class ValidationBatches(Dataset):
    """Raster-ordered batches of one validation frame."""

    def __init__(self, store, validation_index):
        self.store, self.validation_index = store, validation_index

    def __len__(self):
        return len(self.store)

    def __getitem__(self, index):
        frame = self.store.frames[0]
        return {**self.store[index], 'instrument_id': frame.instrument_id,
                'lin_idx': torch.tensor([index], dtype=torch.long),
                'validation_index': torch.tensor([self.validation_index], dtype=torch.long),
                'image_shape': torch.tensor(frame.image_shape, dtype=torch.long)}


class ShuffledBatches(Sampler):
    """Visit every stored batch once per epoch in random order, split across DDP ranks."""

    def __init__(self, count):
        self.count, self.epoch = count, 0

    @staticmethod
    def _rank_and_world():
        if dist.is_available() and dist.is_initialized():
            return dist.get_rank(), dist.get_world_size()
        return 0, 1

    def __len__(self):
        return math.ceil(self.count / self._rank_and_world()[1])

    def __iter__(self):
        rank, world = self._rank_and_world()
        order = np.random.default_rng(self.epoch).permutation(self.count)
        self.epoch += 1
        # Repeat a few batches so that every rank takes the same number of steps.
        order = np.resize(order, len(self) * world)
        return iter(order[rank::world].tolist())
