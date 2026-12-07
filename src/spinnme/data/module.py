"""Lightning data module: selects acquisitions, builds instrument datasets and serves batches."""
import copy
import os
from datetime import timedelta
from multiprocessing import get_context

import numpy as np
import torch
from astropy import units as u
from astropy.io import fits
from pytorch_lightning import LightningDataModule
from torch.utils.data import DataLoader

from spinnme.data.batches import ProfileStore, ShuffledBatches, TrainingBatches, ValidationBatches, interleave
from spinnme.data.fits import parse_time
from spinnme.instruments import dataset_class
from spinnme.progress import progress


class _SeededConstructor:
    """Picklable dataset factory for spawned preparation workers."""

    def __init__(self, cls, **kwargs):
        self.cls, self.kwargs = cls, kwargs

    def run(self, item):
        item = dict(item)
        seed = item.pop('_preparation_seed', None)
        if seed is not None:
            np.random.seed(seed)
            torch.random.default_generator.manual_seed(seed)
        return self.cls(**item, **self.kwargs)


class SphericalDataModule(LightningDataModule):

    def __init__(self, train_configs, valid_config, work_directory,
                 seconds_per_dt=3600, Rs_per_ds=1, gauss_per_dB=1e3,
                 stokes_normalization=1.0, ref_time=None,
                 batch_size=65536, num_workers=4, num_dataset_workers=8,
                 preparation_seed=None, prefetch_factor=2, persistent_workers=True, pin_memory=False):
        super().__init__()
        self.spectral_response_files = {}
        self.spectral_response_by_acquisition = {}
        self._spectral_response_shapes = {}
        self.batch_size = batch_size
        self.preparation_seed = preparation_seed
        self.prefetch_factor = prefetch_factor
        self.persistent_workers = persistent_workers
        self.pin_memory = pin_memory
        self.num_workers = num_workers if num_workers is not None else 4
        self.num_dataset_workers = 8 if num_dataset_workers is None else num_dataset_workers
        if min(self.num_workers, self.num_dataset_workers) < 0:
            raise ValueError('Worker counts must be nonnegative.')
        self._validate_batch_size()
        configs = train_configs if isinstance(train_configs, list) else [train_configs]
        ref_time = self._default_reference_time(configs) if ref_time is None else parse_time(ref_time)
        self.ref_time, self.seconds_per_dt = ref_time, seconds_per_dt
        self.Rs_per_ds, self.gauss_per_dB = Rs_per_ds, gauss_per_dB
        self.train_datasets = []
        common = {'seconds_per_dt': seconds_per_dt, 'Rs_per_ds': Rs_per_ds,
                  'ref_time': ref_time, 'work_directory': work_directory}
        for group, source_config in enumerate(configs):
            config = copy.deepcopy(source_config)
            ds_type = config.pop('type').lower()
            cls = dataset_class(ds_type)
            files = cls.find_files(config.pop('data_path'))
            files = self._select_files(files, config, ds_type)
            if not files.__len__():
                raise ValueError(f'No training files remain for dataset {group}.')
            normalization = config.pop('stokes_normalization', stokes_normalization)
            wrapper = _SeededConstructor(cls, **common,
                       stokes_normalization=normalization, **config)
            items = [{'data': f, 'ds_id': f'train_{group:02d}_{i:03d}'}
                     for i, f in enumerate(files)]
            if preparation_seed is not None:
                for i,item in enumerate(items):
                    item['_preparation_seed'] = (preparation_seed + 100000*group+i) % 2**32
            if self.num_dataset_workers > 1:
                # W&B and CUDA can already own background threads here.
                # Spawn fresh interpreters instead of inheriting those locks.
                workers = min(self.num_dataset_workers, len(items))
                with get_context('spawn').Pool(workers) as pool:
                    datasets = list(progress(pool.imap(wrapper.run, items), total=len(items),
                                             desc=f'Loading training data {group} ({ds_type})'))
            else:
                datasets = [wrapper.run(item) for item in
                            progress(items, desc=f'Loading training data {group} ({ds_type})')]
            self.train_datasets.extend(datasets)
            for dataset in datasets:
                self._register_spectral_response(dataset)
        self.wavelength_config, self.stokes_normalization_by_instrument = {}, {}
        for dataset in self.train_datasets:
            key = dataset.instrument_id
            self.wavelength_config.setdefault(key, dataset.wavelength_config)
            previous = self.stokes_normalization_by_instrument.setdefault(key, dataset.stokes_normalization)
            if previous != dataset.stokes_normalization:
                raise ValueError(f'All datasets for {key!r} must share stokes_normalization.')
            center = self.wavelength_config[key]['wavelength_center'].to_value(u.m)
            if self.wavelength_config[key]['wavelength_grid'].size != dataset.wavelength_config['wavelength_grid'].size:
                raise ValueError(f'Acquisitions for {key!r} have different wavelength counts. '
                                 'Use distinct instrument IDs for distinct spectral setups; '
                                 'different counts across instrument IDs are supported.')
            if not np.isclose(center, dataset.wavelength_config['wavelength_center'].to_value(u.m), rtol=1e-12, atol=0):
                raise ValueError(f'Use distinct instrument IDs for different atomic lines: {key!r}.')
        self.valid_datasets = []
        validations = valid_config if isinstance(valid_config, list) else [valid_config]
        for index, valid_config in enumerate(validations):
            config = copy.deepcopy(valid_config)
            ds_type = config.pop('type').lower()
            cls = dataset_class(ds_type)
            files = cls.find_files(config.pop('data_path'))
            sample_idx = config.pop('sample_idx', None)
            files = self._select_files(files, config, ds_type, select_sample=False)
            if not files.__len__():
                raise ValueError('No validation files matched.')
            sample_idx = len(files)//2 if sample_idx is None else sample_idx
            if not isinstance(sample_idx, int) or not 0 <= sample_idx < len(files):
                raise ValueError(f'Validation sample_idx {sample_idx} exceeds {len(files)} files.')
            normalization = config.pop('stokes_normalization', stokes_normalization)
            config.pop('polarization_filter', None)
            if isinstance(config.get('psf'), dict):
                config['psf'].pop('jitter', None)  # validation keeps the pixel-centre kernel
            for selected in progress(files[sample_idx:sample_idx+1], desc='Loading validation data'):
                dataset = cls(selected, ds_id='valid' if index == 0 else f'valid_{index:02d}', **common,
                             stokes_normalization=normalization, raster=True, **config)
            self._register_spectral_response(dataset)
            key = dataset.instrument_id
            if self.stokes_normalization_by_instrument.get(key) != dataset.stokes_normalization:
                raise ValueError('Validation instrument and normalization must match training.')
            trained = self.wavelength_config[key]
            validation = dataset.wavelength_config
            if (trained['wavelength_grid'].size != validation['wavelength_grid'].size or
                    not np.isclose(trained['wavelength_center'].to_value(u.m),
                                   validation['wavelength_center'].to_value(u.m),rtol=1e-12,atol=0)):
                raise ValueError('Validation wavelength count and line center must match the same instrument ID. '
                                 'Use distinct instrument IDs for distinct spectral setups.')
            self.valid_datasets.append(dataset)
        self.valid_dataset = self.valid_datasets[0]
        # One training store per instrument (equal profile shapes); one per validation frame.
        seed = preparation_seed or 0
        self.stores = {'train': {}, 'validation': []}
        for number, instrument_id in enumerate(dict.fromkeys(d.instrument_id for d in self.train_datasets)):
            members = [i for i, d in enumerate(self.train_datasets) if d.instrument_id == instrument_id]
            # A random time order keeps batches smaller than the frame count from covering one time span.
            members = np.random.default_rng(seed + number).permutation(members).tolist()
            self.stores['train'][instrument_id] = {'frames': members, 'paths': self._store(
                f'store_train_{number:02d}', [self.train_datasets[i] for i in members], work_directory,
                self.num_dataset_workers)}
        for index, dataset in enumerate(self.valid_datasets):
            self.stores['validation'].append(self._store(f'store_valid_{index:02d}', [dataset], work_directory))
        self.times = [d.time for d in self.train_datasets]
        self.image_shape = self.valid_dataset.image_shape
        self.value_range = self.valid_dataset.value_range
        self.data_range = self.valid_dataset.data_range
        self.observations = self.get_observations()

    @staticmethod
    def _store(name, frames, directory, workers=1):
        """Merge the frames' shuffled rows into one store and drop the per-frame files."""
        row_files = [frame.__dict__.pop('row_files') for frame in frames]
        paths = {key: os.path.join(directory, f'{name}_{key}.npy') for key in ('stokes', 'pixel_index', 'time_offset')}
        if len(frames) == 1:  # a single frame already is its store
            paths = {key: paths[key] for key in row_files[0]}
            for key, path in row_files[0].items():
                os.replace(path, paths[key])
            return paths
        paths = interleave(row_files, paths, workers)
        for files in row_files:
            for path in files.values():
                os.remove(path)
        return paths

    def _default_reference_time(self, configs):
        """Choose the earliest selected model epoch, including raster timing.

        This inspects metadata before constructing caches. The source WCS and
        dates remain unchanged and the resolved UTC origin is saved in .pme.
        """
        times = []
        for source in configs:
            config = copy.deepcopy(source)
            ds_type = config.pop('type').lower()
            paths = config.pop('data_path')
            files = dataset_class(ds_type).find_files(paths)
            files = self._select_files(files, config, ds_type)
            for group in files:
                path = np.asarray(group, dtype=object).reshape(-1)[0]
                model_time = self._observation_time_for_file_group(group, ds_type, config)
                with fits.open(path, memmap=False) as hdus:
                    if config.get('time_hdu') is not None:
                        offset = np.asarray(hdus[config['time_hdu']].data, dtype=float)
                        if not offset.size or not np.isfinite(offset).all():
                            raise ValueError('time_hdu must contain finite offsets.')
                        model_time += timedelta(seconds=float(offset.min()))
                    times.append(model_time)
        if not times:
            raise ValueError('No selected training observations define an automatic reference time.')
        return min(times)

    def _select_files(self, files, config, ds_type, select_sample=True):
        if 'time_range' in config:
            files = self._filter_files_by_time_range(files, config.pop('time_range'), ds_type, config)
        excluded_indices = set(config.pop('exclude_samples', []))
        excluded_times = {parse_time(v) for v in config.pop('exclude_times', [])}
        files = [f for i, f in enumerate(files) if i not in excluded_indices and
                 (not excluded_times or self._observation_time_for_file_group(f, ds_type, config) not in excluded_times)]
        if select_sample and 'sample_idx' in config:
            index = config.pop('sample_idx')
            if not isinstance(index, int) or not 0 <= index < len(files):
                raise ValueError(f'sample_idx {index!r} exceeds {len(files)} selected files.')
            files = files[index:index+1]
        if 'n_samples' in config:
            files = self._select_evenly_spaced_samples(files, config.pop('n_samples'))
        if 'first_n_samples' in config:
            count = config.pop('first_n_samples')
            if not isinstance(count, int) or count < 1:
                raise ValueError('first_n_samples must be a positive integer.')
            files = files[:count]
        return files

    @property
    def observations(self):
        if getattr(self, '_observations', None) is None:
            self._observations = self.get_observations()
        return self._observations

    @observations.setter
    def observations(self, value):
        self._observations = value

    def get_observations(self):
        """Return a JSON-safe acquisition registry for snapshots and exports."""
        rows = []
        for role, datasets in [('train', self.train_datasets), ('validation', getattr(self, 'valid_datasets', [self.valid_dataset]))]:
            for dataset in datasets:
                row = copy.deepcopy(dataset.observation)
                row['role'] = role
                rows.append(row)
        return rows

    def _validate_batch_size(self):
        if isinstance(self.batch_size, bool) or not isinstance(self.batch_size, int) or self.batch_size <= 0:
            raise ValueError('batch_size must be a positive integer.')

    @staticmethod
    def _select_evenly_spaced_samples(files, n_samples):
        if not isinstance(n_samples, int) or isinstance(n_samples, bool):
            raise TypeError('n_samples must be an integer.')
        if n_samples <= 0:
            raise ValueError('n_samples must be positive.')
        if n_samples > len(files):
            raise ValueError(
                f'n_samples ({n_samples}) exceeds the number of available acquisitions ({len(files)}).'
            )
        if n_samples == len(files):
            return files
        indices = np.rint(np.linspace(0, len(files) - 1, n_samples)).astype(int)
        if len(np.unique(indices)) != n_samples:
            raise RuntimeError(f'Unable to select {n_samples} unique samples from {len(files)} files.')
        return files[indices] if isinstance(files, np.ndarray) else [files[index] for index in indices]

    def _register_spectral_response(self, dataset):
        """Record the acquisition-calibrated response file of datasets that carry one."""
        response_file = getattr(dataset, 'spectral_response_file', None)
        if response_file is None:
            return
        instrument_id = dataset.instrument_id
        registered_files = self.spectral_response_files.setdefault(instrument_id, [])
        if response_file not in registered_files:
            response_shape = dataset.spectral_response_shape()
            expected_shape = self._spectral_response_shapes.setdefault(instrument_id, response_shape)
            if response_shape != expected_shape:
                raise ValueError(
                    f'Response files for {instrument_id!r} use incompatible quadrature shapes: '
                    f'{expected_shape} and {response_shape}.'
                )
            registered_files.append(response_file)

        registered_acquisitions = self.spectral_response_by_acquisition.setdefault(instrument_id, {})
        existing = registered_acquisitions.get(dataset.acquisition_key)
        if existing is not None and existing != response_file:
            raise ValueError(
                f'Conflicting responses for {instrument_id!r}, acquisition '
                f'{dataset.acquisition_key!r}: {existing!r} and {response_file!r}.'
            )
        registered_acquisitions[dataset.acquisition_key] = response_file

    @staticmethod
    def _observation_time_for_file_group(files, ds_type, config=None):
        """Selected model epoch in UTC; selectors use the same clock as ingestion."""
        return dataset_class(ds_type).observation_time(files, config)

    @classmethod
    def _filter_files_by_time_range(cls, files, time_range, ds_type, config=None):
        if not isinstance(time_range, (list, tuple)) or len(time_range) != 2:
            raise ValueError('time_range must contain exactly [start, end].')
        start_time, end_time = (parse_time(value) for value in time_range)
        if end_time < start_time:
            raise ValueError(f'time_range end {end_time} precedes start {start_time}.')

        selected = [
            file_group for file_group in files
            if start_time <= cls._observation_time_for_file_group(file_group, ds_type, config) <= end_time
        ]
        if not selected:
            raise ValueError(
                f'No {ds_type} observations fall within the inclusive time range '
                f'[{start_time}, {end_time}].'
            )
        if isinstance(files, np.ndarray):
            return np.asarray(selected, dtype=files.dtype)
        return selected

    def _loader_options(self):
        options = {'batch_size': None, 'num_workers': self.num_workers, 'pin_memory': self.pin_memory}
        if self.num_workers > 0:
            options.update(prefetch_factor=self.prefetch_factor, persistent_workers=self.persistent_workers,
                           multiprocessing_context='spawn')
        return options

    def train_dataloader(self):
        self._validate_batch_size()
        stores = {instrument_id: ProfileStore(store['paths'], [self.train_datasets[i] for i in store['frames']],
                                              self.batch_size)
                  for instrument_id, store in self.stores['train'].items()}
        dataset = TrainingBatches(stores, self.batch_size)
        return DataLoader(dataset, sampler=ShuffledBatches(len(dataset)), **self._loader_options())

    def val_dataloader(self):
        datasets = [ValidationBatches(ProfileStore(paths, [frame], self.batch_size), index)
                    for index, (paths, frame) in enumerate(zip(self.stores['validation'], self.valid_datasets))]
        dataset = datasets[0] if len(datasets) == 1 else torch.utils.data.ConcatDataset(datasets)
        return DataLoader(dataset, shuffle=False, **self._loader_options())
