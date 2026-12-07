"""Supported instruments, one package each.

==========  ===================  ==============  ====================  ===================
Package     Dataset types        Forward model   Bundled definitions   Download sources
==========  ===================  ==============  ====================  ===================
hmi         hmi                  hmi             hmi                   hmi
phi         phi-hrt, phi-fdt     phi             phi_hrt, phi_fdt      phi, phi-hrt, phi-fdt
hinode      hinode               hinode          hinode                hinode
generic     fits                 generic         --                    --
synthetic   test                 --              --                    --
==========  ===================  ==============  ====================  ===================

Adding an instrument
--------------------
1. Create ``spinnme/instruments/<name>/`` with a ``dataset.py`` (a
   :class:`spinnme.data.dataset.SphericalDataset` subclass) and, when the Stokes
   reference frame or atomic line differs from the generic model, an
   ``atmosphere.py`` (a :class:`spinnme.forward.atmosphere.MEAtmosphere` subclass).
   Optional: a definition YAML, a ``download.py`` and an ``observation.py``
   with the native conventions of saved observing grids.
2. Describe it with an :class:`Instrument` record named ``INSTRUMENT`` in the
   package ``__init__``.
3. Append the package to ``_PACKAGES`` below.

Everything else (configuration validation, the data module, the training
module, the CLI) discovers the instrument through this registry.
"""
from importlib import import_module

from spinnme.instruments.base import Instrument

_PACKAGES = ('hmi', 'phi', 'hinode', 'generic', 'synthetic')
INSTRUMENTS = {name: import_module(f'{__name__}.{name}').INSTRUMENT for name in _PACKAGES}


def _index(attribute):
    return {key: instrument for instrument in INSTRUMENTS.values() for key in getattr(instrument, attribute)}


_DATASETS, _DEFINITIONS, _DOWNLOADS = _index('datasets'), _index('definitions'), _index('downloads')
_MODELS = {instrument.model_type: instrument for instrument in INSTRUMENTS.values() if instrument.model_type}


def dataset_types():
    """Dataset ``type`` values accepted in ``data.train_configs`` and ``data.valid_config``."""
    return sorted(_DATASETS)


def dataset_instrument(dataset_type):
    """Return the instrument that reads ``dataset_type``."""
    if dataset_type not in _DATASETS:
        raise ValueError(f'Unknown spherical dataset type: {dataset_type}')
    return _DATASETS[dataset_type]


def dataset_class(dataset_type):
    return dataset_instrument(dataset_type).dataset_class(dataset_type)


def dataset_classes():
    """Every registered dataset class by class name, as stored in preparation caches."""
    return {cls.__name__: cls for cls in (dataset_class(key) for key in _DATASETS)}


def model_types():
    """Forward-model ``type`` values accepted in the ``instrument`` section."""
    return sorted(_MODELS)


def model_instrument(model_type):
    """Return the instrument whose forward model is ``model_type``."""
    if model_type not in _MODELS:
        raise ValueError(f'Unknown instrument type: {model_type}')
    return _MODELS[model_type]


def observation_hooks(model_type=None, header=None):
    """Return an instrument's saved-grid hooks by forward-model type, else by FITS header."""
    instrument = _MODELS.get(model_type)
    if instrument is not None and instrument.observation:
        return instrument.observation_hooks()
    if header is not None:
        for instrument in INSTRUMENTS.values():
            hooks = instrument.observation_hooks()
            if hooks is not None and hooks.matches(header):
                return hooks
    return None


def definition_names():
    """Names of the bundled instrument definitions."""
    return sorted(_DEFINITIONS)


def load_instrument_definition(name):
    """Return a fresh portable copy of a bundled instrument definition."""
    if name not in _DEFINITIONS:
        raise ValueError(f'Unknown instrument definition {name!r}. Bundled: {", ".join(definition_names())}.')
    return _DEFINITIONS[name].load_definition(name)


def download_sources():
    """Archive names accepted by ``spinnme download``."""
    return sorted(_DOWNLOADS)


def downloader(source):
    """Return ``download(source, output, **request)`` for an archive name."""
    if source not in _DOWNLOADS:
        raise ValueError(f'Supported download sources are {", ".join(download_sources())}.')
    return _DOWNLOADS[source].downloader(source)


__all__ = ['INSTRUMENTS', 'Instrument', 'dataset_class', 'dataset_classes', 'dataset_instrument', 'dataset_types',
           'definition_names', 'download_sources', 'downloader', 'load_instrument_definition', 'model_instrument',
           'model_types', 'observation_hooks']
