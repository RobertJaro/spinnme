"""Declarative description of one supported instrument.

An instrument package states everything SPINNME needs to know about it in a
single :class:`Instrument` record: which dataset types it reads, which forward
model synthesizes its Stokes profiles, which definitions it bundles and how
its archive is downloaded. Implementations are referenced as
``'module:attribute'`` strings and imported on first use, so listing the
supported instruments stays import-light and offline.
"""
from dataclasses import dataclass, field
from importlib import import_module
from importlib.resources import files

import yaml


def _load(reference):
    module, _, attribute = reference.partition(':')
    return getattr(import_module(module), attribute)


@dataclass(frozen=True)
class Instrument:
    """Capabilities of one instrument package under ``spinnme.instruments``."""

    key: str
    """Package name below ``spinnme.instruments``."""
    name: str
    """Human-readable instrument name."""
    datasets: dict = field(default_factory=dict)
    """Dataset ``type`` (``data.train_configs[*].type``) -> ``'module:DatasetClass'``."""
    model_type: str | None = None
    """Forward-model ``type`` (``instrument[*].type``) handled by :attr:`atmosphere`."""
    atmosphere: str | None = None
    """``'module:AtmosphereClass'`` synthesizing this instrument's Stokes profiles."""
    line_id: str | None = None
    """Spectral line observed by the instrument; ``None`` when configurable."""
    requires_model_type: bool = False
    """Datasets must be paired with this instrument's own forward model."""
    definitions: dict = field(default_factory=dict)
    """Bundled definition name (``--instrument NAME``) -> YAML file in the package."""
    downloads: dict = field(default_factory=dict)
    """Download source (``spinnme download SOURCE``) -> ``'module:function'``."""
    observation: str | None = None
    """Optional module adapting saved observing grids to native conventions.

    It provides ``matches(header)``, ``observation_metadata(path)``,
    ``coordinate_header(header, epoch=None)`` and ``detector_calibration(shape, header)``.
    """

    def observation_hooks(self):
        return import_module(self.observation) if self.observation else None

    def dataset_class(self, dataset_type):
        return _load(self.datasets[dataset_type])

    def atmosphere_class(self):
        return _load(self.atmosphere)

    def downloader(self, source):
        return _load(self.downloads[source])

    def load_definition(self, name):
        package = files(__package__) / self.key
        return yaml.safe_load((package / self.definitions[name]).read_text())
