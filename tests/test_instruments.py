import pytest

from spinnme import instruments
from spinnme.data.dataset import SphericalDataset
from spinnme.forward.atmosphere import MEAtmosphere


def test_registry_lists_every_supported_instrument():
    assert instruments.dataset_types() == ['fits', 'hinode', 'hmi', 'phi-fdt', 'phi-hrt', 'test']
    assert instruments.model_types() == ['generic', 'hinode', 'hmi', 'phi']
    assert instruments.definition_names() == ['hinode', 'hmi', 'phi_fdt', 'phi_hrt']
    assert instruments.download_sources() == ['hinode', 'hmi', 'phi', 'phi-fdt', 'phi-hrt']


def test_registered_implementations_resolve():
    for dataset_type in instruments.dataset_types():
        assert issubclass(instruments.dataset_class(dataset_type), SphericalDataset)
    for model_type in instruments.model_types():
        assert issubclass(instruments.model_instrument(model_type).atmosphere_class(), MEAtmosphere)
    for name in instruments.definition_names():
        definition = instruments.load_instrument_definition(name)
        assert definition['type'] in instruments.model_types()
    for source in instruments.download_sources():
        assert callable(instruments.downloader(source))
    assert instruments.model_instrument('hmi').atmosphere_class().acquisition_response


def test_unknown_names_are_rejected():
    for lookup in (instruments.dataset_class, instruments.model_instrument,
                   instruments.load_instrument_definition, instruments.downloader):
        with pytest.raises(ValueError):
            lookup('unknown')
