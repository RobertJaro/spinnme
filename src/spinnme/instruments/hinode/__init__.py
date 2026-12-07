"""Hinode/SOT-SP: calibrated Level-1 slit scans of the Fe I 6301/6302 pair."""
from spinnme.instruments.base import Instrument

INSTRUMENT = Instrument(
    key='hinode', name='Hinode/SOT-SP',
    datasets={'hinode': 'spinnme.instruments.hinode.dataset:HinodeSphericalDataset'},
    model_type='hinode', atmosphere='spinnme.instruments.hinode.atmosphere:HinodeMEAtmosphere',
    requires_model_type=True,
    definitions={'hinode': 'hinode.yaml'},
    downloads={'hinode': 'spinnme.instruments.hinode.download:download'},
)
