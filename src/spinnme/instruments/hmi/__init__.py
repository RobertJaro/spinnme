"""SDO/HMI: Fe I 6173 filtergrams with acquisition-calibrated transmission profiles."""
from spinnme.instruments.base import Instrument

INSTRUMENT = Instrument(
    key='hmi', name='SDO/HMI',
    datasets={'hmi': 'spinnme.instruments.hmi.dataset:HMISphericalDataset'},
    model_type='hmi', atmosphere='spinnme.instruments.hmi.atmosphere:HMIMEAtmosphere',
    line_id='fe-i-6173',
    definitions={'hmi': 'hmi.yaml'},
    downloads={'hmi': 'spinnme.instruments.hmi.download:download'},
    observation='spinnme.instruments.hmi.observation',
)
