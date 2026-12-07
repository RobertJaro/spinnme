"""Any georeferenced Stokes FITS cube with an explicitly configured spectral line."""
from spinnme.instruments.base import Instrument

INSTRUMENT = Instrument(
    key='generic', name='Generic FITS cube',
    datasets={'fits': 'spinnme.instruments.generic.dataset:FITSSphericalDataset'},
    model_type='generic', atmosphere='spinnme.forward.atmosphere:MEAtmosphere',
)
