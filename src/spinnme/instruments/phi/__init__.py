"""Solar Orbiter/PHI: Fe I 6173 Level-2 Stokes cubes from the HRT and FDT telescopes."""
from spinnme.instruments.base import Instrument

INSTRUMENT = Instrument(
    key='phi', name='SO/PHI',
    datasets={'phi-hrt': 'spinnme.instruments.phi.dataset:PHIHRTSphericalDataset',
              'phi-fdt': 'spinnme.instruments.phi.dataset:PHIFDTSphericalDataset'},
    model_type='phi', atmosphere='spinnme.instruments.phi.atmosphere:PHIMEAtmosphere',
    line_id='fe-i-6173',
    definitions={'phi_hrt': 'phi_hrt.yaml', 'phi_fdt': 'phi_fdt.yaml'},
    downloads=dict.fromkeys(('phi', 'phi-hrt', 'phi-fdt'), 'spinnme.instruments.phi.download:download'),
)
