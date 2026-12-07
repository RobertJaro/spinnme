"""SO/PHI forward model."""
from spinnme.forward.atmosphere import MEAtmosphere


class PHIMEAtmosphere(MEAtmosphere):
    """Fe I 6173 synthesis in the PHI Level-2 Stokes reference frame (image +y azimuth)."""

    def __init__(self, *, j_up=1., j_low=0., g_up=2.5, g_low=0., **kwargs):
        super().__init__(j_up=j_up, j_low=j_low, g_up=g_up, g_low=g_low, **kwargs)
