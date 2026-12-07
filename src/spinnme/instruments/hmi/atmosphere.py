"""HMI forward model."""
from spinnme.forward.atmosphere import MEAtmosphere


class HMIMEAtmosphere(MEAtmosphere):
    """Fe I 6173 synthesis in the HMI Stokes reference frame.

    The passband is calibrated per acquisition and detector pixel; batches carry
    the sampled response instead of a configured ``spectral_response``.
    """

    acquisition_response = True

    def __init__(self, *, j_up=1., j_low=0., g_up=2.5, g_low=0., **kwargs):
        super().__init__(j_up=j_up, j_low=j_low, g_up=g_up, g_low=g_low, **kwargs)

    @staticmethod
    def sample_response(profile_file, detector_coords, **kwargs):
        from spinnme.instruments.hmi.response import sample_hmi_spectral_response
        return sample_hmi_spectral_response(profile_file, detector_coords, **kwargs)

    def forward(self, sin_inc2_sin2azi, sin_inc2_cos2azi, **kwargs):
        # transform_spherical_parameters reports psi=atan2(-Bx, By), measured
        # CCW from detector +y. The HMI Stokes synthesis reference differs by
        # pi/2 (equivalently, detector +x modulo pi). Convert here exactly once;
        # FITS CROTA2/PC/CD detector roll is already included in Bx and By.
        # sin(2*(x + pi/2)) = sin(2*x + pi) = -sin(2*x)
        # cos(2*(x + pi/2)) = cos(2*x + pi) = -cos(2*x)
        sin_inc2_sin2azi = -sin_inc2_sin2azi
        sin_inc2_cos2azi = -sin_inc2_cos2azi
        return super().forward(
            sin_inc2_sin2azi=sin_inc2_sin2azi,
            sin_inc2_cos2azi=sin_inc2_cos2azi,
            **kwargs,
        )
