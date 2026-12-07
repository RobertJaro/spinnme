"""Hinode/SOT-SP forward model."""
import torch

from spinnme.forward.atmosphere import MEAtmosphere


class HinodeMEAtmosphere(MEAtmosphere):
    """Calibrated SP Level-1 polarization: +Q along solar east-west.

    SolarSoft calib_sbsp operation 9 already removes spacecraft roll from Q/U.
    The public image azimuth is CCW from +y; the solver angle is CCW from
    solar west. With SPINNME's pAng, chi = psi - pAng + pi/2.
    """

    def forward(self, sin_inc2_sin2azi, sin_inc2_cos2azi, image_p_angle=None, **kwargs):
        if image_p_angle is None:
            raise ValueError('Hinode synthesis requires image_p_angle in radians, including for zero roll.')
        c, s = torch.cos(2 * image_p_angle), torch.sin(2 * image_p_angle)
        return super().forward(
            sin_inc2_cos2azi=-(sin_inc2_cos2azi * c + sin_inc2_sin2azi * s),
            sin_inc2_sin2azi=sin_inc2_cos2azi * s - sin_inc2_sin2azi * c,
            **kwargs,
        )
