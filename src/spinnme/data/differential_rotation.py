import torch


def carrington_rotation_velocity(latitude, radius, f=torch):
    """
        Compute the rigid Carrington co-rotation velocity at a given
        heliographic latitude and radius, using the Sun's sidereal rotation period.

        The Carrington sidereal rotation period is ~25.38 days, corresponding
        to an angular velocity of ~2.865e-6 rad/s. This function returns the
        tangential speed in the azimuthal (phi-hat) direction for a point fixed
        in Carrington coordinates.

        Parameters
        ----------
        latitude : array-like or tensor
            Heliographic latitude(s) in radians (positive northward).
        radius : float or array-like/tensor
            Radial distance from the Sun's center in meters.
        f : module, optional
            Math module to use for calculations (default: torch; can also use numpy).

        Returns
        -------
        v_phi : array-like or tensor
            Tangential linear velocity (m/s) in the Carrington co-rotating frame.
            Positive in the direction of increasing Carrington longitude.
    """
    rotation_rate = 2 * f.pi / (25.38 * 24 * 3600) # rad/s
    # rotation_rate = 2 * f.pi / (27.2753 * 24 * 3600)  # rad/s
    return radius * rotation_rate * f.cos(latitude)  # in m/s


def differential_rotation_rate(latitude, f=torch):
    """
    Compute the solar differential rotation angular velocity at a given latitude.

    Parameters
    ----------
    latitude : array-like or tensor
        Heliographic latitude(s) in radians (positive northward).
    f : module, optional
        Math module to use for calculations (default: torch; can also use numpy).

    Returns
    -------
    omega : array-like or tensor
        Angular velocity (rad/s) at the given latitude(s).
    """
    A = 14.713 * (f.pi / 180) / 86400  # rad/s
    B = -2.396 * (f.pi / 180) / 86400  # rad/s
    C = -1.787 * (f.pi / 180) / 86400  # rad/s

    sin_lat = f.sin(latitude)
    omega = A + B * sin_lat**2 + C * sin_lat**4
    return omega  # in rad/s

def carrington_rotation_rate(f=torch):
    """
    Get the Carrington rotation angular velocity.

    Parameters
    ----------
    f : module, optional
        Math module to use for calculations (default: torch; can also use numpy).

    Returns
    -------
    omega_carrington : float
        Carrington angular velocity (rad/s).
    """
    omega_carrington = 2 * f.pi / (25.38 * 24 * 3600)  # rad/s
    return omega_carrington
