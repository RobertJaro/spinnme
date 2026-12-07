"""Analytic SDO/HMI point-spread function used for the JSOC stray-light (``_dcon``) products.

Norton et al. (2025, arXiv:2511.13348, Eqs. 6-10; see also Couvidat et al. 2016)
model the PSF as an Airy pattern convolved with a Lorentzian plus a faint
exponential far wing. ``psf.fits`` next to this module stores the central part
of that kernel on the native 4096 x 4096 detector grid.
"""
import numpy as np

APERTURE_M = 0.14
FOCAL_LENGTH_M = 4.953
WAVELENGTH_M = 6173e-10
PIXEL_M = 12e-6


def hmi_psf(size=65, grid=4096, gamma=4.5, wing_amplitude=1.54e-9, wing_scale=0.7):
    """Return the central ``size x size`` part of the unit-sum full-detector PSF."""
    frequency = np.fft.fftfreq(grid)  # cycles per pixel
    rho = np.hypot(frequency[:, None], frequency[None, :]) * FOCAL_LENGTH_M * WAVELENGTH_M / (APERTURE_M * PIXEL_M)
    inside = np.minimum(rho, 1)
    mtf = 2 / np.pi * (np.arccos(inside) - inside * np.sqrt(1 - inside ** 2)) * np.exp(-np.pi * rho / gamma)
    psf = np.fft.fftshift(np.fft.ifft2(mtf).real)
    axis = np.arange(grid) - grid // 2
    psf += wing_amplitude * np.exp(-np.pi * np.hypot(axis[:, None], axis[None, :]) / (grid / 2) / wing_scale)
    psf /= psf.sum()
    half = size // 2
    return psf[grid // 2 - half:grid // 2 + half + 1, grid // 2 - half:grid // 2 + half + 1]
