"""
Thermodynamic relations for acoustic perturbations.

Adiabatic relations used by Gouttebroze & Leibacher to 
connect the velocity field of a propagating pulse to temperature and 
density perturbations.

The key equations are (paper eq. 21):

    δT / T  =  (γ − 1) · v / c_s          (temperature)
    δN_e / N_e  =  v / c_s                   (electron density)

where c_s = √(γ P / rho) is the adiabatic sound speed.

The adiabatic exponent γ accounts for the state of hydrogen ionisation:
  - In the photosphere / convection zone, partial ionisation absorbs
    energy into ionisation rather than heating, giving γ ≈ 1.1.
  - In the chromosphere, hydrogen is maintained at roughly constant
    ionisation by radiation, so γ = 5/3 ≈ 1.67 (monatomic ideal gas).
"""

from __future__ import annotations

import numpy as np
import numpy.typing as npt

FloatArray = npt.NDArray[np.float64]


def sound_speed(
    gamma: FloatArray,
    pressure: FloatArray,
    density: FloatArray,
) -> FloatArray:
    """Adiabatic sound speed c_s = √(γ P / ρ).

    Parameters
    ----------
    gamma :Adiabatic exponent (dimensionless)
    pressure:Gas pressure [dyn/cm²]
    density :Mass density [g/cm³]

    Returns- Sound speed [km/s].
    """
    cs_cgs = np.sqrt(gamma * pressure / density)   # cm/s
    return cs_cgs / 1.0e5                           # → km/s


def assign_gamma(
    z_km: FloatArray,
    gamma_phot: float,
    gamma_chrom: float,
    z_transition_km: float = 0.0,
) -> FloatArray:
    """Assign the adiabatic exponent based on height.

    Parameters-
    z_km
    gamma_phot :for photosphere
    gamma_chrom :for chromosphere (above transition).
    z_transition_km :Height of temperature minimum

    Returns- γ at each depth point.
    """
    return np.where(z_km < z_transition_km, gamma_phot, gamma_chrom)


def adiabatic_temperature_perturbation(
    velocity_kms: FloatArray,
    cs_kms: FloatArray,
    gamma: FloatArray,
) -> FloatArray:
    """Fractional temperature perturbation """
    return (gamma - 1.0) * (velocity_kms / cs_kms)


def adiabatic_density_perturbation(
    velocity_kms: FloatArray,
    cs_kms: FloatArray,
) -> FloatArray:
    """Fractional electron-density perturbation δN_e/N_e = v / c_s. """
    return velocity_kms / cs_kms


def density_from_eos(
    pressure: FloatArray,
    temperature: FloatArray,
    mu: float,
    k_boltzmann: float,
    m_hydrogen: float,
) -> FloatArray:
    """Mass density from the ideal-gas equation of state.

    rho = μ m_h P / (kB T)

    Returns- Mass density [g/cm³].
    """
    return (mu * m_hydrogen * pressure) / (k_boltzmann * temperature)
