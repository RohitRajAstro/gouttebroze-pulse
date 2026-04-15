"""
StellarAtmosphere — Primary container for data arrays to keep code clean!

This module defines the central data structure. ``StellarAtmosphere`` 
holds the arrangement of a FALC-type model all input parameters, 
also the derived quantities (gas pressure, mass density) needed
for the wave-propagation calculation.

Two key ideas in this class::
  1. The initial (unperturbed) atmosphere is loaded once and never mutated.  Perturbations create
     new arrays that are passed to the file-writer.
  2. Validation for  unphysical values (T < 0, rho < 0, non-monotonic height) 
  are caught before passing to RH so I dont hace to debug Fortran/C RH code!!!

"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

import numpy as np
import numpy.typing as npt

logger = logging.getLogger(__name__)

# Type aliases for clarity
FloatArray = npt.NDArray[np.float64]


@dataclass(frozen=False)
class StellarAtmosphere:
    """One-dimensional stellar atmosphere on a height scale.
    
    Note-
    FALC order (index 0 = top of atmosphere,  index -1 = bottom). 
    Functions in ``wave_logic.py`` flip to bottom-up
    order internally when integrating travel times.
    """

    z_km: FloatArray
    temperature: FloatArray
    electron_density: FloatArray
    velocity: FloatArray
    microturbulence: FloatArray
    h_populations: FloatArray
    pressure: FloatArray
    density: FloatArray
    raw_lines: list[str] = field(repr=False)

    # --- Derived Properties ---------------------------------------------------

    @property
    def n_depth(self) -> int:
        """Number of depth points in the atmosphere."""
        return len(self.z_km)

    @property
    def z_bottom(self) -> float:
        """Height of the deepest layer [km]."""
        return float(self.z_km[-1])

    @property
    def z_top(self) -> float:
        """Height of the uppermost layer [km]."""
        return float(self.z_km[0])

    @property
    def span_km(self) -> float:
        """Total geometric extent of the grid [km]."""
        return float(self.z_km[0] - self.z_km[-1])

    # --- Validation -----------------------------------------------------------

    def validate_physics(self) -> None:
        """Sanity checks of atmospheric state.

    
        ValueError for failed validation as mentioned at beginning.
        """
        # --- Consistent array lengths ---
        arrays = {
            "z_km": self.z_km,
            "temperature": self.temperature,
            "electron_density": self.electron_density,
            "velocity": self.velocity,
            "microturbulence": self.microturbulence,
            "density": self.density,
            "pressure": self.pressure,
        }
        lengths = {name: len(arr) for name, arr in arrays.items()}
        unique = set(lengths.values())
        if len(unique) != 1:
            raise ValueError(
                f"Inconsistent array lengths across atmosphere fields: {lengths}"
            )

        if self.h_populations.shape[0] != self.n_depth:
            raise ValueError(
                f"H populations have {self.h_populations.shape[0]} rows, "
                f"expected {self.n_depth}"
            )

        # --- Monotonicity of height (must be strictly descending) ---
        dz = np.diff(self.z_km)
        if not np.all(dz < 0):
            n_violations = int(np.sum(dz >= 0))
            raise ValueError(
                f"Height grid is not strictly descending "
                f"(top→bottom): {n_violations} violations."
            )

        # --- Positivity of thermodynamic quantities ---
        if np.any(self.temperature <= 0):
            idx = int(np.argmin(self.temperature))
            raise ValueError(
                f"Non-positive temperature at index {idx}: "
                f"T = {self.temperature[idx]:.1f} K"
            )

        if np.any(self.density <= 0):
            idx = int(np.argmin(self.density))
            raise ValueError(
                f"Non-positive density at index {idx}: "
                f"ρ = {self.density[idx]:.2e} g/cm³"
            )

        if np.any(self.electron_density < 0):
            idx = int(np.argmin(self.electron_density))
            raise ValueError(
                f"Negative electron density at index {idx}: "
                f"Ne = {self.electron_density[idx]:.2e} cm⁻³"
            )

        logger.info(
            "Atmosphere validated: %d layers, z = [%.0f, %.0f] km, "
            "T = [%.0f, %.0f] K",
            self.n_depth,
            self.z_bottom,
            self.z_top,
            self.temperature.min(),
            self.temperature.max(),
        )

    # --- Display ---------------------------------------------------------------

    def summary(self) -> str:
        """Return a human-readable summary of the atmosphere."""
        return (
            f"StellarAtmosphere: {self.n_depth} layers\n"
            f"  Height range : {self.z_bottom:.0f} → {self.z_top:.0f} km\n"
            f"  T range      : {self.temperature.min():.0f} – "
            f"{self.temperature.max():.0f} K\n"
            f"  ρ range      : {self.density.min():.2e} – "
            f"{self.density.max():.2e} g/cm³\n"
            f"  Ne range     : {self.electron_density.min():.2e} – "
            f"{self.electron_density.max():.2e} cm⁻³"
        )
