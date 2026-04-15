"""
Parser for RH ``.atmos`` atmosphere files.

The RH code uses a plain text model atmospheres.  A typical file has
H, T, Ne, V and Vturb and H pops at the bottom for each layer.

Tried to deliberately put strict about error handling because the
most common failure comes from error in the atmosphere file format especially 
after perturbation.
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np

from src.atmosphere import StellarAtmosphere
from src.physics.thermo import density_from_eos

logger = logging.getLogger(__name__)


def _is_data_line(line: str) -> bool:
    """Check whether a stripped line starts with a digit or minus sign."""
    return len(line) > 0 and (line[0].isdigit() or line[0] == "-")


def _parse_height_scale_file(
    filepath: Path,
) -> tuple[list[str], np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Parse a height-scale ``.atmos`` file.

    Returns-
    raw_lines : list[str]
        The full file contents (preserved for the writer).
    z, T, Ne, V, Vturb and H pops : np.ndarray
    """
    logger.info("Parsing height-scale file: %s", filepath.name)
    raw_lines = filepath.read_text().splitlines(keepends=True)

    z_arr: list[float] = []
    T_arr: list[float] = []
    Ne_arr: list[float] = []
    V_arr: list[float] = []
    Vturb_arr: list[float] = []
    h_pops_rows: list[list[float]] = []

    mode = "header"
    for line in raw_lines:
        stripped = line.strip()

        # Detect section markers
        if stripped.startswith("*height"):
            mode = "data"
            continue
        if stripped.startswith("* Hydrogen"):
            mode = "pops"
            continue

        if mode == "data" and _is_data_line(stripped):
            parts = stripped.split()
            if len(parts) >= 5:
                z_arr.append(float(parts[0]))
                T_arr.append(float(parts[1]))
                Ne_arr.append(float(parts[2]))
                V_arr.append(float(parts[3]))
                Vturb_arr.append(float(parts[4]))

        elif mode == "pops" and not stripped.startswith("*"):
            parts = stripped.split()
            if len(parts) >= 6:
                try:
                    h_pops_rows.append([float(x) for x in parts])
                except ValueError:
                    continue

    n_depth = len(z_arr)
    if n_depth == 0:
        raise ValueError(f"No depth points found in {filepath}")

    logger.info("  → %d depth points parsed", n_depth)

    return (
        raw_lines,
        np.array(z_arr),
        np.array(T_arr),
        np.array(Ne_arr),
        np.array(V_arr),
        np.array(Vturb_arr),
        np.array(h_pops_rows),
    )


def _parse_mass_scale_file(filepath: Path, n_depth: int) -> np.ndarray:
    """Parse a mass-scale ``.atmos`` file to extract column mass.

    Parameters
    ----------
    filepath : Path
        Path to the mass-scale file.
    n_depth : int
        Expected number of depth points (from the height-scale file).

    Returns
    -------
    np.ndarray
        Log₁₀(column mass) [g/cm²] at each depth point.
    """
    logger.info("Parsing mass-scale file: %s", filepath.name)
    lines = filepath.read_text().splitlines()

    col_mass_arr: list[float] = []
    reading = False

    for line in lines:
        stripped = line.strip()

        # Accept various header markers
        if stripped.startswith(("*lg", "*mass", "*height")):
            reading = True
            continue
        if stripped.startswith("* Hydrogen"):
            break

        if reading and _is_data_line(stripped):
            parts = stripped.split()
            if len(parts) >= 1:
                col_mass_arr.append(float(parts[0]))

    n_read = len(col_mass_arr)
    if n_read < n_depth:
        raise ValueError(
            f"Mass-scale file has {n_read} points, "
            f"expected ≥ {n_depth} (from height-scale file)"
        )

    logger.info("  → %d mass points parsed (using first %d)", n_read, n_depth)
    return np.array(col_mass_arr[:n_depth])


def load_atmosphere(
    source_dir: str | Path,
    height_file: str,
    mass_file: str,
    *,
    k_boltzmann: float,
    m_hydrogen: float,
    mu: float,
    log_g_sun: float,
) -> StellarAtmosphere:
    """Load and construct a validated StellarAtmosphere.

    Main data ingestion.  It reads both the height-scale and mass-scale files, 
    derives pressure and density from hydrostatic equilibrium, 
    and validates the result.

    Returns-
    StellarAtmosphere
        Validated atmosphere instance/object.
    """
    source = Path(source_dir)
    raw_lines, z, T, Ne, V, Vturb, h_pops = _parse_height_scale_file(
        source / height_file
    )
    log_col_mass = _parse_mass_scale_file(source / mass_file, len(z))

    # --- Hydrostatic equilibrium ---
    # P = m · g  where m = 10^(log_m) is the column mass [g/cm²]
    g_sun = 10**log_g_sun
    col_mass = 10**log_col_mass
    pressure = col_mass * g_sun
    density = density_from_eos(pressure, T, mu, k_boltzmann, m_hydrogen)

    atmos = StellarAtmosphere(
        z_km=z,
        temperature=T,
        electron_density=Ne,
        velocity=V,
        microturbulence=Vturb,
        h_populations=h_pops,
        pressure=pressure,
        density=density,
        raw_lines=raw_lines,
    )
    atmos.validate_physics()
    return atmos
