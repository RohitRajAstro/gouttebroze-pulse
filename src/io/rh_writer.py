"""
Writer for RH ``.atmos`` atmosphere files.

Produces a perturbed atmosphere that can run.
It preserves the exact header and formatting, and substituting only
the T, Nₑ, V, and H-population columns with perturbed values to avoid 
foormatting mistakes.

"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np

from src.physics.wave_logic import PerturbedSnapshot

logger = logging.getLogger(__name__)


def _is_data_line(line: str) -> bool:
    """Check whether a stripped line starts with a digit or minus sign."""
    return len(line) > 0 and (line[0].isdigit() or line[0] == "-")


def write_perturbed_atmosphere(
    filepath: Path,
    original_lines: list[str],
    snapshot: PerturbedSnapshot,
) -> None:
    """Write a perturbed atmosphere file for rhf1d.

    snapshot : PerturbedSnapshot
        Perturbed parameters

    Raises
    ValueError for unphysical values, last/double validation/check step.
    """
    # --- Pre-write validation ---
    if np.any(snapshot.temperature <= 0):
        idx = int(np.argmin(snapshot.temperature))
        raise ValueError(
            f"Refusing to write atmosphere with T ≤ 0 at index {idx}: "
            f"T = {snapshot.temperature[idx]:.1f} K"
        )

    if np.any(snapshot.electron_density < 0):
        idx = int(np.argmin(snapshot.electron_density))
        raise ValueError(
            f"Refusing to write atmosphere with Nₑ < 0 at index {idx}: "
            f"Nₑ = {snapshot.electron_density[idx]:.2e} cm⁻³"
        )

    T = snapshot.temperature
    Ne = snapshot.electron_density
    V = snapshot.velocity
    h_pops = snapshot.h_populations

    data_idx = 0
    pops_idx = 0
    mode = "header"

    with open(filepath, "w") as f:
        for line in original_lines:
            stripped = line.strip()

            if stripped.startswith("*height"):
                mode = "data"
                f.write(line)
                continue
            if stripped.startswith("* Hydrogen"):
                mode = "pops"
                f.write(line)
                continue

            if mode == "header":
                f.write(line)

            elif mode == "data":
                parts = stripped.split()
                if len(parts) >= 5 and _is_data_line(stripped):
                    # Preserve original height and microturbulence columns
                    h_str = parts[0]
                    vturb_str = parts[4]
                    f.write(
                        f"  {h_str}  {T[data_idx]:12.6E}"
                        f"  {Ne[data_idx]:12.6E}"
                        f"  {V[data_idx]:12.6E}"
                        f"  {vturb_str}\n"
                    )
                    data_idx += 1
                else:
                    f.write(line)

            elif mode == "pops":
                parts = stripped.split()
                if (
                    len(parts) >= 6
                    and not stripped.startswith("*")
                    and pops_idx < len(h_pops)
                ):
                    row = "  ".join(f"{x:12.6E}" for x in h_pops[pops_idx])
                    f.write(f"  {row}\n")
                    pops_idx += 1
                else:
                    f.write(line)

    logger.debug("Wrote perturbed atmosphere: %s", filepath.name)


def update_keyword_file(
    source_keyword: Path,
    dest_keyword: Path,
    atmos_filename: str,
) -> None:
    """Patch the RH keyword file to point to a new atmosphere. """
    with open(source_keyword) as f_in, open(dest_keyword, "w") as f_out:
        for line in f_in:
            if line.strip().startswith("ATMOS_FILE"):
                f_out.write(f"  ATMOS_FILE = {atmos_filename}\n")
            else:
                f_out.write(line)

    logger.debug(
        "Keyword file updated: ATMOS_FILE → %s", atmos_filename
    )
