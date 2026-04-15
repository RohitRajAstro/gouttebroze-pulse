#!/usr/bin/env python3
"""
Gouttebroze & Leibacher (1980) Pulse Simulation — Main Run Script
===================================================================

Reproduces experiment (a): a half-sine velocity pulse
solar atmosphere.  At each timestep, the perturbed atmosphere is 
written to disk and (optionally) passed to the RH radiative-transfer 
code to synthesise Mg II line profiles.

Usage-
    python run_simulation.py [--config path/to/params.yaml]

The default configuration is ``config/default_params.yaml``.
"""

from __future__ import annotations

import argparse
import logging
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import yaml

from src.atmosphere import StellarAtmosphere
from src.io.rh_parser import load_atmosphere
from src.io.rh_writer import update_keyword_file, write_perturbed_atmosphere
from src.physics.wave_logic import compute_pulse_grid, compute_snapshot

# =============================================================================
# Logging configuration
# =============================================================================

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-5s | %(name)s — %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("simulation")


# =============================================================================
# Configuration loader
# =============================================================================


def load_config(config_path: str | Path) -> dict:
    """Load and validate the YAML configuration  """
    path = Path(config_path)
    if not path.exists():
        raise FileNotFoundError(f"Configuration file not found: {path}")

    with open(path) as f:
        cfg = yaml.safe_load(f)

    logger.info("Loaded configuration from %s", path)
    return cfg


# =============================================================================
# RH runner
# =============================================================================


def run_rhf1d(run_dir: Path, keyword_file: str, rh_exe: str) -> bool:
    """Execute rhf1d in a working directory"""
    exe_path = Path(rh_exe)
    if exe_path.exists() and not (run_dir / exe_path.name).exists():
        shutil.copy(exe_path, run_dir)

    kw_path = run_dir / keyword_file
    log_path = run_dir / "output.log"

    try:
        with open(log_path, "w") as log_f, open(kw_path) as kw_f:
            subprocess.run(
                [f"./{exe_path.name}"],
                cwd=str(run_dir),
                stdin=kw_f,
                stdout=log_f,
                stderr=log_f,
                check=True,
                timeout=120,
            )
        return True
    except (subprocess.CalledProcessError, FileNotFoundError, OSError) as exc:
        logger.warning("rhf1d failed in %s: %s", run_dir.name, exc)
        return False


# =============================================================================
# Main simulation loop
# =============================================================================


def main(config_path: str = "config/default_params.yaml") -> None:
    """Run the full pulse-propagation simulation.

    Steps- Load atmos, generate pulse propagation grid loop over each timestep.
    Write the perturbed ``.atmos`` file. and optional rhf1d runs for spectra generation.
    """
    cfg = load_config(config_path)

    # --- Shortcuts ---
    paths = cfg["paths"]
    const = cfg["constants"]
    pulse = cfg["pulse"]
    gamma_cfg = cfg["gamma"]
    cal = cfg["calibration"]
    time_cfg = cfg["time"]

    # --- 1. Load reference atmosphere ---
    logger.info("=" * 60)
    logger.info("Gouttebroze & Leibacher (1980) Pulse Simulation")
    logger.info("=" * 60)

    atmos = load_atmosphere(
        source_dir=paths["source_dir"],
        height_file=paths["height_scale_atmos"],
        mass_file=paths["mass_scale_atmos"],
        k_boltzmann=const["k_boltzmann"],
        m_hydrogen=const["m_hydrogen"],
        mu=const["mu_mean_molecular"],
        log_g_sun=const["log_g_sun"],
    )
    logger.info("\n%s", atmos.summary())

    # --- 2. Build propagation grid ---
    grid = compute_pulse_grid(
        atmos,
        gamma_phot=gamma_cfg["photosphere"],
        gamma_chrom=gamma_cfg["chromosphere"],
        z_transition_km=gamma_cfg["transition_height_km"],
        v_base_kms=pulse["v_base_kms"],
        v_saturation_kms=pulse["v_saturation_kms"],
        target_path_km=cal.get("target_path_km"),
        target_front_speed_kms=cal.get("target_front_speed_kms"),
        align_height_km=cal["align_height_km"],
        align_time_s=cal["align_time_s"],
        pulse_duration_s=pulse["duration_s"],
    )

    # --- 3. Time loop ---
    time_steps = np.arange(
        time_cfg["start_s"],
        time_cfg["end_s"] + time_cfg["step_s"],
        time_cfg["step_s"],
    )

    source_dir = Path(paths["source_dir"])
    keyword_file = paths["keyword_file"]
    rh_exe = paths["rh_executable"]
    dir_template = cfg["output"]["dir_template"]

    for t in time_steps:
        # --- Create run directory ---
        run_name = dir_template.format(time=int(t))
        run_dir = Path(run_name)

        if run_dir.exists():
            shutil.rmtree(run_dir)

        ignore = shutil.ignore_patterns("*.log", "rhout", "spectrum*", "*.out")
        shutil.copytree(source_dir, run_dir, ignore=ignore)

        # --- Compute perturbations ---
        snapshot = compute_snapshot(
            sim_time=float(t),
            atmos=atmos,
            grid=grid,
            pulse_duration_s=pulse["duration_s"],
        )

        # --- Write perturbed atmosphere ---
        atmos_filename = f"atmos_t_{int(t)}s.atmos"
        write_perturbed_atmosphere(
            filepath=run_dir / atmos_filename,
            original_lines=atmos.raw_lines,
            snapshot=snapshot,
        )

        # --- Update keyword file ---
        update_keyword_file(
            source_keyword=source_dir / keyword_file,
            dest_keyword=run_dir / keyword_file,
            atmos_filename=atmos_filename,
        )

        # --- Run RH (if executable is available) ---
        if Path(rh_exe).exists() or (run_dir / Path(rh_exe).name).exists():
            run_rhf1d(run_dir, keyword_file, rh_exe)

    logger.info("=" * 60)
    logger.info("Simulation complete: %d timesteps", len(time_steps))
    logger.info("=" * 60)


# =============================================================================
# CLI entry point
# =============================================================================


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Gouttebroze & Leibacher (1980) pulse simulation"
    )
    parser.add_argument(
        "--config",
        default="config/default_params.yaml",
        help="Path to YAML configuration file",
    )
    args = parser.parse_args()
    main(config_path=args.config)
