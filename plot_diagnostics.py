#!/usr/bin/env python3
"""
Quick diagnostic plots for the pulse simulation.

Two figures to visualize perturbations:
  1. Velocity vs. height at several timesteps
  2. Temperature perturbation vs. height at the same timesteps

Neat verification that amplitude growth is physical before doing
radiative-transfer runs.

Usage-
    python plot_diagnostics.py [--config config/default_params.yaml]
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import numpy as np
import yaml

logging.basicConfig(level=logging.INFO, format="%(message)s")
logger = logging.getLogger(__name__)


def main(config_path: str = "config/default_params.yaml") -> None:
    """Generate diagnostic plots without running rhf1d."""
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        logger.error(
            "matplotlib is required for plotting. "
            "Install with: pip install matplotlib"
        )
        return

    from src.io.rh_parser import load_atmosphere
    from src.physics.wave_logic import compute_pulse_grid, compute_snapshot

    # --- Load config ---
    with open(config_path) as f:
        cfg = yaml.safe_load(f)

    paths = cfg["paths"]
    const = cfg["constants"]
    pulse = cfg["pulse"]
    gamma_cfg = cfg["gamma"]
    cal = cfg["calibration"]

    # --- Load atmosphere ---
    atmos = load_atmosphere(
        source_dir=paths["source_dir"],
        height_file=paths["height_scale_atmos"],
        mass_file=paths["mass_scale_atmos"],
        k_boltzmann=const["k_boltzmann"],
        m_hydrogen=const["m_hydrogen"],
        mu=const["mu_mean_molecular"],
        log_g_sun=const["log_g_sun"],
    )

    # --- Build pulse grid ---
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

    # --- Compute snapshots at selected times ---
    plot_times = [200, 250, 280, 300, 330, 360, 390]
    z = atmos.z_km

    fig, axes = plt.subplots(1, 2, figsize=(13, 6), sharey=True)
    cmap = plt.cm.viridis  # type: ignore[attr-defined]
    colors = [cmap(i / (len(plot_times) - 1)) for i in range(len(plot_times))]

    for t, color in zip(plot_times, colors):
        snap = compute_snapshot(
            sim_time=float(t),
            atmos=atmos,
            grid=grid,
            pulse_duration_s=pulse["duration_s"],
        )

        # Velocity perturbation (= snap.velocity - atmos.velocity)
        delta_v = snap.velocity - atmos.velocity
        delta_T_frac = (snap.temperature - atmos.temperature) / atmos.temperature

        axes[0].plot(delta_v, z, color=color, label=f"t = {t} s", linewidth=1.2)
        axes[1].plot(
            delta_T_frac * 100, z, color=color, label=f"t = {t} s", linewidth=1.2
        )

    # --- Formatting ---
    axes[0].set_xlabel("Δv [km/s]", fontsize=12)
    axes[0].set_ylabel("Height [km]", fontsize=12)
    axes[0].set_title("Velocity Perturbation", fontsize=13)
    axes[0].legend(fontsize=9, loc="upper left")
    axes[0].axvline(0, color="grey", linewidth=0.5, linestyle="--")
    axes[0].set_ylim(z[-1], z[0])

    axes[1].set_xlabel("δT / T  [%]", fontsize=12)
    axes[1].set_title("Temperature Perturbation", fontsize=13)
    axes[1].legend(fontsize=9, loc="upper left")
    axes[1].axvline(0, color="grey", linewidth=0.5, linestyle="--")

    fig.suptitle(
        "Gouttebroze & Leibacher (1980) — Pulse Propagation Diagnostics",
        fontsize=14,
        fontweight="bold",
    )
    plt.tight_layout()

    outpath = Path("pulse_diagnostics.png")
    fig.savefig(outpath, dpi=150)
    logger.info("Saved: %s", outpath)
    plt.show()

    # --- Second figure: amplitude growth and sound speed profile ---
    fig2, ax2 = plt.subplots(1, 2, figsize=(12, 5), sharey=True)

    ax2[0].plot(grid.velocity_amplitude, z, "k-", linewidth=1.5)
    ax2[0].set_xlabel("Peak Velocity Amplitude [km/s]", fontsize=12)
    ax2[0].set_ylabel("Height [km]", fontsize=12)
    ax2[0].set_title("WKB Amplitude Growth (ρ cₛ v² = const)", fontsize=12)
    ax2[0].set_ylim(z[-1], z[0])

    ax2[1].plot(grid.sound_speed, z, "b-", linewidth=1.5)
    ax2[1].set_xlabel("Sound Speed [km/s]", fontsize=12)
    ax2[1].set_title("Adiabatic Sound Speed Profile", fontsize=12)
    ax2[1].set_ylim(z[-1], z[0])

    fig2.suptitle("Atmosphere Structure", fontsize=14, fontweight="bold")
    plt.tight_layout()

    outpath2 = Path("atmosphere_structure.png")
    fig2.savefig(outpath2, dpi=150)
    logger.info("Saved: %s", outpath2)
    plt.show()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Diagnostic plots")
    parser.add_argument("--config", default="config/default_params.yaml")
    args = parser.parse_args()
    main(config_path=args.config)
