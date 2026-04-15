"""
Acoustic pulse propagation.
Experiment (a) Gouttebroze & Leibacher impementation.
A single half-sine velocity pulse is injected at the bottom of the
atmosphere and propagates upward at the local sound speed.  As the pulse
climbs into regions of decreasing density, acoustic flux conservation
amplifies the velocity perturbation.

Physical picture
----------------
1. Travel-time through- τ(z) = ∫₀ᶻ dz′ / c_s(z′), integrated from the bottom boundary.

2. Amplitude growth following WKB limit, acoustic energy flux is
   conserved.  Velocity amplitude scales as v(z) = v₀ √(ρ₀ cₛ₀ / ρ(z) cₛ(z)).  
   This produces the signiificant increase in velocity over time/height.

3. At a given layer, the pulse velocity is a half-sine
   of duration Δt = 50 s: v(t) = v_amp · sin(π t_local / Δt) for
   0 ≤ t_local ≤ Δt, where t_local = t − τ(z).

Calibration
-----------
Due to difernce in paper and our model-
Two optional calibration steps match the simulation to the paper's timing:
  (a) Geometric stretch of path length → adjusts total travel time.
  (b) Front-speed targeting → enforces a mean propagation speed of ~10 km/s.
Both are documented in the YAML configuration.

"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

from src.atmosphere import StellarAtmosphere
from src.physics.thermo import (
    adiabatic_density_perturbation,
    adiabatic_temperature_perturbation,
    assign_gamma,
    sound_speed,
)

logger = logging.getLogger(__name__)

FloatArray = npt.NDArray[np.float64]


# =============================================================================
# Data container for the pre-computed propagation grid
# =============================================================================


@dataclass
class PulseGrid:
    """Pre-computed quantities for the pulse at every depth point.

    All arrays are in FALC order (index 0 = top, index -1 = bottom).

    Attributes
    ----------
    arrival_time : Time [s] at which the pulse front arrives at each layer
    velocity_amplitude : Peak velocity [km/s] 
    sound_speed : Adiabatic sound speed [km/s]
    gamma : Adiabatic exponent at each layer
    """

    arrival_time: FloatArray
    velocity_amplitude: FloatArray
    sound_speed: FloatArray
    gamma: FloatArray


# =============================================================================
# Data container for a perturbed snapshot
# =============================================================================


@dataclass
class PerturbedSnapshot:
    """Atmospheric state at a single simulation time.

    Contains the perturbed T, N_e, v, and H populations ready
    to be written to an ``.atmos`` file for ``rhf1d``.
    """

    temperature: FloatArray
    electron_density: FloatArray
    velocity: FloatArray
    h_populations: FloatArray
    active_indices: FloatArray


# =============================================================================
# Travel-time integration
# =============================================================================


def _integrate_travel_time(
    z_bottom_up: FloatArray,
    cs_bottom_up: FloatArray,
    geom_stretch: float = 1.0,
) -> FloatArray:
    """Cumulative travel time from the bottom to each height.

    Uses the trapezoidal rule: Δτ = Δz / ⟨cₛ⟩ for each pair of
    adjacent layers.

    Parameters
    ----------
    z_bottom_up 
    cs_bottom_up 
    geom_stretch : Multiplicative factor on Δz to mimic a taller column 
    (Review later- not really important, remove as needed and in publication)

    Returns- Cumulative travel time [s] at each height, starting from 0 at
        the bottom.
    """
    n = len(z_bottom_up)
    tau = np.zeros(n, dtype=np.float64)
    for i in range(n - 1):
        dz = (z_bottom_up[i + 1] - z_bottom_up[i]) * geom_stretch
        cs_avg = 0.5 * (cs_bottom_up[i] + cs_bottom_up[i + 1])
        tau[i + 1] = tau[i] + dz / cs_avg
    return tau


# =============================================================================
# Flux-conservation amplitude
# =============================================================================


def _amplitude_growth(
    rho_bottom_up: FloatArray,
    cs_bottom_up: FloatArray,
    v_base_kms: float,
    v_saturation_kms: float,
) -> FloatArray:
    """Velocity amplitude at each layer from acoustic flux conservation.

    In the WKB approximation, the acoustic energy flux
    F = ρ cₛ v² is constant along the ray.  Solving for v:

        v(z) = v₀ √( ρ₀ cₛ₀ / ρ(z) cₛ(z) )

    As rho drops by orders of magnitude through the chromosphere, v grows
    rapidly.  We apply a soft (tanh) saturation to prevent unphysical
    supersonic velocities, consistent with the paper's treatment where
    amplitudes are capped near the sound speed.

    Parameters
    ----------
    rho_bottom_up 
    cs_bottom_up
    v_base_kms 
    v_saturation_kms: Soft-clip ceiling [km/s].

    Returns- Peak velocity amplitude [km/s] at each layer.
    """
    flux_bottom = rho_bottom_up[0] * cs_bottom_up[0]
    flux_z = rho_bottom_up * cs_bottom_up
    v_raw = v_base_kms * np.sqrt(flux_bottom / flux_z)

    # Soft saturation: tanh maps smoothly to the ceiling
    v_limited = v_saturation_kms * np.tanh(v_raw / v_saturation_kms)
    return v_limited


# =============================================================================
# Build the propagation grid
# =============================================================================


def compute_pulse_grid(
    atmos: StellarAtmosphere,
    *,
    gamma_phot: float,
    gamma_chrom: float,
    z_transition_km: float,
    v_base_kms: float,
    v_saturation_kms: float,
    target_path_km: float | None,
    target_front_speed_kms: float | None,
    align_height_km: float,
    align_time_s: float,
    pulse_duration_s: float,
) -> PulseGrid:
    """Build the pre-computed propagation grid for all depth points.

    Executes 3 steps- 
      1. Compute sound speed and adiabatic exponent.
      2. Integrate travel times with optional calibration.
      3. Compute amplitude growth via flux conservation.

    Parameters-
    atmos : StellarAtmosphere unperturbed atmosphere
    gamma_phot, gamma_chrom, z_transition_km
        Adiabatic exponent parameters.
    v_base_kms, v_saturation_kms
        Pulse amplitude parameters.
    target_path_km : Stretch the path length to this value [km].
    target_front_speed_kms : Rescale travel times so the mean front speed equals
        this value [km/s].
    align_height_km, align_time_s
        Reference point for time synchronisation (see config).
    pulse_duration_s : = Half-sine duration [s], needed for the alignment offset.

    Returns-
    PulseGrid
        All arrays in FALC order (top to bottom).
    """
    z = atmos.z_km
    gamma = assign_gamma(z, gamma_phot, gamma_chrom, z_transition_km)
    cs_kms = sound_speed(gamma, atmos.pressure, atmos.density)

    # --- Flip to bottom-up for integration ---
    z_up = np.flip(z)
    cs_up = np.flip(cs_kms)
    rho_up = np.flip(atmos.density)

    # --- Geometric stretch ---
    span = z_up[-1] - z_up[0]
    geom_stretch = target_path_km / span if target_path_km else 1.0
    if geom_stretch != 1.0:
        logger.info(
            "Geometric stretch: %.1f km → %.1f km (×%.3f)",
            span, target_path_km, geom_stretch,
        )

    tau_up = _integrate_travel_time(z_up, cs_up, geom_stretch)

    # --- Front-speed calibration ---
    if target_front_speed_kms is not None and target_front_speed_kms > 0:
        total_span = z_up[-1] - z_up[0]
        target_total_time = total_span / target_front_speed_kms
        stretch_factor = target_total_time / tau_up[-1]
        tau_up *= stretch_factor
        logger.info(
            "Front-speed calibration: span=%.0f km, v_target=%.1f km/s, "
            "T_total=%.1f s, stretch=%.3f",
            total_span, target_front_speed_kms, target_total_time,
            stretch_factor,
        )

    # --- Time synchronisation ---
    # Align the pulse *peak* (mid-half-sine) to arrive at the reference
    # height at the requested time.
    idx_ref = int(np.argmin(np.abs(z_up - align_height_km)))
    tau_at_ref = tau_up[idx_ref]
    peak_offset = align_time_s - 0.5 * pulse_duration_s - tau_at_ref
    tau_up += peak_offset
    logger.info(
        "Time sync: ref height %.0f km, τ=%.1f s, offset=%.1f s",
        z_up[idx_ref], tau_at_ref, peak_offset,
    )

    # --- Amplitude growth ---
    v_amp_up = _amplitude_growth(rho_up, cs_up, v_base_kms, v_saturation_kms)

    # --- Flip back to FALC order (top → bottom) ---
    return PulseGrid(
        arrival_time=np.flip(tau_up),
        velocity_amplitude=np.flip(v_amp_up),
        sound_speed=cs_kms,
        gamma=gamma,
    )


# =============================================================================
# Snapshot at a given simulation time
# =============================================================================


def compute_snapshot(
    sim_time: float,
    atmos: StellarAtmosphere,
    grid: PulseGrid,
    pulse_duration_s: float,
) -> PerturbedSnapshot:
    """Compute the perturbed atmospheric state at a single instant.

    For each depth point, we check whether the pulse is currently
    active (0 ≤ t_local ≤ Δt) and, if so, compute the half-sine
    velocity and the resulting adiabatic T and Nₑ perturbations.

    Parameters
    ----------
    sim_time : float
        Current simulation time [s].
    atmos : StellarAtmosphere
        Reference (unperturbed) atmosphere.
    grid : PulseGrid
        Pre-computed propagation grid.
    pulse_duration_s : float
        Half-sine duration [s].

    Returns
    -------
    PerturbedSnapshot
        Perturbed T, Nₑ, v, and H populations for this timestep.
    """
    t_local = sim_time - grid.arrival_time
    active = (t_local >= 0) & (t_local <= pulse_duration_s)

    # --- Velocity: half-sine where active, zero elsewhere ---
    delta_v = np.zeros_like(grid.velocity_amplitude)
    if np.any(active):
        phase = np.pi * t_local[active] / pulse_duration_s
        delta_v[active] = grid.velocity_amplitude[active] * np.sin(phase)

    # --- Adiabatic perturbations ---
    frac_dT = adiabatic_temperature_perturbation(
        delta_v, grid.sound_speed, grid.gamma
    )
    frac_dNe = adiabatic_density_perturbation(delta_v, grid.sound_speed)

    # --- Apply perturbations to the reference state ---
    T_new = atmos.temperature * (1.0 + frac_dT)
    Ne_new = atmos.electron_density * (1.0 + frac_dNe)
    V_new = atmos.velocity + delta_v

    # Scale hydrogen populations by the density perturbation factor.
    # This is a first-order approximation valid for small perturbations;
    # the ionisation balance is assumed frozen (constant-ionisation
    # approximation, as not enough time for energy to dissipate).
    scale = (1.0 + frac_dNe)[:, np.newaxis]
    h_pops_new = atmos.h_populations * scale

    active_indices = np.where(active)[0]

    if len(active_indices) > 0:
        logger.info(
            "t=%5.0f s | Pulse active at indices %d–%d "
            "(z ≈ %.0f–%.0f km, max Δv = %.2f km/s)",
            sim_time,
            active_indices[0],
            active_indices[-1],
            atmos.z_km[active_indices[0]],
            atmos.z_km[active_indices[-1]],
            np.max(np.abs(delta_v)),
        )
    else:
        logger.info("t=%5.0f s | Pulse not in grid", sim_time)

    return PerturbedSnapshot(
        temperature=T_new,
        electron_density=Ne_new,
        velocity=V_new,
        h_populations=h_pops_new,
        active_indices=active_indices,
    )
