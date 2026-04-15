# Code Submission — Additional Notes
# For: Dr. Karin Lind, Stockholm University
# Rohit Raj — Post-baccalaureate researcher, Center for Astrophysics Harvard | Smithsonian 

## Motivation: the Mg II k asymmetry in Betelgeuse before the Great Dimming

In 2019 September–November, before Betelgeuse's historic optical
dimming (dust obscuring our line of sight), HST/STIS spatially resolved 
ultraviolet spectra revealed changes in the Mg II line 
profiles (Dupree et al. 2020, ApJ 899, 68). The Mg II kblue-red peaks/asymmetry 
changes were consitent with the rise of chromospheric temperature 
and electron density. Dupree et al. (2020) hypothesized that
"variations in the Mg II k-line profiles suggest material moved outwards 
in response to the passage of a Surface Mass Ejection (SME) through the chromsophere."

## Previous calculations/modeling : Gouttebroze & Leibacher (1980)
The modeling of changes in Mg II lines with passage of pulse and oscillations
in chromosphere was worked out in detail for the solar case by Gouttebroze &
Leibacher (1980, ApJ 238, 1134). I focused specifically on their experiment 
(a) — a half-sine velocity pulse propagating upward through a 
1D atmosphere — produces a characteristic sequence in the Mg II k profile:

1. Initially symmetric profile.
2. **Blue asymmetry** (k2V > k2R): the pulse reaches the k2 formation
   region (~1000 km), producing blueshifted photon emission that escapes
   through the motionless overlying atmosphere.
3. **Asymmetry reversal** to red (k2R > k2V): the pulse reaches the k3
   formation region, shifting the central absorption to the blue relative
   to the peaks.
4. The k3 Doppler shift tracks the velocity at a specific atmospheric
   layer with remarkable fidelity (their Fig. 2a).

We observed similar blue enhancement and intensity increase in Betelgeuse 
at end of 2019, although on much larger spatial and temporal scales.

## My code

This package reproduces Experiment (a) from the paper:

- A FALC-type atmosphere is loaded and validated.
- The pulse front propagation time is integrated bottom-to-top using the
  local sound speed.
- Amplitude growth follows acoustic flux conservation (WKB limit):
  rho * cs * v^2 = const, amplifying the base velocity of 0.01 km/s to
  ~14 km/s at chromospheric heights.
- Adiabatic perturbations are computed following the paper's eq. (21).
- Perturbed atmospheres are written in the format required by the RH
  radiative-transfer code (Uitenbroek 2001) to synthesise Mg II k profiles 
  at each timestep.

## Connection to stellar astrophysics!!

The Betelgeuse observations illustrate a broader point: optically thick
resonance lines like Mg II and Ca II encode velocity and thermodynamic
information in their asymmetries, and are good tracer of chromosphere dynamics.
And understanding the non-LTE line formation process in a moving atmosphere.

In the solar case, Gouttebroze & Leibacher showed that the k3 central
reversal that forms in very narrow region higher in chrompshere is a 
reliable velocity diagnostic, while the k2 peak intensities integrate 
over ~1000 km of depth — making them sensitive to temperature but poor velocity
indicators. 

## Few learnings/revisions

- How partial hydrogen ionisation controls the effective gamma and thus the
  thermodynamic response of the photosphere vs. chromosphere.
- The power and limitations of adiabatic / WKB approximations for wave
  propagation in stratified atmospheres.
- Practical experience with the RH code for non-LTE line formation.
- The importance of contribution functions vs. origin functions for
  understanding what a spectral feature actually measures.

## Limitations or difference in setup from the paper

- The paper solves the full nonlinear hydrodynamic equations (continuity,
  momentum, energy) on a Lagrangian grid to obtain the time-dependent 
  atmospheric state. This code instead applies analytic WKB amplitude 
  growth and linearised adiabatic relations (their eq. 21) to a static FALC 
  reference atmosphere.  The velocity, temperature, and density perturbations are
  therefore first-order approximations and valid for small-amplitude pulses. This was
  done keeping in mind that for Betelgeuse we need to use this method.
- My code produces a sequence of independent perturbed atmospheres/snapshots on a
  fixed Eulerian height grid and feeds each one separately to the RH code
  (rhf1d). The radiative transfer at each timestep is therefore fully
  NLTE but has no memory of the previous snapshot.
- My input model is FALC which covers slightly smaller region.
- The hydrogen level populations are simply scaled by the density perturbation factor
 (following constant ionization assumption of paper). This is adequate for small 
  amplitudes but would need to be replaced by a time-dependent statistical 
  equilibrium calculation for large perturbations where the radiation 
  field itself is altered.

## References

- Dupree, A. K. et al. 2020, ApJ, 899, 68
- Dupree, A. K. et al. 2022, ApJ, 936, 18
- Gouttebroze, P. & Leibacher, J. W. 1980, ApJ, 238, 1134
- Lobel, A. & Dupree, A. K. 2001, ApJ, 558, 815
- Uitenbroek, H. 2001, ApJ, 557, 389
