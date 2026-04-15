# Gouttebroze & Leibacher (1980) Pulse Propagation

**Reproducing Solar Atmospheric Dynamics: Formation of Optically Thick Chromospheric Lines**

This package simulates the propagation of an acoustic pulse through a 1D
solar atmosphere, following the framework similar to Gouttebroze & Leibacher
(1980). The code perturbs a FALC-based atmosphere with
adiabatic velocity, temperature, and density changes, then interfaces with
the RH radiative-transfer code (`rhf1d`) to produce synthetic Mg II k line profiles 
at each timestep.

## Physics Overview

The simulation implements **Experiment (a)** from the paper:

1. A half-sine velocity pulse (duration 50 s, base amplitude 0.01 km/s)
   is injected at the bottom of the atmosphere.
2. The pulse front propagates upward at the local sound speed,
   with amplitude growing via acoustic flux conservation: ρ · c_s · v² = const.
3. At each atmospheric layer, the local perturbations follow adiabatic
   relations (§ III of the paper):
   - δT/T = (γ − 1) · v/c_s
   - δN_e/N_e = v/c_s
4. The adiabatic exponent γ transitions from 1.1 (photosphere, partial H
   ionisation) to 1.67 (chromosphere, fully ionised/neutral).

## Directory Structure

```
gouttebroze_pulse/
├── config/
│   └── default_params.yaml      # All physical constants & simulation parameters
├── src/
│   ├── __init__.py
│   ├── atmosphere.py            # Data class- StellarAtmosphere 
│   ├── physics/
│   │   ├── __init__.py
│   │   ├── thermo.py            # Adiabatic relations, sound speed, EOS
│   │   └── wave_logic.py        # Pulse propagation, travel-time integration
│   └── io/
│       ├── __init__.py
│       ├── rh_parser.py         # Read provided .atmos and mass-scale files
│       └── rh_writer.py         # Prepare perturbed atmospheres for rhf1d
├── run_simulation.py            # Main mechanism/orchestrator
├── README.md
└── requirements.txt
```

## Steps to run

```bash
# 1. Install
pip install numpy pyyaml

# 2. Correct path in config/default_params.yaml and have RH (rhf1d) setup
# 3. Run
python run_simulation.py
```

## References

- Gouttebroze, P. & Leibacher, J. W. 1980, ApJ, 238, 1134
- Fontenla, J. M., Avrett, E. H., & Loeser, R. 1993, ApJ, 406, 319 (FALC)
- Uitenbroek, H. 2001, ApJ, 557, 389 (RH code)

## Author

Rohit Raj
