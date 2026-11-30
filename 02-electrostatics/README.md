# Electrostatics

**Course project · Computational Modelling · Constructor University · Fall 2026**

Study electrostatic potentials in a grounded box containing a charge cloud, a square coaxial geometry and an L-shaped region. The governing equations are the two-dimensional Poisson equation and its charge-free Laplace special case, with prescribed boundary potentials.

[Read the report](report.pdf) · [Inspect the Python implementation](src/simulation.py)

## Methods and interpretation

Finite differences turn the boundary-value problem into a system solved by Jacobi, Gauss-Seidel and successive over-relaxation (SOR). The analysis compares iteration counts and convergence, interprets potential and electric-field distributions, and examines how grid refinement affects error.

The validation experiments include an exact polynomial solution, residual-based versus update-based stopping, order-of-accuracy checks, symmetry and coordinate orientation. A key issue is whether a small update actually provides adequate evidence that the discrete equations have been solved accurately.

## Representative results

![Electrostatic potential and electric field in a grounded box](figures/potential-and-field.png)

![Spatial accuracy under grid refinement](figures/grid-refinement.png)

These figures come from the report's existing source material; the short demo uses a smaller grid for a fast demonstration.

## Run

From the repository root:

```bash
python run.py electrostatics
python run.py electrostatics --mode full
```

The demo plots the three geometries using SOR with 20 intervals per axis and a residual tolerance of `1e-6`. It does not run the complete method-comparison or validation suite. Full mode retains the archived script's grids and tests. Results go to `outputs/02-electrostatics/<mode>/`.

## My contribution

Mathematical derivations, design of numerical comparisons and validation experiments, error analysis, interpretation of potential and field distributions, and report writing.
