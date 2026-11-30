# Stochastic Traffic Flow

**Course project · Computational Modelling · Constructor University · Fall 2026**

Investigate the totally asymmetric simple exclusion process (TASEP): particles move in one direction along a lattice, provided the next site is empty. A periodic ring conserves particle number; an open chain exchanges particles at its boundaries.

[Read the report](report.pdf) · [Inspect the Python implementation](src/simulation.py)

## Methods and interpretation

Random-sequential and parallel updates are compared through current-density relations, density profiles, space-time plots and the open-chain phase diagram. The investigation also examines rarefaction and shock behaviour.

Statistical analysis accounts for equilibration and uses block-based uncertainty estimates. Validation includes small systems, finite-size results, conservation and particle-hole symmetry. Numba accelerates repeated simulation loops.

## Representative results

![Current-density relations for random-sequential and parallel updates](figures/current-density.png)

![Open-chain current and density phase diagrams](figures/phase-diagram.png)

These figures were recovered from the existing report source, rather than produced by the reduced portfolio demo. Their statistical interpretation is discussed in the report.

## Run

From the repository root:

```bash
python run.py traffic
python run.py traffic --mode full
```

The demo uses a 100-site periodic chain, 2,048 equilibration sweeps and 8,192 measurement sweeps with the archived seed. It outputs a density profile, measured current, uncertainties and a conservation check. It is an illustration, not a reproduction of the phase diagrams or full validation suite.

Full mode retains the original grids, long coexistence runs and transient experiments. It can be computationally intensive, with a one-time Numba compilation delay. Outputs go to `outputs/03-stochastic-traffic/<mode>/`.

## My contribution

Mathematical derivations, experiment design, analysis of stochastic behaviour and uncertainty, comparison with theoretical results, interpretation, and report writing.
