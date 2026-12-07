# Finite-Difference Schemes for the Advection Equation

**Pratixit Tripathy · Computational Modeling · Constructor University Bremen · Fall 2026**

A numerical comparison of four finite-difference schemes for one-dimensional,
constant-speed advection on a periodic domain. The project examines stability,
accuracy, conservation, numerical diffusion, and the difference between stable
time stepping and faithful transport.

The physical model is

$$
\frac{\partial u}{\partial t}+c\frac{\partial u}{\partial x}=0,
\qquad x\in[0,1),\qquad c=1.
$$

The exact solution translates the initial profile around the periodic domain:

$$
u(x,t)=u_0\bigl((x-ct)\bmod1\bigr).
$$

After one period, the exact profile returns to its starting position without
changing shape. Gaussian, square-pulse, and sine initial data reveal the errors
introduced by each numerical scheme.

## Report and implementation

- [Final report (PDF)](Computational_Modelling_Project_5_Pratixit_Tripathy.pdf)
- [Self-contained Python implementation](Computational_Modelling_Project_5.py)
- [Python dependencies](requirements.txt)

## Numerical methods

| Scheme | Implementation | Stability for this problem |
|---|---|---|
| FTCS | Forward time and centred space | Unstable for nonzero Courant number |
| Upwind | Backward spatial difference for positive transport speed | Stable for $0\le C\le1$ |
| Lax–Friedrichs | Neighbour averaging with a centred transport term | Stable for $|C|\le1$ |
| BTCS | Backward time and centred space; sparse implicit solve | Fourier stable for all $C$ |

The Courant number is $C=c\Delta t/\Delta x$. Explicit updates use NumPy array
operations and `np.roll` for periodic boundaries, without loops over spatial grid
points. BTCS uses a sparse matrix with periodic corner entries; its LU
factorisation is computed once and reused throughout each run.

## Run the project

The verified environment used **Python 3.12.16**. From this folder, install the
pinned dependencies and run the script:

```bash
python -m pip install -r requirements.txt
python Computational_Modelling_Project_5.py
```

The script generates its own initial data. It requires no external dataset,
LaTeX installation, or graphical display.

To run selected parts:

```bash
python Computational_Modelling_Project_5.py --parts A
python Computational_Modelling_Project_5.py --parts A B
python Computational_Modelling_Project_5.py --parts C --output results_part_C
python Computational_Modelling_Project_5.py --parts D --output results_part_D
```

| Part | Purpose |
|---|---|
| A | One-step implementations, periodic wrapping, constant preservation, and Fourier-mode checks |
| B | Profile comparisons, FTCS instability, Courant-number dependence, and runtime/error comparisons |
| C | The five required validation experiments, including convergence and sparse/dense solver comparisons |
| D | Gaussian centre/variance measurements and numerical-diffusion comparisons |

Part C includes dense linear solves at $N=4000$. The optional animation is not
implemented.

## Generated output

By default, results are written to `project5_results/` beside the script:

| Location | Contents |
|---|---|
| `figures/` | Thirteen figures, each exported as PNG and PDF |
| `tables/` | Numerical results, timings, validation checks, and run metadata as CSV; the six-point matrix as text |
| `run_info.json` | Software versions, model parameters, and check results |
| `RESULTS_SUMMARY.md` | Automatically generated findings and interpretation notes |

Generated output is excluded from Git by the project ignore rules. The two PNG
figures below are included as repository previews. Re-running the program
recreates the complete set of figures and tables. Timings depend on the machine.

## Selected results

### Transport after one period

![Gaussian transported for one period using upwind, Lax and BTCS at N=200 and C=0.5](figures/scheme_comparison.png)

At $C=0.5$, upwind and BTCS have the same leading numerical diffusion coefficient
and produce similar spreading. Lax has three times as much leading diffusion.
Upwind preserves the initial bounds, while BTCS can introduce overshoots near
discontinuities. At $C=1$, upwind and Lax reduce to exact one-cell shifts and
reproduce the sampled profile exactly after one lap.

### Convergence and instability

![First-order convergence for the stable schemes and unstable FTCS growth under refinement](figures/convergence.png)

For sine initial data at fixed $C=0.5$, the finest-pair observed orders are
approximately **0.9956** for upwind, **0.9867** for Lax, and **0.9956** for BTCS.
The three stable schemes therefore approach first-order convergence in this
experiment. FTCS amplifies rounding disturbances so strongly that refining the
grid eventually makes the computed solution dramatically worse.

## Validation and numerical details

The verified full run passed **40 programmed checks**, covering exact shifting,
periodic mass conservation, convergence, linear-solver accuracy, preservation or
violation of extrema, and Gaussian-moment predictions.

- **Final-time handling:** a uniform time step is slightly reduced when needed
  to reach the final time exactly. Both requested and actual Courant numbers
  are recorded. The fixed-$C=0.5$ convergence and $C=1$ exactness runs need no
  adjustment.
- **Discrete pulse mass:** strict endpoint inequalities give 39 occupied grid
  points at $N=200$, so the sampled initial mass is $0.195$. Conservation is
  checked against that sampled value.
- **Unstable moments:** raw signed moments are retained, but experiments that
  fail the Gaussian-moment diagnostics are flagged rather than interpreted as
  meaningful physical diffusion measurements.
- **Stability and accuracy:** BTCS allows large stable steps, but increasing
  its time step increases artificial diffusion. Stability alone does not ensure
  accurate transport or preservation of extrema.

The report contains the mathematical derivations, numerical tables, and detailed
Testing Method / Expected Results / Obtained Results discussions.
