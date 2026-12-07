# Computational Modelling

**Pratixit Tripathy** · BSc Mathematics, Modelling and Data Analytics · Constructor University, Bremen

Five undergraduate coursework projects from Computational Modelling, Fall 2026. They examine how mathematical models, numerical algorithms and validation experiments work together across deterministic dynamics, electrostatics, stochastic systems, nonlinear maps and transport equations. The first four projects received a grade of 100%, equivalent to a 1.00 on the German grading scale.

My contributions across these projects include **mathematical derivations, experiment design, analysis, interpretation of results and scientific report writing**. The reports present the mathematical reasoning; the accompanying Python scripts make the numerical procedures available for inspection and reproduction.

## Projects

| Project | Mathematical and computational focus | Materials |
| --- | --- | --- |
| Atmospheric reentry | Coupled ODEs; Euler and midpoint integration; drag; convergence checks | [Overview](01-atmospheric-reentry/) · [Report](01-atmospheric-reentry/report.pdf) · [Code](01-atmospheric-reentry/src/simulation.py) |
| Electrostatics | Poisson/Laplace equations; finite differences; Jacobi, Gauss-Seidel and SOR; residuals | [Overview](02-electrostatics/) · [Report](02-electrostatics/report.pdf) · [Code](02-electrostatics/src/simulation.py) |
| Stochastic traffic | TASEP; current-density relations; phase diagrams; finite-size effects and statistical uncertainty | [Overview](03-stochastic-traffic/) · [Report](03-stochastic-traffic/report.pdf) · [Code](03-stochastic-traffic/src/simulation.py) |
| The Gauss map | Fixed points; stability; bifurcations; Lyapunov exponents; root-finding convergence | [Overview](04-gauss-map/) · [Report](04-gauss-map/report.pdf) · [Code](04-gauss-map/src/simulation.py) |
| Advection equation | Periodic transport; FTCS, upwind, Lax and BTCS; Fourier stability; conservation; convergence and numerical diffusion | [Overview](project-5-advection/) · [Report](project-5-advection/Computational_Modelling_Project_5_Pratixit_Tripathy.pdf) · [Code](project-5-advection/Computational_Modelling_Project_5.py) |

Each project page contains a short explanation, representative figures, a PDF report and run instructions. The submitted reports remain the detailed account of the coursework. This repository organizes that material as a research-internship portfolio.

## Run a short demonstration

Download or clone this repository, then open a terminal in its root directory. Use Python 3.12 and preferably a virtual environment:

```bash
python -m venv .venv
```

Activate it with `source .venv/bin/activate` on macOS/Linux or `.venv\Scripts\activate` in Windows Command Prompt. Install the dependencies for the first four projects, then run their demonstrations:

```bash
python -m pip install -r requirements.txt
python run.py reentry
python run.py electrostatics
python run.py traffic
python run.py gauss
```

For these four projects, the launcher's default `demo` mode uses a short workflow for reviewing the project. **It does not reproduce the full report or run every validation experiment.** Outputs are saved under `outputs/<project-folder>/demo/`, including figures, console output and an `execution.json` record with settings, runtime and package versions. Plot windows are disabled by default; add `--show` to a launcher command to open them.

### Advection demonstration

The advection project uses its own self-contained script. Install its dependencies, including SciPy, then run Parts A and B:

```bash
python -m pip install -r project-5-advection/requirements.txt
python project-5-advection/Computational_Modelling_Project_5.py --parts A B --output outputs/project-5-advection/demo
```

This runs the implementation checks and profile comparisons, including FTCS instability and the effect of the Courant number. It does not run the complete validation and numerical-diffusion experiments in Parts C and D. Figures are saved as PNG and PDF, alongside CSV tables, a `run_info.json` record and a numerical summary. The script saves plots without opening plot windows.

## Full coursework workflows

For the first four projects:

```bash
python run.py reentry --mode full
python run.py electrostatics --mode full
python run.py traffic --mode full
python run.py gauss --mode full
```

Full mode runs the archived scripts with their original scientific settings. It can take substantially longer, especially for the stochastic traffic simulations and parameter sweeps. It saves results separately under `outputs/<project-folder>/full/`. The launcher changes output locations and plotting options, while the original algorithms remain in each project's `src/simulation.py`.

For advection, run the script without restricting the assignment parts:

```bash
python project-5-advection/Computational_Modelling_Project_5.py --output outputs/project-5-advection/full
```

This runs Parts A–D, generating all 13 figures, numerical tables and validation results. The verified full run passed 40 programmed checks. These cover exact shifting at Courant number one, conservation, first-order convergence, sparse/dense solver agreement, extrema and Gaussian-moment predictions. The linear-solver comparison includes a dense solve at 4,000 grid points.

The runtime dependencies across the five projects are **NumPy, Matplotlib, Numba, mpmath, SciPy and threadpoolctl**, installed through the commands above. Numba compiles the traffic-simulation loops and therefore adds an initial compilation delay. mpmath is used for high-precision root-finding validation in the Gauss-map project. SciPy supplies the sparse matrices and LU factorisation for implicit advection; threadpoolctl controls BLAS threading during its solver benchmarks.

## Reading the work

- For deterministic model formulation and convergence, start with **atmospheric reentry**.
- For iterative algorithms, stopping criteria and spatial discretization, see **electrostatics**.
- For stochastic simulation, uncertainty and theoretical comparisons, see **traffic flow**.
- For nonlinear dynamics and mathematical validation, see **the Gauss map**.
- For explicit and implicit PDE solvers, stability, conservation and numerical diffusion, see **advection**.

See [VALIDATION.md](VALIDATION.md) for the documented portfolio-package checks. The [advection overview](project-5-advection/) and its report describe that project's additional validation experiments and numerical conventions. Original scientific references are included in the individual reports where applicable.
