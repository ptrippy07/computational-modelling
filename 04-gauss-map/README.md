# Nonlinear Dynamics of the Gauss Map

**Course project · Computational Modelling · Constructor University · Fall 2026**

Study the iterated map

$$x_{n+1}=\exp(-\alpha x_n^2)+\beta.$$

The project connects fixed-point and orbit stability with numerical bifurcation diagrams, Lyapunov exponents and root-finding algorithms.

[Read the report](report.pdf) · [Inspect the Python implementation](src/simulation.py)

## Methods and interpretation

The investigation examines periodic and chaotic behaviour, sensitivity to initial conditions, coexisting attractors and parameter continuation. Bisection, Newton and secant methods are compared using root errors, residuals and observed convergence orders.

Validation includes known nonlinear equations, finite-difference derivative checks, an exact superstable fixed-point case and an independently located period-two orbit. High-precision arithmetic with mpmath separates asymptotic convergence from floating-point rounding effects.

## Representative result

![Bifurcation diagram and Lyapunov estimates for alpha equal to 4.9](figures/bifurcation.png)

This figure comes from the existing report source. The short demo generates a lower-resolution illustration and does not reproduce the complete continuation or cascade calculations.

## Run

From the repository root:

```bash
python run.py gauss
python run.py gauss --mode full
```

The demo uses 300 parameter samples, 400 transient iterations and 64 retained states, then executes the original root-solver validation, including its high-precision calculations. Full mode runs the original bifurcation, continuation and validation workflow. Results go to `outputs/04-gauss-map/<mode>/`.

## My contribution

Mathematical derivations, experiment design, stability and convergence analysis, interpretation of nonlinear dynamics, and report writing.
