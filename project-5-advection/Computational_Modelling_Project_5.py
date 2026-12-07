#!/usr/bin/env python3
"""Project 5 (Fall 2026): finite differences for periodic linear advection.

Run all parts:
    python Computational_Modelling_Project_5.py
Run selected parts while learning the code:
    python Computational_Modelling_Project_5.py --parts A B

Dependencies: numpy, scipy, matplotlib. Optional: threadpoolctl for controlled
linear-algebra timings. No external data or LaTeX installation is required.
Figures (PNG and PDF), CSV tables, numerical checks, and a summary are saved
automatically in project5_results beside this script, unless --output is given.

Notation: u[j] is u_j^n; np.roll(u, 1)[j] is u_{j-1}^n. Indices wrap around.
All physical parameters and initial profiles follow cm_5_26.pdf.
"""

from __future__ import annotations

import argparse
import csv
import json
import platform
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

import matplotlib

matplotlib.use("Agg")  # Save figures reliably, including on computers without a display.
import matplotlib.pyplot as plt
import numpy as np
import scipy
from scipy import linalg, sparse
from scipy.sparse.linalg import splu

try:
    from threadpoolctl import threadpool_limits
except ImportError:
    threadpool_limits = None


# ============================================================================
# PART A: equation, profiles, one-step methods, and common time driver
# ============================================================================

SPEED = 1.0
LENGTH = 1.0
SIGMA0 = 0.03
CENTER0 = 0.3
SCHEMES = ("ftcs", "upwind", "lax", "implicit")
STABLE_SCHEMES = ("upwind", "lax", "implicit")
LABEL = {"ftcs": "FTCS", "upwind": "Upwind", "lax": "Lax", "implicit": "BTCS"}
COLOR = {"ftcs": "#b33b34", "upwind": "#2166ac", "lax": "#d88700", "implicit": "#6e4aa0"}


def initial_profile(x: np.ndarray, profile: str) -> np.ndarray:
    """The supplied initial data, periodically extended from [0, 1)."""
    x = np.asarray(x) % LENGTH
    if profile == "gaussian":
        return np.exp(-0.5 * ((x - CENTER0) / SIGMA0) ** 2)
    if profile == "square":
        # Strict inequalities are intentional: u0 = 0 at x = 0.2 and x = 0.4.
        return ((x > 0.2) & (x < 0.4)).astype(float)
    if profile == "sine":
        return np.sin(2.0 * np.pi * x / LENGTH)
    raise ValueError(f"Unknown initial profile: {profile}")


def exact_solution(x: np.ndarray, t: float, profile: str, c: float = SPEED) -> np.ndarray:
    """Exact translation with periodic wraparound: u0((x - c*t) mod 1)."""
    laps = c * t / LENGTH
    if abs(laps - round(laps)) < 1e-13:
        return initial_profile(np.asarray(x), profile)
    return initial_profile((np.asarray(x) - c * t) % LENGTH, profile)


def ftcs_step(u: np.ndarray, C: float) -> np.ndarray:
    """Forward time, central space; unstable for nonzero C in this problem."""
    return u - 0.5 * C * (np.roll(u, -1) - np.roll(u, 1))


def upwind_step(u: np.ndarray, C: float) -> np.ndarray:
    """Positive-speed upwind stencil; convex average when 0 <= C <= 1."""
    return (1.0 - C) * u + C * np.roll(u, 1)


def lax_step(u: np.ndarray, C: float) -> np.ndarray:
    """Lax-Friedrichs: the old centre value is replaced by a neighbour average."""
    left, right = np.roll(u, 1), np.roll(u, -1)
    return 0.5 * (1.0 + C) * left + 0.5 * (1.0 - C) * right


def implicit_matrix(N: int, C: float) -> sparse.csc_matrix:
    """A u_new = u_old, including both periodic corner entries.

    Row j: -C/2 * u_new[j-1] + u_new[j] + C/2 * u_new[j+1].
    Hence A[0, N-1] = -C/2 and A[N-1, 0] = +C/2.
    """
    if N < 3:
        raise ValueError("Use N >= 3 so the left and right neighbours are distinct.")
    A = sparse.diags(
        (-0.5 * C * np.ones(N - 1), np.ones(N), 0.5 * C * np.ones(N - 1)),
        offsets=(-1, 0, 1), shape=(N, N), format="lil",
    )
    A[0, N - 1] = -0.5 * C
    A[N - 1, 0] = 0.5 * C
    return A.tocsc()


def make_stepper(scheme: str, N: int, C: float):
    """Return a one-step callable. BTCS is factorised ONCE for this run."""
    if scheme == "implicit":
        lu = splu(implicit_matrix(N, C))
        return lu.solve
    methods = {"ftcs": ftcs_step, "upwind": upwind_step, "lax": lax_step}
    if scheme not in methods:
        raise ValueError(f"Unknown scheme: {scheme}")
    method = methods[scheme]
    return lambda u: method(u, C)


def time_grid(N: int, C_requested: float, final_time: float, c: float = SPEED):
    """Use a UNIFORM dt and hit the final time exactly.

    If t / (C_requested*dx/c) is not integral, round the step count UP and
    reduce dt slightly. This keeps one constant implicit matrix per run.
    Every result records both C_requested and the actual C used. All C=1
    exactness runs and fixed-C=0.5 convergence runs need no adjustment.
    """
    if N < 3 or C_requested <= 0 or c <= 0 or final_time < 0:
        raise ValueError("Require N >= 3, C > 0, c > 0, and final_time >= 0.")
    dx = LENGTH / N
    if final_time == 0:
        return 0, 0.0, C_requested
    q = final_time / (C_requested * dx / c)
    nearest = round(q)
    steps = nearest if abs(q - nearest) <= 1e-11 * max(1.0, q) else int(np.ceil(q))
    steps = max(1, steps)
    dt = final_time / steps
    return steps, dt, c * dt / dx


@dataclass
class Run:
    x: np.ndarray
    u0: np.ndarray
    u: np.ndarray
    scheme: str
    profile: str
    t: float
    dx: float
    dt: float
    C_requested: float
    C: float
    steps: int
    times: np.ndarray
    mass: np.ndarray
    l1_mass: np.ndarray
    minimum: np.ndarray
    maximum: np.ndarray
    max_abs: np.ndarray
    setup_seconds: float
    stepping_seconds: float
    c: float


def simulate(scheme: str, profile: str, N: int, C: float, final_time: float,
             *, track: bool = False, c: float = SPEED) -> Run:
    """Evolve a profile; only time is looped over, never spatial grid points.

    Tracking stores scalar diagnostics, not a potentially large array of states.
    Disable it for convergence studies and timing comparisons.
    """
    x = np.arange(N, dtype=float) * LENGTH / N
    u0 = initial_profile(x, profile)
    u = u0.copy()
    steps, dt, actual_C = time_grid(N, C, final_time, c)
    start = perf_counter()
    step = make_stepper(scheme, N, actual_C)
    setup_seconds = perf_counter() - start
    histories = np.empty((6, steps + 1)) if track else np.empty((6, 0))

    def record(k):
        histories[:, k] = (
            np.sum(u) * LENGTH / N,
            np.sum(np.abs(u)) * LENGTH / N,
            np.min(u), np.max(u), np.max(np.abs(u)), k * dt,
        )

    if track:
        record(0)
    start = perf_counter()
    for k in range(1, steps + 1):
        u = step(u)
        if not np.all(np.isfinite(u)):
            raise FloatingPointError(f"Non-finite {scheme} values at step {k}.")
        if track:
            record(k)
    stepping_seconds = perf_counter() - start
    mass, l1_mass, minimum, maximum, max_abs, times = histories
    return Run(x, u0, u, scheme, profile, final_time, LENGTH / N, dt,
               C, actual_C, steps, times, mass, l1_mass, minimum, maximum,
               max_abs, setup_seconds, stepping_seconds, c)


def amplification(scheme: str, theta, C: float):
    """Analytic one-step Fourier factor for exp(i*j*theta)."""
    if scheme == "ftcs":
        return 1.0 - 1j * C * np.sin(theta)
    if scheme == "upwind":
        return 1.0 - C + C * np.exp(-1j * theta)
    if scheme == "lax":
        return np.cos(theta) - 1j * C * np.sin(theta)
    if scheme == "implicit":
        return 1.0 / (1.0 + 1j * C * np.sin(theta))
    raise ValueError(scheme)


# ============================================================================
# Output helpers: figures, tables, run metadata, and explicit validation checks
# ============================================================================

class Output:
    def __init__(self, path: Path):
        self.path = path
        for name in ("figures", "tables"):
            (path / name).mkdir(parents=True, exist_ok=True)
        self.checks = []
        self.runs = []
        self.notes = []

    def figure(self, fig, name):
        fig.savefig(self.path / "figures" / f"{name}.png", dpi=180, bbox_inches="tight")
        fig.savefig(self.path / "figures" / f"{name}.pdf", bbox_inches="tight")
        plt.close(fig)

    def table(self, name, rows):
        rows = list(rows)
        if not rows:
            return
        with (self.path / "tables" / f"{name}.csv").open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)

    def check(self, name, condition, expected, obtained):
        row = dict(test=name, passed=bool(condition), expected=str(expected), obtained=str(obtained))
        self.checks.append(row)
        print(f"  {'PASS' if condition else 'FAIL'}: {name}: {obtained}")

    def run(self, scheme, profile, N, C, t, **kwargs):
        r = simulate(scheme, profile, N, C, t, **kwargs)
        self.runs.append(dict(
            scheme=scheme, profile=profile, N=N, final_time=t,
            C_requested=C, C_actual=r.C, dt=r.dt, steps=r.steps,
            setup_seconds=r.setup_seconds, stepping_seconds=r.stepping_seconds,
            max_error=float(np.max(np.abs(r.u - reference(r)))),
            min_u=float(r.u.min()), max_u=float(r.u.max()),
        ))
        return r

    def finish(self, parts):
        self.table("run_metadata", self.runs)
        self.table("validation_checks", self.checks)
        metadata = {
            "parts": parts, "python": platform.python_version(),
            "numpy": np.__version__, "scipy": scipy.__version__,
            "matplotlib": matplotlib.__version__, "speed": SPEED,
            "length": LENGTH, "sigma0": SIGMA0,
            "time_policy": "uniform dt; hit t exactly; actual C <= requested C",
            "checks": self.checks,
        }
        (self.path / "run_info.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
        count = sum(row["passed"] for row in self.checks)
        text = ["# Project 5: generated numerical results", "",
                f"Executed parts: {', '.join(parts)}.",
                f"Validation checks passed: {count}/{len(self.checks)}.", "",
                "## Interpretation and observed results", ""] + self.notes
        text += ["", "## Output conventions", "",
                 "Figures are saved as PNG and PDF; tables contain full-precision values.",
                 "C_requested and C_actual are recorded separately. A uniform time step is",
                 "slightly reduced when needed to reach the final time exactly.",
                 "Timings are measurements on this computer, not universal constants.",
                 "The optional animation is not implemented."]
        (self.path / "RESULTS_SUMMARY.md").write_text("\n".join(text) + "\n", encoding="utf-8")
        failures = [row["test"] for row in self.checks if not row["passed"]]
        if failures:
            raise AssertionError("Unexpected validation failures: " + ", ".join(failures))
        print(f"\nSaved results to {self.path.resolve()} ({count} checks passed).")


def reference(r: Run):
    # At complete periods, using the original array avoids floating-point modulo
    # ambiguity exactly at the discontinuous square-pulse endpoints.
    laps = r.c * r.t / LENGTH
    if abs(laps - round(laps)) < 1e-13:
        return r.u0.copy()
    return exact_solution(r.x, r.t, r.profile, r.c)


def courant_label(r: Run):
    if abs(r.C - r.C_requested) < 1e-12:
        return f"C={r.C:g}"
    return f"C requested={r.C_requested:g}; used={r.C:.5f}"


def plot_profile(ax, r: Run):
    # Append the periodic endpoint to make the closure visible, without storing
    # a duplicate grid point in the numerical calculation.
    x = np.append(r.x, LENGTH)
    ax.plot(x, np.append(reference(r), reference(r)[0]), "k--", lw=1.5, label="Exact")
    ax.plot(x, np.append(r.u, r.u[0]), color=COLOR[r.scheme], lw=1.2, label=LABEL[r.scheme])
    ax.set(xlabel="x", ylabel="u", xlim=(0, LENGTH))
    ax.grid(alpha=0.25)


def part_a(out: Output):
    print("\nPART A: basic implementation checks")
    # Test the direction of transport and periodic wrapping independently.
    u = np.zeros(8)
    u[-1] = 1.0
    for scheme in ("upwind", "lax"):
        got = make_stepper(scheme, len(u), 1.0)(u)
        expected = np.zeros_like(u)
        expected[0] = 1.0
        out.check(f"{scheme}: shift crosses the periodic boundary",
                  np.array_equal(got, expected), "last entry moves to first", got.tolist())
    # A constant must stay constant under every stencil, including BTCS.
    for scheme in SCHEMES:
        got = make_stepper(scheme, 32, 0.5)(np.full(32, 2.5))
        error = np.max(np.abs(got - 2.5))
        out.check(f"{scheme}: constant profile", error < 1e-13,
                  "max error < 1e-13", f"{error:.3e}")
    # Fourier modes are a separate analytic oracle for stencil signs and factors.
    N, k, C = 64, 7, 0.5
    theta = 2 * np.pi * k / N
    mode = np.exp(1j * theta * np.arange(N))
    for scheme in SCHEMES:
        step = make_stepper(scheme, N, C)
        got = step(mode.real) + 1j * step(mode.imag)
        error = np.max(np.abs(got - amplification(scheme, theta, C) * mode))
        out.check(f"{scheme}: Fourier amplification", error < 1e-13,
                  "max error < 1e-13", f"{error:.3e}")


# ============================================================================
# PART B: prescribed comparisons and instability plots
# ============================================================================

def part_b(out: Output):
    print("\nPART B: profile comparisons")
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.5), constrained_layout=True)
    for ax, t in zip(axes, (0.0, 0.03, 0.06)):
        r = out.run("ftcs", "square", 200, 0.5, t)
        plot_profile(ax, r)
        ax.set_title(f"FTCS: t={t:g}, C=0.5")
        ax.legend(fontsize=8)
    out.figure(fig, "B1_ftcs_snapshots")

    fig, ax = plt.subplots(figsize=(7, 4), constrained_layout=True)
    growth_rows = []
    for C in (0.5, 0.1):
        r = out.run("ftcs", "square", 200, C, 0.3, track=True)
        ax.semilogy(r.times, r.max_abs, label=courant_label(r))
        growth_rows.extend(dict(C_requested=C, C_actual=r.C, time=t, max_abs=a)
                           for t, a in zip(r.times, r.max_abs))
    ax.set(xlabel="t", ylabel="max |u|", title="FTCS: reducing dt slows the growth but does not stabilise the scheme")
    ax.legend()
    ax.grid(alpha=0.25)
    out.figure(fig, "B1_ftcs_growth")
    out.table("B1_ftcs_growth", growth_rows)

    for scheme, values in (("upwind", (0.25, 0.5, 1.0, 1.05)),
                           ("lax", (0.25, 0.5, 1.0, 1.05)),
                           ("implicit", (0.5, 1.0, 2.0, 5.0))):
        fig, axes = plt.subplots(2, 2, figsize=(10, 7), constrained_layout=True)
        for ax, C in zip(axes.flat, values):
            r = out.run(scheme, "square", 200, C, 1.0)
            plot_profile(ax, r)
            ax.set_title(courant_label(r), fontsize=10)
            ax.legend(fontsize=8)
        fig.suptitle(f"{LABEL[scheme]}: square pulse after one period, N=200")
        out.figure(fig, f"B2_{scheme}_courant_comparison")

    errors = []
    for profile in ("gaussian", "square"):
        fig, ax = plt.subplots(figsize=(8, 4), constrained_layout=True)
        for scheme in STABLE_SCHEMES:
            r = out.run(scheme, profile, 200, 0.5, 1.0)
            ax.plot(r.x, r.u, color=COLOR[scheme], label=LABEL[scheme])
            errors.append(dict(profile=profile, scheme=scheme, C=r.C,
                               L1_error=r.dx * np.sum(np.abs(r.u - r.u0)),
                               Linf_error=np.max(np.abs(r.u - r.u0))))
        ax.plot(r.x, r.u0, "k--", lw=1.5, label="Exact")
        ax.set(xlabel="x", ylabel="u", title=f"{profile.capitalize()}: one period, N=200, C=0.5")
        ax.legend()
        ax.grid(alpha=0.25)
        out.figure(fig, f"B3_{profile}_comparison")
    out.table("B3_profile_errors", errors)

    # Compare complete runs (setup + stepping), with tracking disabled for all.
    timings = []
    for scheme, C in (("upwind", 0.5), ("lax", 0.5), ("implicit", 0.5),
                      ("upwind", 1.0), ("lax", 1.0), ("implicit", 5.0)):
        samples = [simulate(scheme, "square", 200, C, 1.0) for _ in range(5)]
        timings.append(dict(scheme=scheme, C=samples[0].C, steps=samples[0].steps,
                            median_total_seconds=np.median([s.setup_seconds + s.stepping_seconds for s in samples]),
                            L1_error=samples[0].dx * np.sum(np.abs(samples[0].u - samples[0].u0))))
    out.table("B4_complete_run_timings", timings)
    # Stability is a statement about ALL Fourier modes, not just a smooth sine.
    theta = np.linspace(0, np.pi, 4097)
    fig, axes = plt.subplots(2, 2, figsize=(10, 7), constrained_layout=True)
    stability_rows = []
    for ax, scheme in zip(axes.flat, SCHEMES):
        for C in (0.5, 1.0, 1.05, 2.0):
            gain = np.abs(amplification(scheme, theta, C))
            ax.plot(theta / np.pi, gain, label=f"C={C:g}")
            stability_rows.append(dict(scheme=scheme, C=C, maximum_gain=gain.max(),
                                       stable_all_modes=bool(gain.max() <= 1 + 1e-12)))
        ax.axhline(1, color="black", ls="--", lw=1)
        ax.set(xlabel="Fourier angle / pi", ylabel="One-step amplification |G|", title=LABEL[scheme])
        ax.legend(fontsize=8)
        ax.grid(alpha=0.25)
    out.figure(fig, "B5_fourier_stability")
    out.table("B5_fourier_stability", stability_rows)
    out.notes += [
        "- At C=1, upwind and Lax are exact grid shifts. BTCS remains diffusive.",
        "- At C=0.5, upwind and BTCS have the same leading diffusion coefficient;",
        "  Lax has three times as much. Higher-order errors and oscillations differ,",
        "  so use the error tables rather than claiming that a shared D means identical solutions.",
        "- The large-step implicit method needs fewer steps but loses accuracy. Compare",
        "  its measured runtime AND error with the explicit schemes, especially their exact C=1 runs.",
        "- FTCS is unstable for any nonzero Courant number. A smaller time step can",
        "  make a short run look better without curing the underlying instability.",
    ]


# ============================================================================
# PART C: the five required validation tests
# ============================================================================

def validation_exactness(out: Output):
    rows = []
    for scheme in ("upwind", "lax"):
        r = out.run(scheme, "square", 200, 1.0, 1.0)
        error = np.max(np.abs(r.u - r.u0))
        rows.append(dict(scheme=scheme, N=200, C=r.C, steps=r.steps, max_error=error))
        out.check(f"C1 {scheme}: exact after one lap", error < 1e-14,
                  "max error < 1e-14", f"{error:.3e}")
    out.table("C1_exactness", rows)


def validation_conservation(out: Output):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), constrained_layout=True)
    rows = []
    for scheme in SCHEMES:
        # FTCS is tested before catastrophic blow-up; otherwise cancellation of
        # enormous +/- values destroys absolute mass accuracy in floating point.
        r = out.run(scheme, "square", 200, 0.5, 0.06, track=True)
        drift = np.max(np.abs(r.mass - r.mass[0]))
        out.check(f"C2 {scheme}: periodic mass conservation", drift < 1e-12,
                  "max |M(t)-M(0)| < 1e-12 for t <= 0.06", f"{drift:.3e}")
        rows.append(dict(scheme=scheme, final_time=r.t, initial_mass=r.mass[0],
                         max_abs_mass_drift=drift,
                         max_abs_sum_drift=drift / r.dx,
                         scaled_mass_drift=drift / max(r.l1_mass.max(), 1e-300)))
        axes[0].plot(r.times, r.mass - r.mass[0], label=LABEL[scheme], color=COLOR[scheme])
        if scheme != "ftcs":
            long = out.run(scheme, "square", 200, 0.5, 1.0, track=True)
            long_drift = np.max(np.abs(long.mass - long.mass[0]))
            rows.append(dict(scheme=scheme, final_time=long.t, initial_mass=long.mass[0],
                             max_abs_mass_drift=long_drift, max_abs_sum_drift=long_drift / long.dx,
                             scaled_mass_drift=long_drift / long.l1_mass.max()))
            out.check(f"C2 {scheme}: mass over full period", long_drift < 1e-12,
                      "max mass drift < 1e-12", f"{long_drift:.3e}")
            axes[1].plot(long.times, long.mass - long.mass[0], label=LABEL[scheme], color=COLOR[scheme])
    axes[0].set_title("All four schemes, before FTCS blow-up")
    axes[1].set_title("Stable schemes: complete period")
    for ax in axes:
        ax.set(xlabel="t", ylabel="M(t) - M(0)")
        ax.ticklabel_format(axis="y", style="sci", scilimits=(0, 0))
        ax.legend()
        ax.grid(alpha=0.25)
    out.figure(fig, "C2_mass_conservation")
    out.table("C2_conservation", rows)
    out.notes += [
        "- All stencils conserve the periodic sum algebraically (the difference terms telescope).",
        "  The code checks M=dx*sum(u), equivalent to checking sum(u) at fixed N.",
        "  Floating-point conservation is to rounding accuracy, not bitwise exactness.",
        "  The square pulse uses strict endpoint inequalities, so its sampled mass is",
        "  39/200=0.195, not the continuous pulse area 0.2. Conservation uses this actual initial mass.",
    ]


def validation_convergence(out: Output):
    sizes = [100, 200, 400, 800, 1600]
    rows = []
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), constrained_layout=True)
    for scheme in SCHEMES:
        errors, dxs = [], []
        for N in sizes:
            r = out.run(scheme, "sine", N, 0.5, 1.0)
            error = np.max(np.abs(r.u - r.u0))
            theta = 2 * np.pi / N
            G = amplification(scheme, theta, r.C)
            single_mode = np.imag(np.exp(1j * theta * np.arange(N)) * G ** r.steps)
            # With an unstable method, this smooth-mode prediction excludes
            # amplified roundoff at other frequencies; that difference is useful.
            mode_error = np.max(np.abs(single_mode - r.u0))
            order = np.log2(errors[-1] / error) if errors else np.nan
            errors.append(error)
            dxs.append(r.dx)
            rows.append(dict(scheme=scheme, N=N, dx=r.dx, C=r.C,
                             max_error=error, pairwise_order=order,
                             exact_arithmetic_single_mode_error=mode_error,
                             deviation_from_single_mode=np.max(np.abs(r.u - single_mode))))
        if scheme in STABLE_SCHEMES:
            slope = np.polyfit(np.log(dxs), np.log(errors), 1)[0]
            fine_order = np.log2(errors[-2] / errors[-1])
            axes[0].loglog(dxs, errors, "o-", color=COLOR[scheme], label=f"{LABEL[scheme]}: fit p={slope:.3f}")
            out.check(f"C3 {scheme}: first-order convergence", 0.90 < fine_order < 1.10,
                      "finest pair order in (0.90, 1.10)", f"p={fine_order:.6f}")
            out.notes.append(f"- {LABEL[scheme]} sine convergence: fitted order {slope:.4f}; finest-pair order {fine_order:.4f}.")
        else:
            axes[1].semilogy(sizes, errors, "o-", color=COLOR[scheme], label="Computed FTCS error")
            mode_errors = [row["exact_arithmetic_single_mode_error"] for row in rows if row["scheme"] == "ftcs"]
            axes[1].semilogy(sizes, mode_errors, "s--", color="gray", label="Pure sine, exact-arithmetic prediction")
    axes[0].set(xlabel="dx", ylabel="Maximum error at t=1", title="Stable schemes, C=0.5")
    axes[1].set(xlabel="N", ylabel="Maximum error at t=1", title="FTCS: refinement amplifies rounding disturbances")
    for ax in axes:
        ax.legend(fontsize=8)
        ax.grid(alpha=0.25, which="both")
    out.figure(fig, "C3_convergence")
    out.table("C3_convergence", rows)
    out.notes += [
        "- BTCS has O(dt) time error and O(dx^2) spatial error. At fixed C, dt is",
        "  proportional to dx, so the first-order time error controls convergence.",
        "- A pure, low-frequency FTCS sine can appear to converge in exact arithmetic.",
        "  Actual floating-point runs also contain high-frequency roundoff, which grows",
        "  rapidly as the number of steps increases. The convergence table separates these effects.",
    ]


def median_time(function, repeats):
    samples = []
    for _ in range(repeats):
        start = perf_counter()
        function()
        samples.append(perf_counter() - start)
    return float(np.median(samples))


def validation_solver(out: Output):
    N, C = 6, 0.5
    A = implicit_matrix(N, C)
    dense = A.toarray()
    np.savetxt(out.path / "tables" / "C4_matrix_N6.txt", dense, fmt="% .3f")
    print("\n  BTCS matrix for N=6, C=0.5:\n", dense)
    rng = np.random.default_rng(2026)
    b = rng.normal(size=N)
    got = splu(A).solve(b)
    expected = np.linalg.solve(dense, b)
    residual = np.linalg.norm(A @ got - b, ord=np.inf)
    relative_residual = residual / (np.linalg.norm(dense, np.inf) * np.linalg.norm(got, np.inf)
                                    + np.linalg.norm(b, np.inf))
    difference = np.max(np.abs(got - expected))
    # Independent rowwise check of A's action, including the two corner signs.
    stencil = got + C / 2 * (np.roll(got, -1) - np.roll(got, 1))
    structure_error = np.max(np.abs(A @ got - stencil))
    out.check("C4 matrix matches periodic stencil", structure_error < 1e-14,
              "max discrepancy < 1e-14", f"{structure_error:.3e}")
    out.check("C4 sparse linear residual", relative_residual < 1e-14,
              "scaled residual < 1e-14", f"{relative_residual:.3e}")
    out.check("C4 sparse agrees with np.linalg.solve", difference < 1e-13,
              "max difference < 1e-13", f"{difference:.3e}")
    out.table("C4_solver_accuracy", [dict(N=N, C=C, absolute_residual_inf=residual,
                                         scaled_residual_inf=relative_residual,
                                         sparse_dense_max_difference=difference,
                                         stencil_discrepancy=structure_error)])
    rows = []
    # One BLAS thread makes these timings less dependent on oversubscription.
    context = threadpool_limits(limits=1) if threadpool_limits is not None else nullcontext()
    with context:
        # Warm up both interfaces before measuring the requested sizes.
        np.linalg.solve(np.eye(4), np.ones(4))
        splu(sparse.eye(4, format="csc")).solve(np.ones(4))
        for N in (500, 4000):
            A = implicit_matrix(N, C)
            b = rng.normal(size=N)
            dense = A.toarray()
            repeats = 3 if N == 500 else 1
            sparse_factor_s = median_time(lambda: splu(A), repeats)
            lu = splu(A)
            sparse_solve_s = median_time(lambda: lu.solve(b), 30)
            dense_solve_s = median_time(lambda: np.linalg.solve(dense, b), repeats)
            # Also show a fair factor-reuse dense baseline; np.linalg.solve
            # itself refactorises on every call, unlike the requested sparse driver.
            dense_factor_s = median_time(lambda: linalg.lu_factor(dense), repeats)
            dense_lu = linalg.lu_factor(dense)
            dense_reused_s = median_time(lambda: linalg.lu_solve(dense_lu, b), 10)
            discrepancy = np.max(np.abs(lu.solve(b) - np.linalg.solve(dense, b)))
            residual_large = np.max(np.abs(A @ lu.solve(b) - b))
            out.check(f"C4 N={N}: sparse/dense agreement", discrepancy < 1e-12,
                      "max difference < 1e-12", f"{discrepancy:.3e}")
            rows.append(dict(N=N, C=C, sparse_factor_seconds=sparse_factor_s,
                             sparse_reused_solve_seconds=sparse_solve_s,
                             numpy_dense_factor_and_solve_seconds=dense_solve_s,
                             scipy_dense_factor_seconds=dense_factor_s,
                             scipy_dense_reused_solve_seconds=dense_reused_s,
                             dense_storage_bytes=dense.nbytes,
                             sparse_storage_bytes=A.data.nbytes + A.indices.nbytes + A.indptr.nbytes,
                             max_sparse_dense_difference=discrepancy,
                             residual_inf=residual_large, expensive_repeats=repeats,
                             blas_thread_limit=1 if threadpool_limits is not None else "uncontrolled"))
            print(f"  N={N}: sparse reused solve {sparse_solve_s:.3e} s; np.linalg.solve {dense_solve_s:.3e} s")
    out.table("C4_solver_timings", rows)


def validation_extrema(out: Output):
    rows = []
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), constrained_layout=True)
    for scheme in STABLE_SCHEMES:
        for C in (0.25, 0.5, 1.0):
            r = out.run(scheme, "square", 200, C, 1.0, track=True)
            lo, hi = np.min(r.minimum), np.max(r.maximum)
            rows.append(dict(scheme=scheme, C=r.C, minimum_over_all_steps=lo,
                             maximum_over_all_steps=hi, bounded=bool(lo >= -1e-12 and hi <= 1 + 1e-12)))
            if scheme in ("upwind", "lax"):
                out.check(f"C5 {scheme}, C={C}: no new extrema", lo >= -1e-12 and hi <= 1 + 1e-12,
                          "0 <= u <= 1 to 1e-12 at EVERY step", f"min={lo:.6g}, max={hi:.6g}")
            if C == 0.5:
                axes[0].plot(r.times, r.minimum, color=COLOR[scheme], label=LABEL[scheme])
                axes[1].plot(r.times, r.maximum, color=COLOR[scheme], label=LABEL[scheme])
    implicit_half = next(row for row in rows if row["scheme"] == "implicit" and row["C"] == 0.5)
    out.check("C5 BTCS counterexample to no-new-extrema",
              implicit_half["minimum_over_all_steps"] < -1e-3 and implicit_half["maximum_over_all_steps"] > 1.001,
              "undershoot < 0 and overshoot > 1 occur for the square pulse",
              f"min={implicit_half['minimum_over_all_steps']:.6g}, max={implicit_half['maximum_over_all_steps']:.6g}")
    axes[0].axhline(0, color="black", ls="--", lw=1)
    axes[1].axhline(1, color="black", ls="--", lw=1)
    axes[0].set(ylabel="Minimum u", title="Lower bound, C=0.5")
    axes[1].set(ylabel="Maximum u", title="Upper bound, C=0.5")
    for ax in axes:
        ax.set_xlabel("t")
        ax.legend()
        ax.grid(alpha=0.25)
    out.figure(fig, "C5_extrema")
    out.table("C5_extrema", rows)
    out.notes.append(
        f"- BTCS is stable but not monotone: for C=0.5 the square pulse reaches "
        f"min={implicit_half['minimum_over_all_steps']:.6f}, "
        f"max={implicit_half['maximum_over_all_steps']:.6f}. "
        "Checking only the final profile would miss its early overshoots."
    )


def part_c(out: Output):
    print("\nPART C: required validation tests")
    validation_exactness(out)
    validation_conservation(out)
    validation_convergence(out)
    validation_solver(out)
    validation_extrema(out)


# ============================================================================
# PART D: numerical diffusion and periodic Gaussian moments
# ============================================================================

def diffusion_coefficient(scheme: str, dx: float, C, c: float = SPEED):
    if scheme == "upwind":
        return 0.5 * c * dx * (1.0 - C)
    if scheme == "lax":
        return 0.5 * c * dx * (1.0 - C ** 2) / C
    if scheme == "implicit":
        return 0.5 * c * dx * C
    if scheme == "ftcs":
        return -0.5 * c * dx * C
    raise ValueError(scheme)


def periodic_moments(x, u, exact_center):
    """Moments in a coordinate chart centred on the transported Gaussian.

    Ordinary x moments fail when a bump crosses x=1. Wrapped distances put
    the cut half a domain away from its exact centre, as in the assignment.
    Signed moments are returned even for unstable runs, with diagnostics that
    determine whether interpreting them as a Gaussian variance is meaningful.
    """
    d = (x - exact_center + LENGTH / 2) % LENGTH - LENGTH / 2
    mass = np.sum(u) * LENGTH / len(x)
    if not np.isfinite(mass) or abs(mass) < np.finfo(float).tiny:
        return np.nan, np.nan, mass, np.inf, np.nan
    weights = u * LENGTH / len(x) / mass
    offset = np.sum(weights * d)
    variance = np.sum(weights * (d - offset) ** 2)
    center = (exact_center + offset) % LENGTH
    negative_fraction = np.sum(np.maximum(-u, 0)) * LENGTH / len(x) / abs(mass)
    return center, variance, mass, negative_fraction, offset


def part_d(out: Output):
    print("\nPART D: numerical diffusion from Gaussian moments")
    N, t = 400, 0.5
    values = (0.1, 0.2, 0.25, 0.3, 0.4, 0.5, 0.6, 0.75, 1.0, 1.05, 1.25, 1.5, 2.0, 3.0, 5.0)
    rows = []
    exact_center = (CENTER0 + SPEED * t) % LENGTH
    fig, axes = plt.subplots(2, 2, figsize=(11, 8), constrained_layout=True)
    for ax, scheme in zip(axes.flat, SCHEMES):
        # All C are run, including intentionally unstable cases. Invalid moments
        # remain in the CSV; the graph does not disguise them as measured diffusion.
        accepted_C, accepted_D, rejected_C = [], [], []
        for C in values:
            r = out.run(scheme, "gaussian", N, C, t)
            center, variance, mass, negative_fraction, offset = periodic_moments(r.x, r.u, exact_center)
            _, initial_variance, initial_mass, _, _ = periodic_moments(r.x, r.u0, CENTER0)
            D_measured = (variance - SIGMA0 ** 2) / (2 * t)
            D_formula = diffusion_coefficient(scheme, r.dx, r.C)
            mass_relative_error = abs(mass - initial_mass) / initial_mass
            reasons = []
            if not np.isfinite(variance) or variance <= 0:
                reasons.append("nonpositive_or_nonfinite_variance")
            if negative_fraction > 1e-3:
                reasons.append("substantial_negative_mass")
            if mass_relative_error > 1e-6:
                reasons.append("mass_lost_to_cancellation")
            if not np.isfinite(offset) or abs(offset) > 0.05:
                reasons.append("centre_far_from_exact")
            valid = not reasons
            rows.append(dict(
                scheme=scheme, N=N, t=t, C_requested=C, C_actual=r.C,
                center=center, exact_center=exact_center, center_error=offset,
                variance=variance, initial_sampled_variance=initial_variance,
                D_measured=D_measured, D_formula=D_formula,
                D_absolute_discrepancy=abs(D_measured - D_formula),
                mass=mass, mass_relative_error=mass_relative_error,
                negative_mass_fraction=negative_fraction,
                meaningful_gaussian_moments=valid, rejection_reason=";".join(reasons),
                min_u=r.u.min(), max_abs_u=np.max(np.abs(r.u)),
            ))
            if valid:
                accepted_C.append(r.C)
                accepted_D.append(D_measured)
            else:
                rejected_C.append(r.C)
        curve_C = np.linspace(0.1, 5.0, 500)
        ax.plot(curve_C, diffusion_coefficient(scheme, LENGTH / N, curve_C),
                color=COLOR[scheme], label="Modified-equation formula")
        ax.scatter(accepted_C, accepted_D, color=COLOR[scheme], marker="o", s=28,
                   label="Measured: meaningful moments", zorder=3)
        if rejected_C:
            # x is in data coordinates; y is in axes coordinates. These marks
            # indicate rejected experiments, NOT diffusion values of zero.
            ax.plot(rejected_C, np.full(len(rejected_C), 0.04), "rx", ms=6,
                    transform=ax.get_xaxis_transform(), label="Moments invalid (position only)")
        ax.axhline(0, color="gray", lw=0.8)
        ax.set(xlabel="Actual Courant number C", ylabel="Numerical diffusion D",
               title=f"{LABEL[scheme]}: N=400, t=0.5")
        ax.legend(fontsize=7)
        ax.grid(alpha=0.25)
    out.figure(fig, "D1_diffusion_coefficients")
    out.table("D1_gaussian_moments", rows)

    # A focused view of the stable range resolves the small diffusion values.
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), constrained_layout=True)
    for scheme in STABLE_SCHEMES:
        subset = [row for row in rows if row["scheme"] == scheme and row["C_actual"] <= 1.000001
                  and row["meaningful_gaussian_moments"]]
        cs = np.array([row["C_actual"] for row in subset])
        measured = np.array([row["D_measured"] for row in subset])
        axes[0].plot(cs, measured, "o", color=COLOR[scheme], label=LABEL[scheme])
        curve = np.linspace(0.1, 1, 300)
        axes[0].plot(curve, diffusion_coefficient(scheme, LENGTH / N, curve), color=COLOR[scheme])
        axes[1].plot(cs, [row["center_error"] for row in subset], "o-", color=COLOR[scheme], label=LABEL[scheme])
    axes[0].set(xlabel="Actual C", ylabel="D", title="Stable range: symbols measured, lines predicted")
    axes[1].set(xlabel="Actual C", ylabel="Wrapped centre error", title="Measured centre relative to x=0.8")
    for ax in axes:
        ax.legend()
        ax.grid(alpha=0.25)
    out.figure(fig, "D2_stable_diffusion_and_centres")

    # Moment checks apply where the method is stable and the formula should agree.
    for scheme in STABLE_SCHEMES:
        row = next(row for row in rows if row["scheme"] == scheme and abs(row["C_actual"] - 0.5) < 1e-12)
        out.check(f"D {scheme}: Gaussian centre at C=0.5", abs(row["center_error"]) < 1e-6,
                  "wrapped centre error < 1e-6", f"{row['center_error']:.3e}")
        out.check(f"D {scheme}: measured diffusion at C=0.5",
                  row["meaningful_gaussian_moments"] and row["D_absolute_discrepancy"] < 1e-6,
                  "meaningful moments and |D_measured-D_formula| < 1e-6",
                  f"difference={row['D_absolute_discrepancy']:.3e}")
    rejected = [row for row in rows if not row["meaningful_gaussian_moments"]]
    out.notes += [
        f"- Gaussian diffusion experiments: {len(rows) - len(rejected)}/{len(rows)} have meaningful moments",
        "  under the documented diagnostics; all raw signed moments are retained in the table.",
        "- Negative FTCS diffusion means anti-diffusion: it sharpens and amplifies disturbances.",
        "  After instability develops, signed moments are not a physical Gaussian variance.",
        "- BTCS has D=c*dx*C/2=c^2*dt/2: increasing its time step increases artificial spreading.",
        "- For upwind and Lax, C>1 gives negative leading diffusion and violates stability.",
        "- Diffusion formulas are leading modified-equation predictions. Periodic moment cuts,",
        "  higher-order errors, and loss of a Gaussian-like nonnegative profile limit their interpretation.",
    ]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--parts", nargs="+", choices=list("ABCD"), default=list("ABCD"),
                        help="Assignment parts to run (default: A B C D).")
    parser.add_argument("--output", type=Path,
                        default=Path(__file__).resolve().parent / "project5_results",
                        help="Directory for automatically saved figures and tables.")
    args = parser.parse_args(argv)
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    out = Output(args.output)
    functions = dict(A=part_a, B=part_b, C=part_c, D=part_d)
    parts = [part for part in "ABCD" if part in args.parts]
    for part in parts:
        functions[part](out)
    out.finish(parts)


if __name__ == "__main__":
    main()
