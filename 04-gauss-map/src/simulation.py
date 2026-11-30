"""Run this file. Install: python -m pip install numpy matplotlib mpmath"""

from dataclasses import dataclass, field
from pathlib import Path
from math import exp, isfinite

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import mpmath as mp


SHOW_PLOTS = True
SAVE_RESULTS = True
OUTPUT_DIR = Path.cwd() / "project4_results"
N_BETA, TRANSIENT, KEEP = 5000, 5000, 512
SWEEP_POINTS, SWEEP_TRANSIENT, SWEEP_KEEP = 5001, 3000, 128
TOL, CONVERGENCE_TOL = 1e-14, 1e-15
BISECTION_MAX, NEWTON_MAX, SECANT_MAX = 200, 100, 100
DELTA = 4.669201609102990
COLORS = ("#222222", "#2479ad")
DATA, TEXT, FIGURES = {}, [], []


def report(line=""):
    print(line, flush=True)
    TEXT.append(str(line))


def figure(name, fig):
    fig.tight_layout()
    FIGURES.append((name, fig))
    if SAVE_RESULTS:
        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        for extension in ("png", "pdf"):
            fig.savefig(OUTPUT_DIR / f"{name}.{extension}", dpi=180)


@dataclass
class Root:
    x: list
    residual: list
    converged: bool
    reason: str
    bounds: list = field(default_factory=list)

    @property
    def value(self):
        return self.x[-1]


def settings(tol, maxiter):
    if not isfinite(tol) or tol <= 0 or not isinstance(maxiter, int) or maxiter < 1:
        raise ValueError("Require positive tolerance and positive integer maxiter")


def bisection(g, left, right, tol=TOL, maxiter=BISECTION_MAX):
    settings(tol, maxiter)
    if not (isfinite(left) and isfinite(right) and left < right):
        raise ValueError("Require finite left < right")
    gl, gr = g(left), g(right)
    if not (isfinite(gl) and isfinite(gr)):
        raise ValueError("Nonfinite endpoint value")
    for x, y in ((left, gl), (right, gr)):
        if y == 0:
            return Root([x], [abs(y)], True, "endpoint root", [0])
    if (gl < 0) == (gr < 0):
        raise ValueError("Interval does not bracket a sign change")
    xs, ys, bounds = [], [], []
    for _ in range(maxiter):
        mid = left / 2 + right / 2
        gm = g(mid)
        bound = right / 2 - left / 2
        xs.append(mid); ys.append(abs(gm)); bounds.append(bound)
        if not isfinite(gm):
            return Root(xs, ys, False, "nonfinite function", bounds)
        if gm == 0 or bound <= tol:
            return Root(xs, ys, True, "root or bracket tolerance", bounds)
        if mid == left or mid == right:
            return Root(xs, ys, False, "rounding stagnation", bounds)
        if (gl < 0) != (gm < 0):
            right = mid
        else:
            left, gl = mid, gm
    return Root(xs, ys, False, "iteration limit", bounds)


def newton(g, dg, x0, tol=TOL, maxiter=NEWTON_MAX):
    settings(tol, maxiter)
    x, gx = x0, g(x0)
    xs, ys = [x], [abs(gx)]
    for _ in range(maxiter):
        if not isfinite(gx):
            return Root(xs, ys, False, "nonfinite function")
        if gx == 0:
            return Root(xs, ys, True, "computed zero")
        slope = dg(x)
        if not isfinite(slope) or slope == 0:
            return Root(xs, ys, False, "zero or nonfinite derivative")
        xn = x - gx / slope
        if not isfinite(xn):
            return Root(xs, ys, False, "nonfinite step")
        gn = g(xn)
        xs.append(xn); ys.append(abs(gn))
        if not isfinite(gn):
            return Root(xs, ys, False, "nonfinite function")
        if gn == 0 or (abs(xn - x) <= tol and abs(gn) <= tol):
            return Root(xs, ys, True, "root or step/residual tolerance")
        if xn == x:
            return Root(xs, ys, False, "rounding stagnation")
        x, gx = xn, gn
    return Root(xs, ys, False, "iteration limit")


def secant(g, x0, x1, tol=TOL, maxiter=SECANT_MAX):
    settings(tol, maxiter)
    g0, g1 = g(x0), g(x1)
    xs, ys = [x0, x1], [abs(g0), abs(g1)]
    if not (isfinite(g0) and isfinite(g1)):
        return Root(xs, ys, False, "nonfinite function")
    if g0 == 0:
        return Root([x0], [abs(g0)], True, "initial root")
    for _ in range(maxiter):
        if g1 == 0:
            return Root(xs, ys, True, "computed zero")
        denominator = g1 - g0
        if denominator == 0 or not isfinite(denominator):
            return Root(xs, ys, False, "zero or nonfinite denominator")
        xn = x1 - g1 * ((x1 - x0) / denominator)
        if not isfinite(xn):
            return Root(xs, ys, False, "nonfinite step")
        gn = g(xn)
        xs.append(xn); ys.append(abs(gn))
        if not isfinite(gn):
            return Root(xs, ys, False, "nonfinite function")
        if gn == 0 or (abs(xn - x1) <= tol and abs(gn) <= tol):
            return Root(xs, ys, True, "root or step/residual tolerance")
        if xn == x1:
            return Root(xs, ys, False, "rounding stagnation")
        x0, g0, x1, g1 = x1, g1, xn, gn
    return Root(xs, ys, False, "iteration limit")


def checked(result):
    if not result.converged:
        raise RuntimeError(result.reason)
    return result.value


def f(x, beta, alpha=4.9):
    return np.exp(-alpha * np.asarray(x)**2) + beta


def df(x, alpha=4.9):
    return -2 * alpha * np.asarray(x) * np.exp(-alpha * np.asarray(x)**2)


def log_df(x, alpha=4.9):
    with np.errstate(divide="ignore"):
        return np.log(2 * alpha) + np.log(np.abs(x)) - alpha * np.asarray(x)**2


def trajectory(betas, alpha=4.9, seed=0., transient=TRANSIENT, keep=KEEP):
    betas = np.atleast_1d(np.asarray(betas, dtype=float))
    x = np.broadcast_to(seed, betas.shape).astype(float).copy()
    for _ in range(transient):
        x = f(x, betas, alpha)
    states = np.empty((keep, len(betas)))
    for j in range(keep):
        states[j] = x
        x = f(x, betas, alpha)
    return states, np.mean(log_df(states, alpha), axis=0)


def critical(beta, n, alpha=4.9):
    x, d = np.zeros_like(beta, dtype=float), np.zeros_like(beta, dtype=float)
    for _ in range(n):
        d = df(x, alpha) * d + 1
        x = f(x, beta, alpha)
    return x, d


def brackets(g, left, right, points=20001):
    x = np.linspace(left, right, points)
    y = np.asarray(g(x))
    exact = [(x[j], x[j]) for j in np.flatnonzero(y == 0)]
    change = ((np.signbit(y[:-1]) != np.signbit(y[1:])) & (y[:-1] != 0) & (y[1:] != 0))
    return sorted(exact + [(x[j], x[j+1]) for j in np.flatnonzero(change)])


def solve_bracket(g, interval):
    a, b = interval
    return a if a == b else checked(bisection(g, a, b))


def period(states):
    for p in range(1, min(128, len(states)//3) + 1):
        if np.max(abs(states[p:] - states[:-p])) < 1e-8:
            return p
    return 0


def errors(result, reference):
    with mp.workdps(160):
        return np.array([float(abs(mp.mpf(x) - reference)) for x in result.x])


def order(result, reference, cutoff):
    e = errors(result, reference)
    if result.bounds:
        b = np.array([float(v) for v in result.bounds])
        return float(np.polyfit(np.log(b[:-1]), np.log(b[1:]), 1)[0])
    estimates = [np.log(z/y)/np.log(y/x) for x, y, z in zip(e, e[1:], e[2:])
                 if cutoff < z < y < x < 1e-3]
    if not estimates:
        estimates = [np.log(z/y)/np.log(y/x) for x, y, z in zip(e, e[1:], e[2:])
                     if cutoff < z < y < x]
    return float(np.median(estimates[-2:])) if estimates else float("nan")


def three_solvers(g, dg, left, right, tol=CONVERGENCE_TOL, bisect_max=BISECTION_MAX):
    return {"bisection": bisection(g, left, right, tol, bisect_max),
            "Newton": newton(g, dg, right, tol, NEWTON_MAX),
            "secant": secant(g, left, right, tol, SECANT_MAX)}


def plot_convergence(ax, runs, reference, cutoff):
    for name, result in runs.items():
        checked(result)
        e = errors(result, reference)
        p = order(result, reference, cutoff)
        ax.semilogy(range(len(e)), e, "o-", ms=2, label=f"{name}: p={p:.5f}")
        if result.bounds:
            ax.semilogy(range(len(e)), np.array(result.bounds, dtype=float), "--",
                        color="gray", lw=.8, label="Bisection bound")
    ax.set(xlabel="History index k", ylabel="Absolute root error")
    ax.legend(fontsize=8)
    ax.grid(alpha=.2)


def bifurcation(alpha):
    betas = np.unique(np.r_[np.linspace(-1.1, 1, N_BETA), -1.])
    fig, ax = plt.subplots(2, 1, sharex=True, figsize=(10, 7),
                           gridspec_kw={"height_ratios": [3, 1]})
    DATA[f"diagram_{alpha}"] = {"beta": betas}
    for name, seed, color in (("x0=0", 0., COLORS[0]), ("x0=beta", betas, COLORS[1])):
        states, lyapunov = trajectory(betas, alpha, seed)
        DATA[f"diagram_{alpha}"][name] = (states, lyapunov)
        ax[0].plot(np.tile(betas, KEEP), states.ravel(), ",", color=color, alpha=.25, rasterized=True)
        finite = np.isfinite(lyapunov)
        ax[1].plot(betas[finite], lyapunov[finite], ".", color=color, ms=1)
        if np.any(~finite):
            ax[1].plot(betas[~finite], np.full((~finite).sum(), .02), "v", color=color,
                       transform=ax[1].get_xaxis_transform())
    handles = [Line2D([], [], marker="o", ls="", color=c, label=s)
               for c, s in zip(COLORS, ("x0=0", "x0=beta"))]
    ax[0].legend(handles=handles)
    ax[0].set(title=f"Gauss map: alpha={alpha}", ylabel="Retained state x")
    ax[1].set(xlabel=r"$\beta$", ylabel=r"$\lambda$")
    ax[1].axhline(0, color="gray", lw=.8)
    ax[1].text(.01, .03, "Bottom triangles: lambda = -infinity", transform=ax[1].transAxes, fontsize=8)
    figure(f"B_bifurcation_alpha_{alpha}", fig)
    probes = np.array([-1.08, -1.04, -.9, -.82, -.7, -.63, -.59, -.56, -.5,
                       -.47, -.43, -.4, -.37, -.32, -.3, -.2, 0., .3, .4, .5])
    report(f"\nB: alpha={alpha}; sampled dynamics (period 0 = unresolved, not proof of chaos)")
    report(" beta     period(x0=0)   lambda(x0=0)   period(x0=beta)   lambda(x0=beta)")
    samples = [trajectory(probes, alpha, seed) for seed in (0., probes)]
    DATA[f"samples_{alpha}"] = (probes, samples)
    for j, beta in enumerate(probes):
        report(f"{beta:7.3f} {period(samples[0][0][:,j]):10d} {samples[0][1][j]:17.7f}"
               f" {period(samples[1][0][:,j]):13d} {samples[1][1][j]:19.7f}")


def sweep(betas, initial):
    x = initial
    states = np.empty((len(betas), SWEEP_KEEP))
    for j, beta in enumerate(betas):
        for _ in range(SWEEP_TRANSIENT):
            x = exp(-4.9*x*x) + beta
        for k in range(SWEEP_KEEP):
            x = exp(-4.9*x*x) + beta
            states[j,k] = x
    return states, x


def hysteresis():
    up_beta = np.linspace(-1.1, -.6, SWEEP_POINTS)
    up, final = sweep(up_beta, -1.1)
    down_beta = up_beta[::-1]
    down, _ = sweep(down_beta, final)
    fig, ax = plt.subplots(figsize=(10, 5))
    report("\nB: Hysteresis (continuation; decreasing sweep starts at the increasing sweep's final state)")
    report("direction       beta before       beta after        step")
    for name, beta, states, color in (("increasing", up_beta, up, COLORS[0]),
                                       ("decreasing", down_beta, down, COLORS[1])):
        j = int(np.argmax(abs(np.diff(states.mean(axis=1))))) + 1
        report(f"{name:12s} {beta[j-1]:15.8f} {beta[j]:15.8f} {abs(beta[1]-beta[0]):11.2e}")
        ax.plot(np.repeat(beta, SWEEP_KEEP), states.ravel(), ",", color=color, rasterized=True)
    ax.legend(handles=[Line2D([], [], color=c, lw=2, label=s)
                       for c, s in zip(COLORS, ("increasing", "decreasing"))])
    ax.set(xlabel=r"$\beta$", ylabel="Retained state x", title="Hysteresis")
    figure("B_hysteresis", fig)
    DATA["hysteresis"] = (up_beta, up, down_beta, down)


def fixed_points():
    report("\nB: Fixed points; scan [beta,beta+1], then bisect each sign change")
    report(" beta       bracket left       bracket right          root            f'(root)     stability")
    found = []
    for beta in (.5, -.9):
        g = lambda x: f(x, beta) - x
        for interval in brackets(g, beta, beta+1):
            root = float(solve_bracket(g, interval))
            multiplier = float(df(root))
            stability = "stable" if abs(multiplier) < 1 else "unstable"
            report(f"{beta:5.1f} {interval[0]:18.10f} {interval[1]:18.10f}"
                   f" {root:18.14f} {multiplier:14.9f}   {stability}")
            found.append((beta, root, multiplier))
    DATA["fixed_points"] = found
    with mp.workdps(160):
        g = lambda x: mp.exp(-mp.mpf("4.9")*x*x) + mp.mpf("0.5") - x
        reference = checked(bisection(g, mp.mpf(".5"), mp.mpf("1.5"), mp.mpf("1e-140"), 600))
    runs = three_solvers(lambda x: f(x, .5)-x, lambda x: df(x)-1, .5, 1.)
    fig, ax = plt.subplots(figsize=(8, 5))
    plot_convergence(ax, runs, reference, 50*np.finfo(float).eps)
    ax.set_title("B: fixed-point convergence, beta=0.5")
    figure("B_root_convergence", fig)
    DATA["fixed_point_convergence"] = (reference, runs)
    report("\nB: Convergence at beta=0.5 (float64; bisection order uses its halving error bound)")
    report("method           estimated p      final error         final residual")
    for name, result in runs.items():
        report(f"{name:12s} {order(result,reference,50*np.finfo(float).eps):14.6f}"
               f" {errors(result,reference)[-1]:18.3e} {float(result.residual[-1]):18.3e}")
    report("Theory: p=1, 2, 1.618034. Float64 leaves few asymptotic iterations; C1 also uses higher precision.")


def primitive(beta, k):
    return abs(critical(beta, 2**k)[0]) < 1e-8 and all(
        abs(critical(beta, 2**j)[0]) > 1e-8 for j in range(k))


def cascade(backward=False):
    first = newton(lambda beta: beta+1, lambda beta: 1, -.99)
    roots, ratios, histories = [float(checked(first))], [np.nan], [first]
    name = "backward" if backward else "forward"
    report(f"\nB: {name} superstable cascade, Newton in beta with analytic sensitivity")
    report(" k   period             beta                 delta          |F_k|       |F_k/F_k'|")
    report(f" 0        1 {-1.:23.14f}             --       0.000e+00       0.000e+00")
    for k in range(1, 8):
        n = 2**k
        g = lambda beta: critical(beta, n)[0]
        if k == 1:
            intervals = brackets(g, -1+1e-7, -1e-7)
        else:
            spacing = abs(roots[-1]-roots[-2])
            direction = -1 if backward else 1
            a, b = roots[-1]+direction*.02*spacing, roots[-1]+direction*.9*spacing
            intervals = brackets(g, min(a,b), max(a,b), 5001)
        if backward:
            intervals = intervals[::-1]
        solved = None
        for a, b in intervals:
            for fraction in (.5, .25, .75):
                seed = a+fraction*(b-a)
                scale = max(1., abs(float(critical(seed, n)[1])))
                result = newton(lambda beta: critical(beta,n)[0]/scale,
                                lambda beta: critical(beta,n)[1]/scale, seed)
                candidate = float(result.value)
                if result.converged and a-1e-13 <= candidate <= b+1e-13 and primitive(candidate,k):
                    solved = result
                    break
            if solved is not None:
                break
        if solved is None:
            raise RuntimeError(f"Cannot locate {name} primitive period-{n} root")
        beta = float(solved.value)
        ratio = (roots[-1]-roots[-2])/(beta-roots[-1]) if k >= 2 else np.nan
        value, derivative = critical(beta,n)
        scaling = "excluded" if backward and k == 2 else f"{ratio:.9f}" if k >= 2 else "--"
        report(f"{k:2d} {n:8d} {beta:23.14f} {scaling:>17s} {abs(value):14.3e} {abs(value/derivative):14.3e}")
        roots.append(beta); ratios.append(ratio); histories.append(solved)
    report(f"delta_7={ratios[-1]:.9f}; universal delta={DELTA:.12f}; difference={abs(ratios[-1]-DELTA):.3e}")
    if backward:
        report(f"B0=-1 is not adjacent to this branch. Algebraic delta_2={ratios[2]:.6f} is excluded from scaling; use delta_3 onward.")
    DATA[f"cascade_{name}"] = (np.array(roots), np.array(ratios), histories)
    return np.array(roots), np.array(ratios)


def part_b():
    bifurcation(4.9)
    bifurcation(7.5)
    hysteresis()
    fixed_points()
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    for backward, color in zip((False, True), COLORS):
        roots, ratios = cascade(backward)
        name = "backward" if backward else "forward"
        start = 1 if backward else 0
        ax[0].plot(np.arange(start,8), roots[start:], "o-", color=color, label=name)
        start = 3 if backward else 2
        ax[1].plot(np.arange(start,8), ratios[start:], "o-", color=color, label=name)
    ax[1].axhline(DELTA, color="gray", ls="--", label="Universal delta")
    for panel, label in zip(ax, ("B_k", "delta_k")):
        panel.set(xlabel="k", ylabel=label)
        panel.legend()
    figure("B_feigenbaum", fig)
    report("\nB: alpha=4.9 upper branch: fixed point -> 2 -> 4 -> 8 -> ... -> chaos with periodic windows -> ... -> 8 -> 4 -> 2 -> fixed point.")
    report("Two different attractors coexist for part of the negative-beta range; the two seeds expose their basins.")
    report("At alpha=7.5 the chaotic range is wider, with a prominent period-3/6 window and fixed-point/chaotic coexistence at beta=-0.7.")


def test_roots():
    report("\nC1 METHOD: handwritten solvers on x^2-2 and cos(x)-x; float64 tol=1e-15.")
    report("Brackets: [1,2] and [0,1]. Newton starts at the right endpoint; secant starts at both endpoints.")
    report("EXPECTED: root errors of a few machine epsilons; p=1, 2, 1.618034; bisection bound factor=0.5.")
    fig_float, axes_float = plt.subplots(1,2,figsize=(11,4))
    fig_mp, axes_mp = plt.subplots(1,2,figsize=(11,4))
    report("problem       method        float64 error    residual       high-precision p")
    with mp.workdps(160):
        definitions = [
            ("x^2-2", lambda x:x*x-2, lambda x:2*x, lambda x:x*x-2, lambda x:2*x, 1., 2., mp.sqrt(2)),
            ("cos(x)-x", lambda x:np.cos(x)-x, lambda x:-np.sin(x)-1,
             lambda x:mp.cos(x)-x, lambda x:-mp.sin(x)-1, 0., 1.,
             checked(bisection(lambda x:mp.cos(x)-x,mp.mpf(0),mp.mpf(1),mp.mpf("1e-150"),800)))
        ]
        for j,(label,g,dg,gm,dgm,a,b,ref) in enumerate(definitions):
            normal = three_solvers(g,dg,a,b)
            precise = three_solvers(gm,dgm,mp.mpf(a),mp.mpf(b),mp.mpf("1e-110"),800)
            plot_convergence(axes_float[j],normal,ref,50*np.finfo(float).eps)
            plot_convergence(axes_mp[j],precise,ref,1e-120)
            axes_float[j].set_title(label+" (float64)")
            axes_mp[j].set_title(label+" (160-digit arithmetic)")
            for name in normal:
                r, high = normal[name], precise[name]
                err = errors(r,ref)[-1]
                p = order(high,ref,1e-120)
                report(f"{label:12s} {name:10s} {err:14.3e} {float(r.residual[-1]):12.3e} {p:22.9f}")
                assert err <= 8*np.finfo(float).eps*max(1.,float(abs(ref)))
                assert abs(p-{"bisection":1.,"Newton":2.,"secant":(1+np.sqrt(5))/2}[name]) < .02
                if name == "bisection":
                    bnd = np.array(high.bounds,dtype=float)
                    assert np.allclose(bnd[1:]/bnd[:-1],.5,rtol=0,atol=1e-12)
            DATA[f"C1_{label}"] = (ref,normal,precise)
    report("Higher precision uses the SAME solver functions, with mpmath arithmetic only (no library solvers).")
    report("160-digit run: tol=1e-110, maxima=800/100/100; p estimated before the arithmetic floor.")
    report("Bisection's bracket bound halves; individual midpoint errors need not decrease every step.")
    figure("C1_float64",fig_float)
    figure("C1_orders",fig_mp)


def test_derivatives():
    report("\nC2 METHOD: central differences, alpha=4.9; state derivative at beta=0.2, sensitivity at beta=-0.7.")
    report("EXPECTED: difference proportional to h^2, followed by growth from rounding/cancellation.")
    h = np.logspace(-1,-12,23)
    cases = [(f"x={x}",float(df(x)),lambda step,x=x:(f(x+step,.2)-f(x-step,.2))/(2*step),0)
             for x in (-.65,-.2,.17,.6)]
    cases += [(f"k={k}",float(critical(-.7,2**k)[1]),
               lambda step,k=k:(critical(-.7+step,2**k)[0]-critical(-.7-step,2**k)[0])/(2*step),1)
              for k in (1,2,3,4)]
    fig,ax = plt.subplots(1,2,figsize=(11,4))
    all_errors=[]
    report("case         analytic derivative       fitted h-order       best h        minimum error")
    for name,analytic,fd,panel in cases:
        error=abs(np.array([fd(step) for step in h])-analytic)
        fit=(h>=1e-4*(1-1e-10)) & (h<=1e-3*(1+1e-10))
        slope=float(np.polyfit(np.log(h[fit]),np.log(error[fit]),1)[0])
        best=int(np.argmin(error))
        report(f"{name:9s} {analytic:22.12f} {slope:20.6f} {h[best]:13.2e} {error[best]:18.3e}")
        assert abs(slope-2)<.15 and error[-1]>5*error[best]
        ax[panel].loglog(h,error,"o-",ms=3,label=name)
        all_errors.append(error)
    for panel,title in zip(ax,("State derivative","Parameter sensitivity")):
        guide=np.logspace(-5,-2,10)
        panel.loglog(guide,guide**2,"k--",lw=.8,label="h squared")
        panel.set(title=title,xlabel="h",ylabel="Absolute difference")
        panel.legend(fontsize=8)
    report("Fit interval: 1e-4 <= h <= 1e-3. Differences for every tested h:")
    report("h             "+" ".join(f"{c[0]:>12s}" for c in cases))
    for j,step in enumerate(h):
        report(f"{step:10.2e} "+" ".join(f"{error[j]:12.3e}" for error in all_errors))
    DATA["C2"]=(h,cases,np.array(all_errors))
    figure("C2_derivatives",fig)


def test_exact():
    report("\nC3 ANALYTIC: beta=-1 gives f(0)=exp(0)-1=0 and f'(0)=0: a superstable fixed point.")
    report("METHOD: retain 32 states from x0=0, 0.001, 0.1. EXPECTED: zero is invariant; log|f'(0)|=-infinity, without NaN.")
    report("seed          first exact zero       final state       lambda")
    for seed in (0.,.001,.1):
        states,lyapunov=trajectory([-1.],seed=seed,transient=0,keep=32)
        zero=np.flatnonzero(states[:,0]==0)
        assert len(zero) and np.all(states[zero[0]:,0]==0) and np.isneginf(lyapunov[0])
        report(f"{seed:8.3g} {zero[0]:22d} {states[-1,0]:17.8g} {lyapunov[0]:12g}")
        DATA[f"C3_{seed}"]=(states,lyapunov)


def test_period_two():
    beta=-.7
    g=lambda x:f(f(x,beta),beta)-x
    roots=[float(solve_bracket(g,interval)) for interval in brackets(g,beta,beta+1)]
    x1=min(x for x in roots if abs(f(x,beta)-x)>1e-8)
    x2=float(f(x1,beta))
    exact=float((np.log(abs(df(x1)))+np.log(abs(df(x2))))/2)
    states,average=trajectory([beta],transient=5000,keep=20000)
    running=np.cumsum(log_df(states[:,0]))/np.arange(1,20001)
    difference=abs(float(average[0])-exact)
    report("\nC4 METHOD: scan/bisect f(f(x))-x=0 at beta=-0.7; exclude fixed points, then form the period-2 orbit.")
    report("EXPECTED: cycle closes; (ln|f'(x1)|+ln|f'(x2)|)/2 agrees with the long-time average.")
    report(f"x1={x1:.14f}, x2={x2:.14f}, closure residual={abs(f(x2,beta)-x1):.3e}")
    report(f"cycle multiplier={df(x1)*df(x2):.12f}, orbit lambda={exact:.14f}")
    report(f"5000 transient + 20000 retained: lambda={average[0]:.14f}, difference={difference:.3e}")
    assert abs(f(x2,beta)-x1)<1e-11 and abs(df(x1)*df(x2))<1 and difference<1e-10
    fig,ax=plt.subplots(1,2,figsize=(11,4))
    ax[0].plot(np.arange(1,201),running[:200],lw=.8)
    ax[0].axhline(exact,color="black",ls="--",label="Orbit formula")
    ax[0].set(xlabel="Retained sample count",ylabel="Lyapunov estimate")
    ax[0].legend()
    n=np.unique(np.r_[np.arange(1,1001),2001,5001,10001,20000])
    for parity in (0,1):
        selected=n[n%2==parity]
        error=abs(running[selected-1]-exact)
        nonzero=error>0
        ax[1].loglog(selected[nonzero],error[nonzero],".",label="even N" if parity==0 else "odd N")
    ax[1].set(xlabel="Retained sample count",ylabel="Difference from orbit formula")
    ax[1].legend()
    DATA["C4"]=(x1,x2,exact,states,running)
    figure("C4_period_two",fig)


def main():
    TEXT.clear(); FIGURES.clear(); DATA.clear()
    report("COMPUTATIONAL MODELLING: GAUSS MAP, PARTS A / B / C")
    report(f"Root tolerance={TOL:g}; convergence tolerance={CONVERGENCE_TOL:g}; max iterations={BISECTION_MAX}/{NEWTON_MAX}/{SECANT_MAX}.")
    report("Stop: bisection bracket half-width <= tol; Newton/secant step and residual <= tol; also stop at a computed zero.")
    report(f"Diagrams: {N_BETA} beta samples plus beta=-1; transient={TRANSIENT}; retained={KEEP}; two initial states.")
    report(f"Hysteresis: {SWEEP_POINTS} beta samples per direction; transient={SWEEP_TRANSIENT}; retained={SWEEP_KEEP}.")
    part_b()
    test_roots()
    test_derivatives()
    test_exact()
    test_period_two()
    report("\nAll four required validation tests completed successfully.")
    report("Acceptance checks: float error <= 8 eps*max(1,|root|); order error <0.02; derivative slope error <0.15.")
    report("C2 also requires roundoff growth; C4 tolerances: closure 1e-11, exponent agreement 1e-10. Raw results are printed above.")
    if SAVE_RESULTS:
        report(f"\nFigures and results.txt saved in: {OUTPUT_DIR.resolve()}")
        report("Figures: "+", ".join(name for name,_ in FIGURES))
        (OUTPUT_DIR/"results.txt").write_text("\n".join(TEXT)+"\n",encoding="utf-8")
    if SHOW_PLOTS:
        backend=plt.get_backend().lower()
        if backend in {"agg","pdf","svg","ps","pgf","cairo","template"}:
            print(f"Backend '{backend}' cannot open plot windows. Open the saved PNG/PDF files in {OUTPUT_DIR.resolve()}.")
        else:
            print("Showing plots. Close the figure windows to finish.",flush=True)
        plt.show()


if __name__ == "__main__":
    main()
