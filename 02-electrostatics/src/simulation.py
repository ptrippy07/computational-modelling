import numpy as np
import matplotlib.pyplot as plt


# Physical parameters in the normalized units of the homework.
CHARGE_AMPLITUDE = 50.0
CHARGE_WIDTH = 0.05
CHARGE_CENTRE_X = 0.3
CHARGE_CENTRE_Y = 0.6
INNER_POTENTIAL = 1.0

# Numerical parameters. Edit these canonical names.
N = 80
TOLERANCE = 1e-6
MAX_SWEEPS = 1_000_000
PLOT_METHOD = "sor"
SOR_OMEGA = None  # None uses 2/(1+sin(pi/N)) for the geometry plots.
SCALING_GRIDS = (20, 40, 80, 160)

RUN_PARTS_A_B = True
RUN_PART_C = True
VALIDATION_N = 40
VALIDATION_TOLERANCE = 1e-9
STOPPING_GRIDS = (20, 40, 80)
ACCURACY_GRIDS = (8, 16, 32, 64)
# Tight relative to the spatial errors, but above the fine-grid roundoff floor.
ACCURACY_TOLERANCE = 1e-9

SHOW_PLOTS = True  # False saves plots without opening windows.

METHODS = ("jacobi", "gauss-seidel", "sor")
LABELS = ("Jacobi", "Gauss-Seidel", "SOR")
STYLES = ("o-", "s--", "^:")
GEOMETRIES = ("G1", "G2", "G3")

# Array convention throughout: V[j, i] = V(x[i], y[j]).
# N intervals correspond to N+1 nodes in each direction.
# Part C includes tests 1, 3, 4 and 6 (the numbering follows the sheet).
# To run only Part C, set RUN_PARTS_A_B = False.


# ============================================================
# Parameters and physical model
# ============================================================

def validate_parameters():
    for name, value in (
        ("CHARGE_WIDTH", CHARGE_WIDTH),
        ("INNER_POTENTIAL", INNER_POTENTIAL),
        ("TOLERANCE", TOLERANCE),
    ):
        if not np.isfinite(value) or value <= 0:
            raise ValueError(f"{name} must be finite and positive.")

    if not np.isfinite(CHARGE_AMPLITUDE):
        raise ValueError("CHARGE_AMPLITUDE must be finite.")

    for value in (CHARGE_CENTRE_X, CHARGE_CENTRE_Y):
        if not np.isfinite(value) or not 0 <= value <= 1:
            raise ValueError("Charge centre must lie inside the unit square.")

    if not isinstance(N, (int, np.integer)) or N < 10 or N % 10:
        raise ValueError("N must be a positive multiple of 10 for all geometries.")

    if PLOT_METHOD not in METHODS:
        raise ValueError(f"PLOT_METHOD must be one of {METHODS}.")

    if SOR_OMEGA is not None and (
        not np.isfinite(SOR_OMEGA) or not 0 < SOR_OMEGA < 2
    ):
        raise ValueError("SOR_OMEGA must be None or lie strictly between 0 and 2.")

    if not isinstance(MAX_SWEEPS, (int, np.integer)) or MAX_SWEEPS <= 0:
        raise ValueError("MAX_SWEEPS must be a positive integer.")

    if len(SCALING_GRIDS) < 2:
        raise ValueError("Use at least two different grids for the slope fit.")

    if len(set(SCALING_GRIDS)) != len(SCALING_GRIDS):
        raise ValueError("SCALING_GRIDS must contain different values.")

    for n in SCALING_GRIDS:
        if not isinstance(n, (int, np.integer)) or n < 2:
            raise ValueError("Scaling grid sizes must be integers >= 2.")

    if not isinstance(VALIDATION_N, (int, np.integer)) or VALIDATION_N < 10 or VALIDATION_N % 10:
        raise ValueError("VALIDATION_N must be a positive multiple of 10.")

    for name, tolerance in (("VALIDATION_TOLERANCE", VALIDATION_TOLERANCE),
                            ("ACCURACY_TOLERANCE", ACCURACY_TOLERANCE)):
        if not np.isfinite(tolerance) or tolerance <= 0:
            raise ValueError(f"{name} must be finite and positive.")

    for grids in (STOPPING_GRIDS, ACCURACY_GRIDS):
        if len(grids) < 2 or len(set(grids)) != len(grids):
            raise ValueError("Validation grid lists need at least two distinct sizes.")
        if any(not isinstance(n, (int, np.integer)) or n < 2 for n in grids):
            raise ValueError("Validation grid sizes must be integers >= 2.")


def optimal_omega(n):
    # Required square-grid formula for the G1 scaling study.
    # Used only as a heuristic for G2/G3, where optimality is not assumed.
    if not isinstance(n, (int, np.integer)) or n < 2:
        raise ValueError("n must be an integer >= 2.")

    return 2.0 / (1.0 + np.sin(np.pi / n))


def charge_density(x, y):
    return CHARGE_AMPLITUDE * np.exp(
        -((x - CHARGE_CENTRE_X)**2 + (y - CHARGE_CENTRE_Y)**2)
        / (2 * CHARGE_WIDTH**2)
    )


def l_shape_exact_potential(x, y):
    radius = np.hypot(x, y)
    theta = np.mod(np.arctan2(y, x), 2 * np.pi)

    return radius**(2.0 / 3.0) * np.sin(2 * theta / 3)


def make_geometry(name, n=N):
    """Return coordinates, spacing, source, fixed values and domain masks.

    The solver sees only rho, dirichlet, boundary_values and h.
    Excluded storage nodes are fixed placeholders behind physical walls.
    They never enter the unknown set or the residual stopping criterion.
    """
    if name not in GEOMETRIES:
        raise ValueError(f"name must be one of {GEOMETRIES}.")

    if not isinstance(n, (int, np.integer)) or n < 2:
        raise ValueError("n must be an integer >= 2.")

    if name == "G2" and n % 10:
        raise ValueError("G2 requires n to be a multiple of 10.")

    if name == "G3" and n % 2:
        raise ValueError("G3 requires even n so the corner lies on a node.")

    lower, upper = (-1.0, 1.0) if name == "G3" else (0.0, 1.0)
    x = np.linspace(lower, upper, n + 1)
    y = x.copy()
    h = (upper - lower) / n
    X, Y = np.meshgrid(x, y)
    J, I = np.indices(X.shape)

    rho = np.zeros_like(X)
    boundary_values = np.zeros_like(X)
    domain = np.ones_like(X, dtype=bool)
    dirichlet = (I == 0) | (I == n) | (J == 0) | (J == n)

    if name == "G1":
        rho = charge_density(X, Y)

    elif name == "G2":
        lower_index = 3 * n // 10
        upper_index = 7 * n // 10

        conductor = (
            (I >= lower_index) & (I <= upper_index)
            & (J >= lower_index) & (J <= upper_index)
        )
        conductor_interior = (
            (I > lower_index) & (I < upper_index)
            & (J > lower_index) & (J < upper_index)
        )

        dirichlet |= conductor
        boundary_values[conductor] = INNER_POTENTIAL
        domain[conductor_interior] = False

    else:
        centre = n // 2
        removed = (I > centre) & (J < centre)
        corner_walls = (
            ((J == centre) & (I >= centre))
            | ((I == centre) & (J <= centre))
        )

        domain[removed] = False
        dirichlet |= removed | corner_walls
        exact = l_shape_exact_potential(X, Y)
        boundary_values[dirichlet & domain] = exact[dirichlet & domain]
        boundary_values[corner_walls] = 0.0

    return x, y, h, rho, dirichlet, boundary_values, domain


# ============================================================
# Shared numerical solvers
# ============================================================

def validate_solver_inputs(rho, dirichlet, boundary_values, h):
    rho = np.asarray(rho, dtype=float)
    dirichlet = np.asarray(dirichlet)
    boundary_values = np.asarray(boundary_values, dtype=float)

    if rho.ndim != 2 or min(rho.shape) < 3:
        raise ValueError("rho must be a two-dimensional array of at least 3x3 nodes.")

    if (
        dirichlet.dtype != np.bool_
        or dirichlet.shape != rho.shape
        or boundary_values.shape != rho.shape
    ):
        raise ValueError("Use a boolean Dirichlet mask and matching array shapes.")

    if not np.isfinite(h) or h <= 0:
        raise ValueError("h must be finite and positive.")

    if not (
        np.all(np.isfinite(rho))
        and np.all(np.isfinite(boundary_values))
    ):
        raise ValueError("Source and prescribed values must be finite.")

    if not (
        dirichlet[0].all() and dirichlet[-1].all()
        and dirichlet[:, 0].all() and dirichlet[:, -1].all()
    ):
        raise ValueError("All outer storage edges must be fixed.")

    return rho, dirichlet, boundary_values


def residual_norm(values, source, unknown, width, h):
    """Infinity norm of rho + Delta_h V, only at unknown nodes.

    values and source are flattened arrays; width is the number of x nodes.
    The h**(-2) factor is essential for the prescribed stopping criterion.
    """
    if unknown.size == 0:
        return 0.0

    r = source[unknown] + (
        values[unknown + 1] + values[unknown - 1]
        + values[unknown + width] + values[unknown - width]
        - 4 * values[unknown]
    ) / h**2

    return float(np.max(np.abs(r)))


def take_numerical_sweep(values, source, groups, width, h, method, omega):
    """Apply one complete Jacobi, red-black GS or red-black SOR sweep."""
    for nodes in groups:
        target = 0.25 * (
            values[nodes + 1] + values[nodes - 1]
            + values[nodes + width] + values[nodes - width]
            + h**2 * source[nodes]
        )

        # Jacobi: one group containing every unknown; RHS is computed
        # before assignment, so all neighbours come from the old sweep.
        # GS/SOR: red first, then black using the updated red values.
        if method == "sor":
            values[nodes] += omega * (target - values[nodes])
        else:
            values[nodes] = target


def solve_poisson(
    rho,
    dirichlet,
    boundary_values,
    h,
    method="sor",
    omega=1.8,
    tolerance=TOLERANCE,
    max_sweeps=MAX_SWEEPS,
    stopping="residual",
    exact_solution=None,
    diagnostics=None,
):
    """Return (potential, number_of_sweeps, residual_history).

    Initial potential is zero at unknowns. Dirichlet values remain fixed.
    History starts at sweep zero. Both colour stages count as ONE sweep.
    No branch in this solver depends on the physical geometry.
    Optional diagnostics is a caller-provided dictionary populated with
    residual/update/error histories. The three-value return stays unchanged.
    stopping='update' is only for the Part C comparison; the default remains
    the residual rule required in Parts A and B.
    """
    rho, dirichlet, boundary_values = validate_solver_inputs(
        rho, dirichlet, boundary_values, h
    )

    if method not in METHODS:
        raise ValueError(f"method must be one of {METHODS}.")

    if stopping not in ("residual", "update"):
        raise ValueError("stopping must be 'residual' or 'update'.")

    if diagnostics is not None and not isinstance(diagnostics, dict):
        raise ValueError("diagnostics must be a dictionary or None.")

    if exact_solution is not None:
        exact_solution = np.asarray(exact_solution, dtype=float)
        if exact_solution.shape != rho.shape or not np.all(np.isfinite(exact_solution)):
            raise ValueError("exact_solution must be finite and match rho.shape.")

    if not np.isfinite(tolerance) or tolerance <= 0:
        raise ValueError("tolerance must be finite and positive.")

    if not isinstance(max_sweeps, (int, np.integer)) or max_sweeps <= 0:
        raise ValueError("max_sweeps must be a positive integer.")

    if method == "sor" and (
        not np.isfinite(omega) or not 0 < omega < 2
    ):
        raise ValueError("SOR requires 0 < omega < 2.")

    potential = np.where(dirichlet, boundary_values, 0.0)
    values = potential.ravel()
    source = rho.ravel()
    unknown = np.flatnonzero(~dirichlet.ravel())
    width = potential.shape[1]

    if method == "jacobi":
        groups = (unknown,)
    else:
        J, I = np.indices(potential.shape)
        parity = ((I + J) % 2).ravel()
        groups = (
            unknown[parity[unknown] == 0],
            unknown[parity[unknown] == 1],
        )

    history = [residual_norm(values, source, unknown, width, h)]
    updates = [np.nan]  # No previous sweep exists at iteration zero.
    errors = []

    def record_error():
        if exact_solution is not None:
            errors.append(float(np.max(np.abs(
                values[unknown] - exact_solution.ravel()[unknown]
            ))) if unknown.size else 0.0)

    def finish(sweeps):
        if diagnostics is not None:
            diagnostics.update(
                residual=np.asarray(history), update=np.asarray(updates),
                error=np.asarray(errors), stopping=stopping,
            )
        return potential, sweeps, np.asarray(history)

    record_error()

    if unknown.size == 0 or (stopping == "residual" and history[-1] <= tolerance):
        return finish(0)

    for sweep in range(1, max_sweeps + 1):
        previous = values[unknown].copy() if diagnostics is not None or stopping == "update" else None
        take_numerical_sweep(
            values, source, groups, width, h, method, omega
        )
        norm = residual_norm(values, source, unknown, width, h)

        if not np.isfinite(norm):
            raise FloatingPointError("Nonfinite residual encountered.")

        history.append(norm)
        change = float(np.max(np.abs(values[unknown] - previous))) if previous is not None else np.nan
        if diagnostics is not None:
            updates.append(change)
        record_error()

        converged = norm <= tolerance if stopping == "residual" else change < tolerance
        if converged:
            return finish(sweep)

    raise RuntimeError(
        f"{method} did not converge after {max_sweeps} sweeps; "
        f"final residual={history[-1]:.8e}."
    )


# ============================================================
# Electric field and plotting helpers
# ============================================================

def electric_field(potential, h, domain):
    """Compute -grad(V) without taking differences across excluded regions.

    Central differences internally; one-sided differences at walls.
    At least two physical inward neighbours give second-order differences;
    otherwise use a first-order difference. Undefined values remain NaN.
    """
    components = []

    for axis in (1, 0):  # x derivative, then y derivative.
        derivative = np.full_like(potential, np.nan, dtype=float)

        for j, i in np.argwhere(domain):
            position = [j, i]

            def neighbour(offset):
                point = position.copy()
                point[axis] += offset

                if (
                    0 <= point[axis] < potential.shape[axis]
                    and domain[tuple(point)]
                ):
                    return potential[tuple(point)]

                return None

            minus = neighbour(-1)
            plus = neighbour(1)

            if minus is not None and plus is not None:
                derivative[j, i] = (plus - minus) / (2 * h)

            elif plus is not None:
                plus_two = neighbour(2)

                if plus_two is not None:
                    derivative[j, i] = (
                        -3 * potential[j, i] + 4 * plus - plus_two
                    ) / (2 * h)
                else:
                    derivative[j, i] = (plus - potential[j, i]) / h

            elif minus is not None:
                minus_two = neighbour(-2)

                if minus_two is not None:
                    derivative[j, i] = (
                        3 * potential[j, i] - 4 * minus + minus_two
                    ) / (2 * h)
                else:
                    derivative[j, i] = (potential[j, i] - minus) / h

        components.append(-derivative)

    return tuple(components)


def finish_plot(fig, filename):
    for ax in fig.axes:
        if ax.get_legend_handles_labels()[0]:
            ax.legend()

    fig.tight_layout()

    try:
        fig.savefig(filename, dpi=300, bbox_inches="tight")

        if SHOW_PLOTS:
            plt.show()

    finally:
        plt.close(fig)


def heading(text):
    print(
        "\n" + "=" * 60
        + "\n" + text
        + "\n" + "=" * 60,
        flush=True,
    )


def plot_potential_and_field(name, geometry, potential, sweeps, method):
    x, y, h, _, dirichlet, _, domain = geometry
    X, Y = np.meshgrid(x, y)
    Ex, Ey = electric_field(potential, h, domain)

    if name == "G3":
        centre = (len(x) - 1) // 2
        # V is finite here, but its exact gradient is singular.
        Ex[centre, centre] = Ey[centre, centre] = np.nan

    plotted_potential = np.ma.array(potential, mask=~domain)
    fig, ax = plt.subplots(figsize=(9, 7))

    image = ax.pcolormesh(
        X, Y, plotted_potential, shading="auto", cmap="viridis"
    )
    lower = float(plotted_potential.min())
    upper = float(plotted_potential.max())

    if upper > lower:
        ax.contour(
            X, Y, plotted_potential,
            levels=np.linspace(lower, upper, 13)[1:-1],
            colors="white", linewidths=0.7,
        )

    magnitude = np.hypot(Ex, Ey)
    denominator = np.where(magnitude > 1e-12, magnitude, np.nan)
    horizontal = np.ma.masked_where(
        dirichlet | ~domain, Ex / denominator
    )
    vertical = np.ma.masked_where(
        dirichlet | ~domain, Ey / denominator
    )
    stride = max(1, (len(x) - 1) // 20)
    sample = (slice(None, None, stride), slice(None, None, stride))

    # Unit arrows show direction only; magnitude is not encoded by length.
    ax.quiver(
        X[sample], Y[sample], horizontal[sample], vertical[sample],
        color="black", angles="xy", scale_units="xy",
        scale=30 / (x[-1] - x[0]), width=0.003,
    )

    if name == "G2":
        ax.fill(
            [0.3, 0.7, 0.7, 0.3], [0.3, 0.3, 0.7, 0.7],
            facecolor="0.85", edgecolor="black", zorder=4,
        )
        ax.text(
            0.5, 0.5, f"Conductor\nV = {INNER_POTENTIAL:g}",
            ha="center", va="center", zorder=5,
        )

    elif name == "G3":
        ax.plot([0, 0, 1], [-1, 0, 0], "k-", linewidth=1.5)

    ax.set(
        xlabel="x (normalized)", ylabel="y (normalized)",
        title=(
            f"{name}: Potential, Equipotentials and Field Direction\n"
            f"N={len(x)-1}, {LABELS[METHODS.index(method)]}, "
            f"{sweeps} sweeps"
        ),
        aspect="equal",
    )
    fig.colorbar(image, ax=ax, label="Potential V (normalized)")
    finish_plot(fig, f"{name.lower()}_potential_field.png")

    return Ex, Ey


def plot_diagonal_field(x, Ex, Ey):
    magnitude = np.hypot(Ex, Ey).diagonal().copy()
    n = len(x) - 1
    lower = 3 * n // 10
    upper = 7 * n // 10

    # The sharp conductor corners have no finite smooth exterior gradient.
    # Break the curve there instead of averaging across the conductor wall.
    magnitude[lower:upper + 1] = np.nan

    fig, ax = plt.subplots(figsize=(9, 6))
    ax.plot(x, magnitude, "o-", markersize=3, label="Exterior field")
    ax.plot(
        [0.3, 0.7], [0, 0], color="0.4",
        label="Conductor interior: |E| = 0",
    )
    ax.axvspan(0.3, 0.7, color="0.5", alpha=0.12)
    ax.set(
        xlabel="x = y (normalized coordinate)",
        ylabel="|E| (normalized)",
        title="G2: Electric Field Along the Diagonal x = y",
    )
    ax.grid(True, alpha=0.3)
    finish_plot(fig, "g2_diagonal_field.png")


# ============================================================
# Part B: Potential and field for the three geometries
# ============================================================

def run_geometry_plots():
    heading("PART B: POTENTIAL AND ELECTRIC FIELD")
    results = {}
    omega = optimal_omega(N) if SOR_OMEGA is None else SOR_OMEGA

    for name in GEOMETRIES:
        geometry = make_geometry(name, N)
        x, _, h, rho, dirichlet, boundary_values, _ = geometry
        potential, sweeps, history = solve_poisson(
            rho, dirichlet, boundary_values, h,
            method=PLOT_METHOD, omega=omega,
        )

        print(
            f"\n{name}, N={N}, {LABELS[METHODS.index(PLOT_METHOD)]}: "
            f"{sweeps} sweeps; residual={history[-1]:.8e}",
            flush=True,
        )
        if PLOT_METHOD == "sor":
            print(f"SOR omega = {omega:.10f}", flush=True)

        Ex, Ey = plot_potential_and_field(
            name, geometry, potential, sweeps, PLOT_METHOD
        )

        if name == "G2":
            plot_diagonal_field(x, Ex, Ey)

        results[name] = (potential, sweeps, history, omega)

    return results


# ============================================================
# Part B: Iteration-count scaling and residual histories
# ============================================================

def run_convergence_comparison(geometry_results=None):
    heading("PART B: G1 ITERATION-COUNT SCALING")
    grids = np.asarray(SCALING_GRIDS, dtype=int)
    counts = np.zeros((len(METHODS), len(grids)), dtype=int)
    plot_histories = {}

    print("Sweep counts measure iterations, not total computational work.")
    print("The finest Jacobi run can take noticeably longer than SOR.")

    for grid_index, n in enumerate(grids):
        _, _, h, rho, dirichlet, boundary_values, _ = make_geometry("G1", n)

        for method_index, (method, label) in enumerate(zip(METHODS, LABELS)):
            omega = optimal_omega(n) if method == "sor" else 1.0

            # Reuse the geometry result only when all numerical settings match.
            cached = None if geometry_results is None else geometry_results.get("G1")
            reuse = (
                cached is not None and n == N and method == PLOT_METHOD
                and (method != "sor" or cached[3] == omega)
            )

            if reuse:
                _, sweeps, history, _ = cached
            else:
                _, sweeps, history = solve_poisson(
                    rho, dirichlet, boundary_values, h,
                    method=method, omega=omega,
                )

            counts[method_index, grid_index] = sweeps

            if n == N:
                plot_histories[method] = history

            print(
                f"N={n:3d}, {label:12s}: {sweeps:7d} sweeps; "
                f"residual={history[-1]:.8e}",
                flush=True,
            )

    fig, ax = plt.subplots(figsize=(9, 6))

    for values, label, style in zip(counts, LABELS, STYLES):
        if np.any(values <= 0):
            raise ValueError("Cannot fit log(sweeps) when a count is zero.")

        slope, intercept = np.polyfit(np.log(grids), np.log(values), 1)
        print(f"{label}: fitted log-log slope = {slope:.6f}", flush=True)

        line, = ax.loglog(grids, values, style, label=f"{label} sweeps")
        ax.loglog(
            grids, np.exp(intercept) * grids**slope, "--",
            color=line.get_color(), label=f"{label} fit: slope {slope:.3f}",
        )

    ax.set(
        xlabel="N (intervals per direction)",
        ylabel="Complete sweeps to residual tolerance",
        title=f"G1: Iteration-Count Scaling, Tolerance = {TOLERANCE:g}",
    )
    ax.set_xticks(grids, labels=[str(n) for n in grids])
    ax.minorticks_off()
    ax.grid(True, which="both", alpha=0.3)
    finish_plot(fig, "g1_sweep_scaling.png")

    if len(plot_histories) == len(METHODS):
        fig, ax = plt.subplots(figsize=(9, 6))

        for method, label in zip(METHODS, LABELS):
            history = plot_histories[method]
            ax.semilogy(np.arange(len(history)), history, label=label)

        ax.axhline(
            TOLERANCE, color="black", linestyle="--", label="Stopping tolerance"
        )
        ax.set(
            xlabel="Complete sweep (0 = initial guess)",
            ylabel="Residual infinity norm",
            title=f"G1: Residual Histories, N = {N}",
        )
        ax.grid(True, which="both", alpha=0.3)
        finish_plot(fig, "g1_residual_histories.png")

    return grids, counts


# ============================================================
# Part C helpers: manufactured solutions and numerical error bounds
# ============================================================

def manufactured_problem(kind, n):
    geometry = make_geometry("G2" if kind == "polynomial" else "G1", n)
    x, y, h, _, fixed, _, domain = geometry
    X, Y = np.meshgrid(x, y)

    if kind == "polynomial":
        exact = X**3 + 2 * Y**2 + X * Y
        rho = -6 * X - 4
    elif kind == "exponential":
        exact = np.exp(X + 2 * Y)
        rho = -5 * exact
    else:
        raise ValueError("Unknown manufactured problem.")

    # On G2 the conductor interior is fixed storage too. Giving its exact
    # polynomial values enforces the exact data on every conductor surface.
    boundary = np.where(fixed, exact, 0.0)
    return (x, y, h, rho, fixed, boundary, domain), exact


def unit_square_error_bound(potential, rho, h, residual):
    """Potential-error bound relative to the exact DISCRETE solution.

    For G1/G2 with exact Dirichlet data: max error <= max residual / 8.
    Add a conservative allowance for computing the stencil in floating point;
    this allowance is not a spatial-discretization-error estimate.
    """
    residual_roundoff = 64 * np.finfo(float).eps * (
        np.max(np.abs(rho)) + 8 * np.max(np.abs(potential)) / h**2
    )
    return (residual + residual_roundoff) / 8


def validation_omega(n, method):
    # Respect the editable omega for validation, unlike the prescribed
    # Part B scaling comparison, which always uses optimal_omega(n).
    if method != "sor":
        return 1.0
    return optimal_omega(n) if SOR_OMEGA is None else SOR_OMEGA


# ============================================================
# Test 1: Exact polynomial on the multiply connected domain
# ============================================================

def test_exact_polynomial():
    heading("TEST 1: EXACT POLYNOMIAL ON G2")
    print("Tested: stencil, source sign, inner/outer Dirichlet data, all methods.")
    print("Expected: no truncation error; final potential error bounded by residual/8,")
    print("with a floating-point allowance. Error need not decrease every sweep.")
    geometry, exact = manufactured_problem("polynomial", VALIDATION_N)
    _, _, h, rho, fixed, boundary, _ = geometry
    fig, ax = plt.subplots(figsize=(9, 6))
    results = {}

    for method, label in zip(METHODS, LABELS):
        diagnostics = {}
        potential, sweeps, history = solve_poisson(
            rho, fixed, boundary, h, method=method,
            omega=validation_omega(VALIDATION_N, method),
            tolerance=VALIDATION_TOLERANCE, exact_solution=exact,
            diagnostics=diagnostics,
        )
        error = diagnostics["error"][-1]
        bound = unit_square_error_bound(potential, rho, h, history[-1])
        print(
            f"{label:12s}: sweeps={sweeps:6d}; residual={history[-1]:.8e}; "
            f"max error={error:.8e}; bound={bound:.8e}; pass={error <= bound}",
            flush=True,
        )
        ax.semilogy(np.arange(sweeps + 1), diagnostics["error"], label=label)
        results[method] = dict(error=error, bound=bound, sweeps=sweeps,
                               residual=history[-1], diagnostics=diagnostics)

    ax.set(
        xlabel="Complete sweep (0 = initial guess)",
        ylabel="Maximum absolute potential error at unknown nodes",
        title=f"Test 1: Polynomial Error History on G2, N={VALIDATION_N}",
    )
    ax.grid(True, which="both", alpha=0.3)
    finish_plot(fig, "test_1_polynomial_errors.png")
    return results


# ============================================================
# Test 3: Residual stopping versus update stopping
# ============================================================

def test_stopping_criterion():
    heading("TEST 3: STOPPING CRITERION")
    print("Tested: Jacobi with residual stopping versus update stopping on G1.")
    print("Expected: the same numerical tolerance does not mean the same accuracy.")
    print("Jacobi satisfies update(k) = h^2 * residual(k-1) / 4 in exact arithmetic.")
    print("Potential differences below use a tightly converged SOR reference.")
    print("An update-stopped run failing the residual rule is an expected finding.")
    results = {}

    for n in STOPPING_GRIDS:
        _, _, h, rho, fixed, boundary, _ = make_geometry("G1", n)
        reference, _, reference_history = solve_poisson(
            rho, fixed, boundary, h, method="sor",
            omega=validation_omega(n, "sor"), tolerance=ACCURACY_TOLERANCE,
        )
        reference_bound = unit_square_error_bound(reference, rho, h, reference_history[-1])
        print(f"\nN={n}; reference discrete-error bound={reference_bound:.8e}")

        for stopping in ("residual", "update"):
            diagnostics = {}
            potential, sweeps, history = solve_poisson(
                rho, fixed, boundary, h, method="jacobi",
                tolerance=TOLERANCE, stopping=stopping, diagnostics=diagnostics,
            )
            difference = float(np.max(np.abs(potential[~fixed] - reference[~fixed])))
            print(
                f"  {stopping:8s}: sweeps={sweeps:6d}; "
                f"residual={history[-1]:.8e}; update={diagnostics['update'][-1]:.8e}; "
                f"reference difference={difference:.8e}; "
                f"residual rule satisfied={history[-1] <= TOLERANCE}",
                flush=True,
            )
            results[(n, stopping)] = dict(
                sweeps=sweeps, diagnostics=diagnostics, reference_difference=difference,
                reference_bound=reference_bound,
            )

    n = max(STOPPING_GRIDS)
    fig, axes = plt.subplots(2, 1, figsize=(9, 9), sharex=True)

    for stopping, style in zip(("residual", "update"), ("-", "--")):
        diagnostics = results[(n, stopping)]["diagnostics"]
        sweeps = np.arange(len(diagnostics["residual"]))
        for ax, key in zip(axes, ("residual", "update")):
            line, = ax.semilogy(sweeps, diagnostics[key], style,
                                label=f"{stopping.capitalize()} stopping")
            ax.plot(sweeps[-1], diagnostics[key][-1], "o", color=line.get_color())

    for ax in axes:
        ax.axhline(TOLERANCE, color="black", linestyle=":", label="Tolerance")
        ax.grid(True, which="both", alpha=0.3)

    axes[0].set(ylabel="Residual infinity norm",
                title=f"Test 3: Jacobi Stopping Rules on G1, N={n}")
    axes[1].set(xlabel="Complete sweep", ylabel="Update infinity norm")
    finish_plot(fig, "test_3_stopping_criteria.png")
    return results


# ============================================================
# Test 4: Spatial order of accuracy
# ============================================================

def test_order_of_accuracy():
    heading("TEST 4: SPATIAL ORDER OF ACCURACY")
    print("Tested: V_exact=exp(x+2y), rho=-5 exp(x+2y), exact square boundaries.")
    print("Expected: e_inf approximately C h^2; fitted/observed orders approach 2.")
    print("An iteration-error bound below 1% of measured error checks separation.")
    grids = np.sort(np.asarray(ACCURACY_GRIDS))
    spacings = 1.0 / grids
    fig, ax = plt.subplots(figsize=(9, 6))
    results = {}

    for method, label, style in zip(METHODS, LABELS, STYLES):
        errors = []
        bounds = []

        for n in grids:
            geometry, exact = manufactured_problem("exponential", n)
            _, _, h, rho, fixed, boundary, _ = geometry
            potential, sweeps, history = solve_poisson(
                rho, fixed, boundary, h, method=method,
                omega=validation_omega(n, method), tolerance=ACCURACY_TOLERANCE,
            )
            error = float(np.max(np.abs(potential[~fixed] - exact[~fixed])))
            bound = unit_square_error_bound(potential, rho, h, history[-1])
            errors.append(error)
            bounds.append(bound)
            print(
                f"{label:12s}, N={n:3d}: error={error:.8e}; "
                f"iteration bound={bound:.8e}; residual={history[-1]:.8e}; "
                f"iteration error negligible={bound < 0.01 * error}", flush=True,
            )

        errors = np.asarray(errors)
        if np.any(errors <= 0):
            raise ValueError("Positive errors are required for the order fit.")
        slope, intercept = np.polyfit(np.log(spacings), np.log(errors), 1)
        orders = np.log(errors[:-1] / errors[1:]) / np.log(spacings[:-1] / spacings[1:])
        print(f"  {label}: fitted order={slope:.6f}; successive orders={orders}")
        line, = ax.loglog(spacings, errors, style, label=f"{label}: p={slope:.3f}")
        ax.loglog(spacings, np.exp(intercept) * spacings**slope, "--",
                  color=line.get_color(), alpha=0.6)
        results[method] = dict(errors=errors, iteration_bounds=np.asarray(bounds),
                               slope=slope, observed_orders=orders)

    ax.set(xlabel="Grid spacing h", ylabel="Maximum absolute potential error",
           title="Test 4: Spatial Accuracy for a Smooth Manufactured Solution")
    ax.grid(True, which="both", alpha=0.3)
    finish_plot(fig, "test_4_spatial_accuracy.png")
    return results


# ============================================================
# Test 6: Symmetry, maximum principle and coordinate orientation
# ============================================================

def test_symmetry_and_orientation():
    heading("TEST 6: SYMMETRY, BOUNDS AND ORIENTATION")
    print("G2 expected: V=V.T, V=V[:,::-1], and 0 <= V <= V0.")
    print("Symmetry tolerance = twice the estimated remaining potential-error bound.")
    geometry = make_geometry("G2", VALIDATION_N)
    x, y, h, rho, fixed, boundary, _ = geometry
    results = {}
    maps = None

    for method, label in zip(METHODS, LABELS):
        potential, sweeps, history = solve_poisson(
            rho, fixed, boundary, h, method=method,
            omega=validation_omega(VALIDATION_N, method), tolerance=VALIDATION_TOLERANCE,
        )
        swap = potential - potential.T
        reflection = potential - potential[:, ::-1]
        bound = unit_square_error_bound(potential, rho, h, history[-1])
        symmetry_tolerance = 2 * bound
        swap_error = float(np.max(np.abs(swap)))
        reflection_error = float(np.max(np.abs(reflection)))
        lower, upper = float(potential.min()), float(potential.max())
        print(
            f"{label:12s}: swap={swap_error:.8e}; reflection={reflection_error:.8e}; "
            f"symmetry tolerance={symmetry_tolerance:.8e}; "
            f"symmetry pass={max(swap_error, reflection_error) <= symmetry_tolerance}",
            flush=True,
        )
        print(
            f"  min V={lower:.10f}; max V={upper:.10f}; "
            f"bounds pass={lower >= -bound and upper <= INNER_POTENTIAL + bound}"
        )
        results[method] = dict(swap_error=swap_error, reflection_error=reflection_error,
                               symmetry_tolerance=symmetry_tolerance, minimum=lower,
                               maximum=upper, potential=potential)
        if method == PLOT_METHOD:
            maps = (swap, reflection)

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    scale = max(float(np.max(np.abs(d))) for d in maps)
    # If both differences are identically zero, use a small nonzero scale
    # to avoid a degenerate colour axis. Actual maxima are labelled below.
    scale = max(scale, np.finfo(float).eps * max(1.0, INNER_POTENTIAL))

    for ax, difference, title in zip(
        axes, maps, ("V(x,y) - V(y,x)", "V(x,y) - V(1-x,y)")
    ):
        image = ax.pcolormesh(x, y, difference, shading="auto", cmap="RdBu_r",
                              vmin=-scale, vmax=scale)
        ax.set(xlabel="x", ylabel="y", aspect="equal",
               title=f"{title}\nmax |difference|={np.max(np.abs(difference)):.3e}")
        fig.colorbar(image, ax=ax, label="Potential difference")

    fig.suptitle(f"Test 6: G2 Difference Maps, {LABELS[METHODS.index(PLOT_METHOD)]}")
    finish_plot(fig, "test_6_symmetry_difference_maps.png")

    geometry = make_geometry("G1", VALIDATION_N)
    x, y, h, rho, fixed, boundary, domain = geometry
    potential, _, _ = solve_poisson(
        rho, fixed, boundary, h, method=PLOT_METHOD,
        omega=validation_omega(VALIDATION_N, PLOT_METHOD), tolerance=VALIDATION_TOLERANCE,
    )
    j, i = np.unravel_index(np.argmax(potential), potential.shape)
    maximum = (float(x[i]), float(y[j]))
    source_distance = np.hypot(x[i] - CHARGE_CENTRE_X, y[j] - CHARGE_CENTRE_Y)
    transposed_distance = np.hypot(x[i] - CHARGE_CENTRE_Y, y[j] - CHARGE_CENTRE_X)
    print(f"\nG1 maximum coordinates: x={maximum[0]:.8f}, y={maximum[1]:.8f}")
    print(f"Distance to source centre={source_distance:.8e}; grid spacing={h:.8e}")
    print(f"Distance to transposed centre={transposed_distance:.8e}")
    if CHARGE_CENTRE_X != CHARGE_CENTRE_Y:
        print(f"Orientation check (closer to correct centre): {source_distance < transposed_distance}")
    else:
        print("Orientation check inconclusive: source coordinates are equal.")
    print("Exact coincidence with the source centre is not required: walls can shift the maximum.")

    fig, ax = plt.subplots(figsize=(8, 6))
    image = ax.pcolormesh(x, y, np.ma.array(potential, mask=~domain),
                          shading="auto", cmap="viridis")
    ax.plot(CHARGE_CENTRE_X, CHARGE_CENTRE_Y, "rx", markersize=11,
             markeredgewidth=2, label="Source centre")
    ax.plot(*maximum, "wo", markersize=10, markerfacecolor="none",
             markeredgewidth=2, label="Numerical potential maximum")
    ax.plot(CHARGE_CENTRE_Y, CHARGE_CENTRE_X, "r+", markersize=11,
             label="Transposed source coordinates")
    ax.set(xlabel="x", ylabel="y", aspect="equal", title="Test 6: G1 Coordinate Orientation")
    fig.colorbar(image, ax=ax, label="Potential V")
    finish_plot(fig, "test_6_g1_orientation.png")
    results["g1_maximum"] = maximum
    return results


# ============================================================
# Program entry point
# ============================================================

def run_parts_a_b():
    results = run_geometry_plots()
    return run_convergence_comparison(results)


def main():
    validate_parameters()
    if RUN_PARTS_A_B:
        run_parts_a_b()
    if RUN_PART_C:
        run_all_validation_tests()


def run_all_validation_tests():
    return {
        1: test_exact_polynomial(),
        3: test_stopping_criterion(),
        4: test_order_of_accuracy(),
        6: test_symmetry_and_orientation(),
    }


if __name__ == "__main__":
    main()
