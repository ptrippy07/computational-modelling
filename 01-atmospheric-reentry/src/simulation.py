
import numpy as np
import matplotlib.pyplot as plt

# Physical parameters (SI units). Edit these canonical names.
MASS = 100.0
AREA = 1.0
DRAG_COEFFICIENT = 0.5
SURFACE_GRAVITY = 9.81
EARTH_RADIUS = 6.371e6
SEA_LEVEL_DENSITY = 1.225
SCALE_HEIGHT = 8500.0
INITIAL_ALTITUDE = 80_000.0
INITIAL_VELOCITY = 0.0
DT = 0.1

# Compatibility names from the earlier script.
G0 = SURFACE_GRAVITY
RHO0 = SEA_LEVEL_DENSITY

SHOW_PLOTS = True  # False saves plots without opening windows.

METHODS = ("euler", "euler-richardson")
LABELS = ("Euler", "Euler-Richardson")
STYLES = ("--", ":")


# ============================================================
# Parameters and physical model
# ============================================================

def validate_parameters():
    for name, value in (
        ("MASS", MASS),
        ("SURFACE_GRAVITY", SURFACE_GRAVITY),
        ("EARTH_RADIUS", EARTH_RADIUS),
        ("SCALE_HEIGHT", SCALE_HEIGHT),
        ("DT", DT),
    ):
        if not np.isfinite(value) or value <= 0:
            raise ValueError(f"{name} must be finite and positive.")

    for name, value in (
        ("AREA", AREA),
        ("DRAG_COEFFICIENT", DRAG_COEFFICIENT),
        ("SEA_LEVEL_DENSITY", SEA_LEVEL_DENSITY),
        ("INITIAL_ALTITUDE", INITIAL_ALTITUDE),
    ):
        if not np.isfinite(value) or value < 0:
            raise ValueError(
                f"{name} must be finite and nonnegative."
            )

    if not np.isfinite(INITIAL_VELOCITY):
        raise ValueError("INITIAL_VELOCITY must be finite.")


def gravity(altitude):
    h = np.asarray(altitude, dtype=float)

    if np.any(~np.isfinite(h)) or np.any(h <= -EARTH_RADIUS):
        raise ValueError(
            "Gravity requires finite h > -EARTH_RADIUS."
        )

    return SURFACE_GRAVITY * (
        EARTH_RADIUS / (EARTH_RADIUS + h)
    )**2


def air_density(altitude):
    h = np.asarray(altitude, dtype=float)

    if np.any(~np.isfinite(h)):
        raise ValueError("Altitude must be finite.")

    if SEA_LEVEL_DENSITY == 0:
        return np.zeros_like(h)

    with np.errstate(over="raise", invalid="raise"):
        return SEA_LEVEL_DENSITY * np.exp(-h / SCALE_HEIGHT)


def derivatives(altitude, velocity):
    # v*abs(v) equals v**2 during descent and reverses drag
    # appropriately if velocity is upward.
    drag = (
        DRAG_COEFFICIENT
        * air_density(altitude)
        * AREA
        / (2 * MASS)
    )

    return (
        -velocity,
        gravity(altitude) - drag * velocity * abs(velocity),
    )


def terminal_velocity(altitude):
    denominator = (
        DRAG_COEFFICIENT * air_density(altitude) * AREA
    )

    # No atmosphere/drag means no finite terminal velocity.
    with np.errstate(divide="ignore"):
        return np.sqrt(
            2 * MASS * gravity(altitude) / denominator
        )


def constant_terminal_velocity():
    denominator = (
        DRAG_COEFFICIENT * SEA_LEVEL_DENSITY * AREA
    )

    if denominator <= 0:
        raise ValueError(
            "Tests 2 and 3 require positive density, area and drag."
        )

    return np.sqrt(
        2 * MASS * SURFACE_GRAVITY / denominator
    )


def constant_gravity_vacuum_derivatives(altitude, velocity):
    return -velocity, SURFACE_GRAVITY


def constant_gravity_density_derivatives(altitude, velocity):
    drag = (
        DRAG_COEFFICIENT
        * SEA_LEVEL_DENSITY
        * AREA
        / (2 * MASS)
    )

    return (
        -velocity,
        SURFACE_GRAVITY - drag * velocity * abs(velocity),
    )


def variable_gravity_vacuum_derivatives(altitude, velocity):
    return -velocity, gravity(altitude)


# ============================================================
# Shared numerical solvers
# ============================================================

def take_numerical_step(
    altitude,
    velocity,
    dt,
    derivative_function,
    method,
):
    """Both the main simulation and tests use these same updates."""

    if method not in METHODS:
        raise ValueError(f"method must be one of {METHODS}.")

    if not np.isfinite(dt) or dt <= 0:
        raise ValueError("dt must be finite and positive.")

    if not np.all(np.isfinite([altitude, velocity])):
        raise ValueError("The state must be finite.")

    with np.errstate(
        over="raise",
        invalid="raise",
        divide="raise",
    ):
        dh, dv = derivative_function(altitude, velocity)

        if method == "euler-richardson":
            dh, dv = derivative_function(
                altitude + 0.5 * dt * dh,
                velocity + 0.5 * dt * dv,
            )

        next_h = altitude + dt * dh
        next_v = velocity + dt * dv

    if not np.all(np.isfinite([next_h, next_v])):
        raise FloatingPointError(
            "Nonfinite state: check the model and dt."
        )

    return float(next_h), float(next_v)


def simulate(
    derivative_function,
    method,
    dt,
    end_time=None,
    initial_altitude=INITIAL_ALTITUDE,
    initial_velocity=INITIAL_VELOCITY,
    max_steps=1_000_000,
):
    """
    end_time=None:
        Stop at ground using linear final-step interpolation.

    end_time supplied:
        Integrate to that fixed physical time.
    """

    if method not in METHODS or not callable(derivative_function):
        raise ValueError(
            "Supply a valid method and derivative function."
        )

    if not np.isfinite(dt) or dt <= 0:
        raise ValueError("dt must be finite and positive.")

    if not np.all(
        np.isfinite([initial_altitude, initial_velocity])
    ):
        raise ValueError("Initial conditions must be finite.")

    if initial_altitude < 0:
        raise ValueError(
            "Initial altitude must be nonnegative."
        )

    if end_time is not None and (
        not np.isfinite(end_time) or end_time < 0
    ):
        raise ValueError(
            "end_time must be finite and nonnegative."
        )

    if (
        not isinstance(max_steps, (int, np.integer))
        or max_steps <= 0
    ):
        raise ValueError(
            "max_steps must be a positive integer."
        )

    t = 0.0
    h = float(initial_altitude)
    v = float(initial_velocity)

    states = [(t, h, v)]

    for step in range(max_steps):
        if (
            end_time is None and h <= 0
        ) or (
            end_time is not None and t >= end_time
        ):
            break

        # Avoid accumulated roundoff from repeatedly adding dt.
        next_t = (step + 1) * dt

        if end_time is not None:
            next_t = min(next_t, end_time)

        step_dt = next_t - t

        if step_dt <= 0:
            raise RuntimeError(
                "Time cannot advance at floating-point precision."
            )

        next_h, next_v = take_numerical_step(
            h,
            v,
            step_dt,
            derivative_function,
            method,
        )

        if end_time is None and next_h <= 0:
            fraction = h / (h - next_h)

            states.append(
                (
                    t + fraction * step_dt,
                    0.0,
                    v + fraction * (next_v - v),
                )
            )
            break

        t, h, v = next_t, next_h, next_v
        states.append((t, h, v))

        if end_time is not None and t >= end_time:
            break

    else:
        raise RuntimeError(
            "Maximum step count reached before the endpoint."
        )

    return tuple(np.asarray(states, dtype=float).T)


def simulate_for_fixed_time(
    derivative_function,
    method,
    dt,
    end_time,
    initial_altitude=INITIAL_ALTITUDE,
    initial_velocity=INITIAL_VELOCITY,
):
    return simulate(
        derivative_function,
        method,
        dt,
        end_time,
        initial_altitude,
        initial_velocity,
    )


def simulate_until_ground(
    derivative_function,
    method,
    dt,
    initial_altitude=INITIAL_ALTITUDE,
    initial_velocity=INITIAL_VELOCITY,
):
    return simulate(
        derivative_function,
        method,
        dt,
        None,
        initial_altitude,
        initial_velocity,
    )


def simulate_euler(dt=DT):
    return simulate_until_ground(
        derivatives,
        "euler",
        dt,
    )


def simulate_euler_richardson(dt=DT):
    return simulate_until_ground(
        derivatives,
        "euler-richardson",
        dt,
    )

def finish_plot(fig, filename):
    for ax in fig.axes:
        ax.grid(True, which="both", alpha=0.3)

        if ax.get_legend_handles_labels()[0]:
            ax.legend()

    fig.tight_layout()

    try:
        fig.savefig(
            filename,
            dpi=300,
            bbox_inches="tight",
        )

        if SHOW_PLOTS:
           
            plt.show()

    finally:
        plt.close(fig)


def heading(text):
    print(
        "\n" + "=" * 60
        + "\n" + text
        + "\n" + "=" * 60
    )



def run_parts_a_b():
    heading("PARTS A, B AND D: REALISTIC REENTRY")

    results = [
        simulate_euler(),
        simulate_euler_richardson(),
    ]

    filenames = (
        "euler_results.csv",
        "euler_richardson_results.csv",
    )

    for (t, h, v), label, filename in zip(
        results,
        LABELS,
        filenames,
    ):
        peak = np.argmax(v)

        print(f"\n{label}: {len(t)} recorded states")
        print(
            f"Descent time: {t[-1]:.8f} s; "
            f"final altitude: {h[-1]:.2f} m"
        )
        print(
            f"Maximum velocity: {v[peak]:.8f} m/s"
        )
        print(
            f"At t={t[peak]:.8f} s, "
            f"h={h[peak]:.8f} m"
        )
        print(
            f"Impact velocity: {v[-1]:.8f} m/s"
        )

        print("First five states:")

        for ti, hi, vi in zip(
            t[:5],
            h[:5],
            v[:5],
        ):
            print(
                f"t={ti:.2f} s, "
                f"h={hi:.6f} m, "
                f"v={vi:.6f} m/s"
            )

        np.savetxt(
            filename,
            np.column_stack((t, h, v)),
            delimiter=",",
            header="time_s,altitude_m,velocity_m_per_s",
            comments="",
            fmt="%.8f",
        )

   
    fig, ax = plt.subplots(figsize=(9, 6))

    for (t, h, v), label, style in zip(
        results,
        LABELS,
        STYLES,
    ):
        ax.plot(
            t,
            h / 1000,
            style,
            label=label,
            linewidth=2,
        )

    ax.set(
        xlabel="Time (s)",
        ylabel="Altitude (km)",
        title="Probe Altitude During Atmospheric Reentry",
    )

    finish_plot(fig, "altitude_vs_time.png")

    
    fig, ax = plt.subplots(figsize=(9, 6))

    for (t, h, v), label, style in zip(
        results,
        LABELS,
        STYLES,
    ):
        ax.plot(
            t,
            v,
            style,
            label=label,
            linewidth=2,
        )

    t, h, v = results[1]
    vt = terminal_velocity(h)

    if np.all(np.isfinite(vt)):
        ax.plot(
            t,
            vt,
            "r-.",
            label="Local terminal velocity (ER altitude)",
        )
    else:
        print(
            "No finite terminal-velocity curve "
            "for this atmosphere."
        )

    ax.set(
        xlabel="Time (s)",
        ylabel="Velocity (m/s)",
        title="Probe Velocity During Atmospheric Reentry",
    )

    finish_plot(fig, "velocity_vs_time.png")


    te, he, _ = results[0]
    mask = te <= min(te[-1], t[-1])

    difference = (
        he[mask] - np.interp(te[mask], t, h)
    )

    fig, ax = plt.subplots(figsize=(9, 5))

    ax.plot(
        te[mask],
        difference,
        color="tab:purple",
    )

    ax.axhline(
        0,
        color="black",
        linestyle="--",
    )

    ax.set(
        xlabel="Time (s)",
        ylabel="Euler altitude - ER altitude (m)",
        title="Difference Between Numerical Altitude Predictions",
    )

    finish_plot(
        fig,
        "altitude_method_difference.png",
    )


# ============================================================
# Test 1: Constant-gravity vacuum free fall
# ============================================================

def test_vacuum_free_fall():
    heading("TEST 1: CONSTANT-GRAVITY VACUUM FREE FALL")

    fig, axes = plt.subplots(
        2,
        1,
        figsize=(9, 9),
        sharex=True,
    )

    exact_t = np.linspace(0, 100, 1001)

    axes[0].plot(
        exact_t,
        INITIAL_ALTITUDE
        - 0.5 * SURFACE_GRAVITY * exact_t**2,
        "k-",
        label="Analytical",
    )

    axes[1].plot(
        exact_t,
        SURFACE_GRAVITY * exact_t,
        "k-",
        label="Analytical",
    )

    for method, label, style in zip(
        METHODS,
        LABELS,
        STYLES,
    ):
        t, h, v = simulate_for_fixed_time(
            constant_gravity_vacuum_derivatives,
            method,
            0.1,
            100,
            initial_velocity=0.0,
        )

        exact_h = (
            INITIAL_ALTITUDE
            - 0.5 * SURFACE_GRAVITY * t**2
        )
        exact_v = SURFACE_GRAVITY * t

        eh = np.max(np.abs(h - exact_h))
        ev = np.max(np.abs(v - exact_v))

        print(
            f"{label}: max altitude error={eh:.8e} m; "
            f"velocity error={ev:.8e} m/s"
        )

        axes[0].plot(t, h, style, label=label)
        axes[1].plot(t, v, style, label=label)

    axes[0].set(
        ylabel="Altitude (m)",
        title="Test 1: Vacuum Free Fall",
    )

    axes[1].set(
        xlabel="Time (s)",
        ylabel="Velocity (m/s)",
    )

    finish_plot(
        fig,
        "test_1_vacuum_free_fall.png",
    )


# ============================================================
# Test 2: Preservation of terminal velocity
# ============================================================

def test_constant_terminal_velocity():
    heading("TEST 2: PRESERVATION OF TERMINAL VELOCITY")

    vt = constant_terminal_velocity()

    print(
        f"Theoretical terminal velocity: {vt:.10f} m/s"
    )

    fig, ax = plt.subplots(figsize=(9, 6))

    ax.axhline(
        vt,
        color="black",
        label="Analytical terminal velocity",
    )

    for method, label, style in zip(
        METHODS,
        LABELS,
        STYLES,
    ):
        t, _, v = simulate_for_fixed_time(
            constant_gravity_density_derivatives,
            method,
            0.1,
            60,
            initial_velocity=vt,
        )

        error = np.max(np.abs(v - vt))

        print(
            f"{label}: maximum deviation={error:.8e} m/s; "
            f"pass={error < 1e-10}"
        )

        ax.plot(t, v, style, label=label)

    ax.set(
        xlabel="Time (s)",
        ylabel="Velocity (m/s)",
        title="Test 2: Constant Terminal Velocity",
    )

    finish_plot(
        fig,
        "test_2_constant_terminal_velocity.png",
    )


# ============================================================
# Test 3: Approach to terminal velocity
# ============================================================

def test_approach_to_terminal_velocity():
    heading("TEST 3: APPROACH TO TERMINAL VELOCITY")

    vt = constant_terminal_velocity()
    exact_t = np.linspace(0, 40, 401)

    fig, ax = plt.subplots(figsize=(9, 6))

    ax.plot(
        exact_t,
        vt * np.tanh(SURFACE_GRAVITY * exact_t / vt),
        "k-",
        label="Analytical",
    )

    ax.axhline(
        vt,
        color="red",
        linestyle="-.",
        label="Terminal velocity",
    )

    for method, label, style in zip(
        METHODS,
        LABELS,
        STYLES,
    ):
        t, _, v = simulate_for_fixed_time(
            constant_gravity_density_derivatives,
            method,
            0.1,
            40,
            initial_velocity=0.0,
        )

        exact = (
            vt * np.tanh(SURFACE_GRAVITY * t / vt)
        )

        print(
            f"{label}: max trajectory error="
            f"{np.max(np.abs(v - exact)):.8e} m/s"
        )

        print(
            f"  Final v={v[-1]:.10f}; "
            f"terminal gap={vt-v[-1]:.8e} m/s"
        )

        print(
            f"  Monotonic={np.all(np.diff(v) >= -1e-10)}; "
            f"no overshoot={np.all(v <= vt + 1e-10)}"
        )

        ax.plot(t, v, style, label=label)

    ax.set(
        xlabel="Time (s)",
        ylabel="Velocity (m/s)",
        title="Test 3: Approach to Terminal Velocity",
    )

    finish_plot(
        fig,
        "test_3_approach_to_terminal_velocity.png",
    )


# ============================================================
# Test 4: Realistic Euler convergence
# ============================================================

def test_realistic_convergence():
    heading("TEST 4: REALISTIC EULER CONVERGENCE")

    dts = np.array([1.0, 0.1, 0.01])
    final_v = []

    for dt in dts:
        t, _, v = simulate_euler(dt)
        final_v.append(v[-1])

        print(
            f"dt={dt:.2f} s: "
            f"impact time={t[-1]:.10f} s, "
            f"v={v[-1]:.10f} m/s"
        )

    differences = np.abs(np.diff(final_v))

    print("Successive changes (m/s):", differences)

    print(
        "Changes shrink (evidence of convergence):",
        differences[1] < differences[0],
    )

    fig, ax = plt.subplots(figsize=(9, 6))

    ax.semilogx(dts, final_v, "o-")
    ax.ticklabel_format(axis="y", useOffset=False)

    ax.set(
        xlabel="Time step (s)",
        ylabel="Impact velocity (m/s)",
        title="Test 4: Convergence of Impact Velocity",
    )

    finish_plot(
        fig,
        "test_4_realistic_convergence.png",
    )


# ============================================================
# Test 5: Order of accuracy
# ============================================================

def fit_error_order(dts, errors, reference_scale):
   

    errors = np.asarray(errors)

    floor = (
        100
        * np.finfo(float).eps
        * max(1.0, abs(reference_scale))
    )

    valid = (
        np.isfinite(errors) & (errors > floor)
    )

    if np.count_nonzero(valid) < 2:
        raise ValueError(
            "Too few errors above roundoff "
            "for a meaningful order fit."
        )

    return np.polyfit(
        np.log(dts[valid]),
        np.log(errors[valid]),
        1,
    )


def test_order_of_accuracy():
    heading("TEST 5: VACUUM IMPACT-VELOCITY ERROR")

    dts = np.array(
        [2.0, 1.0, 0.5, 0.25, 0.125, 0.0625]
    )

    exact_v = np.sqrt(
        2 * SURFACE_GRAVITY * INITIAL_ALTITUDE
    )

    print(
        f"Exact impact time="
        f"{exact_v/SURFACE_GRAVITY:.10f} s"
    )
    print(
        f"Exact impact velocity={exact_v:.10f} m/s"
    )

    

    fig, ax = plt.subplots(figsize=(9, 6))

    for method, label, marker in zip(
        METHODS,
        LABELS,
        ("o", "s"),
    ):
        errors = []

        for dt in dts:
            _, _, v = simulate_until_ground(
                constant_gravity_vacuum_derivatives,
                method,
                dt,
                initial_velocity=0.0,
            )

            errors.append(abs(v[-1] - exact_v))

        slope, intercept = fit_error_order(
            dts,
            errors,
            exact_v,
        )

        print(
            f"{label}: errors={np.asarray(errors)}; "
            f"fitted slope={slope:.6f}"
        )

        line, = ax.loglog(
            dts,
            errors,
            marker,
            label=f"{label} errors",
        )

        ax.loglog(
            dts,
            np.exp(intercept) * dts**slope,
            "--",
            color=line.get_color(),
            label=f"{label} fit: {slope:.3f}",
        )

    ax.set(
        xlabel="Time step (s)",
        ylabel="Absolute impact-velocity error (m/s)",
        title=(
            "Test 5: Vacuum Impact Error "
            "(Includes Event Interpolation)"
        ),
    )

    finish_plot(
        fig,
        "test_5_order_of_accuracy.png",
    )

    # Supplemental check of the integrators themselves.
    # Same physical time for every dt; no event interpolation.
    vt = constant_terminal_velocity()
    end_time = 10.0

    exact_v = (
        vt * np.tanh(
            SURFACE_GRAVITY * end_time / vt
        )
    )

    print(
        
    )

    for method, label in zip(METHODS, LABELS):
        errors = []

        for dt in dts[1:]:
            _, _, v = simulate_for_fixed_time(
                constant_gravity_density_derivatives,
                method,
                dt,
                end_time,
                initial_velocity=0.0,
            )

            errors.append(abs(v[-1] - exact_v))

        slope, _ = fit_error_order(
            dts[1:],
            errors,
            exact_v,
        )

        print(
            f"  {label}: fitted slope={slope:.6f}; "
            f"errors={np.asarray(errors)}"
        )


# ============================================================
# Test 6: Energy conservation and dissipation
# ============================================================

def mechanical_energy(altitude, velocity):
   

    h = np.asarray(altitude)
    v = np.asarray(velocity)

    return (
        0.5 * MASS * v**2
        - MASS * SURFACE_GRAVITY * EARTH_RADIUS**2
        / (EARTH_RADIUS + h)
    )


def energy_above_sea_level(altitude, velocity):
   

    h = np.asarray(altitude)
    v = np.asarray(velocity)

    potential = (
        MASS
        * SURFACE_GRAVITY
        * EARTH_RADIUS
        * h
        / (EARTH_RADIUS + h)
    )

    return 0.5 * MASS * v**2 + potential


def test_energy_consistency():
    heading("TEST 6: ENERGY CONSERVATION AND DISSIPATION")

    fig, axes = plt.subplots(
        2,
        1,
        figsize=(9, 9),
    )

    for ax, rhs, title in zip(
        axes,
        (
            variable_gravity_vacuum_derivatives,
            derivatives,
        ),
        ("Vacuum", "With drag"),
    ):
        print(f"\n{title}:")

        for method, label, style in zip(
            METHODS,
            LABELS,
            STYLES,
        ):
            for dt in (0.1, 0.05):
                t, h, v = simulate_until_ground(
                    rhs,
                    method,
                    dt,
                )

                energy = energy_above_sea_level(h, v)
                change = energy - energy[0]

                # Initial mechanical energy relative to sea level.
                scale = max(abs(energy[0]), 1.0)

                increments = np.diff(energy)

                # Roundoff allowance only.
                # Do not conceal discretization errors here.
                tolerance = (
                    100
                    * np.finfo(float).eps
                    * max(np.max(np.abs(energy)), 1.0)
                )

                if increments.size:
                    max_increase = max(
                        0.0,
                        float(np.max(increments)),
                    )
                else:
                    max_increase = 0.0

                print(
                    f"  {label}, dt={dt}: "
                    "max drift/initial energy="
                    f"{np.max(np.abs(change))/scale:.8e}; "
                    f"total change={change[-1]:.8e} J"
                )

                if rhs is derivatives:
                    print(
                        "    Positive increments above roundoff: "
                        f"{np.count_nonzero(increments > tolerance)}; "
                        f"largest increase={max_increase:.8e} J; "
                        f"tol={tolerance:.3e} J"
                    )

                # Plot the standard dt; print both resolutions.
                if dt == 0.1:
                    ax.plot(
                        t,
                        change / scale,
                        style,
                        label=label,
                    )

        ax.set(
            xlabel="Time (s)",
            ylabel=(
                "Energy change / initial "
                "sea-level-referenced energy"
            ),
            title=f"Test 6: {title}",
        )


    
    finish_plot(
        fig,
        "test_6_energy_consistency.png",
    )


# ============================================================
# Program entry point
# ============================================================

def run_all_validation_tests():

    test_vacuum_free_fall()
    test_constant_terminal_velocity()
    test_approach_to_terminal_velocity()
    test_realistic_convergence()
    test_order_of_accuracy()
    test_energy_consistency()


def main():
    validate_parameters()
    run_parts_a_b()
    run_all_validation_tests()


if __name__ == "__main__":
    main()