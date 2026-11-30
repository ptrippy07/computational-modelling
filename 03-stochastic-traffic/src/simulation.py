#!/usr/bin/env python3
"""Computational Modelling, Homework 3: TASEP (all Parts A-D).

Install dependencies: python -m pip install numpy matplotlib numba
Run this file directly, or run it in an IDE. Edit the parameters below.
Numba compiles the self-written simulation loops; mention its use in the report.
Tables print one blocking standard error; plot bands show two standard errors.
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
import platform
import time

import numpy as np

import matplotlib.pyplot as plt
from numba import njit, __version__ as NUMBA_VERSION


# Physical parameters for the optional user-selected simulation.
GEOMETRY = "ring"                 # "ring" or "open"
UPDATE_SCHEME = "random"          # "random" or "parallel" (ring only)
L = 1000
DENSITY = 0.3
ALPHA = 0.2
BETA = 0.8
PARALLEL_P = 0.5

# Numerical controls for that simulation.
EQUILIBRATION_SWEEPS = 65536
MEASUREMENT_SWEEPS = 524288
BLOCK_SWEEPS = 256
BASE_SEED = 20261104

# Select which sections to execute. All assignment sections are enabled.
RUN_SINGLE_SIMULATION = False
RUN_PARTS_A_B = True
RUN_PART_C = True
RUN_PART_D = True
RUN_EQUILIBRATION_CHECKS = True
EQUILIBRATION_CHECK_MEASUREMENTS = 1048576
EQUILIBRATION_CHECK_DISCARD = 65536

SHOW_PLOTS = True                 # False saves figures without opening windows.
SAVE_PLOTS = True
OUTPUT_DIRECTORY = "tasep_results"

# Part B: prescribed sizes and parameter grids.
RING_L = 1000
OPEN_L = 200
DENSITIES = tuple(i / 10 for i in range(1, 10))
BOUNDARY_VALUES = tuple(i / 10 for i in range(1, 10))
PARALLEL_PROBABILITIES = (0.5, 0.75, 1.0)
RING_EQUILIBRATION = 65536
RING_MEASUREMENTS = 524288
DETERMINISTIC_EQUILIBRATION = 16384
DETERMINISTIC_PERIODS = 64
OPEN_EQUILIBRATION = 20000
OPEN_MEASUREMENTS = 131072
# Slow density-interface motion requires longer coexistence runs.
# Each value is (discarded sweeps, measured sweeps).
COEXISTENCE_LENGTHS = {
    0.1: (524288, 8388608),
    0.2: (262144, 4194304),
    0.3: (131072, 1048576),
    0.4: (131072, 1048576),
}
PROFILE_POINTS = ((0.2, 0.8), (0.8, 0.2), (0.8, 0.8), (0.3, 0.3))
SPACE_TIME_DENSITIES = (0.3, 0.7)
SPACE_TIME_STEPS = 400

# Part C: all four tests specified in the assignment.
VALIDATION_EQUILIBRATION = 4096
VALIDATION_MEASUREMENTS = 524288
SMALL_RING_MEASUREMENTS = 262144
SINGLE_SITE_PAIRS = ((0.1, 0.9), (0.2, 0.4), (0.5, 0.5), (0.8, 0.3), (1.0, 1.0))
FINITE_CHAIN_SIZES = (1, 2, 8, 64)
SYMMETRY_PAIRS = ((0.2, 0.8), (0.3, 0.7))

# Part D: transient dynamics, so no equilibration period is discarded.
HYDRO_L = 4000
REALISATIONS = 200                # At least 100 for the assignment.
FAN_TIMES = (200, 400, 800)
SHOCK_TIMES = tuple(range(0, 801, 50))
DENSITY_BIN_WIDTH = 40
SHOCK_LEFT_DENSITY = 0.2
SHOCK_RIGHT_DENSITY = 0.6
SHOCK_WINDOW = (1200, 3000)        # Zero-based, excludes the other ring interface.
SHOCK_FIT_START = 100


# ============================================================
# Parameters, reproducible random numbers and physical model
# ============================================================

def heading(text):
    print("\n" + "=" * 60 + "\n" + text + "\n" + "=" * 60, flush=True)


def validate_parameters():
    for name in ("L", "RING_L", "OPEN_L", "HYDRO_L", "BLOCK_SWEEPS",
                 "REALISATIONS", "DENSITY_BIN_WIDTH", "DETERMINISTIC_PERIODS"):
        value = globals()[name]
        if not isinstance(value, (int, np.integer)) or value < 1:
            raise ValueError(f"{name} must be a positive integer.")
    if GEOMETRY not in ("ring", "open") or UPDATE_SCHEME not in ("random", "parallel"):
        raise ValueError("Select ring/open and random/parallel.")
    if RUN_SINGLE_SIMULATION and GEOMETRY == "open" and UPDATE_SCHEME == "parallel":
        raise ValueError("Parallel updates are defined on the ring only.")
    for x in (DENSITY, ALPHA, BETA, PARALLEL_P, *DENSITIES,
              *BOUNDARY_VALUES, *PARALLEL_PROBABILITIES):
        if not np.isfinite(x) or not 0 <= x <= 1:
            raise ValueError("Probabilities and densities must be finite and in [0,1].")
    lengths = [(EQUILIBRATION_SWEEPS, MEASUREMENT_SWEEPS),
               (RING_EQUILIBRATION, RING_MEASUREMENTS),
               (OPEN_EQUILIBRATION, OPEN_MEASUREMENTS),
               (VALIDATION_EQUILIBRATION, VALIDATION_MEASUREMENTS),
               (VALIDATION_EQUILIBRATION, SMALL_RING_MEASUREMENTS),
               *COEXISTENCE_LENGTHS.values()]
    for burn, measured in lengths:
        if not isinstance(burn, (int, np.integer)) or burn < 0:
            raise ValueError("Discard lengths must be nonnegative integers.")
        if (not isinstance(measured, (int, np.integer)) or
                measured < 32 * BLOCK_SWEEPS or measured % BLOCK_SWEEPS):
            raise ValueError("Measurement lengths need >=32 complete BLOCK_SWEEPS blocks.")
    if DETERMINISTIC_PERIODS < 32:
        raise ValueError("Use at least 32 deterministic periods for blocking.")
    if RUN_PARTS_A_B:
        if len(PARALLEL_PROBABILITIES) != 3 or len(PROFILE_POINTS) != 4 or len(SPACE_TIME_DENSITIES) != 2:
            raise ValueError("The figure layout requires three p values, four profiles and two space-time densities.")
        if len(BOUNDARY_VALUES) < 2 or tuple(sorted(set(BOUNDARY_VALUES))) != BOUNDARY_VALUES:
            raise ValueError("BOUNDARY_VALUES must be sorted and distinct.")
        for a, b in PROFILE_POINTS:
            if a not in BOUNDARY_VALUES or b not in BOUNDARY_VALUES:
                raise ValueError("PROFILE_POINTS must be included in BOUNDARY_VALUES.")
    if RUN_PART_D:
        if REALISATIONS < 100:
            raise ValueError("Part D requires at least 100 independent realisations.")
        if HYDRO_L % 2 or HYDRO_L % DENSITY_BIN_WIDTH:
            raise ValueError("HYDRO_L must be even and divisible by DENSITY_BIN_WIDTH.")
        for times in (FAN_TIMES, SHOCK_TIMES):
            if tuple(sorted(set(times))) != times or any(t < 0 or int(t) != t for t in times):
                raise ValueError("Snapshot times must be sorted distinct nonnegative integers.")
        if not 0 <= SHOCK_LEFT_DENSITY < SHOCK_RIGHT_DENSITY <= 1:
            raise ValueError("The shock requires 0 <= rho_left < rho_right <= 1.")
        if not 0 <= SHOCK_WINDOW[0] < HYDRO_L // 2 < SHOCK_WINDOW[1] <= HYDRO_L:
            raise ValueError("SHOCK_WINDOW must contain the initial density jump.")
        if sum(t >= SHOCK_FIT_START for t in SHOCK_TIMES) < 2:
            raise ValueError("Need at least two shock times in the fitting interval.")


def named_seed(label, master=BASE_SEED):
    """Stable across processes/Python versions; does not use Python's hash()."""
    digest = hashlib.sha256(f"{master}:{label}".encode()).digest()
    return int.from_bytes(digest[:4], "little")



# ============================================================
# Numba-compiled update routines
# ============================================================

@njit(cache=True)
def random_sweep(state, is_open, alpha, beta, counts):
    """Random bonds WITH replacement; changes take effect immediately."""
    length = len(state)
    bonds = length + int(is_open)
    successes = 0
    for _ in range(bonds):
        bond = np.random.randint(bonds)
        if is_open and bond == 0:
            if state[0] == 0 and np.random.random() < alpha:
                state[0] = 1
                counts[0] += 1
                successes += 1
        elif is_open and bond == length:
            if state[-1] == 1 and np.random.random() < beta:
                state[-1] = 0
                counts[length] += 1
                successes += 1
        else:
            left = bond - 1 if is_open else bond
            right = (left + 1) % length
            if state[left] == 1 and state[right] == 0:
                state[left] = 0
                state[right] = 1
                counts[bond] += 1
                successes += 1
    return successes


@njit(cache=True)
def parallel_sweep(state, probability, counts, moves):
    """Eligibility is determined entirely from the OLD state."""
    length = len(state)
    successes = 0
    for site in range(length):
        right = (site + 1) % length
        moves[site] = 0
        if state[site] == 1 and state[right] == 0:
            if probability == 1.0 or np.random.random() < probability:
                moves[site] = 1
                counts[site] += 1
                successes += 1
    for site in range(length):
        state[site] += moves[(site - 1) % length] - moves[site]
    return successes


@njit(cache=True)
def measure_kernel(initial, is_open, parallel, alpha, beta, probability,
                   equil, samples, block, seed):
    np.random.seed(seed)
    state = initial.copy()
    length = len(state)
    bonds = length + int(is_open)
    counts = np.zeros(bonds, dtype=np.int64)
    moves = np.zeros(length, dtype=np.int64)
    start = length // 4
    stop = length - length // 4
    width = stop - start
    stride = 256
    burn = np.zeros(((equil + stride - 1) // stride, 3))
    burn_events = 0
    burn_steps = 0
    burn_row = 0
    for sweep in range(equil):
        if parallel:
            hops = parallel_sweep(state, probability, counts, moves)
        else:
            hops = random_sweep(state, is_open, alpha, beta, counts)
        burn_events += hops
        burn_steps += 1
        if (sweep + 1) % stride == 0 or sweep + 1 == equil:
            bulk = 0.0
            for i in range(start, stop):
                bulk += state[i]
            burn[burn_row, 0] = sweep + 1
            burn[burn_row, 1] = burn_events / (bonds * burn_steps)
            burn[burn_row, 2] = bulk / width
            burn_row += 1
            burn_events = 0
            burn_steps = 0
    counts[:] = 0
    n_start = state.sum()
    n_blocks = samples // block
    j_blocks = np.zeros(n_blocks)
    bulk_blocks = np.zeros(n_blocks)
    profile_blocks = np.zeros((n_blocks, length))
    sum_j2 = 0.0
    sum_bulk2 = 0.0
    for sweep in range(samples):
        if parallel:
            hops = parallel_sweep(state, probability, counts, moves)
        else:
            hops = random_sweep(state, is_open, alpha, beta, counts)
        b = sweep // block
        j = hops / bonds
        bulk = 0.0
        for site in range(length):
            profile_blocks[b, site] += state[site] / block
            if start <= site < stop:
                bulk += state[site]
        bulk /= width
        j_blocks[b] += j / block
        bulk_blocks[b] += bulk / block
        sum_j2 += j * j
        sum_bulk2 += bulk * bulk
    return (j_blocks, bulk_blocks, profile_blocks, counts, state,
            n_start, sum_j2, sum_bulk2, burn)



# ============================================================
# Statistical errors and measured observables
# ============================================================

def blocking(j_blocks, bulk_blocks, profile_blocks, block):
    """Double adjacent blocks, retaining >=32 blocks at every reported level.

    SE = std(block means, ddof=1)/sqrt(number of blocks). We take the largest
    estimated SE over available levels, rather than choosing a noisy downward
    fluctuation at the coarsest level. This is a conservative diagnostic, not
    a mathematical guarantee of independence. Inspect the reported curves.
    """
    j, d, p = j_blocks.copy(), bulk_blocks.copy(), profile_blocks.copy()
    best_j = best_d = 0.0
    best_p = np.zeros(p.shape[1])
    curve = []
    while len(j) >= 32:
        n = len(j)
        sj = float(np.std(j, ddof=1) / np.sqrt(n))
        sd = float(np.std(d, ddof=1) / np.sqrt(n))
        sp = np.std(p, axis=0, ddof=1) / np.sqrt(n)
        best_j, best_d = max(best_j, sj), max(best_d, sd)
        best_p = np.maximum(best_p, sp)
        curve.append(dict(block_sweeps=block, blocks=n, se_J=sj, se_bulk=sd))
        even = 2 * (n // 2)
        j = j[:even].reshape(-1, 2).mean(axis=1)
        d = d[:even].reshape(-1, 2).mean(axis=1)
        p = p[:even].reshape(-1, 2, p.shape[1]).mean(axis=1)
        block *= 2
    if not curve:
        raise ValueError("Need at least 32 measurement blocks for error estimates.")
    return best_j, best_d, best_p, curve


def coexistence_lengths(alpha):
    """Longer sampling for the slowest freely wandering interfaces."""
    return COEXISTENCE_LENGTHS.get(round(alpha, 10), (131072, 1048576))


def simulate(*, geometry="ring", scheme="random", L=1000, rho=0.3,
             alpha=0.2, beta=0.8, p=0.5, equil=16384, sweeps=65536,
             block=None, seed=None, initial="random"):
    """Return measured means, blocking errors, profiles, and conservation checks."""
    block = BLOCK_SWEEPS if block is None else block
    seed = BASE_SEED if seed is None else seed
    for name, value in (("L", L), ("equil", equil), ("sweeps", sweeps), ("block", block)):
        if not isinstance(value, (int, np.integer)):
            raise ValueError(f"{name} must be an integer.")
    if geometry not in ("ring", "open") or scheme not in ("random", "parallel"):
        raise ValueError("Unknown geometry or update scheme.")
    if geometry == "open" and scheme == "parallel":
        raise ValueError("The assignment defines parallel updates only on the ring.")
    if L < 1 or any(not 0 <= x <= 1 for x in (rho, alpha, beta, p)):
        raise ValueError("L must be positive and probabilities/density lie in [0,1].")
    if equil < 0 or sweeps < 32 * block or block < 1 or sweeps % block:
        raise ValueError("Use nonnegative equilibration and >=32 complete blocks.")
    if geometry == "open" and alpha + beta == 0:
        raise ValueError("alpha=beta=0 has no unique stationary open-chain state.")
    rng = np.random.default_rng(seed)
    if isinstance(initial, str):
        state = np.zeros(L, dtype=np.int64)
        if initial == "full":
            state[:] = 1
        elif initial in ("random", "compact"):
            if geometry == "ring":
                number = int(round(rho * L))
            else:
                if alpha < min(beta, 0.5):
                    guess = alpha
                elif beta < min(alpha, 0.5):
                    guess = 1 - beta
                else:
                    guess = 0.5
                number = int(round(guess * L))
            state[:number] = 1
            if initial == "random":
                rng.shuffle(state)
        elif initial != "empty":
            raise ValueError("initial must be random, compact, empty, full, or an array.")
    else:
        state = np.asarray(initial, dtype=np.int64).copy()
        if state.shape != (L,) or not np.all((state == 0) | (state == 1)):
            raise ValueError("Invalid initial occupation array.")
    data = measure_kernel(state, geometry == "open", scheme == "parallel",
                          alpha, beta, p, equil, sweeps, block,
                          named_seed("updates", seed))
    jb, db, pb, counts, final, n_start, j2, d2, burn = data
    sj, sd, sp, curve = blocking(jb, db, pb, block)
    J, bulk = float(jb.mean()), float(db.mean())
    mass_difference = int(final.sum() - n_start)
    net_entry = int(counts[0] - counts[-1]) if geometry == "open" else 0
    assert mass_difference == net_entry, "Particle conservation failed."
    assert np.all((final == 0) | (final == 1)), "Exclusion failed."
    # Bond-to-bond count differences are bounded by the particles stored between
    # the bonds. This is a deterministic continuity check, not a fit to theory.
    continuity_bound = int(counts.max() - counts.min())
    assert continuity_bound <= L, "Bond-count continuity failed."
    return dict(geometry=geometry, scheme=scheme, L=L, N=int(state.sum()),
                rho=float(state.mean()), alpha=alpha, beta=beta, p=p,
                equil=equil, sweeps=sweeps, base_block=block, seed=int(seed),
                J=J, se_J=sj, bulk=bulk, se_bulk=sd,
                profile=pb.mean(axis=0).tolist(), profile_se=sp.tolist(),
                blocking=curve, block_J=jb.tolist(), block_bulk=db.tolist(),
                iid_se_J=float(np.sqrt(max(0, j2 / sweeps - J * J) / (sweeps - 1))),
                iid_se_bulk=float(np.sqrt(max(0, d2 / sweeps - bulk * bulk) / (sweeps - 1))),
                bond_current=(counts / sweeps).tolist(), burn_trace=burn.tolist(),
                conservation_error=mass_difference - net_entry,
                max_bond_count_difference=continuity_bound)


def exact_ring(rho, scheme="random", p=1.0, L=None):
    if scheme == "random":
        return rho * (1 - rho) * (L / (L - 1) if L and L > 1 else 1)
    return 0.5 * (1 - np.sqrt(1 - 4 * p * rho * (1 - rho)))


def exact_open(alpha, beta):
    """Thermodynamic limits. Density 1/2 on coexistence is a spatial mean."""
    if alpha == beta and alpha < 0.5:
        return alpha * (1 - alpha), 0.5, "coexistence"
    if alpha < min(beta, 0.5):
        return alpha * (1 - alpha), alpha, "LD"
    if beta < min(alpha, 0.5):
        return beta * (1 - beta), 1 - beta, "HD"
    return 0.25, 0.5, "MC"


def z_score(value, expected, error):
    if error == 0:
        return 0.0 if abs(value - expected) < 1e-12 else None
    return (value - expected) / error


def log(message):
    print(message, flush=True)


# ============================================================
# Parts A and B: stationary simulations and parameter sweeps
# ============================================================

def run_parts_a_b():
    heading("Parts A/B: ring currents and open-chain phase diagram")
    ring, open_chain = [], []
    schemes = [("random", 1.0)] + [("parallel", p) for p in PARALLEL_PROBABILITIES]
    for scheme, p in schemes:
        for index, rho in enumerate(DENSITIES, 1):
            deterministic = scheme == "parallel" and p == 1
            r = simulate(L=RING_L, rho=rho, scheme=scheme, p=p,
                         equil=DETERMINISTIC_EQUILIBRATION if deterministic else RING_EQUILIBRATION,
                         sweeps=DETERMINISTIC_PERIODS * RING_L if deterministic else RING_MEASUREMENTS,
                         block=RING_L if deterministic else BLOCK_SWEEPS,
                         seed=named_seed(f"B:ring:{scheme}:{p}:{index}"))
            r["theory"] = float(exact_ring(r["rho"], scheme, p))
            r["finite_theory"] = float(exact_ring(r["rho"], scheme, p, RING_L)) if scheme == "random" else None
            ring.append(r)
            print(f"Ring: {scheme:8s}, p={p:.2f}, rho={r['rho']:.3f}; "
                  f"J={r['J']:.7f} +/- {r['se_J']:.7f}; limit={r['theory']:.7f}", flush=True)
    for ai, a in enumerate(BOUNDARY_VALUES, 1):
        for bi, b in enumerate(BOUNDARY_VALUES, 1):
            coexist = a == b and a < 0.5
            burn, measured = coexistence_lengths(a) if coexist else (OPEN_EQUILIBRATION, OPEN_MEASUREMENTS)
            r = simulate(geometry="open", L=OPEN_L, alpha=a, beta=b,
                         equil=burn, sweeps=measured,
                         seed=named_seed(f"B:open:{ai}:{bi}"))
            r["theory_J"], r["theory_bulk"], r["phase"] = exact_open(a, b)
            open_chain.append(r)
            print(f"Open: alpha={a:.2f}, beta={b:.2f}; "
                  f"J={r['J']:.6f} +/- {r['se_J']:.6f}; "
                  f"bulk={r['bulk']:.5f} +/- {r['se_bulk']:.5f}; {r['phase']}", flush=True)
    return dict(ring=ring, open=open_chain)


@njit(cache=True)
def snapshots_kernel(initial, times, seed, parallel=False, p=0.5):
    np.random.seed(seed)
    state = initial.copy()
    length = len(state)
    counts = np.zeros(length, dtype=np.int64)
    moves = np.zeros(length, dtype=np.int64)
    snapshots = np.zeros((len(times), length), dtype=np.uint8)
    previous = 0
    for k in range(len(times)):
        for _ in range(times[k] - previous):
            if parallel:
                parallel_sweep(state, p, counts, moves)
            else:
                random_sweep(state, False, 0.0, 0.0, counts)
        snapshots[k] = state
        previous = times[k]
    return snapshots


def space_time():
    output = {}
    for rho in SPACE_TIME_DENSITIES:
        rng = np.random.default_rng(named_seed(f"space-time:{rho}"))
        state = np.zeros(RING_L, dtype=np.int64)
        state[:int(round(RING_L * rho))] = 1
        rng.shuffle(state)
        state = snapshots_kernel(state, np.array([RING_EQUILIBRATION]),
                                 named_seed(f"space-burn:{rho}"), True, 0.5)[0].astype(np.int64)
        data = snapshots_kernel(state, np.arange(SPACE_TIME_STEPS + 1),
                                named_seed(f"space-data:{rho}"), True, 0.5)
        output[str(rho)] = data.tolist()
    return output



# ============================================================
# Part C: code validation
# ============================================================

def exhaustive_rule184():
    """Independent NumPy update; exhaust all 1024 ten-site configurations."""
    summaries = []
    for N in range(11):
        transients, errors = [], []
        for mask in range(1 << 10):
            state = np.array([(mask >> i) & 1 for i in range(10)], dtype=np.int64)
            if state.sum() != N:
                continue
            target = min(N, 10 - N)
            first = -1
            for t in range(31):
                move = (state == 1) & (np.roll(state, -1) == 0)
                if move.sum() == target and first < 0:
                    first = t
                if first >= 0:
                    errors.append(abs(int(move.sum()) - target))
                # This vectorized implementation is intentionally separate
                # from the measured parallel_sweep loop.
                expected = state - move.astype(int) + np.roll(move.astype(int), 1)
                observed = state.copy()
                parallel_sweep(observed, 1.0, np.zeros(10, dtype=np.int64),
                               np.zeros(10, dtype=np.int64))
                assert np.array_equal(expected, observed)
                assert expected.sum() == N
                state = expected
            assert first >= 0, "Rule 184 did not relax within 30 steps."
            transients.append(first)
        summaries.append(dict(N=N, rho=N / 10, current=min(N, 10 - N) / 10,
                              configurations=len(transients),
                              transient_mean=float(np.mean(transients)),
                              transient_max=max(transients),
                              max_current_error=max(errors) / 10))
    return summaries


def symmetry_pair(first, second):
    d = np.array(first["profile"]) + np.array(second["profile"])[::-1] - 1
    se = np.hypot(first["profile_se"], np.array(second["profile_se"])[::-1])
    valid = se > 0
    sj = math.hypot(first["se_J"], second["se_J"])
    return dict(alpha=first["alpha"], beta=first["beta"],
                J_first=first["J"], J_second=second["J"],
                difference_J=first["J"] - second["J"], se_difference_J=sj,
                z_J=z_score(first["J"], second["J"], sj),
                profile_difference=d.tolist(), profile_se=se.tolist(),
                profile_rms=float(np.sqrt(np.mean(d * d))),
                profile_max_abs=float(np.max(np.abs(d))),
                profile_max_z=float(np.max(np.abs(d[valid] / se[valid]))))


def run_all_validation_tests(results=None):
    heading("Part C: all four validation tests")
    single, finite, rings = [], [], []
    for a, b in SINGLE_SITE_PAIRS:
        r = simulate(geometry="open", L=1, alpha=a, beta=b,
                     equil=VALIDATION_EQUILIBRATION, sweeps=VALIDATION_MEASUREMENTS,
                     seed=named_seed(f"C:single:{a}:{b}"))
        r["exact_J"], r["exact_rho"] = a * b / (a + b), a / (a + b)
        r["z_J"] = z_score(r["J"], r["exact_J"], r["se_J"])
        r["z_rho"] = z_score(r["bulk"], r["exact_rho"], r["se_bulk"])
        single.append(r)
    log("Part C1: single-site tests complete")
    for L in FINITE_CHAIN_SIZES:
        r = simulate(geometry="open", L=L, alpha=1.0, beta=1.0,
                     equil=OPEN_EQUILIBRATION, sweeps=VALIDATION_MEASUREMENTS,
                     seed=named_seed(f"C:finite:{L}"))
        r["exact_J"] = (L + 2) / (2 * (2 * L + 1))
        r["z_J"] = z_score(r["J"], r["exact_J"], r["se_J"])
        finite.append(r)
    log("Part C2: finite-size current tests complete")
    for N in range(11):
        r = simulate(L=10, rho=N / 10, equil=VALIDATION_EQUILIBRATION,
                     sweeps=SMALL_RING_MEASUREMENTS, seed=named_seed(f"C:ring:{N}"))
        r["exact_J"] = N * (10 - N) / 90
        r["z_J"] = z_score(r["J"], r["exact_J"], r["se_J"])
        rings.append(r)
    rule184 = exhaustive_rule184()
    log("Part C3: all N on L=10 and exhaustive deterministic tests complete")
    symmetry, symmetry_runs = [], []
    for a, b in SYMMETRY_PAIRS:
        runs = []
        for x, y in [(a, b), (b, a)]:
            matches = [] if results is None else [r for r in results["open"]
                                                 if r["alpha"] == x and r["beta"] == y]
            if matches:
                r = matches[0]
            else:
                r = simulate(geometry="open", L=OPEN_L, alpha=x, beta=y,
                             equil=OPEN_EQUILIBRATION, sweeps=OPEN_MEASUREMENTS,
                             seed=named_seed(f"B:open:{round(x*10)}:{round(y*10)}"))
            runs.append(r)
        symmetry.append(symmetry_pair(*runs))
        symmetry_runs.extend(runs)
    log("Part C4: particle-hole symmetry tests complete")
    return dict(single=single, finite=finite, small_rings=rings,
                rule184=rule184, symmetry=symmetry, symmetry_runs=symmetry_runs)


def run_equilibration_checks():
    heading("Equilibration: compare independently prepared initial states")
    diagnostics = []
    settings = [dict(geometry="ring", scheme="parallel", L=RING_L, rho=0.5,
                     p=0.5, equil=EQUILIBRATION_CHECK_DISCARD,
                     sweeps=EQUILIBRATION_CHECK_MEASUREMENTS),
                dict(geometry="open", L=OPEN_L, alpha=0.2, beta=0.8,
                     equil=OPEN_EQUILIBRATION, sweeps=OPEN_MEASUREMENTS),
                dict(geometry="open", L=OPEN_L, alpha=0.8, beta=0.8,
                     equil=OPEN_EQUILIBRATION, sweeps=OPEN_MEASUREMENTS),
                dict(geometry="open", L=OPEN_L, alpha=0.3, beta=0.3,
                     equil=coexistence_lengths(0.3)[0], sweeps=coexistence_lengths(0.3)[1])]
    for k, cfg in enumerate(settings):
        starts = ("random", "compact") if cfg["geometry"] == "ring" else ("empty", "full")
        runs = [simulate(**cfg, initial=start,
                         seed=named_seed(f"equil:{k}:{start}")) for start in starts]
        diagnostics.append(dict(settings=cfg, starts=list(starts), runs=runs,
            z_current=z_score(runs[0]["J"], runs[1]["J"],
                              math.hypot(runs[0]["se_J"], runs[1]["se_J"])),
            z_bulk=z_score(runs[0]["bulk"], runs[1]["bulk"],
                           math.hypot(runs[0]["se_bulk"], runs[1]["se_bulk"]))))
        log(f"Equilibration check {k+1}/4 complete")
    return diagnostics



# ============================================================
# Part D: hydrodynamic analysis
# ============================================================

def shock_position(state, left=1200, right=3000, rho_left=0.2, rho_right=0.6):
    """Least-squares two-plateau change point in a fixed local window.

    Moving the candidate cut past n_i changes SSE by
    (n_i-rho_left)^2 - (n_i-rho_right)^2. A prefix sum therefore evaluates
    EVERY possible jump position without differentiating noisy occupations.
    The window excludes the separate periodic-boundary rarefaction.
    """
    n = np.asarray(state[left:right], dtype=float)
    increments = (n - rho_left) ** 2 - (n - rho_right) ** 2
    costs = np.concatenate(([0.0], np.cumsum(increments)))
    # A flat minimum spans a microscopic ambiguity; take its middle.
    candidates = np.flatnonzero(np.isclose(costs, costs.min(), atol=1e-10, rtol=0))
    return left + float(candidates.mean())


def run_part_d():
    heading("Part D: rarefaction fan and shock motion")
    realisations = REALISATIONS
    L = HYDRO_L
    times_fan = np.array(FAN_TIMES)
    times_shock = np.array(SHOCK_TIMES)
    filled = np.zeros(L, dtype=np.int64)
    filled[:L // 2] = 1
    bin_width = DENSITY_BIN_WIDTH
    binned_fan = np.zeros((realisations, len(times_fan), L // bin_width))
    sums = np.zeros((len(times_fan), L))
    shock_positions = np.zeros((realisations, len(times_shock)))
    shock_sums = np.zeros((len(times_shock), L))
    for rep in range(realisations):
        fan = snapshots_kernel(filled, times_fan, named_seed(f"D:fan:{rep}"))
        sums += fan
        binned_fan[rep] = fan.reshape(len(times_fan), -1, bin_width).mean(axis=2)
        rng = np.random.default_rng(named_seed(f"D:shock:init:{rep}"))
        state = np.zeros(L, dtype=np.int64)
        # Fix particle numbers in each half, but randomise their positions.
        half = L // 2
        state[:int(round(SHOCK_LEFT_DENSITY * half))] = 1
        state[half:half + int(round(SHOCK_RIGHT_DENSITY * half))] = 1
        rng.shuffle(state[:half])
        rng.shuffle(state[half:])
        shock = snapshots_kernel(state, times_shock, named_seed(f"D:shock:{rep}"))
        shock_sums += shock
        for k in range(len(times_shock)):
            shock_positions[rep, k] = shock_position(shock[k], *SHOCK_WINDOW, SHOCK_LEFT_DENSITY, SHOCK_RIGHT_DENSITY) - L / 2
        if (rep + 1) % 25 == 0:
            log(f"Part D: {rep+1}/{realisations} independent realisations complete")
    fit = times_shock >= SHOCK_FIT_START
    t = times_shock[fit].astype(float)
    centred = t - t.mean()
    slopes = (shock_positions[:, fit] @ centred) / np.sum(centred * centred)
    v = float(slopes.mean())
    se_v = float(slopes.std(ddof=1) / np.sqrt(realisations))
    rms_fan = []
    x_bins = np.arange(bin_width / 2, L, bin_width) - L / 2
    mean_bins = binned_fan.mean(axis=0)
    for k, t in enumerate(times_fan):
        interior = np.abs(x_bins) < 0.8 * t
        exact = 0.5 * (1 - x_bins[interior] / t)
        rms_fan.append(float(np.sqrt(np.mean((mean_bins[k, interior] - exact) ** 2))))
    return dict(L=L, realisations=realisations, fan_times=times_fan.tolist(),
                fan_profile=(sums / realisations).tolist(), bin_width=bin_width,
                fan_bin_x=x_bins.tolist(), fan_bin_mean=mean_bins.tolist(),
                fan_bin_se=(binned_fan.std(axis=0, ddof=1) / np.sqrt(realisations)).tolist(),
                fan_interior_rms=rms_fan, shock_times=times_shock.tolist(),
                shock_profiles=(shock_sums / realisations).tolist(),
                shock_positions=shock_positions.tolist(),
                shock_mean=shock_positions.mean(axis=0).tolist(),
                shock_se=(shock_positions.std(axis=0, ddof=1) / np.sqrt(realisations)).tolist(),
                shock_velocity=v, shock_velocity_se=se_v, shock_exact_velocity=1 - SHOCK_LEFT_DENSITY - SHOCK_RIGHT_DENSITY,
                shock_velocity_z=z_score(v, 1 - SHOCK_LEFT_DENSITY - SHOCK_RIGHT_DENSITY, se_v), fit_start=SHOCK_FIT_START)



# ============================================================
# Figures for Parts B, C and D
# ============================================================

def make_plots(data, out):
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False,
                         "axes.spines.right": False, "savefig.dpi": 180})
    fig_dir = Path(out) / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    def save(fig, name):
        finish_plot(fig, fig_dir / name)

    if "results" in data:
        results = data["results"]
        grid = np.linspace(0, 1, 501)
        fig, axes = plt.subplots(2, 2, figsize=(10, 6), sharex=True)
        for ax, (scheme, p) in zip(axes.flat, [("random", 1)] + [("parallel", p) for p in PARALLEL_PROBABILITIES]):
            r = [x for x in results["ring"] if x["scheme"] == scheme and x["p"] == p]
            ax.plot(grid, exact_ring(grid, scheme, p), color="black", label="Exact, infinite L")
            if scheme == "parallel":
                ax.plot(grid, p * grid * (1-grid), "--", color="tab:red", label="Mean field")
            ax.errorbar([x["rho"] for x in r], [x["J"] for x in r],
                        yerr=[2*x["se_J"] for x in r], fmt="o", ms=4,
                        capsize=3, label="Simulation, +/- 2 SE")
            ax.set(xlabel=r"Density $\rho$", ylabel="Current J",
                   title="Random sequential" if scheme == "random" else f"Parallel, p={p}")
            ax.legend(fontsize=8)
        fig.tight_layout()
        save(fig, "ring_currents")

        fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
        for ax, key, title, vmin, vmax in [(axes[0], "J", "Current J", 0, .27),
                                          (axes[1], "bulk", "Bulk density", 0, 1)]:
            values = np.array(sorted({r["alpha"] for r in results["open"]}))
            matrix = np.zeros((len(values), len(values)))
            for r in results["open"]:
                row = int(np.argmin(abs(values - r["beta"])))
                column = int(np.argmin(abs(values - r["alpha"])))
                matrix[row, column] = r[key]
            image = ax.pcolormesh(values, values, matrix, shading="nearest",
                                  vmin=vmin, vmax=vmax, cmap="viridis")
            ax.set_aspect("equal")
            ax.plot([.05,.5], [.05,.5], "w--", lw=1.8)
            ax.plot([.5,.5], [.5,.95], "w--", lw=1.8)
            ax.plot([.5,.95], [.5,.5], "w--", lw=1.8)
            for x,y,label in [(.22,.72,"LD"),(.72,.22,"HD"),(.73,.75,"MC")]:
                ax.text(x,y,label,color="white",ha="center",weight="bold")
            ax.set(xlabel=r"Entry $\alpha$", ylabel=r"Exit $\beta$", title=title)
            fig.colorbar(image, ax=ax, shrink=.82)
        fig.tight_layout()
        save(fig, "open_phase_maps")

        fig, axes = plt.subplots(2, 2, figsize=(10, 6.5), sharex=True, sharey=True)
        for ax, pair in zip(axes.flat, PROFILE_POINTS):
            r = next(x for x in results["open"] if (x["alpha"],x["beta"]) == pair)
            x, y, se = np.arange(1,r["L"]+1), np.array(r["profile"]), np.array(r["profile_se"])
            ax.plot(x,y,color="tab:blue",lw=1)
            ax.fill_between(x,y-2*se,y+2*se,color="tab:blue",alpha=.2,label="+/- 2 SE")
            if pair[0] == pair[1] and pair[0] < .5:
                ax.plot(x,pair[0]+(1-2*pair[0])*(x-.5)/r["L"],"k--",label="Uniform-wall approximation")
            else:
                ax.axhline(r["theory_bulk"],color="black",ls="--",label="Bulk thermodynamic limit")
            ax.set(title=f"{r['phase']}: alpha={pair[0]}, beta={pair[1]}",
                   xlabel="Site i",ylabel="Mean occupation",ylim=(0,1))
            ax.legend(fontsize=8,loc="best")
        fig.tight_layout()
        save(fig, "open_profiles")

    if "space_time" in data:
        fig, axes = plt.subplots(2,1,figsize=(10,5.5),sharex=True)
        for ax,rho in zip(axes,map(str,SPACE_TIME_DENSITIES)):
            ax.imshow(data["space_time"][rho],aspect="auto",origin="lower",
                      cmap="binary",interpolation="nearest",extent=(.5,RING_L+.5,-.5,SPACE_TIME_STEPS+.5))
            ax.set(ylabel="Parallel step",title=f"p=0.5, density={rho}")
        axes[-1].set_xlabel("Site i (black = occupied)")
        fig.tight_layout()
        save(fig,"space_time")

    if "validation" in data:
        tests=data["validation"]
        fig,axes=plt.subplots(1,2,figsize=(10,3.7))
        r=tests["small_rings"]
        axes[0].plot([x["rho"] for x in r],[x["exact_J"] for x in r],"k-",label="Finite L=10 exact")
        axes[0].errorbar([x["rho"] for x in r],[x["J"] for x in r],
                         yerr=[2*x["se_J"] for x in r],fmt="o",capsize=3,label="Simulation +/- 2 SE")
        axes[0].plot(np.linspace(0,1,101),np.linspace(0,1,101)*(1-np.linspace(0,1,101)),"--",label="Infinite L")
        axes[0].set(xlabel="Density",ylabel="Current J",title="Small random-sequential rings")
        axes[0].legend(fontsize=8)
        r=tests["finite"]
        sizes=np.arange(1,257)
        axes[1].plot(sizes,(sizes+2)/(2*(2*sizes+1)),"k-",label="Exact finite-size current")
        axes[1].errorbar([x["L"] for x in r],[x["J"] for x in r],
                        yerr=[2*x["se_J"] for x in r],fmt="o",capsize=3,label="Simulation +/- 2 SE")
        axes[1].axhline(.25,color="tab:red",ls="--",label="Infinite-L limit: 1/4")
        axes[1].set(xlabel="L",ylabel="Current J",xscale="log",title="Open chain, alpha=beta=1")
        axes[1].legend(fontsize=8)
        fig.tight_layout()
        save(fig,"finite_size_tests")

        fig,axes=plt.subplots(1,2,figsize=(10,3.8),sharey=True)
        for ax,s in zip(axes,tests["symmetry"]):
            x=np.arange(1,len(s["profile_difference"])+1); d=np.array(s["profile_difference"]); se=np.array(s["profile_se"])
            ax.plot(x,d,lw=1)
            ax.fill_between(x,-2*se,2*se,color="gray",alpha=.25,label="Zero +/- 2 combined SE")
            ax.axhline(0,color="black",ls="--")
            ax.set(xlabel="Site i",ylabel="Particle-hole profile difference",
                   title=f"(alpha,beta)=({s['alpha']},{s['beta']}) and swapped")
            ax.legend(fontsize=8)
        fig.tight_layout()
        save(fig,"symmetry_test")

    if "equilibration" in data:
        checks=data["equilibration"]
        fig,axes=plt.subplots(2,2,figsize=(10,6.3))
        for ax,check in zip(axes.flat,checks):
            for start,r in zip(check["starts"],check["runs"]):
                burn=np.array(r["burn_trace"])
                ax.plot(burn[:,0],burn[:,2],label=start,alpha=.8,lw=.8)
            cfg=check["settings"]
            title=("Ring, p=0.5, rho=0.5" if cfg["geometry"] == "ring" else
                   f"Open, alpha={cfg['alpha']}, beta={cfg['beta']}")
            ax.set(xlabel="Equilibration sweeps",ylabel="Central-half density",title=title)
            ax.legend(fontsize=8)
        fig.tight_layout()
        save(fig,"equilibration")
        fig,axes=plt.subplots(1,2,figsize=(10,3.8))
        blocking_runs=[check["runs"][0] for check in checks[1:]]
        if "results" in data:
            slow = next((r for r in data["results"]["open"] if r["alpha"]==.1 and r["beta"]==.1), None)
            if slow is not None:
                blocking_runs.append(slow)
        for r in blocking_runs:
            label=f"alpha={r['alpha']}, beta={r['beta']}"
            for ax,key in zip(axes,("se_J","se_bulk")):
                ax.plot([x["block_sweeps"] for x in r["blocking"]],
                        [x[key] for x in r["blocking"]],"o-",ms=3,label=label)
                ax.set(xscale="log",yscale="log",xlabel="Sweeps per block",
                       ylabel="Estimated standard error",title="Current" if key=="se_J" else "Bulk density")
                ax.legend(fontsize=8)
        fig.tight_layout()
        save(fig,"blocking")

    if "physics" in data:
        d=data["physics"]
        fig,axes=plt.subplots(1,2,figsize=(10,4))
        x=np.array(d["fan_bin_x"])
        for k,t in enumerate(d["fan_times"]):
            region=np.abs(x/t)<=1.35
            mean=np.array(d["fan_bin_mean"][k]); se=np.array(d["fan_bin_se"][k])
            axes[0].errorbar(x[region]/t,mean[region],yerr=2*se[region],fmt="o-",ms=3,lw=.8,label=f"t={t}")
        z=np.linspace(-1.4,1.4,301)
        axes[0].plot(z,np.clip((1-z)/2,0,1),"k--",label="Burgers profile")
        axes[0].set(xlabel="x/t from initial front",ylabel="Mean density",title="Rarefaction fan",ylim=(-.03,1.03))
        axes[0].legend(fontsize=8)
        t=np.array(d["shock_times"]); y=np.array(d["shock_mean"])
        axes[1].errorbar(t,y,yerr=2*np.array(d["shock_se"]),fmt="o",ms=3,capsize=2,label="Mean position +/- 2 SE")
        axes[1].plot(t,d["shock_exact_velocity"]*t,"k--",label=f"Predicted v={d['shock_exact_velocity']:.3f}")
        intercept=np.mean(y[t>=d["fit_start"]]-d["shock_velocity"]*t[t>=d["fit_start"]])
        axes[1].plot(t,intercept+d["shock_velocity"]*t,color="tab:red",lw=1,label=f"Fit: v={d['shock_velocity']:.4f}")
        axes[1].set(xlabel="Sweeps t",ylabel="Jump position relative to initial front",title="Shock motion")
        axes[1].legend(fontsize=8)
        fig.tight_layout()
        save(fig,"hydrodynamics")
        fig,ax=plt.subplots(figsize=(8,3.5))
        w=d["bin_width"]
        sites=np.arange(w/2,d["L"],w)-d["L"]/2
        for k in sorted(set((0,len(d["shock_times"])//2,len(d["shock_times"])-1))):
            profile=np.array(d["shock_profiles"][k]).reshape(-1,w).mean(axis=1)
            region=(sites>-650)&(sites<850)
            ax.plot(sites[region],profile[region],label=f"t={d['shock_times'][k]}")
        ax.set(xlabel="Position from initial jump",ylabel="Mean density",title="Right-moving shock (ensemble density profiles)")
        ax.legend()
        fig.tight_layout()
        save(fig,"shock_profiles")
    log(f"Figures written to {fig_dir}")


# ============================================================
# Plotting, terminal diagnostics and program entry point
# ============================================================

def finish_plot(fig, filename):
    """Save both PNG and vector PDF, then optionally display the figure."""
    fig.tight_layout()
    try:
        if SAVE_PLOTS:
            fig.savefig(str(filename) + ".png", dpi=300, bbox_inches="tight")
            fig.savefig(str(filename) + ".pdf", bbox_inches="tight")
        if SHOW_PLOTS:
            plt.show()
    finally:
        plt.close(fig)


def print_validation_results(tests):
    heading("Part C: obtained results (uncertainties are one standard error)")
    for name, key in [("1: single-site", "single"), ("2: finite open chain", "finite"),
                      ("3: small random-sequential ring", "small_rings")]:
        print("\nTest " + name)
        for r in tests[key]:
            print(f"L={r['L']}, initial N={r['N']}, alpha={r['alpha']}, beta={r['beta']}; "
                  f"J={r['J']:.7f} +/- {r['se_J']:.7f}; "
                  f"exact={r['exact_J']:.7f}; z={r['z_J']:.2f}")
            if key == "single":
                print(f"  density={r['bulk']:.7f} +/- {r['se_bulk']:.7f}; "
                      f"exact={r['exact_rho']:.7f}; z={r['z_rho']:.2f}")
    print("\nTest 3: deterministic rule 184, all 1024 ten-site states")
    for r in tests["rule184"]:
        print(f"N={r['N']:2d}; J={r['current']:.1f}; states={r['configurations']:3d}; "
              f"mean transient={r['transient_mean']:.2f}; max={r['transient_max']}; "
              f"maximum current error={r['max_current_error']:.1e}")
    print("\nTest 4: particle-hole symmetry")
    for r in tests["symmetry"]:
        print(f"(alpha,beta)=({r['alpha']},{r['beta']}); "
              f"current difference={r['difference_J']:.7f} +/- {r['se_difference_J']:.7f}; "
              f"z={r['z_J']:.2f}; profile RMS={r['profile_rms']:.6f}; "
              f"maximum sitewise |z|={r['profile_max_z']:.2f}")
    print("Pointwise z scores are diagnostics, not a simultaneous pass/fail threshold.")


def run_single_simulation():
    heading("Part A: user-selected simulation")
    r = simulate(geometry=GEOMETRY, scheme=UPDATE_SCHEME, L=L, rho=DENSITY,
                 alpha=ALPHA, beta=BETA, p=PARALLEL_P,
                 equil=EQUILIBRATION_SWEEPS, sweeps=MEASUREMENT_SWEEPS)
    print(f"J={r['J']:.7f} +/- {r['se_J']:.7f}; "
          f"central density={r['bulk']:.6f} +/- {r['se_bulk']:.6f}")
    print("Particle conservation error:", r["conservation_error"])
    fig, ax = plt.subplots(figsize=(9,4))
    x = np.arange(1,L+1)
    y, se = np.array(r["profile"]), np.array(r["profile_se"])
    ax.plot(x,y)
    ax.fill_between(x,y-2*se,y+2*se,alpha=.2,label="+/- 2 blocking SE")
    ax.set(xlabel="Site i",ylabel="Mean occupation",title=f"{GEOMETRY}, {UPDATE_SCHEME}")
    ax.legend()
    finish_plot(fig,Path(OUTPUT_DIRECTORY)/"selected_density_profile")
    return r


def main():
    validate_parameters()
    out = Path(OUTPUT_DIRECTORY)
    out.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    data = dict(metadata=dict(master_seed=BASE_SEED, numpy=np.__version__,
                python=platform.python_version(), numba=NUMBA_VERSION,
                uncertainties="blocking standard errors; plots show +/- 2 SE"))
    def save_results():
        (out/"results.json").write_text(json.dumps(data,separators=(",",":"),allow_nan=False)+"\n")
    heading("Homework 3: Totally Asymmetric Simple Exclusion Process")
    print(f"Numba {NUMBA_VERSION} compiles the simulation loops on their first call.")
    print("The full grids and long coexistence runs can take several minutes.")
    if RUN_SINGLE_SIMULATION:
        data["simulation"] = run_single_simulation()
        save_results()
    if RUN_PARTS_A_B:
        data["results"] = run_parts_a_b()
        data["space_time"] = space_time()
        save_results()
    if RUN_PART_C:
        data["validation"] = run_all_validation_tests(data.get("results"))
        print_validation_results(data["validation"])
        save_results()
    if RUN_EQUILIBRATION_CHECKS:
        data["equilibration"] = run_equilibration_checks()
        for result in data["equilibration"]:
            print(f"Different-start comparison: current z={result['z_current']:.2f}; "
                  f"central-density z={result['z_bulk']:.2f}")
        save_results()
    if RUN_PART_D:
        data["physics"] = run_part_d()
        r = data["physics"]
        print(f"Shock speed={r['shock_velocity']:.6f} +/- {r['shock_velocity_se']:.6f}; "
              f"predicted={r['shock_exact_velocity']:.6f}")
        print("Rarefaction interior RMS differences:", r["fan_interior_rms"])
        save_results()
    data["metadata"]["runtime_seconds"] = time.perf_counter() - started
    save_results()
    make_plots(data,out)
    print(f"\nFinished. Numerical results: {out/'results.json'}")
    return data


if __name__ == "__main__":
    main()
