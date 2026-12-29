#!/usr/bin/env python3
"""Audit deterministic vs distributional AoN fairness on existing datasets.

Place beside extension/qaoa.py, or supply --data-dir /path/to/repo/data.
Requires only NumPy and SciPy. No quantum simulations or Gurobi license needed.
"""

import argparse
import csv
from itertools import combinations
from math import comb
from pathlib import Path

import numpy as np
from scipy.optimize import linprog


def load_instances(data_dir, dataset, poisson_limit=None):
    """Match extension/qaoa.py's data paths and weight conventions."""
    if dataset in ("all", "poisson"):
        for mu, default_limit in ((3, 20), (4, 10), (5, 10)):
            family = f"poisson_16_12_{mu}"
            limit = default_limit if poisson_limit is None else poisson_limit
            folder = data_dir / family / "P"
            files = sorted(folder.glob("*.npy"))[:limit]
            if not files:
                raise FileNotFoundError(f"No incidence arrays found in {folder}")
            for path in files:
                P = np.load(path, allow_pickle=False)
                w = np.load(data_dir / family / "w" / path.name, allow_pickle=False)
                yield family, path.stem, P, w

    for name, subdir, limit in (
        ("enron", "email-Enron/numpy_15", None),
        ("congress", "congress-bills/numpy_20", 10),
    ):
        if dataset not in ("all", name):
            continue
        folder = data_dir / subdir
        files = sorted(folder.glob("*.npy"))
        if limit is not None:
            files = files[:limit]
        if not files:
            raise FileNotFoundError(f"No incidence arrays found in {folder}")
        for path in files:
            P = np.load(path, allow_pickle=False)
            yield name, path.stem, P, np.ones(P.shape[1])


def feasible_partitions(n, balanced, max_partitions=1_048_576):
    """Enumerate unique cuts up to exchanging the two partition labels.

    Bit v of a uint64 represents vertex v.
    For odd n, use ceil(n/2) ones, as in the current QAOA code.
    For even n, fix bit 0 to zero because complements are equivalent.
    """
    if not 2 <= n <= 63:
        raise ValueError("This exhaustive bit-mask implementation requires 2 <= n <= 63.")

    if not balanced:
        count = 2 ** (n - 1)
    else:
        k = (n + 1) // 2
        candidates = range(1, n) if n % 2 == 0 else range(n)
        count = comb(len(candidates), k)

    if count > max_partitions:
        raise ValueError(
            f"{count:,} partitions exceeds --max-partitions={max_partitions:,}. "
            "Exhaustive enumeration is intended for small instances."
        )

    if not balanced:
        return np.arange(count, dtype=np.uint64) << np.uint64(1)

    return np.fromiter(
        (sum(1 << v for v in subset) for subset in combinations(candidates, k)),
        dtype=np.uint64,
        count=count,
    )


def cut_matrix(P, masks):
    """C[e,j] = 1 iff hyperedge e is cut by partition j."""
    P = np.asarray(P)
    if P.ndim != 2 or P.shape[1] == 0:
        raise ValueError("P must be a nonempty vertex-by-hyperedge incidence matrix.")

    # P can be an ordinary incidence matrix or a stochastic incidence matrix.
    edges = [np.flatnonzero(P[:, e]) for e in range(P.shape[1])]
    if any(len(edge) == 0 for edge in edges):
        raise ValueError("Empty hyperedges are not supported.")

    C = np.empty((len(edges), len(masks)), dtype=bool)
    for e, vertices in enumerate(edges):
        edge_mask = np.uint64(sum(1 << int(v) for v in vertices))
        selected = masks & edge_mask
        C[e, :] = (selected != 0) & (selected != edge_mask)
    return C


def distributional_lp(C, weights, maximize, tol):
    """Solve max_p min_e w_e E[C_e] or min_p max_e w_e E[C_e].

    Columns with identical edge-cut patterns can be merged without changing
    the optimization problem. The returned support is that of one LP solution,
    not necessarily the smallest possible support.
    """
    patterns = np.unique(C.T, axis=0).T
    W = weights[:, None] * patterns
    m, k = W.shape

    # Variables are p_1, ..., p_k, t.
    # Fair Max: -W p + t <= 0, maximize t.
    # Fair Min:  W p - t <= 0, minimize t.
    A_ub = np.column_stack((-W if maximize else W, np.full(m, 1 if maximize else -1)))
    A_eq = np.ones((1, k + 1))
    A_eq[0, -1] = 0
    c = np.zeros(k + 1)
    c[-1] = -1 if maximize else 1

    result = linprog(
        c,
        A_ub=A_ub,
        b_ub=np.zeros(m),
        A_eq=A_eq,
        b_eq=[1.0],
        bounds=(0, None),
        method="highs",
        options={"primal_feasibility_tolerance": 1e-9,
                 "dual_feasibility_tolerance": 1e-9},
    )
    if not result.success:
        raise RuntimeError(f"Fairness LP failed: {result.message}")

    p = result.x[:-1]
    if p.min() < -tol or abs(p.sum() - 1.0) > tol:
        raise RuntimeError("Returned LP probabilities violate the simplex constraints.")
    edge_scores = W @ p
    optimum = float(edge_scores.min() if maximize else edge_scores.max())
    if abs(optimum - result.x[-1]) > tol:
        raise RuntimeError("LP objective and recomputed fairness score disagree.")
    return optimum, int(np.count_nonzero(p > 1e-9))


def analyze_fairness(C, weights, masks, n, objective):
    """Audit one fair AoN objective using the complete feasible partition set."""
    w = np.asarray(weights, dtype=float).reshape(-1)
    if len(w) != C.shape[0] or np.any(~np.isfinite(w)) or np.any(w < 0):
        raise ValueError("Expected one finite, nonnegative weight per hyperedge.")
    if objective not in ("fair_max_cut", "fair_max", "fair_min"):
        raise ValueError(f"Unknown objective {objective}")

    maximize = objective != "fair_min"
    tol = 1e-8 * max(1.0, float(w.max()))
    forced = C.all(axis=1)
    possible = C.any(axis=1)

    # Score every deterministic partition without building a large float matrix.
    scores = np.full(C.shape[1], np.inf if maximize else -np.inf)
    reducer = np.minimum if maximize else np.maximum
    for e in range(C.shape[0]):
        reducer(scores, w[e] * C[e], out=scores)

    best_idx = int(np.argmax(scores) if maximize else np.argmin(scores))
    deterministic = float(scores[best_idx])

    # Edgewise bounds sometimes certify the optimum with a point mass.
    # These also handle all-cut solutions and forced-cut edges immediately.
    bound = float(np.min(w * possible) if maximize else np.max(w * forced))
    if abs(deterministic - bound) <= tol:
        optimum = deterministic
        support_size = 1
        method = "deterministic_bound"
    else:
        optimum, support_size = distributional_lp(C, w, maximize, tol)
        method = "LP"

    gap = (optimum - deterministic) if maximize else (deterministic - optimum)
    if gap < -tol:
        raise RuntimeError("Distributional optimum is worse than its deterministic subset.")
    if abs(gap) <= tol:
        gap = 0.0

    # Fair max is concave in p: its minimum is attained at a point mass.
    # Fair min is convex in p: its maximum is attained at a point mass.
    # Thus this checks constancy over ALL probability laws, not just bitstrings.
    opposite_extreme = float(scores.min() if maximize else scores.max())
    constant = abs(optimum - opposite_extreme) <= tol

    edge_uniform = w * C.mean(axis=1)
    uniform = float(edge_uniform.min() if maximize else edge_uniform.max())
    witness = int(masks[best_idx])
    bitstring = "".join(str((witness >> v) & 1) for v in range(n))

    # Standard max ratio = score/OPT.
    # For min use (max(w)-score)/(max(w)-OPT), as an upper-reference score.
    ratio_undefined = abs(optimum if maximize else w.max() - optimum) <= tol

    return {
        "objective": objective,
        "num_unique_partitions": len(masks),
        "all_cut_partitions": int(np.count_nonzero(C.all(axis=0))),
        "all_uncut_partitions": int(np.count_nonzero(~C.any(axis=0))),
        "num_forced_cut_edges": int(forced.sum()),
        "forced_edge_indices_0based": ";".join(map(str, np.flatnonzero(forced))),
        "num_never_cut_edges": int((~possible).sum()),
        "best_deterministic": deterministic,
        "best_deterministic_bitstring": bitstring,
        "distributional_optimum": optimum,
        "distributional_gain": gap,
        "distribution_improves": gap > tol,
        "constant_objective": constant,
        "opposite_distributional_extreme": opposite_extreme,
        "uniform_baseline": uniform,
        "solution_support_size": support_size,
        "ratio_undefined": bool(ratio_undefined),
        "solver": method,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=["all", "poisson", "enron", "congress"],
                        default="all")
    parser.add_argument("--objective", choices=["all", "fair_max_cut", "fair_max", "fair_min"],
                        default="all")
    parser.add_argument("--weights", choices=["stored", "unit", "both"], default="stored",
                        help="Stored matches QAOA; unit reproduces the unweighted audit.")
    parser.add_argument("--poisson-limit", type=int, default=None,
                        help="Override instances per Poisson family; use 10 for paper figures.")
    default_data = Path(__file__).resolve().parent.parent / "data"
    parser.add_argument("--data-dir", type=Path, default=default_data)
    parser.add_argument("--output", type=Path, default=Path("fairness_audit.csv"))
    parser.add_argument("--max-partitions", type=int, default=1_048_576)
    args = parser.parse_args()
    if args.poisson_limit is not None and args.poisson_limit <= 0:
        parser.error("--poisson-limit must be positive.")

    objectives = (["fair_max_cut", "fair_max", "fair_min"]
                  if args.objective == "all" else [args.objective])
    weight_modes = (["stored", "unit"] if args.weights == "both" else [args.weights])

    args.output.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    for family, instance, P, stored_weights in load_instances(
        args.data_dir, args.dataset, args.poisson_limit
    ):
        n, m = P.shape
        max_edge_size = int(np.count_nonzero(P, axis=0).max())
        for balanced in (False, True):
            subset = [obj for obj in objectives if (obj != "fair_max_cut") == balanced]
            if not subset:
                continue
            masks = feasible_partitions(n, balanced, args.max_partitions)
            C = cut_matrix(P, masks)
            for mode in weight_modes:
                weights = stored_weights if mode == "stored" else np.ones(m)
                for objective in subset:
                    row = {"dataset": family, "instance": instance,
                           "n": n, "num_hyperedges": m,
                           "max_edge_size": max_edge_size, "balanced": balanced,
                           "weight_mode": mode}
                    row.update(analyze_fairness(C, weights, masks, n, objective))
                    rows.append(row)
                    print(f"{family} | {instance} | {objective} | {mode} | "
                          f"det={row['best_deterministic']:.8f} | "
                          f"dist={row['distributional_optimum']:.8f} | "
                          f"gain={row['distributional_gain']:.8f} | "
                          f"forced={row['num_forced_cut_edges']} | "
                          f"constant={row['constant_objective']}", flush=True)
            del C, masks

    if not rows:
        raise RuntimeError("No instances were audited.")
    # Write one row per instance, problem and weight mode.
    with args.output.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    print(f"\nWrote {len(rows)} rows to {args.output}")
    for mode in weight_modes:
        for objective in objectives:
            selected = [r for r in rows if r["objective"] == objective and r["weight_mode"] == mode]
            print(f"{objective:14s} {mode:6s}: "
                  f"{sum(r['distribution_improves'] for r in selected)}/{len(selected)} "
                  "benefit from mixing; "
                  f"{sum(r['constant_objective'] for r in selected)} constant; "
                  f"{sum(r['ratio_undefined'] for r in selected)} undefined ratios.")


if __name__ == "__main__":
    main()
