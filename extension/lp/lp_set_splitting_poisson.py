from lp import max_cut, fair_max_cut
import itertools
import numpy as np
import gurobipy as gp
from gurobipy import GRB
import os
import glob
import pandas as pd


def get_edge_list(P):
    edges = []
    for idx in range(P.shape[1]):
        edge = tuple(np.flatnonzero(P[:, idx]))
        edges.append(edge)
    return edges


poisson_types = [
    "poisson_16_12_3",
    "poisson_16_12_4",
    "poisson_16_12_5"
]

base_dir = "/Users/stevehalley/Code/Github/QuantumHypergraphPartitioning/"


# ==========================
# Max Cut
# ==========================

results = []

for graph_type in poisson_types:

    p_folder = os.path.join(base_dir, "data", graph_type, "P")
    w_folder = os.path.join(base_dir, "data", graph_type, "w")

    p_files = sorted(glob.glob(f"{p_folder}/*.npy"))

    for p_file in p_files:

        instance = os.path.splitext(os.path.basename(p_file))[0]

        P = np.load(p_file)
        n = P.shape[0]
        edges = get_edge_list(P)

        w_file = os.path.join(w_folder, f"{instance}.npy")
        weights = np.load(w_file)
        weights = np.asarray(weights).reshape(-1)

        assert len(weights) == len(edges)

        # Solve weighted Max Cut MILP
        try:
            x_opt, cut_opt, optimal_value = max_cut(n, edges, weights)
        except Exception as e:
            print(f"Gurobi failed on {graph_type}/{instance}: {e}")
            continue

        # Weighted cut of each hyperedge
        weighted_cuts = weights * cut_opt

        # Number of cut hyperedges
        num_cut_edges = int(np.sum(cut_opt))

        results.append({
            "dataset": graph_type,
            "instance": instance,
            "n_vertices": n,
            "n_edges": len(edges),
            "optimal_value": optimal_value,
            "num_cut_edges": num_cut_edges,
            "partition": x_opt.tolist(),
            "cut_indicators": cut_opt.tolist(),
            "weighted_cuts": weighted_cuts.tolist()
        })

        print(
            graph_type,
            instance,
            "| optimal value =", round(optimal_value, 6),
            "| cut edges =", num_cut_edges,
            "| total edges =", len(edges)
        )

df = pd.DataFrame(results)
df.to_csv("poisson_max_cut_LP.csv", index=False)


# ==========================
# Fair Max Cut
# ==========================

resultsb = []

for graph_type in poisson_types:

    p_folder = os.path.join(base_dir, "data", graph_type, "P")
    w_folder = os.path.join(base_dir, "data", graph_type, "w")

    p_files = sorted(glob.glob(f"{p_folder}/*.npy"))

    for p_file in p_files:

        instance = os.path.splitext(os.path.basename(p_file))[0]

        P = np.load(p_file)
        n = P.shape[0]
        edges = get_edge_list(P)

        w_file = os.path.join(w_folder, f"{instance}.npy")
        weights = np.load(w_file)
        weights = np.asarray(weights).reshape(-1)

        assert len(weights) == len(edges)

        # Solve weighted fair cut cover LP
        try:
            partitions, probs, cut_probs, optimal_t = (
                fair_max_cut(edges, weights, n)
            )
        except Exception as e:
            print(f"Gurobi failed on {graph_type}/{instance}: {e}")
            continue

        # Weighted coverage of each hyperedge
        weighted_coverage = weights * cut_probs

        # Number of partitions assigned positive probability
        num_support = int(np.sum(probs > 1e-8))

        # Minimum unweighted cut probability
        min_cut_probability = float(np.min(cut_probs))

        resultsb.append({
            "dataset": graph_type,
            "instance": instance,
            "n_vertices": n,
            "n_edges": len(edges),
            "optimal_t": optimal_t,
            "min_cut_probability": min_cut_probability,
            "num_support_partitions": num_support,
            "cut_probabilities": cut_probs,
            "weighted_coverages": weighted_coverage.tolist()
        })

        print(
            graph_type,
            instance,
            "| optimal t =", round(optimal_t, 6),
            "| min cut probability =", round(min_cut_probability, 6),
            "| support =", num_support
        )

df = pd.DataFrame(resultsb)
df.to_csv("poisson_fair_max_cut_LP.csv", index=False)
