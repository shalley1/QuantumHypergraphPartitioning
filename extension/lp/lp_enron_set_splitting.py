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


folder = "/Users/stevehalley/Code/Github/QuantumHypergraphPartitioning/data/email-Enron/numpy_15"
files = sorted(glob.glob(f"{folder}/*.npy"))


# ==========================
# Max Cut
# ==========================

results = []
for file in files:

    P = np.load(file)
    instance = os.path.splitext(os.path.basename(file))[0]

    n = P.shape[0]
    edges = get_edge_list(P)
    weights = np.ones(len(edges))

    # Solve weighted Max Cut MILP
    try:
        x_opt, cut_opt, optimal_value = max_cut(n, edges, weights)
    except Exception as e:
        print(f"Gurobi failed on {instance}: {e}")
        continue

    # Weighted cut of each hyperedge
    weighted_cuts = weights * cut_opt

    # Number of cut hyperedges
    num_cut_edges = int(np.sum(cut_opt))

    results.append({
        "dataset": "enron",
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
        "enron",
        instance,
        "| optimal value =", round(optimal_value, 6),
        "| cut edges =", num_cut_edges,
        "| total edges =", len(edges)
    )

df = pd.DataFrame(results)
df.to_csv("enron_max_cut_LP.csv", index=False)


# ==========================
# Fair Max Cut
# ==========================

resultsb = []
for file in files:

    P = np.load(file)
    instance = os.path.splitext(os.path.basename(file))[0]

    n = P.shape[0]
    edges = get_edge_list(P)
    weights = np.ones(len(edges))

    # Solve weighted fair cut cover LP
    try:
        partitions, probs, cut_probs, optimal_t = (
            fair_max_cut(edges, weights, n)
        )
    except Exception as e:
        print(f"Gurobi failed on {instance}: {e}")
        continue

    # Weighted coverage of each hyperedge
    weighted_coverage = weights * cut_probs

    # Number of partitions assigned positive probability
    num_support = int(np.sum(probs > 1e-8))

    # Minimum unweighted cut probability
    min_cut_probability = float(np.min(cut_probs))

    resultsb.append({
        "dataset": "enron",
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
        "enron",
        instance,
        "| optimal t =", round(optimal_t, 6),
        "| min cut probability =", round(min_cut_probability, 6),
        "| support =", num_support
    )

df = pd.DataFrame(resultsb)
df.to_csv("enron_fair_max_cut_LP.csv", index=False)
