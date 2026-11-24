from pennylane import numpy as np
import pennylane as qml
import itertools
from itertools import combinations
from scipy.optimize import minimize
from math import comb
import networkx as nx

def make_dicke_state(n, k):
        if k < 0 or k > n:
            raise ValueError("k must satisfy 0 <= k <= n")
    
        state = np.zeros(2**n, dtype=complex)
        weight_k_states = list(combinations(range(n), k))
        
        amplitude = 1 / np.sqrt(len(weight_k_states))

        #convert bit string to integer
        for one_positions in weight_k_states:
            basis_index=0
            for wire in one_positions:
                basis_index+=2**(n-1-wire)
            state[basis_index] = amplitude

        

        d_state = np.array(state, requires_grad=False)
        if (comb(n,k)!=np.count_nonzero(d_state)):
            raise ValueError("amplitude count incorrect")
    
        return d_state

def clique_expansion(hyperedges):
    mixer_edges = set()

    for edge in hyperedges:
        for u, v in itertools.combinations(edge, 2):
            mixer_edges.add(tuple(sorted((u, v))))

    return sorted(mixer_edges)

def complete_graph_mixer(n):
    return list(itertools.combinations(range(n), 2))

def connected_clique_expansion(hyperedges, n):
    # Original clique expansion
    mixer_edges = set(clique_expansion(hyperedges))

    # Construct mixer graph
    G = nx.Graph()
    G.add_nodes_from(range(n))
    G.add_edges_from(mixer_edges)

    # Find connected components
    components = [
        sorted(component)
        for component in nx.connected_components(G)
    ]

    # Connect components with minimum additional edges
    for A, B in zip(components[:-1], components[1:]):
        #we now are taking components are adding one edge between them(since they are disconnected)
        # exampple: [A,b,c,D]=4 disconnected components
        # we get [A,b,C],[B,C,D} --> (A,B),(B,C),(C,D), then add edge from A-->B, b-->c, and c-->d
        u = A[0]
        v = B[0]
        mixer_edges.add(tuple(sorted((u, v))))

    return sorted(mixer_edges)

def mst_mixer(hyperedges, n):
    edges = clique_expansion(hyperedges)

    G = nx.Graph()
    G.add_nodes_from(range(n))
    G.add_edges_from(edges, weight=1)

    components = [sorted(c) for c in nx.connected_components(G)]

    for i in range(len(components) - 1):
        u = components[i][0]
        v = components[i + 1][0]
        G.add_edge(u, v, weight=1)

    T = nx.minimum_spanning_tree(
        G, weight="weight", algorithm="kruskal"
    )
    assert nx.is_tree(T), "MST mixer graph is not a tree"
    assert T.number_of_edges() == n - 1

    return sorted(tuple(sorted(e)) for e in T.edges())

def build_cost_terms(hyperedge_list,weights):
    """
    Returns a list of expanded even-order Z terms.

    Each entry:
        (hyperedge_idx, wires, coefficient) w
    """
    cost_terms = []
    assert len(weights) == len(hyperedge_list)

    for edge_idx, edge in enumerate(hyperedge_list):
        edge = tuple(edge)
        k = len(edge)

        # All nonconstant terms have the same coefficient
        coeff = -weights[edge_idx] / (2 ** (k - 1))

        # Keep only even-order Z products: 2, 4, 6, ...
        for order in range(2, k + 1, 2):
            for wires in combinations(edge, order):
                cost_terms.append(
                    (edge_idx, wires, coeff)
                )

    return cost_terms

def matrix_to_hyperedges(P):
    hyperedge_list = []

    for edge_idx in range(P.shape[1]):
        vertices = np.nonzero(P[:, edge_idx])[0]
        hyperedge_list.append(vertices.tolist())

    return hyperedge_list
