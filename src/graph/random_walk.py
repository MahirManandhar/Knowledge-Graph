"""
random_walk.py

Generates Node2Vec's biased second-order random walks.

Math recap (Grover & Leskovec, 2016):
Given a walk that just moved from node t -> v, the unnormalized transition
probability to the next node x (a neighbor of v) is:

    alpha_pq(t, x) =
        1/p   if x == t                 (return to previous node)
        1     if x is also a neighbor of t   (BFS-like, stays local)
        1/q   otherwise                 (DFS-like, explores further away)

p controls likelihood of revisiting the previous node (lower p = more
likely to backtrack -> more BFS-like, local exploration).
q controls likelihood of moving away from the neighborhood of t
(lower q = more likely to wander outward -> more DFS-like exploration).

This graph is small (226 nodes) and every node has low degree, so we use
plain re-normalized sampling per step rather than the alias-method
precomputation the original paper uses for speed on huge graphs — for our
scale it's fast enough and much easier to read/verify.
"""

import random
from typing import Dict, List, Tuple

from graph.graph import KnowledgeGraph


def _transition_probs(
    kg: KnowledgeGraph, prev: int, current: int, p: float, q: float
) -> Tuple[List[int], List[float]]:
    """Compute alpha_pq(prev, x) for every neighbor x of `current`."""
    neighbors = kg.neighbors(current)
    prev_neighbors = set(kg.neighbors(prev))

    weights = []
    for x in neighbors:
        if x == prev:
            weights.append(1.0 / p)
        elif x in prev_neighbors:
            weights.append(1.0)
        else:
            weights.append(1.0 / q)

    total = sum(weights)
    probs = [w / total for w in weights] if total > 0 else [1.0 / len(neighbors)] * len(neighbors)
    return neighbors, probs


def node2vec_walk(
    kg: KnowledgeGraph, start: int, walk_length: int, p: float, q: float, rng: random.Random
) -> List[int]:
    """Generate a single biased random walk starting at `start`."""
    walk = [start]

    while len(walk) < walk_length:
        current = walk[-1]
        neighbors = kg.neighbors(current)
        if not neighbors:
            break  # dead end (isolated or degree-0 after previous step)

        if len(walk) == 1:
            # first step: no previous node yet, so uniform choice
            next_node = rng.choice(neighbors)
        else:
            prev = walk[-2]
            candidates, probs = _transition_probs(kg, prev, current, p, q)
            next_node = rng.choices(candidates, weights=probs, k=1)[0]

        walk.append(next_node)

    return walk


def generate_walks(
    kg: KnowledgeGraph,
    num_walks: int = 10,
    walk_length: int = 20,
    p: float = 1.0,
    q: float = 1.0,
    seed: int = 42,
) -> List[List[int]]:
    """
    Generate `num_walks` walks starting from every node in the graph.
    Returns a list of walks (each walk is a list of node IDs) — this is the
    "corpus" that node2vec.py's skip-gram model trains on.
    """
    rng = random.Random(seed)
    nodes = list(kg.undirected_adj.keys())  # skip isolated nodes, they have no walk to give
    walks = []

    for _ in range(num_walks):
        rng.shuffle(nodes)
        for node in nodes:
            walks.append(node2vec_walk(kg, node, walk_length, p, q, rng))

    return walks


if __name__ == "__main__":
    from preprocessing.loader import load_triples
    from preprocessing.encoder import build_encoding, encode_triples

    triples = load_triples("../../data/agriculture_complete_synthetic_kg.csv")
    enc = build_encoding(triples)
    encoded = encode_triples(triples, enc)
    kg = KnowledgeGraph(encoded, enc.num_entities, enc.num_relations)

    walks = generate_walks(kg, num_walks=5, walk_length=10, p=1.0, q=1.0)
    print(f"Generated {len(walks)} walks")
    sample = walks[0]
    print("Sample walk (IDs):", sample)
    print("Sample walk (names):", [enc.id2entity[n] for n in sample])