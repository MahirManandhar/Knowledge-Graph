"""
graph.py

Builds the graph structure used by both Node2Vec (needs an undirected-ish
adjacency list for random walks) and TransE (needs entity/relation counts
and, during training, per-relation neighbor sets to avoid sampling a
negative triple that's secretly a true one).
"""

from collections import defaultdict
from typing import Dict, List, Set, Tuple

from preprocessing.encoder import EncodedTriple


class KnowledgeGraph:
    def __init__(self, triples: List[EncodedTriple], num_entities: int, num_relations: int):
        self.triples = triples
        self.num_entities = num_entities
        self.num_relations = num_relations

        # directed adjacency: entity -> list of (relation, neighbor) it points to
        self.out_adj: Dict[int, List[Tuple[int, int]]] = defaultdict(list)
        # undirected adjacency (relation-agnostic): used by Node2Vec random walks,
        # since Node2Vec treats the graph as a plain graph for structural embedding
        self.undirected_adj: Dict[int, Set[int]] = defaultdict(set)
        # fast membership check for "is (h, r, t) a real triple?" -> used for
        # negative sampling filtering in TransE (don't accidentally sample a
        # negative that's actually a true fact)
        self.triple_set: Set[EncodedTriple] = set(triples)

        for h, r, t in triples:
            self.out_adj[h].append((r, t))
            self.undirected_adj[h].add(t)
            self.undirected_adj[t].add(h)

    def neighbors(self, node: int) -> List[int]:
        """Plain neighbor list for a node, ignoring relation type/direction."""
        return list(self.undirected_adj[node])

    def is_true_triple(self, h: int, r: int, t: int) -> bool:
        return (h, r, t) in self.triple_set

    def degree(self, node: int) -> int:
        return len(self.undirected_adj[node])

    def isolated_nodes(self) -> List[int]:
        """Entities with no edges at all — worth checking for on a new dataset."""
        connected = set(self.undirected_adj.keys())
        return [n for n in range(self.num_entities) if n not in connected]


if __name__ == "__main__":
    from preprocessing.loader import load_triples
    from preprocessing.encoder import build_encoding, encode_triples

    triples = load_triples("../../data/agriculture_complete_synthetic_kg.csv")
    enc = build_encoding(triples)
    encoded = encode_triples(triples, enc)

    kg = KnowledgeGraph(encoded, enc.num_entities, enc.num_relations)
    print(f"Nodes with edges: {len(kg.undirected_adj)} / {kg.num_entities}")
    print(f"Isolated nodes: {len(kg.isolated_nodes())}")

    degrees = sorted(
        ((enc.id2entity[n], kg.degree(n)) for n in kg.undirected_adj),
        key=lambda x: -x[1],
    )
    print("Top 5 highest-degree entities:", degrees[:5])