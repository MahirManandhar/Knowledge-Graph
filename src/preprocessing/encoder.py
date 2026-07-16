"""
encoder.py

Converts string triples into integer-ID triples that models can consume as
tensors/arrays. Also stores the reverse mapping so we can decode predictions
back into readable entity/relation names later (needed for interpreting
TransE/Node2Vec output, e.g. in evaluation and visualization).
"""

from dataclasses import dataclass, field
from typing import Dict, List, Tuple

from preprocessing.loader import Triple

EncodedTriple = Tuple[int, int, int]  # (head_id, relation_id, tail_id)


@dataclass
class Encoding:
    entity2id: Dict[str, int] = field(default_factory=dict)
    id2entity: Dict[int, str] = field(default_factory=dict)
    relation2id: Dict[str, int] = field(default_factory=dict)
    id2relation: Dict[int, str] = field(default_factory=dict)

    @property
    def num_entities(self) -> int:
        return len(self.entity2id)

    @property
    def num_relations(self) -> int:
        return len(self.relation2id)


def build_encoding(triples: List[Triple]) -> Encoding:
    """
    Scan all triples once, assign a stable integer ID to every unique entity
    and relation. IDs are assigned in first-seen order (deterministic given
    a fixed triples list / CSV row order).
    """
    enc = Encoding()

    def add_entity(name: str) -> None:
        if name not in enc.entity2id:
            new_id = len(enc.entity2id)
            enc.entity2id[name] = new_id
            enc.id2entity[new_id] = name

    def add_relation(name: str) -> None:
        if name not in enc.relation2id:
            new_id = len(enc.relation2id)
            enc.relation2id[name] = new_id
            enc.id2relation[new_id] = name

    for h, r, t in triples:
        add_entity(h)
        add_entity(t)
        add_relation(r)

    return enc


def encode_triples(triples: List[Triple], enc: Encoding) -> List[EncodedTriple]:
    """Map (head, relation, tail) strings -> (head_id, relation_id, tail_id) ints."""
    encoded = []
    for h, r, t in triples:
        encoded.append((enc.entity2id[h], enc.relation2id[r], enc.entity2id[t]))
    return encoded


def decode_triple(triple: EncodedTriple, enc: Encoding) -> Triple:
    """Map an integer-ID triple back to readable strings. Used in eval/viz."""
    h_id, r_id, t_id = triple
    return (enc.id2entity[h_id], enc.id2relation[r_id], enc.id2entity[t_id])


if __name__ == "__main__":
    from preprocessing.loader import load_triples

    triples = load_triples("../../data/agriculture_complete_synthetic_kg.csv")
    enc = build_encoding(triples)
    encoded = encode_triples(triples, enc)

    print(f"Entities: {enc.num_entities}")
    print(f"Relations: {enc.num_relations}")
    print(f"Triples: {len(encoded)}")
    print("Sample encoded:", encoded[:3])
    print("Decoded back:", [decode_triple(t, enc) for t in encoded[:3]])