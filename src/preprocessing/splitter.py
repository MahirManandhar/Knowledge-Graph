"""
splitter.py

Splits encoded triples into train/val/test sets.

Naive random splitting can leave an entity or relation with ZERO occurrences
in the training set (e.g. some entities in this CSV appear in only 1-2
triples). If that happens, TransE/Node2Vec never learn an embedding for that
entity, and evaluation on it is meaningless. So this splitter guarantees
every entity and relation appears at least once in train, then randomly
distributes the remainder into val/test.
"""

import random
from typing import List, Tuple

from preprocessing.encoder import EncodedTriple


def split_triples(
    triples: List[EncodedTriple],
    val_ratio: float = 0.1,
    test_ratio: float = 0.1,
    seed: int = 42,
) -> Tuple[List[EncodedTriple], List[EncodedTriple], List[EncodedTriple]]:
    """
    Returns (train, val, test) lists of encoded triples.

    Guarantee: every entity ID and relation ID that appears anywhere in
    `triples` appears in `train` at least once.
    """
    rng = random.Random(seed)
    triples = list(triples)
    rng.shuffle(triples)

    train, remainder = [], []
    seen_entities = set()
    seen_relations = set()

    # first pass: greedily pull triples into train until every entity/relation
    # has been covered at least once
    still_needed = []
    for h, r, t in triples:
        needs_h = h not in seen_entities
        needs_r = r not in seen_relations
        needs_t = t not in seen_entities
        if needs_h or needs_r or needs_t:
            train.append((h, r, t))
            seen_entities.add(h)
            seen_entities.add(t)
            seen_relations.add(r)
        else:
            still_needed.append((h, r, t))

    # second pass: split the remainder into train/val/test by ratio
    rng.shuffle(still_needed)
    n = len(still_needed)
    n_val = int(n * val_ratio)
    n_test = int(n * test_ratio)

    val = still_needed[:n_val]
    test = still_needed[n_val:n_val + n_test]
    train.extend(still_needed[n_val + n_test:])

    return train, val, test


if __name__ == "__main__":
    from preprocessing.loader import load_triples
    from preprocessing.encoder import build_encoding, encode_triples

    triples = load_triples("../../data/agriculture_complete_synthetic_kg.csv")
    enc = build_encoding(triples)
    encoded = encode_triples(triples, enc)

    train, val, test = split_triples(encoded)
    print(f"Train: {len(train)}  Val: {len(val)}  Test: {len(test)}  Total: {len(encoded)}")

    train_entities = {h for h, r, t in train} | {t for h, r, t in train}
    train_relations = {r for h, r, t in train}
    print(f"Entities covered in train: {len(train_entities)} / {enc.num_entities}")
    print(f"Relations covered in train: {len(train_relations)} / {enc.num_relations}")