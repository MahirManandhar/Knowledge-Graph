"""
loader.py

Responsible for reading the raw CSV of knowledge graph triples.
Does nothing else — no encoding, no splitting. Keep it dumb and testable.
"""

import csv
from pathlib import Path
from typing import List, Tuple

Triple = Tuple[str, str, str]  # (head, relation, tail) as raw strings


def load_triples(csv_path: str) -> List[Triple]:
    """
    Read a CSV file with columns: head, relation, tail
    Returns a list of (head, relation, tail) string tuples, in file order.
    """
    path = Path(csv_path)
    if not path.exists():
        raise FileNotFoundError(f"Triples file not found: {csv_path}")

    triples: List[Triple] = []
    with open(path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)

        expected_cols = {"head", "relation", "tail"}
        if not expected_cols.issubset(reader.fieldnames or []):
            raise ValueError(
                f"CSV must have columns {expected_cols}, got {reader.fieldnames}"
            )

        for row in reader:
            h, r, t = row["head"].strip(), row["relation"].strip(), row["tail"].strip()
            if not h or not r or not t:
                # skip malformed/empty rows rather than silently corrupting the graph
                continue
            triples.append((h, r, t))

    return triples


if __name__ == "__main__":
    # quick manual sanity check when run directly
    triples = load_triples("../../data/agriculture_complete_synthetic_kg.csv")
    print(f"Loaded {len(triples)} triples")
    print("First 3:", triples[:3])
    print("Last 3:", triples[-3:])