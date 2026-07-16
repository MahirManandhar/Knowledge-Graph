"""
evaluator.py

Standard knowledge-graph-embedding evaluation: filtered link prediction.

For every test triple (h, r, t):
  - "tail prediction": rank the true tail t among ALL entities, scoring each
    candidate (h, r, candidate) and seeing where t lands when sorted by
    score (lower distance = better for TransE, so rank 1 = best).
  - "head prediction": same thing but corrupting h instead of t.

"Filtered" means: while ranking candidates, we skip any candidate that
would itself form a true triple (h, r, candidate) that isn't the specific
test triple we're scoring — otherwise the model gets unfairly penalized
for ranking OTHER true facts above the one we're testing.

Metrics reported (averaged over head + tail prediction, over all test triples):
  - MRR (Mean Reciprocal Rank): mean of 1/rank. Higher is better, max 1.0.
  - Hits@1 / Hits@3 / Hits@10: fraction of ranks <= k. Higher is better.
"""

from dataclasses import dataclass
from typing import Dict, List

import numpy as np
import torch

from graph.graph import KnowledgeGraph
from models.transe import TransE
from preprocessing.encoder import EncodedTriple


@dataclass
class EvalMetrics:
    mrr: float
    hits_at_1: float
    hits_at_3: float
    hits_at_10: float

    def as_dict(self) -> Dict[str, float]:
        return {
            "MRR": self.mrr,
            "Hits@1": self.hits_at_1,
            "Hits@3": self.hits_at_3,
            "Hits@10": self.hits_at_10,
        }

    def __str__(self) -> str:
        return (
            f"MRR={self.mrr:.4f}  Hits@1={self.hits_at_1:.4f}  "
            f"Hits@3={self.hits_at_3:.4f}  Hits@10={self.hits_at_10:.4f}"
        )


def _rank_candidates(
    model: TransE,
    fixed_h_or_t: torch.Tensor,   # scalar tensor, the entity held fixed
    r: int,
    true_entity: int,
    kg: KnowledgeGraph,
    corrupt_head: bool,
) -> int:
    """
    Score (h, r, candidate) [or (candidate, r, t)] for every candidate
    entity, filter out other true triples, and return the 1-indexed rank
    of `true_entity` when sorted by ascending distance (best first).
    """
    num_entities = kg.num_entities
    candidates = torch.arange(num_entities)
    r_batch = torch.full((num_entities,), r, dtype=torch.long)
    fixed_batch = fixed_h_or_t.repeat(num_entities)

    with torch.no_grad():
        if corrupt_head:
            scores = model.score(candidates, r_batch, fixed_batch)  # (h=candidate, r, t=fixed)
        else:
            scores = model.score(fixed_batch, r_batch, candidates)  # (h=fixed, r, t=candidate)

    scores = scores.numpy()

    # Filtered setting: any candidate (other than the true one) that forms
    # a real triple gets pushed to +inf so it can't affect the true
    # entity's rank.
    fixed_val = int(fixed_h_or_t.item())
    for cand in range(num_entities):
        if cand == true_entity:
            continue
        if corrupt_head:
            is_real = kg.is_true_triple(cand, r, fixed_val)
        else:
            is_real = kg.is_true_triple(fixed_val, r, cand)
        if is_real:
            scores[cand] = np.inf

    order = np.argsort(scores)  # ascending distance = best first
    rank = int(np.where(order == true_entity)[0][0]) + 1
    return rank


def evaluate(
    model: TransE,
    test_triples: List[EncodedTriple],
    kg: KnowledgeGraph,
    verbose: bool = True,
) -> EvalMetrics:
    """Compute filtered MRR / Hits@{1,3,10} over `test_triples`."""
    model.eval()
    ranks: List[int] = []

    for i, (h, r, t) in enumerate(test_triples):
        h_t = torch.tensor(h, dtype=torch.long)
        t_t = torch.tensor(t, dtype=torch.long)

        tail_rank = _rank_candidates(model, h_t, r, t, kg, corrupt_head=False)
        head_rank = _rank_candidates(model, t_t, r, h, kg, corrupt_head=True)
        ranks.extend([tail_rank, head_rank])

        if verbose and (i + 1) % max(1, len(test_triples) // 5) == 0:
            print(f"[Evaluator] {i + 1}/{len(test_triples)} test triples scored")

    ranks_arr = np.array(ranks, dtype=np.float64)
    metrics = EvalMetrics(
        mrr=float(np.mean(1.0 / ranks_arr)),
        hits_at_1=float(np.mean(ranks_arr <= 1)),
        hits_at_3=float(np.mean(ranks_arr <= 3)),
        hits_at_10=float(np.mean(ranks_arr <= 10)),
    )
    return metrics


if __name__ == "__main__":
    from preprocessing.loader import load_triples
    from preprocessing.encoder import build_encoding, encode_triples
    from preprocessing.splitter import split_triples
    from models.transe import TransEConfig, train_transe

    triples = load_triples("../../data/agriculture_complete_synthetic_kg.csv")
    enc = build_encoding(triples)
    encoded = encode_triples(triples, enc)
    train, val, test = split_triples(encoded)

    kg = KnowledgeGraph(encoded, enc.num_entities, enc.num_relations)

    config = TransEConfig(embedding_dim=50, epochs=50)
    model, history = train_transe(train, kg, config, verbose=False)

    print("Evaluating on test set...")
    metrics = evaluate(model, test, kg)
    print(metrics)