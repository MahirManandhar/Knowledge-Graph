"""
evaluator.py

Standard knowledge-graph-embedding evaluation: filtered link prediction.

Works with any KGE model whose scoring API matches
`model.score(h, r, t) -> torch.Tensor` -- that's TransE, TransR, DistMult,
and ComplEx (see models/registry.py). The one thing that differs between
them is score *direction*:

  - TransE / TransR score a *distance*      -> lower is better
  - DistMult / ComplEx score a *compatibility* value -> higher is better

so `evaluate()` now takes a `higher_is_better` flag telling it which
convention the given model uses. Get it from
`models.registry.MODEL_REGISTRY[name].higher_is_better` rather than
hardcoding it per call site.

For every test triple (h, r, t):
  - "tail prediction": rank the true tail t among ALL entities, scoring each
    candidate (h, r, candidate) and seeing where t lands when candidates are
    sorted best-first (ascending distance, or descending compatibility).
  - "head prediction": same thing but corrupting h instead of t.

"Filtered" means: while ranking candidates, we skip any candidate that
would itself form a true triple (h, r, candidate) that isn't the specific
test triple we're scoring -- otherwise the model gets unfairly penalized
for ranking OTHER true facts above the one we're testing. Filtered-out
candidates are pushed to the "worst possible" score for the model's
convention (+inf for distance models, -inf for compatibility models) so
they can never affect the true entity's rank.

Metrics reported (averaged over head + tail prediction, over all test triples):
  - MRR (Mean Reciprocal Rank): mean of 1/rank. Higher is better, max 1.0.
  - Hits@1 / Hits@3 / Hits@10: fraction of ranks <= k. Higher is better.
"""

from dataclasses import dataclass
from typing import Any, Dict, List

import numpy as np
import torch

from graph.graph import KnowledgeGraph
from preprocessing.encoder import EncodedTriple

# Any of TransE / TransR / DistMult / ComplEx. Not a formal Protocol since
# they don't share a base class -- all that's required is a
# `.score(h, r, t)` method and the usual nn.Module `.eval()`.
ScoringModel = Any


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
    model: ScoringModel,
    fixed_h_or_t: torch.Tensor,
    r: int,
    true_entity: int,
    kg: KnowledgeGraph,
    corrupt_head: bool,
    higher_is_better: bool,
) -> int:
    """
    Score (h, r, candidate) [or (candidate, r, t)] for every candidate
    entity, filter out other true triples, and return the 1-indexed rank
    of `true_entity` when sorted best-first according to `higher_is_better`.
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
    # a real triple gets pushed to the worst possible score for this
    # model's convention, so it can't affect the true entity's rank.
    fill_value = -np.inf if higher_is_better else np.inf
    fixed_val = int(fixed_h_or_t.item())
    for cand in range(num_entities):
        if cand == true_entity:
            continue
        if corrupt_head:
            is_real = kg.is_true_triple(cand, r, fixed_val)
        else:
            is_real = kg.is_true_triple(fixed_val, r, cand)
        if is_real:
            scores[cand] = fill_value

    # best-first ordering: ascending distance, or descending compatibility
    order = np.argsort(scores)
    if higher_is_better:
        order = order[::-1]
    rank = int(np.where(order == true_entity)[0][0]) + 1
    return rank


def evaluate(
    model: ScoringModel,
    test_triples: List[EncodedTriple],
    kg: KnowledgeGraph,
    higher_is_better: bool = False,
    verbose: bool = True,
) -> EvalMetrics:
    """Compute filtered MRR / Hits@{1,3,10} over `test_triples`.

    `higher_is_better` must match the model's score convention -- pass
    `models.registry.MODEL_REGISTRY[name].higher_is_better` rather than a
    literal, so this stays correct if a model's convention ever changes.
    Defaults to False (TransE/TransR's distance convention) for backwards
    compatibility with existing call sites.
    """
    model.eval()
    ranks: List[int] = []

    for i, (h, r, t) in enumerate(test_triples):
        h_t = torch.tensor(h, dtype=torch.long)
        t_t = torch.tensor(t, dtype=torch.long)

        tail_rank = _rank_candidates(
            model, h_t, r, t, kg, corrupt_head=False, higher_is_better=higher_is_better
        )
        head_rank = _rank_candidates(
            model, t_t, r, h, kg, corrupt_head=True, higher_is_better=higher_is_better
        )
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
    from models.registry import MODEL_REGISTRY

    triples = load_triples("../../data/agriculture_complete_synthetic_kg.csv")
    enc = build_encoding(triples)
    encoded = encode_triples(triples, enc)
    train, val, test = split_triples(encoded)

    kg = KnowledgeGraph(encoded, enc.num_entities, enc.num_relations)

    # swap the key here to smoke-test any registered model
    spec = MODEL_REGISTRY["transe"]
    config = spec.config_cls(embedding_dim=50, epochs=50)
    model, history = spec.train_fn(train, kg, config, verbose=False)

    print(f"Evaluating {spec.display_name} on test set...")
    metrics = evaluate(model, test, kg, higher_is_better=spec.higher_is_better)
    print(metrics)