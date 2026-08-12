"""
distmult.py

DistMult (Yang et al., 2015): "Embedding Entities and Relations for
Learning and Inference in Knowledge Bases".

Core idea: instead of translating h by r to reach t (TransE/TransR),
DistMult scores a triple with a diagonal bilinear form:

    f(h, r, t) = h^T diag(r) t = sum_i h_i * r_i * t_i

Higher score = more plausible (this is the opposite convention from
TransE/TransR, where *lower* distance = more plausible). Because scalar
multiplication commutes (h_i * r_i * t_i = t_i * r_i * h_i), the score is
always symmetric in h and t:

    f(h, r, t) = f(t, r, h)

which is exactly why DistMult is a great fit for symmetric relations
(marriedTo, siblingOf) but structurally cannot represent anti-symmetric or
inverse relations (see the research note, section 4.8).

We train with a margin-based ranking loss, same shape as TransE/TransR but
flipped since higher score is better:

    L = sum_{(h,r,t) in train} sum_{(h',r,t') corrupted}
            max(0, margin - f(h,r,t) + f(h',r,t'))

Implementation notes:
- Entities and relations share one space, h, r, t in R^k, same as TransE.
- DistMult does not need the hard unit-norm renormalization TransE/TransR
  rely on (there's no translation to trivially shrink); instead we apply
  light L2 weight decay via the optimizer to keep embeddings bounded.
- Negative sampling reuses KnowledgeGraph.is_true_triple, identical to
  transe.py / transr.py.
"""

from dataclasses import dataclass
from typing import List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from graph.graph import KnowledgeGraph
from preprocessing.encoder import EncodedTriple


@dataclass
class DistMultConfig:
    embedding_dim: int = 3
    margin: float = 1.0
    learning_rate: float = 0.01
    weight_decay: float = 1e-5   # L2 regularization in place of hard normalization
    epochs: int = 100
    batch_size: int = 10
    seed: int = 42


class DistMult(nn.Module):
    def __init__(self, num_entities: int, num_relations: int, config: DistMultConfig):
        super().__init__()
        self.config = config
        self.num_entities = num_entities
        self.num_relations = num_relations

        self.entity_emb = nn.Embedding(num_entities, config.embedding_dim)
        self.relation_emb = nn.Embedding(num_relations, config.embedding_dim)

        bound = 6.0 / np.sqrt(config.embedding_dim)
        nn.init.uniform_(self.entity_emb.weight, -bound, bound)
        nn.init.uniform_(self.relation_emb.weight, -bound, bound)

    def score(self, h: torch.Tensor, r: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        """Bilinear score f(h,r,t) = sum_i h_i r_i t_i. Higher = more plausible."""
        h_emb = self.entity_emb(h)
        r_emb = self.relation_emb(r)
        t_emb = self.entity_emb(t)
        return torch.sum(h_emb * r_emb * t_emb, dim=1)

    def forward(
        self,
        pos: torch.Tensor,   # (batch, 3) int tensor of (h, r, t)
        neg: torch.Tensor,   # (batch, 3) int tensor of corrupted (h, r, t)
    ) -> torch.Tensor:
        pos_score = self.score(pos[:, 0], pos[:, 1], pos[:, 2])
        neg_score = self.score(neg[:, 0], neg[:, 1], neg[:, 2])
        # higher score = better, so the margin loss is flipped vs. TransE/TransR
        loss = F.relu(self.config.margin - pos_score + neg_score)
        return loss.mean()

    def get_entity_embeddings(self) -> np.ndarray:
        return self.entity_emb.weight.detach().cpu().numpy()

    def get_relation_embeddings(self) -> np.ndarray:
        return self.relation_emb.weight.detach().cpu().numpy()


def _sample_negatives(
    pos_batch: np.ndarray, kg: KnowledgeGraph, rng: np.random.Generator
) -> np.ndarray:
    """Corrupt head or tail (50/50) with a random entity, resampling if the
    corrupted triple happens to be a true fact elsewhere in the graph."""
    neg_batch = pos_batch.copy()
    for i in range(len(neg_batch)):
        h, r, t = neg_batch[i]
        corrupt_head = rng.random() < 0.5
        while True:
            candidate = rng.integers(0, kg.num_entities)
            if corrupt_head:
                if not kg.is_true_triple(candidate, r, t):
                    neg_batch[i, 0] = candidate
                    break
            else:
                if not kg.is_true_triple(h, r, candidate):
                    neg_batch[i, 2] = candidate
                    break
    return neg_batch


def train_distmult(
    triples: List[EncodedTriple],
    kg: KnowledgeGraph,
    config: DistMultConfig = DistMultConfig(),
    verbose: bool = True,
) -> Tuple[DistMult, List[float]]:
    """
    Train DistMult on `triples` (typically the train split from splitter.py).
    Returns the trained model and a list of per-epoch mean loss (for
    visualization/loss_plot.py).
    """
    torch.manual_seed(config.seed)
    rng = np.random.default_rng(config.seed)

    model = DistMult(kg.num_entities, kg.num_relations, config)
    optimizer = torch.optim.Adam(
        model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay
    )

    data = np.array(triples, dtype=np.int64)
    n = len(data)
    history: List[float] = []

    for epoch in range(1, config.epochs + 1):
        perm = rng.permutation(n)
        data_shuffled = data[perm]
        epoch_losses = []

        for start in range(0, n, config.batch_size):
            pos_batch = data_shuffled[start:start + config.batch_size]
            neg_batch = _sample_negatives(pos_batch, kg, rng)

            pos_t = torch.from_numpy(pos_batch)
            neg_t = torch.from_numpy(neg_batch)

            optimizer.zero_grad()
            loss = model(pos_t, neg_t)
            loss.backward()
            optimizer.step()

            epoch_losses.append(loss.item())

        mean_loss = float(np.mean(epoch_losses))
        history.append(mean_loss)
        if verbose and (epoch == 1 or epoch % 10 == 0 or epoch == config.epochs):
            print(f"[DistMult] epoch {epoch:4d}/{config.epochs}  loss={mean_loss:.4f}")

    return model, history


if __name__ == "__main__":
    from preprocessing.loader import load_triples
    from preprocessing.encoder import build_encoding, encode_triples
    from preprocessing.splitter import split_triples

    triples = load_triples("../../data/agriculture_complete_synthetic_kg.csv")
    enc = build_encoding(triples)
    encoded = encode_triples(triples, enc)
    train, val, test = split_triples(encoded)

    kg = KnowledgeGraph(encoded, enc.num_entities, enc.num_relations)

    config = DistMultConfig(embedding_dim=50, margin=1.0, epochs=50, batch_size=128)
    model, history = train_distmult(train, kg, config)

    print(f"Final train loss: {history[-1]:.4f}")
    print("Entity embedding shape:", model.get_entity_embeddings().shape)
    print("Relation embedding shape:", model.get_relation_embeddings().shape)