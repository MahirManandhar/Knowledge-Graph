"""
transr.py

TransR (Lin et al., 2015): "Learning Entity and Relation Embeddings for
Knowledge Graph Completion".

Core idea: TransE forces entities and relations into a single shared space,
which breaks down for relations that are symmetric or one-to-many (see the
proofs in the research note). TransR fixes this by giving every relation
its own projection matrix M_r that maps entities from the shared entity
space R^d into a relation-specific space R^k. The translation h + r ≈ t is
then only required to hold *after* projection:

    M_r h + r ≈ M_r t

For a true triple (h, r, t):

    h_perp = M_r h
    t_perp = M_r t
    h_perp + r ≈ t_perp

We train with the same margin-based ranking loss as TransE:

    L = sum_{(h,r,t) in train} sum_{(h',r,t') corrupted}
            max(0, margin + d(h,r,t) - d(h',r,t'))

where d(h,r,t) = ||M_r h + r - M_r t||_1 or ||M_r h + r - M_r t||_2.

Implementation notes:
- Entity embeddings live in R^d ("embedding_dim"); relation embeddings and
  the projected space live in R^k ("relation_dim"). These can differ, but
  default to the same value for a fair comparison against TransE.
- Each relation's projection matrix M_r is stored as a flat
  (relation_dim * embedding_dim) embedding row and reshaped to
  (relation_dim, embedding_dim) on the fly. M_r is initialized to (an
  approximation of) the identity mapping so training starts close to
  plain TransE and only specializes per relation as needed.
- Following the paper, entity and relation embeddings are re-normalized to
  unit L2 norm after every step. Projected vectors (h_perp, t_perp) are
  clipped to unit norm as well, which is the standard trick to keep the
  projection from trivially shrinking distances to cheat the margin loss.
- Negative sampling reuses KnowledgeGraph.is_true_triple, identical to
  transe.py, so a corrupted triple is never accidentally a true fact.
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
class TransRConfig:
    embedding_dim: int = 3     # entity space R^d
    relation_dim: int = 3      # relation / projected space R^k
    margin: float = 1.0
    norm: int = 1               # 1 -> L1 distance, 2 -> L2 distance
    learning_rate: float = 0.01
    epochs: int = 100
    batch_size: int = 10
    seed: int = 42


class TransR(nn.Module):
    def __init__(self, num_entities: int, num_relations: int, config: TransRConfig):
        super().__init__()
        self.config = config
        self.num_entities = num_entities
        self.num_relations = num_relations

        self.entity_emb = nn.Embedding(num_entities, config.embedding_dim)
        self.relation_emb = nn.Embedding(num_relations, config.relation_dim)
        # flat per-relation projection matrix, reshaped to (relation_dim, embedding_dim)
        self.proj_emb = nn.Embedding(num_relations, config.relation_dim * config.embedding_dim)

        bound = 6.0 / np.sqrt(config.embedding_dim)
        nn.init.uniform_(self.entity_emb.weight, -bound, bound)
        nn.init.uniform_(self.relation_emb.weight, -bound, bound)
        self.relation_emb.weight.data = F.normalize(self.relation_emb.weight.data, p=2, dim=1)

        # init every relation's projection matrix close to the "identity"
        # (or the closest rectangular analog) so training starts near
        # plain TransE and specializes from there.
        identity = torch.zeros(config.relation_dim, config.embedding_dim)
        k = min(config.relation_dim, config.embedding_dim)
        identity[:k, :k] = torch.eye(k)
        noise = torch.empty(num_relations, config.relation_dim, config.embedding_dim)
        nn.init.uniform_(noise, -0.01, 0.01)
        self.proj_emb.weight.data = (identity.unsqueeze(0) + noise).reshape(num_relations, -1)

    def _normalize_entities(self) -> None:
        """Project entity and relation embeddings back onto the unit sphere.
        Call after every optimizer step (see train_transr)."""
        with torch.no_grad():
            self.entity_emb.weight.data = F.normalize(self.entity_emb.weight.data, p=2, dim=1)
            self.relation_emb.weight.data = F.normalize(self.relation_emb.weight.data, p=2, dim=1)

    def _project(self, e: torch.Tensor, r_idx: torch.Tensor) -> torch.Tensor:
        """Project a batch of entity embeddings e (batch, d) into the
        relation-specific space of r_idx (batch,) using each row's M_r."""
        batch = e.shape[0]
        Mr = self.proj_emb(r_idx).view(batch, self.config.relation_dim, self.config.embedding_dim)
        e_perp = torch.bmm(Mr, e.unsqueeze(-1)).squeeze(-1)  # (batch, relation_dim)
        # clip projected vectors to unit norm to stop M_r from trivially
        # shrinking distances (standard TransR trick)
        norm = e_perp.norm(p=2, dim=1, keepdim=True).clamp(min=1.0)
        return e_perp / norm

    def score(self, h: torch.Tensor, r: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        """Distance d(h,r,t) = ||M_r h + r - M_r t||_{1 or 2}. Lower = more plausible."""
        h_emb = self.entity_emb(h)
        r_emb = self.relation_emb(r)
        t_emb = self.entity_emb(t)

        h_perp = self._project(h_emb, r)
        t_perp = self._project(t_emb, r)

        diff = h_perp + r_emb - t_perp
        return torch.norm(diff, p=self.config.norm, dim=1)

    def forward(
        self,
        pos: torch.Tensor,   # (batch, 3) int tensor of (h, r, t)
        neg: torch.Tensor,   # (batch, 3) int tensor of corrupted (h, r, t)
    ) -> torch.Tensor:
        pos_score = self.score(pos[:, 0], pos[:, 1], pos[:, 2])
        neg_score = self.score(neg[:, 0], neg[:, 1], neg[:, 2])
        loss = F.relu(self.config.margin + pos_score - neg_score)
        return loss.mean()

    def get_entity_embeddings(self) -> np.ndarray:
        return self.entity_emb.weight.detach().cpu().numpy()

    def get_relation_embeddings(self) -> np.ndarray:
        return self.relation_emb.weight.detach().cpu().numpy()

    def get_projection_matrices(self) -> np.ndarray:
        """Returns (num_relations, relation_dim, embedding_dim) array of M_r."""
        return (
            self.proj_emb.weight.detach()
            .cpu()
            .numpy()
            .reshape(self.num_relations, self.config.relation_dim, self.config.embedding_dim)
        )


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


def train_transr(
    triples: List[EncodedTriple],
    kg: KnowledgeGraph,
    config: TransRConfig = TransRConfig(),
    verbose: bool = True,
) -> Tuple[TransR, List[float]]:
    """
    Train TransR on `triples` (typically the train split from splitter.py).
    Returns the trained model and a list of per-epoch mean loss (for
    visualization/loss_plot.py).
    """
    torch.manual_seed(config.seed)
    rng = np.random.default_rng(config.seed)

    model = TransR(kg.num_entities, kg.num_relations, config)
    optimizer = torch.optim.Adam(model.parameters(), lr=config.learning_rate)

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
            model._normalize_entities()

            epoch_losses.append(loss.item())

        mean_loss = float(np.mean(epoch_losses))
        history.append(mean_loss)
        if verbose and (epoch == 1 or epoch % 10 == 0 or epoch == config.epochs):
            print(f"[TransR] epoch {epoch:4d}/{config.epochs}  loss={mean_loss:.4f}")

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

    config = TransRConfig(embedding_dim=50, relation_dim=50, margin=1.0, epochs=50, batch_size=128)
    model, history = train_transr(train, kg, config)

    print(f"Final train loss: {history[-1]:.4f}")
    print("Entity embedding shape:", model.get_entity_embeddings().shape)
    print("Relation embedding shape:", model.get_relation_embeddings().shape)
    print("Projection matrices shape:", model.get_projection_matrices().shape)