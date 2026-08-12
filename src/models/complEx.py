"""
complex_kge.py

ComplEx (Trouillon et al., 2016): "Complex Embeddings for Simple Link
Prediction".

Core idea: DistMult's bilinear score is always symmetric in h and t, so it
can't tell (Obama, presidentOf, USA) apart from (USA, presidentOf, Obama).
ComplEx fixes this by embedding entities and relations as *complex* vectors
h, r, t in C^k, and conjugating the tail in the score:

    f(h, r, t) = Re( sum_i h_i * r_i * conj(t_i) )

The conjugate is the only structural difference from DistMult, and it's
enough to break the h/t symmetry, so ComplEx recovers anti-symmetric and
inverse relations that DistMult cannot represent, while keeping DistMult's
ability to model symmetric and one-to-many relations.

Writing each complex number as a (real, imaginary) pair, h_i = a_h + i b_h
etc., the score expands to (see the research note, section 5.7):

    f(h, r, t) = sum_i [ a_h a_r a_t + a_h b_r b_t + b_h a_r b_t - b_h b_r a_t ]

That's exactly what's implemented below, using two ordinary real-valued
nn.Embedding tables per entity/relation (one for the real part, one for
the imaginary part) instead of an actual complex tensor type -- simpler to
train and identical numerically.

Higher score = more plausible (same convention as DistMult). We train with
the same flipped margin-based ranking loss:

    L = sum_{(h,r,t) in train} sum_{(h',r,t') corrupted}
            max(0, margin - f(h,r,t) + f(h',r,t'))

Implementation notes:
- Like DistMult, ComplEx doesn't rely on hard unit-norm renormalization;
  we use light L2 weight decay via the optimizer instead.
- Negative sampling reuses KnowledgeGraph.is_true_triple, identical to the
  other model files.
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
class ComplExConfig:
    embedding_dim: int = 3       # dimension k of the complex space C^k
    margin: float = 1.0
    learning_rate: float = 0.01
    weight_decay: float = 1e-5   # L2 regularization in place of hard normalization
    epochs: int = 100
    batch_size: int = 10
    seed: int = 42


class ComplEx(nn.Module):
    def __init__(self, num_entities: int, num_relations: int, config: ComplExConfig):
        super().__init__()
        self.config = config
        self.num_entities = num_entities
        self.num_relations = num_relations

        # real and imaginary parts stored as separate real-valued embedding tables
        self.entity_re = nn.Embedding(num_entities, config.embedding_dim)
        self.entity_im = nn.Embedding(num_entities, config.embedding_dim)
        self.relation_re = nn.Embedding(num_relations, config.embedding_dim)
        self.relation_im = nn.Embedding(num_relations, config.embedding_dim)

        bound = 6.0 / np.sqrt(config.embedding_dim)
        for emb in (self.entity_re, self.entity_im, self.relation_re, self.relation_im):
            nn.init.uniform_(emb.weight, -bound, bound)

    def score(self, h: torch.Tensor, r: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        """f(h,r,t) = Re(sum_i h_i r_i conj(t_i)). Higher = more plausible."""
        ah, bh = self.entity_re(h), self.entity_im(h)
        ar, br = self.relation_re(r), self.relation_im(r)
        at, bt = self.entity_re(t), self.entity_im(t)

        # Re(h * r * conj(t)) expanded -- see module docstring / research note 5.7
        return torch.sum(
            ah * ar * at + ah * br * bt + bh * ar * bt - bh * br * at,
            dim=1,
        )

    def forward(
        self,
        pos: torch.Tensor,   # (batch, 3) int tensor of (h, r, t)
        neg: torch.Tensor,   # (batch, 3) int tensor of corrupted (h, r, t)
    ) -> torch.Tensor:
        pos_score = self.score(pos[:, 0], pos[:, 1], pos[:, 2])
        neg_score = self.score(neg[:, 0], neg[:, 1], neg[:, 2])
        # higher score = better, same flipped convention as DistMult
        loss = F.relu(self.config.margin - pos_score + neg_score)
        return loss.mean()

    def get_entity_embeddings(self) -> np.ndarray:
        """Returns complex entity embeddings as a (num_entities, dim) complex64 array."""
        re = self.entity_re.weight.detach().cpu().numpy()
        im = self.entity_im.weight.detach().cpu().numpy()
        return re + 1j * im

    def get_relation_embeddings(self) -> np.ndarray:
        """Returns complex relation embeddings as a (num_relations, dim) complex64 array."""
        re = self.relation_re.weight.detach().cpu().numpy()
        im = self.relation_im.weight.detach().cpu().numpy()
        return re + 1j * im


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


def train_complex(
    triples: List[EncodedTriple],
    kg: KnowledgeGraph,
    config: ComplExConfig = ComplExConfig(),
    verbose: bool = True,
) -> Tuple[ComplEx, List[float]]:
    """
    Train ComplEx on `triples` (typically the train split from splitter.py).
    Returns the trained model and a list of per-epoch mean loss (for
    visualization/loss_plot.py).
    """
    torch.manual_seed(config.seed)
    rng = np.random.default_rng(config.seed)

    model = ComplEx(kg.num_entities, kg.num_relations, config)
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
            print(f"[ComplEx] epoch {epoch:4d}/{config.epochs}  loss={mean_loss:.4f}")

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

    config = ComplExConfig(embedding_dim=50, margin=1.0, epochs=50, batch_size=128)
    model, history = train_complex(train, kg, config)

    print(f"Final train loss: {history[-1]:.4f}")
    print("Entity embedding shape:", model.get_entity_embeddings().shape)
    print("Relation embedding shape:", model.get_relation_embeddings().shape)