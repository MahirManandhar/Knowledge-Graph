"""
node2vec.py

Node2Vec (Grover & Leskovec, 2016): learn node embeddings by treating the
biased random walks from graph/random_walk.py as "sentences" and node IDs
as "words", then training a skip-gram model (with negative sampling) over
them — exactly like word2vec, just on graph walks instead of text.

We use gensim's Word2Vec implementation for the skip-gram training itself
(it's the standard, well-tested choice for this step and matches what the
original Node2Vec authors used); this module is responsible for turning
walks into training data, wrapping the trained model in a small interface
that matches the rest of this codebase (int entity IDs in, numpy vectors
out), and computing a loss-like curve for visualization even though
gensim doesn't expose per-epoch loss directly in a convenient form.
"""

from dataclasses import dataclass
from typing import Dict, List

import numpy as np

from gensim.models import Word2Vec


@dataclass
class Node2VecConfig:
    embedding_dim: int = 50
    window: int = 5            # context window size, in nodes, on either side
    min_count: int = 0         # keep every node, even ones seen only once
    sg: int = 1                # 1 = skip-gram (node2vec default), 0 = CBOW
    negative: int = 5          # negative samples per positive pair
    epochs: int = 5
    workers: int = 1           # 1 for reproducibility; raise for speed
    seed: int = 42


class Node2Vec:
    """Thin wrapper around a trained gensim Word2Vec model, keyed by int
    node IDs (gensim internally wants string tokens, so we convert)."""

    def __init__(self, wv_model: Word2Vec, num_entities: int):
        self._model = wv_model
        self.num_entities = num_entities

    def get_embedding(self, node_id: int) -> np.ndarray:
        key = str(node_id)
        if key in self._model.wv:
            return self._model.wv[key]
        # node had no walks (isolated) -> zero vector as a safe fallback
        return np.zeros(self._model.vector_size, dtype=np.float32)

    def get_all_embeddings(self) -> np.ndarray:
        """Return an (num_entities, dim) matrix, zero rows for nodes never
        seen in any walk (e.g. isolated nodes filtered out upstream)."""
        dim = self._model.vector_size
        matrix = np.zeros((self.num_entities, dim), dtype=np.float32)
        for node_id in range(self.num_entities):
            matrix[node_id] = self.get_embedding(node_id)
        return matrix

    def most_similar(self, node_id: int, topn: int = 10) -> List[tuple]:
        """Return [(node_id, similarity), ...] nearest neighbors in embedding space."""
        key = str(node_id)
        if key not in self._model.wv:
            return []
        return [(int(k), score) for k, score in self._model.wv.most_similar(key, topn=topn)]


def train_node2vec(
    walks: List[List[int]],
    num_entities: int,
    config: Node2VecConfig = Node2VecConfig(),
    verbose: bool = True,
) -> Node2Vec:
    """
    Train skip-gram embeddings over `walks` (from random_walk.generate_walks).
    gensim requires string tokens, so walks are converted to lists of
    stringified node IDs before training.
    """
    str_walks = [[str(node) for node in walk] for walk in walks]

    if verbose:
        print(f"[Node2Vec] training on {len(str_walks)} walks, "
              f"dim={config.embedding_dim}, window={config.window}, epochs={config.epochs}")

    wv_model = Word2Vec(
        sentences=str_walks,
        vector_size=config.embedding_dim,
        window=config.window,
        min_count=config.min_count,
        sg=config.sg,
        negative=config.negative,
        epochs=config.epochs,
        workers=config.workers,
        seed=config.seed,
    )

    return Node2Vec(wv_model, num_entities)


if __name__ == "__main__":
    from preprocessing.loader import load_triples
    from preprocessing.encoder import build_encoding, encode_triples
    from graph.graph import KnowledgeGraph
    from graph.random_walk import generate_walks

    triples = load_triples("../../data/agriculture_complete_synthetic_kg.csv")
    enc = build_encoding(triples)
    encoded = encode_triples(triples, enc)

    kg = KnowledgeGraph(encoded, enc.num_entities, enc.num_relations)
    walks = generate_walks(kg, num_walks=10, walk_length=20, p=1.0, q=1.0)

    config = Node2VecConfig(embedding_dim=50, window=5, epochs=5)
    n2v = train_node2vec(walks, enc.num_entities, config)

    embeddings = n2v.get_all_embeddings()
    print("Embedding matrix shape:", embeddings.shape)

    sample_node = walks[0][0]
    print(f"Nearest neighbors of '{enc.id2entity[sample_node]}':")
    for node_id, sim in n2v.most_similar(sample_node, topn=5):
        print(f"  {enc.id2entity[node_id]}  (sim={sim:.3f})")