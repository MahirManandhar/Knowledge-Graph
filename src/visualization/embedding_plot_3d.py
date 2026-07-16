"""
visualization/embedding_plot_3d.py

Reduces learned entity embeddings (from either TransE or Node2Vec — both
just save an (num_entities, dim) numpy matrix) to 3 dimensions via PCA and
renders an interactive labelled 3D scatter with plotly. Grouped/colored by
entity type using the same heuristic as graph_plot_3d.py, so the two plots
are visually comparable (does the embedding space cluster the same way
the raw graph structure does?).
"""

from collections import defaultdict
from typing import Dict, List, Optional

import numpy as np
import plotly.graph_objects as go
from sklearn.decomposition import PCA

from preprocessing.encoder import Encoding
from visualization.graph_plot_3d import infer_entity_type


def plot_embeddings_3d(
    embeddings: np.ndarray,
    enc: Encoding,
    entity_types: Optional[Dict[str, str]] = None,
    title: str = "Entity Embeddings (PCA -> 3D)",
    save_path: Optional[str] = None,
) -> go.Figure:
    """
    embeddings: (num_entities, dim) matrix, row i = embedding for entity id i
                (as produced by TransE.get_entity_embeddings() or
                Node2Vec.get_all_embeddings()).
    """
    num_entities = embeddings.shape[0]
    assert num_entities == enc.num_entities, (
        f"embeddings has {num_entities} rows but encoding has {enc.num_entities} entities"
    )

    pca = PCA(n_components=3, random_state=42)
    coords = pca.fit_transform(embeddings)
    explained = pca.explained_variance_ratio_
    print(f"PCA explained variance: PC1={explained[0]:.1%} PC2={explained[1]:.1%} PC3={explained[2]:.1%}")

    types: List[str] = []
    for node_id in range(num_entities):
        name = enc.id2entity[node_id]
        if entity_types and name in entity_types:
            types.append(entity_types[name])
        else:
            types.append(infer_entity_type(name))

    unique_types = sorted(set(types))
    palette = [
        "#636EFA", "#EF553B", "#00CC96", "#AB63FA", "#FFA15A",
        "#19D3F3", "#FF6692", "#B6E880", "#FF97FF", "#FECB52",
    ]
    color_map = {t: palette[i % len(palette)] for i, t in enumerate(unique_types)}

    nodes_by_type: Dict[str, List[int]] = defaultdict(list)
    for node_id, t in zip(range(num_entities), types):
        nodes_by_type[t].append(node_id)

    traces = []
    for t in unique_types:
        ids = nodes_by_type[t]
        traces.append(
            go.Scatter3d(
                x=coords[ids, 0], y=coords[ids, 1], z=coords[ids, 2],
                mode="markers",
                name=t,
                marker=dict(size=5, color=color_map[t], line=dict(width=0.5, color="white")),
                text=[enc.id2entity[i] for i in ids],
                hovertemplate="%{text}<extra>" + t + "</extra>",
            )
        )

    fig = go.Figure(data=traces)
    fig.update_layout(
        title=title,
        showlegend=True,
        scene=dict(
            xaxis_title=f"PC1 ({explained[0]:.1%})",
            yaxis_title=f"PC2 ({explained[1]:.1%})",
            zaxis_title=f"PC3 ({explained[2]:.1%})",
        ),
        margin=dict(l=0, r=0, b=0, t=40),
    )

    if save_path:
        fig.write_html(save_path)
        print(f"Saved interactive embedding plot to {save_path}")

    return fig


if __name__ == "__main__":
    from preprocessing.loader import load_triples
    from preprocessing.encoder import build_encoding, encode_triples
    from utils.io import load_embeddings

    triples = load_triples("../../data/agriculture_complete_synthetic_kg.csv")
    enc = build_encoding(triples)
    _ = encode_triples(triples, enc)

    # Point at whichever embeddings you want to inspect:
    embeddings = load_embeddings("../results/transe_entity_embeddings.npy")
    # embeddings = load_embeddings("../results/node2vec_embeddings.npy")

    fig = plot_embeddings_3d(embeddings, enc, title="TransE Entity Embeddings", save_path="../results/transe_embeddings_3d.html")
    fig.show()