"""
visualization/graph_plot_3d.py

Interactive 3D spring/force-directed layout of the knowledge graph, node
color grouped by "entity type" and labelled on hover. Uses networkx to
compute the 3D layout and plotly for interactive rendering (rotate/zoom/
hover), which is far more useful than a static image for exploring a
new graph.

Entity "type" isn't an explicit column in loader.py's CSV (only head,
relation, tail), so by default we infer a type per entity from a naming
convention prefix if one exists (e.g. "Crop:Wheat" -> "Crop",
"fertilizer_urea" -> "fertilizer"). If your entity names don't follow a
prefix convention, pass your own `entity_types: Dict[str, str]` (e.g.
derived from a separate metadata file) and it will be used instead.
"""

import re
from collections import defaultdict
from typing import Dict, List, Optional

import networkx as nx
import plotly.graph_objects as go

from graph.graph import KnowledgeGraph
from preprocessing.encoder import Encoding

_PREFIX_SPLIT = re.compile(r"[:_\-]")


def infer_entity_type(name: str) -> str:
    """Heuristic: the text before the first ':', '_', or '-' in the entity
    name, title-cased. Falls back to 'entity' if there's no separator."""
    parts = _PREFIX_SPLIT.split(name, maxsplit=1)
    return parts[0].strip().title() if len(parts) > 1 else "Entity"


def plot_graph_3d(
    kg: KnowledgeGraph,
    enc: Encoding,
    entity_types: Optional[Dict[str, str]] = None,
    seed: int = 42,
    title: str = "Knowledge Graph (3D force layout)",
    save_path: Optional[str] = None,
) -> go.Figure:
    """
    Build a networkx graph from `kg`, compute a 3D spring layout, and
    render it interactively with plotly. Nodes are colored by
    `entity_types[name]` if provided, else by `infer_entity_type(name)`.
    """
    G = nx.Graph()
    for node_id in range(kg.num_entities):
        G.add_node(node_id)
    for h, neighbors in kg.undirected_adj.items():
        for t in neighbors:
            G.add_edge(h, t)

    pos = nx.spring_layout(G, dim=3, seed=seed)

    # --- assign a type + color per node ---
    types: List[str] = []
    for node_id in range(kg.num_entities):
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

    # --- edge trace (single trace, None-separated segments for speed) ---
    edge_x, edge_y, edge_z = [], [], []
    for h, t in G.edges():
        x0, y0, z0 = pos[h]
        x1, y1, z1 = pos[t]
        edge_x += [x0, x1, None]
        edge_y += [y0, y1, None]
        edge_z += [z0, z1, None]

    edge_trace = go.Scatter3d(
        x=edge_x, y=edge_y, z=edge_z,
        mode="lines",
        line=dict(color="rgba(150,150,150,0.4)", width=1),
        hoverinfo="none",
        showlegend=False,
    )

    # --- one node trace per type, so plotly gives us a legend for free ---
    node_traces = []
    nodes_by_type: Dict[str, List[int]] = defaultdict(list)
    for node_id, t in zip(range(kg.num_entities), types):
        nodes_by_type[t].append(node_id)

    for t in unique_types:
        ids = nodes_by_type[t]
        node_traces.append(
            go.Scatter3d(
                x=[pos[i][0] for i in ids],
                y=[pos[i][1] for i in ids],
                z=[pos[i][2] for i in ids],
                mode="markers",
                name=t,
                marker=dict(size=5, color=color_map[t], line=dict(width=0.5, color="white")),
                text=[enc.id2entity[i] for i in ids],
                hovertemplate="%{text}<extra>" + t + "</extra>",
            )
        )

    fig = go.Figure(data=[edge_trace] + node_traces)
    fig.update_layout(
        title=title,
        showlegend=True,
        scene=dict(
            xaxis=dict(showticklabels=False, title=""),
            yaxis=dict(showticklabels=False, title=""),
            zaxis=dict(showticklabels=False, title=""),
        ),
        margin=dict(l=0, r=0, b=0, t=40),
    )

    if save_path:
        fig.write_html(save_path)
        print(f"Saved interactive 3D graph to {save_path}")

    return fig


if __name__ == "__main__":
    from preprocessing.loader import load_triples
    from preprocessing.encoder import build_encoding, encode_triples

    triples = load_triples("../../data/agriculture_complete_synthetic_kg.csv")
    enc = build_encoding(triples)
    encoded = encode_triples(triples, enc)
    kg = KnowledgeGraph(encoded, enc.num_entities, enc.num_relations)

    fig = plot_graph_3d(kg, enc, save_path="../results/graph_3d.html")
    fig.show()