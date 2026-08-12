"""
main.py

Single entry point that runs the entire pipeline end to end:

    load CSV -> encode -> build graph -> split
        -> train every selected KGE model (default: TransE, TransR,
           DistMult, ComplEx) -> evaluate each (MRR/Hits@k)
        -> generate walks -> train Node2Vec
        -> save all artifacts to results/
        -> generate a loss curve + 3D embedding plot per KGE model,
           one 3D graph plot, and a Node2Vec 3D embedding plot

Run from inside src/:

    python main.py                              # trains all 4 KGE models
    python main.py --models transe distmult      # just these two
    python main.py --epochs 100 --num-walks 20
    python main.py --skip-viz                    # just train + evaluate, no plots

Everything is also usable independently (import from training.trainer,
visualization.*, etc.) -- this script just wires the default end-to-end
run together so you don't have to call each piece by hand.

Note: ComplEx's embeddings are complex-valued (see
models/complex_kge.py:get_entity_embeddings), while
visualization.embedding_plot_3d.plot_embeddings_3d expects real-valued
arrays. If you add ComplEx to --models with --skip-viz *not* set, either
extend plot_embeddings_3d to accept complex input (e.g. plot real/imag
parts separately, or just the real part) or skip ComplEx in this script's
plotting loop.
"""

import argparse

from graph.graph import KnowledgeGraph
from models.node2vec import Node2VecConfig
from models.registry import MODEL_REGISTRY, MODEL_NAMES
from preprocessing.encoder import build_encoding, encode_triples
from preprocessing.loader import load_triples
from training.trainer import run as train_all
from utils.io import load_embeddings, load_json
from visualization.embedding_plot_3d import plot_embeddings_3d
from visualization.graph_plot_3d import plot_graph_3d
from visualization.loss_plot import plot_loss


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run the full KG embedding pipeline.")
    p.add_argument("--csv", default="../data/agriculture_complete_synthetic_kg.csv")
    p.add_argument("--results-dir", default="../results")
    p.add_argument("--seed", type=int, default=42)

    p.add_argument(
        "--models",
        nargs="+",
        choices=MODEL_NAMES,
        default=MODEL_NAMES,
        help=f"Which KGE model(s) to train/evaluate (default: all of {MODEL_NAMES})",
    )

    p.add_argument("--embedding-dim", type=int, default=3, help="Entity embedding dim, applies to every model")
    p.add_argument("--relation-dim", type=int, default=3, help="TransR relation/projection dim (TransR only)")
    p.add_argument("--epochs", type=int, default=100, help="KGE epochs, applies to every selected model")
    p.add_argument("--margin", type=float, default=1.0)
    p.add_argument("--batch-size", type=int, default=10)

    p.add_argument("--num-walks", type=int, default=10)
    p.add_argument("--walk-length", type=int, default=20)
    p.add_argument("--p", type=float, default=1.0, help="Node2Vec return parameter")
    p.add_argument("--q", type=float, default=1.0, help="Node2Vec in-out parameter")
    p.add_argument("--n2v-epochs", type=int, default=5, help="Node2Vec skip-gram epochs")

    p.add_argument("--skip-viz", action="store_true", help="Train/evaluate only, skip plots")
    return p.parse_args()


def _build_model_configs(args: argparse.Namespace) -> dict:
    """One Config instance per selected model, sharing the CLI-level
    hyperparameters that apply to it. TransR additionally gets
    --relation-dim; every model gets --embedding-dim, --margin, --epochs,
    --batch-size, --seed (unused fields are simply ignored by dataclasses
    that don't have them, e.g. DistMult/ComplEx have no `norm` field)."""
    configs = {}
    for name in args.models:
        spec = MODEL_REGISTRY[name]
        kwargs = dict(
            embedding_dim=args.embedding_dim,
            margin=args.margin,
            epochs=args.epochs,
            batch_size=args.batch_size,
            seed=args.seed,
        )
        if name == "transr":
            kwargs["relation_dim"] = args.relation_dim
        configs[name] = spec.config_cls(**kwargs)
    return configs


def main() -> None:
    args = parse_args()

    model_configs = _build_model_configs(args)
    node2vec_config = Node2VecConfig(
        embedding_dim=args.embedding_dim,
        epochs=args.n2v_epochs,
        seed=args.seed,
    )

    # --- train + evaluate every selected model, save all artifacts ---
    train_all(
        csv_path=args.csv,
        results_dir=args.results_dir,
        model_names=args.models,
        model_configs=model_configs,
        node2vec_config=node2vec_config,
        num_walks=args.num_walks,
        walk_length=args.walk_length,
        walk_p=args.p,
        walk_q=args.q,
        seed=args.seed,
    )

    if args.skip_viz:
        print("\n--skip-viz set, done.")
        return

    # --- reload what's needed for plotting ---
    print("\nGenerating visualizations...")
    triples = load_triples(args.csv)
    enc = build_encoding(triples)
    encoded = encode_triples(triples, enc)
    kg = KnowledgeGraph(encoded, enc.num_entities, enc.num_relations)

    plot_graph_3d(kg, enc, save_path=f"{args.results_dir}/graph_3d.html")

    for name in args.models:
        spec = MODEL_REGISTRY[name]

        loss_data = load_json(f"{args.results_dir}/{spec.name}_training.json")
        plot_loss(
            loss_data["loss_history"],
            title=f"{spec.display_name} Training Loss",
            save_path=f"{args.results_dir}/{spec.name}_loss.png",
            show=False,
        )

        if name == "complex":
            # complex64 embeddings -- plot_embeddings_3d expects real-valued
            # input, see module docstring above. Skip until that's handled.
            print("  (skipping 3D embedding plot for ComplEx -- embeddings are complex-valued)")
            continue

        entity_embeddings = load_embeddings(f"{args.results_dir}/{spec.name}_entity_embeddings.npy")
        plot_embeddings_3d(
            entity_embeddings, enc,
            title=f"{spec.display_name} Entity Embeddings",
            save_path=f"{args.results_dir}/{spec.name}_embeddings_3d.html",
        )

    node2vec_embeddings = load_embeddings(f"{args.results_dir}/node2vec_embeddings.npy")
    plot_embeddings_3d(
        node2vec_embeddings, enc,
        title="Node2Vec Entity Embeddings",
        save_path=f"{args.results_dir}/node2vec_embeddings_3d.html",
    )

    print(f"\nDone. All artifacts + plots are in {args.results_dir}/")


if __name__ == "__main__":
    main()