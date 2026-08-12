"""
trainer.py

Top-level orchestration script: runs the full pipeline end to end for
every KGE model registered in models.registry.MODEL_REGISTRY (TransE,
TransR, DistMult, ComplEx) plus Node2Vec, and saves every artifact the
visualization/ scripts and notebooks need.

Pipeline:
  1. Load raw triples from CSV, build the entity/relation encoding.
  2. Build the KnowledgeGraph (adjacency + true-triple lookup).
  3. Split into train/val/test (every entity/relation guaranteed in train).
  4. For each selected KGE model: train on the train split, evaluate
     filtered MRR/Hits@k on test using that model's own score convention
     (models.registry.ModelSpec.higher_is_better), and save its loss
     history, entity/relation embeddings, and test metrics under
     `results/<model_name>_*`.
  5. Generate Node2Vec random walks over the full graph and train skip-gram
     embeddings (Node2Vec is unsupervised/structural, so it uses the whole
     graph rather than the train-only split).

Run with:  python -m training.trainer   (from inside src/, trains all 4 KGE models)

To train/evaluate only a subset of models, pass `model_names`, e.g.:
    run(model_names=["transe", "distmult"])

To override hyperparameters per model, pass `model_configs`, e.g.:
    run(model_configs={"transr": TransRConfig(embedding_dim=50, relation_dim=20)})
Any model not given an explicit config falls back to its registered
Config dataclass's defaults (with `seed` set to match `seed=`).
"""

from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, List, Optional

from graph.graph import KnowledgeGraph
from graph.random_walk import generate_walks
from models.node2vec import Node2VecConfig, train_node2vec
from models.registry import MODEL_REGISTRY, MODEL_NAMES
from preprocessing.encoder import build_encoding, encode_triples
from preprocessing.loader import load_triples
from preprocessing.splitter import split_triples
from training.evaluator import evaluate
from utils.io import ensure_dir, save_embeddings, save_json
from utils.seed import set_seed


def run(
    csv_path: str = "../data/agriculture_complete_synthetic_kg.csv",
    results_dir: str = "../results",
    model_names: Optional[List[str]] = None,
    model_configs: Optional[Dict[str, Any]] = None,
    node2vec_config: Optional[Node2VecConfig] = None,
    num_walks: int = 10,
    walk_length: int = 20,
    walk_p: float = 1.0,
    walk_q: float = 1.0,
    seed: int = 42,
) -> Dict[str, Any]:
    """
    Returns a dict keyed by model name (plus "node2vec"), each holding the
    in-memory trained model / loss history / EvalMetrics, in case a caller
    wants those directly instead of re-loading them from `results_dir`
    (main.py's visualization step re-loads from disk instead, so that it
    still works if you only run evaluator/trainer separately).
    """
    set_seed(seed)
    model_names = model_names or MODEL_NAMES
    unknown = set(model_names) - set(MODEL_REGISTRY)
    if unknown:
        raise ValueError(f"Unknown model name(s): {sorted(unknown)}. Known: {MODEL_NAMES}")

    model_configs = model_configs or {}
    node2vec_config = node2vec_config or Node2VecConfig(seed=seed)

    out = ensure_dir(results_dir)

    # --- 1. Load + encode ---------------------------------------------
    print("Loading triples...")
    triples = load_triples(csv_path)
    enc = build_encoding(triples)
    encoded = encode_triples(triples, enc)
    print(f"  {len(encoded)} triples, {enc.num_entities} entities, {enc.num_relations} relations")

    save_json(
        {"entity2id": enc.entity2id, "relation2id": enc.relation2id},
        str(out / "encoding.json"),
    )

    # --- 2. Graph + split ------------------------------------------------
    kg = KnowledgeGraph(encoded, enc.num_entities, enc.num_relations)
    train, val, test = split_triples(encoded)
    print(f"  train={len(train)}  val={len(val)}  test={len(test)}")

    isolated = kg.isolated_nodes()
    if isolated:
        print(f"  warning: {len(isolated)} isolated node(s), no walks possible for these")

    # --- 3. KGE models (TransE, TransR, DistMult, ComplEx, ...) ----------
    results: Dict[str, Any] = {}
    for name in model_names:
        spec = MODEL_REGISTRY[name]
        config = model_configs.get(name) or spec.config_cls(seed=seed)

        print(f"\nTraining {spec.display_name}...")
        model, loss_history = spec.train_fn(train, kg, config)
        save_json(
            {"loss_history": loss_history, "config": asdict(config)},
            str(out / f"{spec.name}_training.json"),
        )
        save_embeddings(model.get_entity_embeddings(), str(out / f"{spec.name}_entity_embeddings.npy"))
        save_embeddings(model.get_relation_embeddings(), str(out / f"{spec.name}_relation_embeddings.npy"))

        print(f"Evaluating {spec.display_name} on test set...")
        metrics = evaluate(model, test, kg, higher_is_better=spec.higher_is_better, verbose=False)
        print(f"  {metrics}")
        save_json(metrics.as_dict(), str(out / f"{spec.name}_test_metrics.json"))

        results[name] = {"model": model, "history": loss_history, "metrics": metrics}

    # --- 4. Node2Vec --------------------------------------------------
    print("\nGenerating random walks for Node2Vec...")
    walks = generate_walks(kg, num_walks=num_walks, walk_length=walk_length, p=walk_p, q=walk_q, seed=seed)
    print(f"  {len(walks)} walks generated")

    print("Training Node2Vec...")
    n2v_model = train_node2vec(walks, enc.num_entities, node2vec_config)
    save_embeddings(n2v_model.get_all_embeddings(), str(out / "node2vec_embeddings.npy"))
    results["node2vec"] = {"model": n2v_model}

    print(f"\nAll artifacts saved to {out.resolve()}")
    return results


if __name__ == "__main__":
    run()