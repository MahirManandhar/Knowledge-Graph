"""
trainer.py

Top-level orchestration script: runs the full pipeline end to end for
both models and saves every artifact the visualization/ scripts and
notebooks need.

Pipeline:
  1. Load raw triples from CSV, build the entity/relation encoding.
  2. Build the KnowledgeGraph (adjacency + true-triple lookup).
  3. Split into train/val/test (every entity/relation guaranteed in train).
  4. Train TransE on the train split; evaluate filtered MRR/Hits@k on test.
  5. Generate Node2Vec random walks over the full graph and train skip-gram
     embeddings (Node2Vec is unsupervised/structural, so it uses the whole
     graph rather than the train-only split).
  6. Save entity/relation encoding, both embedding matrices, TransE loss
     history, and TransE test metrics under `results/`.

Run with:  python -m training.trainer   (from inside src/)
"""

from dataclasses import asdict
from pathlib import Path
from typing import Optional

from graph.graph import KnowledgeGraph
from graph.random_walk import generate_walks
from models.node2vec import Node2VecConfig, train_node2vec
from models.transe import TransE, TransEConfig, train_transe
from preprocessing.encoder import build_encoding, encode_triples
from preprocessing.loader import load_triples
from preprocessing.splitter import split_triples
from training.evaluator import evaluate
from utils.io import ensure_dir, save_embeddings, save_json
from utils.seed import set_seed


def run(
    csv_path: str = "../data/agriculture_complete_synthetic_kg.csv",
    results_dir: str = "../results",
    transe_config: Optional[TransEConfig] = None,
    node2vec_config: Optional[Node2VecConfig] = None,
    num_walks: int = 10,
    walk_length: int = 20,
    walk_p: float = 1.0,
    walk_q: float = 1.0,
    seed: int = 42,
) -> None:
    set_seed(seed)
    transe_config = transe_config or TransEConfig(seed=seed)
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

    # --- 3. TransE --------------------------------------------------------
    print("\nTraining TransE...")
    transe_model, loss_history = train_transe(train, kg, transe_config)
    save_json({"loss_history": loss_history, "config": asdict(transe_config)},
              str(out / "transe_training.json"))
    save_embeddings(transe_model.get_entity_embeddings(), str(out / "transe_entity_embeddings.npy"))
    save_embeddings(transe_model.get_relation_embeddings(), str(out / "transe_relation_embeddings.npy"))

    print("Evaluating TransE on test set...")
    metrics = evaluate(transe_model, test, kg, verbose=False)
    print(f"  {metrics}")
    save_json(metrics.as_dict(), str(out / "transe_test_metrics.json"))

    # --- 4. Node2Vec --------------------------------------------------
    print("\nGenerating random walks for Node2Vec...")
    walks = generate_walks(kg, num_walks=num_walks, walk_length=walk_length, p=walk_p, q=walk_q, seed=seed)
    print(f"  {len(walks)} walks generated")

    print("Training Node2Vec...")
    n2v_model = train_node2vec(walks, enc.num_entities, node2vec_config)
    save_embeddings(n2v_model.get_all_embeddings(), str(out / "node2vec_embeddings.npy"))

    print(f"\nAll artifacts saved to {out.resolve()}")


if __name__ == "__main__":
    run()