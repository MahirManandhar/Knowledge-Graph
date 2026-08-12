"""
registry.py  (models/registry.py)

Central registry of all trainable KGE models so trainer.py, main.py, and
any notebooks/scripts can loop over "every model we have" instead of
hardcoding each one by name.

Each entry records:
  - the model's Config dataclass
  - its train_* function: (triples, kg, config, verbose=True) -> (model, history)
  - `higher_is_better`: the model's score convention. TransE and TransR
    score with a *distance* (lower = more plausible); DistMult and ComplEx
    score with a bilinear/trilinear *compatibility* value (higher = more
    plausible). evaluator.evaluate() needs this to know which direction to
    sort candidates in when computing filtered ranks.

Add a new model by importing it here and adding one line to MODEL_REGISTRY
-- trainer.py, main.py, and evaluator.py all pick it up automatically.
"""

from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Tuple

from graph.graph import KnowledgeGraph
from preprocessing.encoder import EncodedTriple

from models.transe import TransEConfig, train_transe
from models.transr import TransRConfig, train_transr
from models.distMult import DistMultConfig, train_distmult
from models.complEx import ComplExConfig, train_complex


TrainFn = Callable[..., Tuple[Any, List[float]]]


@dataclass(frozen=True)
class ModelSpec:
    name: str               # short key, also used as the results/ filename prefix
    display_name: str       # for log messages / plot titles
    config_cls: type
    train_fn: TrainFn
    higher_is_better: bool  # True: DistMult/ComplEx (compatibility score). False: TransE/TransR (distance)


MODEL_REGISTRY: Dict[str, ModelSpec] = {
    "transe": ModelSpec("transe", "TransE", TransEConfig, train_transe, higher_is_better=False),
    "transr": ModelSpec("transr", "TransR", TransRConfig, train_transr, higher_is_better=False),
    "distmult": ModelSpec("distmult", "DistMult", DistMultConfig, train_distmult, higher_is_better=True),
    "complex": ModelSpec("complex", "ComplEx", ComplExConfig, train_complex, higher_is_better=True),
}

# stable ordering for CLI choices / default "train everything" runs
MODEL_NAMES: List[str] = ["transe", "transr", "distmult", "complex"]