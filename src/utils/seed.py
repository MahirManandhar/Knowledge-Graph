"""
utils/seed.py

One place to seed every source of randomness we use (Python's `random`,
numpy, torch) so runs are reproducible. Call this once at the top of any
script before generating walks, splitting data, or training a model.
"""

import random

import numpy as np
import torch


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)