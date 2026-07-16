"""
visualization/loss_plot.py

Plain 2D training loss curve(s) — matplotlib is the right tool here (no
reason for 3D on a single scalar-over-time series).
"""

from pathlib import Path
from typing import Dict, List, Optional

import matplotlib.pyplot as plt


def plot_loss(
    history: List[float],
    title: str = "Training Loss",
    save_path: Optional[str] = None,
    show: bool = True,
) -> None:
    """Plot a single loss curve (e.g. TransE's per-epoch mean loss)."""
    plot_losses({title: history}, title=title, save_path=save_path, show=show)


def plot_losses(
    histories: Dict[str, List[float]],
    title: str = "Training Loss",
    save_path: Optional[str] = None,
    show: bool = True,
) -> None:
    """Plot one or more named loss curves on the same axes, e.g. to compare
    different hyperparameter runs."""
    fig, ax = plt.subplots(figsize=(8, 5))

    for label, values in histories.items():
        epochs = range(1, len(values) + 1)
        ax.plot(epochs, values, label=label, linewidth=2)

    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    ax.set_title(title)
    ax.grid(alpha=0.3)
    if len(histories) > 1:
        ax.legend()

    fig.tight_layout()

    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=150)
        print(f"Saved loss plot to {save_path}")

    if show:
        plt.show()
    plt.close(fig)


if __name__ == "__main__":
    from utils.io import load_json

    data = load_json("../results/transe_training.json")
    plot_loss(
        data["loss_history"],
        title="TransE Training Loss",
        save_path="../results/transe_loss.png",
        show=False,
    )