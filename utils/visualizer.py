"""
utils/visualizer.py
--------------------
All visualisation routines for the project.

Plots produced:
  1. training_curves.png  — loss & F1 over epochs (dual y-axis)
  2. tsne_embeddings.png  — 2-D TSNE/PCA of final GNN user embeddings
  3. user_distributions.png — rating-count & mean-rating distributions
  4. confusion_matrix.png — normalised confusion matrix heatmap
  5. roc_curve.png        — ROC curve with AUC annotation
"""

import logging
import inspect
from pathlib import Path
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")   # non-interactive backend (safe for servers)
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.metrics import roc_curve, auc

logger = logging.getLogger(__name__)

# ── Shared style ──────────────────────────────────────────────────────────────
plt.rcParams.update({
    "figure.facecolor": "#0d1117",
    "axes.facecolor":   "#161b22",
    "axes.edgecolor":   "#30363d",
    "axes.labelcolor":  "#c9d1d9",
    "xtick.color":      "#8b949e",
    "ytick.color":      "#8b949e",
    "text.color":       "#c9d1d9",
    "grid.color":       "#21262d",
    "grid.linestyle":   "--",
    "font.family":      "DejaVu Sans",
    "legend.facecolor": "#161b22",
    "legend.edgecolor": "#30363d",
})

FAKE_COLOR = "#f78166"   # red-ish
REAL_COLOR = "#56d364"   # green-ish


def _prepare_plot_path(cfg: dict, filename: str) -> tuple[Path, int]:
    """Create the plot directory and return the target path plus DPI."""
    save_path = Path(cfg["visualization"]["plots_dir"]) / filename
    save_path.parent.mkdir(parents=True, exist_ok=True)
    dpi = cfg["visualization"].get("dpi", 150)
    return save_path, dpi


def plot_training_curves(
    history: Dict[str, List[float]],
    cfg: dict,
    filename: str = "training_curves.png",
) -> None:
    """
    Plot training & validation loss alongside F1-score over epochs.

    Parameters
    ----------
    history : dict
        Keys: 'train_loss', 'val_loss', 'val_f1', 'val_acc' (lists).
    cfg : dict
    filename : str
    """
    save_path, dpi = _prepare_plot_path(cfg, filename)

    epochs = range(1, len(history["train_loss"]) + 1)

    fig, ax1 = plt.subplots(figsize=(10, 5))
    ax2 = ax1.twinx()

    ax1.plot(epochs, history["train_loss"], color="#79c0ff", linewidth=2,
             label="Train Loss", alpha=0.9)
    ax1.plot(epochs, history["val_loss"],   color="#d2a8ff", linewidth=2,
             label="Val Loss",   alpha=0.9)
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Loss")
    ax1.grid(True, alpha=0.3)

    ax2.plot(epochs, history["val_f1"],  color=FAKE_COLOR, linewidth=2,
             linestyle="--", label="Val F1",  alpha=0.9)
    ax2.plot(epochs, history["val_acc"], color=REAL_COLOR, linewidth=2,
             linestyle="--", label="Val Acc", alpha=0.9)
    ax2.set_ylabel("Score")
    ax2.set_ylim(0, 1.05)

    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc="center right")

    fig.suptitle("Training Curves — Shilling Attack Detection", fontsize=14, fontweight="bold")
    plt.tight_layout()
    plt.savefig(save_path, dpi=dpi, bbox_inches="tight")
    plt.close()
    logger.info("Saved training curves → %s", save_path)


def plot_embeddings(
    embeddings: np.ndarray,
    labels: np.ndarray,
    cfg: dict,
    filename: str = "embeddings.png",
) -> None:
    """
    Reduce embeddings to 2-D (TSNE or PCA) and scatter-plot real vs fake users.

    Parameters
    ----------
    embeddings : np.ndarray  [n_users, D]
    labels     : np.ndarray  [n_users]  — 0/1
    cfg        : dict
    filename   : str
    """
    method = cfg["visualization"].get("embedding_method", "tsne").lower()
    save_path, dpi = _prepare_plot_path(cfg, filename)

    logger.info("Computing 2-D %s projection of %d user embeddings …", method.upper(), len(embeddings))

    if len(embeddings) < 2:
        logger.warning("Skipping embedding plot: need at least 2 embeddings, got %d.", len(embeddings))
        return

    if method == "tsne" and len(embeddings) >= 3:
        perplexity = cfg["visualization"].get("tsne_perplexity", 30)
        perplexity = max(1, min(perplexity, len(embeddings) - 1))
        tsne_kwargs = {
            "n_components": 2,
            "perplexity": perplexity,
            "random_state": 42,
        }
        tsne_params = inspect.signature(TSNE.__init__).parameters
        if "max_iter" in tsne_params:
            tsne_kwargs["max_iter"] = 1000
        else:
            tsne_kwargs["n_iter"] = 1000
        reducer = TSNE(**tsne_kwargs)
    else:
        if method == "tsne":
            logger.info("Falling back to PCA for embedding plot because only %d samples are available.", len(embeddings))
        reducer = PCA(n_components=2, random_state=42)

    coords = reducer.fit_transform(embeddings)

    fig, ax = plt.subplots(figsize=(9, 7))
    for label, color, name in [(0, REAL_COLOR, "Real Users"), (1, FAKE_COLOR, "Fake Users")]:
        mask = labels == label
        ax.scatter(
            coords[mask, 0], coords[mask, 1],
            c=color, s=18, alpha=0.7, label=f"{name} (n={mask.sum()})", rasterized=True,
        )

    ax.set_title(f"{method.upper()} Embedding Visualisation", fontsize=14, fontweight="bold")
    ax.set_xlabel(f"{method.upper()}-1")
    ax.set_ylabel(f"{method.upper()}-2")
    ax.legend(markerscale=2)
    ax.grid(True, alpha=0.2)

    plt.tight_layout()
    plt.savefig(save_path, dpi=dpi, bbox_inches="tight")
    plt.close()
    logger.info("Saved embedding plot → %s", save_path)


def plot_user_distributions(
    ratings_df: pd.DataFrame,
    labels: np.ndarray,
    cfg: dict,
    filename: str = "user_distributions.png",
) -> None:
    """
    Side-by-side distribution plots: rating counts and mean ratings for
    real vs fake users.
    """
    save_path, dpi = _prepare_plot_path(cfg, filename)

    user_stats = ratings_df.groupby("user_id")["rating"].agg(["count", "mean"]).reset_index()
    user_stats["is_fake"] = labels[user_stats["user_id"].values]

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    fig.suptitle("Real vs Fake User Distributions", fontsize=14, fontweight="bold")

    for is_fake, color, name in [(0, REAL_COLOR, "Real"), (1, FAKE_COLOR, "Fake")]:
        subset = user_stats[user_stats["is_fake"] == is_fake]
        axes[0].hist(subset["count"], bins=40, alpha=0.7, color=color,
                     label=name, density=True)
        axes[1].hist(subset["mean"],  bins=40, alpha=0.7, color=color,
                     label=name, density=True)

    axes[0].set_title("Rating Count Distribution")
    axes[0].set_xlabel("# Ratings per User")
    axes[0].set_ylabel("Density")
    axes[0].legend()

    axes[1].set_title("Mean Rating Distribution")
    axes[1].set_xlabel("Mean Rating")
    axes[1].legend()

    for ax in axes:
        ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=dpi, bbox_inches="tight")
    plt.close()
    logger.info("Saved user distribution plot → %s", save_path)


def plot_confusion_matrix(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    cfg: dict,
    filename: str = "confusion_matrix.png",
) -> None:
    """Normalised confusion matrix heatmap."""
    save_path, dpi = _prepare_plot_path(cfg, filename)

    from sklearn.metrics import confusion_matrix
    cm = confusion_matrix(y_true, y_pred, normalize="true")

    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(
        cm, annot=True, fmt=".2f", cmap="Purples",
        xticklabels=["Real (0)", "Fake (1)"],
        yticklabels=["Real (0)", "Fake (1)"],
        ax=ax, linewidths=0.5,
    )
    ax.set_title("Confusion Matrix (Normalised)", fontsize=13, fontweight="bold")
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")

    plt.tight_layout()
    plt.savefig(save_path, dpi=dpi, bbox_inches="tight")
    plt.close()
    logger.info("Saved confusion matrix → %s", save_path)


def plot_roc_curve(
    y_true: np.ndarray,
    y_scores: np.ndarray,
    cfg: dict,
    filename: str = "roc_curve.png",
) -> None:
    """ROC curve with AUC annotation."""
    save_path, dpi = _prepare_plot_path(cfg, filename)

    unique_classes = np.unique(y_true)
    if len(unique_classes) < 2:
        logger.warning(
            "Skipping ROC curve: need both classes present in y_true, got %s.",
            unique_classes.tolist(),
        )
        return

    fpr, tpr, _ = roc_curve(y_true, y_scores)
    roc_auc = auc(fpr, tpr)

    fig, ax = plt.subplots(figsize=(7, 6))
    ax.plot(fpr, tpr, color="#79c0ff", linewidth=2,
            label=f"AUC = {roc_auc:.4f}")
    ax.plot([0, 1], [0, 1], "k--", linewidth=1, alpha=0.5, label="Random")
    ax.set_title("ROC Curve — Shilling Attacker Detection", fontsize=13, fontweight="bold")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.legend()
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=dpi, bbox_inches="tight")
    plt.close()
    logger.info("Saved ROC curve → %s", save_path)


def plot_experiment_comparison(
    sweep_results: List[Dict],
    cfg: dict,
    filename: str = "experiment_comparison.png",
) -> None:
    """Plot evaluation metrics across fake-ratio sweep runs."""
    if not sweep_results:
        logger.warning("Skipping experiment comparison plot: no sweep results provided.")
        return

    save_path, dpi = _prepare_plot_path(cfg, filename)
    df = pd.DataFrame(sweep_results).sort_values("fake_ratio")

    fig, ax = plt.subplots(figsize=(9, 6))
    for metric, color in [
        ("accuracy", REAL_COLOR),
        ("precision", "#79c0ff"),
        ("recall", "#ffa657"),
        ("f1", FAKE_COLOR),
        ("auc", "#d2a8ff"),
    ]:
        if metric in df.columns:
            ax.plot(df["fake_ratio"] * 100, df[metric], marker="o", linewidth=2, label=metric.upper(), color=color)

    ax.set_title("Performance Across Attack Intensities", fontsize=13, fontweight="bold")
    ax.set_xlabel("Fake User Ratio (%)")
    ax.set_ylabel("Score")
    ax.set_ylim(0, 1.05)
    ax.grid(True, alpha=0.3)
    ax.legend()

    plt.tight_layout()
    plt.savefig(save_path, dpi=dpi, bbox_inches="tight")
    plt.close()
    logger.info("Saved experiment comparison plot → %s", save_path)
