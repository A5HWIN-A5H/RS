"""
evaluate.py
-----------
Evaluation module for the trained GNN shilling-attack detector.

Exposes:
  - evaluate_model()        — full metrics on the test set
  - run_experiment_sweep()  — vary attack intensity (fake_ratio) and collect results
  - save_metrics_report()   — write detailed text report to disk
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from torch_geometric.data import Data

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────────────

@torch.no_grad()
def evaluate_model(
    model: nn.Module,
    data: Data,
    labels: np.ndarray,
    test_mask: torch.Tensor,
    device: torch.device,
) -> Dict:
    """
    Run the trained model on the test set and compute all metrics.

    Parameters
    ----------
    model     : nn.Module — loaded with best checkpoint weights
    data      : PyG Data
    labels    : np.ndarray [n_nodes]
    test_mask : BoolTensor [n_nodes]
    device    : torch.device

    Returns
    -------
    dict with keys:
      accuracy, precision, recall, f1, auc,
      y_true, y_pred, y_scores, embeddings
    """
    model.eval()
    data = data.to(device)

    logits = model(data.x, data.edge_index, data.edge_attr)
    probs  = torch.sigmoid(logits[test_mask]).cpu().numpy()
    preds  = (probs >= 0.5).astype(int)
    y_true = labels[test_mask.cpu().numpy()].astype(int)

    # ── Scalar metrics ─────────────────────────────────────────────────────────
    acc  = accuracy_score(y_true, preds)
    prec = precision_score(y_true, preds, zero_division=0)
    rec  = recall_score(y_true, preds, zero_division=0)
    f1   = f1_score(y_true, preds, zero_division=0)

    try:
        auc = roc_auc_score(y_true, probs)
    except ValueError:
        auc = float("nan")

    # ── Embeddings for visualisation (all user nodes) ─────────────────────────
    if hasattr(model, "get_embeddings"):
        emb = model.get_embeddings(data.x, data.edge_index, data.edge_attr)
    else:
        emb = None

    results = {
        "accuracy":   acc,
        "precision":  prec,
        "recall":     rec,
        "f1":         f1,
        "auc":        auc,
        "y_true":     y_true,
        "y_pred":     preds,
        "y_scores":   probs,
        "embeddings": emb.cpu().numpy() if emb is not None else None,
    }

    logger.info(
        "Test results | Acc=%.4f | Prec=%.4f | Rec=%.4f | F1=%.4f | AUC=%.4f",
        acc, prec, rec, f1, auc,
    )
    return results


# ─────────────────────────────────────────────────────────────────────────────

def save_metrics_report(
    results: Dict,
    cfg: dict,
    attack_type: str,
    fake_ratio: float,
    model_type: str,
) -> None:
    """
    Write a human-readable metrics report to outputs/metrics_report.txt.
    """
    report_dir = Path(cfg["evaluation"]["report_dir"])
    report_dir.mkdir(parents=True, exist_ok=True)
    report_path = report_dir / "metrics_report.txt"

    clf_report = classification_report(
        results["y_true"],
        results["y_pred"],
        target_names=["Real User (0)", "Fake User (1)"],
        digits=4,
    )

    lines = [
        "=" * 65,
        "  SHILLING ATTACK DETECTION — METRICS REPORT",
        "=" * 65,
        f"  Model type   : {model_type.upper()}",
        f"  Attack type  : {attack_type}",
        f"  Fake ratio   : {fake_ratio:.0%}",
        "-" * 65,
        f"  Accuracy     : {results['accuracy']:.4f}",
        f"  Precision    : {results['precision']:.4f}",
        f"  Recall       : {results['recall']:.4f}",
        f"  F1-Score     : {results['f1']:.4f}",
        f"  ROC-AUC      : {results['auc']:.4f}",
        "-" * 65,
        "  Classification Report:",
        "",
        clf_report,
        "=" * 65,
    ]

    report_path.write_text("\n".join(lines))
    logger.info("Metrics report saved → %s", report_path)
    # Also print to stdout
    print("\n".join(lines))


# ─────────────────────────────────────────────────────────────────────────────

def run_experiment_sweep(
    build_and_train_fn,
    cfg: dict,
    ratios: Optional[List[float]] = None,
) -> List[Dict]:
    """
    Evaluate the model under different attack intensities (fake_ratios).

    Parameters
    ----------
    build_and_train_fn : callable
        A function `fn(cfg) → test_results dict` that accepts a full config
        (with overridden `attack.fake_ratio`) and returns an evaluate_model()
        result dict.  Defined in main.py.
    cfg   : dict — base configuration
    ratios: list of float — fake_ratio values to sweep

    Returns
    -------
    list of dicts suitable for visualizer.plot_experiment_comparison()
    """
    if ratios is None:
        ratios = cfg["evaluation"].get("experiment_ratios", [0.05, 0.10, 0.20])

    sweep_results = []

    for ratio in ratios:
        logger.info("=== Experiment sweep: fake_ratio=%.0f%% ===", ratio * 100)
        # Deep-copy cfg and override fake_ratio
        import copy
        run_cfg = copy.deepcopy(cfg)
        run_cfg["attack"]["fake_ratio"] = ratio

        res = build_and_train_fn(run_cfg)
        sweep_results.append({
            "fake_ratio": ratio,
            "accuracy":   res["accuracy"],
            "precision":  res["precision"],
            "recall":     res["recall"],
            "f1":         res["f1"],
            "auc":        res["auc"],
        })

    # Save CSV
    df = pd.DataFrame(sweep_results)
    csv_path = Path(cfg["evaluation"]["report_dir"]) / "experiment_results.csv"
    df.to_csv(csv_path, index=False, float_format="%.4f")
    logger.info("Experiment sweep results saved → %s", csv_path)

    return sweep_results
