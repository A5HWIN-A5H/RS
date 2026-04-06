"""
train.py
--------
Training pipeline for the GNN-based shilling attack detector.

Exposes two public functions:
  - train_model(model, data, labels, cfg)  →  best model state + history dict
  - train_epoch(...)                       →  loss for one epoch

Key features:
  - Weighted BCEWithLogitsLoss to handle class imbalance
  - Adam + ReduceLROnPlateau scheduler
  - Early stopping (patience configurable)
  - Best checkpoint saved by val F1-score
  - Per-epoch CSV log written to outputs/
"""

import csv
import logging
import os
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import f1_score, roc_auc_score, accuracy_score
from torch_geometric.data import Data

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────────────

def train_model(
    model: nn.Module,
    data: Data,
    labels: np.ndarray,
    train_mask: torch.Tensor,
    val_mask: torch.Tensor,
    cfg: dict,
    device: torch.device,
) -> Tuple[Dict, Dict[str, List[float]]]:
    """
    Full supervised training loop.

    Parameters
    ----------
    model      : nn.Module
    data       : PyG Data  (must have .x, .edge_index, optionally .edge_attr)
    labels     : np.ndarray [n_users + n_items]  — integer labels
    train_mask : BoolTensor  [n_users + n_items]
    val_mask   : BoolTensor  [n_users + n_items]
    cfg        : dict — full config
    device     : torch.device

    Returns
    -------
    best_state_dict : dict  — model weights at best val F1
    history         : dict  — lists of per-epoch metrics
    """
    train_cfg  = cfg["training"]
    epochs     = train_cfg["epochs"]
    lr         = train_cfg["lr"]
    wd         = train_cfg["weight_decay"]
    pos_weight = train_cfg["pos_weight"]
    patience   = train_cfg["early_stopping_patience"]
    ckpt_dir   = Path(train_cfg["checkpoint_dir"])
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    # Move data to device
    data   = data.to(device)
    y_full = torch.tensor(labels, dtype=torch.float32).to(device)

    # Class-weighted loss (fake users are the minority)
    criterion = nn.BCEWithLogitsLoss(
        pos_weight=torch.tensor([pos_weight], device=device)
    )

    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=wd)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="max",                             # maximise val F1
        factor=train_cfg["lr_scheduler_factor"],
        patience=train_cfg["lr_scheduler_patience"],
    )

    history: Dict[str, List[float]] = {
        "train_loss": [], "val_loss": [], "val_acc": [], "val_f1": [], "val_auc": []
    }

    best_val_f1   = -1.0
    best_state    = None
    patience_ctr  = 0

    # ── CSV logger ─────────────────────────────────────────────────────────────
    log_path = Path(cfg["evaluation"]["report_dir"]) / "training_log.csv"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    csv_file = open(log_path, "w", newline="")
    writer   = csv.writer(csv_file)
    writer.writerow(["epoch", "train_loss", "val_loss", "val_acc", "val_f1", "val_auc", "lr"])

    logger.info("Starting training for %d epochs …", epochs)

    for epoch in range(1, epochs + 1):
        # ── Train ──────────────────────────────────────────────────────────────
        train_loss = _train_epoch(model, data, y_full, train_mask, optimizer, criterion)

        # ── Validate ───────────────────────────────────────────────────────────
        val_metrics = _evaluate_split(model, data, y_full, val_mask)

        # Update scheduler
        scheduler.step(val_metrics["f1"])

        # ── Bookkeeping ────────────────────────────────────────────────────────
        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_metrics["loss"])
        history["val_acc"].append(val_metrics["acc"])
        history["val_f1"].append(val_metrics["f1"])
        history["val_auc"].append(val_metrics.get("auc", 0.0))

        current_lr = optimizer.param_groups[0]["lr"]
        writer.writerow([
            epoch, f"{train_loss:.4f}", f"{val_metrics['loss']:.4f}",
            f"{val_metrics['acc']:.4f}", f"{val_metrics['f1']:.4f}",
            f"{val_metrics.get('auc', 0.0):.4f}", f"{current_lr:.6f}",
        ])

        if epoch % 10 == 0 or epoch == 1:
            logger.info(
                "Epoch %3d/%d | train_loss=%.4f | val_loss=%.4f | "
                "val_acc=%.4f | val_f1=%.4f | val_auc=%.4f | lr=%.6f",
                epoch, epochs, train_loss, val_metrics["loss"],
                val_metrics["acc"], val_metrics["f1"],
                val_metrics.get("auc", 0.0), current_lr,
            )

        # ── Early stopping & checkpointing ─────────────────────────────────────
        if val_metrics["f1"] > best_val_f1:
            best_val_f1  = val_metrics["f1"]
            best_state   = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            patience_ctr = 0
            ckpt_path    = ckpt_dir / "best_model.pt"
            torch.save(best_state, ckpt_path)
        else:
            patience_ctr += 1
            if patience_ctr >= patience:
                logger.info(
                    "Early stopping at epoch %d (no improvement for %d epochs). "
                    "Best val F1 = %.4f", epoch, patience, best_val_f1,
                )
                break

    csv_file.close()
    logger.info("Training complete. Best val F1 = %.4f", best_val_f1)
    return best_state, history


# ─────────────────────────────────────────────────────────────────────────────

def _train_epoch(
    model: nn.Module,
    data: Data,
    y_full: torch.Tensor,
    train_mask: torch.Tensor,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
) -> float:
    """Single training epoch. Returns mean loss."""
    model.train()
    optimizer.zero_grad()

    logits = model(data.x, data.edge_index, data.edge_attr)
    loss   = criterion(logits[train_mask], y_full[train_mask])
    loss.backward()

    nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
    optimizer.step()

    return loss.item()


@torch.no_grad()
def _evaluate_split(
    model: nn.Module,
    data: Data,
    y_full: torch.Tensor,
    mask: torch.Tensor,
) -> Dict:
    """Evaluate the model on a given mask. Returns dict of metrics."""
    model.eval()

    criterion = nn.BCEWithLogitsLoss()
    logits = model(data.x, data.edge_index, data.edge_attr)

    loss   = criterion(logits[mask], y_full[mask]).item()
    probs  = torch.sigmoid(logits[mask]).cpu().numpy()
    preds  = (probs >= 0.5).astype(int)
    y_true = y_full[mask].cpu().numpy().astype(int)

    acc = accuracy_score(y_true, preds)
    f1  = f1_score(y_true, preds, zero_division=0)

    try:
        auc = roc_auc_score(y_true, probs)
    except ValueError:
        auc = 0.0   # Only one class in the split

    return {"loss": loss, "acc": acc, "f1": f1, "auc": auc, "probs": probs, "preds": preds}
