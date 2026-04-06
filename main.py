"""
main.py
-------
End-to-end orchestrator for the Shilling Attack Detection system.

Pipeline:
  1.  Load config (config.yaml or --config flag)
  2.  Download & preprocess MovieLens dataset
  3.  Inject fake users (configurable attack strategy)
  4.  Build bipartite graph + node features
  5.  Stratified train/val/test split
  6.  Instantiate GNN model
  7.  Train with early stopping
  8.  Evaluate on test set
  9.  Generate all visualisations
  10. (Optional) Run experiment sweep over attack intensities

Usage
-----
  python main.py                          # use default config.yaml
  python main.py --config my_config.yaml  # custom config
  python main.py --smoke-test             # quick sanity check (synthetic data)
  python main.py --sweep                  # run experiment sweep after main run
  python main.py --model gat              # override model type
"""

import argparse
import copy
import logging
import os
import sys
from pathlib import Path

import numpy as np
import torch
import yaml

# ── Internal modules ──────────────────────────────────────────────────────────
from data.downloader       import download_dataset
from data.preprocessor     import load_and_preprocess
from attacks.injector      import inject_fake_users
from utils.graph_builder   import build_bipartite_graph
from utils.feature_engineering import build_node_features
from utils.splitter        import stratified_split
from models.model_factory  import get_model
from train                 import train_model
from evaluate              import evaluate_model, save_metrics_report, run_experiment_sweep
from utils.visualizer      import (
    plot_training_curves,
    plot_embeddings,
    plot_user_distributions,
    plot_confusion_matrix,
    plot_roc_curve,
    plot_experiment_comparison,
)

# ── Logging ───────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler("outputs/run.log"),
    ],
)
logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
# Core pipeline
# ─────────────────────────────────────────────────────────────────────────────

def run_pipeline(cfg: dict) -> dict:
    """
    Execute the full detection pipeline for a given config.

    Returns the evaluate_model() result dict for the test set.
    """
    # ── Reproducibility ────────────────────────────────────────────────────────
    seed = cfg["training"]["random_seed"]
    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = np.random.default_rng(seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info("Device: %s", device)

    # ── 1. Data ────────────────────────────────────────────────────────────────
    data_dir = download_dataset(cfg)
    ratings_df, n_users, n_items, _, _ = load_and_preprocess(cfg, data_dir)

    # ── 2. Attack injection ────────────────────────────────────────────────────
    merged_df, labels, n_total_users = inject_fake_users(
        ratings_df, n_users, n_items, cfg, rng
    )

    # ── 3. Graph construction ──────────────────────────────────────────────────
    graph_data = build_bipartite_graph(merged_df, n_total_users, n_items, cfg)

    # ── 4. Feature engineering ─────────────────────────────────────────────────
    graph_data = build_node_features(merged_df, n_total_users, n_items, graph_data, cfg)
    in_channels = graph_data.x.shape[1]

    # ── 5. Labels tensor (full node array — items have label -1 as item_mask) ──
    # We only use user labels during training; items don't participate.
    full_labels = np.full(n_total_users + n_items, -1, dtype=np.int64)
    full_labels[:n_total_users] = labels

    # ── 6. Split ───────────────────────────────────────────────────────────────
    train_mask, val_mask, test_mask = stratified_split(
        labels, n_total_users, n_items, cfg
    )

    # ── 7. Model ───────────────────────────────────────────────────────────────
    model = get_model(cfg, in_channels).to(device)

    # ── 8. Train ───────────────────────────────────────────────────────────────
    best_state, history = train_model(
        model, graph_data, full_labels,
        train_mask, val_mask, cfg, device,
    )

    # Load best weights
    model.load_state_dict(best_state)

    # ── 9. Evaluate ────────────────────────────────────────────────────────────
    results = evaluate_model(model, graph_data, full_labels, test_mask, device)
    save_metrics_report(
        results, cfg,
        attack_type=cfg["attack"]["type"],
        fake_ratio=cfg["attack"]["fake_ratio"],
        model_type=cfg["model"]["type"],
    )

    # ── 10. Visualisations ─────────────────────────────────────────────────────
    logger.info("Generating visualisations …")

    plot_training_curves(history, cfg)

    # User embeddings (only the user nodes)
    if results["embeddings"] is not None:
        user_emb    = results["embeddings"][:n_total_users]
        user_labels = full_labels[:n_total_users]
        # Filter out any -1 labelled rows (should be none, but safety check)
        valid_mask = user_labels >= 0
        plot_embeddings(user_emb[valid_mask], user_labels[valid_mask], cfg)

    plot_user_distributions(merged_df, labels, cfg)
    plot_confusion_matrix(results["y_true"], results["y_pred"], cfg)
    plot_roc_curve(results["y_true"], results["y_scores"], cfg)

    logger.info("Pipeline complete. Outputs written to: %s",
                cfg["evaluation"]["report_dir"])
    return results


# ─────────────────────────────────────────────────────────────────────────────
# Smoke test (synthetic data, no download required)
# ─────────────────────────────────────────────────────────────────────────────

def run_smoke_test(cfg: dict) -> None:
    """
    Quick sanity check using randomly generated synthetic data.
    Validates that the full pipeline runs without errors.
    """
    logger.info("=== SMOKE TEST MODE (synthetic data) ===")
    import pandas as pd

    rng = np.random.default_rng(42)
    n_users, n_items = 50, 30
    n_ratings = 300

    # Fake minimal ratings DataFrame
    df = pd.DataFrame({
        "user_id":   rng.integers(0, n_users, n_ratings),
        "item_id":   rng.integers(0, n_items, n_ratings),
        "rating":    rng.uniform(1, 5, n_ratings).round(),
        "timestamp": rng.integers(1_000_000, 2_000_000, n_ratings),
    }).drop_duplicates(subset=["user_id", "item_id"])

    # Inject fakes
    merged_df, labels, n_total_users = inject_fake_users(
        df, n_users, n_items, cfg, rng
    )

    graph_data = build_bipartite_graph(merged_df, n_total_users, n_items, cfg)
    graph_data = build_node_features(merged_df, n_total_users, n_items, graph_data, cfg)
    in_channels = graph_data.x.shape[1]

    full_labels = np.full(n_total_users + n_items, -1, dtype=np.int64)
    full_labels[:n_total_users] = labels

    train_mask, val_mask, test_mask = stratified_split(
        labels, n_total_users, n_items, cfg
    )

    device = torch.device("cpu")
    model  = get_model(cfg, in_channels).to(device)

    # Reduce epochs for speed
    smoke_cfg = copy.deepcopy(cfg)
    smoke_cfg["training"]["epochs"] = 5
    smoke_cfg["training"]["early_stopping_patience"] = 100

    best_state, _ = train_model(
        model, graph_data, full_labels, train_mask, val_mask, smoke_cfg, device
    )
    model.load_state_dict(best_state)

    results = evaluate_model(model, graph_data, full_labels, test_mask, device)
    logger.info("Smoke test PASSED. Accuracy=%.4f", results["accuracy"])


# ─────────────────────────────────────────────────────────────────────────────
# Entry point
# ─────────────────────────────────────────────────────────────────────────────

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Shilling Attack Detector")
    p.add_argument("--config",     default="config.yaml",
                   help="Path to YAML config file")
    p.add_argument("--smoke-test", action="store_true",
                   help="Run a quick synthetic smoke test")
    p.add_argument("--sweep",      action="store_true",
                   help="Run experiment sweep after the main training run")
    p.add_argument("--model",      choices=["gcn", "sage", "gat"], default=None,
                   help="Override model.type in config")
    p.add_argument("--attack",     choices=["random", "average", "bandwagon"], default=None,
                   help="Override attack.type in config")
    p.add_argument("--fake-ratio", type=float, default=None,
                   help="Override attack.fake_ratio in config (e.g. 0.10)")
    return p.parse_args()


def main() -> None:
    # Ensure output dirs exist before logging FileHandler is created
    Path("outputs").mkdir(parents=True, exist_ok=True)

    args = parse_args()

    # ── Load config ────────────────────────────────────────────────────────────
    config_path = Path(args.config)
    if not config_path.exists():
        sys.exit(f"ERROR: Config file not found: {config_path}")

    with open(config_path) as f:
        cfg = yaml.safe_load(f)

    # ── CLI overrides ──────────────────────────────────────────────────────────
    if args.model:
        cfg["model"]["type"] = args.model
    if args.attack:
        cfg["attack"]["type"] = args.attack
    if args.fake_ratio is not None:
        cfg["attack"]["fake_ratio"] = args.fake_ratio

    logger.info("Config loaded from %s", config_path.resolve())
    logger.info("Model=%s | Attack=%s | FakeRatio=%.0f%%",
                cfg["model"]["type"],
                cfg["attack"]["type"],
                cfg["attack"]["fake_ratio"] * 100)

    # ── Run ────────────────────────────────────────────────────────────────────
    if args.smoke_test:
        run_smoke_test(cfg)
        return

    results = run_pipeline(cfg)

    # ── Optional sweep ─────────────────────────────────────────────────────────
    if args.sweep:
        logger.info("Starting experiment sweep …")
        sweep_results = run_experiment_sweep(
            build_and_train_fn=lambda c: run_pipeline(c),
            cfg=cfg,
        )
        plot_experiment_comparison(sweep_results, cfg)
        logger.info("Sweep complete.")


if __name__ == "__main__":
    main()
