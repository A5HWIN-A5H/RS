# Shilling Attack Detection with Graph Neural Networks

This project detects profile-injection attacks against recommender systems using graph neural networks on MovieLens data.

It supports:
- Automatic MovieLens download and preprocessing
- Synthetic shilling attack injection (`random`, `average`, `bandwagon`)
- Bipartite user-item graph construction
- Handcrafted user/item feature engineering
- GNN backbones: `GCN`, `GraphSAGE`, `GAT`
- Training with early stopping and checkpointing
- Evaluation reports, plots, and attack-intensity sweeps

## Project Flow

1. Load and preprocess MovieLens ratings.
2. Inject fake attacker profiles.
3. Build a user-item graph in PyTorch Geometric.
4. Compute node features from user and item behavior.
5. Train a binary node classifier to label users as real or fake.
6. Save metrics, checkpoints, logs, and visualizations.

## Repository Layout

- `main.py`: end-to-end pipeline entrypoint
- `config.yaml`: dataset, attack, model, training, and plotting configuration
- `data/`: download and preprocessing utilities
- `attacks/`: attack profile generators
- `models/`: GNN model implementations
- `utils/`: graph construction, feature engineering, splitting, visualization
- `outputs/`: generated reports, plots, logs, and checkpoints

## Setup

Create an environment and install dependencies:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Important:
- `torch` and `torch-geometric` must be installed for the pipeline to run.
- This workspace currently has the raw MovieLens 100K dataset checked in under `data/raw/ml-100k/`, so downloading is usually skipped.

## Usage

Run the default pipeline:

```bash
python main.py
```

Launch the graphical dashboard:

```bash
streamlit run app.py
```

Run a quick synthetic sanity check:

```bash
python main.py --smoke-test
```

Override the model or attack from the CLI:

```bash
python main.py --model gat --attack bandwagon --fake-ratio 0.10
```

Run the main experiment plus an attack-ratio sweep:

```bash
python main.py --sweep
```

## Outputs

The pipeline writes results to `outputs/`, including:

- `metrics_report.txt`
- `training_log.csv`
- `run.log`
- `checkpoints/best_model.pt`
- `plots/training_curves.png`
- `plots/embeddings.png`
- `plots/user_distributions.png`
- `plots/confusion_matrix.png`
- `plots/roc_curve.png`
- `plots/experiment_comparison.png` when running `--sweep`

The Streamlit GUI lets you:
- adjust attack, model, and training settings
- run smoke tests, full training, or sweeps
- inspect metrics, logs, and plots from a browser

## Configuration

Most behavior is controlled in `config.yaml`:

- Dataset variant and feedback mode
- Attack type and fake-user ratio
- Feature lists for users and items
- GNN architecture and hyperparameters
- Training schedule and checkpoint path
- Evaluation sweep ratios
- Visualization settings

The feature lists in `config.yaml` are now used directly by the feature engineering pipeline, so you can safely add or remove supported features there without editing Python code.

## Current Status

The codebase is functionally complete as a training/evaluation project, but running it still depends on having the ML stack installed in your environment. In this workspace, Python is available but `torch` is not currently installed, so execution stops before training until dependencies are added.
