"""
models/model_factory.py
-----------------------
Factory function that instantiates the correct GNN model based on the
'model.type' field in config.yaml.

Supported models: gcn | sage | gat
"""

import logging

import torch.nn as nn

from models.gcn  import GCNDetector
from models.sage import SAGEDetector
from models.gat  import GATDetector

logger = logging.getLogger(__name__)

_MODEL_REGISTRY = {
    "gcn":  GCNDetector,
    "sage": SAGEDetector,
    "gat":  GATDetector,
}


def get_model(cfg: dict, in_channels: int) -> nn.Module:
    """
    Instantiate and return the configured GNN model.

    Parameters
    ----------
    cfg         : dict — full configuration dictionary
    in_channels : int  — number of input node features

    Returns
    -------
    nn.Module
    """
    model_cfg  = cfg["model"]
    model_type = model_cfg["type"].lower()

    if model_type not in _MODEL_REGISTRY:
        raise ValueError(
            f"Unknown model type '{model_type}'. "
            f"Choose from: {list(_MODEL_REGISTRY.keys())}"
        )

    common_kwargs = dict(
        in_channels=in_channels,
        hidden_channels=model_cfg["hidden_channels"],
        num_layers=model_cfg["num_layers"],
        dropout=model_cfg["dropout"],
    )

    if model_type == "gcn":
        model = GCNDetector(**common_kwargs, residual=model_cfg.get("residual", True))

    elif model_type == "sage":
        model = SAGEDetector(**common_kwargs, aggr=model_cfg.get("sage_aggr", "mean"))

    elif model_type == "gat":
        model = GATDetector(
            **common_kwargs,
            heads=model_cfg.get("gat_heads", 4),
            concat=model_cfg.get("gat_concat", True),
        )

    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    logger.info(
        "Model: %s | in_channels=%d | hidden=%d | layers=%d | params=%d",
        model_type.upper(), in_channels,
        model_cfg["hidden_channels"], model_cfg["num_layers"], n_params,
    )
    return model
