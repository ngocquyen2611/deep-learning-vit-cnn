"""Model registry — import by name to keep train.py model-agnostic."""

from src.models.resnet import build_resnet
from src.models.vit import VisionTransformer, build_vit

MODEL_REGISTRY = {
    "vit": build_vit,
    "resnet": build_resnet,
}


def get_model(config):
    """
    Factory: build a model from a config dict.

    Args:
        config: dict loaded from YAML with a ``model.name`` key.

    Returns:
        nn.Module instance.
    """
    name = config["model"]["name"]
    if name not in MODEL_REGISTRY:
        raise ValueError(
            f"Unknown model '{name}'. Available: {list(MODEL_REGISTRY)}"
        )
    return MODEL_REGISTRY[name](config.get("model", config))
