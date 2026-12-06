"""Model registry — import by name to keep train.py model-agnostic."""

from src.models.vit import VisionTransformer

# Người 2 will add:  from src.models.resnet import ResNetCIFAR

MODEL_REGISTRY = {
    "vit": VisionTransformer,
    # "resnet": ResNetCIFAR,          # uncomment when Người 2 adds it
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
    return MODEL_REGISTRY[name].from_config(config)
