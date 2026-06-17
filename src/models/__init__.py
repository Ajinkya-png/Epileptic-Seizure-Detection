"""Model registry -- maps string name -> builder function."""

from .lenet    import build_lenet
from .alexnet  import build_alexnet
from .resnet   import build_resnet
from .googlenet import build_googlenet

MODEL_REGISTRY = {
    "lenet":     build_lenet,
    "alexnet":   build_alexnet,
    "resnet":    build_resnet,
    "googlenet": build_googlenet,
}


def get_model(name: str, **kwargs):
    """
    Instantiate a model by name.

    Parameters
    ----------
    name   : one of 'lenet', 'alexnet', 'resnet', 'googlenet'
    kwargs : forwarded to the builder (input_length, num_classes, etc.)
    """
    name = name.lower()
    if name not in MODEL_REGISTRY:
        raise ValueError(
            f"Unknown model '{name}'. Available: {list(MODEL_REGISTRY.keys())}"
        )
    return MODEL_REGISTRY[name](**kwargs)
