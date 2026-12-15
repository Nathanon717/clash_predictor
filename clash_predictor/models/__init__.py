from pathlib import Path

from .mlp import TorchModel, train_torch
from .sklearn import SklearnModel, train_sklearn
from .transformer import TransformerModel, train_transformer


def load_model(path):
    """Dispatch on extension."""
    path = Path(path)
    if path.suffix == ".pt":
        return TorchModel.load(path)
    return SklearnModel.load(path)
