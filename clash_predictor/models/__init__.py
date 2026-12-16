"""Set-based predictors for last-card and partial deck completion."""

from .base import DeckModel
from .optimization import TrainingOptions
from .mlp import TorchModel, train_torch
from .transformer import TransformerModel, train_transformer


def load_model(path, *, snapshot=None, device="cpu"):
    """Restore a self-describing PyTorch checkpoint on the requested device."""
    return DeckModel.load(path, snapshot=snapshot, device=device)
