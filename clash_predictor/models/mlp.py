from clash_predictor.vocab import PINNED_VOCAB, vocab_size
from clash_predictor.data.encoding import training_inputs
from clash_predictor.data.task import task_settings
from .base import _TorchBase, _fit_torch


def _build_net(embed_dim, hidden, dropout, *, size=vocab_size):
    import torch.nn as nn

    class _Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.embed = nn.Embedding(size + 1, embed_dim, padding_idx=size)
            layers, d = [], embed_dim
            for h in hidden:
                layers += [nn.Linear(d, h), nn.ReLU(), nn.Dropout(dropout)]
                d = h
            layers.append(nn.Linear(d, size))
            self.mlp = nn.Sequential(*layers)

        def forward(self, x):                     # x: (B, L) padded with size
            mask = (x != size).unsqueeze(-1)
            emb = self.embed(x) * mask
            return self.mlp(emb.sum(1))

    return _Net()


class TorchModel(_TorchBase):
    kind = "torch"

    @staticmethod
    def _build_from_meta(m, size):
        return _build_net(m["embed_dim"], tuple(m["hidden"]), m["dropout"], size=size)


def train_torch(train_decks, *, embed_dim=64, hidden=(256, 128), dropout=0.2,
                evo_mode="default", lr=1e-3, batch=1024, max_epochs=50, patience=5,
                val_frac=0.1, seed=42, dataset=None, log=print, vocabulary=PINNED_VOCAB, validation_decks=None,
                task="loo", mask_seed=None, hidden_weights=None):
    import torch

    settings = task_settings(task, mask_seed, hidden_weights)
    train, val, counts = training_inputs(train_decks, validation_decks, evo_mode, vocabulary,
                                         val_frac, seed)
    torch.manual_seed(seed)
    net = _build_net(embed_dim, tuple(hidden), dropout, size=vocabulary.size)
    net, fit = _fit_torch(net, train, val, lr=lr, batch=batch, max_epochs=max_epochs,
                          patience=patience, seed=seed, log=log, settings=settings)
    meta = {
        "kind": "torch", **vocabulary.metadata(), "dataset": dataset,
        "embed_dim": embed_dim, "hidden": list(hidden), "dropout": dropout,
        "evo_mode": evo_mode, "lr": lr, "batch": batch, "seed": seed,
        **settings, **counts, **fit,
    }
    return TorchModel(net, meta)
