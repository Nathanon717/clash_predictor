"""Embedding sum followed by a configurable MLP, or a single linear readout."""

import torch
from torch import nn

from clash_predictor.vocab import PINNED_VOCAB, vocab_size
from .base import DeckModel, check_dropout, positive_int, token_layout
from .network import DeckNetwork
from .training import fit_model


def _build_net(embed_dim, hidden, dropout, *, size=vocab_size, layout=None, game_mode=None):
    positive_int("embed_dim", embed_dim)
    check_dropout(dropout)
    if not isinstance(hidden, (list, tuple)):
        raise ValueError("hidden must be a sequence of positive widths")
    for width in hidden:
        positive_int("hidden width", width)

    if game_mode not in (None, "embedding", "binary"):
        raise ValueError("game_mode must be embedding or binary")
    return SumMLP(size, embed_dim, hidden, dropout, layout, game_mode)


class SumMLP(DeckNetwork):
    def __init__(self, size, embed_dim, hidden, dropout, layout, game_mode=None):
        super().__init__(size, embed_dim, layout)
        self.game_mode = game_mode
        layers, d = [], embed_dim + int(game_mode == "binary")
        for h in hidden:
            layers += [nn.Linear(d, h), nn.ReLU(), nn.Dropout(dropout)]
            d = h
        layers.append(nn.Linear(d, self.output_size))
        self.mlp = nn.Sequential(*layers)
        if game_mode == "embedding":
            self.mode_embed = nn.Embedding(2, embed_dim)

    def forward(self, x, modes=None):
        if (modes is None) != (self.game_mode is None):
            raise ValueError("game mode inputs must match the model configuration")
        # The padding row starts at zero, receives no gradient and is
        # reset on load. The CPU gather + sum is faster for short sets.
        x = self.compact(x)
        if x.is_cuda:
            pooled = nn.functional.embedding_bag(x, self.embed.weight, mode="sum",
                                                 padding_idx=self.embed.padding_idx)
        else:
            pooled = self.embed(x).sum(1)
        if self.game_mode == "embedding":
            pooled = pooled + self.mode_embed(modes)
        elif self.game_mode == "binary":
            sign = modes[:, None].to(pooled.dtype) * 2 - 1
            pooled = torch.cat((pooled, sign), dim=1)
        return self.expand(self.mlp(pooled))


class TorchModel(DeckModel):
    kind = "torch"

    @staticmethod
    def _build_from_meta(m, size):
        net = _build_net(m["embed_dim"], m["hidden"], m["dropout"], size=size,
                         layout=token_layout(m), game_mode=m.get("game_mode"))
        if "pretrain_epochs" in m:
            net.embed.requires_grad_(False)
        return net


def train_torch(train_decks, *, embed_dim=64, hidden=(256, 128), dropout=0.2,
                evo_mode="default", lr=1e-3, batch=1024, max_epochs=50, patience=5,
                val_frac=0.1, seed=42, dataset=None, log=print, vocabulary=PINNED_VOCAB,
                validation_decks=None, task="loo", mask_seed=None, hidden_weights=None,
                device=None, pretrain_epochs=None, training=None, state_path=None, resume=False,
                game_mode=None):
    if not isinstance(hidden, (list, tuple)):
        raise ValueError("hidden must be a sequence of positive widths")
    architecture = dict(embed_dim=embed_dim, hidden=list(hidden), dropout=dropout)
    if game_mode is not None:
        architecture["game_mode"] = game_mode
    if pretrain_epochs is not None:
        positive_int("pretrain_epochs", pretrain_epochs)
        if task != "multilabel":
            raise ValueError("embedding pretraining requires the multilabel task")
        architecture["pretrain_epochs"] = pretrain_epochs
    return fit_model(TorchModel, architecture, train_decks, validation_decks, vocabulary,
                     evo_mode=evo_mode, val_frac=val_frac, task=task, mask_seed=mask_seed,
                     hidden_weights=hidden_weights, lr=lr, batch=batch, max_epochs=max_epochs,
                     patience=patience, seed=seed, dataset=dataset, log=log, device=device,
                     training=training, state_path=state_path, resume=resume)
