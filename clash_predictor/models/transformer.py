"""Position-free pre-norm Transformer with a learned CLS readout."""

import torch
from torch import nn

from clash_predictor.vocab import PINNED_VOCAB, vocab_size
from .base import DeckModel, check_dropout, positive_int, token_layout
from .network import DeckNetwork
from .training import fit_model


def _build_transformer(d_model, nhead, num_layers, dim_ff, dropout, *, size=vocab_size,
                       legacy=False, layout=None):
    for name, value in (("d_model", d_model), ("nhead", nhead), ("num_layers", num_layers),
                        ("dim_ff", dim_ff)):
        positive_int(name, value)
    if d_model < 2 or d_model % nhead:
        raise ValueError("d_model must be at least two and divisible by nhead")
    check_dropout(dropout)

    return SetTransformer(size, d_model, nhead, num_layers, dim_ff, dropout, legacy, layout)


class SetEncoder(nn.Module):
    def __init__(self, d_model, nhead, num_layers, dim_ff, dropout, legacy):
        super().__init__()
        self.legacy = legacy
        # Construct layers independently. Keep the old encoder.layers.* keys.
        self.layers = nn.ModuleList(
            nn.TransformerEncoderLayer(
                d_model=d_model, nhead=nhead, dim_feedforward=dim_ff,
                dropout=dropout, activation="gelu", batch_first=True, norm_first=True,
            ) for _ in range(num_layers)
        )

    def forward(self, h, padding):
        for i, layer in enumerate(self.layers):
            if i < len(self.layers) - 1 or self.legacy:
                h = layer(h, src_key_padding_mask=padding)
                continue
            # Only CLS is consumed after the final block. All tokens still
            # contribute keys and values, but need no other query or FFN.
            z = layer.norm1(h)
            attn, _ = layer.self_attn(z[:, :1], z, z, key_padding_mask=padding,
                                      need_weights=False)
            cls = h[:, 0] + layer.dropout1(attn[:, 0])
            ff = layer.linear2(layer.dropout(layer.activation(layer.linear1(layer.norm2(cls)))))
            return cls + layer.dropout2(ff)
        return h[:, 0]


class SetTransformer(DeckNetwork):
    def __init__(self, size, d_model, nhead, num_layers, dim_ff, dropout, legacy, layout):
        super().__init__(size, d_model, layout, cls=True)
        # Old models added a shared offset to all tokens and one to CLS.
        # CLS already has its own ID, so new models need neither offset.
        self.type_embed = nn.Embedding(2, d_model) if legacy else None
        self.encoder = SetEncoder(d_model, nhead, num_layers, dim_ff, dropout, legacy)
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, self.output_size)

    def forward(self, x):
        cls = x.new_full((len(x), 1), self.cls_idx)
        ids = torch.cat((cls, x), dim=1)
        h = self.embed(self.compact(ids))
        if self.type_embed is not None:
            h = h + self.type_embed((ids == self.cls_idx).long())
        padding = ids == self.pad_idx
        return self.expand(self.head(self.norm(self.encoder(h, padding))))


class TransformerModel(DeckModel):
    kind = "transformer"

    @staticmethod
    def _build_from_meta(m, size):
        return _build_transformer(m["d_model"], m["nhead"], m["num_layers"],
                                  m["dim_ff"], m["dropout"], size=size,
                                  legacy=m.get("model_version", 1) == 1, layout=token_layout(m))


def train_transformer(train_decks, *, d_model=128, nhead=4, num_layers=3, dim_ff=None,
                      dropout=0.1, evo_mode="default", lr=3e-4, batch=1024,
                      max_epochs=50, patience=6, val_frac=0.1, seed=42,
                      dataset=None, log=print, vocabulary=PINNED_VOCAB, validation_decks=None,
                      task="loo", mask_seed=None, hidden_weights=None, device=None,
                      training=None, state_path=None, resume=False):
    architecture = dict(d_model=d_model, nhead=nhead, num_layers=num_layers,
                        dim_ff=4 * d_model if dim_ff is None else dim_ff, dropout=dropout)
    return fit_model(TransformerModel, architecture, train_decks, validation_decks, vocabulary,
                     evo_mode=evo_mode, val_frac=val_frac, task=task, mask_seed=mask_seed,
                     hidden_weights=hidden_weights, lr=lr, batch=batch, max_epochs=max_epochs,
                     patience=patience, seed=seed, dataset=dataset, log=log, device=device,
                     training=training, state_path=state_path, resume=resume)
