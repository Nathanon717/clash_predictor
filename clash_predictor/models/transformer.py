from clash_predictor.vocab import vocab_size, vocab_hash
from clash_predictor.data.encoding import encode_sequences
from .base import _TorchBase, _fit_torch, _torch


def _build_transformer(d_model, nhead, num_layers, dim_ff, dropout):
    """Set encoder: a CLS token is prepended, its output feeds the vocab head.

    The context (7 cards + tower, or more in evo 'both' mode) is an unordered
    set, so there is no positional encoding — only a learned type embedding that
    marks the CLS slot apart from the token slots. Padding is masked out.
    """
    import torch
    import torch.nn as nn

    PAD = vocab_size
    CLS = vocab_size + 1

    class _TF(nn.Module):
        def __init__(self):
            super().__init__()
            self.pad_idx = PAD
            self.cls_idx = CLS
            self.embed = nn.Embedding(vocab_size + 2, d_model, padding_idx=PAD)
            self.type_embed = nn.Embedding(2, d_model)   # 0 = token slot, 1 = CLS
            enc = nn.TransformerEncoderLayer(
                d_model=d_model, nhead=nhead, dim_feedforward=dim_ff,
                dropout=dropout, activation="gelu", batch_first=True, norm_first=True,
            )
            self.encoder = nn.TransformerEncoder(enc, num_layers=num_layers,
                                                 enable_nested_tensor=False)
            self.norm = nn.LayerNorm(d_model)
            self.head = nn.Linear(d_model, vocab_size)

        def forward(self, x):                     # x: (B, L) padded with PAD, no CLS
            B = x.shape[0]
            cls = x.new_full((B, 1), self.cls_idx)
            x = torch.cat([cls, x], dim=1)        # (B, L + 1)
            key_padding = x == self.pad_idx
            tpe = torch.zeros_like(x)
            tpe[:, 0] = 1
            h = self.embed(x) + self.type_embed(tpe)
            h = self.encoder(h, src_key_padding_mask=key_padding)
            return self.head(self.norm(h[:, 0]))

    return _TF()


class TransformerModel(_TorchBase):
    kind = "transformer"

    @staticmethod
    def _build_from_meta(m):
        return _build_transformer(m["d_model"], m["nhead"], m["num_layers"],
                                  m["dim_ff"], m["dropout"])



def train_transformer(train_decks, *, d_model=128, nhead=4, num_layers=3, dim_ff=None,
                      dropout=0.1, evo_mode="default", lr=3e-4, batch=1024,
                      max_epochs=50, patience=6, val_frac=0.1, seed=42,
                      dataset=None, log=print):
    samples = encode_sequences(train_decks, evo_mode)
    if not samples:
        raise ValueError("no usable samples")
    if d_model % nhead:
        raise ValueError(f"d_model {d_model} not divisible by nhead {nhead}")
    dim_ff = dim_ff or 4 * d_model
    net = _build_transformer(d_model, nhead, num_layers, dim_ff, dropout)
    net, fit = _fit_torch(net, samples, lr=lr, batch=batch, max_epochs=max_epochs,
                          patience=patience, val_frac=val_frac, seed=seed, log=log)
    meta = {
        "kind": "transformer", "vocab_hash": vocab_hash, "dataset": dataset,
        "d_model": d_model, "nhead": nhead, "num_layers": num_layers,
        "dim_ff": dim_ff, "dropout": dropout, "evo_mode": evo_mode,
        "lr": lr, "batch": batch, "seed": seed,
        "n_train_decks": len(train_decks), **fit,
    }
    return TransformerModel(net, meta)
