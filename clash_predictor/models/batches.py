"""Bounded training and fixed validation streams for the two deck objectives."""

import numpy as np
import torch

from clash_predictor.data.task import EVAL_DRAWS as DRAWS, EVAL_SEED


def on_device(array, device):
    return torch.from_numpy(array).to(device, non_blocking=True)


def forward_batch(net, x, candidates):
    """The optional final column is context metadata, never a card to exclude."""
    if getattr(net, "game_mode", None):
        x, modes = x[:, :-1], x[:, -1]
        return net(x, modes), candidates(x)
    return net(x), candidates(x)


def training_batches(train, settings, batch, rng, epoch, passes, device):
    if settings["task"] == "loo":
        batches = train.batches(batch, rng)
    else:
        def masked_passes():
            for i in range(passes):
                # The first stream preserves historical masks. Additional passes
                # are independent of architecture, dropout and batch boundaries.
                entropy = [settings["mask_seed"], epoch]
                if i:
                    entropy.append(i)
                masks, shuffle = np.random.SeedSequence(entropy).spawn(2)
                yield from train.masked_batches(batch, np.random.default_rng(masks),
                                                hidden_weights=settings["hidden_weights"],
                                                shuffle=np.random.default_rng(shuffle))
        batches = masked_passes()
    for x, y in batches:
        yield on_device(x, device), on_device(y, device)


class Validation:
    """Cache small fixed inputs only. Never retain predictions or candidate matrices."""

    def __init__(self, val, multi, options, device):
        self.val = val
        self.multi = multi
        self.rank = options.monitor == "mean_recall"
        self.batch = options.val_batch
        self.device = device
        self.cache = None
        # Upper bound including both-mode extras. Also bound Python tensor objects.
        contexts = len(val.rows) * (8 + 6 * DRAWS if self.rank else 7 if multi else 8)
        if contexts * 16 * 8 <= 32 * 1024**2 and contexts <= 1024 * self.batch:
            self.cache = list(self._batches())

    def _arrays(self):
        if not self.multi or self.rank:
            for x, y in self.val.batches(self.batch):
                yield 1, x, y[:, None] if self.multi else y
        if self.rank:
            for h in range(2, 8):
                r = 8 - h
                rng = np.random.default_rng([EVAL_SEED, r])
                for x, y in self.val.sampled_batches(max(1, self.batch // DRAWS), rng, r, DRAWS):
                    for start in range(0, len(x), self.batch):
                        yield h, x[start:start + self.batch], y[start:start + self.batch]
        elif self.multi:
            # Preserve the original inexpensive, balanced validation loss.
            for h in range(1, 8):
                weights = [int(i == h) for i in range(1, 8)]
                for x, y in self.val.masked_batches(self.batch, np.random.default_rng([EVAL_SEED, h]),
                                                     hidden_weights=weights):
                    yield h, x, y

    def _batches(self):
        for h, x, y in self._arrays():
            yield h, on_device(x, self.device), on_device(y, self.device)

    @torch.inference_mode()
    def measure(self, net, candidates, support, tie_order, loss_fn):
        net.eval()
        # Accumulate by hidden count. Eight last-card contexts and three partial
        # draws per deck must carry equal weight in the final macro average.
        totals = torch.zeros((7, 3), dtype=torch.float64, device=self.device)
        counts = [0] * 7
        batches = self.cache if self.cache is not None else self._batches()
        for h, x, y in batches:
            out, allowed = forward_batch(net, x, candidates)
            out = out.float()
            row = totals[h - 1]
            if self.multi or h == 1:
                row[0] += loss_fn(out, allowed, y).double() * len(y)
            else:
                # LOO has no loss at partial reveals. Still reject broken scores.
                row[0] += out.masked_fill(~allowed, 0).abs().amax().double()
            logits = out.masked_fill(~(allowed & support), -torch.inf)
            scores = logits.sigmoid() if self.multi else logits.softmax(1)
            scores = scores[:, tie_order]
            if self.rank:
                # Stable sorting preserves alphabetical ties, including saturated sigmoid scores.
                index = scores.argsort(dim=1, descending=True, stable=True)[:, :h]
                top = torch.where(scores.gather(1, index) > 0, tie_order[index], -1)
            else:
                best, index = scores.max(1, keepdim=True)
                top = torch.where(best > 0, tie_order[index], -1)
            hit = (top[:, :, None] == y.reshape(len(y), 1, -1)).any(2)
            row[1] += hit[:, 0].sum()
            if self.rank:
                row[2] += hit.sum()
            counts[h - 1] += len(y)
        values = totals.cpu().tolist()
        if not all(np.isfinite(row[0]) for row in values):
            raise ValueError("nonfinite validation loss or logits")
        groups = [i for i, n in enumerate(counts) if n]
        losses = [values[i][0] / counts[i] for i in groups if self.multi or i == 0]
        result = dict(val_loss=sum(losses) / len(losses),
                      val_precision1=sum(values[i][1] / counts[i] for i in groups) / len(groups))
        if self.rank:
            curve = [values[i][2] / (counts[i] * (i + 1)) for i in groups]
            result.update(mean_recall=sum(curve) / 7, recall_by_hidden=curve)
        return result
