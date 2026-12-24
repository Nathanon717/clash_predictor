"""Atomic epoch boundaries, separate from portable inference checkpoints."""

from dataclasses import dataclass, field
from pathlib import Path

import torch

from clash_predictor.vocab import mapping_digest
from .checkpoint import _atomic_write, _check_weights, read_weights


@dataclass
class Progress:
    history: list = field(default_factory=list)
    best_epoch: int = 0
    best_state: dict | None = None
    patience_score: float | None = None
    stale: int = 0

    def observe(self, net, row, options):
        # Patience tolerates noise. Weight selection retains even a tiny gain.
        monitor = options.monitor
        sign = -1 if monitor == "val_loss" else 1
        score = sign * row[monitor]
        if not self.history or score > sign * self.history[self.best_epoch - 1][monitor]:
            self.best_state = {k: v.detach().to("cpu", copy=True) for k, v in net.state_dict().items()}
            self.best_epoch = row["epoch"]
        if self.patience_score is None or score > self.patience_score + options.min_delta:
            self.patience_score = score
            self.stale = 0
        elif row["optimizer_steps"] > options.warmup_steps:
            self.stale += 1
        self.history.append(row)


def _signature(state):
    # Protect the schedule position and selection decisions as well as the run identity.
    progress = {k: v for k, v in state["progress"].items() if k != "best_state"}
    return mapping_digest(dict(config=state["config"], progress=progress,
                               pretraining=state["pretraining"], stage=state["stage"]))


class Recovery:
    """One writer per path. A completed stage can be recovered without another update."""

    def __init__(self, path, resume, meta, device):
        self.path = Path(path) if path is not None else None
        self.device = device
        self.saved = None
        self.config = dict(meta)
        if self.path is None:
            if resume:
                raise ValueError("resume requires a training state path")
            return
        if self.path.suffix.lower() != ".train":
            raise ValueError("use a separate .train file for training state")
        if not resume:
            if self.path.exists():
                raise ValueError("training state already exists, use --resume or choose a new path")
            self.path.parent.mkdir(parents=True, exist_ok=True)
            return
        saved = read_weights(self.path)
        previous_config = saved.get("config") if isinstance(saved, dict) else None
        expected = self.config
        if isinstance(previous_config, dict) and "newest_battle_time" not in previous_config:
            expected = {key: value for key, value in expected.items() if key != "newest_battle_time"}
        if (not isinstance(saved, dict) or saved.get("format") != 1
                or saved.get("stage") not in ("pretraining", "main")
                or previous_config != expected):
            raise ValueError("training state differs from data, configuration or runtime")
        try:
            if saved.get("signature") != _signature(saved):
                raise ValueError("training state metadata digest mismatch")
        except (KeyError, AttributeError, TypeError) as error:
            raise ValueError("invalid training state metadata") from error
        self.saved = saved

    @property
    def in_main(self):
        return self.saved is not None and self.saved["stage"] == "main"

    def restore(self, net, optimizer, rng, stage):
        saved = self.saved
        if saved is None:
            return Progress()
        self.saved = None
        try:
            if saved["stage"] != stage:
                raise ValueError("unexpected training stage")
            progress = Progress(**saved["progress"])
            if not (1 <= progress.best_epoch <= len(progress.history)):
                raise ValueError("invalid best epoch")
            _check_weights(progress.best_state)
            _check_weights(saved["current"])
            for moments in saved["optimizer"]["state"].values():
                if not all(torch.isfinite(tensor).all() for tensor in moments.values()):
                    raise ValueError("nonfinite optimizer state")
                if moments["step"].item() != progress.history[-1]["optimizer_steps"]:
                    raise ValueError("inconsistent optimizer step")
            net.load_state_dict(saved["current"])
            optimizer.load_state_dict(saved["optimizer"])
            rng.bit_generator.state = saved["shuffle"]
            torch.random.set_rng_state(saved["cpu_rng"])
            if self.device.type == "cuda":
                torch.cuda.set_rng_state(saved["cuda_rng"], self.device)
            return progress
        except (AttributeError, KeyError, TypeError, RuntimeError, ValueError) as error:
            raise ValueError(f"invalid training state: {error}") from error

    def save(self, net, optimizer, rng, progress, stage, pretraining):
        if self.path is None:
            return
        state = dict(format=1, config=self.config,
                     stage=stage, pretraining=pretraining,
                     progress=vars(progress), current=net.state_dict(), optimizer=optimizer.state_dict(),
                     shuffle=rng.bit_generator.state, cpu_rng=torch.random.get_rng_state())
        if self.device.type == "cuda":
            state["cuda_rng"] = torch.cuda.get_rng_state(self.device)
        state["signature"] = _signature(state)
        _atomic_write(self.path, lambda f: torch.save(state, f))
