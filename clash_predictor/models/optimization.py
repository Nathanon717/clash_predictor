"""Training policy shared by both networks and both transfer stages."""

import math
import os
from contextlib import contextmanager
from dataclasses import dataclass

import torch

from .base import positive_int


@dataclass(frozen=True)
class TrainingOptions:
    optimizer: str = "adam"
    weight_decay: float = 0.
    schedule: str = "constant"
    warmup_steps: int = 0
    clip_grad: float | None = None
    micro_batch: int | None = None
    val_batch: int = 4096
    monitor: str = "val_loss"
    min_delta: float = 1e-5
    precision: str = "fp32"
    deterministic: bool = False
    masks_per_deck: int = 1

    def validate(self, batch, task, dev):
        for key, choices in (("optimizer", ("adam", "adamw")), ("schedule", ("constant", "cosine")),
                             ("monitor", ("val_loss", "mean_recall")), ("precision", ("fp32", "bf16", "fp8"))):
            if getattr(self, key) not in choices:
                raise ValueError(f"{key} must be one of {choices}")
        for key in ("weight_decay", "min_delta"):
            value = getattr(self, key)
            if type(value) not in (float, int) or not math.isfinite(value) or value < 0:
                raise ValueError(f"{key} must be finite and nonnegative")
        if self.clip_grad is not None and (type(self.clip_grad) not in (float, int)
                                          or not math.isfinite(self.clip_grad) or self.clip_grad <= 0):
            raise ValueError("clip_grad must be finite and positive")
        if type(self.warmup_steps) is not int or self.warmup_steps < 0:
            raise ValueError("warmup_steps must be a nonnegative integer")
        if self.micro_batch is not None:
            positive_int("micro_batch", self.micro_batch)
            if self.micro_batch > batch:
                raise ValueError("micro_batch must not exceed batch")
        positive_int("val_batch", self.val_batch)
        positive_int("masks_per_deck", self.masks_per_deck)
        if task == "loo" and self.masks_per_deck != 1:
            raise ValueError("masks_per_deck requires multilabel")
        if type(self.deterministic) is not bool:
            raise ValueError("deterministic must be boolean")
        if self.precision == "bf16":
            if dev.type != "cuda" or torch.cuda.get_device_capability(dev)[0] < 8:
                raise ValueError("bf16 requires a CUDA device with native bfloat16 support")
        if self.precision == "fp8":
            if dev.type != "cuda" or torch.cuda.get_device_capability(dev) < (8, 9):
                raise ValueError("fp8 requires a CUDA device with native FP8 support (sm_89+)")

    def learning_rate(self, peak, step, steps):
        """One-based optimizer updates. Reach peak even for a one-step run."""
        warmup = self.warmup_steps
        if step <= warmup:
            return peak * (step / warmup)
        if self.schedule == "constant" or step == 1:
            return peak
        start = max(1, warmup)
        progress = (step - start) / (steps - start)
        return peak * (.01 + .99 * (1 + math.cos(math.pi * progress)) / 2)

    def build_optimizer(self, net, lr):
        trainable = [p for p in net.parameters() if p.requires_grad]
        # Biases and normalization vectors have no decay. Frozen tables have no state.
        groups = [dict(params=trainable, weight_decay=0.)]
        if self.weight_decay:
            groups = [dict(params=[p for p in trainable if p.ndim >= 2], weight_decay=self.weight_decay),
                      dict(params=[p for p in trainable if p.ndim < 2], weight_decay=0.)]
        cls = torch.optim.AdamW if self.optimizer == "adamw" else torch.optim.Adam
        return cls(groups, lr=lr, fused=trainable[0].is_cuda)


def seed_stage(seed, dev):
    # Avoid torch.manual_seed, which also reseeds unrelated CUDA devices.
    torch.random.default_generator.manual_seed(seed)
    if dev.type == "cuda":
        torch.cuda.default_generators[dev.index].manual_seed(seed)


@contextmanager
def training_runtime(dev, deterministic):
    """Confine RNG and strict algorithm settings to this fit, including failures."""
    mode = torch.get_deterministic_debug_mode()
    workspace = deterministic and dev.type == "cuda" and "CUBLAS_WORKSPACE_CONFIG" not in os.environ
    if workspace:
        os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    try:
        with torch.random.fork_rng(devices=[dev.index] if dev.type == "cuda" else []):
            if deterministic:
                torch.use_deterministic_algorithms(True)
            yield
    finally:
        torch.set_deterministic_debug_mode(mode)
        if workspace:
            os.environ.pop("CUBLAS_WORKSPACE_CONFIG", None)
