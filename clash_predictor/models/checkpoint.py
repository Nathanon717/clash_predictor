"""Strict, self-contained inference checkpoints. Sidecars are for inspection."""

import json
import os
import pickle
from pathlib import Path
from tempfile import NamedTemporaryFile

import torch

from clash_predictor.vocab import mapping_digest, resolve_model_vocabulary
from .base import MODEL_VERSION


def _atomic_write(path, write, *, replace=True):
    file = NamedTemporaryFile(dir=path.parent, delete=False)
    tmp = Path(file.name)
    try:
        with file:
            write(file)
        if replace:
            os.replace(tmp, path)
        else:
            # Publish a complete file exclusively. A competing writer cannot
            # replace an existing checkpoint between the check and publication.
            os.link(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def save_checkpoint(model, path, *, replace=True):
    path = Path(path)
    if path.suffix.lower() != ".pt":
        raise ValueError("use a .pt file for a model checkpoint")
    # Keep metadata restricted to the same portable values as experiment logs.
    raw = json.dumps(model.meta, indent=2, allow_nan=False)
    meta = json.loads(raw)
    state = {k: v.cpu() for k, v in model.net.state_dict().items()}
    _check_weights(state)
    payload = {"state_dict": state, "meta": meta, "meta_sha256": mapping_digest(meta)}
    _atomic_write(path, lambda f: torch.save(payload, f), replace=replace)
    _atomic_write(path.with_suffix(".meta.json"), lambda f: f.write(raw.encode("utf-8")), replace=replace)
    return path


def read_weights(path):
    try:
        return torch.load(path, map_location="cpu", weights_only=True)
    except (pickle.UnpicklingError, EOFError, RuntimeError, IndexError, KeyError) as error:
        raise ValueError(f"invalid or unsupported weights-only checkpoint: {path}") from error


def _check_weights(state):
    if not isinstance(state, dict) or not state:
        raise ValueError("missing checkpoint weights")
    for key, value in state.items():
        if (not isinstance(value, torch.Tensor) or value.layout != torch.strided
                or value.dtype != torch.float32 or not torch.isfinite(value).all()):
            raise ValueError(f"expected finite float32 checkpoint weights for {key}")


def restore_network(target, meta, size, state):
    _check_weights(state)
    # Loading a model between experiments must not consume initialization RNG.
    with torch.random.fork_rng(devices=[]):
        net = target._build_from_meta(meta, size)
    try:
        net.load_state_dict(state, strict=True)
    except RuntimeError as error:
        raise ValueError(f"checkpoint weights do not match {target.kind} architecture: {error}") from error
    with torch.no_grad():
        net.embed.weight[net.embed.padding_idx].zero_()
    return net


def load_checkpoint(path, *, device, snapshot):
    from .mlp import TorchModel
    from .transformer import TransformerModel

    path = Path(path)
    if path.suffix.lower() != ".pt":
        raise ValueError("expected a .pt checkpoint, legacy pickle models are no longer supported")
    ckpt = read_weights(path)
    if (not isinstance(ckpt, dict) or not isinstance(ckpt.get("meta"), dict)
            or "state_dict" not in ckpt):
        raise ValueError("checkpoint has no model metadata with a verifiable vocabulary")
    meta = ckpt["meta"]
    try:
        version = meta.get("model_version", 1)
        if type(version) is not int or version not in (1, MODEL_VERSION):
            raise ValueError(f"unsupported model version: {version}")
        vocab = resolve_model_vocabulary(meta, snapshot)
        if ((version == MODEL_VERSION or "meta_sha256" in ckpt)
                and ckpt.get("meta_sha256") != mapping_digest(meta)):
            raise ValueError("checkpoint metadata digest mismatch")
        if version == MODEL_VERSION:
            required = {"task", "task_version", "evo_mode", "mapping", "mapping_sha256",
                        "train_target_ids", "train_input_ids"}
            if any(meta.get(k) is None for k in required):
                raise ValueError("incomplete model metadata")
        target = {"torch": TorchModel, "transformer": TransformerModel}.get(meta.get("kind"))
        if target is None:
            raise ValueError(f"unknown Torch checkpoint kind: {meta.get('kind')}")
        meta = {**meta, **vocab.metadata()}
        net = restore_network(target, meta, vocab.size, ckpt["state_dict"])
        model = target(net, meta)
        if version == MODEL_VERSION:
            if "pretrain_epochs" in meta and (model.kind != "torch" or model.task != "multilabel"):
                raise ValueError("unsupported embedding pretraining configuration")
            for key, params in (("n_params", net.parameters()),
                                ("n_trainable_params", (p for p in net.parameters() if p.requires_grad))):
                if key in meta and meta[key] != sum(p.numel() for p in params):
                    raise ValueError(f"{key} disagrees with checkpoint architecture")
    except (KeyError, TypeError, AttributeError, OverflowError) as error:
        raise ValueError(f"invalid checkpoint metadata: {error}") from error
    if device is not None:
        model.net.to(device)
    return model
