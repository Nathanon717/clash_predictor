"""Shared CLI flags, recipe expansion and grid construction for experiments."""

import argparse
import json
from pathlib import Path

from clash_predictor.data.task import TASKS


def _parse_layers(value: str) -> tuple[int, ...]:
    if value == "linear":
        return ()
    return tuple(int(x) for x in value.split(","))


def axes_for(a: argparse.Namespace) -> dict[str, list]:
    if a.monitor == "mean_recall" and not a.robustness:
        raise ValueError("--monitor mean_recall requires full validation, omit --last-only")
    if a.task == "multilabel" and not a.robustness:
        raise ValueError("--last-only is limited to the loo task")
    if a.pretrain_epochs is not None and (a.task != "multilabel" or a.backend != "torch"):
        raise ValueError("--pretrain-epochs requires --backend torch --task multilabel")
    if a.save and Path(a.save).suffix.lower() != ".pt":
        raise ValueError("use a .pt file for --save")
    axes = {"evo_mode": a.evo.split(",")}
    if a.backend == "torch":
        if any(value is not None for value in (a.heads, a.layers, a.dim_ff)):
            raise ValueError("--heads, --layers and --dim-ff apply only to transformer")
        hidden = a.hidden if a.hidden is not None else "512,256"
        axes["hidden"] = [_parse_layers(x) for x in hidden.replace("|", ";").split(";")]
    else:
        if a.hidden is not None:
            raise ValueError("--hidden applies only to torch, use --dim-ff for transformer")
        axes["heads"] = list(map(int, (a.heads or "4").split(",")))
        axes["layers"] = list(map(int, (a.layers or "3").split(",")))
        axes["dim_ff"] = [None] if a.dim_ff is None else list(map(int, a.dim_ff.split(",")))
    for key, cast in (("lr", float), ("batch", int), ("embed", int), ("dropout", float), ("seed", int),
                      ("optimizer", str), ("weight_decay", float), ("schedule", str),
                      ("warmup_steps", int), ("masks_per_deck", int)):
        raw = getattr(a, key)
        try:
            axes[key] = list(map(cast, raw.split(",")))
        except ValueError as error:
            flag = key.replace("_", "-")
            raise ValueError(f"--{flag} expects {cast.__name__} values, got {raw!r}") from error
    return axes


def base_params(a: argparse.Namespace) -> dict:
    return {
        "backend": a.backend, "dataset": a.dataset, "device": a.device,
        "task": a.task, "mask_seed": a.mask_seed, "pretrain_epochs": a.pretrain_epochs,
        "hidden_weights": None if a.hidden_weights is None else list(map(float, a.hidden_weights.split(","))),
        "max_iter": a.max_iter, "patience": a.patience,
        "val_batch": a.val_batch, "micro_batch": a.micro_batch, "clip_grad": a.clip_grad,
        "min_delta": a.min_delta, "monitor": a.monitor, "precision": a.precision,
        "deterministic": a.deterministic,
        "test_frac": a.test_frac, "val_frac": a.val_frac, "split": a.split,
        "battle_type": a.battle_type, "val_from": a.val_from, "test_from": a.test_from,
        "split_seed": a.split_seed, "weighting": a.weighting, "evaluate": a.evaluate,
        "sample": a.sample, "dedupe": a.dedupe, "robustness": a.robustness,
        "save": a.save, "tag": a.tag,
    }


def add_partition(sp: argparse.ArgumentParser) -> None:
    from clash_predictor.data.splitting import SPLITS, WEIGHTINGS

    sp.add_argument("--split", choices=SPLITS, default="auto",
                    help="auto uses battle time when available, random for entirely undated data")
    sp.add_argument("--battle-type", help="require the exact row type, e.g. pathOfLegend or PvP")
    sp.add_argument("--val-from", help="inclusive UTC validation start, paired with --test-from")
    sp.add_argument("--test-from", help="inclusive UTC test start, paired with --val-from")
    sp.add_argument("--split-seed", type=int, default=42, help="independent of model initialization")
    sp.add_argument("--test-frac", type=float, default=0.2)
    sp.add_argument("--val-frac", type=float, default=0.1)
    sp.add_argument("--sample", type=int, help="cap training rows after weighting")
    group = sp.add_mutually_exclusive_group()
    group.add_argument("--weighting", choices=WEIGHTINGS, default="frequency",
                       help="training only, one row per observation, build, owner/build or owner")
    group.add_argument("--dedupe", action="store_true", help="alias for --weighting unique")


def add_common(sp: argparse.ArgumentParser) -> None:
    sp.add_argument("--config", help="JSON object of run or sweep options, overridden by CLI flags")
    sp.add_argument("--dataset", required=True, help="gzip path or name under data/datasets/")
    sp.add_argument("--vocab", default="auto",
                    help="auto (the dataset's embedded vocabulary, else pinned), dataset, pinned, "
                         "or path to a vocabulary snapshot")
    sp.add_argument("--backend", choices=["torch", "transformer"], default="torch")
    sp.add_argument("--task", choices=TASKS, default="loo",
                    help="loo hides one card, multilabel predicts all missing cards (Torch backends)")
    sp.add_argument("--mask-seed", type=int, help="multilabel training masks and shuffle (default 0)")
    sp.add_argument("--hidden-weights", help="seven comma-separated training weights for 1..7 hidden cards")
    sp.add_argument("--hidden", help="MLP widths (default 512,256), or linear for no hidden layers")
    sp.add_argument("--pretrain-epochs", type=int,
                    help="fit LOO on the same split, then freeze its embeddings for the multilabel MLP")
    sp.add_argument("--device", choices=("cpu", "cuda"), help="training device (default CUDA if available)")
    sp.add_argument("--evo", default="default", help="default|ignore|both (sweep: comma list)")
    sp.add_argument("--lr", default="0.001", help="peak learning rate (default 0.001)")
    sp.add_argument("--optimizer", default="adam", help="adam or adamw (decoupled decay)")
    sp.add_argument("--weight-decay", default="0", help="matrix weights only, including embeddings")
    sp.add_argument("--schedule", default="constant", help="constant or cosine to 1%% of peak")
    sp.add_argument("--warmup-steps", default="0", help="linear warmup in optimizer updates per stage")
    sp.add_argument("--clip-grad", type=float, help="maximum global gradient norm per update")
    sp.add_argument("--batch", default="1024", help="examples per optimizer update")
    sp.add_argument("--micro-batch", type=int, help="split optimizer batches to limit activation memory")
    sp.add_argument("--val-batch", type=int, default=4096, help="maximum validation contexts per forward")
    sp.add_argument("--masks-per-deck", default="1", help="independent multilabel passes per epoch")
    sp.add_argument("--precision", choices=("fp32", "bf16", "fp8"), default="fp32",
                    help="bf16/fp8 use low-precision CUDA compute for training only (fp8 requires sm_89+)")
    sp.add_argument("--deterministic", action="store_true", help="require deterministic Torch algorithms")
    sp.add_argument("--embed", default="64", help="MLP embed dim / transformer d_model")
    sp.add_argument("--heads", help="transformer attention heads (default 4)")
    sp.add_argument("--layers", help="transformer encoder layers (default 3)")
    sp.add_argument("--dim-ff", help="transformer feedforward width (default 4 x embed)")
    sp.add_argument("--dropout", default="0.2", help="dropout probability (default 0.2)")
    sp.add_argument("--max-iter", dest="max_iter", type=int, default=60)
    sp.add_argument("--patience", type=int, default=6)
    sp.add_argument("--monitor", choices=("val_loss", "mean_recall"), default="val_loss",
                    help="select weights by validation loss or full sampled mean recall")
    sp.add_argument("--min-delta", type=float, default=1e-5, help="absolute patience threshold")
    add_partition(sp)
    sp.add_argument("--seed", default="42")
    scoring = sp.add_mutually_exclusive_group()
    scoring.add_argument("--robustness", action="store_true", default=True,
                         help="score all partial reveal counts (default)")
    scoring.add_argument("--last-only", dest="robustness", action="store_false",
                         help="skip partial evaluation for a faster LOO run")
    sp.add_argument("--save", default=None, help="persist under models/ (sweep supports {seed} and {index})")
    sp.add_argument("--tag", default=None)


def _unique_options(pairs):
    options = {}
    for key, value in pairs:
        if key in options:
            raise ValueError(f"duplicate config option {key!r}")
        options[key] = value
    return options


def configured_arguments(argv: list[str]) -> list[str]:
    """Reuse argparse's conversions, choices and conflict checks for recipes."""
    if not argv or argv[0] not in ("run", "sweep"):
        return argv
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    parser.add_argument("--config", action="append")
    recipe, _ = parser.parse_known_args(argv[1:])
    if not recipe.config:
        return argv
    if len(recipe.config) != 1:
        raise ValueError("use --config only once")
    options = json.loads(Path(recipe.config[0]).read_text(encoding="utf-8-sig"),
                         object_pairs_hook=_unique_options)
    if not isinstance(options, dict):
        raise ValueError("--config expects a JSON object")
    tokens = []
    for key, value in options.items():
        if not key or key.startswith("-") or "=" in key or key in ("config", "help"):
            raise ValueError(f"invalid config key {key!r}")
        flag = "--" + key
        if value is True:
            tokens.append(flag)
        elif type(value) in (str, int, float):
            tokens.append(f"{flag}={value}")
        else:
            raise ValueError(f"config option {key} needs a string, number or true for a switch")
    return [argv[0], *tokens, *argv[1:]]
