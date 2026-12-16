"""Read the two original CLI state dicts with their verified token order."""

import hashlib
import json
from functools import lru_cache
from pathlib import Path

from clash_predictor.data.encoding import validate_partial
from clash_predictor.vocab import Vocabulary
from .checkpoint import read_weights, restore_network
from .mlp import TorchModel

HISTORY = Path(__file__).resolve().parents[2] / "models/historical/cli"
CE = "data-volume_20260328_114520_r0_200k.pt"
ML = "ml_ml-mask-dist_20260329_124342_r0_low-k.pt"
TOWERS = frozenset({"Cannoneer", "Dagger Duchess", "Royal Chef", "Tower Princess"})
# Neither raw state dict binds its columns to names or records the objective.
VOCAB_HASH = "af95f77988d3"
SHA256 = {
    CE: "2dd2d46c9c5fb1f400e70b471613a1ce958b5f316148a9a54107d849423a8d7e",
    ML: "75e5761a1c51c5f4a4d3f8bda51d9da3bcaad0ad0e5b26cc3a912acfc56f3b1a",
}


@lru_cache(maxsize=2)
def _load(directory, name):
    from torch.nn.functional import pad

    path = directory / name
    try:
        tokens = json.loads((directory / "vocab.json").read_text(encoding="utf-8-sig"))
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
    except FileNotFoundError as error:
        raise ValueError(f"missing historical router file {error.filename}, supply --model PATH") from error
    if digest != SHA256[name]:
        raise ValueError(f"unexpected historical checkpoint contents: {path}")
    if not isinstance(tokens, list) or not all(isinstance(t, str) for t in tokens):
        raise ValueError("invalid historical vocabulary")
    vocab = Vocabulary({"tokens": tokens, "playable_tokens": [t for t in tokens if t not in TOWERS],
                        "tower_troops": sorted(TOWERS), "vocab_hash": VOCAB_HASH})
    # Fixed dimensions from the original sidecars. No modern training provenance
    # or partition is implied by adapting these inference-only artifacts.
    meta = {**vocab.metadata(), "kind": "torch", "embed_dim": 64, "hidden": [256, 128],
            "dropout": 0.2, "evo_mode": "default", "task": "loo" if name == CE else "multilabel"}
    state = read_weights(path)
    if name == CE:
        state["embed.weight"] = pad(state["embed.weight"], (0, 0, 0, 1))
    return TorchModel(restore_network(TorchModel, meta, vocab.size, state), meta)


def historical_model(reveals):
    """The original router uses CE only with seven reveals."""
    if type(reveals) is not int or not 1 <= reveals <= 7:
        raise ValueError("expected 1 to 7 reveals")
    return _load(HISTORY.resolve(), CE if reveals == 7 else ML)


def historical_scores(cards, tower):
    validate_partial(cards, tower)
    model = historical_model(len(cards))
    scores = model.score_partial([{"cards": cards, "tower_troop": tower}])[0]
    return {t: float(p) for t, p in zip(model.vocabulary.tokens, scores) if t not in TOWERS}
