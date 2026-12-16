import json
from pathlib import Path

HISTORY = Path("models/historical/cli")
CE = "data-volume_20260328_114520_r0_200k.pt"
ML = "ml_ml-mask-dist_20260329_124342_r0_low-k.pt"
TOWERS = frozenset({"Cannoneer", "Dagger Duchess", "Royal Chef", "Tower Princess"})


def historical_scores(cards, tower):
    """Run the original CLI router with its own token order and padding."""
    import torch
    from .mlp import _build_net
    from clash_predictor.vocab import strip_evo

    multi = len(cards) < 7
    path = HISTORY / (ML if multi else CE)
    tokens = json.loads((HISTORY / "vocab.json").read_text())
    indices = {name: i for i, name in enumerate(tokens)}
    unknown = set(cards) - (indices.keys() - TOWERS)
    if tower not in TOWERS or tower not in indices:
        unknown.add(tower)
    if unknown:
        raise ValueError(f"Outside the historical vocabulary: {sorted(unknown)}")
    meta = json.loads(path.with_suffix(".meta.json").read_text())
    net = _build_net(meta["embed_dim"], meta["hidden"], meta["dropout"], size=len(tokens))
    state = torch.load(path, weights_only=True, map_location="cpu")
    if not multi:
        # The old CE embedding has no extra padding row.
        state["embed.weight"] = torch.nn.functional.pad(state["embed.weight"], (0, 0, 0, 1))
    net.load_state_dict(state)
    net.eval()
    with torch.inference_mode():
        logits = net(torch.tensor([[indices[c] for c in cards + [tower]]]))[0]
        seen = {strip_evo(c) for c in cards}
        blocked = [i for i, t in enumerate(tokens) if t in TOWERS or strip_evo(t) in seen]
        logits[blocked] = -torch.inf
        scores = logits.sigmoid() if multi else logits.softmax(0)
    return {token: score for token, score in zip(tokens, scores.tolist()) if token not in TOWERS}
