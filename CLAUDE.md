# CLAUDE.md

Guidance for Claude Code when working in this repo.

## Overview

Predicts a Clash Royale opponent's hidden deck cards from what's been revealed
plus their tower troop. The training task is **leave-one-card-out**: given 7
cards + tower troop, predict the 8th. Data is crawled breadth-first through
battle logs from the official API (via the `proxy.royaleapi.dev` proxy).

This is an agent-first repo — no UI. Everything runs from the shell, and every
training run is logged so results accumulate and stay comparable. The only goal
is model quality.

## Environment

pyenv Python **3.10.5** — `C:\Users\mingu\.pyenv\pyenv-win\versions\3.10.5\python.exe`.
Has CUDA `torch 2.5.1+cu121`. `pip install -r requirements.txt` for the rest.

## Commands

```bash
python refresh_cards.py                 # pull authoritative card list -> cards.json
python -m pytest                        # test suite (fast, some need network)

# data collection (BFS crawl of the API)
python collect.py --out ranked_100k.json.gz --target 100000 --dedupe
python collect.py --out ranked_100k.json.gz --target 200000 --extend   # resume/grow

# experiments — the main interface
python exp.py run   --dataset ranked_100k.json.gz --backend torch --embed 128 --hidden 512,256 --save m1.pt
python exp.py run   --dataset ranked_100k.json.gz --backend transformer --embed 128 --heads 4 --layers 3 --save t1.pt
python exp.py sweep --dataset ranked_100k.json.gz --evo default,ignore,both --hidden "512,128|1024,256"
python exp.py list  --sort top1
python exp.py show  <run_id>
python exp.py eval  --model models/m1.pt --dataset ranked_100k.json.gz
python exp.py collect --out ranked_100k.json.gz --target 100000   # thin wrapper over collect.py
python exp.py datasets | models
```

## Architecture

Small single-purpose modules sharing one vocabulary:

- **`cards.json`** — committed snapshot of the API card list (playing cards,
  evolution-capable cards, tower troops). Regenerate with `refresh_cards.py`.
- **`vocab.py`** — builds `full_vocab` from `cards.json`: sorted tokens (`X` and
  `Evo X` are distinct) + tower troops, plus `token_to_idx` / `idx_to_token`.
  `vocab_size` is every model's input/output dim. `vocab_hash` (12 hex chars)
  identifies the vocab and is stamped into checkpoints and result records —
  refreshing `cards.json` changes it and invalidates saved models.
- **`config.py`** — paths + API access. Key comes from `CR_API_KEY` env var, or
  `secret.py` (git-ignored). The proxy's own IP is whitelisted on the dev
  account, so collection works from any machine.
- **`collect.py`** — BFS crawl of `/players/{tag}/battlelog`. Keeps 1v1
  collection-deck battles (Path of Legend / Ranked / Ladder), walks opponent
  tags outward, retries on 429/5xx. `--extend` resumes into an existing dataset.
  Writes gzipped ndjson with a leading `_meta` line; prints a JSON stats blob.
- **`data.py`** — dataset load/save, `is_valid_deck` / `clean`, `dedupe`, and
  `deck_split` (deck-level — all 8 leave-one-out rows of a deck stay on one side
  of the train/test boundary; never split at the sample level).
- **`encode.py`** — the leave-one-out framing. `encode_sparse` → CSR multi-hot
  for sklearn; `encode_sequences` → token-id lists for torch. `evo_mode` is
  `default` / `ignore` (strip `Evo `) / `both` (input sets both bits).
- **`models.py`** — three backends behind one interface (`.proba(decks, evo_mode)`
  → `(probs[n, vocab_size], y)`, `.save` / `.load`):
  - `SklearnModel` — `MLPClassifier`, `joblib` `.pkl` + `.meta.json` sidecar.
  - `TorchModel` — embedding + masked sum-pool + MLP head.
  - `TransformerModel` — embedding + prepended CLS token + `TransformerEncoder`
    (norm-first, GELU, no positional encoding — the context is an unordered set;
    a learned type embedding marks the CLS slot), CLS output → vocab head.
  - Both torch backends save a `{state_dict, meta}` dict — **self-describing**,
    `.load` (via `load_model`) dispatches on `meta["kind"]`, needs no
    hyper-params, and refuses a vocab-hash mismatch.
- **`eval.py`** — `full_report`: top-1/3/5, `ece` (calibration), and
  `robust@k` (top-5 accuracy given only k revealed cards + tower).
- **`exp.py`** — the runner. `run` / `sweep` train + evaluate and append a JSON
  record to `experiments/results.jsonl`. `list` ranks logged runs (hides
  stale-vocab runs unless `--stale-ok`).

## Conventions

- Card names are the exact API strings (`"P.E.K.K.A"`, `"Mini P.E.K.K.A"`,
  `"The Log"`); `Evo` prefix is `"Evo "` with a trailing space.
- A trained model is only valid against the `cards.json` / `vocab.py` that
  produced it; `vocab_hash` is the check.
- No metric is fixed as "the" target yet — every run reports the full set;
  `exp.py list` defaults to ranking by top-1.
- `secret.py` and `data/datasets/*.json.gz` and `models/*` are git-ignored.
