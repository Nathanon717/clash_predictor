# clash_predictor

Predicts a Clash Royale opponent's hidden deck cards from what they've already
played plus their tower troop.

The training task is **leave-one-card-out**: given 7 cards and a tower troop,
predict the 8th. Training data is crawled breadth-first through public battle
logs from the official Clash Royale API.

This is an agent-first repo — there's no UI. Everything runs from the shell, and
every training run appends a record to `experiments/results.jsonl` so results
accumulate and stay comparable.

## Results

Three backends on a 73k-deck ranked dataset (deck-level train/test split,
117,488 leave-one-out samples):

| backend       | top-1     | top-3     | top-5     | ECE       |
| ------------- | --------- | --------- | --------- | --------- |
| `transformer` | **0.260** | **0.447** | **0.539** | 0.056     |
| `torch`       | 0.256     | 0.441     | 0.534     | **0.011** |
| `sklearn`     | 0.240     | 0.420     | 0.515     | 0.078     |

Random guessing over the ~120-token vocabulary would be under 1%, so the top-5
number means the true 8th card is in a five-card shortlist about half the time.
No single metric is fixed as "the" target yet — every run reports the full set,
including `robust@k` (top-5 accuracy from only `k` revealed cards).

## Setup

Python 3.10 with a CUDA build of PyTorch:

```bash
pip install -r requirements.txt
```

Collection needs a Clash Royale API key — set `CR_API_KEY` in the environment,
or copy `secret.example.py` to `secret.py` (git-ignored) and fill it in.
Training and evaluation need no key.

Datasets (`data/datasets/*.json.gz`) and trained models (`models/*`) are
git-ignored; collect and train to regenerate them.

## Usage

```bash
python refresh_cards.py    # pull the authoritative card list -> cards.json
python -m pytest           # test suite (fast; some tests need network)
```

Collect a dataset (BFS crawl of the API):

```bash
python collect.py --out ranked_100k.json.gz --target 100000 --dedupe
python collect.py --out ranked_100k.json.gz --target 200000 --extend   # resume/grow
```

Run experiments — this is the main interface:

```bash
python exp.py run   --dataset ranked_100k.json.gz --backend torch --embed 128 --hidden 512,256 --save m1.pt
python exp.py run   --dataset ranked_100k.json.gz --backend transformer --embed 128 --heads 4 --layers 3 --save t1.pt
python exp.py sweep --dataset ranked_100k.json.gz --evo default,ignore,both --hidden "512,128|1024,256"
python exp.py list  --sort top1
python exp.py show  <run_id>
python exp.py eval  --model models/m1.pt --dataset ranked_100k.json.gz
python exp.py datasets | models
```

## Layout

Small single-purpose modules sharing one vocabulary:

| file              | role                                                                                                                                       |
| ----------------- | ------------------------------------------------------------------------------------------------------------------------------------------ |
| `cards.json`      | Committed snapshot of the API card list. Regenerate with `refresh_cards.py`.                                                                 |
| `vocab.py`        | Builds `full_vocab` from `cards.json` (`X` and `Evo X` are distinct tokens) plus tower troops. `vocab_hash` stamps checkpoints and results.   |
| `config.py`       | Paths and API access.                                                                                                                        |
| `collect.py`      | BFS crawl of `/players/{tag}/battlelog`; keeps 1v1 collection-deck battles, walks opponent tags outward, retries on 429/5xx.                  |
| `data.py`         | Load/save, validation, dedupe, and `deck_split` — all 8 leave-one-out rows of a deck stay on one side of the split.                           |
| `encode.py`       | The leave-one-out framing. Sparse multi-hot for sklearn, token-id sequences for torch. `evo_mode` is `default` / `ignore` / `both`.           |
| `models.py`       | Three backends behind one interface: `SklearnModel`, `TorchModel` (embedding + masked sum-pool + MLP), `TransformerModel` (CLS + encoder).    |
| `eval.py`         | `full_report`: top-1/3/5, calibration (`ece`), and `robust@k`.                                                                                |
| `exp.py`          | The runner. Trains, evaluates, and logs to `experiments/results.jsonl`.                                                                      |

A trained model is only valid against the `cards.json` that produced it —
checkpoints carry a `vocab_hash` and refuse to load on a mismatch.

## Conventions

Card names are the exact API strings (`"P.E.K.K.A"`, `"Mini P.E.K.K.A"`,
`"The Log"`); the evolution prefix is `"Evo "` with a trailing space.
