# clash_predictor

Predicts a Clash Royale opponent's hidden deck cards from what they've already
played plus their tower troop.

The training task is **leave-one-card-out**: given 7 cards and a tower troop,
predict the 8th. Training data is crawled breadth-first through public battle
logs from the official Clash Royale API.

This is an agent-first repo — there's no UI. Everything runs from the shell, and
every training run appends a record to `experiments/results.jsonl` so results
accumulate and stay comparable.

## Predict from a partial deck

Run from the repository root. Quote names containing spaces.

```sh
python exp.py predict --seen Knight Zap --tower "Tower Princess" --dataset 50k_decks.json.gz --top 5
python exp.py predict --seen Knight Zap --tower "Tower Princess"
```

With a dataset, prediction streams decks containing every revealed card. Each
score is the fraction of matching decks containing that candidate. Repeated
observations count toward frequency. Tower troop only affects model inference.
For evaluation, keep held-out decks out of the retrieval pool.

Without a match or a dataset, the default local router uses the original
multi-label model for 1?6 revealed cards and the single-label model for 7.
It requires the two historical checkpoints and their original 164-token
vocabulary. For newer cards or a fresh checkout, pass `--model PATH` to use
a trusted current checkpoint. Scores exclude revealed cards and their variants.

## Local research files

- `data/datasets/` holds nine deck datasets. Four exports without the required
  record format or tower information live in `data/raw/` with collection metadata.
- `models/historical/{cli,web}/` holds the original checkpoints and sidecars.
  Only the two router checkpoints have been validated for current inference.
- [Research notebook](docs/research.md) records the original experiments.
  Historical scores used different splits and vocabularies. Keep them separate
  from new runs in `experiments/results.jsonl`.
- `experiments/historical/` contains CLI logs, CSVs, web experiment records,
  evaluation notes and offline W&B runs. Data, models, logs and credentials
  stay local and are excluded from Git.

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
python collect.py --out ranked_100k.json.gz --target 100000
python collect.py --out ranked_100k.json.gz --target 100000 --extend   # collect 100k more
```

`--target` counts newly accepted observations. Repeated compositions count by
default. With `--dedupe`, composition deduplication happens after collection and
the saved total can be lower. `--extend` skips saved observation IDs and adds
new rows. Use `--replace` to replace an existing dataset.

The final JSON reports the crawl status and separate counts for existing,
requested, accepted, collapsed, and saved rows. Exit codes are 0 for reaching
the target, 1 for exhaustion, 2 for API failure, 3 for timeout, and 4 for
output errors. Exhausted or timed-out crawls publish a partial dataset if
they accepted new observations. API failures and partial runs with zero new
observations leave existing datasets untouched.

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

Run the root scripts from the checkout. The Python package lives in `clash_predictor/`.

| Path inside the package | Responsibility |
| --- | --- |
| `cli.py` | Commands exposed by `exp.py` |
| `config.py`, `vocab.py` | Paths, API configuration and vocabulary from the root `cards.json` |
| `data/` | Collection, validation, deck splitting and encoding |
| `models/` | Scikit-learn, MLP, Transformer, shared PyTorch code and historical checkpoints |
| `prediction/` | Exact retrieval and partial-deck inference |
| `experiments/` | Training runs, results logging and evaluation |

The root `data/`, `models/` and `experiments/` directories hold datasets, checkpoints and run records.
Both `python collect.py` and `python exp.py collect` accept the same options.

A trained model is only valid against the `cards.json` that produced it —
checkpoints carry a `vocab_hash` and refuse to load on a mismatch.

## Conventions

Card names are the exact API strings (`"P.E.K.K.A"`, `"Mini P.E.K.K.A"`,
`"The Log"`); the evolution prefix is `"Evo "` with a trailing space.
