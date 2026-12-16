# Working on deck completion

The repository supports repeatable local studies when the source, runtime
and data are kept together. A checkout alone can exercise the entire model
pipeline. Reproducing a published score still requires the original rows
and mapping. The [historical notebook](research.md) records promising
retrieval and neural results, but overlapping archives and earlier splits
make those scores unsuitable as acceptance thresholds.

## Check the installation

Follow the [setup instructions](../README.md#first-run-from-a-fresh-checkout).
Run from the checkout root. The scripts use the current directory for
research files and load the pinned vocabulary relative to the source.
There is no package installation step. Use the same interpreter for pip,
pytest and the CLI. On Windows, `.venv\Scripts\python.exe` works without
activating the environment.

- `python smoke.py` starts separate processes in a temporary directory.
  It checks split export, training, journal lookup, artifact verification,
  evaluation, benchmarking, model inference and retrieval. The synthetic
  IDs are undated so the default split is random. The training export
  alone supplies the retrieval pool.
- `python -m pytest tests/test_checkout.py` also runs the workflow with
  only the source package, launcher and pinned catalogue copied into an
  empty directory. Tests use synthetic inputs and mocked HTTP. Pytest
  sets one OpenMP and MKL thread unless overridden. Production training
  keeps the host defaults.
- `python -m pytest --durations=10` runs the full suite. CUDA checks
  skip on CPU. [CI](../.github/workflows/tests.yml) covers Linux with
  Python 3.10 and Torch 2.5.1 and Windows with Python 3.13 and a current
  CPU wheel. A green CPU job leaves GPU precision and memory untested.

## Start a real comparison

Obtain a prepared dataset or [collect and prepare one](../README.md#collect-and-resume-a-crawl).
In this example it lives at `data/datasets/replay.json.gz`. Create
`experiments/local/` first for reports. Use new output names on repeat runs.

```sh
python exp.py inspect --dataset replay.json.gz
python exp.py split --dataset replay.json.gz --benchmark-out experiments/local/fixed.json
python exp.py benchmark --dataset replay.json.gz --manifest experiments/local/fixed.json --out experiments/local/baselines.json
python exp.py run --dataset replay.json.gz --task multilabel --tag pilot --save pilot/net.pt
python exp.py list --tag pilot --evaluated validation --json
python exp.py eval --dataset replay.json.gz --model models/pilot/net.pt --partition validation --json
python exp.py benchmark --dataset replay.json.gz --manifest experiments/local/fixed.json --model net models/pilot/net.pt --compare hybrid/net net --out experiments/local/pilot.json
```

Inspect coverage and the number of unique players and builds before
interpreting a lift. Keep both retrieval and popularity baselines. Repeat
with independent training seeds before claiming an improvement. The
[benchmark guide](evaluation_and_benchmarking.md) explains how to lock a
candidate and use test once. **Standalone eval defaults to test** for
saved partitions for compatibility. Run and benchmark default to validation.

## Where changes belong

| Concern | Implementation and contract |
| --- | --- |
| Entry points | `exp.py` delegates to `cli.main(argv)`. `collect.py` shares collection handlers. `refresh_cards.py` updates the local API catalogue. |
| Experiment flags | `experiments/options.py` inside the package expands JSON recipes and validates axes before fitting. Use full flag names. A recipe key occurs once and explicit flags override its value. |
| Data and vocabulary | `data/` owns observations, projections, partitions and task masks. `vocab.py` binds names to model columns. Use the recorded mapping for historical inputs. |
| Training and scoring | `models/` owns networks and persistence. `experiments/` coordinates runs and paired evaluation. `prediction/` owns serving and retrieval. Test agreement on the same held-out contexts when changing scoring. |
| Local state | Root-level `data/`, `models/` and `experiments/` hold artifacts. Avoid importing from these directories. Shared test decks live in `tests/decks.py`. |

## File and automation contracts

- Dataset names resolve under `data/datasets/` unless an existing path
  in the working directory takes precedence. An explicit `data/datasets/`
  prefix works for new outputs too. Use absolute paths to avoid ambiguity.
  Relative checkpoint **writes** use `models/`. Checkpoint **reads**,
  manifest and report paths are relative to the working directory.
- New attempts go to ignored `experiments/local.jsonl`. Existing
  `experiments/results.jsonl` stays readable. Update scripts that tail
  the old file. Prefer `list --json` and `show ID --verify` to parsing
  raw events. `history --json` emits one object per line. See
  [experiment management](experiment_management.md) for recovery.
- `eval --json` emits one object with the partition, model, scoring
  version and full metrics including coverage and per-reveal scores.
  External checks add row counts, a digest and shared players when known.
  Check exit status before parsing stdout. Diagnostics go to stderr.
  Argument errors exit 2, ordinary run failures exit 1 and interrupted
  training exits 130. Collection has its own documented status codes.
- Treat the journal, raw data, checkpoints and reports as local research
  records. Back them up together. Save the source revision, pending diff,
  recipe, manifest, exact Python and wheel versions, driver and thread
  settings. Dependency ranges support development and cannot recreate
  an environment. Inspect `git status --short` before sharing a run.

## Troubleshooting

| Symptom | Check |
| --- | --- |
| Empty dataset or model list | A fresh checkout contains neither. Run the synthetic check first. |
| Missing historical router | Supply `--model models/pilot/net.pt` or use `--dataset NAME --model none` for retrieval alone. |
| No matching run | Try `list --status all --stale-ok`. Check the working directory and stderr for malformed journal lines. |
| Missing credentials | Set `CR_API_KEY` or configure the ignored `secret.py`. An explicit blank environment value disables fallback. Only live commands need credentials. |
| Pytest cannot write temp files | Set `TMPDIR` on Unix or `TEMP` and `TMP` on Windows to a writable private directory. Use `-p no:cacheprovider` if only the checkout cache is read-only. |
| Replay refuses a changed runtime | Recover the recorded environment and source or start a new study. Even an unrelated source edit can change the fingerprint. |

[Open research questions](developer_experience_and_integration_ideas.md)
