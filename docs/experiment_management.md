# Experiment management

## Can we conduct reliable research?

For a local, sequential study, yes, provided we freeze the question and retain
the inputs. A large sweep can still select a lucky seed, overfit validation or
give one objective far more updates. The runner records enough to audit those
choices. It cannot infer whether a comparison answers the intended question.

The primary task is to recover hidden cards given a tower and a uniformly
sampled revealed subset. Use mean Recall@H across all seven reveal counts.
For a dedicated last-card study, choose top-1 in advance. These battle logs
do not reveal play order. See [evaluation](evaluation_and_benchmarking.md)
for the estimand and [dataset engineering](dataset_engineering.md) for the
observation unit, split strategies, versioning and known archive overlap.

## A reproducible study

1. Save a clean code revision, dependency environment, dataset and mapping.
   Record the hypothesis, primary endpoint, compute budget, seeds, eligibility
   rule and stopping rule before looking at validation scores. Use fixed
   dates when comparing successive collections. Inspect mode, owner and build
   overlap and unsupported cards. Reserve test for a locked decision.
2. Freeze the benchmark on the exact same corpus and split. Train on the
   training fold and tune on validation. Include cheap retrieval and popularity
   baselines. Compare matched training seeds with the same reveal masks.
3. Check seed spread, updates, coverage and per-reveal performance. Use the
   paired benchmark for uncertainty and hybrid routing. Keep its JSON and the
   manifest beside the study notes. A sweep ranking alone cannot establish
   that a small improvement will generalize.

Run the [example recipe](../experiments/example.json) from the project root
using an available prepared dataset. Keys are long CLI flags without leading dashes. Use strings
for comma lists and hidden-layer alternatives, numbers for scalars and true
for switches. Omit unused switches. Explicit scalar arguments override the
recipe. Mutually exclusive flags still conflict. Paths resolve from the
working directory using the usual dataset and model directories.

```sh
python exp.py split --dataset broad_20261216_levels.json.gz --vocab dataset --split-seed 42 --benchmark-out frozen.json
python exp.py sweep --config experiments/example.json --max-runs 6 --dry-run
python exp.py sweep --config experiments/example.json --max-runs 6
python exp.py list --tag mlp-rate-v1 --stale-ok --summary
python exp.py models --verify
python exp.py benchmark --dataset broad_20261216_levels.json.gz --manifest frozen.json --model net models/mlp-rate-v1/net-1.pt --model net models/mlp-rate-v1/net-2.pt --model net models/mlp-rate-v1/net-3.pt --compare hybrid/net net --out validation.json
```

Check the printed grid before selecting model paths. The example benchmarks
the first learning rate, with three paired seeds. For the final assessment
use the locked model paths, a fresh output and `--partition test`. A single
`run` accepts the same recipe with one value per axis and a literal save path.
Both training commands score validation by default. Only `run` accepts
`--evaluate test`. Replaying a test run also accesses test.

## Configuration and cost

Sweeps take the Cartesian product of evo, hidden (separate architectures with
`|`, use `linear` for no hidden layers), heads, layers, dim-ff, lr, batch,
embed, dropout, seed, optimizer, weight-decay, schedule, warmup-steps and
masks-per-deck where applicable. Hidden weights are a single training
distribution. Model seed, mask seed and split seed have different roles.
The grid rejects duplicate axis values, invalid model combinations and
colliding paths before fitting. Dry runs also construct partitions and
write no events. Training-dependent checks such as the number of usable
examples and available warmup updates still occur at fit time.

The runner streams combinations, loads the corpus once and reuses the most
recent partition for identical split options. It holds the completed records
and reserved path names in memory. Use `--max-runs` to cap a grid. Avoid
editing code or input files during a sweep. Environment and source identity
are sampled once at launch.

Equal epochs can give radically different update counts across objectives.
The [training audit](training_infrastructure.md) observed 7 multilabel
updates versus 52 LOO updates per epoch on one replay, with a reversal in
model ordering at comparable updates. Summary counts include embedding
pretraining and all executed updates, including those after the best epoch.
Inspect history, contexts, best epoch, runtime and peak memory as appropriate.
Resumed training time covers only that invocation.

## Query and compare

Replace the uppercase placeholders with IDs from the runner. Run lookup
accepts unique prefixes. Use the full sweep ID for recovery.

```sh
python exp.py list --status all --json --limit 100
python exp.py list --sweep SWEEP_ID --summary
python exp.py list --comparable RUN_ID --sort mean_recall
python exp.py list --task loo --seed 42 --evaluated validation --sort top1 --stale-ok
python exp.py show RUN_ID --verify
python exp.py replay RUN_ID --save replicated.pt
```

- The default list filters to completed runs using a pinned or current
  catalogue vocabulary. Use `--stale-ok` for other snapshots. Explicit sweep,
  comparison and nondefault status queries include older vocabularies.
  `--json` emits an array. The limit applies per protocol and separately
  to unfinished or failed attempts. Summaries use all matches.
- Protocol groups require the same ordered corpus, split version, settings
  and all three fold memberships, evaluated fold, mapping, target semantics,
  task and evaluation versions, scored/input counts, mask settings and source
  digest. Default and both can share exact targets. Ignore is separate.
  LOO and multilabel can answer the same evaluation question. Last-only
  and full reports remain separate. Results without this evidence or any
  scored decks are unranked. Lower ECE and Brier are better.
- Summaries group the configuration excluding initialization seed, then
  rank means only among configurations with identical seed sets. SD is the
  sample standard deviation across seeds. A single seed has no SD. Repeated
  seeds for the same configuration are rejected. Narrow to a sweep to avoid
  counting replays. An incomplete panel can still be biased by failures.
  Check the planned count and inspect failures before selecting a winner.
- A changed training population, for example a data-volume ablation, gets a
  separate group even with identical test rows. Such studies need a planned
  common holdout and an explicit account of the treatment difference.

## Provenance, recovery and retention

New attempts append to the ignored `experiments/local.jsonl`. Back it up with
the dataset and checkpoints. Existing `experiments/results.jsonl` records
remain readable through the same commands. Leave them in place and avoid
copying them into the local journal, which would duplicate IDs.
Review local paths, tags and errors before sharing it. Version 2 events
contain UTC times, UUID, effective CLI config, mapping and row digests,
source fingerprint, Git HEAD and dirty flag when available, Python, OS,
NumPy, Torch, CUDA, GPU and thread information. Completed records add
the partition, training history, coverage, metrics and any checkpoint hash.
The source digest covers Python under `clash_predictor/` and `exp.py`,
including uncommitted changes. A digest cannot recreate missing files.
Archive the actual source, data and environment separately.

Writers lock and flush each event. Malformed lines, digest mismatches and
duplicate terminal events produce file and line diagnostics. A torn last
line is isolated on the next append. Preserve the original journal when
investigating corruption. `training.read_results()` folds events by ID and
returns completions by default. Raw line counts are not run counts.
Checksums detect accidental changes and provide no authentication.

- Argument and dataset loading errors can occur before a run ID exists.
  Once launched, exceptions become failed attempts and Ctrl+C becomes
  interrupted. A start without a terminal event can mean a running process,
  hard kill or journal failure. Check the process before retrying.
- Repeat the sweep command with `--resume-sweep SWEEP_ID` to retry unfinished
  cells from scratch. The plan checks grid, tag, output template, corpus,
  metadata, mapping, source and runtime. It verifies saved checkpoints before
  skipping completed cells. Use one controller per sweep. By default failures
  allow other cells to run and cause a nonzero exit. `--fail-fast` stops early.
- For within-run recovery, use `run --state trial.train`, then repeat with
  `--resume trial.train` in place of `--state`. The mutable epoch state is
  separate from inference weights. A resumed attempt records the incoming
  state digest. See [training recovery](training_infrastructure.md).
- `replay` refits a completed v2 run from initialization with its embedded
  mapping and original configuration. It checks source, runtime, rows and
  regenerated partition before fitting. Use `--dataset` for an identical
  relocated file. The new record links to the original. Metric differences
  return a nonzero exit. Deterministic mode helps, but drivers, hardware
  and numerical libraries can still affect results. Use `eval` to rescore
  existing weights without fitting.
- Relative artifact paths stay inside `models/`. Absolute paths remain
  supported. Use new names, with `{index}` or `{seed}` for grids. Publication
  uses same-directory hard links and requires filesystem support. The
  runner refuses to overwrite a checkpoint or its inspection sidecar.
  Checkpoint, sidecar and journal are separate writes. A crash can leave an
  orphan. Inspect and archive it before retrying. `models --verify` checks
  tracked checkpoint bytes, reports missing files and lists untracked local
  models. The embedded metadata is authoritative. Hashes do not cover the
  optional sidecar. Retain the journal, benchmark reports and selected
  checkpoints together, including all seeds of reported methods.

## Historical evidence

`python exp.py history --json` emits one JSON object per evidence item without
changing the archives or inserting old scores into the journal. Filter with
`--kind` and `--search`, for example `history --search mask-dist --json`.
Search covers indexed names and fields. Logs are indexed by path and digest,
not parsed as scores. The local December audit found the following.

| Source | Evidence | Interpretation |
| --- | --- | --- |
| [Notebook](research.md) | 21 numbered entries, #0 through #20 | #0–8 cover scaling, inputs and populations. #9–10 cover retrieval and hybrids. #11–20 cover partial prediction, transfer and probes. |
| CLI archive | 38 rows across 17 CSVs | Preserve original columns and units. Some runs have only logs. |
| Web archive | 41 entries across 10 experiment groups | Preserve status and configuration, omitting long history arrays. |
| Offline W&B | 3 summaries | May duplicate web entries. No network sync or binary run loading. |
| Logs and notes | 53 logs and one accuracy note | Inspect directly for setup, failures, retries and missing scores. |
| Legacy journal | Four rows | Smoke run 20b64a59 and ranked baselines 5a492cb6, 20e8762f and fa4e45a0. |

These are evidence counts, not independent trials. Local archives are
Git-ignored and may be absent on another machine. Older splits leaked masked
siblings during model selection, sampling frames differed and some exports
overlap. The notebook's architecture ceiling, variant equivalence and hybrid
gains are historical hypotheses. Re-establish them with current partitions,
matched budgets and explicit retrieval coverage. Keep the original record
even where later work changes the interpretation.

[Further research questions](experiment_management_ideas.md)
