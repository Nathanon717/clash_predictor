# clash_predictor

Predicts a Clash Royale opponent's hidden deck cards from what they've already
played plus their tower troop.

Choose **multilabel** to rank all remaining cards from one to seven reveals,
or the default **loo** for the last card given the other seven. Both use a
known tower troop. Battle logs supply the deck composition. Randomly revealing
a subset approximates the information available during a game. The logs do
not establish which cards the opponent played first.

This is an agent-first repo — there's no UI. Everything runs from the shell, and
training attempts append start and terminal events to `experiments/local.jsonl`.
See [experiment management](docs/experiment_management.md) for JSON configurations,
sweep recovery, seed summaries, artifact checks and historical evidence.

## First run from a fresh checkout

Use Python 3.10+ from the repository root. Start with a virtual environment.

```sh
python -m venv .venv
```

Activate it with `.\.venv\Scripts\Activate.ps1` in PowerShell,
or `source .venv/bin/activate` in Bash on Linux or macOS. Then run

```sh
python -m pip install -r requirements-dev.txt
python -m pip check
python smoke.py
python exp.py --help
python -m pytest
```

The smoke check generates 40 synthetic decks, trains on CPU, verifies the
checkpoint, compares validation scores and tries both prediction routes. It
removes its temporary files. No API key, network, GPU or historical artifacts
are needed after installation. The scores say nothing about model quality.

For runtime only, install `requirements.txt`. To choose a particular CPU or
CUDA build, install the matching PyTorch wheel first. Training uses CUDA
when available unless you pass `--device cpu`.

The examples below assume local research files. See the [developer guide](docs/developer_experience_and_integration.md)
for file locations, troubleshooting and the first real experiment. To obtain
data, [collect observations](#collect-and-resume-a-crawl) or use a saved export.

## Predict from a partial deck

Run from the repository root. Quote names containing spaces.

```sh
python exp.py predict --seen Knight Zap --tower "Tower Princess" --dataset 50k_decks.json.gz --top 5
python exp.py predict --seen Knight Zap --tower "Tower Princess"
```

With a dataset, prediction streams decks containing every revealed card. Each
score is the fraction of matching observations containing that candidate.
Different battles with the same build each vote. Replays of an ID count once.
Towers pool by default. Add `--exact-tower` to require the observed tower,
`--details` for match and candidate counts on stderr, and `--model none`
to see abstentions without loading a checkpoint. A single match gives every
hidden card 100% empirical frequency. Treat small samples with caution.

For evaluation use `exp.py benchmark` or export only training observations
with `exp.py split --train-out`. See the [retrieval guide](docs/retrieval.md)
for reusable indexed queries, matching rules, validation results and limits.

Without a match or a dataset, the default local router uses the original
multi-label model for 1 to 6 revealed cards and the single-label model for 7.
It requires the two historical checkpoints and their original 164-token
vocabulary. For newer cards or a fresh checkout, pass `--model PATH` to use
a trusted checkpoint. Retrieval uses the dataset's vocabulary when it has a
recorded mapping. Model fallback uses the checkpoint's vocabulary and reports
unsupported card or tower names. Scores exclude revealed cards and their variants.
A plain card name means the base token in exact mode. Use a model trained with
`--evo ignore` when you only know base identities. A retrieval pool exported
by `split --evo ignore --train-out` also matches and returns base names.

For repeated queries use the [prediction API](docs/inference_and_hybrid_prediction.md).
Add `--last-card-model PATH` to specialize the seven-reveal fallback and
`--json` for ranked scores, support, score meaning and warnings. Omit
`--tower` only for pooled dataset retrieval. A miss then returns no guesses.
Ranking-only weights print as decimals.

## Train and compare the two tasks

Use a prepared file with an embedded vocabulary. Training uses it by default
and falls back to the pinned vocabulary for legacy files without one; pass
`--vocab PATH` to choose another. Keep validation and test separate.

```sh
python exp.py run --dataset replay.json.gz --vocab dataset --task loo --robustness --evaluate validation --save last.pt
python exp.py run --dataset replay.json.gz --vocab dataset --task multilabel --mask-seed 0 --evaluate validation --save partial.pt
python exp.py list --evaluated validation --sort mean_recall --stale-ok
python exp.py predict --seen Knight Zap --tower "Tower Princess" --model models/partial.pt
```

Both the sum-pooling MLP (`torch`) and `transformer` support both tasks. Multilabel
scores estimate individual inclusion probabilities. They need not sum to one.
With fewer than seven reveals, a LOO model only provides ranking weights.
Both tasks now evaluate all reveal counts by default. `--robustness` remains
accepted. Use `--last-only` for a faster LOO run.
Compare `recall_h1` through `recall_h7` on the same labels, masks and scored
population. The suffix counts **hidden** cards. In the older `robust@k`
names, k counts **revealed** cards.

**Scoring changed in version 2.** Checkpoints keep their token IDs. Scoring
now excludes illegal outputs before ranking, conditions LOO scores on valid
candidates, and evaluates all hidden labels per mask. New models also exclude
outputs absent from their training decks. Evaluation uses the saved evolution
mode. Re-evaluate old models before comparing scores. See the
[task audit and protocol](docs/task_formulation_and_encoding.md) and
[research ideas](docs/task_formulation_and_encoding_ideas.md).

See the [model implementation audit](docs/model_implementations.md) for
architecture settings, the optional frozen-embedding training path,
checkpoint compatibility and local performance measurements.
[Model research ideas](docs/model_implementations_ideas.md) are separate.

Start new multilabel comparisons from [baseline v1](docs/baseline.md), a tuned
sum MLP that gains 1.5 points of test Mean Recall@H over the CLI defaults.
Using retrieval first from four reveals adds another 5.2 points. The
[backoff chain](docs/backoff_chain.md) adds 1.3 more on validation and
leaves the MLP only contexts no recorded deck matches. Report miss recall,
its score on those, for MLP changes.

See the [training audit and runbook](docs/training_infrastructure.md) for
measured update budgets, optimizer settings, GPU memory, reproducibility
and interruption recovery. A multilabel epoch defaults to one context per deck. Use
`--masks-per-deck 8` to match LOO's example count and compare actual updates.

```sh
python exp.py run --dataset replay.json.gz --vocab dataset --task multilabel --masks-per-deck 8 --monitor mean_recall --state partial.train --save partial.pt
```

After an interruption, repeat the command with `--resume partial.train` in
place of `--state partial.train`. The two files serve different purposes.
Use the selected `.pt` for inference and the latest complete epoch in the
`.train` file for recovery.

## Benchmark a change

**Mean Recall@H** is the primary deck-completion metric. At each reveal count,
give the predictor as many guesses as there are hidden cards (H), measure
the fraction recovered, then average the seven scores equally. Keep
last-card accuracy, precision, calibration and coverage alongside it.

```sh
python exp.py split --dataset replay.json.gz --vocab dataset --benchmark-out fixed.json
python exp.py benchmark --dataset replay.json.gz --manifest fixed.json --model last models/last.pt --model partial models/partial.pt --compare partial last --out validation.json
```

This scores the checkpoints above, both retrieval-first hybrids, exact
retrieval with pooled and exact towers, and two popularity baselines on identical validation contexts.
Repeat `--model NAME PATH` under the same name for multiple training seeds.
Omit models to run the baselines alone. For small datasets, add
`--exhaustive` to `split` to use all 254 reveal subsets per deck.
The [benchmark guide](docs/evaluation_and_benchmarking.md) covers two frozen
datasets, population slices, paired uncertainty, limitations and the final
test procedure. [Research ideas](docs/evaluation_and_benchmarking_ideas.md)
are separate.

### Sealed test windows and real opponents

The Dec 17 05:00–12:35 test fold has been scored by several studies and now
works as a second validation set. [Sealed test windows](docs/sealed_test.md)
lists the windows frozen for confirmation, their decision rules and every look.

The owner's own battles are the real target distribution: crawl test players
recur in the retrieval pool more than a random opponent does. Log them and
score them with a pool frozen before each battle:

```sh
python -m experiments.own_opponents log
python -m experiments.own_opponents score --model PATH
```

The battle log keeps only recent battles, so run `log` at least every few
hours of play. `score` reads every observation file once into a cached pool
under `experiments/local/own/`. Rows read from the owner's log are left out.

## Local research files

These directories describe the original research machine. Git contains the
code, pinned vocabulary, manifests and notebook. The archives are optional.

- `data/datasets/` holds current datasets. The nine January and March 2026
  datasets live in `data/datasets/historical/`. Pass a path such as `historical/1million.json.gz`
  to use one. Four exports without the required
  record format or tower information live in `data/raw/` with collection metadata.
- `models/historical/{cli,web}/` holds the original checkpoints and sidecars.
  Only the two router checkpoints have been validated for current inference.
- [Dataset engineering audit and workflow](docs/dataset_engineering.md) covers
  measured archive overlap, sample bias, label coverage and reproducible splits.
  [Research ideas](docs/dataset_engineering_ideas.md) are separate.
- [Research notebook](docs/research.md) records the original experiments.
  Historical scores used different splits and vocabularies. Keep them separate
  from new runs in `experiments/local.jsonl`.
- `experiments/historical/` contains CLI logs, CSVs, web experiment records,
  evaluation notes and offline W&B runs. Data, models, logs and credentials
  stay local and are excluded from Git.

## Historical results

These scores predate separate deck-level validation and versioned holdouts.
Use a fresh baseline for new comparisons.

Three backends on a 73k-deck ranked dataset (deck-level train/test split,
117,488 leave-one-out samples):

| backend       | top-1     | top-3     | top-5     | ECE       |
| ------------- | --------- | --------- | --------- | --------- |
| `transformer` | **0.260** | **0.447** | **0.539** | 0.056     |
| `torch`       | 0.256     | 0.441     | 0.534     | **0.011** |
| `sklearn`     | 0.240     | 0.420     | 0.515     | 0.078     |

Here the true eighth card was in the five-card shortlist about half the time.
Current `robust@k` scores give the fraction of all hidden cards in the top
five after `k` reveals, averaged over masks.

## Credentials and local data

Collection needs a Clash Royale API key — set `CR_API_KEY` in the environment,
or copy `secret.example.py` to `secret.py` (git-ignored) and fill it in.
Requests go through `proxy.royaleapi.dev`. Your key must allow the proxy IP.
Use `python exp.py diagnose` to check live access before collecting.
Training and evaluation need no key.

Datasets (`data/datasets/*.json.gz`) and trained models (`models/*`) are
git-ignored; collect and train to regenerate them.

## Usage

```bash
python refresh_cards.py    # check and cache the live API card catalogue
python -m pytest           # run the offline suite
```

### Collect and resume a crawl

```bash
python collect.py diagnose --mode ladder --arena "Ultimate Clash Pit" --max-time 30
python collect.py --out arena.json.gz --target 500 --mode ladder --arena "Ultimate Clash Pit" --max-time 120
python exp.py collect --out broad.json.gz --target 10000 --max-time 300
```

Start with a diagnostic to see whether available logs contain the population
you want. The first collection uses an exact battle arena and Ladder mode.
Use the arena name reported by recent battle logs for your population.
The broad example omits population filters and accepts eligible single-player
collection-deck battles across the supported modes.

Collection chooses starting players automatically when you omit `--seed`.
It uses recent evidence in `data/raw/seed_pool.json`, the optional historical
arena candidates in `data/raw/arena_seeds.json`, and, when applicable, global
Ladder or Ranked leaderboards. The crawl never reads the logs of the tags in
`EXCLUDED_TAGS` (`clash_predictor/config.py`), even as a seed or a discovered
opponent. Those tags are the owner's own battles, kept as a real-opponent test
set. A
candidate's arena label or leaderboard position guides discovery. Only the
battle log determines whether a deck qualifies. The seed sources, reachable
opponents and available recent logs all shape the sample. Frequencies describe
the crawl, so a change of seeds or collection date can change them. Sparse
populations and historical date ranges can exhaust the available logs.

```bash
python exp.py diagnose --mode ranked --max-time 30
python collect.py --out controlled.json.gz --target 500 --seed "#TAG1" --seed "#TAG2" --workers 1
```

Repeat `--seed` to supply all starting tags explicitly and disable automatic
probing and reseeding. The crawler still visits opponents discovered in their
logs. Use one worker for a predictable traversal order in controlled replays.
A crawl starts at 8 parallel requests and adapts up to `--workers` (default 32).
It grows while responses stay fast, shrinks when latency doubles or requests
fail, and halves on a throttled response, then waits a minute before growing.
Both diagnostic commands check credentials, catalogue freshness, and candidate
logs without writing a dataset. They can refresh the local catalogue and seed
pool. Exit codes are 0 when an eligible log is found, 1 when no suitable log is
found, 2 for an API or argument error, and 3 for timeout.

Automatic discovery uses up to 12 requests before the crawl and 24 across
startup and reseeding combined, including leaderboard requests. The crawl
favors relevant opponents while periodically following other branches. It
stops after 80 consecutive crawl logs without a new eligible observation.
The `seed_discovery` report records starting tags, probe sources and yield,
leaderboard outcomes, and the exhaustion reason. The local pool stores up to
500 players and ages suitability evidence as battle logs rotate.

Each Ranked league has its own lane in the crawl queue and its own bucket in
the seed pool. A player joins the lane of the league of the latest Ranked
battle they were seen in. Players never seen in a Ranked battle share one
unranked lane. Pops take turns across lanes, so a sparse top league gets as
many logs as a crowded low one. A lane refills itself from opponents found in
its league's battles. When a lane drains, an automatic crawl refills it from
that league's seed pool bucket, which keeps the 100 most recently active
players of each league even when the main 500 are crowded out.
A crawl filtered with `--league` pops only those leagues' lanes, and falls
back to the other lanes only while every selected lane and its reserve is empty.

`python crawl_leagues.py run` crawls Ranked decks from the last two days in
equal rounds: 100,000 for league 1, then league 2, and so on through league 7,
then the next 100,000 each, indefinitely. Each league extends its own
`leagues_L<n>.json.gz`, so later batches skip earlier IDs. A league that runs
dry is retried after the others until it reaches the round's goal. Rerun the
command to resume after Ctrl+C. `python crawl_leagues.py status` prints the
per-league totals, and `python crawl_leagues.py stop` ends the crawl once the
current round completes (`stop --cancel` withdraws the request).

Each battle can give two observations: the opponent's deck and the log owner's.
An ID combines a player with a battle time, so reading both players' logs still
saves each player once per battle. A log holds many battles by its owner, so
owners' decks repeat more than opponents' do.

`--target` counts structurally valid observations in the requested population,
including decks with unfamiliar cards, towers, or variants. The training gzip
keeps its existing JSONL layout. Its rows project into a vocabulary built from
the run's catalogue snapshot, with numeric evolution levels and catalogue names,
and the gzip header embeds that mapping. Without any catalogue snapshot the run
falls back to the pinned vocabulary. `--extend` keeps every token of a catalogue
baseline and adds the current catalogue's new ones, so the vocabulary grows with
the game; a pinned baseline stays pinned. `--dedupe` collapses identical compositions in the training gzip.
`--extend` starts a fresh crawl and can revisit previously checked players.
It skips IDs from the existing training gzip and from earlier source exports,
including observations omitted by projection or composition deduplication.
Keep those source gzips alongside the training dataset. Extension checks the
recorded population settings and training vocabulary, and keeps prior runs
in `collection_history`. A relative-age filter resolves against the new
extension's start time. When older datasets lack source history or population
metadata, the report lists the missing provenance in `extension_warnings`.
A gzip with no source history can supply only IDs still present in training.
Use `--replace` to start over with the same output name.

The final JSON reports accepted source rows, projected rows, composition
collapses, and total saved training rows separately. It also reports structural
rejections, projection exclusions, and item-level catalogue coverage. Exit
codes are 0 for reaching the source target, 1 for exhaustion, 2 for API or CLI
errors, 3 for timeout, 4 for output or checkpoint errors, and 130 for Ctrl+C.
Exhausted or timed-out crawls publish a partial training gzip if they projected
new rows. API failures leave existing training data untouched. When a run
exports accepted rows, it publishes the source gzip before the training gzip.

```bash
python exp.py collect --out broad.json.gz --resume --max-time 300
python collect.py --out broad.json.gz --extend --target 10000 --max-time 300
```

Both commands resume the run saved for that output. The SQLite state in
`.collection/` beside the output keeps accepted rows, discovered players,
unfinished logs, original filters with their resolved UTC dates, seed
decisions and the catalogue snapshot. Resume inherits the target, seed
settings, worker count and deduplication policy. Pass `--workers` with
`--resume` to change the worker count. `--max-time` sets the crawl
cap for this invocation. Keep the state directory and referenced catalogue
snapshot until the output has been published successfully. An exhausted
frontier ends the run. Use `--extend` for another crawl after completion.
Keep `.collection/` if the exhausted run produced only a source gzip. Its
checkpoint links those raw IDs to the next extension. Each output permits
one collection writer at a time.

Use the first command after an interruption or a timeout. After the run is
finished, the extension example requests 10,000 additional observations.
For a filtered dataset, repeat the original population filters on extension.

The collector commits finished logs every 25 logs or every second. Ctrl+C
usually keeps all of them, and a killed process loses at most that batch. Resume
refetches dispatched logs that did not commit, and those logs may have rotated
since the previous attempt. Committed rows and their counters are retained.
Request totals include committed work from prior attempts and activity in
the current invocation. An interrupted or failed gzip export can be retried
from the same state. Progress reports show collected and remaining counts,
throughput and queued players. The final JSON records the stop reason.

The reported `source_path` points into an `observations/` directory beside
the output gzip. Source files are gzip JSONL with a leading metadata row
identifying the schema and catalogue snapshot. `player` is the observed deck's
owner and `opponent` the player they faced. `log.side` is `owner` when the deck
belongs to the player whose log was read, and `opponent` otherwise. Older source
files hold only opponents' decks and lack the field. Battle time comes from `battleTime` and collection time is the
local receive-and-process time, both in UTC. Arena, game mode, league, trophies
and trophy changes come from battle and participant fields. The result is
computed from crowns when both counts are available, and any API-supplied
result is stored separately. Cards and support cards keep their API fields,
including levels and variant metadata. Missing optional fields are null.
An explicit empty support list stays empty. The default training projection
keeps numeric evolution levels (`Evo Knight`, `Evo[2] Knight`). The legacy
pinned format maps positive levels to `Evo` tokens where those tokens exist.

Collection checks the catalogue at startup. The final JSON reports added,
missing, renamed or changed entries by ID. Catalogue checks are separate from
the battle-log request counts. If the endpoint is unavailable or the response
is incomplete, collection warns and uses the last successful snapshot when
available. Save `data/raw/catalogue/` with your source files to retain the
referenced snapshots and their first-seen dates across catalogue changes.
`refresh_cards.py` now updates this local cache. The committed `cards.json`
is the pinned legacy vocabulary for historical datasets, benchmarks and model
indices. New collections and preparations use the catalogue instead.

### Population filters

Both collection commands and `python exp.py prepare` accept the same filters.
With no filters, collection covers the four supported battle types below when
both sides have one player and use collection decks. Seeds determine where
the crawl starts, and players discovered in excluded battles can still lead to
eligible observations.

```bash
python collect.py --out ladder.json.gz --mode ladder --arena "Ultimate Clash Pit" --trophies 6000:7000
python exp.py prepare --source path/to/source.json.gz --out december.json.gz --mode ladder --mode ranked --battle-from 2026-12-01 --battle-to 2026-12-15
```

| Filter | Battle-log field and matching rule |
| --- | --- |
| `--mode` | `ladder` (`PvP`), `ranked` (`pathOfLegend`), `clan-war` (`riverRacePvP`), or `casual` (`casual1v1`). CLI names and API type aliases are case-insensitive. Classification uses the battle's `type` field. |
| `--arena` | Exact, case-sensitive battle arena name. |
| `--trophies MIN:MAX` | Inclusive range on the observed deck owner's `startingTrophies`. Either endpoint can be omitted, as in `6000:`. |
| `--league` | Positive integer league number on the observed deck owner's Ranked battle participant record. This restricts the selection to Ranked rows. |
| `--battle-from`, `--battle-to` | Inclusive UTC bounds on battle time. Use `YYYY-MM-DD` for the whole UTC day at that endpoint or an ISO 8601 timestamp such as `2026-12-15T12:00:00Z`. |
| `--max-battle-age DAYS` | Nonnegative whole days. The run resolves the interval from that many days before start through the start time, and intersects it with any explicit UTC bounds. |

Repeat mode, arena, trophy range, or league flags to accept any requested value
within that filter. A deck must satisfy every active filter and can enter the
selection only once. The sample battle logs contain match-level `leagueNumber`
for Ranked battles but lack a league number and starting trophies on the Ranked
deck owner. Those rows are excluded by `--league` and `--trophies`, respectively.
Selection uses the deck owner's battle-time fields. Missing or unusable
values appear in `selection_rejections` with a `missing_` reason. Each rejected
row is counted once, at the first mismatch in the order shown above.

The report and gzip headers record `population_filters` with both requested
settings and resolved UTC bounds. To replay a relative-age selection later,
pass its recorded bounds as `--battle-from` and `--battle-to`. They also record
`population_coverage` with mode, arena, trophy and league counts, counts of
missing fields, and the actual UTC battle span. Ranked match-level league
counts appear separately for inspection. Coverage describes the selected
source rows before projection and composition deduplication. With `--extend`,
coverage describes the current crawl and earlier training rows stay in the
combined gzip. Use a fresh output or `--replace` for a filtered training file
when the previous output used a different population.

### Inspect saved data offline

Use the collection's reported `source_path` for the first command and its
training gzip for the second. Older training gzips work with the same command.

```bash
python exp.py inspect --dataset path/to/source.json.gz
python exp.py inspect --dataset broad.json.gz
python exp.py inspect --dataset broad.json.gz --model models/checkpoint.pt
```

The JSON report includes the saved header under `recorded`, counts and
distributions from the file's rows under `observed`, and discrepancies under
`issues`. Read `battle_from`, `battle_to` and `battle_dates_utc` to see when
the battles occurred. For raw observations, compare `source_rows_sha256` with
the corresponding prepared file's recorded digest. Raw build counts use card
and support IDs where present, falling back to names, and retain observed
variants. Training build counts use the projected names. Both ignore card
order. Duplicate ID rows count repeats beyond the first occurrence of each ID.

The raw scan checks recorded filters against saved observations and checks
catalogue IDs against the cached snapshot when available. `coverage` reports
projection or row-validation exclusions and, with `--model`, the count of
rows usable by that checkpoint's vocabulary. On raw files the checkpoint
coverage uses the saved projection policy when available and legacy otherwise.
The observed frequency report includes singleton counts and the number of rows
covered by the 100 most common builds and owners. Crawl rejection reasons
come from the recorded crawl stats because rejected battles were omitted
from the source export.

Training rows preserve the game mode and arena when recorded. Inspection
recovers player and UTC battle time from IDs that follow the collector's
`#TAG_YYYYMMDDTHHMMSS.sssZ` format. Many older files omit the battle type,
owner trophies, league, or catalogue provenance. Use the missing field counts
and unavailable fields to identify those gaps. Historical header labels and
counts can disagree with the rows. The inspection command reads the files
without changing them, and keeps header coverage scoped to the source crawl.

### Export training data from the battle store

```bash
python exp.py export --mode ranked --league 3 --out ranked_l3.json.gz
python exp.py export --crawl first_run --crawl second_run --out combined.json.gz
python exp.py export --repeat combined.json.gz --out combined_copy.json.gz
```

By default, export reads `data/datasets/battles.sqlite3`. Use `--store` for
another database. You can combine the population filters with `--crawl`.
With crawls selected, export follows the order of the arguments and each
crawl's sightings, keeping the first sighting of each deck. Without a crawl
filter, export follows deck insertion order.

Use `--catalogue` with the full ID of a cached snapshot to project with its
cards and numeric evolution levels. Without a snapshot, export defaults to
the pinned vocabulary and observed names. The header records the projection,
resolved filters, deck and crawl limits, row checksum and newest exported
battle time. Repeating an export uses those limits even after more data is
collected. Give each export a new output filename.

### Offline preparation

Rebuild a training gzip offline using the `source_path` reported by collection.

```bash
python exp.py prepare --source path/to/source.json.gz --out replay.json.gz
python exp.py prepare --source path/to/source.json.gz --out base.json.gz --variants base --dedupe
```

For comparable subsets, inspect the source files for a shared UTC battle
window and populated filter fields. Prepare each source with the same fixed
date bounds, population filters, vocabulary, catalogue and variant policy.
Keep the reports to compare exclusions and usable row counts. Differences
in the sampled player network can remain even when those settings match.
Balancing and model experiments are optional steps after preparation.

By default, preparation uses the source's recorded catalogue snapshot and
projects as collection does: `--vocab catalogue --names catalogue --variants levels`.
Without a snapshot it falls back to `--vocab pinned --names observed --variants legacy`.
Any of the three flags overrides its default. If a name is
missing, the selected catalogue can resolve it by ID. To reprocess with a newer
cached snapshot, pass its full ID to `--catalogue`. Use `--names catalogue` to
prefer names from that snapshot for known IDs. Use `--catalogue none` for an
explicit names-only replay. A missing referenced snapshot is an error.

`--variants legacy` maps positive evolution levels to `Evo` tokens and counts
unfamiliar variant metadata.
`--variants strict` also excludes rows with unfamiliar variants, and
`--variants base` applies that validation while emitting base card names.
The default catalogue vocabulary is built from the selected snapshot and
preserves numeric variant levels. Training uses the embedded mapping.
Each saved row needs eight distinct base cards and exactly one usable tower
troop. Repeated compositions count by default, including repeats by the same
player. `--dedupe` keeps the first row for each unordered card-token set and
tower pair. The source gzip is preserved, and a prepared output requires
`--replace` to overwrite an existing file.

`--vocab` also accepts a saved ordered mapping from `data/raw/catalogue/vocabularies/`
or a separate file with the same fields as `cards.json`. The gzip header embeds the
ordered mapping, its role lists and hash, the selected catalogue and variant
policy, a digest of all input source rows, and counts for selection, conversion,
exclusions and deduplication. On collection with `--extend`, the source path and digest refer to
the new observations for that run, and the deck count covers the combined gzip.

### Research splits and experiments

`split`, `run` and `sweep` partition whole observations before encoding.
The default uses battle time when available, with 10% validation and 20%
test. Use fixed UTC cutoffs for comparable time windows. Fully undated files
fall back to random. `--split player` holds out owners and `--split deck` holds
out base sets. `--split-seed` controls partitioning independently of `--seed`.

**Changed behavior.** Experiment `--sample` and `--dedupe` now affect training
only. `--weighting` accepts `frequency`, `unique`, `player-deck` or `player`.
Sweeps rank validation by mean recall for both tasks, or top-1 with
`--last-only`. The results list defaults to mean recall. Use `--sort top1`
to browse older last-card runs. The list groups compatible protocols and leaves
historical results unranked. Use `history --json` for the local evidence index.
Single runs now score validation by default. Use `run --evaluate test` to
request the previous behavior. New checkpoints replay the original partition in
`eval`. Use `--external` for a separate, ID-disjoint file. See the
[workflow](docs/dataset_engineering.md) for definitions and safeguards.

```bash
python exp.py split --dataset ranked_100k.json.gz --train-out ranked_index.json.gz
python exp.py split --dataset historical/200k_evo.json.gz --battle-type pathOfLegend --split player
python exp.py run   --dataset ranked_100k.json.gz --backend torch --embed 128 --hidden 512,256 --save m1.pt
python exp.py run   --dataset ranked_100k.json.gz --backend transformer --embed 128 --heads 4 --layers 3 --save t1.pt
python exp.py sweep --dataset ranked_100k.json.gz --evo default,ignore,both --hidden "512,128|1024,256"
python exp.py list  --sort top1
python exp.py show  <run_id> --verify
python exp.py list --sweep <sweep_id> --summary
python exp.py replay <run_id>
python exp.py eval  --model models/m1.pt --dataset ranked_100k.json.gz --partition validation --json
python exp.py datasets
python exp.py models
```

Training defaults to `--vocab auto`: a prepared dataset's embedded mapping, or
the pinned vocabulary for a legacy file without one. `--vocab dataset` requires
the embedded mapping, `--vocab pinned` forces the legacy one and `--vocab PATH`
chooses a vocabulary independently of the dataset. `list` hides runs whose
vocabulary is neither pinned nor the current catalogue's; `--stale-ok` includes them.

New PyTorch checkpoints and experiment records store the
ordered tokens, their playing-card and tower roles, the evolution mode and the
mapping hash. For evaluation and prediction, a checkpoint keeps its original
output labels after catalogue changes. Use the original names when supplying its
inputs. Evaluation reports how many held-out decks were scored, how many were
skipped and which names were unsupported. Metrics are unavailable when no deck
can be scored.

For older checkpoints with a verifiable vocabulary hash, the loader checks the
pinned vocabulary and the repository and local vocabulary archives. If you have
the original ordered mapping or the original `cards.json`, supply its path with
`--vocab`. If the hash or matching mapping is missing, loading
fails with an error. Only PyTorch `.pt` models can be trained and loaded now.
Historical scikit-learn results remain readable in the experiment log.

```bash
python exp.py run --dataset replay.json.gz --vocab dataset --save replay.pt
python exp.py eval --model models/legacy.pt --dataset replay.json.gz --vocab path/to/original-vocab.json
python exp.py predict --seen Knight Zap --tower "Tower Princess" --model models/legacy.pt --vocab path/to/original-vocab.json
```

## Layout

Run the root scripts from the checkout. The Python package lives in `clash_predictor/`.

| Path inside the package | Responsibility |
| --- | --- |
| `cli.py` | Commands exposed by `exp.py` |
| `config.py`, `vocab.py` | Paths, API configuration and vocabulary from the root `cards.json` |
| `data/` | Collection, validation, deck splitting and encoding |
| `models/` | Sum-pooling MLP, Transformer, shared training and persistence, historical router |
| `prediction/` | Exact retrieval and partial-deck inference |
| `experiments/` | Training runs, results logging and evaluation |

The root `data/`, `models/` and `experiments/` directories hold datasets, checkpoints and run records.
Both `python collect.py` and `python exp.py collect` accept the same options.

## Conventions

Card names are the exact API strings (`"P.E.K.K.A"`, `"Mini P.E.K.K.A"`,
`"The Log"`); the evolution prefix is `"Evo "` with a trailing space. Numeric level projections
use names such as `"Evo[2] Knight"` for higher API levels.

A model is only valid against the vocabulary that produced it. Its 12-hex-char
vocabulary hash is stamped into checkpoints and result records. A new
catalogue card changes the hash of later collections and preparations. Splits are always at deck (or coarser) level: all
samples from one deck stay on one side of the train/test boundary, never split
per sample.
