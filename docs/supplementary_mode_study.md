# Should Ranked or Ladder use decks from other game modes?

Proposed study, 17 December 2026. No new results. Freeze a dated copy of this protocol and the run manifest before looking at confirmation scores. Record deviations alongside the results.

## Decision

Make six decisions, one for each combination of Tournament, Friendly or standard Clan Wars with Ranked or Trophy Road (Ladder). Decide separately whether to use the source in neural training, retrieval, or both. Only score predictions for the two target modes. Assume the target mode is known and a dedicated predictor can be selected. Keep each source out by default while evidence is incomplete. Preserve the research samples for reproducibility.

The proposed minimum worthwhile gain is **0.05 percentage points of mean Recall@H on the affected target**. That is one additional recovered card per 2,000 predictions at one hidden card, or per 500 at four hidden cards, if the improvement is uniform. This is a proposed engineering tradeoff. Report sensitivity at 0.02 and 0.10 without changing the primary decision. A small gain on one target can justify using the source only there.

The [previous study](game_mode_experiment.md) replaced 5% Ranked and 5% Ladder with 10% supplementary data. Tournament and Friendly improved Ranked in every seed but hurt Ladder. Simply increasing the Ranked fraction also improved Ranked. The larger study omitted supplementary data. The open question is how much each source contributes once plenty of the correct target data is available.

## Sampling and feasibility

1. Conduct a separate development collection covering seven UTC training days and the following day. Use it to measure yield, validate the pipeline, time scoring, and estimate precision. Exclude these dates and all previously examined dates from confirmation. Use historical captures for dry runs.
2. Sample battle logs from a broad, stratified set of players in both target modes. Record seed frame, sampling probabilities where known, crawl depth, requests, errors, time and acceptance by reason. Take both sides of eligible games. Keep a random broad sample as the sole source of evaluation decks. If following tournament or friendly opponents to increase yield, tag that enrichment and harvest target controls from the same logs too. Never use future evaluation participation to select training owners.
3. Use the same frozen card mapping, variant rules and validity checks across arms. Require eight distinct supported card families, ordinary one-on-one collection decks and known towers for target rows. Use pathOfLegend and PvP as in [mode_scale.py](../experiments/mode_scale.py). Follow [mode_study.py](../experiments/mode_study.py) for tournament/Tournament, friendly or clanMate/Friendly, and riverRacePvP/CW_Battle_1v1. Exclude drafts, event decks, special war variants, Challenges and Global Tournaments. Report those exclusions separately. Do not infer their value from this study.
4. Deduplicate across every capture by owner and battle time, quarantine conflicting records and keep both sides of a battle in one split. Count legitimate repeat plays. Report unique owners, unique builds, largest owner and clan shares, source overlap with target owners, repeated builds and age distributions. Retain the sampling frame for each row. Audit whether any source is dominated by a single event or community.
5. Schedule six nonoverlapping eight-day blocks in advance, spanning at least two seasons if feasible. Use days 1–7 for training, day 8 from 00:00 to 06:00 UTC for validation and the rest for test. Aim for 10,000 validation and at least 25,000 test observations **per target per block**. Use the pilot to increase these counts if needed. Record balance changes and season boundaries. Keep scheduled transition blocks. Define reserve dates before scoring for outages or insufficient counts. Publish any skipped dates and reasons.

Per block the full study needs 550,000 eligible training observations **per target** and 50,000 **per supplementary source**, shared across seeds and targets where applicable. These are minima before daily matching. Use common daily proportions across arms, chosen from available counts before training, keeping all seven days represented. Sample without replacement within a fit. Freeze row IDs, seeds, quotas, tower masks, selection code and file hashes. Do not fill shortages by repeating decks.

The previous screen yielded 4,982 Friendly and 8,640 Tournament observations. Measure requests per 1,000 usable rows before committing to a large crawl. If 50,000 is impractical for a source, run its 2% replacement and +10,000 addition with a +10,000 target control. If even 10,000 is infeasible, report the attainable yield and leave that source unresolved. Fix the feasible design per source across blocks before confirmation. Do not shrink the target baseline to manufacture a high dose.

## Neural experiment

Use the following rows for **each** target. T denotes that target and S one supplementary source. The first two fits are shared controls across sources for a given target, block and seed.

| Arm | T | S | Question |
|---|---:|---:|---|
| Baseline | 500,000 | 0 | How good is the dedicated predictor? |
| More target | 550,000 | 0 | What is the return from another 50,000 target decks? |
| Replace 2% | 490,000 | 10,000 | Can a small share help? |
| Replace 10% | 450,000 | 50,000 | Does the old dose help a specialist? |
| Add | 500,000 | 50,000 | Does retaining all target decks change the answer? |

Use nested random samples within each day. Retain exactly the same target rows wherever arms overlap. Reuse the same 50,000 S rows for replacement and addition, and a nested 10,000 for the small dose. Pair sampling, initialization and evaluation randomness within comparisons. Draw fresh seeds independently across blocks. Start with three fits per arm per block.

For war, use a common experimental unknown-tower token in every fit. Include two additional target-only controls with the same missing-tower positions as 2% and 10% replacement. For addition, mask the corresponding added rows of the more-target control as well. Never substitute a guessed tower. Compare actual war use to the ordinary baseline for the decision. Compare to masked controls to diagnose the loss due to missing towers. Apply equivalent controls if other sources have missing towers.

Use the previous multilabel sum MLP, numeric variants, 64-dimensional embeddings, hidden widths 512 and 256, dropout 0.2, Adam at 0.001 and batches of 1,024. Choose a common update count per target from the development baseline's median best validation step across seeds, capped at 300,000. Evaluate the final fixed step for every arm. Use shuffled passes and fresh masks, identical batch counts and a common validation cadence. Record loss curves, elapsed time and actual examples seen. Check for undertraining on development before freezing the budget. The earlier runner's independent early stopping would give different arms different compute.

Compare both replacements and addition to baseline. Also compare addition directly to more target. The first comparison estimates incremental utility at fixed compute. The second measures the opportunity cost when collecting more target decks is possible. If a candidate helps, repeat on development with target controls matched on day, crawl frame and owner where possible. Report match coverage. A gain caused by sampling different players can still be useful, but may be obtainable by improving target collection.

## Retrieval and combined prediction

Use the same training rows, masks and test queries. Start with the target-only index and target-only neural fallback. Use pooled towers, exact numeric variants, all revealed cards required, one vote per matching observation and the existing tie break. Always use the same neural checkpoint on a miss. Disable the optional last-card override throughout. Also report pure neural performance so a weak hybrid cannot establish a deployment win by itself.

For each source compare these policies with the target-only index.

- Pool all additional S rows with T.
- Consult S only on zero target matches. If S also misses, use the neural fallback.
- Pool S with T only when there are fewer than five target matches, including zero.
- Run the same policies with the same count of extra target rows as a collection control.

Use the full feasible addition for retrieval. Cache target and source match counts and card votes separately. Validate merged predictions against brute force, including ties and empty results. [Current retrieval](retrieval.md) requires valid towers even when pooling. For missing towers build a research-only card index with identical card checks and verify parity on known-tower rows. Never put missing towers in exact-tower matches.

Score all three neural interventions with the unchanged target index as well as standalone. On development only, choose one combined neural intervention and one retrieval policy per source and target by highest mean hybrid recall over seeds across the nine combinations, breaking ties by fewer supplementary rows then fewer queries consulting S. Freeze that combination for confirmation. This tests interaction without selecting a winner on test data.

Report overall hybrid recall, retrieval coverage, recall on the same queries, fallback rate, index size and prediction latency. Separate zero, 1–4, 5–19 and 20+ **baseline** matches. Report newly covered queries against the neural predictions they displace. Conditional recall on differing hit sets cannot establish a gain.

## Evaluation and uncertainty

- For each test deck use three uniformly sampled masks at each reveal count 1–6 and all eight final-card cases. Reuse them across arms and seeds. Average recovered fraction at H guesses over masks, then equally over the seven reveal counts, decks, seeds and blocks within each target. Express differences in percentage points. Never pool targets for decisions.
- Report each reveal count, top suggestion calibration error with the previous ten bins, common versus rare builds (0, 1–4, 5+ exact occurrences in baseline training), returning versus unseen owners, and results by block and seed. Treat slices as exploratory. Check sensitivity to one observation per owner per day. Use only training information for bucket membership. Random reveals do not establish performance in actual play order.
- For each intervention compute paired differences per block after averaging seeds. Use the block as the primary replication unit, with a Student t interval across block differences. This includes variation from fresh fits and future test samples under approximately independent blocks. Show owner-clustered paired intervals within blocks and leave-one-block-out estimates as diagnostics. Repeated owners, seasons and trends can correlate blocks. If a conclusion depends on a single block or plausible time dependence, label it fragile and require fresh replication.
- Before confirmation enumerate every primary contrast. Per source and target there are three standalone neural changes, three neural changes with fixed retrieval, three retrieval changes with fixed neural fallback and one combined change. Compare each to the corresponding target-only baseline. Use simultaneous 95% two-sided Bonferroni intervals across all 60 contrasts in the full design, reducing the count only for infeasible arms specified before scoring. Report ordinary 95% intervals too. Masked and more-target controls are diagnostic. Do not claim a statistically established advantage over extra target collection from descriptive contrasts alone.
- **Precision gate.** Estimate variability from multiple disjoint development blocks if available. A single pilot block cannot estimate future block variance. For B blocks and K contrasts the projected half-width is t(1 − 0.05/(2K), B − 1) × SD(block differences) / √B. Tabulate B = 6, 8, 12 and plausible SDs of 0.01, 0.02, 0.05 and 0.10 points. Aim for half-width at most 0.04 points near zero. If six blocks look insufficient, choose a larger fixed count before confirmation or explicitly budget an exploratory result. More masks cannot fix between-week variation. No repeated looks at results to decide when to stop.

Projected simultaneous half-widths in percentage points for 60 comparisons, rounded to three decimals. The SD columns are scenarios, not measurements.

| Blocks | SD 0.01 | SD 0.02 | SD 0.05 | SD 0.10 |
|---|---:|---:|---:|---:|
| 6 | 0.029 | 0.058 | 0.146 | 0.292 |
| 8 | 0.020 | 0.039 | 0.099 | 0.197 |
| 12 | 0.013 | 0.026 | 0.066 | 0.131 |
| 24 | 0.008 | 0.016 | 0.039 | 0.078 |

Choose the smallest listed block count meeting the precision target for the planning SD. Without a credible estimate, treat six blocks as an initial fixed study with a real risk of an unresolved decision. For example, with SD 0.02 and an observed gain of zero, six blocks cannot rule out +0.05 under this procedure. Eight can. A later extension needs its own fresh confirmation data or a sequential design specified before the first look.

## Decision rules and reporting

For each source and target, use the simultaneous bounds.

1. **Worth keeping** if at least one lower bound exceeds +0.05 points and its gain survives the stability checks. Identify exactly which use qualified. Compare absolute performance against the best available target-only route and collection costs before deployment. If cheaper target-only collection does as well, prefer it and record that the source nevertheless carried signal.
2. **Retire for the tested uses** if every upper bound is below +0.05 points. A negative mean alone is insufficient. Report the maximum upper bound and the intervention that sets it.
3. **Unresolved** otherwise, including unavailable arms. State which comparison remains uncertain and the estimated additional data required. A reduced-dose study can retire only the tested doses. Keep unsupported integrations off by default.

Retire a source across the project’s tested predictors only when both targets qualify. The conclusion covers these source definitions, data volumes, time range and prediction methods. It does not cover mixtures of several supplementary sources, pretraining, future architectures, unknown target mode, or unseen rule changes. Reopen for a material change to those conditions or new evidence.

Publish a six-row decision table, the full contrast table, paired block results, collection yields and costs, reproducible commands, manifests and a list of deviations. Keep individual player data local. No production changes are part of this study.

## Run budget

With complete towers outside war, the full design has two shared controls, nine source interventions and three masked controls per target. That is 14 × 2 × 3 = **84 fits per block**, 504 for six confirmation blocks plus 84 for one development block. Retrieval and combined scoring reuse checkpoints. At the observed mean of 300 seconds across 24 previous fixed-size fits this is about **42 GPU-hours for confirmation and seven for development**. These are planning estimates. The fixed update schedule, scoring, extra development checks and collection change total cost. Benchmark end-to-end before committing. Six disjoint blocks require at least 48 days of eligible history.

If resources are limited, start with Tournament for Ranked. Two controls and three interventions cost 15 fits per block or about 7.5 GPU-hours across six blocks. Freeze the full decision family before seeing any confirmation results if expanding in stages. A narrow first study settles only that particular source and target.
