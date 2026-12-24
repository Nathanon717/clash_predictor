# Game mode experiment, 16 December 2026

For a single deck completion model serving Ranked and Trophy Road equally, start with **35% Ranked and 65% Trophy Road**. The 25/75 and 35/65 mixes effectively tied. The 35/65 mix led on validation by 0.005 percentage points and on test by 0.023 points (approximate paired 95% interval from -0.014 to +0.060). The larger effect came from correcting the crawl's strong Ranked bias. Against the export mix, 35/65 gained 2.00 points on average, trading 1.71 points of Ranked recall for 5.71 points on Trophy Road.

For Ranked alone the export mix and Ranked alone tied at about 36.25%. For Trophy Road alone, training entirely on Trophy Road scored highest. If mode is known, the two specialist models together would average 35.73% at twice the total training budget. That is a separate deployment choice.

## Results

All scores are percentages. Mean Recall@H gives the model H guesses when H cards remain and measures the fraction recovered. Each reveal count from one through seven and each target mode receives equal weight. The first number in a mix is the Ranked share. Supplementary modes replace equal amounts of both target modes from the 50/50 baseline. Changes are paired test differences from 50/50 in percentage points.

| Training mix | Validation | Test Ranked | Test Trophy Road | Test mean | Change | Top suggestion ECE |
|---|---:|---:|---:|---:|---:|---:|
| Trophy Road only | 33.966 | 31.993 | 35.200 | 33.597 | -0.635 | 1.664 |
| 15 / 85 | 34.404 | 33.355 | 34.891 | 34.123 | -0.109 | 1.297 |
| 25 / 75 | 34.606 | 34.009 | 34.660 | 34.334 | +0.103 | 1.249 |
| 35 / 65 | 34.611 | 34.549 | 34.166 | 34.357 | +0.126 | 1.224 |
| 50 / 50 | 34.380 | 35.148 | 33.315 | 34.231 | +0.000 | 1.117 |
| 75 / 25 | 33.641 | 35.834 | 31.310 | 33.572 | -0.659 | 1.880 |
| Current export mix (95.2 / 4.8) | 32.294 | 36.258 | 28.459 | 32.358 | -1.873 | 2.381 |
| Ranked only | 31.975 | 36.250 | 27.851 | 32.050 | -2.181 | 2.544 |
| Raw mix (90.0 / 4.5 / 5.5 war) | 32.261 | 36.216 | 28.397 | 32.306 | -1.925 | 2.711 |
| 50 / 50 with 10% of towers hidden | 34.279 | 35.138 | 33.145 | 34.142 | -0.090 | 1.135 |
| 10% standard Clan Wars | 34.135 | 35.077 | 32.929 | 34.003 | -0.228 | 1.060 |
| 25% standard Clan Wars | 33.836 | 34.964 | 32.513 | 33.738 | -0.493 | 1.145 |
| 10% all Clan War PvP | 34.114 | 35.090 | 32.879 | 33.984 | -0.247 | 1.101 |
| 10% Friendly | 34.202 | 35.324 | 32.928 | 34.126 | -0.105 | 1.285 |
| 10% Tournament | 34.302 | 35.416 | 32.886 | 34.151 | -0.080 | 1.301 |

All supplementary mixes lost to 50/50 in all three seeds. Friendly and Tournament examples helped Ranked a little but hurt Trophy Road more. No standard Challenge sample was available. The only Challenge entries encountered used event decks, so Tournament results cannot answer the Challenge question.

All 94,020 Clan War observations lacked a tower and were already excluded from the training export. An experimental unknown-tower token let us use their cards without guessing a tower. Hiding towers at exactly the same positions in the balanced training set cost 0.090 points. Standard war decks cost another 0.138 points relative to this control. This comparison includes differences in player populations and deck selection. It does not isolate a particular game rule.

### Test recall by visible card count

| Training mix | 1-2 | 3-4 | 5-6 | 7 |
|---|---:|---:|---:|---:|
| Trophy Road only | 28.293 | 35.610 | 36.321 | 34.728 |
| 15 / 85 | 28.705 | 36.139 | 36.900 | 35.372 |
| 25 / 75 | 28.827 | 36.342 | 37.147 | 35.710 |
| 35 / 65 | 28.895 | 36.311 | 37.162 | 35.763 |
| 50 / 50 | 28.854 | 36.165 | 36.962 | 35.657 |
| 75 / 25 | 28.394 | 35.417 | 36.234 | 34.915 |
| Current export mix (95.2 / 4.8) | 27.679 | 33.858 | 34.821 | 33.794 |
| Ranked only | 27.563 | 33.535 | 34.382 | 33.394 |
| Raw mix (90.0 / 4.5 / 5.5 war) | 27.653 | 33.830 | 34.745 | 33.687 |
| 50 / 50 with 10% of towers hidden | 28.831 | 36.067 | 36.819 | 35.559 |
| 10% standard Clan Wars | 28.765 | 35.901 | 36.688 | 35.315 |
| 25% standard Clan Wars | 28.696 | 35.623 | 36.312 | 34.907 |
| 10% all Clan War PvP | 28.782 | 35.891 | 36.647 | 35.252 |
| 10% Friendly | 28.803 | 36.058 | 36.838 | 35.482 |
| 10% Tournament | 28.753 | 36.064 | 36.908 | 35.607 |

## Scope and reproducibility

- The December 16 broad crawl contained 2,000,000 observations. The prepared target rows and raw war archive came from that run. The two crawl-mix arms preserve the actual within-day proportions under the common daily budget. The raw arm includes all riverRacePvP variants, while the standard arm uses only CW_Battle_1v1.
- The collector skips direct friendlies and tournaments. A separate bounded API sample started from the crawl's players and followed opponents. It recorded both participants of eligible one-on-one collection-deck games. The frozen screen retained 4,982 valid standard Friendly decks (friendly or clanMate with game mode Friendly) and 8,640 standard Tournament decks after deduplicating owner and time IDs. These came from a narrower player pool. Draws of 4,000 contained 1,406 to 1,418 Friendly owners or 1,603 to 1,616 Tournament owners.
- Training used December 10 through 15 UTC, with daily counts of 1,200, 1,800, 3,000, 5,000, 10,000 and 19,000. A uniform random 10% pool bounded Ranked memory use. Each run drew 40,000 unique deck observations without replacement. Repeat builds and returning owners count. Validation used 5,000 observations per mode before 08:00 UTC on December 16. Test used 12,000 per mode from 08:00 through 20:53 UTC, with 23,227 distinct owners. No observation crossed a split.
- Each of 15 mixes ran with seeds 11, 22 and 33 for sampling and fitting. All used the project multilabel sum MLP, numeric variants, 64-dimensional embeddings, hidden widths 512 and 256, dropout 0.2, Adam at 0.001, batches of 1,024 and eight masks per deck per epoch. Every run completed 20 epochs, 6.4 million masked examples and 6,400 optimizer updates. Lowest validation loss selected epoch 20 except for seed 11 of 75/25, which selected epoch 19.
- The same evaluation masks applied to every fit. Three draws per partial reveal and all eight final-card cases give 624,000 test contexts per fit. Top suggestion ECE uses ten bins averaged across reveal counts and seeds, with lower values better. Approximate intervals cluster paired differences by deck owner after averaging seeds. They omit uncertainty from new training draws and future changes in gameplay. This single time window tests the neural model with known towers and randomly revealed cards. It does not test the retrieval hybrid or real play order.
- The local results include all seven reveal scores, paired intervals and per-seed differences in `experiments/local/modes/{val,test}.csv`. Model files, captured rows and per-owner results stay local. The production collector and prediction settings are unchanged.

Run from the repository root with the original local files and CUDA. The live capture utility uses a moving API window. Preserve the frozen screen for replay. If missing, rebuild it from the two original captures with `python -m experiments.mode_study freeze`. The uncompressed screen SHA-256 is `7782994d93e28e5be454768033dde5a39b7eb7db1140f544537a3793b4b1fc3d`.

```powershell
$arms = 'balanced ranked ladder current natural war-10 allwar-10 ranked-25 ranked-75 masked ranked-15 ranked-35 war-25 friendly-10 tournament-10' -split ' '
python -m experiments.mode_study prepare
python -m experiments.mode_study fit @arms
python -m experiments.mode_study val @arms
python -m experiments.mode_study test @arms
python -m experiments.mode_results val @arms
python -m experiments.mode_results test @arms
```

The runner skips existing checkpoints and score arrays. Use a fresh output directory with the original screen for an independent rerun.

## Follow-up at larger scale, 17 December 2026

The study was repeated with 554,000 training decks per mix, about 14 times more than above. Combined with the December 16 crawl, a further Trophy Road crawl (600,000 rows) and a Ranked crawl (150,000 rows for December 17) gave 2.56 million deduplicated observations. Each day of December 10 through 16 used as many decks as that day's Trophy Road count. Validation took 10,000 decks per mode from December 17 00:00 to 05:00 UTC. Test took 25,000 per mode from 05:00 to 12:35 UTC. The model matched the one above. Each fit could run up to 300,000 updates with patience 10, and every fit stopped early. Seeds were 11, 22 and 33. Run with `python -m experiments.mode_scale all`. Results are in `experiments/local/modes_scale/{val,test}.csv`.

| Training mix | Test Ranked | Test Trophy Road | Test mean | Change vs 50/50 |
|---|---:|---:|---:|---:|
| Trophy Road only | 33.776 | 38.783 | 36.279 | -0.685 |
| 15 / 85 | 34.682 | 38.748 | 36.715 | -0.249 |
| 25 / 75 | 34.978 | 38.673 | 36.826 | -0.138 |
| 35 / 65 | 35.306 | 38.575 | 36.940 | -0.024 |
| 50 / 50 | 35.661 | 38.267 | 36.964 | +0.000 |
| 75 / 25 | 36.119 | 37.223 | 36.671 | -0.293 |
| 95 / 5 | 36.489 | 32.439 | 34.464 | -2.500 |
| Ranked only | 36.430 | 29.813 | 33.121 | -3.843 |
| All 2.3M training decks (about 76% Ranked) | 36.177 | 37.192 | 36.685 | -0.279 |

- 50/50 and 35/65 tied. The interval for 35/65 ran from -0.047 to +0.000, and on validation 35/65 led by 0.008. 50/50 had lower top suggestion ECE (1.32 against 1.89). Moving from the crawl's Ranked-heavy mix to 50/50 still gained about 2.5 points.
- Four times more data at the natural mix scored the same as 554,000 decks at 75/25. This model appears to be saturated at this scale.

### Dedicated models per mode

The saved scores were reused to route each test deck to the model trained on its own mode. Ranked decks went to the Ranked-only fits and Trophy Road decks to the Trophy Road-only fits. The pair scored 36.430 on Ranked and 38.783 on Trophy Road, a mean of 37.606. That beats the single 50/50 model by +0.642 points (95% interval +0.601 to +0.683, validation +0.630). Allowing 5 to 15% of the other mode inside each dedicated model changed nothing, at 37.618. Routing a 75/25 model and a 35/65 model gained only +0.383. Each dedicated model does badly on the other mode: the Ranked-only model scored 29.813 on Trophy Road. The gain at 40,000 decks was about 1.4 points, so it shrank with scale.

This comparison is not yet fair. The two dedicated models trained on twice the decks and twice the compute of one model. The missing control is a single 50/50 model trained on 1.1 million decks, or one given a mode token as input. Routing also requires the game mode at prediction time.

## Known game mode as an input

The embedding variant's gain over Baseline v1 was confirmed on the
[historical confirmation window](fresh_test.md#historical-result-from-dec-22-2026): +0.513 points, 98.33% interval [+0.483, +0.544].

Run from the repository root with CUDA, the local scale study pool and the
saved [Baseline v1](baseline.md) metadata and scores.

```powershell
python -m experiments.mode_input --state experiments/local/mode_input
```

Add `--check` to verify the split, vocabulary and baseline artifacts without
training. The state directory holds one checkpoint per fit and an epoch
recovery file during training. Stop with Ctrl+C and repeat the same command
to resume. Completed fits are reused and scored again.

Both variants train on the same 553,654 observations with the same masks and
46-epoch schedule as v1. The embedding variant adds a learned 128-dimensional
mode vector to the sum of card and tower embeddings. The binary variant
appends +1 for Ranked or -1 for Ladder to the sum. The mode stays visible
for every draw and never enters the candidate list.

Each variant screens peak learning rates 0.0015, 0.003 and 0.006 with seed
11. The highest validation Mean Recall@H selects the rate for seeds 22
and 33. Test scoring starts after both selections. The flipped diagnostic
swaps modes at inference while keeping the cards, tower and true mode
groups fixed. A drop shows how much predictions depend on accurate mode
information. Compare correct-mode scores with v1 to measure the benefit.

The runner prints the comparison and writes `summary.json` in the state
directory. Scores and top suggestion ECE are percentages. Paired differences
are percentage points with approximate 95% intervals clustered by owner
after averaging seeds. They describe this previously studied time window
and these fits. They omit variation across future weeks and training draws.

The experiment uses the Python model API. For a saved mode-aware MLP,
pass `type="ranked"` or `type="ladder"` on each record to `model.score_partial`.
The original API types `pathOfLegend` and `PvP` also work. The standard
prediction CLI has no mode argument.
