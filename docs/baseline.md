# Baseline v1, 18 December 2026

Use this recipe as the reference point for new multilabel experiments.
Change one factor at a time and re-tune the learning rate when the change
could plausibly move it (model size, batch, data, input representation, loss).

| Setting | Baseline v1 | Old CLI defaults |
| --- | --- | --- |
| Model | sum MLP, multilabel | same |
| Embedding | 128 | 64 |
| Hidden widths | 2048, 1024 | 512, 256 |
| Dropout | 0.1 | 0.2 |
| Optimizer | AdamW, weight decay 0.01 | Adam, no decay |
| Peak learning rate | 0.003 | 0.001 |
| Schedule | 1,000 warmup updates, then cosine to 1% | constant |
| Batch | 2,048 | 1,024 |
| Budget | 46 epochs × 4 masks per deck, about 102M contexts, 49,864 updates, no early stopping | same epochs, 99,544 updates |
| Fit time, RTX 4070 SUPER | about 55 seconds with FP8 (originally 2.5 minutes, FP32) | about 3.2 minutes |

```sh
python exp.py run --dataset DATA --vocab dataset --task multilabel --backend torch --embed 128 --hidden 2048,1024 --dropout 0.1 --optimizer adamw --weight-decay 0.01 --lr 0.003 --schedule cosine --warmup-steps 1000 --batch 2048 --masks-per-deck 4 --max-iter 46 --patience 47 --precision fp8 --state v1.train --save v1.pt
```

FP8 needs an Ada or newer NVIDIA GPU. Use `--precision bf16` on Ampere and
omit the option elsewhere. The results below were measured with FP32 fits.

The 46-epoch horizon suits about 550,000 training decks. With other data
sizes, keep roughly 100M training contexts or re-check the budget.

## Result

Mean Recall@H %, three seeds, with an approximate paired 95% interval
clustered by deck owner. Seed spread covers initialization, dropout and
mask draws only. All seeds used the same training decks.

| Config | Validation | Test | Test change |
| --- | ---: | ---: | ---: |
| Baseline v1 | 38.302 ± 0.012 | **38.444 ± 0.005** | **+1.543** [+1.485, +1.600] |
| Old defaults, same budget | 36.776 ± 0.020 | 36.901 ± 0.027 | 0 |

For comparison, the scale study's 50/50 model with early stopping scored
36.964 on the same test fold. It used different training draws per seed.

## Fast training (RTX 4070 SUPER)

Non-deterministic CUDA multilabel `SumMLP` fits automatically use the
GPU-resident trainer in `clash_predictor/models/fast_mlp.py` (precomputed
exact subset mask table, multi-hot embedding GEMM, compact output space,
in-place fused ReLU+Dropout backward, FP32 master weights with BF16 shadows,
and chunked CUDA Graphs). Adding `--precision bf16` or `--precision fp8`
(sm_89+ Ada/Hopper GPUs) keeps the exact same saved float32 `SumMLP`
checkpoint and `.train` recovery format.

Three seeds (11, 22, 33) on the same split, with per-epoch `.train` state
writes enabled and paired owner-clustered 95% intervals versus the original
FP32 Baseline v1 fits (`140.5 s` mean stage fit time, `38.302%` validation,
`38.444%` test):

| Variant | Stage time | Speedup | Val loss | Validation | Test | Test change |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Original FP32 Baseline v1 | 140.5 s | 1.00× | 0.063244 | 38.302 ± 0.012 | 38.444 ± 0.005 | 0 |
| Exact v1, `--precision fp32` (seed 11) | 114.8 s | 1.22× | 0.063247 | 38.305 | — | — |
| Exact v1, `--precision bf16` | 55.5 s | 2.53× | 0.063233 | 38.315 ± 0.003 | 38.437 ± 0.012 | −0.007 [−0.021, +0.008] |
| Exact v1, `--precision fp8` | 52.8 s | 2.66× | 0.063242 | 38.314 ± 0.013 | 38.435 ± 0.019 | −0.009 [−0.024, +0.006] |
| Fast v1 (`B=4096`, `lr=0.005`, 38 ep, mild weights, `bf16`) | 38.0 s | 3.70× | 0.063281 | 38.300 ± 0.032 | 38.437 ± 0.013 | −0.007 [−0.022, +0.009] |
| Fast v1 (`B=4096`, `lr=0.006`, 40 ep, mild weights, `fp8`) | 36.4 s | 3.86× | 0.063273 | 38.301 ± 0.009 | 38.449 ± 0.010 | +0.005 [−0.010, +0.020] |

Baseline v1 with `--precision fp8` is the standard for new fits.

The Fast v1 recipe is for quick screening only, with every arm on the same
recipe. Do not compare it with v1 fits. Its hidden weights trade recall at
one to three reveals, where the hybrid uses the model alone, for recall at
seven. A 22 December rerun with three seeds each gave these validation
changes against the original FP32 fits, in points, with paired
owner-clustered 95% intervals:

| Revealed | Baseline v1, `fp8` | Fast v1, `fp8` | Fast v1, `fp8`, uniform weights |
| --- | ---: | ---: | ---: |
| Mean | +0.012 [−0.010, +0.034] | −0.001 [−0.024, +0.022] | −0.033 [−0.056, −0.010] |
| 1 | −0.004 [−0.026, +0.019] | −0.029 [−0.053, −0.005] | −0.021 [−0.045, +0.002] |
| 2 | −0.020 [−0.054, +0.013] | −0.067 [−0.103, −0.032] | −0.056 [−0.090, −0.022] |
| 3 | +0.001 [−0.038, +0.040] | −0.063 [−0.103, −0.022] | −0.024 [−0.064, +0.015] |
| 4 | +0.023 [−0.024, +0.069] | +0.018 [−0.029, +0.066] | −0.005 [−0.051, +0.042] |
| 5 | +0.011 [−0.044, +0.067] | −0.017 [−0.075, +0.040] | −0.048 [−0.104, +0.007] |
| 6 | +0.060 [−0.010, +0.131] | +0.066 [−0.008, +0.139] | −0.018 [−0.090, +0.055] |
| 7 | +0.015 [−0.052, +0.081] | +0.085 [+0.016, +0.154] | −0.057 [−0.126, +0.011] |

The test fold had already been scored by five studies
([historical confirmation](fresh_test.md#historical-result-from-dec-22-2026)), so the small test changes above do not
rank the variants.

Fast v1, screening only (use `--precision bf16 --lr 0.005 --max-iter 38 --patience 39` on GPUs without FP8):

```sh
python exp.py run --dataset DATA --vocab dataset --task multilabel --backend torch --embed 128 --hidden 2048,1024 --dropout 0.1 --optimizer adamw --weight-decay 0.01 --lr 0.006 --schedule cosine --warmup-steps 400 --batch 4096 --masks-per-deck 4 --max-iter 40 --patience 41 --hidden-weights 1.35,1.25,1.15,1.05,0.95,0.85,0.7 --precision fp8 --state v1_fast.train --save v1_fast.pt
```

## Data and protocol

- Split and data come from the [game mode follow-up](game_mode_experiment.md#follow-up-at-larger-scale-17-december-2026):
  training on 10 to 16 December, validation 17 December 00:00 to 05:00 UTC,
  10,000 decks per mode, and test 05:00 to 12:35 UTC, 25,000 decks per mode.
  Training used the 50/50 Ranked/Trophy Road arm drawn once with seed 11,
  553,654 decks.
- Every fit ran its full budget and restored its lowest validation loss
  epoch, which was the final epoch in every tuned fit. Configurations were
  ranked by sampled validation Mean Recall@H. The test fold was scored once,
  for the winner and the old defaults only.
- Screening used one seed, 11. Each stage started from the best
  configuration so far.

## What mattered

Validation Mean Recall@H %, seed 11. Repeated seeds differed by about 0.02.

1. **Optimizer**, +0.34. Cosine at 0.003 scored 37.12, against 36.78 for
   constant 0.001. Constant 0.01 was unstable (33.92). Cosine helped at 0.001
   and 0.003 but hurt at 0.0003.
2. **Capacity**, +1.03, the largest gain. Width 2048/1024 beat 1024/512 by
   about 0.33 and 512/256 by about 0.9. Embedding 128 added 0.12 at the
   largest width. Larger models preferred half the learning rate (0.0015).
3. **Regularization**, +0.16. Dropout 0.1 with decay 0.01 scored 38.31.
   Without dropout it scored 38.27, at 0.2 38.22 and at 0.3 38.06. Decay 0.1 hurt.
4. **Batch**, no change. Batch 2,048 at twice the learning rate matched
   batch 1,024 (38.307 against 38.311) with 30% less time. Batch 4,096
   cost about 0.04.

## With retrieval first

Exact pooled retrieval ranks the cards in every training observation that
contains all revealed cards. The hybrid uses it when at least k observations
match and otherwise uses the model. Model recall averages the three seeds.
Routes were chosen per reveal count on validation, from the model alone
(k = 0) and k of 1, 2, 3, 5, 10, 20 and 50. Both pools end before validation.
The intervals are paired and clustered by owner. They omit training and
retrieval-pool variation.

| Test, Mean Recall@H % | Mean | Change | 95% interval |
| --- | ---: | ---: | ---: |
| Baseline v1 alone | 38.444 | 0 | |
| Retrieval first at every count, model's 553,654 training decks | 40.633 | +2.189 | [+2.060, +2.318] |
| Validation route, same pool | 40.960 | +2.516 | [+2.393, +2.638] |
| Retrieval first at every count, all 2,301,117 training-period decks | 43.322 | +4.878 | [+4.731, +5.025] |
| **Validation route, all decks** | **43.684** | **+5.240** | [+5.099, +5.380] |

Validation chose the same route for both pools: the model alone for one to
three reveals and retrieval on any single match from four reveals onwards.
The routed hybrid scored 40.897 and 43.667 on validation.

Test recall by revealed cards, with the 2.3M pool:

| Revealed | 1 | 2 | 3 | 4 | 5 | 6 | 7 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Contexts with a match % | 100.0 | 100.0 | 99.9 | 96.2 | 82.2 | 66.0 | 56.4 |
| Model alone | 26.32 | 34.93 | 39.71 | 41.57 | 42.21 | 42.29 | 42.07 |
| Model, matched contexts | 26.32 | 34.93 | 39.73 | 42.42 | 46.63 | 52.66 | 57.43 |
| Retrieval, matched contexts | 25.21 | 33.74 | 39.50 | 43.92 | 55.05 | 71.72 | 85.31 |
| Validation route | 26.32 | 34.93 | 39.71 | 43.02 | 49.13 | 54.87 | 57.79 |

- With three or fewer reveals nearly every context matches, and the model
  ranks better than raw co-occurrence. That lead disappears once retrieval
  also knows the mode and tower ([backoff chain](backoff_chain.md)).
- From four reveals onwards retrieval wins clearly where it matches. At seven
  it recovers 85% of last cards, against 57% for the model on the same
  contexts.
- Requiring more support only lowered recall. Retrieval on a single matching
  observation beat the model on average. At seven reveals k = 2 dropped from
  57.82 to 49.57 on validation.
- A larger pool raised hybrid recall by about 2.7 points. The model had
  stopped improving with more data, but retrieval still benefits.
- Model recall stays near 42% from four to seven reveals, so it does not
  exploit more evidence the way retrieval does. This is the main target for
  model work.

Reproduce with `python -m experiments.baseline_hybrid` after the baseline
fits exist. `python -m experiments.baseline_hybrid report` reprints the tables.

## Open questions

- The widest model and the 128 embedding were both at the edge of the grid.
  The next capacity step, for example 4096/2048 or three layers, may still gain.
- Every tuned fit was best at its last epoch. A cosine run to twice the
  budget would show whether longer training helps.
- Retrieval ignores recency, and weighting by it may help. Adding the tower
  and blending with the model did, on validation
  ([backoff chain](backoff_chain.md)).
- The Transformer was not tuned. Compare it with this baseline after its
  own learning-rate search.

Reproduce with `python -m experiments.baseline`, which needs the scale
study's local pool. Rerunning it skips finished fits and resumes an
interrupted one. `python -m experiments.baseline summary` prints the
tables. Results stay in `experiments/local/baseline/`.
