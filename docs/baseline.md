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
| Fit time, RTX 4070 SUPER | about 2.5 minutes | about 3.2 minutes |

```sh
python exp.py run --dataset DATA --vocab dataset --task multilabel --backend torch --embed 128 --hidden 2048,1024 --dropout 0.1 --optimizer adamw --weight-decay 0.01 --lr 0.003 --schedule cosine --warmup-steps 1000 --batch 2048 --masks-per-deck 4 --max-iter 46 --patience 47 --state v1.train --save v1.pt
```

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

## Open questions

- The widest model and the 128 embedding were both at the edge of the grid.
  The next capacity step, for example 4096/2048 or three layers, may still gain.
- Every tuned fit was best at its last epoch. A cosine run to twice the
  budget would show whether longer training helps.
- The Transformer was not tuned. Compare it with this baseline after its
  own learning-rate search.

Reproduce with `python -m experiments.baseline`, which needs the scale
study's local pool. Rerunning it skips finished fits and resumes an
interrupted one. `python -m experiments.baseline summary` prints the
tables. Results stay in `experiments/local/baseline/`.
