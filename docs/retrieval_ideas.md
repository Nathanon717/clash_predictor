# Retrieval experiments to run later

These hypotheses are separate from the [exact baseline](retrieval.md).
Select settings on rolling validation windows and reserve a later untouched
time window for the chosen policy. Keep masks paired across methods.

## How many independent examples support a confident prediction?

Compare raw match count with effective support computed from the concentration
of matching battles by owner. For example, ten battles from one owner give
effective support one under inverse summed squared owner shares. Test whether
this predicts top-card errors after controlling for vote margin and reveal
count. Fit calibration on out-of-fold predictions from earlier dates only.
Evaluate reliability and risk at fixed answer rates, separating unknown IDs.

## Which reveal makes the answer unreachable?

On a miss, remove each reveal in turn and measure which deletion restores
support. Compare equal voting across recovered subsets with weighting by
how well each subset predicts its omitted reveal on past training folds.
Exclude all revealed families from candidate scores and account for battles
that match several subsets. Report recovered candidate recall before ranking,
then recall at the hidden-card budget on pooled misses and on new base sets.
This tests whether one unusual substitution can explain useful near matches.
