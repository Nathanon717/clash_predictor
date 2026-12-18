# Retrieval experiments to run later

These hypotheses are separate from the [exact baseline](retrieval.md).
Select settings on rolling validation windows and reserve a later untouched
time window for the chosen policy. Keep masks paired across methods.

## Can an opponent's player tag improve live predictions?

Look up the deck owner's tag from the collector ID and take their latest
recorded deck in the current mode. If it contains every reveal, suggest its
remaining cards. Otherwise keep the usual pooled retrieval and fallback.
Check compatibility again after each reveal. This is an offline experiment.
Live use depends on obtaining the correct tag during the match.

Run `python -m experiments.opponent_history` with the local December crawls.
The history and pooled index both use `broad_20261216.json.gz`, completed
before validation. Score all battles from 00:00 to 05:00 UTC on 17 December
2026 in `ladder_20261217.json.gz` and `ranked_20261217.json.gz`, without
adding any of them to history. Both methods pool towers and match variants
exactly. A compatible prior deck guarantees a pooled hit, so only those
queries need rescoring. All other queries contribute zero change.

| Mode | Battles | Same-mode history | Repeated all eight given history | Mean Recall@H gain (points, 95% interval) |
| --- | ---: | ---: | ---: | ---: |
| Trophy Road | 43,243 | 9,493 (22.0%) | 72.0% | +5.05 [4.87, 5.24] |
| Ranked | 41,279 | 17,561 (42.5%) | 62.5% | +12.55 [12.28, 12.82] |

Gains cover **all battles** with the standard paired reveal masks and
approximate intervals clustered by owner. With one reveal, the gains were
13.07 and 21.85 points respectively. At seven reveals they fell to 0.38
and 1.74 points. The masks simulate reveals because logs lack play order.

These crawls may revisit the same player networks. Measure tag availability
and coverage on independent live opponents before projecting the gains.
Repeat with older snapshots and compare the latest deck with votes from
several recent decks, especially for players who switch builds often.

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
