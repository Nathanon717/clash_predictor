# Retrieval experiments to run later

These hypotheses are separate from the [exact baseline](retrieval.md).
Select settings on rolling validation windows and reserve a later untouched
time window for the chosen policy. Keep masks paired across methods.

## Can an opponent's player tag improve live predictions?

Look up the deck owner's tag from the collector ID. Compare two rules using
only that player's history in the current mode.

- **Latest** checks only the most recent deck. Use it if it contains every reveal.
- **Frequency** considers every deck containing all reveals. Pick the most
  frequently played one, breaking ties by most recent use. Each distinct
  battle counts once. Card order and tower choice do not distinguish decks.

Suggest the chosen deck's remaining cards. If no deck qualifies, keep the
usual pooled retrieval and fallback. Check compatibility after each reveal.
This is an offline experiment. Live use depends on obtaining the correct tag.

Run `python -m experiments.opponent_history` with the local December crawls.
The history and pooled index both use `broad_20261216.json.gz`, completed
before validation. Score all battles from 00:00 to 05:00 UTC on 17 December
2026 in `ladder_20261217.json.gz` and `ranked_20261217.json.gz`, without
adding any of them to history. Both methods pool towers and match variants
exactly. A compatible prior deck guarantees a pooled hit, so only those
queries need rescoring. All other queries contribute zero change.

Mean Recall@H gains in percentage points over pooled retrieval, with
approximate paired 95% intervals clustered by owner for the direct comparison.

| Mode | Battles | Same-mode history | Latest | Frequency | Frequency minus latest |
| --- | ---: | ---: | ---: | ---: | ---: |
| Trophy Road | 43,243 | 9,493 (22.0%) | +5.0504 | +5.0592 | +0.0088 [0.0026, 0.0151] |
| Ranked | 41,279 | 17,561 (42.5%) | +12.5476 | +12.8619 | +0.3143 [0.2609, 0.3677] |

Gains cover **all battles** using the same standard reveal masks. The masks
simulate reveals because logs lack play order. Among players with history,
the latest deck matched all eight cards in 72.0% of Trophy Road battles
and 62.5% of Ranked battles.

| Frequency minus latest (points) | 1 reveal | 2 | 3 | 4 | 5 | 6 | 7 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Trophy Road | +0.024 | +0.022 | +0.007 | +0.004 | +0.004 | 0.000 | +0.001 |
| Ranked | +0.442 | +0.498 | +0.494 | +0.402 | +0.219 | +0.098 | +0.048 |

The gain came from finding older decks when a reveal ruled out the latest
deck. Overriding a compatible latest deck cost accuracy. Each contribution
below uses the full evaluation denominator, with zero change outside its
subset. Values are rounded independently.

| Mode | Latest ruled out | Latest still compatible |
| --- | ---: | ---: |
| Trophy Road | +0.0096 | −0.0007 |
| Ranked | +0.3548 | −0.0404 |

This suggests keeping the latest deck when compatible and using frequency
only when it fails. The first contribution above measures that rule's gain
over latest on this window. Validate it on a fresh window before adoption.

These crawls may revisit the same player networks. Measure tag availability
and coverage on independent live opponents before projecting the gains.
Repeat with older snapshots and compare the latest deck with votes from
several recent decks, especially for players who switch builds often.

## How often does a returning player reuse an entire deck?

Before any reveals, 67.3% of the average returning player's battles used
a deck we had seen them play. The latest deck alone matched 65.9%. These
are exact eight-card matches, including variants, ignoring order and tower.
The favourite is the most frequently observed deck with ties broken by
recency. **Any** measures whether the answer was in the player's history.
It gives an upper bound for a predictor that must choose one recorded deck.

Run `python -m experiments.deck_reuse` to reproduce the [full results](deck_reuse.csv)
with the same frozen pool and five-hour validation window as above. Exclude
battles without same-mode history. Even in the combined results, only decks
from the current mode can match. Player weighting averages each player's
hit rate within the group, giving every player equal weight. Battle weighting
counts each match equally. One player qualified in both modes.

| Mode | Weight | Sample size | Latest | Favourite | Any |
| --- | --- | ---: | ---: | ---: | ---: |
| Both | Player | 20,665 | 65.9% | 65.1% | 67.3% |
| Ranked | Player | 14,882 | 63.9% | 62.9% | 65.7% |
| Trophy Road | Player | 5,784 | 71.1% | 70.8% | 71.3% |
| Both | Battle | 27,054 | 65.9% | 65.2% | 67.2% |
| Ranked | Battle | 17,561 | 62.5% | 61.7% | 64.5% |
| Trophy Road | Battle | 9,493 | 72.0% | 71.7% | 72.2% |

The CSV gives percentages for both weightings by number of prior battles,
hours since the last recorded battle and number of distinct prior decks.
Each breakdown groups the same sample separately. Hour ranges include
the lower endpoint and exclude the upper one. A player's validation battles
can span multiple age groups. The shortest possible gap in these files is
just over three hours. The Trophy Road group with 10+ prior battles has
only three players, too few for a useful estimate.

Recency and diversity look different by mode. Among Ranked players with
one distinct prior deck, 71.2% reused it. With four or more decks, 30.6%
reused any of them (565 players). Trophy Road went the other way, from
67.8% to 91.5% (129 players in the latter group). These groups can also
differ in recency, activity and how the crawl found them. Treat these
comparisons as descriptive until repeated on independent samples.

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
