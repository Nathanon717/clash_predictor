# Backoff chain and miss recall, 22 December 2026

Where does the MLP help once retrieval runs first, and should it train for
those cases? It helps almost only where no recorded deck contains all the
revealed cards. Training on those cases alone made it worse at them.

Numbers are from the scale study's validation fold, 10,000 decks per mode
([split](baseline.md#data-and-protocol)), except for one confirmation. The
k = 1 chain was scored once on the [historical confirmation window](fresh_test.md#historical-result-from-dec-22-2026) of 17
December, 12:35 to 24:00 UTC. It gained **+0.454** [+0.425, +0.484] over the
earlier route, 44.233 against 43.778 (98.33% interval).

## The chain

Look for decks containing every revealed card, in the most similar group
first: same mode and tower, then same mode, then any deck. The mode-aware
[MLP](game_mode_experiment.md#known-game-mode-as-an-input) is last. Each rung
scores `(votes + k * next rung) / (matches + k)`, so the next rung counts as
k extra decks. The pool is all 2,301,117 decks from 10 to 16 December. The
earlier route is the one same-mode retrieval chose on this fold: the MLP for
one and two reveals, then same-mode retrieval.

| Mean Recall@H % | Mean | Change | 95% interval |
| --- | ---: | ---: | ---: |
| MLP alone | 38.652 | −5.868 | [−6.100, −5.635] |
| Earlier route | 44.519 | 0 | |
| Chain, strict backoff (k = 0.001) | 44.913 | +0.394 | [+0.353, +0.434] |
| **Chain, k = 1** | **45.008** | **+0.489** | [+0.446, +0.531] |
| Chain, k = 3 | 44.995 | +0.475 | [+0.436, +0.515] |
| Chain, k = 10 | 44.769 | +0.249 | [+0.211, +0.288] |
| Chain, k = 30 | 42.824 | −1.695 | [−1.802, −1.589] |
| Chain, k per reveal count, cross-fitted by owner | 45.012 | +0.492 | [+0.450, +0.534] |

| Revealed | 1 | 2 | 3 | 4 | 5 | 6 | 7 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Contexts missed % | 0.0 | 0.0 | 0.1 | 3.7 | 17.7 | 34.0 | 43.4 |
| MLP alone | 26.95 | 35.63 | 39.88 | 41.55 | 42.25 | 42.42 | 41.89 |
| Earlier route | 26.95 | 35.63 | 39.99 | 44.29 | 50.82 | 55.86 | 58.10 |
| Chain, k = 1 | 27.01 | 35.80 | 40.80 | 45.34 | 51.52 | 56.30 | 58.28 |

- **Retrieval no longer needs the MLP at one to three reveals.** The MLP led
  there because it knew the tower and mode and pooled retrieval did not.
- **One matching deck should outweigh the MLP.** k = 1 scored best, and k = 30
  costs 2.2 points.
- **The last rung is worth +0.996** [+0.950, +1.043] with the MLP instead of
  the decks sharing the most reveals, both with strict backoff.

## Miss recall

A miss is a context that no pool deck matches, in any mode or tower. Miss
recall is Recall@H on those contexts, weighted as in Mean Recall@H. Misses
are 14.1% of that mean, so one point of miss recall is worth 0.14 overall.
It depends on the pool. Compare models only on the same pool and fold.

| Validation, seed 11 | Overall | Misses | Change on misses |
| --- | ---: | ---: | ---: |
| Dropout 0.1 | 38.31 | 21.91 | 0 |
| Dropout 0 | 38.26 | 21.29 | −0.62 [−0.79, −0.46] |
| Dropout 0.2 | 38.22 | 22.01 | +0.09 [−0.05, +0.23] |
| Dropout 0.3 | 38.06 | 21.93 | +0.01 [−0.13, +0.16] |

These fits share learning rate 0.0015 and batch 1,024. Overall recall barely
separates dropout 0 from 0.1 because the loss sits where retrieval would
answer anyway. Report both numbers for MLP changes. The three Baseline v1
seeds ranged from 21.88 to 22.01, so repeat seeds for differences near 0.1.
The intervals omit training variation.

At seven reveals the MLP matched retrieval on contexts with 1,000 or more
matches (94.1 against 94.0) and trailed far behind on a single match (23.8
against 88.0). It memorizes the common decks but not the rare ones.

## Training for misses

One-off fits with the Fast v1 recipe and uniform hidden counts, without mode
input, changed only how training contexts were drawn. Their sampler is not
in the repository, and the numbers count misses from four reveals on.
"Simulated misses" are contexts that no other pool deck matches.

| Training contexts | Seeds | Miss recall | Change |
| --- | ---: | ---: | ---: |
| Baseline, 553,654 decks | 1 | 21.82 | 0 |
| Only simulated misses from four reveals | 1 | 20.61 | −1.21 [−1.41, −1.01] |
| Same, a quarter of the updates | 1 | 21.33 | −0.49 [−0.66, −0.32] |
| Each distinct deck weighted equally | 1 | 21.98 | +0.17 [+0.01, +0.32] |
| Decks weighted by square root of count | 1 | 22.12 | +0.30 [+0.16, +0.45] |
| All 2.3M decks, modes balanced, square root | 1 | 22.49 | +0.67 [+0.52, +0.81] |
| Baseline | 3 | 21.94 | 0 |
| All 2.3M decks, modes balanced | 3 | 22.16 | +0.22 [+0.13, +0.31] |

- **Training only on misses overfits.** It improved with fewer updates, while
  the baseline got worse. The remaining deficit suggests common decks still
  teach something useful.
- **Misses are mostly variants of known decks.** 52.5% of validation decks are
  in the pool exactly, and another 39.2% share six or seven cards with a pool
  deck. At seven reveals the best fit above recalled 42% of misses for decks one
  card from a pool deck, 18% at two cards and 8% at three.
- **Discounting repeats costs recall at one to three reveals,** 2 to 7 points
  here. That rules it out for a standalone MLP. It costs nothing in the
  chain, which only uses the MLP on misses.
- Simulated misses were rarer than real ones, 31% against 43% at seven
  reveals, because the pool holds decks from the same days as the training
  deck. Hold out later days to simulate them better.

## Can an additive model be the last rung?

Plan, 24 December 2026, fixed before any of these rungs was scored. The
nearest decks lost to the MLP by about 7 points of miss recall. That leaves
open whether the MLP's hidden layers matter, or whether any model that adds
up evidence card by card would do as well. Each rung below replaces the MLP
at the end of the chain, on the same validation contexts.

| Last rung | How it combines the reveals, tower and mode |
| --- | --- |
| Popularity | Ignores the reveals |
| Naive Bayes | Adds one log-odds term per reveal, each counted on its own |
| Linear | Logistic regression, the same kind of terms fitted jointly |
| MLP | The mode-aware MLP. Hidden layers let one card's effect depend on the others |

- The linear rung is the MLP's network without hidden layers, trained with
  Baseline v1's budget and mode embedding. Its 224-wide embedding exceeds the
  211-token vocabulary, so it can represent any logistic regression on these
  inputs. Learning rates 0.003, 0.01, 0.03 and 0.1 are screened on seed 11
  by validation Mean Recall@H, as the MLP's were, then seeds 22 and 33 run.
- Naive Bayes adds one to every count. Reveals and towers never seen in
  training add nothing. It counts the MLP's 553,654 training decks. A second
  copy counts all 2,301,117 pool decks, as a deployed one would.
- **Primary endpoint:** validation miss recall, MLP minus naive Bayes and
  MLP minus linear. Learned rungs average three seeds. The intervals are
  owner-clustered 95% intervals. With a margin of one point of miss recall,
  about 0.14 points overall, a rung **matches the MLP** if the upper bound
  is below 1. The **MLP is clearly better** if the lower bound is above 1.
  Otherwise the result is unresolved.
- The step from naive Bayes to linear measures the cost of counting the same
  evidence twice. The step from linear to the MLP measures what the hidden
  layers add. Chain Mean Recall@H with strict backoff and k = 1 is secondary.
- This is development on the validation fold, which also chose the MLP's
  learning rate. Run a fresh test only if a rung matches the MLP.

```sh
python -m experiments.additive_rungs fit
python -m experiments.additive_rungs compare
```

## Related ideas

- **Backoff and smoothing** in n-gram language models use exact counts where
  they exist and a more general model elsewhere. Kneser-Ney smoothing trains
  that general model on distinct types instead of raw counts.
- **Prior and evidence.** The rung formula is the posterior mean of a
  Dirichlet prior worth k decks, with the MLP as the prior.
- **Reweighting contexts or decks.** Focusing on certain *reveals* keeps the
  true odds of each completion. Deduplicating *decks* changes those odds.

## Reproduce

```sh
python -m experiments.backoff_chain
python -m experiments.backoff_chain misses CHECKPOINT [CHECKPOINT ...]
```

Both need CUDA and the scale study pool. The first also needs the
`mode_input` fits. The first run packs the pool and takes about 80 seconds on
an RTX 4070 SUPER. Later miss reports take a few seconds. The second command
reports changes from the first checkpoint listed. Results stay in
`experiments/local/backoff_chain/`.

## Next

- Add the chain to the prediction API, which still uses pooled retrieval and
  has no mode argument.
- Repeat the +0.454-point comparison on a [fresh test](fresh_test.md).
- Fit a mode-aware MLP on all decks with square-root weights, three seeds,
  and score it as the last rung. Expect about +0.1 overall.
- Reduce misses with a larger or fresher pool and
  [player history](retrieval_ideas.md). Five points of miss recall would add
  only about 0.7 overall.
