# Per-league Ranked study, 21 December 2026

Does a model trained on one Ranked league predict that league better, which
leagues are easier, and how does behaviour change with league number?

## Setup

- Data: `leagues_L1..L7.json.gz`, 600,000 Ranked decks per league, battles
  Dec 19 to Dec 21. Everything from Dec 21 00:00 UTC on is sealed as
  `leagues_dec21` (see [sealed_test.md](sealed_test.md)) and was not read.
- Folds, the same boundaries for every league, then a random sample (seed 11)
  down to the smallest league: train before Dec 20 18:00 (287,009 decks),
  validation 18:00 to 21:00 (56,696), test 21:00 to 24:00 (50,178). No
  deduplication: repeated decks are part of the real task.
- Arms: Baseline v1 hyperparameters, three seeds, the Baseline v1 budget of
  about 102M training contexts, catalogue vocabulary.
  - D1 to D7: one model per league.
  - Pm: pooled, same size (about 41,000 decks from each league).
  - Pf: pooled, every league's training fold (2,009,063 decks, 13 epochs).
    Same budget, so likely under-trained compared with the league models.
- References from each league's training fold: card popularity, and exact
  retrieval with popularity fallback. Hybrids use retrieval when at least k
  training observations contain every revealed card, otherwise the model;
  k per reveal count comes from validation, and the pool is the model's own
  training set.
- Mean Recall@H over reveal counts 1 to 7. ± is the owner-clustered standard
  error, conditional on the fits. The seed standard deviation was 0.03 points
  or less for every league.

Reproduce with `python -m experiments.league_study run` (about 4.5 hours on an
RTX 4070 SUPER, mostly the retrieval references); `status` shows progress and
`report` reprints the tables. Results stay in `experiments/local/leagues/`.

## Results, test folds

| Mean Recall@H % | L1 | L2 | L3 | L4 | L5 | L6 | L7 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Popularity | 15.02 | 14.52 | 14.08 | 13.25 | 12.65 | 12.37 | 12.78 |
| Retrieval, popularity fallback | 37.06 | 38.94 | 41.66 | 44.03 | 53.27 | 59.12 | 65.16 |
| **Dedicated model** | **35.62** | **36.71** | **39.35** | **42.17** | **51.47** | **59.14** | **66.56** |
| Pm model | 33.84 | 35.18 | 37.98 | 40.78 | 49.01 | 55.26 | 62.28 |
| Pf model | 34.16 | 35.50 | 38.32 | 41.10 | 49.26 | 55.45 | 62.31 |
| **Dedicated hybrid** | **40.30** | **42.20** | **44.88** | **47.47** | **56.17** | **61.94** | **67.68** |
| Pm hybrid | 34.84 | 36.63 | 39.42 | 42.28 | 51.12 | 58.08 | 64.70 |
| Pf hybrid | 38.95 | 42.24 | 45.17 | 47.58 | 56.01 | 62.11 | 66.73 |

Standard errors are 0.06 to 0.32 points. Paired changes:

| Points | L1 | L2 | L3 | L4 | L5 | L6 | L7 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Dedicated − Pm, model | +1.78 | +1.53 | +1.38 | +1.39 | +2.47 | +3.88 | +4.28 |
| Dedicated − Pf, model | +1.47 | +1.20 | +1.04 | +1.06 | +2.21 | +3.70 | +4.25 |
| Dedicated − Pf, hybrid | +1.34 ± 0.04 | −0.04 ± 0.06 | −0.30 ± 0.06 | −0.11 ± 0.05 | +0.16 ± 0.06 | −0.17 ± 0.10 | +0.95 ± 0.10 |

Why the leagues differ (training fold, and test decks against it):

| | L1 | L2 | L3 | L4 | L5 | L6 | L7 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Owners in training | 181k | 180k | 170k | 161k | 100k | 45k | 26k |
| Effective number of decks | 81,843 | 76,333 | 62,464 | 48,233 | 19,153 | 8,285 | 3,911 |
| Card entropy, bits | 6.85 | 6.89 | 6.93 | 6.98 | 7.00 | 6.97 | 6.89 |
| Test deck exactly in training | 41.1% | 45.0% | 49.3% | 52.7% | 66.5% | 73.4% | 80.7% |
| Same owner, same deck in training | 25.7% | 28.9% | 30.4% | 31.1% | 41.6% | 48.8% | 54.6% |
| Retrieval match at 7 reveals | 44% | 48% | 52% | 55% | 69% | 76% | 83% |

Dedicated model by reveal count:

| | 1 | 2 | 3 | 4 | 5 | 6 | 7 |
|---|---:|---:|---:|---:|---:|---:|---:|
| L1 | 27.21 | 31.77 | 35.08 | 37.24 | 38.59 | 39.42 | 40.05 |
| L4 | 28.14 | 36.14 | 41.26 | 44.48 | 46.62 | 48.45 | 50.08 |
| L7 | 37.31 | 54.18 | 64.96 | 71.91 | 76.20 | 79.38 | 81.97 |

Cross-league, model alone (row trained on, column tested on):

| | L1 | L2 | L3 | L4 | L5 | L6 | L7 |
|---|---:|---:|---:|---:|---:|---:|---:|
| D1 | **35.62** | 35.21 | 37.15 | 39.18 | 45.73 | 50.16 | 54.26 |
| D2 | 33.90 | **36.71** | 37.89 | 39.72 | 46.60 | 51.24 | 55.68 |
| D3 | 33.65 | 34.85 | **39.35** | 40.39 | 47.37 | 52.38 | 57.10 |
| D4 | 33.11 | 34.41 | 37.34 | **42.17** | 48.48 | 53.44 | 58.59 |
| D5 | 30.82 | 32.32 | 35.50 | 38.82 | **51.47** | 55.31 | 59.91 |
| D6 | 27.84 | 29.44 | 32.80 | 36.42 | 46.01 | **59.14** | 61.22 |
| D7 | 25.42 | 27.02 | 30.39 | 34.22 | 44.31 | 51.68 | **66.56** |

Test decks of each league (column) that appear exactly, same 8 cards, in each
league's training fold (row), %:

| | L1 | L2 | L3 | L4 | L5 | L6 | L7 |
|---|---:|---:|---:|---:|---:|---:|---:|
| D1 | **41.1** | 28.1 | 25.9 | 28.4 | 38.9 | 46.4 | 53.8 |
| D2 | 20.3 | **45.0** | 32.7 | 29.5 | 39.7 | 47.3 | 55.5 |
| D3 | 20.2 | 21.7 | **49.3** | 35.5 | 41.5 | 49.1 | 57.4 |
| D4 | 19.7 | 21.4 | 25.7 | **52.7** | 49.1 | 50.9 | 59.8 |
| D5 | 18.3 | 20.3 | 24.7 | 29.4 | **66.5** | 61.6 | 62.1 |
| D6 | 16.4 | 18.4 | 22.6 | 27.4 | 39.9 | **73.4** | 66.8 |
| D7 | 14.9 | 16.8 | 20.6 | 25.5 | 38.0 | 48.3 | **80.7** |

Over the 49 cells, this share correlates 0.94 with the model's recall in the
cross-league matrix below. Off the diagonal it is almost never the same
player: the same owner with the same deck is 0.0 below the diagonal, and above
it 8 to 21% one league up (players who climbed after the training period),
then at most 2.0%. D1 to D4 on L7 is 0.1 to 0.4%. No test player appears in
a higher league's training fold, so nobody dropped a league between the
two periods.

## Hypotheses

Written before the run, Holm over four. Every p was below 1e-6.

| | Prediction | Estimate | Outcome |
|---|---|---:|---|
| H1 | Model recall rises with league | +5.35 points per league, Spearman ρ = 1 | Supported |
| H2 | Gain over popularity falls with league | +5.80 points per league | **Rejected, opposite sign** |
| H3 | Dedicated beats Pm on its own league | +2.39 points, mean over leagues | Supported |
| H4 | Cross-league penalty grows with distance | −1.53 points per league step | Supported |

## What it means

1. **Higher leagues are much easier, and the step is at L5.** Recall rises
   from 35.6 in L1 to 66.6 in L7, with most of the rise from L4 to L7. The
   cause is repetition of whole decks, not staple cards: popularity gets
   slightly worse with league and card entropy is flat, but the effective
   number of decks falls 21× and 81% of L7 test decks already appear in
   training (55% from the same player). The high-league decks are mostly
   common decks that are played in every league: 54 to 67% of L7 test decks
   are in each lower league's training fold, from different players. L1 test
   decks are spread out, and only 15 to 20% appear in any other league. This
   is why every model scores higher on higher leagues. Crawl coverage adds to
   it: the 26k L7 players are close to the whole league, while L1's 181k are
   a small share of it.
2. **H2 was the wrong yardstick.** Popularity only measures concentration on
   single cards, which is flat across leagues. The model's gain grows with
   league because it learns whole repeated decks. The model curve shows this
   too: in L7 recall climbs with every reveal, to 82% at seven, while L1
   stays near 40% from five reveals on, the plateau Baseline v1 showed.
3. **Per-league models beat pooled ones as models,** by 1 to 1.8 points in
   L1 to L4 and 2.2 to 4.3 in L5 to L7. That holds even against Pf with 7× the
   data, and the gap grows with league. The cross-league matrix is
   asymmetric: high-league models transfer worst to low leagues (D7 loses
   10 points on L1), and a model from a far league loses 12 points on L7.
4. **With retrieval in front, pooling all leagues is nearly as good.** The
   Pf hybrid is within 0.3 points of the dedicated hybrid in L2 to L6. The
   dedicated hybrid leads only at the ends: +1.34 in L1 and +0.95 in L7. The
   Pm hybrid is 3 to 5.5 points behind, because its pool holds only 41k decks
   from each league. For the deployed system, the retrieval pool's size and
   league matter more than having a dedicated model.
5. **Retrieval alone beats the dedicated model in L1 to L5, and ties or loses
   in L6 and L7,** where the model has effectively memorized the league's
   decks. Every hybrid route uses the model for one or two reveals and
   retrieval on a single match from three or four reveals on.

## Caveats

- All of this is from one 3-hour test block, scored once. The large effects
  (league trend, dedicated versus pooled models) are far beyond the intervals.
  The small hybrid differences (L1 +1.34, L7 +0.95, the rest within ±0.3)
  need the sealed window before they decide anything.
- Pf ran 13 epochs at the same budget. It may gain with longer training, which
  would narrow item 3, though Pf and Pm models differ by only 0.3 points.
- The test window directly follows training, so a model in production, which
  is retrained less often, would see more deck drift. That matters most in the
  high leagues, whose advantage comes from recent repeats.
- The results describe active players' recent Ranked battles at this crawl
  budget, not each league's full population.

## Next

- Agree a decision rule for `leagues_dec21` before scoring it. Candidates:
  dedicated hybrid against the Pf hybrid in L1 and L7, the only hybrid gaps
  near one point.
- Per-league retrieval pools in front of the Pf model, which would separate
  the pool's effect from the model's.
