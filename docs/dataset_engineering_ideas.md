# Dataset engineering research ideas

These proposals need new evidence. The implemented split and audit procedures
are in [Dataset engineering](dataset_engineering.md).

## Measure reveal-order bias

Collect a consented, time-ordered replay sample with complete decks. On the
same games, compare top-k and calibration after the first two, four and six
distinct cards with uniformly sampled contexts of the same size. Stratify by
whether expensive cards remain hidden. Use owner-level paired differences
to decide if a play-order sampler merits training.

## Estimate how long a retrieval index stays useful

Freeze one model. Build strictly past-only retrieval pools ending 1, 3, 7 and
14 days before each evaluation window, matching the number of indexed rows
and mode mix. Track coverage, wrong high-confidence matches and fallback
accuracy separately across balance changes. Compare several disjoint weeks
before choosing an index refresh interval.

## Quantify crawl selection with independent seed panels

Collect contemporaneous, equal-budget crawls from disjoint seed panels.
Measure intersections of owners and builds by crawl depth, then evaluate
each panel's training pool on future owners from the other panels. Compare
within-panel and across-panel differences after matching mode and time.
This tests whether the apparent recurrence advantage survives a new network.

## Separate changed labels from changed coverage

From one raw snapshot, prepare legacy, numeric-level and base views. Compare
base-card accuracy on their shared observation IDs using a common player/time
holdout, then quantify the additional population admitted by each view. Score
numeric-level errors separately for cards observed at more than one positive
level. This distinguishes selection effects from representation effects.
