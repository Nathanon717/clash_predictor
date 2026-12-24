# Experiment management research ideas

These proposals concern how to spend a research budget. Use development
folds throughout and confirm final comparisons on a [fresh test](fresh_test.md).

## When does early elimination favor the wrong objective?

Train a small crossed grid of LOO, multilabel and frozen-embedding models
to a common full budget. Retain validation curves and per-stage costs.
Replay successive halving offline with promotion points defined by epochs,
optimizer updates, examples or elapsed time. Charge embedding pretraining
to each candidate that requires it. At equal total cost, measure how often
each rule discards the eventual best configuration and the loss in mean
Recall@H on independent confirmation decks. Report results separately for
slow-starting architectures. This tests whether the search procedure itself
creates an apparent architecture advantage.

## How should we divide compute between settings and repetitions?

Use a dense grid with many independent initializations as a reference.
Simulate equal-cost searches that spend the next fit on a new setting,
another shared seed for all finalists, or another seed only for a close
pair. Use disjoint seeds to estimate the selected configuration's expected
score. Track selection regret, rank reversals and total updates, stratified
by the size of the true gap. Test whether pairing seed numbers helps across
different architectures as much as it does within one architecture.

## Does failure censoring change the research conclusion?

Record memory, wall time and completion status for a balanced grid. On
larger hardware, recover cells that exceeded the original memory budget
without changing optimizer batches. Replay the search under several memory
and time limits. Compare rankings from completed cells alone with rankings
from the recovered panel and with a policy that explicitly treats resource
limits as deployment constraints. Separate numerical failures from resource
failures. A configuration that cannot train reliably has a different cost
from one that simply needs a larger device.
