# Evaluation and benchmarking research ideas

These are proposed studies. The [current protocol](evaluation_and_benchmarking.md)
does not assume their outcomes.

## How long does a false warning persist?

Draw one uniform order per held-out deck. After each reveal, track whether
the same incorrect card remains the first suggestion and how often the top
suggestion changes while it is still hidden. Pair methods by deck and order.
Test whether better mean recall also reduces sustained false warnings.
Compare with independent masks at the same reveal counts to separate errors
that persist across a game from differences in average accuracy. This can
be studied without claiming the sampled permutations are actual play order.

## How many independent time windows make a win replicable?

Use a long archive to simulate successive research decisions. Choose between
two fixed procedures on an initial set of weekly windows, then measure how
often the apparent winner loses on the next untouched week. Compare the
observed reversal rate with predictions from owner-clustered intervals and
a time-block analysis. Vary window count while keeping the number of scored
battles approximately constant. This could identify when another collection
date buys more evidence than more battles from the same afternoon.

## What is the cost of showing an extra guess?

Give consenting players randomized, blinded shortlists of different lengths
on the same partial decks. Measure successful identification of a relevant
hidden threat, false alarms and time to decide. Estimate the marginal value
of each extra slot by reveal count on one panel. On a separate panel, test
whether a metric weighted by those estimates predicts decisions better than
mean recall. Keep deck-completion accuracy available as a separate outcome.
