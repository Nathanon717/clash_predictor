# Inference and hybrid prediction research ideas

## Can the neural model identify missing alternatives on retrieval hits?

Exact retrieval gives zero mass to every unobserved completion. On
out-of-fold hits, measure how much neural inclusion mass lies outside the
retrieved candidate set. Test whether this predicts missing true cards
after controlling for reveal count, support and vote concentration. Compare
reserving one shortlist slot for a neural outsider against pure retrieval,
pure neural scoring and a fixed mixture. Keep the same H slots and charge
the displaced candidate against recall. Freeze the rule before testing
on a later window and report the cost of running both models.

## Does changing the pool invalidate a fallback calibrator?

Freeze one network and a future query set. Grow the historical pool in
chronological blocks, recording the first block where each miss becomes
a hit. Compare calibration on surviving misses with the original miss
population. Repeat with random blocks of equal size to distinguish pool
growth from temporal drift. Test whether reweighting old validation misses
by their estimated probability of remaining misses recovers reliability
without refitting the network. Estimate survival using earlier windows only.
Report effective sample size, top-card Brier and recall by reveal count.
