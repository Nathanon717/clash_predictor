# Inference and hybrid prediction research ideas

## Does changing the pool invalidate a fallback calibrator?

Freeze one network and a future query set. Grow the historical pool in
chronological blocks, recording the first block where each miss becomes
a hit. Compare calibration on surviving misses with the original miss
population. Repeat with random blocks of equal size to distinguish pool
growth from temporal drift. Test whether reweighting old validation misses
by their estimated probability of remaining misses recovers reliability
without refitting the network. Estimate survival using earlier windows only.
Report effective sample size, top-card Brier and recall by reveal count.
