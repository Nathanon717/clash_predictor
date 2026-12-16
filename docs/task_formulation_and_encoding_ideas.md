# Task formulation and encoding research ideas

The [implemented protocol](task_formulation_and_encoding.md) is the baseline.
These proposals have no results yet.

## Separate supervision from the probability scale

Use identical partial contexts and the same number of optimizer updates.
Compare masked BCE with a categorical loss that puts mass 1/h on each of
the h hidden cards. Include a third arm that samples one of those h labels
uniformly. The two categorical arms have the same expected gradient for
a fixed context. Their difference estimates the cost of target sampling
noise. Compare per-h recall and inclusion calibration after multiplying
categorical probabilities by h. Report how often the scaled values exceed
one before applying any calibration. This isolates a confound in the
historical last-card versus multi-label comparison.

## Measure the value of knowing a variant at reveal time

Construct paired inputs that identify the same visible base cards. For
each visible card independently, mark its exact state as known or unknown.
Give an unknown state a separate indicator so it cannot be confused with
a confirmed base card. Hold the hidden exact labels fixed across conditions.
Measure how much one additional confirmed variant changes recall and log
loss for *other* cards. Compare to revealing the state of a randomly chosen
card of similar frequency. This measures the value of the information
without assuming a replay tells us when it becomes visible.

## Check probability consistency as evidence accumulates

For a fixed context with h hidden cards, reveal one more uniformly chosen
hidden card. For each candidate, average its updated inclusion estimate
over possible reveals, counting a direct reveal of that candidate as
certainty. Under the uniform mask process this average should recover the
earlier estimate. Estimate the discrepancy on held-out nested masks,
separating errors in predicted total count from errors in individual
cards. If large discrepancies persist after calibration, test a consistency
penalty on paired training masks and check whether it improves log loss
without reducing recall.

## Price collisions between alternative variants

Compare an exact-token shortlist with a list restricted to one guess per
base family and a third list that displays one base plus conditional variant
probabilities. Fix the number of display slots. Measure exact hits, distinct
base hits and the fraction of slots spent on alternative variants. Report
the trade-off separately for one, three and seven reveals. This tests whether
a user-facing shortlist should optimize token coverage or distinct threats.
