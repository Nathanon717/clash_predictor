# Model implementation research ideas

## How much information does sum pooling lose on real decks?

Take one frozen embedding table trained only on the benchmark's training
partition. Within each tower and reveal count, find distinct training
contexts with nearly identical sums. Estimate disagreement between their
empirical hidden-card distributions, restricting to repeated contexts and
matching on training frequency. Measure whether a Transformer improves
validation recall specifically near these collisions. Compare with
frequency-matched contexts far from a collision. This tests the pooling
bottleneck separately from the notebook's linear probe of embedding quality.

## Can the frozen table adapt to a changing metagame with a small update?

Pretrain on an earlier time window. On a disjoint, more recent training
window compare freezing, full fine-tuning and a low-rank additive update
to the card table. Keep the readout, masks and optimizer-step budget fixed.
Evaluate on a later validation window with the same vocabulary. Report
recall separately for cards whose frequency rose, fell or stayed stable,
using thresholds defined from training alone. Include an older validation
window to quantify loss of previously useful associations.

## Which interactions justify a deeper set encoder?

Train a multi-layer Transformer, then distill its inclusion predictions
into two matched students, a sum MLP and a model that also sums learned
pairwise features. Keep the teacher and distillation contexts entirely
inside training. Include students trained only on true labels and match
parameter counts and measured inference cost. Check whether pairwise
features recover the teacher's advantage on unseen base decks, especially
when two individually common reveals rarely occur together. Define those
pairs from training counts before inspecting validation outcomes.
