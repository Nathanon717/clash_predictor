# Training infrastructure research ideas

These studies remain open. The [training audit](training_infrastructure.md)
reports the controls already run.

## When should validation spend another forward pass?

A fixed validation panel is reproducible, but a long search can favor a
checkpoint that happened to fit those particular reveal subsets. Split the
validation **observations** into selection and confirmation panels before
fitting. On selection decks, compare the current fixed draws with a rule
that adds paired masks only when two checkpoints are close. Cap total
validation forwards at the same number for both procedures. Estimate regret
on the untouched confirmation decks with exhaustive masks, across many
training seeds. Keep test sealed.

## Would sampling without replacement make an update more informative?

The same deck can present almost the same context on consecutive passes.
For a fixed hidden count, cycle through the possible subsets for that
observation in a random order before repeating any. Compare with independent
draws using the same sequence of hidden counts, batch membership, optimizer
steps and validation schedule. Report variation of gradient direction across
successive passes as well as mean recall, per-count recall and calibration.
Measure the extra sampler state and resume cost. Begin with frequent exact
builds, where many observations can represent the same composition.

## Do hidden counts compete for the same updates?

On training decks only, form paired batches from the same deck IDs at
different reveal counts. Track cosine similarity and magnitude of their
gradients separately for the embedding table and readout during fitting.
If conflicts persist, compare random mixing with accumulation of one
balanced set of reveal counts per update. Hold total contexts, effective
batch, optimizer and update count constant. Check which reveal counts gain
or lose on validation, especially for previously unseen base sets. This
tests a possible reason for the old weighting results without changing the
loss or the architecture.
