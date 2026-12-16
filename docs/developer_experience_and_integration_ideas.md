# Research questions about reproducibility

## Can environment drift reverse a model choice?

Freeze one corpus, training order, mask manifest and set of seeds. Fit the
same two closely matched candidates in two supported runtimes. Cross-score
each saved checkpoint in both runtimes to separate variation introduced by
fitting from variation introduced by scoring. Record changes in top-H
membership near the cutoff, paired mean recall differences and how often
the preferred candidate reverses. Compare those changes with ordinary
between-seed variation before deciding whether results can be pooled
across runtimes. Keep the existing strict replay checks during the study.
