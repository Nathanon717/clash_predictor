# Fresh model tests

The Dec 17 05:00?12:35 UTC fold was used to develop several models and retrieval
policies. Treat its scores as development results. Use `exp.py fresh-test` to
compare candidates and a reference on new battles.

```sh
python exp.py fresh-test --name ranked-comparison --model baseline BASELINE.pt --model candidate CANDIDATE.pt --baseline baseline --mode ranked --size 5000 --leaderboard global
```

The test crawls into the shared battle store. It accepts battles strictly newer
than the latest source battle across all contenders, including the validation
and other folds in each contender's source corpus. Supply `--model-cutoff NAME
UTC` or `--pool-cutoff NAME UTC` for historical artifacts whose source cutoff
cannot be read from metadata. Use `--pool NAME DATASET` for a retrieval arm, or
give a model and a pool the same name to score a retrieval-first hybrid.

Every arm scores the same sightings and card reveals. The report includes
Recall@H and paired intervals clustered by player. The test records the crawl
and its results in [fresh_tests.jsonl](../experiments/fresh_tests.jsonl). Rerun
the command after an interruption to start a new sample. A reused name gets
a numeric suffix. The test samples from its own candidates independently
of last-fetch times and updates the shared player table as it collects.

## Historical result from Dec 22, 2026

The `dec17_late` study compared three candidate policies on 50,000 decks
from 48,300 players, split evenly between Ranked and Trophy Road. The
battles ran from Dec 17 12:35:06 UTC to Dec 18 00:00 UTC. Each arm averaged
three seeds, and the 98.33% paired intervals accounted for the three
comparisons.

| Mean Recall@H % | Reference | Candidate | Change | 98.33% interval |
|---|---:|---:|---:|---:|
| Mode as input | 38.423 | 38.936 | +0.513 | [+0.483, +0.544] |
| Same-mode retrieval | 42.844 | 43.487 | +0.643 | [+0.605, +0.680] |
| Backoff chain | 43.778 | 44.233 | +0.454 | [+0.425, +0.484] |

By mode, descriptive only:

| Change, points | Ranked | Trophy Road |
|---|---:|---:|
| Mode as input | +0.497 | +0.530 |
| Same-mode retrieval | +0.296 | +0.989 |
| Backoff chain | +0.568 | +0.341 |

The intervals measure player sampling within that window. The full result
and the recorded inputs are in the [historical result files](../experiments/sealed/).
The `leagues_dec21` window was never scored and its 766,212 decks are ordinary
data in the shared store.
