# Clash Royale data collection

> Lines starting with `>` are protocol. Follow them, never edit them.
> This plan is deleted once complete. Nothing outside it (docs, code, comments)
> may name it, its phases or its sections, or otherwise stop making sense
> without it.

**Goal:** Collect targeted, auditable deck observations with minimal manual seeding, even after long gaps and game updates. Preserve the data and mappings needed to reproduce experiments and use older models.

## Handoff

> Scratch, not record — clear it when you complete a phase, never fold it into one.
> Phase done: `Next: Phase N`, nothing else.
> Plan done: `Plan complete`.
> Need the user: `BLOCKED: <question-for-user>`, stop.
> Mid-phase: load the `handoff-check` skill and follow it.
> Resuming: if a load block is present, run the handoff loader on this file first,
> and read nothing its output already gives you.
> Disagrees with the phase tags? Stop and surface it to the user.
> Update it as your last action before your final message, every session.
> # Handoff Rules
> Always follow these rules. Sometimes the user will say "handoff rules"
> in their message which you should substitute for the rules themselves.
> The first thing you do after reading this file is say "Handoff rules applied".
> Every time you start a new (not initial) subtask you MUST output one line each for the following:
> 1. What is the phase's current step, in the plan's words?
> 2. Is the work you're about to do that step, or is it a new problem it uncovered?
> (May or may not benefit from handoff)
> 3. Would a handoff cost less? Estimate the requests left in the phase (every tool
> call is one) and what the next session would need to load. A handoff pays off
> when requests left × (your context − what it needs) > factor × (what it needs + 20k)
> (factor is the session model's cache write/read price ratio: 25 for Codex GPT-6.1 Sol,
> 40 for Opus 5.5's 1-hour TTL; the 20k is an estimated new session's fresh start).
> (If it pays off then hand off, continuing regardless requires user approval)
> When you have run the handoff check, its verdict answers this instead of your estimate.
> 4. Your rationale for why you are/aren't handing off.
> Being "nearly done" counts only as a number of requests left: estimate it, never assume it.
> Begin your final response by repeating 1-4 for each time you did the check, and if there was
> a time that you failed to check.

Next: Phase 1

## Global context

> Constraints, decisions and user rulings that bind more than one phase. One
> line each, tagged with the phase that produced it. Keep it current: fold a
> reversal into the entry it reverses, and delete entries that no longer bind
> any remaining phase. A user's answer to a BLOCKED question is recorded here
> before work resumes.

- [Planning] Keep `python collect.py` and `python exp.py collect` equivalent. Both delegate to `clash_predictor/data/collection.py`. Preserve existing datasets, command forms and model artifacts. Document changed semantics and migration in the README as features land.
- [Planning] Separate the evolving API catalogue, recorded observations and each model's ordered vocabulary. A game update must never silently discard an observation, reinterpret an old token or rewrite an experiment.
- [Planning] Count one opponent deck per player per battle. Both sides of a match are useful. Keep repeated compositions by default. Composition deduplication remains an explicit preparation or training choice.
- [Planning] Seeds steer discovery. Battle fields determine eligibility. Preserve strict arena targeting and natural frequencies within the crawl. No automatic balancing or claim that a crawl represents the whole player population.
- [Planning] Add deterministic offline tests with synthetic API responses, temporary storage and controlled time in every phase. Run `python -m pytest` at each Verify. Local datasets, credentials and live access must be optional for these tests.
- [Planning] Scope ends at reliable collection, preparation and compatibility with existing predictors. Leave comparative training, new architectures, patch attribution and incremental model training to research.

## Phases

> Tag a phase `[in progress]` when you start it, `[done]` when its Verify
> passes. Untagged means untouched.
> Work until the current phase is done, then stop; do not start the next one.
> REMEMBER!! If most of your context is no longer relevant to the rest of the
> phase and much of the phase remains, load the `handoff-check` skill and follow it.
> Verify passes: load the `phase-done` skill.
> A future phase that turns out wrong is edited only with the user's approval.

### 1. Collection reports its real outcome and respects the target

**Outcome:** A caller can distinguish success, exhaustion, timeout and API failure. A failed run cannot silently replace a good dataset.

**Steps:**
1. Distinguish empty logs, bad tags, authentication failures, throttling, transient errors and malformed responses. Fail promptly on bad credentials. Bound retry delays and request timeouts by the remaining budget, respect server backoff and coordinate throttling across workers. Keep credentials out of diagnostics.
2. Reuse workers across batches. Stop accepting rows exactly at the target, including concurrent completions. Enforce the collection deadline across retries and pending work. Report partial results explicitly and protect existing output unless extension or replacement was requested. Publish completed files atomically.
3. Preserve the current meaning of `--target` as additional observations before optional composition deduplication. Report existing, requested, accepted, collapsed and saved counts separately. Correct the misleading resume example in the README. Count discovered, fetched, failed and queued players separately from requests, retries and rejected battles.
4. Fix extension traversal. A previously recorded battle can still lead to an unseen player. Keep one fetch per player per crawl and guard against duplicate observation IDs across runs. Reject malformed identities before indexing them.

**Verify:** With mocked logs, extend A → B → C when A's only observation is already saved and recover the new one from B. Check both perspectives of one match, repeated compositions, empty logs, invalid JSON, 403, 429, 5xx, an expired deadline and simultaneous final responses. Assert exact counts, exit status and preservation of an existing file on failure through both entry points.

**Implementer notes:** The December 2026 smoke test returned zero with the default seed and 10,002 for a target of 10,000 with a working seed. The inner loop's break does not stop the rest of the batch. The current `visited` set includes queued players.

### 2. Game updates cannot erase valid observations

**Outcome:** A new card, tower or unfamiliar variant survives collection and can be reinterpreted offline. Catalogue refreshes preserve previous versions.

**Steps:**
1. Evolve `refresh_cards.py` and the catalogue around API IDs, observed names, variant metadata and first-seen dates. Preserve renames, missing entries and the existing ordered vocabulary before any refresh. Give snapshots stable content identifiers independent of fetch time.
2. Check for changes automatically at collection start. Cache successful snapshots, report differences and warn on stale or unavailable catalogue data. Never overwrite a working snapshot with an incomplete response. Keep collection possible when only the catalogue endpoint fails.
3. Persist versioned, compressed observations before model-specific validation. Retain player and opponent identifiers, battle time and collection time in UTC, battle type, game mode, deck selection, arena IDs and names, available battle-time trophies and league, result, card and support IDs, names, levels and raw variant fields. Preserve missing optional values explicitly and document field provenance.
4. Separate structural checks from catalogue coverage. Count malformed rows by reason and unfamiliar IDs or variants separately. Keep the existing training dataset usable via a compatible projection while retaining all eligible source observations. Identify the source schema and catalogue in run metadata.

**Verify:** Replay a fixture with two catalogue versions, a rename, a removed entry, an unknown card and tower, missing support data and evolution levels 0, 1 and 2. Round-trip raw fields, check counts, simulate an offline refresh and verify that prior snapshots, legacy gzip files and active model indices are unchanged.

**Implementer notes:** In a 20-log follow-up, all 36 rejected decks contained entries missing from the local vocabulary. The old extractor labels every positive evolution level as Evo. Preserve the distinction even when a particular model intentionally merges it.

### 3. Research datasets can be rebuilt from observations

**Outcome:** One collection supports multiple reproducible training datasets. The researcher can account for every row missing from a derived dataset.

**Steps:**
1. Provide an offline preparation command that selects a source and pins catalogue, variant interpretation and output vocabulary. Produce the established gzip JSONL format with provenance, conversion counts and a reproducible mapping. Reuse this conversion for the collection CLI's compatible output.
2. Validate card and tower roles separately, eight distinct base cards and usable tower information for the existing task. Make unsupported variants and unresolved entries visible. Allow reprocessing against a newer catalogue without fetching battles again.
3. Preserve frequency by default. Retain the existing optional composition key of unordered card tokens plus tower in `data/dataset.py` and the training flag in `experiments/training.py`. Apply collection-time `--dedupe` only to the derived output. Preserve original observations for later extension.

**Verify:** Prepare the same source twice with identical choices and compare rows and mapping hashes. Add support for a previously unknown token and recover its row without network access. Test repeated players, identical builds across players, reordered cards, different towers and invalid role combinations. Load the output through training and retrieval on small fixtures.

### 4. Population filters mean the same thing during collection and preparation

**Outcome:** Researchers can collect only a chosen arena or derive the same subset from a broader capture. Saved metadata distinguishes requested criteria from actual coverage.

**Steps:**
1. Share eligibility rules for explicit modes, arenas, trophy ranges, ranked leagues, UTC battle date ranges and maximum battle age. Support multiple selected populations and unrestricted collection within the supported 1v1 collection-deck format. Resolve relative ages once per run and persist absolute bounds.
2. Check observed API fields and document mode aliases, boundary inclusion, missing values and whose trophies are measured. Use the observed deck owner's battle-time attributes. Surface unsupported filters clearly when the API lacks the required data. Never infer historical rank from a current profile or silently broaden a filter.
3. Keep discovery independent of admission. Only qualifying observations count toward the target. Track exclusions by reason, including unavailable fields. Record the actual distributions and date span alongside the filter settings.

**Verify:** Use mixed Ladder and Ranked logs with arena changes, missing league, exact trophy and UTC boundaries, old battles from active players and a combination of filters. Compare live-path and offline selection on the same fixtures. Confirm strict arena output even when discovery crosses arenas and no duplicate rows from overlapping selections.

**Implementer notes:** The 10k run included only 143 Ranked observations and spanned November 1 to December 15. Historical files labelled with a single arena can contain several. Experiment 7 in `docs/research.md` used different evaluation populations. Future comparisons need common held-out populations, matched dates and sample sizes.

### 5. Targeted crawls start and recover without manual seed hunting

**Outcome:** A fresh checkout and a returning user can request a population without knowing an active player tag. Explicit seeds still support controlled experiments.

**Steps:**
1. Provide a small bootstrap source usable on a fresh checkout. Import the optional local `data/raw/arena_seeds.json` when available. It contains 140 historical candidates across 28 arenas and is git-ignored. Treat those labels as hints. Support leaderboard discovery where the available API and requested population make it useful.
2. Maintain a bounded local seed pool from routine crawls. Track recent activity, last fetch success, observed modes, arenas, trophy ranges, sample sizes and yield for the requested population. Age evidence, retry stale candidates periodically and distinguish player inactivity from service outages.
3. Probe promising candidates within a bounded request budget, reuse returned logs and start from multiple suitable players. Prefer relevant opponents as the crawl progresses. Allow limited exploration and reseeding when yield falls. Report exhaustion with concrete diagnostics when no route works.
4. Keep explicit `--seed` overrides predictable, including multiple supplied tags. Record actual starting tags, fallback choices and yield. Expose a diagnostic command for credentials, catalogue freshness and candidate suitability without creating a dataset.

**Verify:** Simulate an empty installation, stale seed labels, an inactive default, a player who changed arenas, a dry branch, global authentication failure and complete exhaustion. Check bounded requests, strict eligibility, no duplicate processing of probes, manual control and reuse of newly discovered candidates on a second run.

### 6. Long collections survive interruptions and extend safely

**Outcome:** Large runs stream to durable storage, can resume after a crash and can later collect fresh observations without losing prior data.

**Steps:**
1. Persist incremental observation batches with consistent checkpoints for committed rows, IDs, pending and in-flight work, visited players, counters, filters, seed choices and source versions. Bound memory growth with disk-backed indexing where needed. Keep partial state distinguishable from published datasets.
2. Resume the same run with its original selection rules, resolved dates and remaining target. Recover incomplete writes and replay unfinished work safely. Detect incompatible state or concurrent writers. Document what may change when live logs rotate.
3. Keep extension distinct from resume. Allow revisiting players for fresh battles while excluding already recorded observations. Preserve earlier run history, detect incompatible selections and support legacy datasets with explicit limits on recoverable fields. Avoid loading the entire existing dataset into memory.
4. Publish gzip exports safely and retain recoverable state through export failure, Ctrl+C and timeout. Report progress, throughput, remaining work and stop reason. Ignore generated local state in Git.

**Verify:** Interrupt a deterministic crawl before and after checkpoint publication, during an in-flight batch and during export. Resume and compare IDs, counters and projections with an uninterrupted single-worker run. Test concurrent replay for uniqueness and exact count, extend with fresh logs, reject incompatible settings and verify the prior export survives simulated write failure. Measure memory on increasing synthetic workloads.

### 7. Saved models keep their own card meanings

**Outcome:** Models trained before a catalogue update still predict and evaluate supported inputs using their original token indices.

**Steps:**
1. Persist the exact ordered token mapping, roles, variant policy and hash with new checkpoints and experiment records. Bind training, encoding, loading, evaluation and prediction to the appropriate mapping across sklearn, Torch and transformer paths. Keep retrieval and model fallback explicit about unsupported inputs.
2. Resolve legacy artifacts by verified historical mapping where possible. Explain how to supply a matching snapshot when only a hash is available. Fail clearly if the mapping cannot be established. Never guess based on dimensions, truncate features to fit or silently assign a new card to an old index.
3. Report unsupported inputs and evaluation coverage. Keep the original label space for old models. Allow newly prepared datasets and new training runs to opt into updated vocabularies independently.

**Verify:** Save small models, insert a token that sorts before existing cards and rename a card in a new catalogue. Reload in a fresh process and compare old token IDs, decoded labels and probabilities within tolerance. Exercise new training, unsupported cards, recoverable legacy hashes, unresolved mappings and same-size reordered vocabularies across supported backends.

**Implementer notes:** Start with `clash_predictor/vocab.py`, `models/base.py`, `models/sklearn.py` and the encoding and prediction imports. The current Torch loader rejects differing hashes while sklearn can slice feature columns. Neither operation reconstructs an older mapping.

### 8. Researchers can audit and repeat a collection

**Outcome:** A single documented workflow goes from a cold start to inspected, reusable data. A researcher can tell which population was sampled, how fresh it is and how much is usable by a given model.

**Steps:**
1. Provide offline inspection for raw, prepared and legacy files. Reconcile recorded and observed counts, duplicate IDs, distinct players and builds, catalogue coverage, rejection reasons, mode, arena, trophy, league and battle-time distributions. Mark unavailable facts in legacy data. Flag inconsistent metadata without rewriting inputs.
2. Document diagnostic, targeted and broad collection, manual seeding, interruption recovery, incremental refresh, inspection and offline preparation examples. Explain seed bias, the limits of historical data and how to construct comparable subsets without recollecting. Keep balancing and model experiments optional and outside collection.
3. Exercise both entry points end to end using a deterministic offline replay. With credentials and API access, run a separate bounded 10k smoke test using automatic seeds and a small strict-arena test. Use fresh output names. Record actual yield, elapsed time, API errors, catalogue changes, exclusions and independent read-back counts. Distinguish any unavailable live checks from passed tests.

**Verify:** From empty local state, replay through collection, interruption, resume, inspection, preparation and prediction. Independently check exact raw targets, unique player-battle IDs, filter compliance, provenance and reconciliation of prepared counts. Verify legacy inspection against deliberately inaccurate metadata. Run the full suite and check the documented commands against CLI help.
