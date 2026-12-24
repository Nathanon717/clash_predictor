# Trophy Road bots in our crawls

An external analysis (ayoships.com/breakdowns/clash-royale, December 2026) claims
Supercell fills Trophy Road with bots. It labelled an opponent a bot with
**1,000 or more battles and no star points**. It checked that rule against the
opponent's own battle log: a match against a real person also appears in that
person's log, and a match against a bot does not. The two agreed 95% of the time.
We reproduced both checks on our crawls with `experiments/bot_study.py`. The published samples used December crawls.

## Method

Each observation is the opponent's deck from a fetched log. When the crawl also
fetched that opponent's log, the battle is either there (`in_log`) or missing
(`not_in_log`). `log_size` counts the battles the crawl kept from the opponent's
log. It is a lower bound on the log's length, since crawls filter modes and dates.
Profiles were fetched on Dec 19 for 3,452 owners from `ladder_20261217`: a random
1,500 ladder battles, plus up to 400 owners per stratum.

## Results

Trophy Road, `ladder_20261217`, 600k battles, median about 13,650 trophies. Figures
are from the log owner's side:

| Opponent stratum | Battles | Log owner wins | Trophies within 5 | Trophies per battle | Profile rule says bot |
|---|---|---|---|---|---|
| In their log | 55,474 | 50.0% | 21.2% | +0.6 | 3.0% |
| Missing, log ≤ 3 | 59,261 | 73.0% | 88.4% | +14.3 | 78.5% |
| Missing, log 4–10 | 11,846 | 69.3% | 83.8% | +12.7 | 62.0% |
| Missing, log > 10 | 13,331 | 58.3% | 26.8% | +6.3 | 3.2% |
| Random ladder battle, rule bot | 332 | 78.6% | 93.7% | +18.2 | — |
| Random ladder battle, rule human | 1,152 | 47.7% | 18.7% | −0.7 | — |

The page reported 72% wins against bots and 54% against people, trophies within 5
in 86% of bot matches and 18% of human ones, and about +15 trophies per bot match
against +3. Our numbers line up closely.

The +0.6 for in-log matches is not an edge for either side. Both sides of each
of these 27,737 matches are in the data, so the win rate is 50% by construction.
Trophies are not zero-sum: in 3.8% of matches the loser sat on a trophy floor
(866 at 13,500) and lost nothing, and the API then omits their trophy change.
Each match adds 1.24 ± 0.08 trophies net, which is 0.62 per player-game. In the
same matches, the side with more trophies won 50.4% ± 0.6. The side with higher
mean card level won 50.6% ± 0.7, and 51.0% ± 0.8 when the gap was at least 0.25.
The side with more evolutions won 50.1% ± 0.8.

- **Share:** 22.4% (1,484 sampled battles) of our Trophy Road deck observations come
  from accounts the profile rule flags. Bot tags recur, so only 5.6% of distinct
  unfetched owners are flagged. On average, one bot tag was faced 14.5 times with
  5 different decks.
- **Agreement:** the log check (in log vs missing with a log of 3 or fewer) agrees
  with the profile rule 88% of the time (777 owners). The page reported 95%. Our
  log sizes are lower bounds, which adds noise.
- **Profile markers:** missing star points, zero `totalExpPoints` and no clan
  almost always occur together. Flagged accounts have a median of about 22,700
  battles, against about 7,400 for confirmed humans.
- **Ranked control:** in the broad crawl, the bot-like stratum (missing, log ≤ 3)
  is 20.6% of fetched-owner Trophy Road battles. It is 1.2% of Path of Legends and
  3.8% of Clan War battles.

## Bot decks and prediction

Bot decks come from a small fixed set. Across 59,261 bot-like battles there were
1,694 distinct decks. The top 100 cover 85.7% and the top 200 cover 95.7%. 99.3% of
the bot decks in the later half of the week already appeared in the first half.
Human battles give 857 distinct decks per 1,000; bot battles give 78. Most bot
decks are classic archetypes (log bait, X-Bow 3.0, Hog EQ, PEKKA Bridge Spam).
Bots use The Log, Hog Rider, Valkyrie, Witch and Firecracker 16–22 points less
often than people, and Tornado, Elixir Collector, Battle Healer and Mother Witch
6–7 points more often.

With a pool of ladder decks from before Dec 16, a co-occurrence vote on Dec 16
queries recovers the hidden cards at these rates:

| Revealed | Bot-like | Human (in log) | All ladder |
|---|---|---|---|
| 2 | 71.9 | 31.6 | 41.0 |
| 4 | 97.7 | 40.2 | 47.6 |
| 6 | 99.2 | 47.8 | 47.0 |

This is mean recall over the 8 − k hidden cards with 8 − k guesses, the same metric
as recall@H. A query with no matching pool deck scores zero. The vote is crude and
the pool is small (274,601 ladder decks from one week), but the human figure is close
to the project's real numbers. At four reveals, the [baseline](baseline.md) test fold
gives 41.6 for the model, 43.9 for retrieval where a deck matches and 43.0 for the
routed hybrid. That fold is half Trophy Road, so its bots inflate those figures too.

## Implications

- Trophy Road scores mix two tasks. One is nearly memorising about 200 bot decks.
  The other is the human task, which is much harder. A ladder recall reported
  without separating bots overstates performance against people. Ladder versus
  Ranked comparisons (`game_mode_experiment.md`, `mode_scale`) are partly
  comparisons of bot share.
- Bot tags carry no deck history worth using: one tag shows about 5 decks. History
  and deck-reuse studies should exclude bots or report them separately.
- In a live game, a bot-like opponent can be served from a small dedicated bot-deck
  table. Profile markers (no star points, zero total XP) are available before the
  match ends.

Results: `benchmarks/bot_study_ladder_20261217.json`,
`benchmarks/bot_study_broad_20261216.json`,
`benchmarks/bot_study_predictability_20261217.json`. Profiles and row extracts hold
player tags and stay out of the repo.
