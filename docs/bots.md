# Bots

This page collects what we know about bots and how to detect them, as of 19 December
2026. Method, tables and reproduction are in [bot_study.md](bot_study.md).

## Summary

- About **22% of Trophy Road opponents** come from generated accounts. Ranked
  (Path of Legends) has none in our samples.
- A single profile lookup identifies them: **zero lifetime XP at a King Level
  above 1**. On these accounts this always comes with no star points and no clan.
- Bots play about 200 decks. With 4 cards revealed, a simple lookup recovers 97.7%
  of a bot's hidden cards, against 40.2% of a human's. Trophy Road scores that mix
  the two overstate how well we predict people.
- The official API cannot find a player by name, only by tag.

## Detection

The [ayoships breakdown](https://ayoships.com/breakdowns/clash-royale) uses two
tests. We reproduced both on `ladder_20261217` (Trophy Road, Dec 10–17, about 13,650
median trophies).

**The battle-log test.** A real player's match also appears in that player's own
battle log. A bot's match does not, and a bot's log has 3 or fewer battles. When we
could check, the log owner beat missing-from-log opponents 73.0% of the time. Trophies
were within 5 in 88.4% of those matches, for +14.3 trophies a game. Against opponents
whose log contained the match, the figures were 50.0%, 21.2% and +0.6.

**The profile rule.** The page's rule is 1,000+ battles and no star points. It
agreed with the log test for 88% of 777 owners; the page reported 95%. Our crawls keep
only some modes and dates, so our log sizes are lower bounds, which adds noise.

**Zero XP is the cleanest test.** `totalExpPoints` is lifetime King Tower
experience, and it is the only way to gain King Levels. Of 3,406 Trophy Road
opponent profiles:

| Group | Accounts | No star points | In a clan | Zero `expPoints` |
|---|---|---|---|---|
| Zero total XP, King Level above 1 | 893 | 893 | 0 | 893 |
| Any total XP | 2,503 | 0 | — | — |

- These accounts sit at preset King Levels: 820 at 75, then 54, 42, 38 and 34. Real
  players spread across all levels. All of them had 5,636 or more battles.
- Ten accounts at King Level 1 also report zero total XP. They have star points
  and mostly a clan, so they are not bots. The test must require a King Level above 1.
- The zero-XP group is the same group the profile rule flags, not a correlate of it.

**Clan as a quick signal.** None of the 2,092 accounts in a clan were flagged. In
a random sample of Trophy Road battles, 36% of opponents had no clan, and 62% of
those were bots. A clan visible on the match-start screen therefore means a person.
No clan means about 60/40 a bot.

### How common

One opponent profile per randomly sampled battle:

| Sample | Battles | Zero-XP opponents |
|---|---|---|
| Trophy Road, `ladder_20261217` | 1,484 | 22.4% |
| Trophy Road, `broad_20261216` | 1,483 | 22.0% (324 accounts) |
| Path of Legends, `broad_20261216` | 1,500 | 0.0% (at most about 0.2%, 95% confidence) |

Bot tags recur. Only 5.6% of distinct unfetched opponents were flagged, but one bot
tag was met 14.5 times on average.

In the broad crawl's Trophy Road battles, the missing-from-a-thin-log pattern covered
20.6%. In Path of Legends it covered 1.2%, and in Clan War 3.8%.

### Not every generated account looks like a server bot

About 3% of opponents whose match did appear in their own log were zero-XP. One
opponent of the owner's on 19 December is an example. The account was King Level 75
with zero XP, no star points, no clan and 23,557 battles. Its log had 500 battles
over Dec 11–19, about 60 a day, every one with the same deck, and the owner's match
was in it. This looks like a scripted or farming account with a visible log, not one
of the server bots the log test finds. "Bot" on this page means a generated account.
It says nothing on how its games are played.

On the same day the battle-log endpoint returned 500 battles for that account, 1 for
the owner and 30–40 for others. During the crawls it returned at most a few dozen.
If the endpoint changed, the log test may no longer work. This has not been checked.

## Bot decks

- Bots used 1,694 distinct decks across 59,261 bot-like battles. The top 100 cover
  85.7% and the top 200 cover 95.7%.
- 99.3% of the bot decks in the second half of the week had appeared in the first.
- 1,000 bot battles contain 78 distinct decks, against 857 for 1,000 human battles.
  92.5% of bot battles used a deck that a confirmed human also played.
- One bot tag showed about 5 different decks, so a tag's history says little about
  its next deck.
- Bots play The Log, Hog Rider, Valkyrie, Witch and Firecracker 16–22 points less
  often than people. They play Tornado, Elixir Collector, Battle Healer and Mother
  Witch 6–7 points more often. Most bot decks are classic archetypes.

### Predictability

The pool holds ladder decks from before Dec 16, and the queries are Dec 16 battles.
For each query, k random cards are revealed. Cards are voted by how often they appear
alongside the revealed cards in matching pool decks. Recall is over the 8 − k hidden
cards with 8 − k guesses, the same metric as recall@H.

| Revealed | Bot-like | Human | All ladder |
|---|---|---|---|
| 2 | 71.9 | 31.6 | 41.0 |
| 4 | 97.7 | 40.2 | 47.6 |
| 6 | 99.2 | 47.8 | 47.0 |

The vote is crude and the pool is small (274,601 decks). Even so, the human figure
is close to the project's real results at 4 reveals: the
[baseline](baseline.md) test fold gives 41.6 for the model, 43.9 for retrieval on
matched decks and 43.0 for the hybrid. That fold is half Trophy Road, so bots
inflate it. At a 22% bot share scoring about 97%, the effect would be very roughly
5–6 points. This is an estimate, not a measurement.

## Trophies

The +0.6 trophies a game in in-log matches is significant (t ≈ 32), but it is not an
edge. Both sides of those 27,737 matches are in the data, so the win rate is 50% by
construction. Trophies are created at floors. In 3.8% of matches the loser sat on a
floor (866 at 13,500) and lost nothing, and the API then omits their trophy change.
Each match adds 1.24 ± 0.08 trophies net.

In human-versus-human matches, the side with more trophies won 50.4% ± 0.6. The side
with the higher mean card level won 50.6% ± 0.7, and 51.0% ± 0.8 when the gap was
0.25 or more. The side with more evolutions won 50.1% ± 0.8. Matchmaking keeps these
matches close to a coin flip.

## Implications

- **Evaluation.** Report Trophy Road results with bots and humans separated. Ladder
  versus Ranked comparisons (`game_mode_experiment.md`, `mode_scale`) are partly
  comparisons of bot share. Ranked is effectively bot-free.
- **History studies.** Exclude bot tags from opponent-history and deck-reuse
  studies, or report them separately.
- **Prediction.** A bot-like opponent can be served from a small bot-deck table.
- **Crawling.** Bot tags have tiny logs and add little to a crawl.

## Live lookup

The goal is a tool that rates an opponent at match start.

- **By tag:** fetch `/players/%23TAG`. Zero `totalExpPoints` with `expLevel` above 1
  means a generated account. The battle log adds supporting detail.
- **By name:** the official API has no player search. A visible clan can be
  searched by name, and its member list gives the tag. Bots have no clan, so for them
  we would need a name-to-tag index built from crawled battle logs, which record each
  opponent's name and tag. Whether our stored logs kept names, and how often bot
  names collide, has not been checked.
- **After the match:** the owner's own battle log gives the opponent's exact tag.

Open decisions for the tag tool: whether to report generated accounts and
server-played behaviour separately, whether to give a verdict or a percentage, and
whether to take an optional battle time for the log test. Also: whether to fetch the
log at all until the endpoint is re-checked, the interface (CLI, JSON, the owner's
opponent logger), and caching outside the repo.

## Sources

- [bot_study.md](bot_study.md) and `experiments/bot_study.py`
- `benchmarks/bot_study_ladder_20261217.json`,
  `benchmarks/bot_study_broad_20261216.json` and
  `benchmarks/bot_study_predictability_20261217.json`
- Profile samples with player tags are kept outside the repo.
