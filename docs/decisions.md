# Phase 1 decisions

Short records. Each says what was chosen, what it gives up and what would change it.

## 1. Features are keyed by (team, as_of) (2026-11-10)

Chosen: compute features per team per date, then join two teams per game.
Why: the same code serves tournament rows, regular-season rows and the Phase 4 live endpoint.
Gives up: more compute than one snapshot per season, and more code than tournament-only rows.
Revisit if: the extra regular-season rows do not lower tournament log loss in Phase 2.

## 2. Tournament games may use earlier tournament games (2026-11-10)

Chosen: per-game mode is the default. A game uses everything dated before it. Bracket mode (Selection Sunday for
every NCAA row) exists for Phase 3 simulations.
Why: a prediction made on the morning of a Sweet 16 game really can see round one and two.
Gives up: two modes to test and report.

## 3. Weekly grid, then daily from Selection Sunday (2026-11-10)

Chosen: Sundays until Selection Sunday, every day after.
Gives up: a regular-season Saturday game sees data up to six days old.
Revisit if: Phase 2 shows staleness hurts. `--cadence daily` is one flag away.

## 4. Rating method

Chosen: alternating updates with shrinkage, which converge to ridge regression, with a venue term. No matrix, no scipy.
Chosen: Elo as well as adjusted efficiency. Elo uses every game result, adjusted efficiency uses how points were scored.
Their rank correlation is 0.90 to 0.96 at Selection Sunday, so they overlap. Keep both until Phase 2 shows one adds nothing.
Starting values are untuned and will be tuned in Phase 2.

## 5. Missing data stays missing

Chosen: NaN plus flags, no imputation. Rows are flagged `trainable`, never dropped for missing values.
Why: the right treatment depends on the model. Gradient-boosted models take NaN natively, regularized linear ones need a choice.

## 6. Training rows

Chosen: tournament, conference tournament and regular-season games, all with as-of features. Phase 2 scores on
tournament games only, holds out the evaluation season, and decides by experiment whether the extra rows help.

## 7. File format

Chosen: CSV. Revisit if the files get unwieldy (then add pyarrow and write Parquet).

## 8. Coach history

Chosen: counted within the seasons in the database only (2022 onward). Revisit if earlier seasons are crawled.

# Phase 2 decisions

## 9. Evaluation protocol (2026-11-10)

Chosen: leave-one-season-out as the main protocol, forward chaining as a check, nested leave-one-season-out inside
the training seasons for hyperparameters, training mix and calibration.
Gives up: leave-one-season-out trains on future seasons. Forward chaining shows how much that matters, on fewer games.
Revisit if: the two disagree materially.

## 10. Locked-box season

Chosen: select models with 2026 left out of training and testing, then score 2026 once. The runner refuses a second
run. Baselines are fixed models with nothing to select, so they use all five seasons.
Gives up: one season of selection data.

## 11. Decision rule

Chosen: log loss is primary. Keep a more complex model only if the paired 95% bootstrap interval excludes zero, or
it wins by at least 0.005 log loss in four of five seasons. The 0.005 threshold is a proposal.
Why: with 334 games the standard error of a log-loss difference is about 0.02, so most gains will be inconclusive.

## 12. Symmetry

Chosen: signed features only in linear models, no intercept, no centering; both orderings and swap-averaging for
trees; slope-only Platt calibration. The alphabetical ordering of team A carries no information (team A won 57% of
NCAA rows by chance), so no model may learn from it.

## 13. Overtime

Chosen: total and scores are rescaled to a 40-minute game for training. Margin keeps its real value. Both versions
are reported. Overtime is 4.5% of NCAA games, so the effect is measured, not assumed.

## 14. Dependencies and serving

Chosen: scikit-learn, scipy and joblib for training, in `requirements-train.txt`, so the Render web service
(`requirements.txt`) stays small. A logistic model with ridge scores exports to JSON and predicts with numpy.
Revisit if: boosted trees win, then the service needs scikit-learn.

## 15. Outside benchmarks

Betting lines exist and will be added later. The loader and paired comparison are built and tested on simulated
lines. Real lines are scored when the file arrives.

## 16. Final design and the locked-box result (2026-11-10)

Chosen on 2022 to 2025: boosted trees on the full feature set, monotone in the rating differences, no calibration,
ridge margin and total models for scores (`FINAL boosted full monotone + ridge scores`). It had the lowest selection
log loss (0.5562, a tie with the plain version at 0.5564) and passed the decision rule against the efficiency-gap
baseline (0.5684, ahead in 4 of 4 seasons). It did not clearly beat the logistic model on the same seasons.

Locked box, scored once, trained on 2022 to 2025: 2026 log loss 0.4881 per game, 0.4886 bracket mode, margin error
9.9 points, total error 11.2 points. On the same 67 games the efficiency-gap baseline scored 0.4687, so the final
model was worse than the simple baseline by 0.019 (interval -0.020 to +0.065). It was better than the seed logistic
(0.5140), Elo (0.5097) and a coin flip. Sixty-seven games cannot separate close models, so this does not show the
baseline is better, but it does not confirm that boosting helps either.

Reading: the efficiency-gap logistic, the logistic on all features and the boosted model are within noise of each
other. The decision to serve boosted trees rests on the selection seasons only. Revisit if more seasons or betting
lines change the picture.

Confirmed 2026-11-10: boosted trees stay the default after seeing the locked-box result. The efficiency-gap logistic
remains the simple fallback (it exports to JSON and needs no scikit-learn in the web service).

## 17. Betting lines as a benchmark (2026-11-10)

Source: a table the user copied from BetIQ's custom trend tool for the 2022 to 2026 NCAA tournaments (670 rows, 334
games with both teams in our matrix, no missing values). It is kept locally in `artifacts/lines/` (gitignored) and
is not committed. Whether its spread is the closing line is not confirmed.

Results, win-probability log loss on the 334 tournament games: lines 0.5383 (moneylines, margin removed), spread-only
0.5417 to 0.5413. Our models on shared games: efficiency-gap baseline 0.5482 (lines better by 0.010, interval
-0.005 to +0.024), seed logistic 0.5650 and Elo 0.5801 (both clearly worse than the lines). On 2022 to 2025 the final
design scored 0.5562 against the lines' 0.5585 (inside the noise; those seasons were used to choose the design).
On 2026, the one unbiased comparison, the final model scored 0.4881 against 0.4580 for the lines (lines better by
0.030, interval -0.011 to +0.077).

Reading: our best model and the market are within noise of each other on tournament games. They pick different
winners in 24 of 267 games and their probabilities correlate at 0.96. Lines were used only to benchmark. Using them
as a model input is a separate decision (they do not exist for later rounds before games are set).

# Phase 3 decisions

## 18. Bracket simulation and its backtest (2026-11-10)

Design: the bracket is rebuilt from seeds and regions (all 335 real games of 2022 to 2026 replay with no problems);
win probabilities for every pair of teams come from the Phase 2 model as of Selection Sunday; with independent games
the odds are computed exactly; picks are the exact best-expected-points bracket, the model favorite and seed chalk.
Pool strategy is skipped (no public pick percentages).

Backtest on 2022 to 2025 (each season scored by a model trained on the other three, never on 2026). Every team and
round is an event (did the team reach it), 408 events a season. Mean log loss over the four seasons: coin 0.3284,
seed-only 0.2512, efficiency gap 0.2485, final model 0.2414. The model beat the efficiency gap in all four seasons and
the seeds in two (2024 and 2025); seeds were slightly better in 2022 and 2023.

Team-strength uncertainty (tau): the best value on the grid was 0.3 and it beat tau 0 in 3 of 4 seasons, but by only
0.0002 log loss. Choosing tau on the other seasons and scoring the held-out one (nested) was worse than tau 0 (0.2419
against 0.2414). The rule was tightened to require the nested check as well, a change made after seeing these
numbers, and tau stays 0 (independent games). The grid stops at 0.3 with the best value at the edge, so larger values
were not tested.

Picks, realized points with 10-20-40-80-160-320 scoring: mean over 2022 to 2025 was 740 for best expected points,
797.5 for model favorite and 767.5 for seed chalk, although the model expected 836, 825 and 794. That is a handful of
upsets, so no strategy is shown to be better. Upset flags: games where the model picks the upset were 8 upsets in 19
(42%) against 25 in 102 (25%) unflagged. Games where the model is 15 points above seed history were 3 in 16 (19%), no
better than unflagged, so that rule is not supported.

Locked season 2026 (model trained on 2022 to 2025, scored once): advancement log loss coin 0.3305, seed-only 0.2104,
efficiency gap 0.1835, final model 0.1867 (the model was 0.003 behind the efficiency gap and 0.024 ahead of the
seeds). Realized points: seed chalk 1000, model favorite 1040, best expected points 1060. Both games the model picked
as upsets were upsets, against 6 of 30 unflagged. The model gave the real champion, Michigan, a 14.7% title chance.

Reading: the model's round-by-round odds beat seed-only odds in most seasons, and are about the same as the simple
efficiency-gap model. Five tournaments cannot rank pick strategies or settings finely.

# Phase 4 decisions

## 19. Publish, then serve (2026-11-10)

The model runs offline. A publisher script writes every pair of teams (win probability, projected scores, factor effects)
for a snapshot into new tables, and the web API only reads them. Reasons: the free Render plan spins down after 15
idle minutes and has an ephemeral filesystem, importing scikit-learn alone takes about 1.5 seconds, and the bracket
odds, picks and what-if results need only numpy and take under a millisecond from stored pair probabilities.
Gives up: answers are as fresh as the last publish, and there are no arbitrary inputs (other dates, other venues).

## 20. Tables and roles

A new `predictions` schema, separate from the scraper's tables, with row level security on and no access for the
public Supabase roles. The web service connects as a read-only `api_reader` role that you create yourself, so the
password never passes through the code or the chat. The role needs a read-only row policy on six scraper tables the
existing `/teams` routes read; that is the only change to existing tables. Migrations are tested with
`scripts/check_migration.py` and `scripts/check_store_postgres.py`, which always roll back.

## 21. History and honesty in the responses

Past seasons are published from models that did not train on them (the Phase 3 backtest models; 2026 from the model
trained on 2022 to 2025). The saved live model is also published for 2026 and marked in-sample. The API prefers an
out-of-sample snapshot, and every response says which model, which snapshot date and whether it is in-sample.

## 22. Scope

Neutral court only, new routes under `/v1`, the existing team routes unchanged. Factor effects come from group
ablation (zero a group's differences and see how far the probability moves) with the leftover shown as interaction;
they are descriptions of the model, not causes. CORS allows only local development origins until the frontend
address is known. Hosting stays on the free plan with cold starts accepted.

# Phase 5 decisions

## 23. API additions for the frontend (2026-11-10)

Four additive changes, no existing field or route changes. `GET /v1/teams?season=` lists the teams with predictions for a season (seed and region where
they are in the field), so pickers offer only teams that can be predicted. Bracket picks gain `score_a`, `score_b` and `margin_a`, so a bracket page can
show a projected score for every game. Past seasons keep their played games in `brackets.results`, returned as `results` with the same round and game numbering as
`picks`, so a page can show what happened and replay a tournament through the what-if route. `GET /v1/backtest` serves one report published from the
Phase 2 and 3 result files. Gives up: the report is not live, and a new run needs a new publish. A whole tournament is 67 results (63 games and 4 First Four
games), so the what-if limit is 67; the first limit of 63 was found too low by replaying all five real tournaments, which now end on the real champion.

## 24. The backtest report keeps the scored-once season apart

The report has a `selection` part (2022 to 2025, the seasons used to choose the design) and a `locked` part (2026, scored once afterwards). They are never pooled,
because only the second comparison was not influenced by the choice of design. Paired differences carry their intervals and a flag for whether the interval
excludes zero, and the report's `limits` text is built from the same counts, so the wording changes if a result ever stops being inside the noise. The first-round
upset signal that held up (the model picks the underdog) and the one that did not (above seed history) are reported with their counts side by side.

## 25. Write credentials for scripts

The web service uses the read-only `api_reader` URL as `DATABASE_URL`. Anything that creates or changes tables or rows (`check_migration.py`,
`check_store_postgres.py`, `apply_migration.py`, the publishers) uses `PUBLISH_DATABASE_URL` when it is set, and fails with a permission error when only the
read-only URL is available. Migration 003 must be applied before the code that reads `brackets.results` is deployed.

# Phase 6 decisions

## 26. Tests on every change, and the runtime versions pinned

GitHub Actions runs three jobs on every push to `main` and every pull request: all tests with scikit-learn installed, the API tests with only what Render installs
(so an import of scikit-learn, scipy or matplotlib into `api/` fails before it reaches a deploy), and a regeneration of `docs/api.md` and `docs/examples/` that
fails if the committed copy is stale. The leakage tests (`test_asof`, `test_features`, `test_snapshots`) are part of the first job; one more was added, that adding
games after a date leaves earlier feature rows unchanged. `constraints.txt` holds the package versions the live API was running on 2026-11-10, taken from
Render's build log, and `.python-version` holds its Python (3.14.10). Until then nothing was pinned: Render had resolved numpy 2.5.4 and pandas 3.1.1 while the
tests ran locally on numpy 2.4.4 and pandas 3.0.6. `requirements.txt` includes `constraints.txt`, so Render, CI and a local install resolve the same packages.
Gives up: versions move only when someone edits `constraints.txt`. Render deploys after the checks pass (`autoDeployTrigger: checksPass`); this only applies
to a service that follows `render.yaml`, otherwise the setting is changed in the dashboard.

## 27. `has_bracket` on each season

`GET /v1/seasons` says for each season whether a bracket field is published. A season in progress has predictions for the compare page and no field until
Selection Sunday, and `/v1/bracket/{season}` answers 404 for it (`snapshot_not_found`, because brackets use only the Selection Sunday snapshot). Without the flag, a
client that opens on the newest season would open on an error as soon as the first live snapshot was published. The field is additive and `kind` was already on
each snapshot, so the frontend can also tell a live snapshot from a Selection Sunday one.

## 28. The feature build handles a season in progress

The build took Selection Sunday and the last game date from the tournament games, so a season with none raised `KeyError`, and that is every season until the
field is set. Now such a season has no cutoff and no seeds, its weekly grid ends on its newest game date, and that date is built because no game is after it to ask
for it. This replaces an assumption in the Phase 6 design, that a Monday run would miss Sunday's games: a team_asof row includes games on its as-of date, so the
Sunday row already has them. `through` drops games after a date, for a run that should leave out a day still in progress. Gives up: a snapshot dated on a day whose
games were only partly in the database is not repeatable, so the refresh should use a `through` of the day before the run.

# 2027 readiness decisions

## 29. Data source for 2026-27: the cbb-web-scraper Supabase project, read through `tracker_v2` (2026-12-03, draft)

Chosen: keep the Supabase project `cbb-web-scraper` as the only database, and move the API's raw-table queries onto the scraper's
`tracker_v2` views before the weekly refresh work. No database moves.

What was found (read-only checks on 2026-12-03):
- There is no Render PostgreSQL instance in the Render account. The 2022–2026 data and every published snapshot live in
  `cbb-web-scraper`: `crawl_scope` is `full` for 2022–2026 (recorded 2026-11-03), 365 school seasons per year, 5,962–6,298
  box scores per season, and `predictions.snapshots` holds the Selection Sunday snapshots for 2022–2025 and two for 2026.
  The other Supabase project (created 2026-09-27, now paused) predates the full crawl and is not a source.
- Both `DATABASE_URL` (the `api_reader` role, Render) and `PUBLISH_DATABASE_URL` (the publisher, local) point at this project;
  `predictions` and the scraper's `public` tables share it.
- `tracker_v1` and `tracker_v2` exist and `tracker_readonly` can read both. `api_reader` reads six `public` tables directly
  (migration 002: `schools`, `school_seasons`, `team_seasons`, `team_season_stats`, `game_teams`, `games`); the feature and
  snapshot builds run with the publisher's owner credentials and also read `game_log_rows`, `team_game_stats`,
  `player_game_stats` and `player_season_stats`.

Why `tracker_v2` and not the tables: the scraper treats its tables as private and may change them in any migration; the
views are frozen per version and checked in CI. The 2027 season will be crawled and refreshed while the model runs, so
`season_completeness` and `crawl_scope` (only in the views) are also what a weekly refresh needs to know a week is whole.
Gives up: a one-time port of every query, and database ids (`g.id`, `gt.id`, `player_id`) as join and group keys.
Revisit if: a column the model needs is not in the views (then ask for `tracker_v3`, do not read the table).

### Mapping

| API query (file) | Raw source | `tracker_v2` | Status |
| --- | --- | --- | --- |
| team list, team stats (`data/teams.py`) | `schools`, `school_seasons`, `team_seasons` (`ncaa_seed`, `conference_name`, `wins`, `losses`, `sos`, `off_rtg`, `def_rtg`), `team_season_stats` (`fg`, `fga`, `fg3`, `fta`, `tov`, `trb`; `side`) | `schools` + `seasons` (all present), `season_team_stats` | clean; `display_name` comes from `schools` joined on `school_path` |
| recent form (`data/teams.py`) | `game_teams` self-join on `id <> id`, `games` (`game_status`, `game_date`) | `game_teams` on `game_path`, `side <> side`; `games` | clean, join key changes |
| box games (`features.load_box_games`, `snapshots` box loader) | `games` (`id`, `canonical_box_score_path`, `game_date`, `neutral_site`, `overtimes`, `game_status`), `game_teams` (`id`, `team_source_path`, `team_name`, `final_score`, `side`), `team_game_stats` (14 `STAT_COLS`, via `game_team_id`) | `games`, `game_teams` (`team_path`), `team_game_stats` on (`game_path`, `side`) | clean; `game_id` becomes `game_path` (also the sort tiebreak in `snapshots.py`) |
| game logs (`features.load_game_facts`, `snapshots` tournament/schedule loaders) | `game_log_rows` (`opponent_school_path`, `game_date`, `location`, `game_type`, `overtimes`, `team_score`, `opponent_score`, `game_status`, `canonical_box_score_path`) | `game_log_rows` (`school_path`, `ending_year` inline; `game_path`) | clean; drops two joins. The `EXISTS` box-score check becomes a join to `games` on `game_path` |
| player games (`snapshots`) | `player_game_stats` (`player_id`, `player_name`, `starter`, `minutes`, `pts`, `STAT_COLS`) | `player_game_stats` (`player_path`, `side`) | **key change**: `player_id` (int) is not exposed; use `player_path`, falling back to `name:` as today |
| player seasons (`snapshots.load_player_seasons`) | `player_season_stats` (`player_id`, `player_name`, `games`, `games_started`, `minutes`, `pts`, `trb`, `ast`, `advanced`) | `season_player_stats` (`player_path`) | **key change**, same as above; prior-season join moves from `player_id` to `player_path` |
| team meta (`snapshots.load_team_meta`, `scripts/build_features.py`, `scripts/build_snapshots.py`) | `team_seasons` (`coach_name`, `ncaa_seed`, `ncaa_region`, `conference_name`) | `seasons` | clean |

Nothing the model reads is missing. The work is mechanical except the player key: `player_id` must become `player_path` in
`snapshots.py` (`player_key`, prior-season merge) and the docstring that says ~4% of rows have no id. New in the views and
worth using: `seasons.coverage_status`, `season_completeness.state`, `crawl_scope`, `value_states`.

Ported (2026-12-03): every raw-data query in `data/` and `scripts/` reads `{TRACKER}` views (`data.db.TRACKER =
"tracker_v2"`); `player_id` in the frames now holds `player_path` (1:1 with the old ids: 12,097 players, no null paths).
Checked against the old queries on the same database:
- `/teams` and `/teams/<id>`: every 2022–2026 tournament team returns the same result.
- `build_features.py` (2022–2026, weekly, game mode): same rows, keys and order in `team_asof` (55,450) and `matchups`
  (26,587); every value equal except `returning_bpm_wavg` and its matchup columns, which differ in the last float digit
  (max relative 1.6e-14) because players are now summed in path order. The matrix file's hash therefore changes once,
  which only means fit-cache misses and a new hash on the next model card.
- `load_team_meta` keeps only parsed seasons (`season_completeness.season_parsed`), as the old inner join on
  `team_seasons` did; the views LEFT JOIN it.

Deploy order (each step changes production, so each is run by hand). All three are done:
1. Apply `migrations/004_api_reader_tracker_v2.sql` (gives `api_reader` the `tracker_v2` views). Applied 2026-12-03.
2. Deploy the code; run `scripts/check_readonly_url.py` with the `api_reader` URL and hit `/teams`. Deployed 2026-12-05
   (PR #12, `a0ba987`); `/teams` for 2022–2026 and the team stats pages checked returned the same JSON as before.
3. Apply `migrations/005_api_reader_revoke_public.sql` (takes back migration 002's six table grants). Applied
   2026-12-05; `api_reader` now has `SELECT` only on `predictions` and `tracker_v2`.
The feature and snapshot builds never worked as `api_reader` (it cannot read `game_log_rows`, `team_game_stats` or the
player tables) and run with `PUBLISH_DATABASE_URL`; after step 1 they could run read-only as `api_reader`.

### Scraper state (web-scraper #44, #45, #46)

All three issues are still open, but the work they describe has run: 34,964 crawl jobs, all `parsed`, last update
2026-11-10. Left:
- #44, #45: record the real counts on the issues and close them.
- 2023: nine seasons are `in_progress` with 14 linked box scores that have no crawl job; enqueue or mark them, so every
  2022–2026 season is `complete` or `unavailable`.
- #46: run `npm run reconcile`, archive the report, close.
- 2027: 365 `school_seasons` rows exist but none is parsed. The worker is configured for `TARGET_FINAL_ENDING_YEAR=2026`;
  the in-season refresh (current season, weekly re-crawl of season pages, game logs and new box scores) is the next
  scraper task, and the tracker should only build a week whose seasons are settled.

### Supabase plan

Measured: database 2.5 GB (scraper `public` 2.34 GB, of which `player_game_stats` 1.08 GB; `predictions` 170 MB for six
snapshots, about 28 MB each). That is past the free plan's 500 MB, so the project is on a paid plan; confirm in the dashboard
that it is Pro (8 GB disk included) and that disk autoscaling is on.

Projected by the end of the 2027 tournament:
- 2027 season data: about 470 MB (one fifth of the five-season `public` total).
- Weekly re-crawl revisions: about 730 season and game-log pages a week for ~20 weeks, at roughly 17 KB per stored
  revision, about 250 MB.
- Predictions: weekly snapshots kept only as "Selection Sunday plus latest" add about 60 MB; keeping every weekly and daily
  tournament snapshot (~40) would add about 1.1 GB.

Total: about 3.3 GB with pruning, about 4.4 GB without, both inside Pro's 8 GB. Needed: stay on Pro through April 2027,
prune in-season snapshots as `docs/operations.md` says, and set a usage alert at 6 GB. No plan change and no database
move is needed.
