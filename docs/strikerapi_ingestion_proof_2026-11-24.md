# StrikerAPI bounded ingestion proof

**Run:** `strikerapi_probe_20261124T062151Z`
**UTC retrieval:** 2026-11-24 06:21:51–06:21:56
**Status:** PARTIALLY VERIFIED

## Authenticated access

VERIFIED for the account used by this proof. Seven sequential authenticated
attempts returned HTTP 200:

1. `list_games` for 2024: 2 credits.
2. `list_games` for 2025: 2 credits.
3. `list_games` for 2026: 2 credits.
4. `get_game` for the 2024 sample: 5 credits.
5. `get_game` for the 2025 sample: 5 credits.
6. `get_game` for the 2026 sample: 5 credits.
7. `get_schedule` for seven upcoming days: 2 credits.

Conservative ledger usage was 23 credits. Reported `X-Credits-Used` matched the
documented/reserved costs for all seven calls. Remaining balance progressed
from 498 to 496, 494, 492, 487, 482, 477, and 475.

## Sampled completed matches

| Season | Game ID | Fixture | Starts at | Score | Team xG |
|---|---:|---|---|---|---|
| 2024/2025 | 704649 | AFC Bournemouth vs Leicester City | 2025-05-25T15:00:00.000Z | 2–0 | 1.95 / 0.27 |
| 2025/2026 | 740966 | Brighton & Hove Albion vs Manchester United | 2026-05-24T15:00:00.000Z | 0–3 | 1.27 / 1.32 |
| 2026/2027 | 401878755 | Liverpool vs Manchester United | 2026-11-22T16:30:00.000Z | 4–0 | 3.94 / 0.47 |

All three returned `status: final`, `status_detail: FT`, competition
`English Premier League`, separate home/away team IDs, names, scores, and
`team_stats[].xg`. The 2024/2025 and 2025/2026 names/scores matched fixtures on
the same date in existing local raw fixture artifacts after provider naming
differences. The 2026/2027 fixture had no canonical local raw fixture artifact
for a duplicate check.

Direct totals from `team_stats[].xg` were used. Shot-derived totals were not
retrieved, because `get_game` provided verified per-match team xG for all three
matches.

## Latest completed fixture

The latest result returned was Liverpool 4–0 Manchester United on
2026-11-22. This is a sampled recent fixture, not proof of complete current
season freshness or coverage.

## Upcoming fixtures

The `get_schedule` call returned ten fixtures scheduled from
2026-11-27 through 2026-11-29. All had provider season 2026, scheduled status,
team IDs/names, precise `starts_at` values, and null scores. Scores and `xG`
were not inferred.

## xG and model uncertainty

StrikerAPI's public shot-data documentation describes its own location-based
expected-goals model, distinct from Understat or Opta. The public terms state
that ratings, models, probabilities and expected goals are statistical estimates
and not guaranteed accurate or profitable. The response was verified as a
provider model field, but no training cutoff or recomputation guarantee was
found. Source equivalence and historical point-in-time availability remain
unverified.

## Rights

Public terms permit personal projects, research, analysis, model training,
commercial applications, storage, and derived values. They prohibit standalone
redistribution as data/feed/dataset/API and require automated access through
the API/MCP rather than website scraping. Redistributing odds/bulk prices is
also prohibited. The terms do not grant official league status or upstream
third-party rights.

## Artifacts

- [request ledger](../../data/processed/probes/strikerapi_probe_20261124T062151Z/ledger.json)
- [manifest](../../data/processed/probes/strikerapi_probe_20261124T062151Z/manifest.json)
- [sampled matches](../../data/processed/probes/strikerapi_probe_20261124T062151Z/normalized_sample_matches.parquet)
- [upcoming fixtures](../../data/processed/probes/strikerapi_probe_20261124T062151Z/upcoming_fixtures.parquet)
- [raw sanitized response files](../../data/processed/probes/strikerapi_probe_20261124T062151Z)
