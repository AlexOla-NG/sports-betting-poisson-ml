# FootyStats authenticated ingestion proof

**Status:** PARTIALLY VERIFIED / BLOCKED
**Date:** 2026-11-10
**Request budget:** 5 of 6 requests used

## Requests and access

- Two `GET /league-list` discovery requests were made because the first
  response was too large for the diagnostic output preview. Both were
  authenticated through query parameters, with redirects and retries disabled.
- The account response exposed an exact `England Premier League` competition
  with season IDs `12325` (2024/2025), `15050` (2025/2026), and `17146`
  (2026/2027). The exact competition name was required because the discovery
  response also contained U18, U23, Northern, Cup, and Summer Series entries.
- A 2024/2025 match request returned HTTP 417 once, then one bounded diagnostic
  call for the same season returned successfully. The successful payload was
  saved.
- The first 2025/2026 match request returned HTTP 417. The proof stopped
  without trying another endpoint or consuming the final request.
- No request for 2026/2027 was made.

The HTTP 417 response had content type `application/json; charset=utf-8`, no
`Location`, and no `Retry-After`. Its response prefix began with
`{"success":false,"pager":...,"metadata":...`; the complete denial body was not
persisted before the stop. This is an access/account limitation, not evidence
that the target fields are unavailable.

## Verified 2024/2025 response

The saved response has envelope keys `data`, `message`, `metadata`, `pager`,
and `success`. It contains 380 records, all with status `complete`, dates from
2024-08-16 through 2025-05-25, no null or duplicate match IDs, and:

- match ID: `id`;
- home/away IDs: `homeID` / `awayID`;
- home/away names: `home_name` / `away_name`;
- kickoff: `date_unix`;
- goals: `homeGoalCount` / `awayGoalCount`;
- xG: `team_a_xg` / `team_b_xg`.

All 380 records have non-null xG values in both fields. The values were
preserved as returned; zero and null remain distinguishable. Semantic
verification of xG and Team A/Home orientation still requires overlap checks
against an approved local reference. This proof does not establish
interchangeability with Understat.

The response pager reports one page and 380 total results. The API
documentation states that `max_per_page` can be raised to 1000; no subsequent
page was requested.

## Artifacts

- Discovery response:
  [league_list.json](/Users/mac/Documents/Projects/SportsBettingPoisson+ML/data/processed/probes/footystats_probe_20261110T065022Z/league_list.json)
- Saved 2024/2025 response:
  [league_matches_2024-2025.json](/Users/mac/Documents/Projects/SportsBettingPoisson+ML/data/processed/probes/footystats_probe_20261110T065042Z/league_matches_2024-2025.json)
- The final empty run directory was not used for evidence.

No canonical data, provider configuration, model, or notebook was changed.
Task 5.3b and upcoming inference remain incomplete.

## Smallest next decision

Approve whether the account plan/endpoint access should be investigated for
2025/2026 and 2026/2027 before implementing full-season FootyStats ingestion.
No further requests should be made without a new request budget.
