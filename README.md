# Sports Betting ML Pipeline

Football match prediction pipeline for EPL, built on Poisson attack/defense
ratings, injury-adjusted expected goals, Monte Carlo simulation, and an
XGBoost ensemble correction layer.

## Scope (current)
- **League:** English Premier League (EPL) only
- **Seasons:** 2 most recent completed seasons (backtesting depth)
- **Data source:** soccerdata (FBref + ClubElo)
- **Future:** Expand to all major European leagues once EPL pipeline is validated

## Repo Structure
```
sports-betting/
├── src/               # Shared importable Python modules (thin, tested)
│   ├── ingestion/
│   ├── processing/
│   ├── ratings/
│   ├── adjustments/
│   ├── simulation/
│   ├── ml/
│   ├── evaluation/
│   ├── prediction/     # Versioned recent-match and inference helpers
│   └── config/         # Configuration loader (reads src/config/config.yaml)
├── notebooks/         # .ipynb notebooks, one per pipeline stage/task
│   ├── 01_ingestion/
│   ├── 02_processing/
│   ├── 03_ratings/
│   ├── 04_adjustments/
│   ├── 05_simulation/
│   ├── 06_ml/
│   ├── 07_evaluation/
│   └── 08_prediction/
├── tests/             # pytest unit tests for src/, mirroring structure
├── config/            # Tunable hyperparameters (YAML)
├── data/              # raw/ and processed/ data, gitignored
├── dashboard/         # Streamlit app (future)
├── README.md          # This file
├── JUSTIFICATION.md   # Design decisions and rationale log
├── CONVENTIONS.md     # Persistent AI context (loaded by Aider)
└── .aider.conf.yml    # Aider config (auto-loads CONVENTIONS.md)
```

## Design Decisions
- **Row structure:** One row per fixture, home/away diff features (not two rows per fixture).
- **Rolling windows:** Treated as tunable hyperparameters via `src/config/config.yaml`, not hardcoded.
  Starting priors: form 5-6 matches, xG 6-10 matches, ratings 8 matches — to be tuned empirically.
- **Validation:** Walk-forward (expanding window), never random train/test split.
- **Model:** Poisson/Monte Carlo baseline + XGBoost correction layer, blended ensemble.
- **Evaluation metric:** Brier score + reliability diagrams (target < 0.20).
- **File format:** Jupyter notebooks (.ipynb) for pipeline stages, with shared logic in `src/` modules.
- **Imports:** Required imports are centralized at the top of Python modules and the first executable notebook cell, grouped as standard library, third-party, then local `src` imports.

## Development Environment
- **Editor:** VS Code
- **AI tooling:** Aider (`aider --model ollama/qwen2.5-coder:7b`) with persistent context via `CONVENTIONS.md`
- **Orchestration:** Manual notebook/script runs (no scheduler yet)
- **Testing:** `pytest` for src/ modules, `pytest --nbval-lax` for notebooks

## Testing
```bash
pytest tests/
pytest --nbval-lax notebooks/
```
Notebooks with non-deterministic or live-API cells should use `#NBVAL_SKIP` markers.

## StrikerAPI Fixture Coverage Audit
The audit runner replays saved `list_games` responses by default, writes a new
timestamped output directory, and records input/output SHA-256 hashes. From the
repository root:

```bash
.venv/bin/python scripts/audit_strikerapi_coverage.py \
  --input-dir data/processed/probes/strikerapi_audit_20261124T063955Z
```

Live mode is separate and requests at most one documented next page for each
target season (three `list_games` attempts, six credits). It never fetches match
details or runs a backfill:

```bash
.venv/bin/python scripts/audit_strikerapi_coverage.py --live \
  --input-dir data/processed/probes/strikerapi_audit_20261124T063955Z
```

Outputs are written under `data/processed/probes/strikerapi_audit_<timestamp>/`;
the report identifies provisional queues, `manifest.json` hashes the final
audit files, and `manifest.sha256` records the manifest digest.

## StrikerAPI xG Consistency Pilot
The offline `prepare` command selects 30 completed 2025/2026 queue fixtures
using seed `20261201`, stratified proportionally by UTC calendar month. It
persists the sample and selection metadata before any network call:

```bash
.venv/bin/python scripts/pilot_strikerapi_xg.py prepare
```

Only run `fetch` when an xG pilot is explicitly authorized. It reads the
persisted sample once, calls `get_game` only, and caps the run at 30 attempts
and 150 reserved credits (5 per call). It does not retry, follow redirects,
call other endpoints, or run the backfill. The report matches each response to
local Understat data by date, controlled team names, venue, and scores; it
rejects ambiguous matches and keeps provider values separate:

```bash
.venv/bin/python scripts/pilot_strikerapi_xg.py fetch \
  --run-dir data/processed/probes/<strikerapi_xg_pilot_run>
```

Each run directory preserves the frozen sample, per-attempt ledger, sanitized
responses, credit headers, matched/rejected fixtures, report, and SHA-256
manifest. Use the `analyze` command to rebuild the report and hashes offline
without making further requests.

## Offline StrikerAPI Response Inspection
Inspect the saved xG-pilot and ingestion-proof `get_game` responses without
network access or credentials:

```bash
.venv/bin/python scripts/inspect_strikerapi_get_game.py
```

The inspector verifies response hashes against saved manifests before reading
payloads, then writes a new timestamped directory under
`data/processed/probes/` with field, odds, availability, and findings reports.

## Bounded StrikerAPI Status and Market-Odds Probe
The probe verifies the frozen 30-fixture sample hash, then selects the lowest
game ID among completed 2025/2026 sample fixtures. It makes at most one
`get_data_status` request and one `get_market_odds` request (`market=btts`),
with pending ledger reservations and a strict 2-attempt / 11-credit cap:

```bash
.venv/bin/python scripts/probe_strikerapi_status_market_odds.py
```

The run saves sanitized responses, per-call credit headers, a ledger, field
inventory, findings, and SHA-256 manifests in a new directory under
`data/processed/probes/`. It does not query other markets or perform a
backfill. Rebuild the report from a saved run without network access:

```bash
.venv/bin/python scripts/probe_strikerapi_status_market_odds.py \
  --rebuild-report data/processed/probes/<strikerapi_status_market_odds_run>
```

The same runner has a separate, explicitly selected line-at-time and ratings
mode. It verifies the saved audit, 33 get_game responses, fixture, and earlier
BTTS quote before loading credentials; then it makes at most one
`get_line_at_time` and two `get_ratings` calls (3 attempts / 9 credits):

```bash
.venv/bin/python scripts/probe_strikerapi_status_market_odds.py --line-ratings
```

It requests a Pinnacle moneyline around 24 hours before kickoff and ratings
for the day before and the day after that saved match. It writes a new probe
directory with verified input hashes, response/header evidence, a persisted
credit ledger, findings, and final output hashes. This is a one-fixture
diagnostic, not a backfill or a general validation of date semantics.

## Configuration
All hyperparameters live in `src/config/config.yaml` — never hardcode window lengths,
weights, or other magic numbers in code. Load via:

```python
from src.config.loader import load_config, get_rating_window, get_form_windows

config = load_config()
rating_window = get_rating_window(config)
points_window, goals_window = get_form_windows(config)
```

## Maintenance Rule
Every new feature or design change must be accompanied by:
1. An update to this README (if scope/structure changes)
2. An update to `JUSTIFICATION.md` (rationale, alternatives considered, sources)
3. A corresponding test (unit test or notebook test)

## Agent Guidance
- Agent and automated tool guidance: see [AGENTS.md](AGENTS.md) for concise, actionable instructions for AI coding agents and automated edits.
- GitHub/Copilot PR guidance: see [.github/copilot-instructions.md](.github/copilot-instructions.md).