# Design Justification Log

This file records every significant design decision, the alternatives
considered, and the reasoning behind the final choice. Update this file
whenever a new feature is added or an existing design changes.

## 2026-12-12 — Bounded StrikerAPI Line-at-Time and Ratings Probe
**Decision:** Extend the existing bounded probe runner with a separate
`--line-ratings` mode. It verifies the saved coverage pages, 33 get_game
responses, fixture, and earlier BTTS quote before loading credentials; then it
allows one `get_line_at_time` and two `get_ratings` calls under a three-attempt,
nine-credit cap. New evidence is written to a unique directory with input and
output hashes.

**Alternatives considered:** Re-fetching the fixture or prior market data,
creating another HTTP client, running a backfill, or assuming that a date query
has a within-day cutoff were rejected.

**Rationale:** The OpenAPI contract documents the line-at-time and ratings
costs as 5 and 2 credits, respectively. A one-day-before / one-day-after
ratings comparison can provide evidence about this specific fixture while
preserving the unresolved general semantics of `date` and `as_of`. The
offline report also records the mismatch between the get_game shot-coverage
contract and the saved payloads without inferring a cause.

## 2026-12-12 — Bounded StrikerAPI Status and Market-Odds Probe
**Decision:** Add a controlled probe using the existing StrikerAPI client and
credit ledger. It verifies the frozen xG-pilot sample, makes no more than one
`get_data_status` call and one BTTS `get_market_odds` call, and persists
sanitized responses, credit headers, field inventory, report, and hashes.

**Alternatives considered:** Re-fetching the saved sample, querying multiple
markets, using `get_odds` in place of `get_market_odds`, retries, redirects,
and extending the probe into backfill were rejected.

**Rationale:** OpenAPI verifies costs of 1 credit for `get_data_status` and
10 for `get_market_odds`, with a required `game_id` and one required market
per market-odds call. The single live market is BTTS; full-match totals and
other market coverage remain untested. The request cap is therefore explicit
and report limitations are not inferred beyond the returned response.

## 2026-12-12 — Offline StrikerAPI `get_game` Capability Inspection
**Decision:** Add a read-only inspector for the 30 saved xG-pilot responses
and three earlier proof responses. It verifies all response hashes against
saved manifests before analysis, records per-response and aggregate field
inventories, and writes odds, player-participation, and capability findings
to a new timestamped output directory. It does not import the API client,
read credentials, or make network requests.

**Alternatives considered:** Re-fetching response data, treating absent fields
as provider-wide proof, deriving undocumented meanings, or modifying source
evidence were rejected.

**Rationale:** The repository contains no saved tools/OpenAPI contract. The
older proof's own manifest does not hash response files, but the later audit
manifest records hashes for all three as inputs. The report therefore labels
observed fields undocumented, distinguishes response capture time from odds
quote time, and keeps post-match participation separate from point-in-time
lineups and absences.

## 2026-12-01 — Bounded StrikerAPI xG Consistency Pilot
**Decision:** Add a replayable pilot runner that freezes a 30-fixture
2025/2026 sample using seed `20261201` and proportional UTC-month
stratification before making any request. The live phase is restricted to
one `get_game` request per sample fixture, with pending ledger reservations,
credit-header capture, and hard limits of 30 attempts and 150 credits.
StrikerAPI team xG is mapped by team ID and compared with saved Understat xG
only after date, controlled team names, venue, and both scores produce one
unambiguous match.

**Alternatives considered:** Full-queue detail backfill, unstratified or
xG-informed sampling, pagination, schedule/events/shot-map endpoints,
automatic retries, redirect following, and combining provider xG values were
rejected.

**Rationale:** This is a bounded consistency check, not a provider switch or
training-data merge. The queue rows remain `NOT EXECUTION-READY` even when
inventory completeness is final because inventory status is not authorization
to run a detail backfill. Model provenance, xG cutoff, and whether historical
values are recomputed remain unresolved and are recorded in the pilot report.

## 2026-12-01 — Reproducible StrikerAPI Pagination Audit
**Decision:** Move inventory normalization, coverage classification,
proof-detail reconciliation, disjoint queue creation, cost estimates, report
generation, and hash manifests into tested audit functions. Offline replay
reads the saved first pages and proof responses only; explicit live mode is
limited to one next `list_games` page per target season.

**Alternatives considered:** Re-running the first pages, retaining manual
post-processing, following response metadata without a documented request
contract, fetching additional pages beyond the approved limit, or running
`get_game` backfill were rejected.

**Rationale:** The official [StrikerAPI list_games documentation](https://strikerapi.com/docs/list-games)
defines `offset` as the page request parameter, directs callers to use
`next_offset`, caps `limit` at 200, and specifies newest-first ordering. The
auditor repeats identical filters, stops after at most three authenticated
next-page calls and six reserved credits, marks incomplete-season queues
provisional, and records hashes so results can be reproduced without mutating
the original evidence.

## 2026-11-24 — StrikerAPI Fixture Coverage Audit
**Decision:** Add an offline-first StrikerAPI coverage audit runner that reuses
saved proof responses, creates run-versioned evidence, and permits fixture
inventory requests only through an explicit live flag.

**Alternatives considered:** Automatic pagination, `get_game` backfill,
shot/event retrieval, provider migration, and model feature generation were
rejected. The audit distinguishes fixture inventory from observed xG and does
not infer full-season xG coverage. Saved inventory responses can be replayed
without network access; each replay writes a new output directory and hashes
the consumed evidence and final artifacts.

**Rationale:** Live inventory responses returned 200 rows per target season
with `next_offset=200`. The 398 historical candidates were a partial-inventory
lower bound, and zero completed fixtures on the first current-season page
meant discovery was incomplete rather than that no catch-up work existed.
Pagination was initially withheld because its request semantics were
unresolved; three first-page calls used only three of six allowed attempts and
six of twelve allowed credits. The current runner follows the documented
`offset`/`next_offset` contract, preserves page filters, and never executes a
detail backfill.

## 2026-11-24 — Bounded StrikerAPI Ingestion Proof
**Decision:** Add an isolated StrikerAPI REST client and probe runner for one
bounded provider evaluation. The implementation separates transport from
normalization, disables retries and redirects, reserves credit costs before
attempts, and saves a run-versioned ledger and raw sanitized evidence.

**Alternatives considered:** Full-season ingestion, provider migration,
automatic pagination, shot/event fallback, and any upcoming forecast or model
fit were rejected. Direct `get_game` team xG was sufficient for the three
sample fixtures, so no shot endpoint was called.

**Rationale:** StrikerAPI public terms permit personal, research, commercial,
model-training, and internal-storage use, but prohibit standalone data
redistribution and scraping outside the API/MCP interface. The proof remains
isolated and does not establish complete seasonal coverage, point-in-time
availability, source equivalence, or model/version provenance.

## 2026-11-10 — Bounded FootyStats Ingestion Proof
**Decision:** Add a small authenticated, read-only FootyStats client and isolate
its proof responses under run-versioned diagnostic directories. The client
disables redirects and retries, preserves response envelopes and pagination
metadata, and never writes canonical fixture or feature tables.

**Alternatives considered:** Automatic pagination, endpoint fallbacks, retries,
provider substitution, and treating missing xG as zero were rejected because
the proof is limited to six requests and must distinguish account access from
field semantics.

**Rationale:** The account response verified the senior England Premier League
season IDs and a complete-looking 2024/2025 page with xG fields, but HTTP 417
blocked the next season request. The result is therefore evidence of partial
endpoint access only, not uniform historical coverage or production readiness.

## 2026-11-07 — Separately Versioned FBref-Only Task 5.3b Fallback
**Decision:** Add `fbref_fallback_v1` as a non-production recent-match evaluation
path using only FBref fixture dates, teams, fixture weeks, and completed goals.
Its ordered 15-feature schema contains rolling points, goals for/against,
home-away differences, rest days, head-to-head rate/count, and fixture week.

**Alternatives considered:** Waiting for Understat xG, mixing FBref and Understat
features, substituting missing xG with zero, or reusing the legacy xG-based
model/artifacts. These were rejected because current-season FBref schedule data
has no xG and source consistency is not established.

**Rationale:** The fallback is explicitly versioned and excludes xG, player
availability, Elo, Poisson/MC columns, and current-match statistics. It freezes
the configured XGBoost parameters at the verified `2026-05-24` cutoff, uses
strict earlier-date history, and evaluates XGBoost-only, safe goal-based MC-only,
and fixed 80/20 candidates on the same newer completed fixtures. It does not
select production weights, generate upcoming forecasts, or alter legacy
artifacts.

## 2026-11-07 — Prompt 2 Pre-Match-Safe Absence Policy

**Decision:** Add the versioned `prediction_v2` configuration with
`absence_policy: disabled_no_verified_prematch_data`. When selected, lambda
preparation ignores legacy appearance-derived absence rows, emits zero applied
absence counts, and keeps adjusted lambdas equal to base lambdas. Monte Carlo
therefore receives the safe base lambdas through the existing adjusted-lambda
interface. Preserve the legacy adjustment path when this policy is absent.

**Alternatives considered:** Reusing historical appearance-based absences for
upcoming fixtures was rejected because those appearances are post-match
evidence. Treating missing xG as zero, changing providers, or adding injury
overrides was outside Prompt 2.

**Rationale:** A single explicit policy selection keeps historical
reconstruction and prospective preparation consistent without changing the
selected ordered feature schema or legacy artifacts. Rolling features and
Poisson ratings now use strict earlier-date history because date-only sources
cannot establish same-day kickoff order.

**Limitation:** The selected context schema still includes `is_xg_missing`,
which is derived from the predicted fixture's own xG availability. This
feature-integrity blocker is reported but intentionally not changed in Prompt 2.

## 2026-11-07 — Prompt 2 New Prediction Feature Schema

**Decision:** Define the new prediction schema
`context_v2_without_xg_availability` by preserving the audited ordered
context schema and excluding only `is_xg_missing`. The resulting schema has 30
features. The excluded column remains diagnostic metadata, and the legacy
31-feature selection remains available for historical artifacts and legacy
analysis.

**Rationale:** A fixture's own xG-availability flag is not pre-match evidence
and can differ solely because the target fixture has post-match or provider
coverage. Excluding it prevents that flag from changing new-pipeline model
inputs without silently changing legacy schemas or persisted outputs.

## 2026-11-04 — Task 5.2 Temporally Evaluated Probability Recalibration

**Decision:** Implement `src/evaluation/recalibration.py`, `notebooks/07_evaluation/02_recalibration.ipynb`, and `tests/evaluation/test_recalibration.py` to evaluate probability recalibration via date-safe expanding temporal splits (initial calibration size 200, block size 50, 7 folds, 360 forward-evaluated fixtures). Compare raw probabilities (`identity`), One-vs-Rest Platt scaling (`sigmoid_ovr`), and One-vs-Rest Isotonic regression (`isotonic_ovr`). Apply a conservative adoption rule requiring pooled Brier improvement ($< -10^{-12}$), log-loss non-deterioration ($\le +10^{-12}$), and majority fold wins ($> 3/7$ folds). Under this rule, **retain `identity`** (raw ensemble probabilities) as the provisionally selected method. Persist artifacts to `recalibration_fold_metrics.parquet`, `recalibration_comparison.parquet`, `recalibration_reliability_data.parquet`, `recalibration_forward_predictions.parquet`, and `recalibrated_probabilities.parquet`.

**Alternatives considered:**
1. Adopting `sigmoid_ovr` based on small margin improvements in individual folds (Folds 1 and 6): Rejected. Across all 360 forward fixtures, `sigmoid_ovr` worsened pooled Brier score ($0.623390$ vs $0.620044$, $\Delta = +0.003346$), worsened log loss ($1.038297$ vs $1.032383$, $\Delta = +0.005914$), and won only 2 of 7 folds ($28.6\%$). Adopting an unproven post-hoc calibrator risks introducing sample variance into downstream betting simulations.
2. Adopting `isotonic_ovr`: Rejected. Isotonic regression suffered severely from limited fitting samples ($200$ to $504$ matches per fold), producing step functions that overfitted calibration sets and degraded forward out-of-fold log loss ($1.148308$ vs $1.032383$, $\Delta = +0.115926$) and Brier ($0.632600$ vs $0.620044$), winning only 1 of 7 folds ($14.3\%$).
3. Evaluating recalibration in-sample or via random cross-validation: Rejected per repository walk-forward rules (CONVENTIONS Rule 4). All calibrators must be trained strictly on prior dates and evaluated out-of-fold on future dates with `max(train_date) < min(eval_date)`.

**Rationale & Key Limitations:**
- **Conditional Evaluation:** The 80/20 XGBoost/Monte Carlo ensemble blend was previously selected across the full 560-fixture OOF set in Task 4.3. The temporal recalibration evaluation conducted here is conditional on that already-selected blend; it is not an untouched end-to-end pipeline evaluation.
- **Comparison Period Reuse:** Calibration method selection uses the 360 forward-evaluation fixtures. Independent confirmation will require subsequent untouched fixtures or a nested temporal evaluation protocol.
- **Empirical Retain Policy:** Post-hoc calibration on small-sample football match prediction folds frequently overfits. Because neither candidate earned adoption under conservative criteria, retaining raw probabilities protects downstream betting and expected-value analysis from calibration-induced noise.

## 2026-11-02 — Task 5.1 Calibration Evaluation Implementation

**Decision:** Implement `src/evaluation/calibration.py`, `notebooks/07_evaluation/01_calibration.ipynb`, and `tests/evaluation/test_calibration.py` to evaluate the calibration of the selected out-of-fold (OOF) ensemble model (`blend_context`, 80% context-XGBoost / 20% Monte Carlo, 560 fixtures). Use strictly proper scoring rules (multiclass Brier score and multi-class log loss) as primary optimization and evaluation metrics, supplemented by 10-bin one-vs-rest reliability diagrams, Expected Calibration Error (ECE), and chronological monthly Brier trend diagnostics. Persist evaluation artifacts to `data/processed/calibration_metrics.parquet`, `data/processed/calibration_summary_per_class.parquet`, `data/processed/reliability_diagram_data.parquet`, and `data/processed/brier_trend_chronological.parquet`.

**Alternatives considered:**
1. Using Expected Calibration Error (ECE) as the primary evaluation metric: Rejected because ECE is not a proper scoring rule, depends heavily on arbitrary bin-width choices, and can be gamed or distorted by sparse bin occupancy (e.g. draws heavily clustered in narrow probability bands). Multiclass Brier score and log loss strictly incentivize honest probability forecasting.
2. Performing probability recalibration inside Task 5.1: Rejected to preserve strict pipeline stage modularity. Task 5.1 serves as the pre-calibration baseline diagnostic; recalibration via Platt scaling and isotonic regression is strictly deferred to Task 5.2.
3. Evaluating in-sample full-fit predictions: Rejected per repository walk-forward rules (CONVENTIONS Rule 4). All calibration metrics are computed exclusively on the 560 strictly out-of-fold chronological predictions.

**Rationale:** The OOF ensemble exhibits strong overall calibration with multiclass Brier score `0.612993`, log loss `1.023682`, classification accuracy `50.71%`, and macro ECE `0.031986`. Per-class one-vs-rest analysis reveals subtle structural tendencies: home win probabilities show ECE `0.0405` (slight underconfidence relative to actual 42.5% frequency), draw probabilities show ECE `0.0251` (tight clustering between 0.15 and 0.35 across 4 non-empty bins), and away win probabilities show ECE `0.0304` (slight overconfidence relative to actual 32.5% frequency). The monthly chronological Brier trend confirms stable performance over time with no temporal degradation.

## 2026-10-10 — OOF MC/XGBoost Ensemble Selection

**Decision:** Evaluate MC-only, full 51-feature XGBoost, context-only
XGBoost, and 0.05-step MC/XGBoost blends on the common 560-fixture OOF
population. Select `blend_context` with XGBoost weight `0.80` and MC weight
`0.20` using lowest multiclass summed Brier score, with log loss as the tie
break.

**Alternatives considered:**
1. Reuse the historical 0.5/0.5 weights: Rejected because the blend must be
  selected empirically rather than fixed arbitrarily.
2. Use in-sample or final-model probabilities: Rejected because Task 4.3
  requires strictly OOF chronological evaluation.
3. Select the full XGBoost candidate: Rejected by the observed OOF results;
  the context-only blend performed better on the common population.

**Rationale:** MC-only scored Brier `0.660588`, full XGBoost scored `0.615997`,
context-only XGBoost scored `0.615730`, and the selected 0.80/0.20 context
blend scored `0.612993` with log loss `1.023682`. The prior 0.5/0.5 defaults
were preserved in this justification history; config now records the selected
weights. No Task 5.1 calibration work is included.

## 2026-10-10 — OOF XGBoost Importance and Ablation Validation

**Decision:** Validate feature contribution with permutation importance and
feature ablations computed only on held-out chronological walk-forward folds.
Positive permutation deltas indicate that shuffling a feature worsened the
held-out metric. Ablations retain the selected XGBoost hyperparameters across
all variants.

**Alternatives considered:**
1. Rely on final-model gain importance: Rejected because shallow trees can
  concentrate gain in a clean split and correlated features can share or
  mask importance.
2. Permute the full-data model or training rows: Rejected because that would
  leak information into the validation evidence and violate the walk-forward
  evaluation policy.
3. Retune each ablation independently: Rejected because it would confound
  feature contribution with hyperparameter changes.

**Rationale:** OOF permutation and fixed-configuration ablations distinguish
model-specific gain ranking from robust predictive contribution. The final
full-data model's gain ranking remains descriptive only; held-out permutation
deltas and ablation metrics are the validation evidence. This extension does
not select ensemble blend weights or mark Task 4.3 complete.

## 2026-10-10 — Task 4.2 XGBoost Model & Walk-Forward Validation Implementation

**Decision:** Implement `src/ml/xgboost_model.py` and `notebooks/06_ml/02_xgboost_model.ipynb` to train a multi-class XGBoost classifier predicting match outcomes (Home Win, Draw, Away Win) using strictly chronological expanding-window walk-forward validation (`initial_train_size = 200`, `step_size = 38` from `config.yaml`). Tune hyperparameters (`max_depth: 2`, `learning_rate: 0.03`, `n_estimators: 80`, `min_child_weight: 6`, `reg_alpha: 1.5`, `reg_lambda: 4.0`, `subsample: 0.8`, `colsample_bytree: 0.7`) to prevent probability overconfidence on small samples, enforce strict float64 simplex normalization, persist model artifact to `models/xgboost_model.json`, and output out-of-fold probability predictions to `data/processed/xgboost_probabilities.parquet`.

**Alternatives considered:**
1. Standard k-fold cross-validation or random splits: Rejected per hard repository constraint (CONVENTIONS Rule 4). Match outcomes have time-series dependencies; random splits leak future tactical and team-form patterns into past predictions.
2. Initial deep-tree configuration (`max_depth: 4`, `n_estimators: 300`): Rejected. Overfitted the small training folds (200–730 rows) with 51 features, producing extreme probabilities ($p < 0.01$) that degraded out-of-fold log-loss to $1.2265$ (worse than the $1.0986$ uniform baseline). Retuning to shallower depth ($2$), fewer estimators ($80$), and stronger $L_1/L_2$ regularization restored calibration and out-of-fold accuracy ($51.79\%$).
3. Imputing missing values prior to XGBoost: Rejected. XGBoost's tree split algorithm learns default split directions for missing values (`missing=np.nan`) optimally during training, preserving signal without introducing synthetic variance or leakage.
4. Feature elimination of collinear signals (`poisson_rating_diff`, `adjusted_lambda_diff`, `mc_prob_home_win`): Rejected. Gain-based importance analysis confirms all three features retain active, complementary split utility; tree-based recursive partitioning captures non-linear synergies between priors, injury adjustments, and simulation probabilities without collinearity degradation.

**Rationale:** Chronological walk-forward validation across 15 expanding folds (560 test fixtures) achieves out-of-fold accuracy of $51.79\%$, log-loss of $1.0291$, and Brier score of $0.6160$, strictly outperforming all benchmarks: Uniform baseline (Acc: $42.50\%$, Log-Loss: $1.0986$, Brier: $0.6667$), Train Marginals baseline (Acc: $42.50\%$, Log-Loss: $1.0789$, Brier: $0.6534$), and Poisson/Monte Carlo simulation (Acc: $47.50\%$, Log-Loss: $1.0984$, Brier: $0.6606$).


## 2026-09-26 — Head-to-Head 32.1% Structural Missingness Verification (Task 4.1)

**Decision:** Formally document that 244 missing rows (32.1%) in `h2h_home_win_rate` are 100% structural and expected, representing first-time dataset meetings and newly promoted teams rather than a join error.

**Alternatives considered:**
1. Imputing missing H2H win rates with 0.5 (equal expectation): Rejected for base feature generation to preserve explicit missing indicators for XGBoost tree splits.
2. Including pre-dataset historical H2H data: Deferred to prevent potential historical data format inconsistencies.

**Rationale:** Empirical breakdown reveals missing H2H rows concentrate 100% on (1) Season 1 opening fixtures (190 matches / 100% of Season 1 first-leg pairs) where no prior in-dataset match exists before the current date, and (2) Season 2 newly-promoted teams (54 matches for Sunderland, Leeds United, and Burnley). The date filtering (`date < current_date`) and team matching are 100% correct.

## 2026-09-26 — Poisson Rating Differential Formula Sign Fix (Task 4.1)

**Decision:** Correct the Poisson rating differential formula in `src/ml/feature_table.py` to `poisson_rating_diff = (home_attack_rating - away_attack_rating) + (away_defense_rating - home_defense_rating)`.

**Alternatives considered:**
1. Replacing `poisson_rating_diff` with `expected_home_goals - expected_away_goals`: Rejected. Pre-injury attack/defense rating differential ($0.835$ correlation with home win probability) represents team skill priors, whereas post-injury `adjusted_lambda_diff` ($0.890$ correlation) incorporates player availability adjustments. Keeping both provides distinct signals for XGBoost.
2. Unchanged formula: Rejected because subtracting $def_A$ (where smaller means stronger defense) reversed defense contribution and collapsed correlation to near zero (-0.048).

**Rationale:** In Poisson GLM conventions, defense ratings are concession multipliers where values $< 1.0$ indicate strong defense and $> 1.0$ indicate weak defense. Reversing the defense term sign ($def_A - def_H$) restores proper directionality and increases correlation with target outcomes to $-0.258$ against `target_encoded` and $+0.835$ against `mc_prob_home_win`.

## 2026-09-26 — Expected Goals (xG) Understat Ingestion & Coverage Fix (Task 4.1)

**Decision:** Update `SoccerDataClient.fetch_all_match_stats` in `src/ingestion/soccerdata_client.py` and `merge_match_stats` in `src/processing/clean_features.py` to ingest shooting statistics (`Sh`, `SoT`) from FBref and match-level `home_xg`/`away_xg` from Understat schedule statistics.

**Alternatives considered:**
1. Imputing missing xG with goal counts or rolling averages: Rejected. Imputing raw data creates artificial noise and conceals data-completeness bugs.
2. FBref `"schedule"` endpoint only: Rejected because FBref `"schedule"` omits xG and shot metrics.

**Rationale:** Integrating Understat schedule statistics populates 760 / 760 ($100\%$) fixture xG values, yielding 748 / 760 ($98.4\%$) non-null coverage for 8-match rolling xG form features (`home_xg_for_form`, `away_xg_for_form`, `xg_diff`) with `.shift(1)` non-leakage.

## 2026-09-26 — Task 4.1 Feature Table Construction Implementation

**Decision:** Implement `src/ml/feature_table.py` and `notebooks/06_ml/01_feature_table.ipynb` to merge all 4 upstream pipeline outputs (`clean_fixtures`, `ratings`, `adjusted_lambdas`, `mc_probabilities`) into a single fixture-level dataset for XGBoost training. Compute point-in-time non-leaking differential features (form, xG, Poisson attack/defense ratings, adjusted lambdas, rest days, head-to-head win rates, and `is_fallback_rating` indicators), persisting the result to `data/processed/feature_table.parquet`.

**Alternatives considered:**
1. Two-row per fixture team-perspective layout: Rejected per repository hard constraint (CONVENTIONS Rule 1). Single-row per fixture with home minus away differential features preserves fixture context and prevents dataset duplication.
2. Inline re-derivation of Poisson and Monte Carlo ratings: Rejected. Upstream tasks (Task 1.3, Task 2.2, Task 3.2) compute point-in-time ratings and probabilities; Task 4.1 merges pre-computed upstream tables without re-estimating Poisson parameters.

**Rationale:** Including both model-based features (Poisson attack/defense ratings, injury-adjusted lambdas, Monte Carlo probabilities) and empirical features (rolling form, xG diff, rest days, H2H statistics) alongside explicit fallback confidence flags (`is_fallback_rating`) enables XGBoost (Task 4.2) to learn systematically where Poisson and simulation layers under- or over-predict match outcomes.

## 2026-09-26 — Cold-Start Uniformity Analysis & Formal Acceptance

**Decision:** Formally accept Season 1 Gameweek 1 cold-start rating uniformity ($\lambda_{\text{home}} = 1.509$, $\lambda_{\text{away}} = 1.207$ across row indices 0–9, representing 10 fixtures / 1.3% of dataset) as a non-impacting structural property of point-in-time expanding window initialization.

**Alternatives considered:**
1. Backfilling Season 0 (2023/24) match data prior to Season 1: Deferred. While pre-populating historical season data would eliminate GW1 baseline uniformity, walk-forward evaluation already excludes early matches.
2. Initializing GW1 with static season-end priors: Rejected because introducing external prior tables without historical walk-forward tracking risks subtle data leakage.

**Rationale:** Verification of `src/config/config.yaml` walk-forward evaluation parameters confirms `initial_train_size = 200` matches. Rows 0–9 (Gameweek 1: 2024-08-16 to 2024-08-19) fall entirely within the initial training window `[0, 199]` (matches 1–200, ending 2025-01-14). Evaluation scoring begins at row index 200. Thus, cold-start GW1 fixtures are consumed exclusively as training observations and are never scored as predictions in Brier score or calibration evaluations. Season 2 Gameweek 1 does not exhibit cold-start uniformity as rolling rating windows carry over continuously across seasons.

## 2026-09-26 — Monte Carlo Simulation Implementation (Task 3.2)

**Decision:** Implement `src/simulation/monte_carlo.py` and `notebooks/05_simulation/02_monte_carlo.ipynb` to sample stochastic Poisson goal trials ($N = 10,000$, `random_seed = 42` from `config.yaml`). Compute simulated 1X2 win/draw/loss probabilities, totals, and BTTS, persisting the result to `data/processed/mc_probabilities.parquet`.

**Alternatives considered:**
1. Direct matrix discretization sampling: Included as an alternative accessor (`simulate_fixture_from_matrix`), but default sampling uses direct independent Poisson vector generation (`rng.poisson`) for higher performance ($>10\times$ faster).
2. Fewer trials ($N = 1,000$): Rejected because $N = 1,000$ exhibits $\approx 1.5\%$ sampling error relative to analytical Poisson scoreline matrix truth, whereas $N = 10,000$ achieves $< 0.4\%$ error margin.

**Rationale:** Monte Carlo simulation provides empirical outcome distributions and verifies scoreline matrix probabilities before feeding stochastic signals into downstream XGBoost and ensemble models (Phase 4).

## 2026-09-26 — Poisson Scoreline Matrix Simulation Implementation (Task 3.1)

**Decision:** Implement `src/simulation/scoreline_matrix.py` and `notebooks/05_simulation/01_scoreline_matrix.ipynb` to construct bivariate independent Poisson scoreline grids bounded by `max_goals = 6` (read from `config.yaml`). Extract derived 1X2 win/draw/loss probabilities, Over/Under 2.5 goal totals, Both Teams To Score (BTTS), and most likely exact scorelines, persisting the result to `data/processed/scoreline_probabilities.parquet`.

**Alternatives considered:**
1. Unlimited matrix grid size ($N \to \infty$): Rejected because a $7 \times 7$ matrix (0 to 6 goals) captures $>99.9\%$ of probability mass for typical football expected goals ($\lambda \approx 1.0 - 3.0$) while keeping computation instant and memory fixed. Grid values are truncated and re-normalized so probabilities sum strictly to 1.0.
2. Bivariate Dixon-Coles dependence parameter ($\tau$ adjustment): Deferred to simulation refinement stage. Basic independent Poisson matrices provide a clean baseline for scoreline grids before adding low-score correlation adjustments ($\tau$).

**Rationale:** Generating full scoreline probability matrices enables single-pass extraction of 1X2 match odds, totals, and props while creating the input structures needed for downstream Monte Carlo simulation (Task 3.2).

## 2026-09-12 — Stabilize Rolling Poisson GLM Ratings

**Decision:** Replace unregularized rolling Poisson GLM fitting with
config-driven L2 ridge regularization (`glm_l2_alpha: 0.05`), validate fitted
ratings and expected goals against finite/minimum thresholds, and mark any
remaining invalid row with `is_fallback_rating` while using the rolling
league-average goals rate as its conservative fallback.

**Alternatives considered:**
1. Widen the rolling window: Rejected because it would reduce responsiveness
  to current team strength while not directly addressing quasi-complete
  separation in small team-dummy windows.
2. Firth penalized likelihood: Rejected because it is not natively available
  for Poisson models in statsmodels and would add a separate estimation
  implementation.
3. Silently clamp zeros downstream in lambda adjustment: Rejected because
  that would conceal the ratings-model failure and contaminate later
  scoreline probabilities.

**Rationale:** Quasi-complete separation caused rolling GLM coefficients to
  diverge; exponentiation and three-decimal rounding then produced zero
  expected goals for 180 of 760 fixtures. Ridge regularization resolved all
  180 rows in the regenerated artifact, so the fallback path was not needed
  for this dataset. The fallback remains explicit for future data and is
  persisted through `is_fallback_rating` for downstream evaluation.

## 2026-09-07 — Correct Multi-Season Ingestion Coverage

**Decision:** Correct the multi-season ingestion path so every season listed in
`config.yaml` is fetched and saved under its own `data/raw/{season}/` directory.

**Alternatives considered:**
1. Keep the first-season-only behavior: Rejected because the notebook hardcoded
  `config["data"]["seasons"][0]`, silently ignoring all subsequent configured
  seasons.
2. Fix only the notebook loop: Rejected because `SoccerDataClient` cached one
  FBref reader instance, so a corrected loop could still silently return
  season-one data for a season-two request.

**Rationale:** The notebook now loops over all configured seasons with
per-season output paths, and the client creates a fresh FBref reader whenever
the requested season changes. This was a data-completeness bug rather than a
modeling decision: it raised no error while limiting the entire downstream
dataset to one season, which could have gone undetected through model
evaluation.

## 2026-09-07 — Injury-Adjusted Expected Goals Layer

**Decision:** Add a one-row-per-fixture lambda adjustment layer combining the
Poisson expected goals with classified player absences. FWD/MID absences reduce
the affected team's scoring lambda; GK/DEF absences weaken that team's defense
and increase the opponent's lambda. Positional weights are interpreted as
impact multipliers above 1.0, so `1.05` means a 5% first-match reduction and
`1.4` means a 40% first-match defensive increase. Subsequent absence matches
apply `injury_decay ** (streak_position - 1)`.

**Alternatives considered:**
1. Persist two rows per fixture, one for each team: Rejected because the
repository requires one persisted row per fixture; home and away lambdas are
stored as separate columns.
2. Apply GK/DEF absences to the absent team's own scoring lambda: Rejected
because those positions affect defensive concession strength and therefore the
opponent's scoring expectation.
3. Apply the `min_absence_matches` empirical override now: Deferred because it
requires enough player-specific historical instances to compare static
subtraction with team-without-player performance.

**Rationale:** The adjustment preserves the existing point-in-time absence
classification while making the directional effect explicit. Understat and
FBref use different fixture IDs, so exact ID matching is attempted first and
unmatched rows are reconciled by normalized date and team; unresolved rows are
reported rather than silently dropped.

## 2026-09-06 — Understat Appearance-Based Absence Sourcing

**Decision:** Replace the placeholder/FBref-assumed player-log source with
Understat player-match appearances through `soccerdata`. Normalize Understat's
`game_id`, `player`, and `minutes` fields to the absence pipeline schema and
join match dates from Understat's schedule. Infer a missing appearance only
when the player was already a key starter before that fixture under the
config-driven rolling five-match, 45% minute-share rule.

**Alternatives considered:**
1. Transfermarkt or another supplemental scraper: Rejected because this
  pipeline must not use a source whose Terms of Service prohibit scraping or
  AI/ML use.
2. Cross-join every historical player with every fixture: Rejected because
  Understat omits non-appearances and that would classify fringe, transferred,
  or rarely-used players as absences.
3. Treat every Understat `Sub` row as a position: Rejected because `Sub` is an
  appearance role, not a playing position. Understat positional labels are
  explicitly translated to FBref-compatible `GK`, `DF`, `DM`, `MF`, `AM`, and
  `FW` labels; missing candidates inherit their last known non-`Sub` label.

**Rationale:** Understat provides permitted, cached match appearance data but
does not emit zero-minute rows. Restricting inferred absences to established
pre-fixture key starters preserves point-in-time behavior and avoids fringe
player false positives while reusing the existing consecutive-missed-games
classification. A known limitation remains: without roster membership data, a
mid-season transfer or season-long absence can still appear as a continuing
absence and requires downstream review.

## 2026-08-21 — Task 2.1 Player Absence Classification Implementation

**Decision:** Implement `src/adjustments/absence_classifier.py` and `notebooks/04_adjustments/01_absence_classification.ipynb` to map FBref player position strings into standard 4-group tags (`GK`, `DEF`, `MID`, `FWD`), compute point-in-time rolling minute shares (`starter_minute_share >= 0.45` in past 5 matches, shifted by `.shift(1)`), and tag missed starter appearances as `injury` ($\ge 2$ consecutive missed games) vs `rotation_suspension` ($1$ missed game).

**Alternatives considered:**
1. Dynamic injury reason web scraping: Rejected for base pipeline because minute logs and consecutive match absences reliably identify player non-availability without fragile scraping.
2. 7-position breakdown vs 4-group tags: Standardized to 4 main groups (`GK`, `DEF`, `MID`, `FWD`) for robust, un-overfitted positional weight adjustments in Task 2.2.
3. Static season-level starter definitions: Rejected because player starter status changes dynamically due to transfers, form, and tactical changes; a rolling 5-match minute share (`.shift(1)`) accurately reflects point-in-time squad role.

**Rationale:** Classifying key starter non-availability dynamically by position group and consecutive duration enables realistic expected goal ($\lambda$) degradation factors in Task 2.2.


---

## 2026-08-21 — Task 1.3 Poisson Attack & Defense Ratings Implementation

**Decision:** Implement `src/ratings/poisson.py` and `notebooks/03_ratings/01_poisson_ratings.ipynb` using a log-linear Poisson GLM (`statsmodels.api.GLM` with Log link) fitted over a per-team rolling match window (`rating_window = 8` from `config.yaml`) with strict `.shift(1)` point-in-time correctness, expanding window cold start (defaulting to 1.0 multiplier), and normalized attack/defense ratings centered around 1.0.

**Alternatives considered:**
1. Dixon-Coles adjusted Poisson model: Deferred to model refinement stage since basic Poisson GLM provides a clean, robust baseline for attack/defense parameter estimation without requiring numerical optimization for low-score tau adjustments.
2. Fixed date window (e.g. 60 days): Rejected in favor of a fixed match-count window per team (`rating_window`) to handle match postponements and irregular scheduling evenly across teams.
3. Static seasonal fit: Rejected because static fits cause severe forward data leakage; point-in-time rolling GLMs ensure match $k$'s outcome never leaks into match $k$'s pre-match rating.

**Rationale:** Poisson GLM with home-field advantage provides separate, interpretable attack and defense multipliers per team. Normalizing parameters to mean 1.0 simplifies downstream expected goal ($\lambda$) calculations ($\lambda_{\text{home}} = \text{league\_avg} \times \text{att}_{\text{home}} \times \text{def}_{\text{away}} \times \sqrt{\text{home\_adv}}$).


---

## 2026-08-21 — Task 1.2 Data Cleaning & Base Features Implementation

**Decision:** Implement data cleaning module `src/processing/clean_features.py` and notebook `notebooks/02_processing/01_clean_features.ipynb` using explicit team-name mapping dictionaries, 1-row-per-fixture layout, point-in-time non-leaking differential features, and explicit missing xG indicator flags (`is_xg_missing`).

**Alternatives considered:**
1. Dynamic fuzzy matching for team names: Rejected because hardcoded dictionary mapping for EPL team names between FBref and ClubElo is 100% deterministic, instant, and eliminates runtime ambiguity.
2. Imputing missing xG with global or team rolling mean during cleaning: Rejected because imputing raw data during base feature cleaning creates potential data leakage if unplayed/postponed fixtures use future statistics. Retaining `NaN` and flagging `is_xg_missing` preserves data integrity for point-in-time downstream rolling models.
3. 2-row-per-fixture layout (one per team): Rejected per repository hard constraint (Rule 1 in CONVENTIONS.md: 1 row per fixture, home/away diff features).

**Rationale:** Standardizing team names guarantees clean joins with ClubElo in later ML stages. Producing home minus away differential features directly aligns with the single-row fixture layout and walk-forward validation requirements.


---

## 2026-08-21 — Auto-Sanitize Numeric Types in Match Stats Ingestion

**Decision:** Add `_sanitize_match_stats` and `fetch_all_match_stats` to `SoccerDataClient` to auto-detect and coerce numeric-looking object columns (e.g. `GF`, `GA`, `xG`, `Sh`) to nullable integer (`Int64`) or float (`Float64`) types.

**Alternatives considered:**
1. Hardcode column list for type coercion: Rejected because FBref returns varied table columns across endpoints and endpoints may change column schema; auto-detection is resilient without maintaining column lists.
2. In-line notebook coercion: Rejected because type cleaning at ingestion prevents downstream Parquet write errors across all execution contexts.
3. Coerce to float64 for all numeric columns: Rejected because integer counts like goals scored (`GF`/`GA`) lose integer semantics when converted to float.

**Rationale:** FBref table columns frequently contain mixed types (integers mixed with empty string placeholders or non-numeric strings for postponed/unplayed matches). PyArrow fails with `ArrowTypeError` when attempting to serialize object columns with mixed types to Parquet. Auto-detecting numeric object columns (where >=80% of non-blank entries are numeric) and casting to `Int64` or `Float64` ensures clean Parquet serialization while preserving nullable `NaN` values.


---

## 2026-08-20 — Defer Player Availability Retrieval

**Decision:** Exclude per-fixture player-minute retrieval from the base ingestion notebook and defer it to the targeted absence-classification stage.

**Alternatives considered:**
1. Retrieve player match pages for every fixture during ingestion: Rejected because it requires hundreds of sequential dynamic-page requests and can take hours.
2. Infer injury, suspension, and rotation reasons directly from minutes: Rejected because minutes show participation, not the reason for non-participation.
3. Remove player availability support entirely: Rejected because Task 2.1 may need targeted player logs for regular starters and high-minute players.

**Rationale:** Fixtures and team match statistics are sufficient for cleaning and Poisson ratings. The later absence stage can first identify regular players from season-level data, then retrieve only relevant match logs and classify results conservatively as availability states. The existing client method remains available for that targeted workflow without slowing base ingestion.

---

## 2026-08-20 — Migrate Ingestion To soccerdata

**Decision:** Replace the custom website scraper with a thin `soccerdata` adapter using FBref for fixtures and match/player statistics, and ClubElo as an additive rating input for later ML features.

**Alternatives considered:**
1. Continue maintaining the previous custom scraper: Rejected because its undocumented routes and anti-bot behavior caused repeated 404 and maintenance issues.
2. Use `statsbombpy`: Rejected because its free historical coverage does not provide the required season-over-season EPL dataset.
3. Use `understatapi`: Deferred because shot-level xG data is not required for the current Poisson, Monte Carlo, and XGBoost stages.
4. Replace Poisson ratings with ClubElo: Rejected because Elo and Poisson ratings represent different signals; Poisson remains the domain-specific primary model and Elo becomes an ML feature.

**Rationale:** `soccerdata` provides maintained FBref and ClubElo readers, caching, standardized Pandas outputs, and rate-limit handling. The wrapper preserves the existing fixture/statistics method names and Parquet handoff while removing website-specific HTTP and HTML parsing from this repository. The FBref league name is configurable because FBref uses league names rather than provider-specific numeric IDs.

---

## 2026-08-20 — Initial Ingestion Pipeline Implementation

**Decision:** Implement the initial ingestion pipeline with separate Parquet tables (fixtures, match_stats, player_minutes), resilient retrieval, single-season initial scope, and notebook-driven orchestration.

**Alternatives considered:**
1. Single denormalized table (all fixtures + stats + minutes flattened): Rejected because it would require duplicating fixture data for each match stat/minute record, increasing storage and making it harder to update any one table independently.
2. Database (SQLite/PostgreSQL) instead of Parquet: Rejected because Parquet is simpler for a single-developer ML pipeline, works well with pandas, and avoids deployment complexity.
3. Linear retry (fixed delay) instead of exponential backoff: Rejected because exponential backoff is the industry standard for API resilience; avoids overwhelming the server if the API is struggling.
4. Multi-season ingestion in one notebook run: Rejected for now; single-season keeps initial implementation simple and allows debugging of one season at a time.
5. Python script (not notebook) for ingestion: Rejected because notebooks allow interactive exploration, easier debugging of data issues, and align with the project's narrative-driven pipeline approach per CONVENTIONS.md.

**Rationale:**
- **Separate tables:** One row per fixture (or match stat row, or player minute row) avoids data duplication and allows independent updates. Fetching is also faster and clearer.
- **Parquet format:** Efficient compression, native pandas support, and self-describing schema. Ideal for iterative ML development.
- **Resilient retrieval:** The data library's caching and request handling reduce transient network failures without custom website-specific logic.
- **Notebook-first:** Aligns with project structure (7-stage pipeline of notebooks); allows downstream stages to load `data/raw/` Parquet as input.
- **Single season:** 2024/2025 season only (for now). Simplifies initial development; multi-season loop can be added later if needed.
- **Error logging + continue:** If a single fixture fails, log and move on rather than halting the entire ingestion. Critical errors (no fixtures at all, auth failure) still fail fast.

---


## 2026-08-15 — League & Season Scope

**Decision:** Start with EPL only, 2 historical seasons.

**Alternatives considered:**
- Multiple leagues from day one — rejected: increases data-cleaning complexity
  (different stat availability per league) before the core pipeline is validated.
- 1 season only — rejected: insufficient backtesting depth for walk-forward
  validation to produce a stable Brier score trend.

**Rationale:** Validate the full pipeline (ingestion → ratings → ML → evaluation)
on a single, data-rich league before scaling. EPL has strong FBref data coverage
(xG, shots, lineups). Architecture will remain league-agnostic (league name as a
parameter) to support future expansion.

---

## 2026-08-15 — Row Structure: One Row Per Fixture

**Decision:** One row per fixture with home/away diff features, not two rows
per fixture (team-perspective).

**Alternatives considered:**
- Two rows per fixture (one per team) — rejected: doubles dataset size without
  adding information, and loses the direct home-vs-away comparison structure
  that diff features encode naturally.

**Rationale:** Diff-based single-row structure is simpler to reason about,
reduces feature count, and matches the structure used in comparable reference
implementations for football outcome prediction.

---

## 2026-08-15 — Rolling Window Lengths: Tunable Hyperparameters

**Decision:** Rolling window lengths for form and xG features are not
hardcoded; they live in `src/config/config.yaml` and are treated as hyperparameters.

**Alternatives considered:**
- Fixed windows (5 for form, 8 for xG) based on literature priors — rejected
  as the final choice, though retained as starting priors.

**Rationale:** Literature converges on a 5-10 match range for both metrics,
with the "right" window varying by dataset and league. Rather than lock in a
single value, expose window length as a config parameter so it can be tuned
empirically via walk-forward validation once real backtest data exists.

**Starting priors (subject to tuning):**
- Points/goals form: 5-6 matches (outcome-based, noisier, needs faster reaction)
- xG for/against: 6-10 matches (lower-variance, shot-quality metric, benefits
  from more data before stabilizing)
- Attack/defense ratings: 8 matches (balance between stability and responsiveness)

---

## 2026-08-15 — Development Environment & Tooling

**Decision:** VS Code as primary editor, with Aider
(`ollama/qwen2.5-coder:7b`) for AI-assisted development. Manual notebook/script
execution for now; no orchestrator (Airflow/Prefect) until recurring job count
justifies it.

**Rationale:** Weekly gameweek cadence does not require scheduling
infrastructure at this stage. Local LLM tooling (Aider + Ollama) keeps
development cost-free and code private, at the tradeoff of smaller model
capacity — mitigated by scoping Aider's context to relevant files per task
rather than the whole repo.

---

## 2026-08-15 — Notebook Testing Standard

**Decision:** All notebooks must have tests via `pytest --nbval-lax`.

**Alternatives considered:**
- Strict `--nbval` (exact output matching) — rejected as the default, since
  notebook outputs (ratings, simulation results) legitimately change as new
  data is ingested.

**Rationale:** Lax mode validates that notebooks execute without error, which
is the meaningful test for exploratory/data pipeline notebooks, without being
brittle to expected output drift. Cells with live API calls or non-deterministic
output should be marked `#NBVAL_SKIP` or `#NBVAL_IGNORE_OUTPUT`.

---

## 2026-08-15 — File Format: Notebooks + src/ Split

**Decision:** Pipeline code is written as Jupyter notebooks (.ipynb) for
orchestration and exploration, with shared logic factored out into thin,
tested modules under `src/` that notebooks import from.

**Alternatives considered:**
- Pure notebooks (all logic inline in .ipynb cells) — rejected: leads to
  duplicated logic across notebooks, harder to unit-test and maintain.
- Pure scripts (.py only) — rejected: loses the narrative, exploratory benefit
  of notebooks for data analysis and visualization.

**Rationale:** Hybrid approach: notebooks focus on orchestration, visualization,
and narrative flow; `src/` modules hold reusable logic (rating calculations,
injury adjustment formulas, Monte Carlo sampling) that can be unit-tested
independently. This keeps notebooks readable while avoiding code duplication.

---

## 2026-08-15 — Persistent AI Context via CONVENTIONS.md

**Decision:** Use Aider's `CONVENTIONS.md` + `.aider.conf.yml` mechanism to
load project conventions automatically into every session, rather than pasting
a master prompt each time.

**Alternatives considered:**
- Paste full context block manually every session — rejected: error-prone,
  easy to forget, wastes tokens.
- Rely on model memory across sessions — rejected: Aider resets every session;
  no persistent memory except via explicitly loaded files.

**Rationale:** Aider natively supports loading a read-only conventions file
every session via `--read` or `.aider.conf.yml`. This encodes all hard
constraints (diff-based rows, no hardcoded windows, no leakage, walk-forward
validation, mandatory tests, documentation obligation) in a single source of
truth that the model can't accidentally edit or ignore.

---

## 2026-08-15 — Centralized Configuration (src/config/config.yaml)

**Decision:** All hyperparameters (rolling windows, injury weights, XGBoost
params, ensemble weights, Monte Carlo trials) live in a single YAML file,
loaded via `src/config/loader.py`.

**Alternatives considered:**
- Hardcode windows/weights inline in notebooks/modules — rejected: makes
  hyperparameter tuning painful (hunt-and-replace across files).
- Python dataclass only — rejected: YAML is easier to sweep programmatically
  in backtests and easier to edit without touching code.

**Rationale:** Single source of truth for all tunable knobs. Enables systematic
hyperparameter sweeps (e.g., testing form_window in [5,6,7,8]) without modifying
code. The loader module provides convenience accessors so notebooks don't
navigate nested dicts everywhere.

---

## 2026-08-15 — Add AGENTS.md and GitHub copilot instructions

**Decision:** Add a top-level `AGENTS.md` and a `.github/copilot-instructions.md`
to provide concise, actionable guidance for AI agents and Copilot within PR
workflows. Also add `scripts/agent_customize_checks.py` to verify these files
are present and referenced by `README.md` and `src/config/JUSTIFICATION.md`.

**Alternatives considered:**
- Only add `AGENTS.md` (rejected: GitHub PR reviewers and CI benefit from a
  small `.github/copilot-instructions.md` optimized for PR checks).
- Embed guidance only in `README.md` (rejected: separation of concerns — a
  dedicated AGENTS.md keeps agent guidance discoverable and small).

**Rationale:** Explicit, minimal agent guidance reduces accidental
violations of project constraints (notebooks-first, no hardcoded windows,
walk-forward validation). The check script provides a lightweight CI hook
maintainers can run to ensure agent docs are present and referenced.

---

## 2026-08-15 — Ingestion: Parquet + Resilient Retrieval

**Decision:** Save raw ingestion outputs as Parquet files and rely on the
data-library cache and request handling for resilient retrieval.

**Alternatives considered:**
- JSON/NDJSON files — rejected: slower I/O for tabular analytics and larger on-disk
  footprint for repeated experimental runs.
- Storing raw responses in a DB (SQLite/Postgres) — rejected for early-stage work
  to avoid ops complexity; revisit when dataset size or concurrency demands it.

**Rationale:** Parquet is columnar, compact, and fast to read with `pandas` and
other analytics tools; it supports schema evolution and avoids repeated parsing
during iterative development. Delegating caching and request handling to the
maintained data library keeps the adapter lightweight and testable.

---

## 2026-08-15 — Added agent customization guidance files and CI check script to validate agent docs. Changes:

- Add `AGENTS.md` and `.github/copilot-instructions.md` for agent guidance
- Add `scripts/agent_customize_checks.py` and GitHub Actions workflow to run checks

**Rationale:** Ensure agent customization files follow repository conventions and are validated by CI before merging.
