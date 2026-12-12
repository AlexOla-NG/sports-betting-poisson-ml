"""Deterministic sampling helpers for the isolated StrikerAPI xG pilot.

Pipeline stage: ingestion diagnostics.
Inputs: the saved completed-fixture queue, without provider xG values.
Outputs: a reproducible calendar-month-stratified fixture sample.
"""
from __future__ import annotations

import math
import random
from itertools import product
from typing import Any, Mapping

import pandas as pd

from src.processing.clean_features import standardize_team_name


PILOT_SAMPLE_SIZE = 30
PILOT_RANDOM_SEED = 20261201
PILOT_SEASON = "2025/2026"
PILOT_TEAM_ALIASES = {"AFC Bournemouth": "Bournemouth"}


class PilotSchemaError(ValueError):
    """Raised when a saved StrikerAPI game response does not match the pilot schema."""


def stratified_month_sample(
    queue: pd.DataFrame,
    sample_size: int = PILOT_SAMPLE_SIZE,
    random_seed: int = PILOT_RANDOM_SEED,
) -> pd.DataFrame:
    """Select completed 2025/2026 fixtures proportionally by UTC kickoff month.

    The function reads only fixture identity, status, teams, goals, and kickoff
    fields; xG columns are neither used nor returned.

    Parameters
    ----------
    queue : pd.DataFrame
        Saved detail queue containing the required fixture identity columns.
    sample_size : int
        Number of fixtures to select.
    random_seed : int
        Seed for deterministic within-month sampling.

    Returns
    -------
    pd.DataFrame
        Selected fixture rows in kickoff/game-ID order with a UTC month column.

    Pipeline stage
    --------------
    Ingestion diagnostics.
    """
    required = {
        "provider_game_id",
        "season_label",
        "normalized_status",
        "kickoff_utc",
        "home_team_id",
        "away_team_id",
        "home_team",
        "away_team",
        "home_goals",
        "away_goals",
    }
    missing = required - set(queue.columns)
    if missing:
        raise ValueError(f"Queue is missing required columns: {sorted(missing)}")
    if sample_size <= 0:
        raise ValueError("sample_size must be positive")

    eligible = queue.loc[
        queue["season_label"].eq(PILOT_SEASON)
        & queue["normalized_status"].eq("final"),
        sorted(required),
    ].copy()
    if eligible["provider_game_id"].isna().any():
        raise ValueError("Eligible fixtures must have provider game IDs")
    eligible["provider_game_id"] = eligible["provider_game_id"].astype(str)
    if eligible["provider_game_id"].duplicated().any():
        raise ValueError("Eligible fixtures must have unique provider game IDs")
    if len(eligible) < sample_size:
        raise ValueError(
            f"Requested {sample_size} fixtures from {len(eligible)} eligible fixtures"
        )

    kickoff = pd.to_datetime(eligible["kickoff_utc"], utc=True, errors="coerce")
    if kickoff.isna().any():
        raise ValueError("Eligible fixtures must have valid kickoff timestamps")
    eligible["kickoff_utc"] = kickoff
    eligible["calendar_month_utc"] = kickoff.dt.month
    counts = eligible["calendar_month_utc"].value_counts().sort_index()
    exact_quotas = counts * (sample_size / len(eligible))
    allocations = exact_quotas.map(math.floor).astype(int)
    remainder = sample_size - int(allocations.sum())
    priority = sorted(
        counts.index,
        key=lambda month: (-(exact_quotas.loc[month] - allocations.loc[month]), month),
    )
    for month in priority[:remainder]:
        allocations.loc[month] += 1

    rng = random.Random(random_seed)
    selected_ids: list[str] = []
    for month in counts.index:
        month_ids = sorted(
            eligible.loc[
                eligible["calendar_month_utc"].eq(month), "provider_game_id"
            ].tolist()
        )
        selected_ids.extend(rng.sample(month_ids, int(allocations.loc[month])))

    selected = eligible.loc[eligible["provider_game_id"].isin(selected_ids)].copy()
    selected = selected.sort_values(["kickoff_utc", "provider_game_id"]).reset_index(drop=True)
    return selected


def extract_striker_team_xg(
    payload: Mapping[str, Any],
    fixture: Mapping[str, Any],
) -> dict[str, Any]:
    """Validate a get_game response and map xG to the sampled team IDs.

    Parameters
    ----------
    payload : Mapping[str, Any]
        Parsed StrikerAPI get_game response envelope.
    fixture : Mapping[str, Any]
        Frozen sample-list row used to identify the requested fixture.

    Returns
    -------
    dict[str, Any]
        Validated match identity and home/away xG values.

    Pipeline stage
    --------------
    Ingestion diagnostics.
    """
    data = payload.get("data")
    game = data.get("game") if isinstance(data, Mapping) else None
    team_stats = data.get("team_stats") if isinstance(data, Mapping) else None
    if not isinstance(game, Mapping) or not isinstance(team_stats, list):
        raise PilotSchemaError("get_game data.game or data.team_stats schema changed")

    requested_id = str(fixture["provider_game_id"])
    if str(game.get("game_id")) != requested_id:
        raise PilotSchemaError("get_game returned a different provider game ID")
    if str(game.get("status", "")).lower() != "final":
        raise PilotSchemaError("get_game fixture is not final")

    home = game.get("home")
    away = game.get("away")
    if not isinstance(home, Mapping) or not isinstance(away, Mapping):
        raise PilotSchemaError("get_game home/away schema changed")
    home_id = str(fixture["home_team_id"])
    away_id = str(fixture["away_team_id"])
    if str(home.get("team_id")) != home_id or str(away.get("team_id")) != away_id:
        raise PilotSchemaError("get_game team IDs do not match the frozen inventory")

    expected_date = pd.to_datetime(fixture["kickoff_utc"], utc=True, errors="coerce")
    actual_date = pd.to_datetime(game.get("starts_at"), utc=True, errors="coerce")
    if pd.isna(expected_date) or pd.isna(actual_date) or expected_date.date() != actual_date.date():
        raise PilotSchemaError("get_game date does not match the frozen inventory")

    home_goals = _as_nonnegative_number(home.get("score"))
    away_goals = _as_nonnegative_number(away.get("score"))
    if home_goals is None or away_goals is None:
        raise PilotSchemaError("get_game scores are missing or invalid")
    if (
        home_goals != _as_nonnegative_number(fixture["home_goals"])
        or away_goals != _as_nonnegative_number(fixture["away_goals"])
    ):
        raise PilotSchemaError("get_game score orientation differs from the frozen inventory")

    expected_ids = {home_id, away_id}
    stats_by_id: dict[str, Mapping[str, Any]] = {}
    for row in team_stats:
        if not isinstance(row, Mapping) or row.get("team_id") is None:
            raise PilotSchemaError("get_game team_stats rows lack team_id")
        team_id = str(row["team_id"])
        if team_id in stats_by_id:
            raise PilotSchemaError("get_game returned duplicate team_stats team IDs")
        stats_by_id[team_id] = row
    if set(stats_by_id) != expected_ids:
        raise PilotSchemaError("get_game team_stats IDs do not match the fixture")
    home_xg = _as_nonnegative_number(stats_by_id[home_id].get("xg"))
    away_xg = _as_nonnegative_number(stats_by_id[away_id].get("xg"))
    if home_xg is None or away_xg is None:
        raise PilotSchemaError("get_game paired team xG is missing or invalid")

    return {
        "provider_game_id": requested_id,
        "kickoff_utc": expected_date.isoformat(),
        "home_team_id": home_id,
        "away_team_id": away_id,
        "home_team": str(fixture["home_team"]),
        "away_team": str(fixture["away_team"]),
        "home_goals": home_goals,
        "away_goals": away_goals,
        "striker_home_xg": home_xg,
        "striker_away_xg": away_xg,
    }


def match_local_understat_xg(
    striker_matches: pd.DataFrame,
    local_match_stats: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Join StrikerAPI xG to local Understat xG by date, teams, venue, and score.

    Parameters
    ----------
    striker_matches : pd.DataFrame
        Validated direct-xG rows from the frozen StrikerAPI sample.
    local_match_stats : pd.DataFrame
        Saved team-perspective Understat match statistics for the same season.

    Returns
    -------
    tuple[pd.DataFrame, pd.DataFrame]
        Unambiguous matched fixtures and rejected fixtures with reasons.

    Pipeline stage
    --------------
    Ingestion diagnostics.
    """
    required_sample = {
        "provider_game_id", "kickoff_utc", "home_team", "away_team",
        "home_goals", "away_goals", "striker_home_xg", "striker_away_xg",
    }
    required_local = {"date", "team", "opponent", "venue", "GF", "GA", "fixture_id", "xG"}
    if missing := required_sample - set(striker_matches.columns):
        raise ValueError(f"Striker sample is missing columns: {sorted(missing)}")
    if missing := required_local - set(local_match_stats.columns):
        raise ValueError(f"Local Understat stats are missing columns: {sorted(missing)}")

    local = local_match_stats.copy()
    dates = pd.to_datetime(local["date"], errors="coerce", utc=True)
    local["_date"] = dates.dt.date
    local["_team"] = local["team"].map(_normalize_pilot_team)
    local["_opponent"] = local["opponent"].map(_normalize_pilot_team)
    local["_venue"] = local["venue"].astype("string").str.lower()

    matched_rows: list[dict[str, Any]] = []
    rejected_rows: list[dict[str, Any]] = []
    for _, fixture in striker_matches.iterrows():
        expected_date = pd.to_datetime(fixture["kickoff_utc"], utc=True, errors="coerce")
        if pd.isna(expected_date):
            rejected_rows.append(_rejection(fixture, "invalid_striker_date"))
            continue
        home_name = _normalize_pilot_team(fixture["home_team"])
        away_name = _normalize_pilot_team(fixture["away_team"])
        same_day = local.loc[local["_date"].eq(expected_date.date())]
        home_candidates = same_day.loc[
            same_day["_venue"].isin(("home", "h"))
            & same_day["_team"].eq(home_name)
            & same_day["_opponent"].eq(away_name)
            & _score_equals(same_day["GF"], fixture["home_goals"])
            & _score_equals(same_day["GA"], fixture["away_goals"])
        ]
        away_candidates = same_day.loc[
            same_day["_venue"].isin(("away", "a"))
            & same_day["_team"].eq(away_name)
            & same_day["_opponent"].eq(home_name)
            & _score_equals(same_day["GF"], fixture["away_goals"])
            & _score_equals(same_day["GA"], fixture["home_goals"])
        ]
        pairs = [
            (home_row, away_row)
            for (_, home_row), (_, away_row) in product(
                home_candidates.iterrows(), away_candidates.iterrows()
            )
            if (
                pd.notna(home_row["fixture_id"])
                and pd.notna(away_row["fixture_id"])
                and str(home_row["fixture_id"]) == str(away_row["fixture_id"])
            )
        ]
        if len(pairs) != 1:
            reason = "ambiguous_understat_match" if len(pairs) > 1 else "no_unique_date_team_score_match"
            rejected_rows.append(_rejection(fixture, reason))
            continue
        home_row, away_row = pairs[0]
        local_home_xg = _as_nonnegative_number(home_row["xG"])
        local_away_xg = _as_nonnegative_number(away_row["xG"])
        if local_home_xg is None or local_away_xg is None:
            rejected_rows.append(_rejection(fixture, "invalid_local_paired_xg"))
            continue
        matched_rows.append({
            "provider_game_id": str(fixture["provider_game_id"]),
            "kickoff_utc": fixture["kickoff_utc"],
            "home_team": fixture["home_team"],
            "away_team": fixture["away_team"],
            "home_goals": fixture["home_goals"],
            "away_goals": fixture["away_goals"],
            "striker_home_xg": float(fixture["striker_home_xg"]),
            "striker_away_xg": float(fixture["striker_away_xg"]),
            "understat_fixture_id": str(home_row["fixture_id"]),
            "understat_home_xg": local_home_xg,
            "understat_away_xg": local_away_xg,
        })
    matched_columns = [
        "provider_game_id", "kickoff_utc", "home_team", "away_team",
        "home_goals", "away_goals", "striker_home_xg", "striker_away_xg",
        "understat_fixture_id", "understat_home_xg", "understat_away_xg",
    ]
    return (
        pd.DataFrame(matched_rows, columns=matched_columns),
        pd.DataFrame(rejected_rows, columns=["provider_game_id", "reason"]),
    )


def summarize_xg_differences(matches: pd.DataFrame) -> dict[str, dict[str, float | int | None]]:
    """Summarize StrikerAPI-minus-Understat xG errors and correlations.

    Parameters
    ----------
    matches : pd.DataFrame
        Unambiguous paired StrikerAPI and local Understat fixture xG values.

    Returns
    -------
    dict[str, dict[str, float | int | None]]
        Home and away sample size, signed bias, MAE, Pearson, and Spearman.

    Pipeline stage
    --------------
    Ingestion diagnostics.
    """
    metrics: dict[str, dict[str, float | int | None]] = {}
    for side in ("home", "away"):
        striker_column = f"striker_{side}_xg"
        understat_column = f"understat_{side}_xg"
        missing = {striker_column, understat_column} - set(matches.columns)
        if missing:
            raise ValueError(f"Matched sample is missing columns: {sorted(missing)}")
        pair = matches[[striker_column, understat_column]].apply(
            pd.to_numeric, errors="coerce"
        ).dropna()
        difference = pair[striker_column] - pair[understat_column]
        pearson = pair[striker_column].corr(pair[understat_column], method="pearson")
        spearman = pair[striker_column].corr(pair[understat_column], method="spearman")
        metrics[side] = {
            "n": int(len(pair)),
            "mean_signed_difference": float(difference.mean()) if len(pair) else None,
            "mae": float(difference.abs().mean()) if len(pair) else None,
            "pearson": float(pearson) if pd.notna(pearson) else None,
            "spearman": float(spearman) if pd.notna(spearman) else None,
        }
    return metrics


def _normalize_pilot_team(value: object) -> str | None:
    """Apply controlled team aliases.

    Parameters
    ----------
    value : object
        Raw StrikerAPI or Understat team name.

    Returns
    -------
    str | None
        Canonicalized name, or None for missing input.

    Pipeline stage
    --------------
    Ingestion diagnostics.
    """
    if value is None or pd.isna(value):
        return None
    name = str(value).strip()
    name = PILOT_TEAM_ALIASES.get(name, name)
    normalized = standardize_team_name(name)
    return normalized.strip() if normalized is not None else None


def _as_nonnegative_number(value: object) -> float | None:
    """Convert a finite non-negative value while preserving zero.

    Parameters
    ----------
    value : object
        Value to validate and convert.

    Returns
    -------
    float | None
        Numeric value, or None if missing, negative, or non-finite.

    Pipeline stage
    --------------
    Ingestion diagnostics.
    """
    if isinstance(value, bool):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) and number >= 0 else None


def _score_equals(values: pd.Series, expected: object) -> pd.Series:
    """Compare local goals with the provider score.

    Parameters
    ----------
    values : pd.Series
        Local team-perspective goals.
    expected : object
        Score from the StrikerAPI fixture inventory.

    Returns
    -------
    pd.Series
        Boolean comparison mask with missing or invalid values rejected.

    Pipeline stage
    --------------
    Ingestion diagnostics.
    """
    target = _as_nonnegative_number(expected)
    numeric = pd.to_numeric(values, errors="coerce")
    return numeric.eq(target) if target is not None else pd.Series(False, index=values.index)


def _rejection(fixture: pd.Series, reason: str) -> dict[str, str]:
    """Create one rejected-fixture audit row.

    Parameters
    ----------
    fixture : pd.Series
        The StrikerAPI sample fixture that failed matching.
    reason : str
        Controlled rejection reason.

    Returns
    -------
    dict[str, str]
        Provider game ID and rejection reason.

    Pipeline stage
    --------------
    Ingestion diagnostics.
    """
    return {
        "provider_game_id": str(fixture.get("provider_game_id", "")),
        "reason": reason,
    }
