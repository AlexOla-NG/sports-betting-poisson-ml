#!/usr/bin/env python3
"""Replay or extend a bounded StrikerAPI fixture-coverage audit."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.ingestion.strikerapi_client import (  # noqa: E402
    StrikerAPIClient,
    StrikerAPIError,
    StrikerAPIHTTPError,
)


TARGET_SEASONS = (
    ("2024/2025", 2024),
    ("2025/2026", 2025),
    ("2026/2027", 2026),
)
LIST_GAMES_COST = 2
GET_GAME_COST = 5
MAX_LIVE_ATTEMPTS = 3
MAX_LIVE_CREDITS = 6
DEFAULT_INVENTORY_DIR = Path("data/processed/probes/strikerapi_audit_20261124T063955Z")
DEFAULT_PROOF_DIR = Path("data/processed/probes/strikerapi_probe_20261124T062151Z")
PAGINATION_DOCS_URL = "https://strikerapi.com/docs/list-games"


def utc_now() -> str:
    """Return an ISO-8601 UTC timestamp."""
    return datetime.now(timezone.utc).isoformat()


def sha256_file(path: Path) -> str:
    """Hash a file exactly as written."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save_json(path: Path, value: Any) -> str:
    """Write stable JSON and return the hash of the written bytes."""
    content = json.dumps(value, indent=2, sort_keys=True, ensure_ascii=False, default=str).encode()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(content)
    return hashlib.sha256(content).hexdigest()


def sanitize_bytes(content: bytes) -> bytes:
    """Redact credential-like values before persisting a response body."""
    text = content.decode("utf-8", errors="replace")
    text = re.sub(
        r"(?i)(x-api-key|api[_-]?key|authorization|token)(\s*[=:]\s*)[^&\s,}\"']+",
        r"\1\2[REDACTED]",
        text,
    )
    return text.encode("utf-8")


def finite_non_negative(value: Any) -> bool:
    """Return True only for numeric, finite, non-negative values."""
    if isinstance(value, bool):
        return False
    try:
        number = float(value)
    except (TypeError, ValueError):
        return False
    return math.isfinite(number) and number >= 0


def unique_run_directory(root: Path) -> Path:
    """Create a new timestamped audit directory without overwriting evidence."""
    base = root / "data" / "processed" / "probes"
    run_id = datetime.now(timezone.utc).strftime("strikerapi_audit_%Y%m%dT%H%M%S%fZ")
    out = base / run_id
    out.mkdir(parents=True, exist_ok=False)
    return out


def normalize_game(
    game: Mapping[str, Any],
    season_label: str,
    artifact: str,
    retrieved_at: str | None,
    page_offset: int,
) -> dict[str, Any]:
    """Normalize one provider game while preserving identity and source metadata."""
    home = game.get("home") if isinstance(game.get("home"), Mapping) else {}
    away = game.get("away") if isinstance(game.get("away"), Mapping) else {}
    raw_status = str(game.get("status") or "")
    status = {
        "final": "final",
        "scheduled": "scheduled",
        "postponed": "postponed",
        "cancelled": "cancelled",
        "canceled": "cancelled",
    }.get(raw_status, "unknown")
    starts_at = game.get("starts_at")
    parsed = pd.to_datetime(starts_at, utc=True, errors="coerce")
    return {
        "season_label": season_label,
        "provider_season": game.get("season"),
        "competition_name": "English Premier League",
        "provider_game_id": str(game["game_id"]) if game.get("game_id") is not None else None,
        "home_team_id": str(home["team_id"]) if home.get("team_id") is not None else None,
        "away_team_id": str(away["team_id"]) if away.get("team_id") is not None else None,
        "home_team": home.get("name"),
        "away_team": away.get("name"),
        "kickoff_utc": starts_at if pd.notna(parsed) else None,
        "raw_status": game.get("status"),
        "normalized_status": status,
        "home_goals": home.get("score"),
        "away_goals": away.get("score"),
        "retrieved_at_utc": retrieved_at,
        "source_artifact": artifact,
        "page_offset": page_offset,
    }


def build_next_page_body(
    first_page_body: Mapping[str, Any],
    next_offset: Any,
) -> dict[str, Any]:
    """Build the documented next request, preserving every first-page filter."""
    if isinstance(next_offset, bool) or not isinstance(next_offset, int) or next_offset < 0:
        raise ValueError("next_offset must be a non-negative integer")
    limit = first_page_body.get("limit", 50)
    if isinstance(limit, bool) or not isinstance(limit, int) or not 1 <= limit <= 200:
        raise ValueError("list_games limit must be between 1 and 200")
    body = dict(first_page_body)
    body["limit"] = limit
    body["offset"] = next_offset
    return body


def _season_label(provider_season: Any) -> str:
    """Map a provider season start year to the configured EPL season label."""
    for label, year in TARGET_SEASONS:
        if str(provider_season) == str(year):
            return label
    raise ValueError(f"Unexpected provider season: {provider_season!r}")


def _resolve_saved_path(value: str, source_dir: Path, root: Path) -> Path:
    """Resolve a saved response path from an index or legacy request ledger."""
    candidate = Path(value)
    if candidate.is_absolute() and candidate.is_file():
        return candidate
    options = [root / candidate, source_dir / candidate, source_dir / candidate.name]
    for option in options:
        if option.is_file():
            return option
    raise FileNotFoundError(f"Saved inventory response not found: {value}")


def load_inventory_pages(source_dir: Path, root: Path) -> list[dict[str, Any]]:
    """Load saved list_games response references without creating a client."""
    index_path = source_dir / "inventory_pages.json"
    pages: list[dict[str, Any]] = []
    if index_path.exists():
        index = json.loads(index_path.read_text(encoding="utf-8"))
        for item in index.get("pages", []):
            body = item.get("request_body")
            if not isinstance(body, Mapping) or "season" not in body:
                raise ValueError(f"Invalid inventory page entry in {index_path}")
            response_path = _resolve_saved_path(
                str(item["response_file"]), source_dir, root
            )
            pages.append({
                "season_label": _season_label(body["season"]),
                "request_body": dict(body),
                "response_path": response_path,
                "retrieved_at_utc": item.get("retrieved_at_utc"),
                "source_description": str(item["response_file"]),
            })
    else:
        ledger_path = source_dir / "ledger.json"
        ledger = json.loads(ledger_path.read_text(encoding="utf-8"))
        for entry in ledger.get("entries", []):
            if entry.get("tool") != "list_games":
                continue
            if entry.get("attempt_status") != "completed" or not entry.get("saved_artifact"):
                continue
            body = entry.get("body")
            if not isinstance(body, Mapping) or "season" not in body:
                raise ValueError(f"Invalid list_games ledger entry in {ledger_path}")
            response_path = _resolve_saved_path(
                str(entry["saved_artifact"]), source_dir, root
            )
            pages.append({
                "season_label": _season_label(body["season"]),
                "request_body": dict(body),
                "response_path": response_path,
                "retrieved_at_utc": entry.get("response_at_utc"),
                "source_description": str(entry["saved_artifact"]),
            })
    if not pages:
        raise ValueError(f"No saved list_games responses found in {source_dir}")
    pages.sort(key=lambda page: (
        next(year for label, year in TARGET_SEASONS if label == page["season_label"]),
        int(page["request_body"].get("offset", 0)),
    ))
    return pages


def read_page_response(page: Mapping[str, Any]) -> tuple[dict[str, Any], list[Mapping[str, Any]]]:
    """Read one saved list_games response and validate its data.games shape."""
    payload = json.loads(Path(page["response_path"]).read_text(encoding="utf-8"))
    data = payload.get("data") if isinstance(payload, Mapping) else None
    if not isinstance(data, Mapping) or not isinstance(data.get("games"), list):
        raise ValueError(f"Invalid list_games response: {page['response_path']}")
    if not all(isinstance(game, Mapping) for game in data["games"]):
        raise ValueError(f"Non-object game record in {page['response_path']}")
    return dict(data), data["games"]


def merge_inventory_pages(
    pages: list[dict[str, Any]],
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, set[str]]:
    """Normalize pages, deduplicate provider IDs, and report conflicting overlaps."""
    normalized_rows: list[dict[str, Any]] = []
    page_rows: list[dict[str, Any]] = []
    seen: dict[str, dict[str, Any]] = {}
    duplicate_rows: list[dict[str, Any]] = []
    conflict_ids: set[str] = set()
    identity_fields = (
        "season_label", "provider_season", "kickoff_utc", "normalized_status",
        "home_team_id", "away_team_id", "home_goals", "away_goals",
    )

    for page in pages:
        data, games = read_page_response(page)
        body = dict(page["request_body"])
        offset = int(body.get("offset", 0))
        artifact = str(page["source_description"])
        page_rows.append({
            "season_label": page["season_label"],
            "request_offset": offset,
            "requested_limit": body.get("limit", 50),
            "request_body": json.dumps(body, sort_keys=True),
            "returned_records": len(games),
            "provider_count": data.get("count"),
            "next_offset": data.get("next_offset"),
            "has_next_offset_field": "next_offset" in data,
            "retrieved_at_utc": page.get("retrieved_at_utc"),
            "source_artifact": artifact,
        })
        for game in games:
            row = normalize_game(
                game,
                str(page["season_label"]),
                artifact,
                page.get("retrieved_at_utc"),
                offset,
            )
            game_id = row["provider_game_id"]
            if game_id is None:
                row["inventory_conflict"] = True
                normalized_rows.append(row)
                duplicate_rows.append({
                    "provider_game_id": None,
                    "first_source": None,
                    "duplicate_source": artifact,
                    "duplicate_kind": "missing_provider_game_id",
                    "conflicting_fields": "provider_game_id",
                })
                continue
            if game_id not in seen:
                seen[game_id] = row
                row["inventory_conflict"] = False
                normalized_rows.append(row)
                continue
            prior = seen[game_id]
            conflicts = [
                field for field in identity_fields
                if prior.get(field) != row.get(field)
            ]
            duplicate_rows.append({
                "provider_game_id": game_id,
                "first_source": prior["source_artifact"],
                "duplicate_source": artifact,
                "duplicate_kind": "conflicting_duplicate" if conflicts else "identical_duplicate",
                "conflicting_fields": ",".join(conflicts),
            })
            if conflicts:
                conflict_ids.add(game_id)
                prior["inventory_conflict"] = True

    inventory = pd.DataFrame(normalized_rows)
    pages_frame = pd.DataFrame(page_rows)
    if not pages_frame.empty:
        pages_frame["next_offset"] = pd.Series(
            [row["next_offset"] for row in page_rows], dtype=object
        )
    duplicates = pd.DataFrame(duplicate_rows, columns=[
        "provider_game_id", "first_source", "duplicate_source",
        "duplicate_kind", "conflicting_fields",
    ])
    return inventory, pages_frame, duplicates, conflict_ids


def load_saved_details(proof_dir: Path) -> list[dict[str, Any]]:
    """Read saved get_game responses for validation and possible reuse."""
    details: list[dict[str, Any]] = []
    for path in sorted(proof_dir.glob("*_get_game_response.json")):
        result: dict[str, Any] = {
            "source_artifact": str(path),
            "provider_game_id": None,
            "validation": "saved_detail_other_validation_failure",
            "validation_reason": "malformed_saved_detail",
            "home_xg": None,
            "away_xg": None,
        }
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
            data = payload["data"]
            game = data["game"]
            result.update({
                "provider_game_id": (
                    str(game["game_id"]) if game.get("game_id") is not None else None
                ),
                "game": game,
                "team_stats": data["team_stats"],
            })
            result["validation"] = "pending"
            result["validation_reason"] = ""
        except (KeyError, TypeError, json.JSONDecodeError):
            pass
        details.append(result)
    return details


def _same_numeric(left: Any, right: Any) -> bool:
    """Compare optional score values numerically without treating missing as zero."""
    if left is None or right is None:
        return left is None and right is None
    try:
        return float(left) == float(right)
    except (TypeError, ValueError):
        return False


def _fixture_day(value: Any) -> str | None:
    """Return the UTC date of a timestamp when it can be parsed."""
    parsed = pd.to_datetime(value, utc=True, errors="coerce")
    return parsed.date().isoformat() if pd.notna(parsed) else None


def validate_saved_details(
    inventory: pd.DataFrame,
    details: list[dict[str, Any]],
    conflict_ids: set[str],
) -> list[dict[str, Any]]:
    """Validate proof details against fixture identity, status, teams, and paired xG."""
    rows_by_id = {
        str(row["provider_game_id"]): row
        for row in inventory.to_dict("records")
        if pd.notna(row.get("provider_game_id"))
    }
    details_by_id: Counter[str] = Counter(
        str(detail["provider_game_id"])
        for detail in details
        if detail.get("provider_game_id") is not None
    )
    for detail in details:
        if detail.get("validation") != "pending":
            continue
        game = detail["game"]
        game_id = str(detail["provider_game_id"])
        if details_by_id[game_id] > 1:
            reason = "duplicate_saved_detail_id"
        elif game_id not in rows_by_id:
            reason = "saved_detail_not_in_inventory"
        elif game_id in conflict_ids:
            reason = "inventory_identity_conflict"
        else:
            fixture = rows_by_id[game_id]
            home = game.get("home") if isinstance(game.get("home"), Mapping) else {}
            away = game.get("away") if isinstance(game.get("away"), Mapping) else {}
            reason = ""
            if str(game.get("season")) != str(fixture.get("provider_season")):
                reason = "season_mismatch"
            elif str(home.get("team_id")) != str(fixture.get("home_team_id")):
                reason = "home_team_id_mismatch"
            elif str(away.get("team_id")) != str(fixture.get("away_team_id")):
                reason = "away_team_id_mismatch"
            elif _fixture_day(game.get("starts_at") or game.get("date")) != _fixture_day(
                fixture.get("kickoff_utc")
            ):
                reason = "fixture_date_mismatch"
            elif game.get("status") != "final" or fixture.get("normalized_status") != "final":
                reason = "status_not_final_or_mismatch"
            elif not _same_numeric(home.get("score"), fixture.get("home_goals")):
                reason = "home_score_mismatch"
            elif not _same_numeric(away.get("score"), fixture.get("away_goals")):
                reason = "away_score_mismatch"
            else:
                stats = detail.get("team_stats")
                if not isinstance(stats, list):
                    reason = "team_stats_missing"
                else:
                    home_stats = [
                        stat for stat in stats
                        if isinstance(stat, Mapping)
                        and str(stat.get("team_id")) == str(fixture.get("home_team_id"))
                    ]
                    away_stats = [
                        stat for stat in stats
                        if isinstance(stat, Mapping)
                        and str(stat.get("team_id")) == str(fixture.get("away_team_id"))
                    ]
                    if len(home_stats) != 1 or len(away_stats) != 1:
                        reason = "paired_team_xg_missing_or_ambiguous"
                    else:
                        home_xg = home_stats[0].get("xg")
                        away_xg = away_stats[0].get("xg")
                        if not finite_non_negative(home_xg) or not finite_non_negative(away_xg):
                            reason = "paired_team_xg_invalid"
                        else:
                            detail["home_xg"] = float(home_xg)
                            detail["away_xg"] = float(away_xg)
        detail["validation"] = (
            "detail_complete" if not reason else "saved_detail_other_validation_failure"
        )
        detail["validation_reason"] = reason
        if reason == "paired_team_xg_invalid":
            detail["validation"] = "saved_detail_missing_or_invalid_xg"
    return details


def classify_inventory(
    inventory: pd.DataFrame,
    details: list[dict[str, Any]],
    conflict_ids: set[str],
) -> pd.DataFrame:
    """Classify completed fixtures as reusable, outstanding, or review-only."""
    frame = inventory.copy()
    detail_map = {
        str(detail["provider_game_id"]): detail
        for detail in details
        if detail.get("provider_game_id") is not None
    }
    classes: list[str] = []
    reasons: list[str] = []
    for row in frame.to_dict("records"):
        game_id = str(row["provider_game_id"]) if pd.notna(row.get("provider_game_id")) else ""
        status = row.get("normalized_status")
        detail = detail_map.get(game_id)
        if game_id in conflict_ids or row.get("inventory_conflict", False):
            classes.append("inventory_conflict")
            reasons.append("conflicting_or_missing_inventory_identity")
        elif status != "final":
            classes.append("not_completed")
            reasons.append("")
        elif detail is None:
            classes.append("detail_not_fetched")
            reasons.append("")
        elif detail["validation"] == "detail_complete":
            classes.append("detail_complete")
            reasons.append("")
        else:
            classes.append(detail["validation"])
            reasons.append(detail["validation_reason"])
    frame["detail_class"] = classes
    frame["detail_validation_reason"] = reasons
    return frame


def _ordered_page_check(pages: list[dict[str, Any]]) -> bool:
    """Check descending kickoff order within and between saved pages."""
    previous_page_oldest: pd.Timestamp | None = None
    for page in pages:
        _, games = read_page_response(page)
        dates = [
            pd.to_datetime(game.get("starts_at"), utc=True, errors="coerce")
            for game in games
        ]
        if any(pd.isna(value) for value in dates):
            return False
        if any(dates[index] < dates[index + 1] for index in range(len(dates) - 1)):
            return False
        if dates:
            newest = dates[0]
            oldest = dates[-1]
            if previous_page_oldest is not None and previous_page_oldest < newest:
                return False
            previous_page_oldest = oldest
    return True


def build_season_coverage(
    pages: list[dict[str, Any]],
    inventory: pd.DataFrame,
    page_summary: pd.DataFrame,
    duplicates: pd.DataFrame,
    conflict_ids: set[str],
    details: list[dict[str, Any]],
) -> pd.DataFrame:
    """Summarize page, identity, status, date, and completeness evidence per season."""
    summaries: list[dict[str, Any]] = []
    for label, provider_season in TARGET_SEASONS:
        season_pages = [
            page for page in pages if page["season_label"] == label
        ]
        season_pages.sort(key=lambda item: int(item["request_body"].get("offset", 0)))
        subset = inventory[inventory["season_label"] == label] if not inventory.empty else inventory
        page_rows = page_summary[page_summary["season_label"] == label] if not page_summary.empty else page_summary
        season_duplicates = duplicates[
            duplicates["provider_game_id"].astype(str).isin(
                set(subset["provider_game_id"].dropna().astype(str))
            )
        ] if not duplicates.empty else duplicates
        team_ids = set(subset["home_team_id"].dropna().astype(str)) | set(
            subset["away_team_id"].dropna().astype(str)
        ) if not subset.empty else set()
        statuses = Counter(subset["normalized_status"].tolist()) if not subset.empty else Counter()
        dates = pd.to_datetime(subset["kickoff_utc"], utc=True, errors="coerce").dropna() if not subset.empty else pd.Series(dtype="datetime64[ns, UTC]")
        completed = subset[subset["normalized_status"] == "final"] if not subset.empty else subset
        scheduled = subset[subset["normalized_status"] == "scheduled"] if not subset.empty else subset
        latest_completed = (
            completed.sort_values("kickoff_utc").iloc[-1]
            if not completed.empty else None
        )
        earliest_upcoming = (
            scheduled.sort_values("kickoff_utc").iloc[0]
            if not scheduled.empty else None
        )
        current_next = (
            page_rows.iloc[-1]["next_offset"]
            if not page_rows.empty else None
        )
        has_next_field = bool(page_rows.iloc[-1]["has_next_offset_field"]) if not page_rows.empty else False
        terminal = has_next_field and pd.isna(current_next)
        has_more = has_next_field and pd.notna(current_next)
        page_counts_match = all(
            len(read_page_response(page)[1]) == int(row["returned_records"])
            for page, (_, row) in zip(season_pages, page_rows.iterrows())
        ) if season_pages else False
        request_signatures = {
            json.dumps(
                {key: value for key, value in page["request_body"].items() if key != "offset"},
                sort_keys=True,
            )
            for page in season_pages
        }
        filters_consistent = len(request_signatures) <= 1
        order_consistent = _ordered_page_check(season_pages) if season_pages else False
        missing_ids = int(subset["provider_game_id"].isna().sum()) if not subset.empty else 0
        same_team_fixtures = int(
            (subset["home_team_id"].astype(str) == subset["away_team_id"].astype(str)).sum()
        ) if not subset.empty else 0
        missing_identity = int(
            subset[["home_team_id", "away_team_id", "kickoff_utc"]].isna().any(axis=1).sum()
        ) if not subset.empty else 0
        proof_for_season = [
            detail for detail in details
            if detail.get("provider_game_id") is not None
            and _season_label(detail.get("game", {}).get("season")) == label
        ]
        proof_unresolved = [
            detail for detail in proof_for_season
            if detail.get("validation") != "detail_complete"
        ]
        failures: list[str] = []
        if not season_pages:
            failures.append("no_saved_pages")
        if not terminal:
            failures.append("pagination_not_terminal")
        if not page_counts_match:
            failures.append("page_response_count_mismatch")
        if not filters_consistent:
            failures.append("request_filters_changed_between_pages")
        if not order_consistent:
            failures.append("newest_first_order_not_verified")
        if missing_ids or missing_identity or same_team_fixtures:
            failures.append("fixture_identity_fields_invalid")
        if not subset.empty and (
            pd.to_numeric(subset["provider_season"], errors="coerce") != provider_season
        ).any():
            failures.append("provider_season_mismatch")
        if conflict_ids.intersection(set(subset["provider_game_id"].dropna().astype(str))):
            failures.append("conflicting_duplicate_ids")
        if not duplicates.empty and not season_duplicates.empty:
            failures.append("duplicate_ids_across_or_within_pages")
        if len(team_ids) != 20:
            failures.append("team_count_not_20")
        if proof_unresolved:
            failures.append("saved_proof_not_fully_reconciled")
        pagination_state = (
            "terminal" if terminal else "nonterminal" if has_more
            else "unknown" if season_pages else "no_pages"
        )
        complete = bool(season_pages) and not failures
        summaries.append({
            "season_label": label,
            "provider_season": provider_season,
            "pages_received": len(season_pages),
            "returned_records": int(page_rows["returned_records"].sum()) if not page_rows.empty else 0,
            "unique_fixtures": int(subset["provider_game_id"].nunique()) if not subset.empty else 0,
            "unique_teams": len(team_ids),
            "duplicate_records": len(season_duplicates),
            "duplicate_ids": int(season_duplicates["provider_game_id"].nunique()) if not season_duplicates.empty else 0,
            "conflicting_duplicate_ids": len(conflict_ids.intersection(
                set(subset["provider_game_id"].dropna().astype(str))
            )),
            "missing_ids": missing_ids,
            "completed": int(statuses.get("final", 0)),
            "scheduled": int(statuses.get("scheduled", 0)),
            "postponed": int(statuses.get("postponed", 0)),
            "cancelled": int(statuses.get("cancelled", 0)),
            "unknown_status": int(statuses.get("unknown", 0)),
            "date_min_utc": dates.min().isoformat() if len(dates) else None,
            "date_max_utc": dates.max().isoformat() if len(dates) else None,
            "latest_completed_id": (
                str(latest_completed["provider_game_id"]) if latest_completed is not None else None
            ),
            "latest_completed_utc": (
                latest_completed["kickoff_utc"] if latest_completed is not None else None
            ),
            "earliest_upcoming_id": (
                str(earliest_upcoming["provider_game_id"]) if earliest_upcoming is not None else None
            ),
            "earliest_upcoming_utc": (
                earliest_upcoming["kickoff_utc"] if earliest_upcoming is not None else None
            ),
            "pagination_state": pagination_state,
            "last_next_offset": current_next,
            "completeness": "COMPLETE_AS_OF_SNAPSHOT" if complete else (
                "PARTIAL" if has_more else "UNVERIFIED"
            ),
            "structural_checks": "passed" if not failures else ";".join(failures),
        })
    return pd.DataFrame(summaries)


def build_queues(
    classified: pd.DataFrame,
    details: list[dict[str, Any]],
    coverage: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Build disjoint historical, current-season, and review-only queues."""
    completeness = dict(zip(coverage["season_label"], coverage["completeness"]))
    historical = classified[
        classified["season_label"].isin(("2024/2025", "2025/2026"))
        & (classified["normalized_status"] == "final")
        & (classified["detail_class"] == "detail_not_fetched")
    ].copy()
    current = classified[
        (classified["season_label"] == "2026/2027")
        & (classified["normalized_status"] == "final")
        & (classified["detail_class"] == "detail_not_fetched")
    ].copy()
    historical["queue_readiness"] = historical["season_label"].map(
        lambda season: "FINAL INVENTORY / NOT EXECUTION-READY"
        if completeness.get(season) == "COMPLETE_AS_OF_SNAPSHOT"
        else "PROVISIONAL / NOT EXECUTION-READY"
    )
    current["queue_readiness"] = current["season_label"].map(
        lambda season: "FINAL INVENTORY / NOT EXECUTION-READY"
        if completeness.get(season) == "COMPLETE_AS_OF_SNAPSHOT"
        else "PROVISIONAL / NOT EXECUTION-READY"
    )
    invalid_classes = {
        "saved_detail_missing_or_invalid_xg",
        "saved_detail_other_validation_failure",
        "inventory_conflict",
    }
    review_rows = classified[classified["detail_class"].isin(invalid_classes)].copy()
    for detail in details:
        if detail.get("validation") != "detail_complete":
            game_id = detail.get("provider_game_id")
            if game_id is None or not (
                not review_rows.empty
                and review_rows["provider_game_id"].astype(str).eq(str(game_id)).any()
            ):
                review_rows = pd.concat([review_rows, pd.DataFrame([{
                    "provider_game_id": game_id,
                    "season_label": _season_label(detail["game"]["season"])
                    if isinstance(detail.get("game"), Mapping)
                    and detail["game"].get("season") is not None else None,
                    "detail_class": detail["validation"],
                    "detail_validation_reason": detail["validation_reason"],
                    "source_artifact": detail["source_artifact"],
                }])], ignore_index=True)
    if not review_rows.empty:
        review_rows["queue_readiness"] = "REVIEW ONLY / NOT EXECUTION-READY"
        review = review_rows[[
            "provider_game_id", "season_label", "detail_class",
            "detail_validation_reason", "source_artifact", "queue_readiness",
        ]].drop_duplicates(subset=["provider_game_id", "detail_class", "source_artifact"])
    else:
        review = pd.DataFrame(columns=[
            "provider_game_id", "season_label", "detail_class",
            "detail_validation_reason", "source_artifact", "queue_readiness",
        ])
    historical = historical.sort_values(["kickoff_utc", "provider_game_id"])
    current = current.sort_values(["kickoff_utc", "provider_game_id"])
    reused_rows = [
        {
            "provider_game_id": detail["provider_game_id"],
            "season_label": _season_label(detail["game"]["season"]),
            "home_xg": detail["home_xg"],
            "away_xg": detail["away_xg"],
            "source_artifact": detail["source_artifact"],
        }
        for detail in details
        if detail.get("validation") == "detail_complete"
    ]
    reused = pd.DataFrame(reused_rows, columns=[
        "provider_game_id", "season_label", "home_xg", "away_xg", "source_artifact",
    ])
    unresolved = pd.concat(
        [
            historical.assign(unresolved_reason="completed_fixture_detail_not_fetched"),
            current.assign(unresolved_reason="completed_fixture_detail_not_fetched"),
            review.assign(unresolved_reason="saved_detail_or_inventory_requires_review"),
        ],
        ignore_index=True,
        sort=False,
    )
    return historical, current, review, reused, unresolved


def _latest_balance(
    page_source_dir: Path,
    proof_dir: Path,
    live_ledger: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Return the most recent saved balance observation and its timestamp."""
    observations: list[tuple[str, str]] = []
    for ledger_path in (page_source_dir / "ledger.json", proof_dir / "ledger.json"):
        if not ledger_path.exists():
            continue
        ledger = json.loads(ledger_path.read_text(encoding="utf-8"))
        for entry in ledger.get("entries", []):
            balance = entry.get("reported_credits_remaining")
            timestamp = entry.get("response_at_utc")
            if balance is not None and timestamp:
                observations.append((str(timestamp), str(balance)))
    if live_ledger:
        for entry in live_ledger.get("entries", []):
            balance = entry.get("reported_credits_remaining")
            timestamp = entry.get("response_at_utc")
            if balance is not None and timestamp:
                observations.append((str(timestamp), str(balance)))
    if not observations:
        return {"balance": None, "observed_at_utc": None}
    timestamp, balance = max(observations)
    return {"balance": balance, "observed_at_utc": timestamp}


def _input_paths(
    pages: list[dict[str, Any]],
    source_dir: Path,
    proof_dir: Path,
    root: Path,
) -> list[Path]:
    """List every external file read to produce this audit."""
    paths = {Path(page["response_path"]).resolve() for page in pages}
    for metadata_path in (source_dir / "inventory_pages.json", source_dir / "ledger.json"):
        if metadata_path.is_file():
            paths.add(metadata_path.resolve())
    for path in (proof_dir / "ledger.json", *proof_dir.glob("*_get_game_response.json")):
        if path.is_file():
            paths.add(path.resolve())
    for _, season in TARGET_SEASONS:
        slug = f"{season}-{season + 1}"
        match_stats = root / "data" / "raw" / slug / "match_stats.parquet"
        if match_stats.is_file():
            paths.add(match_stats.resolve())
    return sorted(paths)


def _hash_paths(paths: list[Path], root: Path) -> dict[str, str]:
    """Hash each input and label it with a repository-relative path when possible."""
    hashes: dict[str, str] = {}
    for path in paths:
        try:
            label = str(path.relative_to(root))
        except ValueError:
            label = str(path)
        hashes[label] = sha256_file(path)
    return hashes


def _overlap_comparison(proof_dir: Path, root: Path) -> pd.DataFrame:
    """Compare validated proof xG to local match-stat rows where available."""
    rows: list[dict[str, Any]] = []
    team_names = {
        "AFC Bournemouth": "Bournemouth",
        "Brighton & Hove Albion": "Brighton",
        "Manchester United": "Manchester Utd",
        "Leicester City": "Leicester City",
    }
    for path in sorted(proof_dir.glob("*_get_game_response.json")):
        payload = json.loads(path.read_text(encoding="utf-8"))
        game = payload["data"]["game"]
        season = int(game["season"])
        stats_path = root / "data" / "raw" / f"{season}-{season + 1}" / "match_stats.parquet"
        if not stats_path.exists():
            continue
        local = pd.read_parquet(stats_path)
        date = str(game.get("date"))
        candidates = local[
            pd.to_datetime(local["date"], errors="coerce").dt.strftime("%Y-%m-%d") == date
        ]
        home_name = team_names.get(str(game["home"]["name"]), str(game["home"]["name"]))
        away_name = team_names.get(str(game["away"]["name"]), str(game["away"]["name"]))
        matching = candidates[candidates["team"].isin([home_name, away_name])]
        fixture_ids = matching["fixture_id"].dropna().unique().tolist()
        if len(fixture_ids) != 1:
            continue
        pair = candidates[candidates["fixture_id"] == fixture_ids[0]]
        home_local = pair[pair["team"] == home_name]
        away_local = pair[pair["team"] == away_name]
        if len(home_local) != 1 or len(away_local) != 1:
            continue
        stats = payload["data"]["team_stats"]
        home_id = str(game["home"]["team_id"])
        away_id = str(game["away"]["team_id"])
        striker_home = next(
            (row.get("xg") for row in stats if str(row.get("team_id")) == home_id), None
        )
        striker_away = next(
            (row.get("xg") for row in stats if str(row.get("team_id")) == away_id), None
        )
        local_home = float(home_local.iloc[0]["xG"])
        local_away = float(away_local.iloc[0]["xG"])
        rows.append({
            "provider_game_id": str(game["game_id"]),
            "season_label": _season_label(season),
            "fixture_date": date,
            "home_team": game["home"]["name"],
            "away_team": game["away"]["name"],
            "striker_home_xg": striker_home,
            "striker_away_xg": striker_away,
            "local_home_xg": local_home,
            "local_away_xg": local_away,
            "signed_home_difference": float(striker_home) - local_home,
            "signed_away_difference": float(striker_away) - local_away,
            "source_artifact": str(path),
            "local_artifact": str(stats_path),
        })
    return pd.DataFrame(rows)


def _write_queue(path: Path, frame: pd.DataFrame) -> None:
    """Write a queue CSV, retaining a header for empty queues."""
    frame.to_csv(path, index=False)


def _display_offset(value: Any) -> str:
    """Render a provider cursor as an integer or explicit terminal null."""
    if value is None or pd.isna(value):
        return "null"
    numeric = float(value)
    return str(int(numeric)) if numeric.is_integer() else str(value)


def _display_value(value: Any) -> str:
    """Render a missing report value as none instead of pandas NaN."""
    if value is None or pd.isna(value):
        return "none"
    return str(value)


def create_outputs(
    out: Path,
    root: Path,
    source_dir: Path,
    proof_dir: Path,
    pages: list[dict[str, Any]],
    live_ledger: Mapping[str, Any] | None = None,
    mode: str = "replay",
) -> dict[str, Any]:
    """Write all replayable audit outputs and a final-input/output hash manifest."""
    out.mkdir(parents=True, exist_ok=True)
    original_pages = [dict(page) for page in pages]
    external_pages = []
    for page in pages:
        page = dict(page)
        source_path = Path(page["response_path"]).resolve()
        offset = int(page["request_body"].get("offset", 0))
        season_slug = page["season_label"].replace("/", "-")
        relative = Path("inventory_pages") / f"{season_slug}_offset_{offset}.json"
        destination = out / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        if source_path != destination.resolve():
            destination.write_bytes(source_path.read_bytes())
        page["response_path"] = destination
        page["source_description"] = str(relative)
        external_pages.append(page)
    pages = external_pages

    inventory, page_summary, duplicates, conflict_ids = merge_inventory_pages(pages)
    details = validate_saved_details(
        inventory,
        load_saved_details(proof_dir),
        conflict_ids,
    )
    classified = classify_inventory(inventory, details, conflict_ids)
    coverage = build_season_coverage(
        pages, inventory, page_summary, duplicates, conflict_ids, details
    )
    historical, current, review, reused, unresolved = build_queues(
        classified, details, coverage
    )

    inventory.to_parquet(out / "fixture_inventory.parquet", index=False)
    page_summary.to_csv(out / "page_coverage.csv", index=False)
    duplicates.to_csv(out / "duplicate_fixture_ids.csv", index=False)
    coverage.to_csv(out / "season_coverage.csv", index=False)
    _write_queue(out / "historical_backfill_queue.csv", historical)
    _write_queue(out / "current_season_catchup_queue.csv", current)
    _write_queue(out / "saved_detail_review_queue.csv", review)
    reused.to_csv(out / "reusable_details.csv", index=False)
    unresolved.to_csv(out / "unresolved_fixtures.csv", index=False)
    overlap = _overlap_comparison(proof_dir, root)
    overlap.to_csv(out / "provider_overlap_comparison.csv", index=False)
    ledger: dict[str, Any] = dict(live_ledger or {
        "mode": "replay",
        "attempt_count": 0,
        "conservative_estimated_usage": 0,
        "max_attempts": MAX_LIVE_ATTEMPTS,
        "max_credits": MAX_LIVE_CREDITS,
        "entries": [],
    })
    save_json(out / "ledger.json", ledger)
    source_ledger_path = source_dir / "ledger.json"
    source_ledger = (
        json.loads(source_ledger_path.read_text(encoding="utf-8"))
        if source_ledger_path.exists() else {}
    )
    request_evidence = dict(live_ledger or source_ledger)
    save_json(out / "source_request_ledger.json", request_evidence)
    page_index = {
        "created_at_utc": utc_now(),
        "source_run": str(source_dir),
        "pages": [
            {
                "season_label": page["season_label"],
                "request_body": page["request_body"],
                "response_file": str(Path(page["response_path"]).relative_to(out)),
                "retrieved_at_utc": page.get("retrieved_at_utc"),
            }
            for page in pages
        ],
    }
    save_json(out / "inventory_pages.json", page_index)

    latest_balance = _latest_balance(source_dir, proof_dir, live_ledger)
    next_page_entries = [
        entry for entry in request_evidence.get("entries", [])
        if entry.get("tool") == "list_games"
        and int(entry.get("body", {}).get("offset", 0)) > 0
    ]
    next_page_cost = sum(int(entry.get("documented_cost", 0)) for entry in next_page_entries)
    historical_cost = len(historical) * GET_GAME_COST
    current_cost = len(current) * GET_GAME_COST
    total_cost = historical_cost + current_cost
    status_counts = {
        row["season_label"]: {
            "completed": int(row["completed"]),
            "scheduled": int(row["scheduled"]),
            "postponed": int(row["postponed"]),
            "cancelled": int(row["cancelled"]),
            "unknown": int(row["unknown_status"]),
        }
        for row in coverage.to_dict("records")
    }
    coverage_by_season = dict(zip(coverage["season_label"], coverage["completeness"]))
    reusable_by_season = reused.groupby("season_label").size().to_dict() if not reused.empty else {}
    initial_current_pages = [
        page for page in pages
        if page["season_label"] == "2026/2027"
        and int(page["request_body"].get("offset", 0)) == 0
    ]
    initial_current_completed = 0
    if initial_current_pages:
        _, first_games = read_page_response(initial_current_pages[0])
        initial_current_completed = sum(game.get("status") == "final" for game in first_games)
    initial_current_next = next((
        row["next_offset"]
        for row in page_summary.to_dict("records")
        if row["season_label"] == "2026/2027" and row["request_offset"] == 0
    ), None)
    inventory_unique_ids = set(inventory["provider_game_id"].dropna().astype(str)) if not inventory.empty else set()
    proof_unmatched = [
        detail for detail in details
        if detail.get("provider_game_id") is not None
        and str(detail["provider_game_id"]) not in inventory_unique_ids
    ]
    proof_unmatched_lines = []
    for detail in proof_unmatched:
        season = _season_label(detail["game"]["season"])
        season_row = coverage[coverage["season_label"] == season].iloc[0]
        if season_row["pagination_state"] == "nonterminal":
            explanation = (
                "later pages were not fetched; cannot distinguish an unseen later-page "
                "fixture from provider inventory omission"
            )
        else:
            explanation = (
                "terminal inventory omitted a saved-detail ID; provider inventory/detail "
                "inconsistency requires review"
            )
        proof_unmatched_lines.append(
            f"- {detail['provider_game_id']} ({season}): {explanation}."
        )
    completeness_lines = [
        f"- {row['season_label']}: {row['completeness']}; {row['pagination_state']} pagination; "
        f"{row['unique_fixtures']} unique fixtures, {row['unique_teams']} teams; "
        f"statuses final/scheduled/postponed/cancelled/unknown="
        f"{row['completed']}/{row['scheduled']}/{row['postponed']}/{row['cancelled']}/{row['unknown_status']}; "
        f"date range {_display_value(row['date_min_utc'])} to {_display_value(row['date_max_utc'])}; "
        f"latest completed {_display_value(row['latest_completed_id'])} at {_display_value(row['latest_completed_utc'])}; "
        f"earliest upcoming {_display_value(row['earliest_upcoming_id'])} at {_display_value(row['earliest_upcoming_utc'])}; "
        f"duplicate IDs {row['duplicate_ids']} ({row['conflicting_duplicate_ids']} conflicting); "
        f"checks: {row['structural_checks']}."
        for row in coverage.to_dict("records")
    ]
    page_lines = [
        f"- {row['season_label']} offset={row['request_offset']}: "
        f"{row['returned_records']} returned; provider count={row['provider_count']}; "
        f"next_offset={_display_offset(row['next_offset'])}."
        for row in page_summary.to_dict("records")
    ]
    report_lines = [
        "# StrikerAPI fixture coverage and backfill audit",
        "",
        f"- Mode: {mode.upper()}",
        "- No match details were fetched, no model was trained, no provider was changed, and no backfill was executed.",
        f"- Pagination contract: [official list_games documentation]({PAGINATION_DOCS_URL}) says to send `next_offset` as `offset` and describes results as newest first. The [OpenAPI contract](https://mcp.strikerapi.com/openapi.json) caps `limit` at 200 and defines `next_offset` as nullable. The same league, season, stage, limit, and any filters were preserved between pages.",
        "",
        "## Corrected prior conclusions",
        "",
        f"- The first current-season page contained {initial_current_completed} completed fixtures. Its `next_offset` is {_display_offset(initial_current_next)}; zero on that page means incomplete discovery, not no catch-up work.",
        "- The earlier 398 candidates were a partial-inventory lower bound, not an exhaustive total.",
        "- Pagination was withheld while request semantics were unresolved. The earlier three first-page calls used 3 of 6 allowed attempts and 6 of 12 allowed credits; they did not exhaust that budget.",
        f"- New next-page requests in the included ledger: {len(next_page_entries)} authenticated `list_games` attempts, {next_page_cost} reserved credits. Replay itself made zero network requests.",
        "",
        "## Page evidence",
        "",
        *page_lines,
        "",
        "## Coverage and completeness",
        "",
        *completeness_lines,
        "",
        f"- Status totals by season: `{json.dumps(status_counts, sort_keys=True)}`.",
        f"- Duplicate records: {len(duplicates)}; conflicting provider IDs: {len(conflict_ids)}.",
        "- Completeness requires terminal pagination plus matching request filters, newest-first order, fixture identity checks, no duplicate IDs, all 20 expected league teams, and reconciliation of all saved proof matches. No fixture count is forced to 380.",
        "",
        "## Saved detail reuse and unresolved evidence",
        "",
        f"- Valid saved proof matches reused by season: `{json.dumps(reusable_by_season, sort_keys=True)}` (total {len(reused)} of 3 saved responses).",
        f"- Saved proof fixtures absent from the combined inventory: {len(proof_unmatched)}.",
        *(proof_unmatched_lines or ["- No saved proof fixture is absent from the combined inventory."]),
        f"- Unresolved fixtures (outstanding details plus validation/identity review): {unresolved['provider_game_id'].nunique() if 'provider_game_id' in unresolved else 0}.",
        "- Zero xG remains a valid numeric value; missing, invalid, and unpaired xG are separate review failures.",
        "",
        "## Disjoint queues and costs",
        "",
        f"- Historical outstanding detail calls: {len(historical)}; first-pass get_game estimate: {historical_cost} credits.",
        f"- Current-season outstanding detail calls: {len(current)}; first-pass get_game estimate: {current_cost} credits.",
        f"- Total first-pass detail estimate: {total_cost} credits at {GET_GAME_COST} credits per get_game.",
        f"- Saved-detail validation failures for review only: {len(review)}; these are excluded from automatic refetch queues and estimates.",
        f"- Queue rows: {len(historical) + len(current)} final-inventory/not-execution-ready; {sum(int(frame['queue_readiness'].str.startswith('PROVISIONAL').sum()) for frame in (historical, current))} provisional/not-execution-ready; {len(review)} review-only.",
        f"- Queue readiness by season: `{json.dumps(coverage_by_season, sort_keys=True)}`. Incomplete seasons are PROVISIONAL / NOT EXECUTION-READY.",
        f"- Latest observed balance: {latest_balance['balance']} credits at {latest_balance['observed_at_utc']} (historical observation, not a live-current guarantee).",
        "",
        "## Limitations",
        "",
        "- At most one next page per target season was requested. Any remaining `next_offset` is reported as PARTIAL; no further pages are requested.",
        "- A terminal provider response establishes only the inventory available at this snapshot; it does not establish historical xG availability, model cutoff, source equivalence, or point-in-time provenance.",
    ]
    (out / "coverage_and_cost_report.md").write_text(
        "\n".join(report_lines) + "\n", encoding="utf-8"
    )

    source_paths = _input_paths(original_pages, source_dir, proof_dir, root)
    input_hashes = _hash_paths(source_paths, root)
    output_hashes = {
        str(path.relative_to(out)): sha256_file(path)
        for path in sorted(out.rglob("*"))
        if path.is_file() and path.name not in {"manifest.json", "manifest.sha256"}
    }
    manifest = {
        "run_id": out.name,
        "mode": mode,
        "created_at_utc": utc_now(),
        "source_run": str(source_dir),
        "proof_dir": str(proof_dir),
        "pagination_contract": {
            "documentation_url": PAGINATION_DOCS_URL,
            "openapi_url": "https://mcp.strikerapi.com/openapi.json",
            "request_parameter": "offset",
            "response_parameter": "next_offset",
            "maximum_limit": 200,
            "sort_order": "newest_first",
        },
        "live_ledger": ledger,
        "input_sha256": input_hashes,
        "output_sha256": output_hashes,
    }
    save_json(out / "manifest.json", manifest)
    (out / "manifest.sha256").write_text(
        f"{sha256_file(out / 'manifest.json')}  manifest.json\n",
        encoding="ascii",
    )
    return {
        "out": out,
        "coverage": coverage,
        "historical_queue": historical,
        "current_queue": current,
        "review_queue": review,
        "reusable_details": reused,
        "ledger": ledger,
    }


def replay_audit(
    root: Path,
    source_dir: Path,
    proof_dir: Path,
) -> dict[str, Any]:
    """Regenerate every audit output from saved responses without network access."""
    pages = load_inventory_pages(source_dir, root)
    out = unique_run_directory(root)
    return create_outputs(out, root, source_dir, proof_dir, pages, mode="replay")


def _initial_balance(source_dir: Path, proof_dir: Path) -> tuple[int | None, str | None]:
    """Find the latest saved integer credit balance for conservative reservations."""
    observation = _latest_balance(source_dir, proof_dir)
    try:
        return int(observation["balance"]), observation["observed_at_utc"]
    except (TypeError, ValueError):
        return None, observation["observed_at_utc"]


def extend_with_next_pages(
    root: Path,
    source_dir: Path,
    proof_dir: Path,
) -> dict[str, Any]:
    """Request at most one documented next page per season and rebuild the audit."""
    pages = load_inventory_pages(source_dir, root)
    for label, _ in TARGET_SEASONS:
        season_pages = [page for page in pages if page["season_label"] == label]
        if len(season_pages) != 1 or int(season_pages[0]["request_body"].get("offset", 0)) != 0:
            raise ValueError("--live requires exactly one saved first page per target season")

    out = unique_run_directory(root)
    ledger: dict[str, Any] = {
        "mode": "live_next_pages_only",
        "attempt_count": 0,
        "conservative_estimated_usage": 0,
        "max_attempts": MAX_LIVE_ATTEMPTS,
        "max_credits": MAX_LIVE_CREDITS,
        "entries": [],
    }
    balance, balance_at = _initial_balance(source_dir, proof_dir)
    client = StrikerAPIClient()
    pages_for_output = list(pages)
    for label, _ in TARGET_SEASONS:
        first_page = next(page for page in pages if page["season_label"] == label)
        data, _ = read_page_response(first_page)
        next_offset = data.get("next_offset")
        if next_offset is None:
            continue
        if isinstance(next_offset, bool) or not isinstance(next_offset, int):
            ledger["stop_reason"] = "next_offset_was_not_an_integer"
            break
        if next_offset <= int(first_page["request_body"].get("offset", 0)):
            ledger["stop_reason"] = "next_offset_did_not_advance"
            break
        body = build_next_page_body(first_page["request_body"], next_offset)
        if ledger["attempt_count"] >= MAX_LIVE_ATTEMPTS:
            break
        if ledger["conservative_estimated_usage"] + LIST_GAMES_COST > MAX_LIVE_CREDITS:
            break
        if balance is None or balance < LIST_GAMES_COST:
            ledger["stop_reason"] = "insufficient_or_unknown_saved_credit_balance"
            break
        ledger["conservative_estimated_usage"] += LIST_GAMES_COST
        entry: dict[str, Any] = {
            "sequence": ledger["attempt_count"] + 1,
            "requested_at_utc": utc_now(),
            "tool": "list_games",
            "body": body,
            "documented_cost": LIST_GAMES_COST,
            "conservative_estimated_usage": ledger["conservative_estimated_usage"],
            "balance_before_reservation": balance,
            "balance_observed_at_utc": balance_at,
            "attempt_status": "reserved",
        }
        ledger["attempt_count"] += 1
        ledger["entries"].append(entry)
        save_json(out / "ledger.json", ledger)
        try:
            response = client.call("list_games", body)
        except StrikerAPIHTTPError as exc:
            entry.update({
                "response_at_utc": utc_now(),
                "attempt_status": "failed",
                "http_status": exc.status_code,
                "reported_credits_used": exc.credits_used,
                "reported_credits_remaining": exc.credits_remaining,
                "error": type(exc).__name__,
            })
            save_json(out / "ledger.json", ledger)
            break
        except StrikerAPIError as exc:
            entry.update({
                "response_at_utc": utc_now(),
                "attempt_status": "failed",
                "error": type(exc).__name__,
            })
            save_json(out / "ledger.json", ledger)
            break

        safe = sanitize_bytes(response.raw_content)
        offset = int(body["offset"])
        season_slug = label.replace("/", "-")
        relative_response = Path("inventory_pages") / f"{season_slug}_offset_{offset}.json"
        raw_path = out / relative_response
        raw_path.parent.mkdir(parents=True, exist_ok=True)
        raw_path.write_bytes(safe)
        save_json(out / f"{season_slug}_offset_{offset}_headers.json", {
            "content_type": response.content_type,
            "x-credits-used": response.credits_used,
            "x-credits-remaining": response.credits_remaining,
        })
        entry.update({
            "response_at_utc": utc_now(),
            "attempt_status": "completed",
            "http_status": response.status_code,
            "reported_credits_used": response.credits_used,
            "reported_credits_remaining": response.credits_remaining,
            "saved_artifact": str(relative_response),
            "saved_artifact_sha256": hashlib.sha256(safe).hexdigest(),
        })
        try:
            data = response.payload.get("data")
            if not isinstance(data, Mapping) or not isinstance(data.get("games"), list):
                raise ValueError("list_games data.games is missing or ambiguous")
            if len(data["games"]) > int(body["limit"]):
                raise ValueError("list_games returned more records than the requested limit")
        except ValueError as exc:
            entry["attempt_status"] = "failed_response_validation"
            entry["error"] = type(exc).__name__
            save_json(out / "ledger.json", ledger)
            break
        pages_for_output.append({
            "season_label": label,
            "request_body": body,
            "response_path": raw_path,
            "retrieved_at_utc": entry["response_at_utc"],
            "source_description": str(relative_response),
        })
        try:
            used = int(response.credits_used) if response.credits_used is not None else None
            balance = int(response.credits_remaining) if response.credits_remaining is not None else None
        except ValueError:
            used = None
            balance = None
        balance_at = entry["response_at_utc"]
        save_json(out / "ledger.json", ledger)
        if used != LIST_GAMES_COST:
            ledger["stop_reason"] = "reported_endpoint_cost_differed_from_verified_cost"
            save_json(out / "ledger.json", ledger)
            break
        if balance is None:
            ledger["stop_reason"] = "response_credit_balance_unavailable"
            save_json(out / "ledger.json", ledger)
            break

    return create_outputs(
        out,
        root,
        source_dir,
        proof_dir,
        pages_for_output,
        live_ledger=ledger,
        mode="live_next_pages_only",
    )


def parse_args() -> argparse.Namespace:
    """Parse offline replay and explicitly bounded next-page modes."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--live", action="store_true", help="Request only one next page per target season.")
    parser.add_argument("--input-dir", type=Path, default=DEFAULT_INVENTORY_DIR)
    parser.add_argument("--proof-dir", type=Path, default=DEFAULT_PROOF_DIR)
    return parser.parse_args()


def main() -> int:
    """Replay saved evidence by default; live mode only appends next pages."""
    args = parse_args()
    root = Path.cwd()
    source_dir = args.input_dir if args.input_dir.is_absolute() else root / args.input_dir
    proof_dir = args.proof_dir if args.proof_dir.is_absolute() else root / args.proof_dir
    result = (
        extend_with_next_pages(root, source_dir, proof_dir)
        if args.live else replay_audit(root, source_dir, proof_dir)
    )
    print(result["out"].relative_to(root))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
