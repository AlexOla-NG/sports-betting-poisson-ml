#!/usr/bin/env python3
"""Run an isolated, bounded StrikerAPI ingestion proof.

This script does not modify canonical ingestion artifacts or pipeline
configuration. It saves one new run-versioned directory and never paginates.
"""
from __future__ import annotations

import json
import math
import os
import re
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Mapping

import pandas as pd
import requests

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.ingestion.strikerapi_client import (  # noqa: E402
    StrikerAPIClient,
    StrikerAPIEnvelopeError,
    StrikerAPIHTTPError,
)


MAX_ATTEMPTS = 10
MAX_CREDIT_ESTIMATE = 60
TOOL_COST = {
    "list_games": 2,
    "get_game": 5,
    "get_events": 10,
    "get_shot_map": 10,
    "get_schedule": 2,
    "get_data_status": 1,
    "get_market_odds": 10,
    "get_line_at_time": 5,
    "get_ratings": 2,
}


def utc_now() -> str:
    """Return an ISO-8601 UTC timestamp."""
    return datetime.now(UTC).isoformat()


def sanitize_bytes(content: bytes) -> bytes:
    """Redact credential-like keys in a raw response body before saving."""
    text = content.decode("utf-8", errors="replace")
    text = re.sub(
        r"(?i)(x-api-key|api[_-]?key|authorization|token)(\s*[=:]\s*)[^&\s,}\"']+",
        r"\1\2[REDACTED]",
        text,
    )
    return text.encode("utf-8")


def save_json(path: Path, value: Any) -> str:
    """Serialize and hash a JSON artifact using stable pretty formatting."""
    import hashlib

    data = json.dumps(value, indent=2, sort_keys=True, ensure_ascii=False, default=str).encode()
    path.write_bytes(data)
    return hashlib.sha256(data).hexdigest()


def sha256_bytes(data: bytes) -> str:
    """Hash bytes exactly as written."""
    import hashlib

    return hashlib.sha256(data).hexdigest()


def data_payload(payload: Mapping[str, Any]) -> Mapping[str, Any]:
    """Require and return the documented top-level data envelope."""
    data = payload.get("data")
    if not isinstance(data, Mapping):
        raise StrikerAPIEnvelopeError("StrikerAPI data envelope is not an object")
    return data


def extract_games(payload: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Extract and validate list_games or schedule game collections."""
    data = data_payload(payload)
    games = data.get("games")
    if not isinstance(games, list) or not all(isinstance(game, dict) for game in games):
        raise StrikerAPIEnvelopeError("games collection is missing or ambiguous")
    return games


def finite_number(value: Any) -> bool:
    """Return whether value is a finite, non-negative number."""
    try:
        number = float(value)
    except (TypeError, ValueError):
        return False
    return math.isfinite(number) and number >= 0


class ProbeLedger:
    """Fail-closed in-memory and persisted request ledger."""

    def __init__(self, out: Path, max_attempts: int = MAX_ATTEMPTS,
                 max_credits: int = MAX_CREDIT_ESTIMATE) -> None:
        self.out = out
        self.max_attempts = max_attempts
        self.max_credits = max_credits
        self.entries: list[dict[str, Any]] = []
        self.estimated_usage = 0

    def can_reserve(self, tool: str) -> bool:
        """Check both request and credit budgets before reserving."""
        cost = TOOL_COST.get(tool)
        if cost is None:
            raise RuntimeError(f"No documented cost for tool {tool}")
        return len(self.entries) < self.max_attempts and self.estimated_usage + cost <= self.max_credits

    def reserve(self, tool: str, body: Mapping[str, Any]) -> dict[str, Any]:
        """Persist a pending ledger entry before making an attempt."""
        cost = TOOL_COST[tool]
        if not self.can_reserve(tool):
            raise RuntimeError("StrikerAPI proof budget exhausted")
        self.estimated_usage += cost
        entry = {
            "sequence": len(self.entries) + 1,
            "requested_at_utc": utc_now(),
            "tool": tool,
            "body": dict(body),
            "documented_cost": cost,
            "attempt_status": "pending",
            "conservative_estimated_usage": self.estimated_usage,
        }
        self.entries.append(entry)
        self.persist()
        return entry

    def complete(self, entry: dict[str, Any], response: Any,
                 artifact_path: str | None = None) -> None:
        """Update an entry after a completed HTTP response."""
        entry.update({
            "response_at_utc": utc_now(),
            "attempt_status": "completed",
            "http_status": response.status_code,
            "reported_credits_used": response.credits_used,
            "reported_credits_remaining": response.credits_remaining,
        })
        if artifact_path:
            entry["saved_artifact"] = artifact_path
        self.persist()

    def fail(self, entry: dict[str, Any], exc: Exception) -> None:
        """Persist a failed attempt conservatively; never refund reserved cost."""
        entry.update({
            "response_at_utc": utc_now(),
            "attempt_status": "failed",
            "error": type(exc).__name__,
        })
        if isinstance(exc, StrikerAPIHTTPError):
            entry.update({
                "http_status": exc.status_code,
                "reported_credits_used": exc.credits_used,
                "reported_credits_remaining": exc.credits_remaining,
                "location": exc.location,
            })
        self.persist()

    def persist(self) -> None:
        """Persist the ledger after reservation and completion."""
        save_json(
            self.out / "ledger.json",
            {
                "attempt_count": len(self.entries),
                "max_attempts": self.max_attempts,
                "conservative_estimated_usage": self.estimated_usage,
                "max_credits": self.max_credits,
                "entries": self.entries,
            },
        )


def save_response(out: Path, tool: str, sequence: int, response: Any) -> str:
    """Save credential-sanitized raw bytes and selected headers."""
    import hashlib

    safe = sanitize_bytes(response.raw_content)
    redacted = safe != response.raw_content
    raw_path = out / f"{sequence:02d}_{tool}_response.json"
    raw_path.write_bytes(safe)
    header_path = out / f"{sequence:02d}_{tool}_headers.json"
    header_data = {
        "content_type": response.content_type,
        "x-credits-used": response.credits_used,
        "x-credits-remaining": response.credits_remaining,
        "location": response.location,
    }
    save_json(header_path, header_data)
    try:
        return str(raw_path.relative_to(Path.cwd()))
    except ValueError:
        return str(raw_path)


def main() -> int:
    """Run the bounded StrikerAPI proof sequentially."""
    root = Path.cwd()
    run_id = datetime.now(UTC).strftime("strikerapi_probe_%Y%m%dT%H%M%SZ")
    out = root / "data" / "processed" / "probes" / run_id
    out.mkdir(parents=True, exist_ok=False)

    ledger = ProbeLedger(out)
    ledger.persist()
    client = StrikerAPIClient()

    print("sanitized_request_plan")
    print("1-3: list_games completed Premier League; season 2024/2025/2026; limit=1")
    print("4: inspect one historical get_game")
    print("5-6: get_game for remaining samples")
    print("7: get_schedule upcoming=7 days")
    print("estimated_reserved_credits=23; max_attempts=10; max_credits=60")

    discovered: dict[str, dict[str, Any]] = {}
    samples: list[dict[str, Any]] = []
    upcoming: list[dict[str, Any]] = []

    for season_label, season in (
        ("2024/2025", 2024),
        ("2025/2026", 2025),
        ("2026/2027", 2026),
    ):
        body = {"league": "soccer", "season": season, "stage": "league",
                "status": "final", "limit": 1}
        entry = ledger.reserve("list_games", body)
        try:
            response = client.call("list_games", body)
            artifact = save_response(out, "list_games", entry["sequence"], response)
            ledger.complete(entry, response, artifact)
            games = extract_games(response.payload)
            if not games:
                raise StrikerAPIEnvelopeError(f"{season_label}: no completed fixture returned")
            game = games[0]
            discovered[season_label] = game
        except Exception as exc:
            ledger.fail(entry, exc)
            raise

    direct_xg_available = False
    for season_label in ("2024/2025", "2025/2026", "2026/2027"):
        game = discovered[season_label]
        body = {"league": "soccer", "game_id": str(game["game_id"])}
        entry = ledger.reserve("get_game", body)
        try:
            response = client.call("get_game", body)
            artifact = save_response(out, "get_game", entry["sequence"], response)
            ledger.complete(entry, response, artifact)
            data = data_payload(response.payload)
            team_stats = data.get("team_stats")
            if not isinstance(team_stats, list):
                team_stats = []
            home = game.get("home", {})
            away = game.get("away", {})
            home_xg = next(
                (row.get("xg") for row in team_stats
                 if row.get("team_id") == home.get("team_id")),
                None,
            )
            away_xg = next(
                (row.get("xg") for row in team_stats
                 if row.get("team_id") == away.get("team_id")),
                None,
            )
            direct_xg_available = direct_xg_available or (
                finite_number(home_xg) and finite_number(away_xg)
            )
            samples.append({
                "season_label": season_label,
                "game_id": game.get("game_id"),
                "league": data.get("game", {}).get("league") or "soccer",
                "competition": data.get("game", {}).get("competition"),
                "provider_season": data.get("game", {}).get("season"),
                "starts_at": data.get("game", {}).get("starts_at"),
                "status": data.get("game", {}).get("status"),
                "home_team_id": home.get("team_id"),
                "away_team_id": away.get("team_id"),
                "home_team": home.get("name"),
                "away_team": away.get("name"),
                "home_goals": home.get("score"),
                "away_goals": away.get("score"),
                "direct_home_xg": home_xg,
                "direct_away_xg": away_xg,
                "retrieved_at_utc": utc_now(),
            })
        except Exception as exc:
            ledger.fail(entry, exc)
            raise

    body = {"league": "soccer", "days": 7}
    entry = ledger.reserve("get_schedule", body)
    try:
        response = client.call("get_schedule", body)
        artifact = save_response(out, "get_schedule", entry["sequence"], response)
        ledger.complete(entry, response, artifact)
        games = extract_games(response.payload)
        for game in games:
            upcoming.append({
                "game_id": game.get("game_id"),
                "provider_season": game.get("season"),
                "starts_at": game.get("starts_at"),
                "status": game.get("status"),
                "home_team_id": game.get("home", {}).get("team_id"),
                "away_team_id": game.get("away", {}).get("team_id"),
                "home_team": game.get("home", {}).get("name"),
                "away_team": game.get("away", {}).get("name"),
                "home_goals": game.get("home", {}).get("score"),
                "away_goals": game.get("away", {}).get("score"),
                "retrieved_at_utc": utc_now(),
            })
    except Exception as exc:
        ledger.fail(entry, exc)
        raise

    sample_frame = pd.DataFrame(samples)
    sample_path = out / "normalized_sample_matches.parquet"
    sample_frame.to_parquet(sample_path, index=False)
    upcoming_frame = pd.DataFrame(upcoming)
    upcoming_path = out / "upcoming_fixtures.parquet"
    upcoming_frame.to_parquet(upcoming_path, index=False)

    manifest = {
        "run_id": run_id,
        "completed_at_utc": utc_now(),
        "attempt_count": len(ledger.entries),
        "conservative_estimated_usage": ledger.estimated_usage,
        "direct_match_xg_verified": direct_xg_available,
        "normalized_sample_path": str(sample_path),
        "upcoming_fixture_path": str(upcoming_path),
    }
    save_json(out / "manifest.json", manifest)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
