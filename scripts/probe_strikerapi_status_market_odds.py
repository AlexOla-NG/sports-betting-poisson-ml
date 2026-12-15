#!/usr/bin/env python3
"""Run bounded StrikerAPI status/odds or line-at-time/ratings probes.

Each mode uses the existing client and persisted credit ledger. Both write to
a new directory without touching canonical data or prior probe artifacts.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from collections import Counter, defaultdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Callable, Mapping

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.probe_strikerapi import ProbeLedger, save_json, save_response  # noqa: E402
from src.ingestion.strikerapi_client import (  # noqa: E402
    StrikerAPIClient,
    StrikerAPIError,
    StrikerAPIHTTPError,
)


PILOT_RUN = "strikerapi_xg_pilot_20261201T063750278848Z"
SAMPLE_NAME = "sample_list.csv"
MAX_ATTEMPTS = 2
MAX_CREDITS = 11
MARKET = "btts"
LINE_RATINGS_ATTEMPTS = 3
LINE_RATINGS_CREDITS = 9
LINE_RATINGS_GAME_ID = "740599"
LINE_RATINGS_REQUESTED_AT = "2025-08-16T13:00:00Z"
LINE_RATINGS_DATES = ("2025-08-16", "2025-08-18")
LINE_RATINGS_RUN_PREFIX = "strikerapi_line_ratings_"
AUDIT_RUNS = (
    "strikerapi_audit_20261124T063955Z",
    "strikerapi_audit_20261201T061028033200Z",
)
PROOF_RUN = "strikerapi_probe_20261124T062151Z"
INSPECTION_RUN = "strikerapi_get_game_inspection_20261212T210549339190Z"
PREVIOUS_MARKET_RUN = "strikerapi_status_market_odds_20261212T213119529803Z"

DATA_STATUS_FIELDS = {
    "sport", "as_of", "season", "summary", "datasets", "known_gaps",
    "league_note", "dataset_note", "league_latest", "count",
}
MARKET_ODDS_FIELDS = {
    "game_id", "market", "label", "scheduled_start", "books", "count",
    "note", "estimate_only", "tool", "credits",
}


def sha256_file(path: Path) -> str:
    """Return a file's SHA-256 digest."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def select_sample_game(root: Path) -> tuple[dict[str, str], str]:
    """Verify the frozen sample and select its lowest completed game ID."""
    sample_dir = root / "data" / "processed" / "probes" / PILOT_RUN
    sample_path = sample_dir / SAMPLE_NAME
    manifest_path = sample_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    expected_hash = manifest.get("output_sha256", {}).get(SAMPLE_NAME)
    if not expected_hash or sha256_file(sample_path) != expected_hash:
        raise ValueError("Frozen sample hash does not match the pilot manifest")

    with sample_path.open(newline="", encoding="utf-8") as handle:
        rows = [
            row for row in csv.DictReader(handle)
            if row.get("season_label") == "2025/2026"
            and row.get("normalized_status") == "final"
        ]
    if not rows:
        raise ValueError("No completed 2025/2026 fixture exists in the frozen sample")
    selected = min(rows, key=lambda row: int(row["provider_game_id"]))
    return selected, expected_hash


def _require_keys(data: Mapping[str, Any], keys: set[str], label: str) -> None:
    """Reject response shapes missing documented required fields."""
    missing = keys.difference(data)
    if missing:
        raise ValueError(f"{label} response schema is missing: {sorted(missing)}")


def validate_data_status(data: Mapping[str, Any]) -> None:
    """Validate the documented required shape of a data-status response."""
    _require_keys(
        data,
        {"sport", "as_of", "season", "summary", "datasets", "known_gaps", "count"},
        "get_data_status",
    )
    if not isinstance(data["datasets"], list) or not isinstance(data["known_gaps"], list):
        raise ValueError("get_data_status response schema changed: datasets/known_gaps")
    if not isinstance(data["summary"], Mapping) or not isinstance(data["season"], Mapping):
        raise ValueError("get_data_status response schema changed: summary/season")
    _require_keys(
        data["season"],
        {"phase", "between_events", "first_game", "last_game", "last_event_date"},
        "get_data_status season",
    )
    _require_keys(data["summary"], {"fresh", "due", "stale", "off-season"}, "status summary")
    for dataset in data["datasets"]:
        if not isinstance(dataset, Mapping):
            raise ValueError("get_data_status response schema changed: dataset row")
        _require_keys(
            dataset,
            {"dataset", "label", "last_updated", "cadence", "status", "note", "known_gaps"},
            "status dataset",
        )
        if not isinstance(dataset["known_gaps"], list):
            raise ValueError("get_data_status response schema changed: dataset known_gaps")
    for gap in data["known_gaps"]:
        if not isinstance(gap, Mapping):
            raise ValueError("get_data_status response schema changed: known-gap row")
        _require_keys(gap, {"dataset", "gap"}, "status known gap")


def validate_market_odds(
    data: Mapping[str, Any], game_id: str, market: str
) -> None:
    """Validate market identity and required documented book/price fields."""
    _require_keys(
        data,
        {"game_id", "market", "label", "scheduled_start", "books", "count"},
        "get_market_odds",
    )
    if str(data["game_id"]) != game_id or data["market"] != market:
        raise ValueError("get_market_odds response does not match the requested fixture/market")
    books = data["books"]
    if not isinstance(books, list):
        raise ValueError("get_market_odds response schema changed: books")
    for book in books:
        if not isinstance(book, Mapping):
            raise ValueError("get_market_odds response schema changed: book row")
        _require_keys(
            book,
            {
                "bookmaker", "opening", "opening_captured_at", "closing",
                "closing_captured_at", "minutes_before_start",
            },
            "get_market_odds book",
        )
        for snapshot in (book["opening"], book["closing"]):
            if not isinstance(snapshot, list):
                raise ValueError("get_market_odds response schema changed: price rows")
            for price in snapshot:
                if not isinstance(price, Mapping):
                    raise ValueError("get_market_odds response schema changed: price row")
                _require_keys(price, {"outcome", "point", "price"}, "market price")


def _field_paths(value: Any, path: str = "data") -> list[tuple[str, str]]:
    """Return observed JSON field paths and their runtime types."""
    found: list[tuple[str, str]] = []
    if isinstance(value, Mapping):
        for key, child in value.items():
            found.extend(_field_paths(child, f"{path}.{key}"))
    elif isinstance(value, list):
        if value:
            for child in value:
                found.extend(_field_paths(child, f"{path}[]"))
        else:
            found.append((path, "empty list"))
    else:
        found.append((path, type(value).__name__))
    return found


def _documented(path: str, tool: str) -> bool:
    """Classify a response path against the saved public endpoint contract."""
    exact = DATA_STATUS_FIELDS if tool == "get_data_status" else MARKET_ODDS_FIELDS
    if path == "data":
        return True
    tail = path.removeprefix("data.")
    if tail in exact:
        return True
    if tool == "get_data_status":
        return tail in {
            "season.phase", "season.between_events", "season.first_game",
            "season.last_game", "season.last_event_date", "summary.fresh",
            "summary.due", "summary.stale", "summary.off-season",
            "datasets[].dataset", "datasets[].label", "datasets[].last_updated",
            "datasets[].cadence", "datasets[].status", "datasets[].note",
            "datasets[].known_gaps", "datasets[].known_gaps[]",
            "known_gaps[].dataset", "known_gaps[].gap",
            "league_latest.league", "league_latest.last_final_game_date",
            "league_latest.finals_last_7_days", "league_latest.last_box_score_date",
        }
    return tail in {
        "books[].bookmaker", "books[].opening_captured_at",
        "books[].closing_captured_at", "books[].minutes_before_start",
        "books[].opening[].outcome", "books[].opening[].point",
        "books[].opening[].price", "books[].closing[].outcome",
        "books[].closing[].point", "books[].closing[].price",
    }


def _render_field_inventory(responses: Mapping[str, Mapping[str, Any]]) -> list[str]:
    """Render per-response field paths and mark paths absent from the contract."""
    lines = ["| Response | Field path | Observed type | Contract status |", "|---|---|---|---|"]
    for tool, data in responses.items():
        for path, observed_type in sorted(set(_field_paths(data))):
            status = "documented" if _documented(path, tool) else "undocumented"
            lines.append(f"| `{tool}` | `{path}` | `{observed_type}` | {status} |")
    return lines


def _render_report(
    entries: list[dict[str, Any]],
    responses: Mapping[str, Mapping[str, Any]],
    selected: Mapping[str, str],
    halt_reason: str | None,
) -> str:
    """Build the final probe report from saved responses and ledger entries."""
    lines = [
        "# StrikerAPI data-status and market-odds probe",
        "",
        f"- Fixture: `{selected.get('provider_game_id', 'not requested')}` "
        f"({selected.get('home_team', '?')} vs {selected.get('away_team', '?')})",
        f"- Season: `{selected.get('season_label', '2025/2026')}`",
        f"- Market requested: `{MARKET}`",
        f"- Requests attempted: {len(entries)} / {MAX_ATTEMPTS}",
        f"- Reserved credits: {sum(int(entry['documented_cost']) for entry in entries)} / {MAX_CREDITS}",
        f"- Actual reported credits: {sum(int(entry['reported_credits_used']) for entry in entries if entry.get('reported_credits_used') is not None)}",
        f"- Latest reported balance: {next((entry['reported_credits_remaining'] for entry in reversed(entries) if entry.get('reported_credits_remaining') is not None), 'not reported')}",
        f"- Stop reason: {halt_reason or 'authorized calls completed'}",
        "",
        "## Contract verified before the requests",
        "",
        "- `get_data_status`: POST `/v1/get_data_status`; optional `dataset` and `league`; "
        "OpenAPI `x-credits: 1`.",
        "- `get_market_odds`: POST `/v1/get_market_odds`; required `game_id` and `market`; "
        "optional `bookmaker`, `estimate_only`, and `league`; `market` accepts `btts`, "
        "`draw_no_bet`, `double_chance`, `h2h_h1`, `totals_h1`, and `spreads_h1`; "
        "OpenAPI `x-credits: 10`.",
        "- `get_market_odds` closing is the last captured line before the game started. "
        "Its documented prices are American; quote capture times and minutes before start "
        "are returned per book.",
        "- `get_odds` is a distinct endpoint (one `game_id` costs 5 credits; a date costs 10; "
        "season queries cost 2 per match returned). Its response includes American-style "
        "price fields and `close_prob` for no-margin probabilities. The timing documentation "
        "defines closing as the last capture before kickoff; a `final` row with null "
        "`captured_at` has an unknown capture time.",
        "- Sources: [OpenAPI](https://mcp.strikerapi.com/openapi.json), "
        "[get_data_status](https://strikerapi.com/docs/get-data-status), "
        "[get_market_odds](https://strikerapi.com/docs/get-market-odds), "
        "[get_odds](https://strikerapi.com/docs/get-odds), "
        "[timing and rights](https://strikerapi.com/docs/timing-and-rights).",
        "",
        "## Data status",
        "",
    ]
    status = responses.get("get_data_status")
    if status is None:
        lines.append("No successful `get_data_status` response was saved.")
    else:
        lines.append(f"- As of: `{status.get('as_of', 'not reported')}`")
        lines.append("| Dataset | Status | Last updated | Cadence | Known gaps |")
        lines.append("|---|---|---|---|---|")
        for dataset in status.get("datasets", []):
            gaps = "; ".join(dataset.get("known_gaps") or [])
            lines.append(
                f"| {dataset.get('dataset', '')} | {dataset.get('status', '')} | "
                f"{dataset.get('last_updated', '')} | {dataset.get('cadence', '')} | {gaps} |"
            )
        for gap in status.get("known_gaps", []):
            lines.append(f"- Known gap ({gap.get('dataset', 'unspecified')}): {gap.get('gap', '')}")

    market_data = responses.get("get_market_odds")
    lines.extend(["", "## Market odds response", ""])
    if market_data is None:
        lines.append("No successful `get_market_odds` response was saved.")
    else:
        books = market_data.get("books", [])
        lines.append(f"- Returned market: `{market_data.get('market')}`; books: {len(books)}.")
        lines.append("| Bookmaker | Opening | Closing | Opening captured | Closing captured | Minutes before start |")
        lines.append("|---|---|---|---|---|---|")
        for book in books:
            opening = ", ".join(
                f"{item.get('outcome')}={item.get('price')} (point={item.get('point')})"
                for item in book.get("opening", [])
            )
            closing = ", ".join(
                f"{item.get('outcome')}={item.get('price')} (point={item.get('point')})"
                for item in book.get("closing", [])
            )
            lines.append(
                f"| {book.get('bookmaker')} | {opening} | {closing} | "
                f"{book.get('opening_captured_at')} | {book.get('closing_captured_at')} | "
                f"{book.get('minutes_before_start')} |"
            )
        if not books:
            lines.append("The response contained no books for the requested market.")

    lines.extend([
        "",
        "## Need assessment",
        "",
        "| Need | Status | Evidence / limitation |",
        "|---|---|---|",
        "| Data freshness and known gaps | "
        + ("YES" if status is not None else "UNKNOWN")
        + " | `get_data_status` response, if returned. |",
        "| BTTS prices for this fixture | "
        + ("YES" if market_data and market_data.get("books") else ("NO" if market_data else "UNKNOWN"))
        + " | Only `market=btts` was requested. |",
        "| Alternative totals | UNKNOWN | Not requested; `totals_h1` is a separate first-half market. |",
        "| Full-match 1.5 / 2.5 totals | UNKNOWN | This call does not query full-match totals; do not infer absent lines. |",
        "| Bookmaker-specific quote timestamps | "
        + ("YES" if market_data and market_data.get("books") else ("NO" if market_data else "UNKNOWN"))
        + " | Read from returned `opening_captured_at` / `closing_captured_at`. |",
        "| Full-game moneyline / handicap / total prices | UNKNOWN | Not queried; these are returned by `get_odds`. |",
        "",
        "## Observed response field inventory",
        "",
        *_render_field_inventory(responses),
        "",
        "No prices were converted to betting advice; no stakes, payouts, or recommendations were calculated.",
        "",
    ])
    return "\n".join(lines)


def _write_manifest(
    output_dir: Path,
    root: Path,
    selected: Mapping[str, str],
    sample_hash: str,
    ledger: ProbeLedger,
    halt_reason: str | None,
    run_id: str,
    created_at_utc: str,
) -> None:
    """Hash final evidence and write the run manifest and digest."""
    output_hashes = {
        str(path.relative_to(output_dir)): sha256_file(path)
        for path in sorted(output_dir.iterdir())
        if path.is_file() and path.name not in {"manifest.json", "manifest.sha256"}
    }
    manifest = {
        "run_id": run_id,
        "created_at_utc": created_at_utc,
        "mode": "bounded_data_status_and_market_odds_probe",
        "sample_path": f"data/processed/probes/{PILOT_RUN}/{SAMPLE_NAME}",
        "sample_sha256": sample_hash,
        "sample_manifest_sha256": sha256_file(
            root / "data" / "processed" / "probes" / PILOT_RUN / "manifest.json"
        ),
        "selected_game_id": selected.get("provider_game_id"),
        "selected_market": MARKET,
        "max_attempts": MAX_ATTEMPTS,
        "max_credits": MAX_CREDITS,
        "reserved_credits": ledger.estimated_usage,
        "requests_attempted": len(ledger.entries),
        "halt_reason": halt_reason,
        "output_sha256": output_hashes,
    }
    save_json(output_dir / "manifest.json", manifest)
    (output_dir / "manifest.sha256").write_text(
        f"{sha256_file(output_dir / 'manifest.json')}  manifest.json\n",
        encoding="utf-8",
    )


def rebuild_report(root: Path, output_dir: Path) -> None:
    """Regenerate the report offline after verifying every saved artifact."""
    manifest_path = output_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    digest_line = (output_dir / "manifest.sha256").read_text(encoding="utf-8").split()
    if not digest_line or digest_line[0] != sha256_file(manifest_path):
        raise ValueError("Probe manifest digest mismatch")
    for relative_path, expected_hash in manifest["output_sha256"].items():
        path = output_dir / relative_path
        if not path.is_file() or sha256_file(path) != expected_hash:
            raise ValueError(f"Probe output hash mismatch: {relative_path}")

    selected, sample_hash = select_sample_game(root)
    if sample_hash != manifest["sample_sha256"]:
        raise ValueError("Frozen sample hash changed since the probe")

    responses: dict[str, Mapping[str, Any]] = {}
    for sequence, tool in ((1, "get_data_status"), (2, "get_market_odds")):
        response_path = output_dir / f"{sequence:02d}_{tool}_response.json"
        if not response_path.exists():
            continue
        payload = json.loads(response_path.read_text(encoding="utf-8"))
        data = payload.get("data")
        if isinstance(data, Mapping):
            responses[tool] = data
    ledger_data = json.loads((output_dir / "ledger.json").read_text(encoding="utf-8"))
    ledger = ProbeLedger(
        output_dir,
        max_attempts=manifest["max_attempts"],
        max_credits=manifest["max_credits"],
    )
    ledger.entries = ledger_data["entries"]
    ledger.estimated_usage = ledger_data["conservative_estimated_usage"]
    report = _render_report(
        ledger.entries,
        responses,
        selected,
        manifest.get("halt_reason"),
    )
    (output_dir / "findings.md").write_text(report, encoding="utf-8")
    _write_manifest(
        output_dir,
        root,
        selected,
        sample_hash,
        ledger,
        manifest.get("halt_reason"),
        manifest["run_id"],
        manifest["created_at_utc"],
    )


def run_probe(
    root: Path,
    client_factory: Callable[[], StrikerAPIClient] = StrikerAPIClient,
) -> Path:
    """Run at most two authorized calls and persist all probe evidence."""
    selected, sample_hash = select_sample_game(root)
    run_id = datetime.now(UTC).strftime("strikerapi_status_market_odds_%Y%m%dT%H%M%S%fZ")
    output_dir = root / "data" / "processed" / "probes" / run_id
    output_dir.mkdir(parents=True, exist_ok=False)

    ledger = ProbeLedger(output_dir, max_attempts=MAX_ATTEMPTS, max_credits=MAX_CREDITS)
    ledger.persist()
    responses: dict[str, Mapping[str, Any]] = {}
    halt_reason: str | None = None
    requests_plan = [
        ("get_data_status", {"league": "soccer"}, 1),
        (
            "get_market_odds",
            {"game_id": selected["provider_game_id"], "market": MARKET, "league": "soccer"},
            10,
        ),
    ]

    try:
        client = client_factory()
    except (StrikerAPIError, ValueError) as exc:
        halt_reason = f"Client setup failed: {type(exc).__name__}"
        client = None

    if client is not None:
        for tool, body, expected_cost in requests_plan:
            entry = ledger.reserve(tool, body)
            try:
                response = client.call(tool, body)
            except StrikerAPIError as exc:
                ledger.fail(entry, exc)
                failure = {
                    "tool": tool,
                    "error_type": type(exc).__name__,
                    "http_status": exc.status_code if isinstance(exc, StrikerAPIHTTPError) else None,
                    "content_type": exc.content_type if isinstance(exc, StrikerAPIHTTPError) else None,
                    "x-credits-used": exc.credits_used if isinstance(exc, StrikerAPIHTTPError) else None,
                    "x-credits-remaining": (
                        exc.credits_remaining if isinstance(exc, StrikerAPIHTTPError) else None
                    ),
                    "location": exc.location if isinstance(exc, StrikerAPIHTTPError) else None,
                    "sanitized_body_prefix": (
                        exc.body_prefix if isinstance(exc, StrikerAPIHTTPError) else None
                    ),
                }
                save_json(output_dir / f"{entry['sequence']:02d}_{tool}_failure.json", failure)
                halt_reason = f"{tool} failed: {type(exc).__name__}"
                break

            artifact_path = save_response(output_dir, tool, entry["sequence"], response)
            ledger.complete(entry, response, artifact_path)
            data = response.payload.get("data")
            if not isinstance(data, Mapping):
                halt_reason = f"{tool} response schema changed: data is not an object"
                break
            responses[tool] = data

            try:
                reported_cost = int(response.credits_used) if response.credits_used is not None else None
            except (TypeError, ValueError):
                reported_cost = None
            documented_refund = (
                tool == "get_market_odds"
                and reported_cost == 0
                and data.get("books") == []
            )
            if reported_cost != expected_cost and not documented_refund:
                halt_reason = (
                    f"{tool} reported unexpected X-Credits-Used "
                    f"{response.credits_used!r}; expected {expected_cost}"
                )
                break

            try:
                if tool == "get_data_status":
                    validate_data_status(data)
                else:
                    validate_market_odds(data, selected["provider_game_id"], MARKET)
            except ValueError as exc:
                halt_reason = str(exc)
                break

    ledger.persist()
    report = _render_report(ledger.entries, responses, selected, halt_reason)
    (output_dir / "findings.md").write_text(report, encoding="utf-8")

    _write_manifest(
        output_dir,
        root,
        selected,
        sample_hash,
        ledger,
        halt_reason,
        run_id,
        datetime.now(UTC).isoformat(),
    )
    return output_dir


def _assert_hash(path: Path, expected: str | None, label: str) -> str:
    """Verify a saved evidence file against its existing manifest."""
    if not expected or sha256_file(path) != expected:
        raise ValueError(f"Saved evidence hash mismatch: {label}")
    return expected


def _key_values(value: Any, key: str) -> list[Any]:
    """Collect values for a JSON key at any depth."""
    found: list[Any] = []
    if isinstance(value, Mapping):
        for current_key, child in value.items():
            if current_key == key:
                found.append(child)
            found.extend(_key_values(child, key))
    elif isinstance(value, list):
        for child in value:
            found.extend(_key_values(child, key))
    return found


def _season_label(season: Any) -> str:
    """Format a provider season year as a Premier League season label."""
    try:
        year = int(season)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Unsupported list_games season value: {season!r}") from exc
    return f"{year}/{year + 1}"


def collect_offline_evidence(root: Path) -> dict[str, Any]:
    """Verify and summarize saved coverage, get_game, and odds evidence."""
    probes = root / "data" / "processed" / "probes"
    first_dir, second_dir = (probes / run for run in AUDIT_RUNS)
    first_manifest = json.loads((first_dir / "manifest.json").read_text(encoding="utf-8"))
    second_manifest = json.loads((second_dir / "manifest.json").read_text(encoding="utf-8"))
    input_hashes: dict[str, str] = {}
    games_by_season: dict[str, dict[str, Mapping[str, Any]]] = defaultdict(dict)
    page_files: list[Path] = []

    first_entries = first_manifest["ledger"]["entries"]
    first_hashes = {
        entry["saved_artifact"]: entry.get("saved_artifact_sha256")
        for entry in first_entries
        if entry.get("tool") == "list_games"
    }
    page_files.extend(first_dir / f"{index:02d}_list_games_response.json" for index in (1, 2, 3))
    page_files.extend(sorted((second_dir / "inventory_pages").glob("*.json")))

    for path in page_files:
        relative = path.relative_to(root).as_posix()
        if path.parent == first_dir:
            expected = first_hashes.get(relative)
        else:
            expected = second_manifest.get("output_sha256", {}).get(
                path.relative_to(second_dir).as_posix()
            )
        input_hashes[relative] = _assert_hash(path, expected, relative)
        payload = json.loads(path.read_text(encoding="utf-8"))
        data = payload.get("data")
        page_games = data.get("games") if isinstance(data, Mapping) else None
        if not isinstance(page_games, list):
            raise ValueError(f"Saved list_games schema changed: {relative}")
        for game in page_games:
            if not isinstance(game, Mapping) or "game_id" not in game or "season" not in game:
                raise ValueError(f"Saved list_games fixture schema changed: {relative}")
            label = _season_label(game["season"])
            games_by_season[label][str(game["game_id"])] = game
            coverage = game.get("shot_coverage", "__absent__")
            category = (
                "absent" if coverage == "__absent__"
                else "null" if coverage is None
                else str(coverage).lower()
            )

    coverage_summary: dict[str, Any] = {}
    for season in ("2024/2025", "2025/2026", "2026/2027"):
        games = games_by_season.get(season, {})
        counts: Counter[str] = Counter()
        partial_none_xg = Counter()
        for game in games.values():
            coverage = game.get("shot_coverage", "__absent__")
            category = (
                "absent" if coverage == "__absent__"
                else "null" if coverage is None
                else str(coverage).lower()
            )
            if category not in {"full", "partial", "none", "null", "absent"}:
                category = "unknown"
            counts[category] += 1
            if category in {"partial", "none"}:
                partial_none_xg["xg_present" if _key_values(game, "xg") else "xg_missing"] += 1
        coverage_summary[season] = {
            "unique_fixtures": len(games),
            "shot_coverage": {
                category: counts[category]
                for category in ("full", "partial", "none", "null", "absent", "unknown")
            },
            "partial_or_none_xg": dict(partial_none_xg),
            "xg_present_anywhere": sum(
                1 for game in games.values() if _key_values(game, "xg")
            ),
        }

    proof_dir = probes / PROOF_RUN
    proof_paths = [
        proof_dir / f"{sequence:02d}_get_game_response.json"
        for sequence in (4, 5, 6)
    ]
    pilot_dir = probes / PILOT_RUN
    pilot_paths = sorted((pilot_dir / "responses").glob("*_get_game_response.json"))
    pilot_manifest = json.loads((pilot_dir / "manifest.json").read_text(encoding="utf-8"))
    proof_manifest_hashes = second_manifest.get("input_sha256", {})
    get_game_paths = [*pilot_paths, *proof_paths]
    if len(get_game_paths) != 33:
        raise ValueError(f"Expected 33 saved get_game responses; found {len(get_game_paths)}")

    coverage_present = 0
    xg_note_values: list[Any] = []
    box_score_note_values: list[Any] = []
    for path in get_game_paths:
        relative = path.relative_to(root).as_posix()
        if path.parent == proof_dir:
            expected = proof_manifest_hashes.get(relative)
        else:
            expected = pilot_manifest.get("output_sha256", {}).get(
                path.relative_to(pilot_dir).as_posix()
            )
        input_hashes[relative] = _assert_hash(path, expected, relative)
        payload = json.loads(path.read_text(encoding="utf-8"))
        data = payload.get("data")
        if not isinstance(data, Mapping):
            raise ValueError(f"Saved get_game response has no data object: {relative}")
        game = data.get("game")
        if isinstance(game, Mapping) and "shot_coverage" in game:
            coverage_present += 1
        xg_note_values.extend(_key_values(payload, "xg_note"))
        box_score_note_values.extend(_key_values(payload, "box_score_note"))

    inspection_dir = probes / INSPECTION_RUN
    odds_path = inspection_dir / "odds_summary.csv"
    input_hashes[odds_path.relative_to(root).as_posix()] = sha256_file(odds_path)
    odds_by_season: dict[str, dict[str, Any]] = {}
    with odds_path.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            season = _season_label(row["season"])
            summary = odds_by_season.setdefault(
                season,
                {"matches": 0, "book_counts": Counter(), "books": set()},
            )
            summary["matches"] += 1
            summary["book_counts"][int(row["book_count"])] += 1
            summary["books"].update(
                book for book in row["book_names"].split("|") if book
            )
    serialized_odds = {
        season: {
            "matches": item["matches"],
            "book_counts": dict(sorted(item["book_counts"].items())),
            "books": sorted(item["books"], key=str.casefold),
        }
        for season, item in sorted(odds_by_season.items())
    }

    for path in (
        first_dir / "manifest.json",
        second_dir / "manifest.json",
        proof_dir / "manifest.json",
        pilot_dir / "manifest.json",
    ):
        input_hashes[path.relative_to(root).as_posix()] = sha256_file(path)

    return {
        "page_count": len(page_files),
        "coverage_by_season": coverage_summary,
        "list_games_xg_field_present": sum(
            1 for games in games_by_season.values()
            for game in games.values() if _key_values(game, "xg")
        ),
        "get_game_response_count": len(get_game_paths),
        "get_game_shot_coverage_present": coverage_present,
        "xg_note_values": xg_note_values,
        "box_score_note_values": box_score_note_values,
        "odds_by_season": serialized_odds,
        "input_sha256": input_hashes,
    }


def load_line_ratings_context(root: Path, offline: Mapping[str, Any]) -> dict[str, Any]:
    """Verify and load the saved Forest-Brentford fixture and prior BTTS quote."""
    probes = root / "data" / "processed" / "probes"
    pilot_dir = probes / PILOT_RUN
    pilot_manifest_path = pilot_dir / "manifest.json"
    pilot_manifest = json.loads(pilot_manifest_path.read_text(encoding="utf-8"))
    sample_path = pilot_dir / SAMPLE_NAME
    sample_hash = _assert_hash(
        sample_path,
        pilot_manifest.get("output_sha256", {}).get(SAMPLE_NAME),
        SAMPLE_NAME,
    )
    offline_hashes = dict(offline["input_sha256"])
    offline_hashes[sample_path.relative_to(root).as_posix()] = sample_hash
    offline_hashes[pilot_manifest_path.relative_to(root).as_posix()] = sha256_file(
        pilot_manifest_path
    )

    game_path = pilot_dir / "responses" / "01_get_game_response.json"
    game_hash = pilot_manifest.get("output_sha256", {}).get(
        game_path.relative_to(pilot_dir).as_posix()
    )
    offline_hashes[game_path.relative_to(root).as_posix()] = _assert_hash(
        game_path, game_hash, "saved game 740599"
    )
    payload = json.loads(game_path.read_text(encoding="utf-8"))
    data = payload["data"]
    game = data["game"]
    if str(game.get("game_id")) != LINE_RATINGS_GAME_ID:
        raise ValueError("Saved first pilot response is not game 740599")
    if game.get("starts_at") != "2025-08-17T13:00:00.000Z":
        raise ValueError("Saved game kickoff does not match the authorized fixture")

    odds = data.get("odds")
    if not isinstance(odds, list):
        raise ValueError("Saved game 740599 has no odds list")
    selected_odds = next(
        (
            row for row in odds
            if isinstance(row, Mapping)
            and str(row.get("provider", "")).casefold() == "pinnacle"
        ),
        None,
    )
    if selected_odds is None:
        raise ValueError("Pinnacle is not present in the saved odds for game 740599")

    previous_dir = probes / PREVIOUS_MARKET_RUN
    previous_manifest_path = previous_dir / "manifest.json"
    previous_manifest = json.loads(previous_manifest_path.read_text(encoding="utf-8"))
    previous_response_path = previous_dir / "02_get_market_odds_response.json"
    previous_hash = previous_manifest.get("output_sha256", {}).get(
        previous_response_path.name
    )
    offline_hashes[previous_manifest_path.relative_to(root).as_posix()] = sha256_file(
        previous_manifest_path
    )
    offline_hashes[previous_response_path.relative_to(root).as_posix()] = _assert_hash(
        previous_response_path, previous_hash, "saved BTTS quote"
    )
    previous_payload = json.loads(previous_response_path.read_text(encoding="utf-8"))
    previous_data = previous_payload["data"]
    previous_book = next(
        (
            row for row in previous_data.get("books", [])
            if str(row.get("bookmaker", "")).casefold() == "pinnacle"
        ),
        None,
    )
    if previous_book is None:
        raise ValueError("Saved BTTS response has no Pinnacle quote for game 740599")

    return {
        "game_id": LINE_RATINGS_GAME_ID,
        "home_team": game["home"]["name"],
        "away_team": game["away"]["name"],
        "home_team_id": str(game["home"]["team_id"]),
        "away_team_id": str(game["away"]["team_id"]),
        "home_goals": game["home"]["score"],
        "away_goals": game["away"]["score"],
        "kickoff": game["starts_at"],
        "selected_bookmaker": "pinnacle",
        "saved_closing": {
            "home": selected_odds.get("home_ml_close"),
            "draw": selected_odds.get("draw_ml_close"),
            "away": selected_odds.get("away_ml_close"),
        },
        "previous_btts": {
            "captured_at": previous_book.get("closing_captured_at"),
            "minutes_before_start": previous_book.get("minutes_before_start"),
        },
        "offline": dict(offline),
        "input_sha256": offline_hashes,
    }


def validate_line_at_time(data: Mapping[str, Any], context: Mapping[str, Any]) -> None:
    """Validate the documented get_line_at_time response before continuing."""
    _require_keys(
        data,
        {"game", "market", "label", "requested_time", "books", "count"},
        "get_line_at_time",
    )
    game = data["game"]
    if not isinstance(game, Mapping):
        raise ValueError("get_line_at_time response schema changed: game")
    _require_keys(game, {"game_id", "home", "away", "scheduled_start"}, "line game")
    if not all(isinstance(game[key], str) for key in ("game_id", "home", "away")):
        raise ValueError("get_line_at_time response schema changed: game identity")
    if game["scheduled_start"] is not None and not isinstance(game["scheduled_start"], str):
        raise ValueError("get_line_at_time response schema changed: scheduled_start")
    if str(game["game_id"]) != str(context["game_id"]):
        raise ValueError("get_line_at_time response game_id does not match the request")
    if data["market"] != "moneyline" or _parse_utc(
        data["requested_time"]
    ) != _parse_utc(LINE_RATINGS_REQUESTED_AT):
        raise ValueError("get_line_at_time response market/time does not match the request")
    if not isinstance(data["label"], str) or not isinstance(data["count"], (int, float)):
        raise ValueError("get_line_at_time response schema changed: label/count")
    if not isinstance(data["books"], list):
        raise ValueError("get_line_at_time response schema changed: books")
    for book in data["books"]:
        if not isinstance(book, Mapping):
            raise ValueError("get_line_at_time response schema changed: book row")
        _require_keys(
            book,
            {
                "bookmaker", "at_time", "closing", "line_change",
                "implied_probability_change", "same_capture",
            },
            "line book",
        )
        if not isinstance(book["bookmaker"], str) or not isinstance(book["same_capture"], bool):
            raise ValueError("get_line_at_time response schema changed: book identity")
        if book["line_change"] is not None and not isinstance(book["line_change"], (int, float)):
            raise ValueError("get_line_at_time response schema changed: line_change")
        if not isinstance(book["implied_probability_change"], Mapping):
            raise ValueError("get_line_at_time response schema changed: probability change")
        for snapshot, label, minutes_key in (
            (book["at_time"], "at_time", "minutes_before_time"),
            (book["closing"], "closing", "minutes_before_start"),
        ):
            if not isinstance(snapshot, Mapping):
                raise ValueError(f"get_line_at_time response schema changed: {label}")
            _require_keys(
                snapshot,
                {"captured_at", minutes_key, "line", "prices"},
                f"line {label}",
            )
            if not isinstance(snapshot["prices"], Mapping):
                raise ValueError(f"get_line_at_time response schema changed: {label} prices")
            if not isinstance(snapshot["captured_at"], str):
                raise ValueError(f"get_line_at_time response schema changed: {label} timestamp")
            if snapshot["line"] is not None and not isinstance(snapshot["line"], (int, float)):
                raise ValueError(f"get_line_at_time response schema changed: {label} line")
            if any(
                price is not None and not isinstance(price, (int, float))
                for price in snapshot["prices"].values()
            ):
                raise ValueError(f"get_line_at_time response schema changed: {label} prices")
            if (
                isinstance(snapshot[minutes_key], bool)
                or (
                    snapshot[minutes_key] is not None
                    and not isinstance(snapshot[minutes_key], (int, float))
                )
            ):
                raise ValueError(f"get_line_at_time response schema changed: {label} timing")
        if any(
            change is not None and not isinstance(change, (int, float))
            for change in book["implied_probability_change"].values()
        ):
            raise ValueError("get_line_at_time response schema changed: probability change")


def validate_ratings(data: Mapping[str, Any]) -> None:
    """Validate the documented get_ratings response and rating rows."""
    _require_keys(data, {"as_of", "ratings", "count", "method"}, "get_ratings")
    if data["as_of"] is not None and not isinstance(data["as_of"], str):
        raise ValueError("get_ratings response schema changed: as_of")
    if isinstance(data["count"], bool) or not isinstance(data["count"], (int, float)):
        raise ValueError("get_ratings response schema changed: count")
    if not isinstance(data["method"], str):
        raise ValueError("get_ratings response schema changed: method")
    if not isinstance(data["ratings"], list):
        raise ValueError("get_ratings response schema changed: ratings")
    for rating in data["ratings"]:
        if not isinstance(rating, Mapping):
            raise ValueError("get_ratings response schema changed: rating row")
        _require_keys(
            rating,
            {"rank", "team_id", "abbrev", "name", "elo", "last_game"},
            "rating",
        )
        if (
            isinstance(rating["rank"], bool)
            or not isinstance(rating["rank"], (int, float))
            or not isinstance(rating["elo"], (int, float))
            or not all(
                isinstance(rating[key], str)
                for key in ("team_id", "abbrev", "name", "last_game")
            )
        ):
            raise ValueError("get_ratings response schema changed: rating field types")


def execute_line_ratings_requests(
    output_dir: Path,
    client: StrikerAPIClient,
    context: Mapping[str, Any],
    ledger: ProbeLedger,
    existing_responses: Mapping[str, Mapping[str, Any]] | None = None,
) -> tuple[dict[str, Mapping[str, Any]], str | None]:
    """Execute the three pre-authorized calls, stopping on any failure or drift."""
    plan = [
        (
            "get_line_at_time",
            {
                "game_id": str(context["game_id"]),
                "market": "moneyline",
                "at": LINE_RATINGS_REQUESTED_AT,
                "bookmaker": str(context["selected_bookmaker"]),
                "league": "soccer",
            },
            5,
        ),
        *[
            (
                "get_ratings",
                {"date": date, "league": "soccer", "limit": 50},
                2,
            )
            for date in LINE_RATINGS_DATES
        ],
    ]
    responses: dict[str, Mapping[str, Any]] = dict(existing_responses or {})
    if "get_line_at_time:1" in responses:
        plan = plan[1:]
    halt_reason: str | None = None
    for tool, body, expected_cost in plan:
        try:
            entry = ledger.reserve(tool, body)
        except RuntimeError as exc:
            halt_reason = f"Stopped before {tool}: {exc}"
            break
        try:
            response = client.call(tool, body)
        except StrikerAPIError as exc:
            ledger.fail(entry, exc)
            failure = {
                "tool": tool,
                "error_type": type(exc).__name__,
                "http_status": exc.status_code if isinstance(exc, StrikerAPIHTTPError) else None,
                "content_type": exc.content_type if isinstance(exc, StrikerAPIHTTPError) else None,
                "x-credits-used": exc.credits_used if isinstance(exc, StrikerAPIHTTPError) else None,
                "x-credits-remaining": (
                    exc.credits_remaining if isinstance(exc, StrikerAPIHTTPError) else None
                ),
                "location": exc.location if isinstance(exc, StrikerAPIHTTPError) else None,
                "sanitized_body_prefix": (
                    exc.body_prefix if isinstance(exc, StrikerAPIHTTPError) else None
                ),
            }
            save_json(output_dir / f"{entry['sequence']:02d}_{tool}_failure.json", failure)
            halt_reason = f"{tool} failed: {type(exc).__name__}"
            break

        artifact_path = save_response(output_dir, tool, entry["sequence"], response)
        ledger.complete(entry, response, artifact_path)
        data = response.payload.get("data")
        if not isinstance(data, Mapping):
            halt_reason = f"{tool} response schema changed: data is not an object"
            break
        responses[f"{tool}:{entry['sequence']}"] = data

        try:
            reported_cost = int(response.credits_used) if response.credits_used is not None else None
        except (TypeError, ValueError):
            reported_cost = None
        documented_refund = (
            tool == "get_line_at_time"
            and reported_cost == 0
            and data.get("books") == []
        )
        if reported_cost != expected_cost and not documented_refund:
            halt_reason = (
                f"{tool} reported unexpected X-Credits-Used "
                f"{response.credits_used!r}; expected {expected_cost}"
            )
            break

        try:
            if tool == "get_line_at_time":
                validate_line_at_time(data, context)
            else:
                validate_ratings(data)
        except ValueError as exc:
            halt_reason = str(exc)
            break
    ledger.persist()
    return responses, halt_reason


def _load_resumed_line_call(
    root: Path,
    prior_dir: Path,
    context: dict[str, Any],
) -> tuple[Mapping[str, Any], dict[str, Any]]:
    """Verify a completed first call for continuation without repeating it."""
    manifest_path = prior_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    digest_line = (prior_dir / "manifest.sha256").read_text(encoding="utf-8").split()
    if not digest_line or digest_line[0] != sha256_file(manifest_path):
        raise ValueError("Prior line-at-time manifest digest mismatch")
    for relative_path, expected in manifest.get("output_sha256", {}).items():
        path = prior_dir / relative_path
        if not path.is_file() or sha256_file(path) != expected:
            raise ValueError(f"Prior line-at-time output hash mismatch: {relative_path}")

    ledger_path = prior_dir / "ledger.json"
    ledger_data = json.loads(ledger_path.read_text(encoding="utf-8"))
    entries = ledger_data.get("entries")
    if not isinstance(entries, list) or len(entries) != 1:
        raise ValueError("Prior run must contain exactly one completed line-at-time call")
    entry = dict(entries[0])
    expected_body = {
        "game_id": LINE_RATINGS_GAME_ID,
        "market": "moneyline",
        "at": LINE_RATINGS_REQUESTED_AT,
        "bookmaker": "pinnacle",
        "league": "soccer",
    }
    if (
        entry.get("tool") != "get_line_at_time"
        or entry.get("body") != expected_body
        or entry.get("attempt_status") != "completed"
        or entry.get("reported_credits_used") != "5"
    ):
        raise ValueError("Prior run is not the expected successful line-at-time attempt")

    response_path = prior_dir / "01_get_line_at_time_response.json"
    headers_path = prior_dir / "01_get_line_at_time_headers.json"
    response_hash = manifest.get("output_sha256", {}).get(response_path.name)
    header_hash = manifest.get("output_sha256", {}).get(headers_path.name)
    _assert_hash(response_path, response_hash, "prior line-at-time response")
    _assert_hash(headers_path, header_hash, "prior line-at-time headers")
    headers = json.loads(headers_path.read_text(encoding="utf-8"))
    if headers.get("x-credits-used") != "5":
        raise ValueError("Prior line-at-time response has unexpected credit usage")
    payload = json.loads(response_path.read_text(encoding="utf-8"))
    data = payload.get("data")
    if not isinstance(data, Mapping):
        raise ValueError("Prior line-at-time response has no data object")
    validate_line_at_time(data, context)

    for path in (manifest_path, response_path, headers_path, prior_dir / "manifest.sha256"):
        context["input_sha256"][path.relative_to(root).as_posix()] = sha256_file(path)
    context["resume_note"] = (
        "The first live response was reused after correcting ISO timestamp comparison "
        "to accept equivalent UTC forms (`Z` and `.000Z`). It was not retried."
    )
    return data, entry


def _parse_utc(value: Any) -> datetime | None:
    """Parse an ISO timestamp with an explicit UTC or numeric offset."""
    if not isinstance(value, str):
        return None
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return None
    if parsed.tzinfo is None:
        return None
    return parsed.astimezone(UTC)


def _rating_for_team(data: Mapping[str, Any] | None, team_id: str) -> Mapping[str, Any] | None:
    """Find a rating row by provider team ID."""
    if data is None:
        return None
    return next(
        (
            row for row in data.get("ratings", [])
            if isinstance(row, Mapping) and str(row.get("team_id")) == team_id
        ),
        None,
    )


def _render_line_ratings_report(
    entries: list[dict[str, Any]],
    responses: Mapping[str, Mapping[str, Any]],
    context: Mapping[str, Any],
    halt_reason: str | None,
) -> str:
    """Render the offline evidence, contract, calls, and pilot findings."""
    offline = context["offline"]
    line_data = responses.get("get_line_at_time:1")
    ratings_before = responses.get("get_ratings:2")
    ratings_after = responses.get("get_ratings:3")
    line_book = None
    if line_data is not None:
        line_book = next(
            (
                row for row in line_data.get("books", [])
                if str(row.get("bookmaker", "")).casefold()
                == str(context["selected_bookmaker"]).casefold()
            ),
            None,
        )
    capture = line_book.get("at_time") if isinstance(line_book, Mapping) else None
    closing = line_book.get("closing") if isinstance(line_book, Mapping) else None
    kickoff = _parse_utc(context["kickoff"])
    capture_time = _parse_utc(capture.get("captured_at")) if isinstance(capture, Mapping) else None
    minutes_before_start = (
        (kickoff - capture_time).total_seconds() / 60
        if kickoff is not None and capture_time is not None
        else None
    )
    previous_capture = context["previous_btts"]
    previous_minutes = previous_capture.get("minutes_before_start")
    earlier_than_previous = (
        minutes_before_start > float(previous_minutes)
        if minutes_before_start is not None and previous_minutes is not None
        else None
    )

    ratings_by_date = {
        "2025-08-16": ratings_before,
        "2025-08-18": ratings_after,
    }
    team_rows: dict[str, dict[str, Mapping[str, Any] | None]] = {}
    for name_key in ("home_team", "away_team"):
        team_id = str(context[f"{name_key}_id"])
        team_rows[name_key] = {
            date: _rating_for_team(data, team_id)
            for date, data in ratings_by_date.items()
        }
    before_as_of = ratings_before.get("as_of") if ratings_before else None
    after_as_of = ratings_after.get("as_of") if ratings_after else None
    pre_match_available = (
        ratings_before is not None
        and all(
            team_rows[key]["2025-08-16"] is not None
            and (
                team_rows[key]["2025-08-16"].get("last_game") is None
                or str(team_rows[key]["2025-08-16"]["last_game"]) < "2025-08-17"
            )
            for key in ("home_team", "away_team")
        )
        and before_as_of is not None
        and str(before_as_of) <= "2025-08-16"
    )
    result_in_after = (
        ratings_after is not None
        and all(
            team_rows[key]["2025-08-18"] is not None
            and str(team_rows[key]["2025-08-18"].get("last_game")) == "2025-08-17"
            for key in ("home_team", "away_team")
        )
    )
    if result_in_after:
        elo_changed = any(
            team_rows[key]["2025-08-16"] is not None
            and team_rows[key]["2025-08-18"] is not None
            and team_rows[key]["2025-08-16"].get("elo")
            != team_rows[key]["2025-08-18"].get("elo")
            for key in ("home_team", "away_team")
        )
        result_evidence = (
            "Yes: both teams' `last_game` is 2025-08-17"
            + (" and at least one Elo value changed." if elo_changed else ".")
        )
    else:
        result_evidence = "Not established by the returned `last_game` values."

    calls = [
        f"| {entry['sequence']} | `{entry['tool']}` | `{entry['attempt_status']}` | "
        f"{entry.get('reported_credits_used', 'not reported')} | "
        f"{entry.get('reported_credits_remaining', 'not reported')} |"
        for entry in entries
    ]
    reserved = sum(int(entry["documented_cost"]) for entry in entries)
    actual_used = 0
    for entry in entries:
        try:
            actual_used += int(entry["reported_credits_used"])
        except (KeyError, TypeError, ValueError):
            continue
    latest_balance = next(
        (
            entry["reported_credits_remaining"]
            for entry in reversed(entries)
            if entry.get("reported_credits_remaining") is not None
        ),
        "not reported",
    )
    lines = [
        "# StrikerAPI line-at-time and ratings probe",
        "",
        f"- Fixture: `{context['game_id']}` — {context['home_team']} "
        f"{context['home_goals']}-{context['away_goals']} {context['away_team']}",
        f"- Kickoff: `{context['kickoff']}`; selected bookmaker: `{context['selected_bookmaker']}`.",
        f"- Requests attempted: {len(entries)} / {LINE_RATINGS_ATTEMPTS}; "
        f"reserved credits: {reserved} / {LINE_RATINGS_CREDITS}; actual reported credits: {actual_used}.",
        f"- Latest reported balance: {latest_balance}; stop reason: "
        f"{halt_reason or 'authorized calls completed'}.",
        "",
        "## Phase 1 — Offline coverage evidence",
        "",
        f"Verified {offline['page_count']} saved list_games pages and "
        f"{offline['get_game_response_count']} saved get_game response hashes.",
        "",
        "| Season | Unique fixtures | Full | Partial | None | Null | Absent | xG in list_games |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for season, item in offline["coverage_by_season"].items():
        counts = item["shot_coverage"]
        lines.append(
            f"| {season} | {item['unique_fixtures']} | {counts['full']} | "
            f"{counts['partial']} | {counts['none']} | {counts['null']} | "
            f"{counts['absent']} | {item['xg_present_anywhere']} |"
        )
    lines.extend([
        "",
        "No partial/none list_games rows were present, so xG omission conditional on "
        "partial/none coverage is not testable. `home.xg`/`away.xg` values were not "
        "present in the saved list_games fixture rows.",
        f"`game.shot_coverage` was present in {offline['get_game_shot_coverage_present']} "
        f"of {offline['get_game_response_count']} get_game responses. The OpenAPI "
        "description says get_game returns this game-level field; this is a direct "
        "contract-versus-payload discrepancy, with no explanation inferred.",
        f"`xg_note` values across the 33 responses: "
        f"{json.dumps(offline['xg_note_values'], ensure_ascii=False) if offline['xg_note_values'] else 'absent in all 33'}.",
        f"`box_score_note` values across the 33 responses: "
        f"{json.dumps(offline['box_score_note_values'], ensure_ascii=False) if offline['box_score_note_values'] else 'absent in all 33'}.",
        "",
        "Book counts and names from the saved 33-match odds summary:",
        "",
        "| Season | Matches | Books per match | Distinct bookmaker names |",
        "|---|---:|---|---|",
    ])
    for season, item in offline["odds_by_season"].items():
        count_text = ", ".join(
            f"{count} books: {n} match{'es' if n != 1 else ''}"
            for count, n in item["book_counts"].items()
        )
        lines.append(
            f"| {season} | {item['matches']} | {count_text} | "
            f"{', '.join(item['books'])} |"
        )
    lines.extend([
        "",
        "## Phase 2 — Public contract",
        "",
        "- `get_line_at_time`: POST `/v1/get_line_at_time`; required "
        "`game_id`, `market`, and `at`; optional `bookmaker`, `player_id`, `line`, "
        "`estimate_only`, and `league`. This request uses `market=moneyline`, "
        "`bookmaker=pinnacle`, and `at=2025-08-16T13:00:00Z`. Cost is 5 credits; "
        "`estimate_only=true` is available and does not charge.",
        "- `at` is ISO 8601 with an explicit timezone; `Z` denotes UTC. For each book, "
        "the at-time quote is its last capture at or before the requested moment. "
        "Closing is the last captured line before kickoff. A time before the first "
        "capture is refunded.",
        "- `get_ratings`: POST `/v1/get_ratings`; optional `date` (`YYYY-MM-DD`), "
        "`limit` (1–200, default 50), and `league` (default `soccer`). Cost is 2 credits. "
        "The endpoint has no documented `estimate_only` parameter. `date` is described "
        "as ratings 'as of this day'; contract text does not define whether matches on "
        "that date are included. `as_of` is the response's snapshot date; docs do not "
        "specify a within-day cutoff.",
        "- Rating method documented for soccer: Elo from every final match in the "
        "competition, K=20, home advantage 60 points (none at neutral venues), scaled "
        "by goal difference, regressed one fifth toward 1500.",
        "- Sources: [OpenAPI](https://mcp.strikerapi.com/openapi.json), "
        "[get_line_at_time](https://strikerapi.com/docs/get-line-at-time), "
        "[get_ratings](https://strikerapi.com/docs/get-ratings).",
        "",
        "## Phase 3 — Authenticated attempts",
        "",
        "| # | Tool | Ledger status | X-Credits-Used | X-Credits-Remaining |",
        "|---:|---|---|---:|---:|",
        *(calls or ["| — | No request attempted | — | — | — |"]),
        "",
        "Each call was reserved and persisted before execution. Successful response "
        "headers are saved in the numbered `*_headers.json` artifacts.",
        "",
    ])
    if context.get("resume_note"):
        lines.extend([context["resume_note"], ""])
    lines.extend(["## Phase 4 — Results", ""])

    if line_data is None:
        lines.append("No successful `get_line_at_time` response was saved.")
    elif line_book is None:
        lines.append("The response contained no Pinnacle book at the requested time.")
    elif capture is None:
        lines.append("The response had no at-time capture for Pinnacle.")
    else:
        lines.extend([
            f"- Returned market: `{line_data.get('market')}`; quote capture: "
            f"`{capture.get('captured_at')}`.",
            f"- API `minutes_before_time`: `{capture.get('minutes_before_time')}`; "
            f"computed minutes before kickoff: "
            f"`{minutes_before_start:.1f}`." if minutes_before_start is not None
            else "- Computed minutes before kickoff: unavailable (missing or invalid timestamp).",
            f"- Earlier than saved 34.4-minute BTTS capture: "
            f"{'YES' if earlier_than_previous else 'NO' if earlier_than_previous is False else 'UNKNOWN'} "
            f"(prior capture `{previous_capture.get('captured_at')}`).",
            "- Prices are returned as numeric market prices; the line-at-time OpenAPI "
            "schema does not label their price convention. The saved get_game prices "
            "use American-style odds.",
            "",
            "| Outcome | Saved get_game Pinnacle close | New API closing line | Requested-time line |",
            "|---|---:|---:|---:|",
        ])
        for outcome in ("home", "draw", "away"):
            lines.append(
                f"| {outcome} | {context['saved_closing'].get(outcome)} | "
                f"{closing.get('prices', {}).get(outcome) if isinstance(closing, Mapping) else None} | "
                f"{capture.get('prices', {}).get(outcome)} |"
            )
        lines.extend([
            "",
            "The side-by-side rows compare Pinnacle prices only; the two providers' "
            "quotes are not merged or averaged.",
        ])

    lines.extend([
        "",
        f"Ratings response `as_of`: 2025-08-16 request → `{before_as_of}`; "
        f"2025-08-18 request → `{after_as_of}`.",
        "",
        "| Team | ID | 2025-08-16 Elo | Last game | 2025-08-18 Elo | Last game | Change |",
        "|---|---:|---:|---|---:|---|---:|",
    ])
    for name_key in ("home_team", "away_team"):
        before = team_rows[name_key]["2025-08-16"]
        after = team_rows[name_key]["2025-08-18"]
        change = (
            float(after["elo"]) - float(before["elo"])
            if before is not None and after is not None
            else None
        )
        lines.append(
            f"| {context[name_key]} | {context[f'{name_key}_id']} | "
            f"{before.get('elo') if before else 'not returned'} | "
            f"{before.get('last_game') if before else 'not returned'} | "
            f"{after.get('elo') if after else 'not returned'} | "
            f"{after.get('last_game') if after else 'not returned'} | "
            f"{change if change is not None else 'not available'} |"
        )
    lines.extend([
        "",
        f"Forest's saved result was {context['home_goals']}-{context['away_goals']}. "
        f"Evidence that the 2025-08-18 ratings reflect it: {result_evidence} "
        "This is one fixture and cannot establish date semantics for every date.",
        "",
        "## Need assessment",
        "",
        "| Need | Status | Evidence | Gap |",
        "|---|---|---|---|",
        "| Benchmark line at a chosen time before kickoff | "
        + ("YES" if capture is not None and minutes_before_start and minutes_before_start > 0 else "UNKNOWN")
        + " | Saved quote at the requested moment, if returned. | Single fixture; market archive coverage may vary. |",
        "| Point-in-time Elo before a match | "
        + ("YES" if pre_match_available else "UNKNOWN")
        + " | 2025-08-16 snapshot and team rows, if returned. | Only one fixture; same-day inclusion remains undocumented. |",
        "| Shot_coverage flag available (list_games / get_game) | PARTIAL | "
        + f"Absent from all list_games rows and {offline['get_game_response_count']} saved get_game payloads; "
        "OpenAPI describes it for get_game. | Contract/payload discrepancy; observed coverage unknown. |",
        "| xG provenance or note text | UNKNOWN | "
        + ("No `xg_note` or `box_score_note` in the 33 saved responses." if not offline["xg_note_values"] and not offline["box_score_note_values"] else "Some note fields were observed; see above.")
        + " | Model provenance, cutoff, and historical recomputation are undocumented by this sample. |",
        "",
        "## Unresolved questions",
        "",
        "- What model/version produced xG, and what is its training-data provenance?",
        "- What is the effective xG event cutoff for an in-progress or completed match?",
        "- Is historical xG recomputed when the provider changes its model or data?",
        "- Does `get_ratings.date` include matches played on that date, and what exact "
        "within-day cutoff does `as_of` represent?",
        "",
        "## Saved artifacts and input verification",
        "",
        f"Input files verified or hashed: {len(context['input_sha256'])}. Final output "
        "hashes are recorded in `manifest.json`; earlier audit and probe evidence was "
        "read-only and not rewritten.",
        "",
    ])
    return "\n".join(lines)


def run_line_ratings_probe(
    root: Path,
    client_factory: Callable[[], StrikerAPIClient] = StrikerAPIClient,
    resume_from: Path | None = None,
) -> Path:
    """Run or safely continue the bounded probe in a new directory."""
    offline = collect_offline_evidence(root)
    context = load_line_ratings_context(root, offline)
    resumed_data: Mapping[str, Any] | None = None
    resumed_entry: dict[str, Any] | None = None
    if resume_from is not None:
        prior_dir = resume_from if resume_from.is_absolute() else root / resume_from
        resumed_data, resumed_entry = _load_resumed_line_call(root, prior_dir, context)

    run_id = datetime.now(UTC).strftime(f"{LINE_RATINGS_RUN_PREFIX}%Y%m%dT%H%M%S%fZ")
    output_dir = root / "data" / "processed" / "probes" / run_id
    output_dir.mkdir(parents=True, exist_ok=False)
    ledger = ProbeLedger(
        output_dir,
        max_attempts=LINE_RATINGS_ATTEMPTS,
        max_credits=LINE_RATINGS_CREDITS,
    )
    existing_responses: dict[str, Mapping[str, Any]] = {}
    if resumed_data is not None and resumed_entry is not None and resume_from is not None:
        prior_dir = resume_from if resume_from.is_absolute() else root / resume_from
        for filename in (
            "01_get_line_at_time_response.json",
            "01_get_line_at_time_headers.json",
        ):
            (output_dir / filename).write_bytes((prior_dir / filename).read_bytes())
        resumed_entry["source_artifact"] = resumed_entry.get("saved_artifact")
        resumed_entry["saved_artifact"] = (
            output_dir / "01_get_line_at_time_response.json"
        ).relative_to(root).as_posix()
        ledger.entries = [resumed_entry]
        ledger.estimated_usage = int(resumed_entry["documented_cost"])
        existing_responses["get_line_at_time:1"] = resumed_data
    ledger.persist()

    responses: dict[str, Mapping[str, Any]] = {}
    halt_reason: str | None = None
    try:
        client = client_factory()
    except (StrikerAPIError, ValueError) as exc:
        client = None
        halt_reason = f"Client setup failed: {type(exc).__name__}"
    if client is not None:
        responses, halt_reason = execute_line_ratings_requests(
            output_dir, client, context, ledger, existing_responses
        )

    report = _render_line_ratings_report(
        ledger.entries, responses, context, halt_reason
    )
    (output_dir / "findings.md").write_text(report, encoding="utf-8")
    output_hashes = {
        path.name: sha256_file(path)
        for path in sorted(output_dir.iterdir())
        if path.is_file() and path.name not in {"manifest.json", "manifest.sha256"}
    }
    manifest = {
        "run_id": run_id,
        "created_at_utc": datetime.now(UTC).isoformat(),
        "mode": "bounded_line_at_time_and_ratings_probe",
        "game_id": context["game_id"],
        "bookmaker": context["selected_bookmaker"],
        "max_attempts": LINE_RATINGS_ATTEMPTS,
        "max_credits": LINE_RATINGS_CREDITS,
        "reserved_credits": ledger.estimated_usage,
        "requests_attempted": len(ledger.entries),
        "halt_reason": halt_reason,
        "resumed_from": (
            str((resume_from if resume_from.is_absolute() else root / resume_from).relative_to(root))
            if resume_from is not None
            else None
        ),
        "input_sha256": context["input_sha256"],
        "output_sha256": output_hashes,
    }
    save_json(output_dir / "manifest.json", manifest)
    (output_dir / "manifest.sha256").write_text(
        f"{sha256_file(output_dir / 'manifest.json')}  manifest.json\n",
        encoding="utf-8",
    )
    return output_dir


def main() -> int:
    """Execute the bounded probe from the repository root."""
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--line-ratings",
        action="store_true",
        help="run the separate 3-attempt, 9-credit line-at-time and ratings probe",
    )
    parser.add_argument(
        "--resume-line-ratings",
        type=Path,
        help="continue ratings calls from a saved line-at-time-only run without repeating it",
    )
    parser.add_argument(
        "--rebuild-report",
        type=Path,
        help="rebuild findings from a saved run directory without network access",
    )
    args = parser.parse_args()
    if args.rebuild_report is not None:
        output_dir = args.rebuild_report
        if not output_dir.is_absolute():
            output_dir = root / output_dir
        rebuild_report(root, output_dir)
        print(output_dir)
    elif args.resume_line_ratings is not None:
        print(run_line_ratings_probe(root, resume_from=args.resume_line_ratings))
    elif args.line_ratings:
        print(run_line_ratings_probe(root))
    else:
        print(run_probe(root))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
