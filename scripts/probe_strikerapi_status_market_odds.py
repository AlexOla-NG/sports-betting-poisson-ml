#!/usr/bin/env python3
"""Run the bounded StrikerAPI data-status and market-odds probe.

The probe uses only the existing client and persisted credit ledger. It reads
the frozen xG-pilot sample, makes at most two requests, and writes evidence to
a new directory without touching canonical data or prior probe artifacts.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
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


def main() -> int:
    """Execute the bounded probe from the repository root."""
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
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
    else:
        print(run_probe(root))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
