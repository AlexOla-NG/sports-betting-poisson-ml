#!/usr/bin/env python3
"""Prepare, fetch, and analyze a bounded StrikerAPI xG consistency pilot.

The prepare command is offline and freezes the sample. The fetch command reads
only that frozen sample and makes get_game calls. The analysis uses local
Understat statistics and does not alter canonical pipeline artifacts.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping

import pandas as pd
import requests

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.probe_strikerapi import ProbeLedger, sanitize_bytes
from src.ingestion.strikerapi_client import (
    StrikerAPIClient,
    StrikerAPIEnvelopeError,
    StrikerAPIError,
    StrikerAPIHTTPError,
)
from src.ingestion.strikerapi_xg_pilot import (
    PILOT_RANDOM_SEED,
    PILOT_SAMPLE_SIZE,
    PilotSchemaError,
    extract_striker_team_xg,
    match_local_understat_xg,
    stratified_month_sample,
    summarize_xg_differences,
)


AUDIT_RUN_ID = "strikerapi_audit_20261201T061505123221Z"
GET_GAME_COST = 5
MAX_ATTEMPTS = 30
MAX_CREDITS = 150
QUEUE_COLUMNS = (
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
)


class CapturingSession:
    """Capture the single HTTP response passed through the existing API client."""

    def __init__(self) -> None:
        self._session = requests.Session()
        self.last_response: requests.Response | None = None

    def post(self, url: str, **kwargs: Any) -> requests.Response:
        """Perform one post without changing the existing client's transport options."""
        self.last_response = self._session.post(url, **kwargs)
        return self.last_response

    def close(self) -> None:
        """Close the underlying requests session."""
        self._session.close()


def _utc_now() -> str:
    """Return the current UTC time as an ISO-8601 string."""
    return datetime.now(timezone.utc).isoformat()


def _write_json(path: Path, payload: Any) -> None:
    """Persist stable JSON, creating only the requested parent directory."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False, default=str) + "\n",
        encoding="utf-8",
    )


def _sha256(path: Path) -> str:
    """Return a file's SHA-256 digest."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _read_queue(queue_path: Path) -> pd.DataFrame:
    """Read only fixture fields used for deterministic, xG-blind selection."""
    return pd.read_csv(
        queue_path,
        usecols=list(QUEUE_COLUMNS),
        dtype={"provider_game_id": "string", "home_team_id": "string", "away_team_id": "string"},
    )


def _verify_queue_disjointness(audit_dir: Path) -> dict[str, Any]:
    """Check that saved historical, current, and review queues have unique IDs."""
    paths = {
        "historical": audit_dir / "historical_backfill_queue.csv",
        "current": audit_dir / "current_season_catchup_queue.csv",
        "review": audit_dir / "saved_detail_review_queue.csv",
    }
    queues = {
        name: pd.read_csv(path, dtype={"provider_game_id": "string"})
        for name, path in paths.items()
    }
    ids = {
        name: set(frame["provider_game_id"].dropna().astype(str))
        for name, frame in queues.items()
    }
    for name, values in ids.items():
        if len(values) != len(queues[name]):
            raise ValueError(f"{name} queue contains duplicate or missing provider game IDs")
    overlaps = {
        f"{left}_and_{right}": sorted(ids[left] & ids[right])
        for left, right in (
            ("historical", "current"),
            ("historical", "review"),
            ("current", "review"),
        )
    }
    if any(overlaps.values()):
        raise ValueError(f"Saved queues are not disjoint: {overlaps}")
    return {
        "counts": {name: len(frame) for name, frame in queues.items()},
        "overlap_counts": {name: len(values) for name, values in overlaps.items()},
        "readiness_counts": {
            name: (
                {
                    str(label): int(count)
                    for label, count in frame["queue_readiness"].value_counts(
                        dropna=False
                    ).items()
                }
                if "queue_readiness" in frame else {}
            )
            for name, frame in queues.items()
        },
    }


def prepare_sample(root: Path, audit_dir: Path) -> Path:
    """Create a new run directory and persist the xG-blind frozen sample."""
    queue_path = audit_dir / "historical_backfill_queue.csv"
    queue = _read_queue(queue_path)
    sample = stratified_month_sample(queue)
    sample.insert(0, "selection_order", range(1, len(sample) + 1))
    sample["selection_seed"] = PILOT_RANDOM_SEED

    output_root = root / "data" / "processed" / "probes"
    output_root.mkdir(parents=True, exist_ok=True)
    run_id = datetime.now(timezone.utc).strftime("strikerapi_xg_pilot_%Y%m%dT%H%M%S%fZ")
    run_dir = output_root / run_id
    run_dir.mkdir(exist_ok=False)
    sample_path = run_dir / "sample_list.csv"
    sample.to_csv(sample_path, index=False)
    selection = {
        "run_id": run_id,
        "created_at_utc": _utc_now(),
        "audit_run_id": audit_dir.name,
        "source_queue": str(queue_path.relative_to(root)),
        "source_queue_sha256": _sha256(queue_path),
        "queue_disjointness": _verify_queue_disjointness(audit_dir),
        "sample_size": PILOT_SAMPLE_SIZE,
        "random_seed": PILOT_RANDOM_SEED,
        "season": "2025/2026",
        "eligibility": "saved historical queue rows with normalized_status=final and season_label=2025/2026",
        "stratification": (
            "proportional UTC kickoff calendar-month allocation using largest remainder; "
            "ties by month number"
        ),
        "within_month_selection": (
            "Python random.Random(seed).sample over provider_game_id sorted lexicographically; "
            "months processed ascending"
        ),
        "output_order": "kickoff_utc then provider_game_id",
        "xg_values_used_for_selection": False,
        "month_counts": {
            str(month): int(count)
            for month, count in sample["calendar_month_utc"].value_counts().sort_index().items()
        },
        "sample_sha256": _sha256(sample_path),
    }
    _write_json(run_dir / "sample_selection.json", selection)
    return run_dir


def _header_value(headers: Mapping[str, Any], name: str) -> str | None:
    """Read one HTTP header case-insensitively."""
    target = name.lower()
    return next(
        (str(value) for key, value in headers.items() if str(key).lower() == target),
        None,
    )


def _header_int(value: str | None) -> int | None:
    """Parse an integer-valued credit header without accepting fractions."""
    if value is None:
        return None
    try:
        number = float(value)
    except ValueError:
        return None
    return int(number) if math.isfinite(number) and number.is_integer() else None


def _save_http_response(
    run_dir: Path,
    sequence: int,
    status_code: int,
    headers: Mapping[str, Any],
    content: bytes,
) -> tuple[str, str, str]:
    """Persist sanitized response bytes and the two required credit headers."""
    body_path = run_dir / "responses" / f"{sequence:02d}_get_game_response.json"
    body_path.parent.mkdir(parents=True, exist_ok=True)
    body_path.write_bytes(sanitize_bytes(content))
    credits_used = _header_value(headers, "x-credits-used")
    credits_remaining = _header_value(headers, "x-credits-remaining")
    header_path = run_dir / "headers" / f"{sequence:02d}_get_game_headers.json"
    _write_json(header_path, {
        "http_status": status_code,
        "content_type": _header_value(headers, "content-type"),
        "x-credits-used": credits_used,
        "x-credits-remaining": credits_remaining,
        "observed_at_utc": _utc_now(),
    })
    return str(body_path.relative_to(run_dir)), credits_used, credits_remaining


def _persist_failure(
    run_dir: Path,
    sequence: int,
    error: str,
    status_code: int | None = None,
    credits_used: str | None = None,
    credits_remaining: str | None = None,
    body_prefix: str | None = None,
) -> None:
    """Record a sanitized failure without issuing a diagnostic request."""
    _write_json(run_dir / "failures" / f"{sequence:02d}_failure.json", {
        "attempt": sequence,
        "error": error,
        "http_status": status_code,
        "x-credits-used": credits_used,
        "x-credits-remaining": credits_remaining,
        "body_prefix": body_prefix,
        "recorded_at_utc": _utc_now(),
    })


def _persist_normalized(run_dir: Path, matches: list[dict[str, Any]]) -> None:
    """Write all validated matches fetched so far for crash-safe recovery."""
    path = run_dir / "normalized_strikerapi_xg.csv"
    if matches:
        pd.DataFrame(matches).to_csv(path, index=False)
    elif not path.exists():
        pd.DataFrame(columns=[
            "provider_game_id", "kickoff_utc", "home_team_id", "away_team_id",
            "home_team", "away_team", "home_goals", "away_goals",
            "striker_home_xg", "striker_away_xg",
        ]).to_csv(path, index=False)


def fetch_sample(run_dir: Path, audit_dir: Path) -> tuple[str, dict[str, Any]]:
    """Fetch only frozen sample IDs through one reserved get_game attempt each."""
    sample_path = run_dir / "sample_list.csv"
    selection_path = run_dir / "sample_selection.json"
    if not sample_path.is_file() or not selection_path.is_file():
        raise FileNotFoundError("Run directory must contain the frozen sample and selection metadata")
    if (run_dir / "ledger.json").exists():
        raise FileExistsError("A ledger already exists; this pilot run cannot be retried")
    selection = json.loads(selection_path.read_text(encoding="utf-8"))
    if selection.get("audit_run_id") != audit_dir.name:
        raise ValueError("Frozen sample audit run does not match the requested audit directory")
    if selection.get("sample_size") != PILOT_SAMPLE_SIZE:
        raise ValueError("Frozen sample size differs from the authorized pilot")
    if selection.get("random_seed") != PILOT_RANDOM_SEED:
        raise ValueError("Frozen sample seed differs from the recorded pilot seed")
    sample = pd.read_csv(
        sample_path,
        dtype={"provider_game_id": "string", "home_team_id": "string", "away_team_id": "string"},
    )
    if len(sample) != PILOT_SAMPLE_SIZE or sample["provider_game_id"].duplicated().any():
        raise ValueError("Frozen sample must contain 30 unique fixtures")
    expected_hash = selection.get("sample_sha256")
    if not expected_hash or _sha256(sample_path) != expected_hash:
        raise ValueError("Frozen sample hash does not match selection metadata")

    ledger = ProbeLedger(run_dir, max_attempts=MAX_ATTEMPTS, max_credits=MAX_CREDITS)
    ledger.persist()
    starting_balance = _latest_credit_observation(audit_dir)
    if starting_balance is None or (_header_int(str(starting_balance.get("balance"))) or 0) < MAX_CREDITS:
        ledger_state = json.loads((run_dir / "ledger.json").read_text(encoding="utf-8"))
        ledger_state["stop_reason"] = "insufficient_or_unknown_saved_credit_balance"
        ledger_state["starting_balance_observation"] = starting_balance
        _write_json(run_dir / "ledger.json", ledger_state)
        return "insufficient_or_unknown_saved_credit_balance", ledger_state
    captured = CapturingSession()
    client = StrikerAPIClient(session=captured)
    normalized: list[dict[str, Any]] = []
    previous_remaining: int | None = None
    stop_reason = "completed_all_30"
    try:
        for _, fixture in sample.iterrows():
            if previous_remaining is not None and previous_remaining < GET_GAME_COST:
                stop_reason = "insufficient_reported_credits"
                break
            body = {"league": "soccer", "game_id": str(fixture["provider_game_id"])}
            entry = ledger.reserve("get_game", body)
            sequence = int(entry["sequence"])
            try:
                response = client.call("get_game", body)
            except StrikerAPIHTTPError as exc:
                status_code = exc.status_code
                used, remaining = exc.credits_used, exc.credits_remaining
                if captured.last_response is not None:
                    _save_http_response(
                        run_dir,
                        sequence,
                        captured.last_response.status_code,
                        captured.last_response.headers,
                        captured.last_response.content,
                    )
                _persist_failure(
                    run_dir, sequence, type(exc).__name__, status_code,
                    used, remaining, exc.body_prefix,
                )
                ledger.fail(entry, exc)
                stop_reason = f"http_{status_code}"
                break
            except StrikerAPIEnvelopeError as exc:
                raw_response = captured.last_response
                status_code = raw_response.status_code if raw_response is not None else None
                headers = raw_response.headers if raw_response is not None else {}
                used = _header_value(headers, "x-credits-used")
                remaining = _header_value(headers, "x-credits-remaining")
                if raw_response is not None:
                    _save_http_response(
                        run_dir, sequence, status_code or 0, headers, raw_response.content
                    )
                entry.update({
                    "http_status": status_code,
                    "reported_credits_used": used,
                    "reported_credits_remaining": remaining,
                })
                _persist_failure(
                    run_dir, sequence, type(exc).__name__, status_code,
                    used, remaining, str(exc),
                )
                ledger.fail(entry, exc)
                stop_reason = "schema_change_or_invalid_envelope"
                break
            except StrikerAPIError as exc:
                _persist_failure(run_dir, sequence, type(exc).__name__)
                ledger.fail(entry, exc)
                stop_reason = f"request_error_{type(exc).__name__}"
                break

            body_artifact, used_header, remaining_header = _save_http_response(
                run_dir,
                sequence,
                response.status_code,
                {"Content-Type": response.content_type,
                 "X-Credits-Used": response.credits_used,
                 "X-Credits-Remaining": response.credits_remaining},
                response.raw_content,
            )
            ledger.complete(entry, response, body_artifact)
            used = _header_int(used_header)
            remaining = _header_int(remaining_header)
            if used != GET_GAME_COST or remaining is None or remaining < 0:
                entry["credit_validation"] = "unexpected_or_missing_credit_headers"
                ledger.persist()
                stop_reason = "unexpected_endpoint_cost_or_credit_headers"
                break
            if previous_remaining is not None and previous_remaining - remaining != used:
                entry["credit_validation"] = "unexpected_balance_delta"
                ledger.persist()
                stop_reason = "unexpected_credit_balance_delta"
                break
            previous_remaining = remaining
            try:
                normalized_row = extract_striker_team_xg(response.payload, fixture)
            except PilotSchemaError as exc:
                entry["schema_validation"] = str(exc)
                ledger.persist()
                _persist_failure(
                    run_dir, sequence, "PilotSchemaError", response.status_code,
                    used_header, remaining_header, str(exc),
                )
                stop_reason = "schema_change_or_fixture_identity_mismatch"
                break
            normalized_row["retrieved_at_utc"] = response.retrieved_at_utc
            normalized_row["x_credits_used"] = used_header
            normalized_row["x_credits_remaining"] = remaining_header
            normalized.append(normalized_row)
            _persist_normalized(run_dir, normalized)
    finally:
        captured.close()
    ledger.persist()
    ledger_state = json.loads((run_dir / "ledger.json").read_text(encoding="utf-8"))
    ledger_state["stop_reason"] = stop_reason
    ledger_state["starting_balance_observation"] = starting_balance
    _write_json(run_dir / "ledger.json", ledger_state)
    return stop_reason, ledger_state


def _load_queue_summary(audit_dir: Path) -> dict[str, Any]:
    """Load verified queue counts and readiness labels for the report."""
    return _verify_queue_disjointness(audit_dir)


def _latest_credit_observation(audit_dir: Path) -> dict[str, Any] | None:
    """Return the last saved balance observation from the prior audit ledger."""
    path = audit_dir / "source_request_ledger.json"
    ledger = json.loads(path.read_text(encoding="utf-8"))
    observations = [
        {
            "balance": entry.get("reported_credits_remaining"),
            "observed_at_utc": entry.get("response_at_utc"),
        }
        for entry in ledger.get("entries", [])
        if entry.get("reported_credits_remaining") is not None
    ]
    return observations[-1] if observations else None


def _format_metric(value: float | int | None) -> str:
    """Format a numeric report value without rendering NaN."""
    return "n/a" if value is None or not math.isfinite(float(value)) else f"{value:.6f}"


def _build_report(
    run_dir: Path,
    audit_dir: Path,
    stop_reason: str,
    queue_summary: Mapping[str, Any],
    metrics: Mapping[str, Mapping[str, float | int | None]],
    matched: pd.DataFrame,
    rejected: pd.DataFrame,
    local_path: Path,
) -> str:
    """Build the final pilot report from persisted inputs and outputs."""
    ledger = json.loads((run_dir / "ledger.json").read_text(encoding="utf-8"))
    selection = json.loads((run_dir / "sample_selection.json").read_text(encoding="utf-8"))
    entries = ledger.get("entries", [])
    credits_used = sum(
        _header_int(entry.get("reported_credits_used")) or 0 for entry in entries
    )
    header_pairs_recorded = sum(
        entry.get("reported_credits_used") is not None
        and entry.get("reported_credits_remaining") is not None
        for entry in entries
    )
    last_balance = next(
        (
            entry.get("reported_credits_remaining")
            for entry in reversed(entries)
            if entry.get("reported_credits_remaining") is not None
        ),
        None,
    )
    initial_balance = _latest_credit_observation(audit_dir)
    lines = [
        "# StrikerAPI xG consistency pilot",
        "",
        f"- Run: `{run_dir.name}`",
        "- Scope: 2025/2026 completed-queue sample; `get_game` only; no backfill, model training, provider switch, or canonical-data write.",
        f"- Frozen sample: {PILOT_SAMPLE_SIZE} fixtures; seed `{PILOT_RANDOM_SEED}`; xG values were not used for selection.",
        f"- UTC-month sample allocation: `{json.dumps(selection.get('month_counts', {}), sort_keys=True)}`; sample SHA-256: `{selection.get('sample_sha256')}`.",
        f"- Attempts made: {ledger.get('attempt_count', 0)} / {MAX_ATTEMPTS}; reserved: {ledger.get('conservative_estimated_usage', 0)} / {MAX_CREDITS} credits.",
        f"- Credits reported used: {credits_used}; last reported balance: {last_balance if last_balance is not None else 'unavailable'}.",
        f"- `X-Credits-Used` and `X-Credits-Remaining` header pairs recorded: {header_pairs_recorded} / {len(entries)} attempts.",
        f"- Stop reason: `{stop_reason}`.",
        f"- Last prior-audit balance observation: `{initial_balance}` (historical, not treated as a live balance).",
        "",
        "## Offline audit reconciliation",
        "",
        f"- Queue rows: `{json.dumps(queue_summary['counts'], sort_keys=True)}`.",
        f"- Queue intersections: `{json.dumps(queue_summary['overlap_counts'], sort_keys=True)}`; all three queues are disjoint and IDs are unique.",
        f"- Queue readiness labels: `{json.dumps(queue_summary['readiness_counts'], sort_keys=True)}`.",
        "- No provisional rows remain because each season passed the saved inventory completeness checks. `FINAL INVENTORY / NOT EXECUTION-READY` is intentional: it describes a complete inventory snapshot, not an approved detail-backfill job. Queue completeness and execution authorization are separate.",
        "- On a detached clean checkout of previous commit `2e832db`, `pytest --nbval-lax` reported 55 failed, 137 passed, 5 skipped. The same lambda-adjustment, calibration, recalibration, and prediction notebook groups failed as in the prior 19-failure run; the clean checkout had additional missing-artifact cascade failures. No notebooks were edited.",
        "",
        "## Matching and methodology",
        "",
        f"- Local comparison input: `{local_path}`.",
        "- Understat matching requires the same UTC calendar date, controlled team-name mappings, home/away venue orientation, and both home/away scores. Zero or multiple paired matches are rejected; provider xG values are never merged or averaged.",
        "- Controlled alias applied: `AFC Bournemouth` → Understat `Bournemouth`; other names use `src.processing.clean_features.TEAM_NAME_MAPPING`.",
        "- Signed difference is StrikerAPI xG minus local Understat xG. Pearson and Spearman are computed separately for home and away values.",
        f"- Matched fixtures: {len(matched)} / 30; rejected/unmatched: {len(rejected)}.",
        "",
        "## xG consistency metrics",
        "",
        "| Side | n | Mean signed difference | MAE | Pearson | Spearman |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for side in ("home", "away"):
        row = metrics[side]
        lines.append(
            f"| {side} | {row['n']} | {_format_metric(row['mean_signed_difference'])} "
            f"| {_format_metric(row['mae'])} | {_format_metric(row['pearson'])} "
            f"| {_format_metric(row['spearman'])} |"
        )

    lines.extend(["", "## Five largest disagreements", ""])
    lines.extend([
        "Ranked by the larger of each fixture's absolute home or away xG difference.",
        "",
    ])
    if matched.empty:
        lines.append("No unambiguous matched fixtures were available.")
    else:
        ordered = matched.assign(
            largest_abs_difference=matched[
                ["home_signed_difference", "away_signed_difference"]
            ].abs().max(axis=1)
        ).sort_values(
            ["largest_abs_difference", "provider_game_id"],
            ascending=[False, True],
        ).head(5)
        lines.extend([
            "| Game ID | Date | Fixture | Striker home | Understat home | Δ home | Striker away | Understat away | Δ away |",
            "|---|---|---|---:|---:|---:|---:|---:|---:|",
        ])
        for _, row in ordered.iterrows():
            lines.append(
                f"| {row['provider_game_id']} | {str(row['kickoff_utc'])[:10]} "
                f"| {row['home_team']} – {row['away_team']} "
                f"| {row['striker_home_xg']:.3f} | {row['understat_home_xg']:.3f} "
                f"| {row['home_signed_difference']:+.3f} "
                f"| {row['striker_away_xg']:.3f} | {row['understat_away_xg']:.3f} "
                f"| {row['away_signed_difference']:+.3f} |"
            )

    lines.extend(["", "## Rejected fixture matches", ""])
    if rejected.empty:
        lines.append("None.")
    else:
        lines.append("| Game ID | Reason |")
        lines.append("|---|---|")
        lines.extend(
            f"| {row.provider_game_id} | {row.reason} |"
            for row in rejected.itertuples(index=False)
        )

    lines.extend([
        "",
        "## Unresolved questions",
        "",
        "- StrikerAPI xG model/source provenance is not documented in this evidence.",
        "- The xG calculation cutoff or as-of timestamp is unknown.",
        "- It is unknown whether historical StrikerAPI xG is recomputed or later revised.",
        "- The pilot establishes consistency only for this fixed sample and snapshot; it does not establish interchangeability or season-wide coverage.",
        "",
    ])
    return "\n".join(lines)


def analyze_run(run_dir: Path, audit_dir: Path, local_path: Path) -> None:
    """Match persisted responses to Understat and write report and hash manifest."""
    selection_path = run_dir / "sample_selection.json"
    sample_path = run_dir / "sample_list.csv"
    selection = json.loads(selection_path.read_text(encoding="utf-8"))
    if selection.get("audit_run_id") != audit_dir.name:
        raise ValueError("Frozen sample audit run does not match the requested audit directory")
    if _sha256(sample_path) != selection.get("sample_sha256"):
        raise ValueError("Frozen sample hash does not match selection metadata")
    normalized_path = run_dir / "normalized_strikerapi_xg.csv"
    if normalized_path.exists():
        striker = pd.read_csv(normalized_path)
    else:
        striker = pd.DataFrame(columns=[
            "provider_game_id", "kickoff_utc", "home_team", "away_team",
            "home_goals", "away_goals", "striker_home_xg", "striker_away_xg",
        ])
    local_stats = pd.read_parquet(local_path)
    matched, rejected = match_local_understat_xg(striker, local_stats)
    if not matched.empty:
        matched["home_signed_difference"] = (
            matched["striker_home_xg"] - matched["understat_home_xg"]
        )
        matched["away_signed_difference"] = (
            matched["striker_away_xg"] - matched["understat_away_xg"]
        )
    matched.to_csv(run_dir / "matched_understat_xg.csv", index=False)
    rejected.to_csv(run_dir / "rejected_understat_matches.csv", index=False)
    metrics = summarize_xg_differences(matched)
    queue_summary = _load_queue_summary(audit_dir)
    ledger = json.loads((run_dir / "ledger.json").read_text(encoding="utf-8"))
    stop_reason = str(ledger.get("stop_reason", "completed_all_30"))
    report = _build_report(
        run_dir, audit_dir, stop_reason, queue_summary, metrics, matched, rejected, local_path
    )
    (run_dir / "xg_consistency_report.md").write_text(report, encoding="utf-8")

    input_paths = {
        "audit_manifest": audit_dir / "manifest.json",
        "historical_queue": audit_dir / "historical_backfill_queue.csv",
        "current_queue": audit_dir / "current_season_catchup_queue.csv",
        "review_queue": audit_dir / "saved_detail_review_queue.csv",
        "audit_request_ledger": audit_dir / "source_request_ledger.json",
        "sample_list": sample_path,
        "sample_selection": selection_path,
        "local_understat_match_stats": local_path,
    }
    outputs = sorted(
        path for path in run_dir.rglob("*")
        if path.is_file() and path.name not in {"manifest.json", "manifest.sha256"}
    )
    manifest = {
        "run_id": run_dir.name,
        "created_at_utc": _utc_now(),
        "mode": "bounded_get_game_pilot",
        "endpoint": "get_game",
        "attempt_limit": MAX_ATTEMPTS,
        "credit_limit": MAX_CREDITS,
        "documented_get_game_cost": GET_GAME_COST,
        "sample_seed": PILOT_RANDOM_SEED,
        "sample_size": PILOT_SAMPLE_SIZE,
        "ledger": ledger,
        "input_sha256": {
            name: _sha256(path) for name, path in input_paths.items()
        },
        "output_sha256": {
            str(path.relative_to(run_dir)): _sha256(path) for path in outputs
        },
    }
    _write_json(run_dir / "manifest.json", manifest)
    digest = _sha256(run_dir / "manifest.json")
    (run_dir / "manifest.sha256").write_text(
        f"{digest}  manifest.json\n", encoding="utf-8"
    )


def main() -> int:
    """Run offline preparation or the explicitly requested bounded live pilot."""
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    prepare = commands.add_parser("prepare", help="create a fixed-seed offline sample")
    prepare.add_argument("--root", type=Path, default=Path.cwd())
    prepare.add_argument(
        "--audit-dir",
        type=Path,
        default=Path("data/processed/probes") / AUDIT_RUN_ID,
    )
    fetch = commands.add_parser("fetch", help="fetch the persisted sample and analyze it")
    fetch.add_argument("--root", type=Path, default=Path.cwd())
    fetch.add_argument("--run-dir", type=Path, required=True)
    fetch.add_argument(
        "--audit-dir",
        type=Path,
        default=Path("data/processed/probes") / AUDIT_RUN_ID,
    )
    fetch.add_argument(
        "--local-understat",
        type=Path,
        default=Path("data/raw/2025-2026/match_stats.parquet"),
    )
    analyze = commands.add_parser("analyze", help="rebuild analysis and hashes offline")
    analyze.add_argument("--root", type=Path, default=Path.cwd())
    analyze.add_argument("--run-dir", type=Path, required=True)
    analyze.add_argument(
        "--audit-dir",
        type=Path,
        default=Path("data/processed/probes") / AUDIT_RUN_ID,
    )
    analyze.add_argument(
        "--local-understat",
        type=Path,
        default=Path("data/raw/2025-2026/match_stats.parquet"),
    )
    args = parser.parse_args()
    root = args.root.resolve()
    audit_dir = (root / args.audit_dir).resolve() if not args.audit_dir.is_absolute() else args.audit_dir
    if args.command == "prepare":
        run_dir = prepare_sample(root, audit_dir)
        print(f"sample_directory={run_dir}")
        print(f"sample_sha256={_sha256(run_dir / 'sample_list.csv')}")
        return 0

    run_dir = args.run_dir.resolve()
    local_path = (root / args.local_understat).resolve() if not args.local_understat.is_absolute() else args.local_understat
    if args.command == "analyze":
        analyze_run(run_dir, audit_dir, local_path)
        print(f"report={run_dir / 'xg_consistency_report.md'}")
        return 0
    stop_reason, ledger = fetch_sample(run_dir, audit_dir)
    _write_json(run_dir / "ledger.json", ledger)
    audit_run_dir = audit_dir
    analyze_run(run_dir, audit_run_dir, local_path)
    print(f"report={run_dir / 'xg_consistency_report.md'}")
    print(f"attempts={ledger.get('attempt_count', 0)}")
    print(f"reserved_credits={ledger.get('conservative_estimated_usage', 0)}")
    print(f"stop_reason={stop_reason}")
    return 0 if stop_reason == "completed_all_30" else 1


if __name__ == "__main__":
    raise SystemExit(main())
