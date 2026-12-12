import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import requests

from scripts.probe_strikerapi import ProbeLedger
from scripts.probe_strikerapi_status_market_odds import rebuild_report, run_probe


def _write_sample(root: Path) -> Path:
    sample_dir = (
        root / "data" / "processed" / "probes"
        / "strikerapi_xg_pilot_20261201T063750278848Z"
    )
    sample_dir.mkdir(parents=True)
    sample = sample_dir / "sample_list.csv"
    sample.write_text(
        "provider_game_id,season_label,normalized_status,home_team,away_team\n"
        "740617,2025/2026,final,City,Brighton\n"
        "740599,2025/2026,final,Forest,Brentford\n",
        encoding="utf-8",
    )
    digest = hashlib.sha256(sample.read_bytes()).hexdigest()
    (sample_dir / "manifest.json").write_text(
        json.dumps({"output_sha256": {"sample_list.csv": digest}}),
        encoding="utf-8",
    )
    return sample


def _response(tool: str, payload: dict, used: str, remaining: str):
    raw = json.dumps(payload).encode()
    return SimpleNamespace(
        tool=tool,
        payload=payload,
        raw_content=raw,
        status_code=200,
        content_type="application/json",
        credits_used=used,
        credits_remaining=remaining,
        location=None,
    )


def _status_response():
    return _response(
        "get_data_status",
        {"data": {
            "sport": "soccer",
            "as_of": "2026-12-12T10:00:00Z",
            "season": {
                "phase": "in_season",
                "between_events": None,
                "first_game": None,
                "last_game": None,
                "last_event_date": None,
            },
            "summary": {"fresh": 1, "due": 0, "stale": 0, "off-season": 0},
            "datasets": [{
                "dataset": "odds",
                "label": "Odds",
                "status": "fresh",
                "last_updated": None,
                "cadence": "hourly",
                "note": None,
                "known_gaps": [],
            }],
            "known_gaps": [],
            "count": 1,
        }},
        "1",
        "499",
    )


def _market_response(used="10"):
    return _response(
        "get_market_odds",
        {"data": {
            "game_id": "740599",
            "market": "btts",
            "label": "both teams to score",
            "scheduled_start": "2025-08-17T13:00:00Z",
            "books": [{
                "bookmaker": "example",
                "opening": [{"outcome": "Yes", "point": None, "price": -110}],
                "opening_captured_at": "2025-08-17T12:00:00Z",
                "closing": [{"outcome": "Yes", "point": None, "price": -105}],
                "closing_captured_at": "2025-08-17T12:50:00Z",
                "minutes_before_start": 10,
            }],
            "count": 1,
        }},
        used,
        "488" if used == "10" else "498",
    )


def test_probe_is_bounded_records_pending_calls_and_hashes_outputs(tmp_path, monkeypatch):
    _write_sample(tmp_path)
    observed_calls = []

    class FakeClient:
        def call(self, tool, body):
            out_dir = next(
                (tmp_path / "data" / "processed" / "probes").glob(
                    "strikerapi_status_market_odds_*"
                )
            )
            ledger = json.loads((out_dir / "ledger.json").read_text(encoding="utf-8"))
            assert ledger["entries"][-1]["attempt_status"] == "pending"
            observed_calls.append((tool, body))
            return _status_response() if tool == "get_data_status" else _market_response()

    def forbidden(*args, **kwargs):
        pytest.fail("Tests for the probe must not make network requests")

    monkeypatch.setattr(requests.sessions.Session, "request", forbidden)
    output_dir = run_probe(tmp_path, client_factory=FakeClient)
    rebuild_report(tmp_path, output_dir)

    assert [tool for tool, _ in observed_calls] == ["get_data_status", "get_market_odds"]
    assert observed_calls[1][1] == {
        "game_id": "740599", "market": "btts", "league": "soccer"
    }
    ledger = json.loads((output_dir / "ledger.json").read_text(encoding="utf-8"))
    assert ledger["max_attempts"] == 2
    assert ledger["max_credits"] == 11
    assert ledger["conservative_estimated_usage"] == 11
    assert [entry["attempt_status"] for entry in ledger["entries"]] == ["completed"] * 2
    manifest = json.loads((output_dir / "manifest.json").read_text(encoding="utf-8"))
    report = (output_dir / "findings.md").read_text(encoding="utf-8")
    assert "`data.datasets[].known_gaps` | `empty list` | documented" in report
    for relative_path, expected_hash in manifest["output_sha256"].items():
        assert hashlib.sha256((output_dir / relative_path).read_bytes()).hexdigest() == expected_hash
    expected_manifest_hash = hashlib.sha256(
        (output_dir / "manifest.json").read_bytes()
    ).hexdigest()
    assert (output_dir / "manifest.sha256").read_text().startswith(expected_manifest_hash)


def test_probe_stops_before_market_call_if_data_status_cost_changes(tmp_path):
    _write_sample(tmp_path)
    calls = []

    class UnexpectedCostClient:
        def call(self, tool, body):
            calls.append(tool)
            response = _status_response()
            response.credits_used = "2"
            return response

    output_dir = run_probe(tmp_path, client_factory=UnexpectedCostClient)
    assert calls == ["get_data_status"]
    ledger = json.loads((output_dir / "ledger.json").read_text(encoding="utf-8"))
    assert len(ledger["entries"]) == 1
    report = (output_dir / "findings.md").read_text(encoding="utf-8")
    assert "unexpected X-Credits-Used" in report


def test_market_odds_credit_guard_is_two_attempts_and_eleven_credits(tmp_path):
    ledger = ProbeLedger(tmp_path, max_attempts=2, max_credits=11)
    ledger.reserve("get_data_status", {"league": "soccer"})
    ledger.reserve("get_market_odds", {"game_id": "740599", "market": "btts"})

    assert ledger.estimated_usage == 11
    assert ledger.can_reserve("get_data_status") is False
    with pytest.raises(RuntimeError, match="budget exhausted"):
        ledger.reserve("get_data_status", {"league": "soccer"})
