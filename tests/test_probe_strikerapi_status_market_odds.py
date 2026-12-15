import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import requests

from scripts.probe_strikerapi import ProbeLedger
from scripts.probe_strikerapi_status_market_odds import (
    execute_line_ratings_requests,
    rebuild_report,
    run_probe,
)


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


def _line_at_time_response(used="5"):
    return _response(
        "get_line_at_time",
        {"data": {
            "game": {
                "game_id": "740599",
                "home": "Nottingham Forest",
                "away": "Brentford",
                "scheduled_start": "2025-08-17T13:00:00Z",
            },
            "market": "moneyline",
            "label": "moneyline (home, draw, away)",
            "requested_time": "2025-08-16T13:00:00.000Z",
            "books": [{
                "bookmaker": "pinnacle",
                "at_time": {
                    "captured_at": "2025-08-16T12:30:00Z",
                    "minutes_before_time": 30,
                    "line": None,
                    "prices": {"home": 100, "draw": 250, "away": 300},
                },
                "closing": {
                    "captured_at": "2025-08-17T12:00:00Z",
                    "minutes_before_start": 60,
                    "line": None,
                    "prices": {"home": 110, "draw": 240, "away": 290},
                },
                "line_change": None,
                "implied_probability_change": {},
                "same_capture": False,
            }],
            "count": 1,
        }},
        used,
        "297" if used == "5" else "296",
    )


def _ratings_response(as_of, used="2"):
    return _response(
        "get_ratings",
        {"data": {
            "as_of": as_of,
            "ratings": [
                {
                    "rank": 1,
                    "team_id": "393",
                    "abbrev": "NFO",
                    "name": "Nottingham Forest",
                    "elo": 1500.0,
                    "last_game": "2025-08-10",
                },
                {
                    "rank": 2,
                    "team_id": "337",
                    "abbrev": "BRE",
                    "name": "Brentford",
                    "elo": 1500.0,
                    "last_game": "2025-08-10",
                },
            ],
            "count": 2,
            "method": "test method",
        }},
        used,
        "295" if as_of == "2025-08-16" else "293",
    )


def _line_ratings_context():
    return {
        "game_id": "740599",
        "home_team": "Nottingham Forest",
        "away_team": "Brentford",
        "home_team_id": "393",
        "away_team_id": "337",
        "kickoff": "2025-08-17T13:00:00Z",
        "selected_bookmaker": "pinnacle",
    }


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


def test_line_and_ratings_calls_persist_reservations_before_each_attempt(tmp_path, monkeypatch):
    observed_calls = []
    output_dir = tmp_path / "line-ratings"
    output_dir.mkdir()
    ledger = ProbeLedger(output_dir, max_attempts=3, max_credits=9)
    ledger.persist()

    class FakeClient:
        def call(self, tool, body):
            saved_ledger = json.loads(
                (output_dir / "ledger.json").read_text(encoding="utf-8")
            )
            assert saved_ledger["entries"][-1]["attempt_status"] == "pending"
            observed_calls.append((tool, body))
            if tool == "get_line_at_time":
                return _line_at_time_response()
            return _ratings_response(body["date"])

    def forbidden(*args, **kwargs):
        pytest.fail("Mocked probe tests must not make network requests")

    monkeypatch.setattr(requests.sessions.Session, "request", forbidden)
    responses, halt_reason = execute_line_ratings_requests(
        output_dir, FakeClient(), _line_ratings_context(), ledger
    )

    assert halt_reason is None
    assert [tool for tool, _ in observed_calls] == [
        "get_line_at_time", "get_ratings", "get_ratings"
    ]
    assert observed_calls[0][1] == {
        "game_id": "740599",
        "market": "moneyline",
        "at": "2025-08-16T13:00:00Z",
        "bookmaker": "pinnacle",
        "league": "soccer",
    }
    assert observed_calls[1][1] == {
        "date": "2025-08-16", "league": "soccer", "limit": 50
    }
    assert observed_calls[2][1] == {
        "date": "2025-08-18", "league": "soccer", "limit": 50
    }
    assert set(responses) == {
        "get_line_at_time:1", "get_ratings:2", "get_ratings:3"
    }
    saved_ledger = json.loads((output_dir / "ledger.json").read_text(encoding="utf-8"))
    assert saved_ledger["max_attempts"] == 3
    assert saved_ledger["max_credits"] == 9
    assert saved_ledger["conservative_estimated_usage"] == 9
    assert [entry["attempt_status"] for entry in saved_ledger["entries"]] == [
        "completed", "completed", "completed"
    ]
    for sequence, tool in enumerate(
        ("get_line_at_time", "get_ratings", "get_ratings"), start=1
    ):
        headers = json.loads(
            (output_dir / f"{sequence:02d}_{tool}_headers.json").read_text(
                encoding="utf-8"
            )
        )
        assert headers["x-credits-used"] in {"5", "2"}
        assert headers["x-credits-remaining"] is not None


def test_line_ratings_credit_guard_stops_before_exceeding_budget(tmp_path):
    output_dir = tmp_path / "guarded"
    output_dir.mkdir()
    ledger = ProbeLedger(output_dir, max_attempts=3, max_credits=8)
    ledger.persist()
    calls = []

    class FakeClient:
        def call(self, tool, body):
            calls.append(tool)
            if tool == "get_line_at_time":
                return _line_at_time_response()
            return _ratings_response(body["date"])

    _, halt_reason = execute_line_ratings_requests(
        output_dir, FakeClient(), _line_ratings_context(), ledger
    )

    assert calls == ["get_line_at_time", "get_ratings"]
    assert halt_reason is not None and "budget exhausted" in halt_reason
    assert ledger.estimated_usage == 7
    assert len(ledger.entries) == 2


def test_line_ratings_continuation_does_not_repeat_saved_line_call(tmp_path):
    output_dir = tmp_path / "continued"
    output_dir.mkdir()
    ledger = ProbeLedger(output_dir, max_attempts=3, max_credits=9)
    ledger.entries = [{
        "sequence": 1,
        "tool": "get_line_at_time",
        "body": {"game_id": "740599", "market": "moneyline", "at": "2025-08-16T13:00:00Z"},
        "documented_cost": 5,
        "attempt_status": "completed",
        "reported_credits_used": "5",
        "reported_credits_remaining": "297",
    }]
    ledger.estimated_usage = 5
    ledger.persist()
    calls = []

    class FakeClient:
        def call(self, tool, body):
            calls.append((tool, body))
            return _ratings_response(body["date"])

    first_response = _line_at_time_response().payload["data"]
    responses, halt_reason = execute_line_ratings_requests(
        output_dir,
        FakeClient(),
        _line_ratings_context(),
        ledger,
        {"get_line_at_time:1": first_response},
    )

    assert halt_reason is None
    assert [tool for tool, _ in calls] == ["get_ratings", "get_ratings"]
    assert set(responses) == {
        "get_line_at_time:1", "get_ratings:2", "get_ratings:3"
    }
    assert ledger.estimated_usage == 9
    assert len(ledger.entries) == 3


def test_line_ratings_stops_on_unexpected_reported_cost(tmp_path):
    output_dir = tmp_path / "unexpected-cost"
    output_dir.mkdir()
    ledger = ProbeLedger(output_dir, max_attempts=3, max_credits=9)
    ledger.persist()
    calls = []

    class UnexpectedCostClient:
        def call(self, tool, body):
            calls.append(tool)
            response = _line_at_time_response(used="6")
            response.credits_remaining = "296"
            return response

    _, halt_reason = execute_line_ratings_requests(
        output_dir, UnexpectedCostClient(), _line_ratings_context(), ledger
    )

    assert calls == ["get_line_at_time"]
    assert halt_reason is not None and "unexpected X-Credits-Used" in halt_reason
    assert ledger.entries[0]["reported_credits_used"] == "6"
