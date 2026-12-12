import json

import pytest
import requests

from src.ingestion.strikerapi_client import (
    StrikerAPIClient,
    StrikerAPIEnvelopeError,
    StrikerAPIHTTPError,
    finite_non_negative,
)
from scripts.probe_strikerapi import ProbeLedger


class DummyResponse:
    def __init__(self, payload, status_code=200, headers=None, raw=None):
        self._payload = payload
        self.status_code = status_code
        self.headers = headers or {"Content-Type": "application/json"}
        self.content = raw if raw is not None else json.dumps(payload).encode()

    def json(self):
        if isinstance(self._payload, Exception):
            raise self._payload
        return self._payload


class DummySession:
    def __init__(self, response):
        self.response = response
        self.calls = []

    def post(self, url, **kwargs):
        self.calls.append((url, kwargs))
        return self.response


def test_missing_key_fails_without_request(monkeypatch, tmp_path):
    monkeypatch.delenv("STRIKERAPI_API_KEY", raising=False)
    monkeypatch.chdir(tmp_path)
    with pytest.raises(ValueError, match="STRIKERAPI_API_KEY"):
        StrikerAPIClient()


def test_post_auth_body_and_redirects():
    session = DummySession(
        DummyResponse(
            {"data": {"games": []}},
            headers={
                "Content-Type": "application/json",
                "X-Credits-Used": "2",
                "X-Credits-Remaining": "498",
            },
        )
    )
    response = StrikerAPIClient(api_key="secret", session=session).call(
        "list_games", {"league": "soccer", "season": 2024, "status": "final", "limit": 1}
    )
    call = session.calls[0]
    assert call[0].endswith("/v1/list_games")
    assert call[1]["headers"]["x-api-key"] == "secret"
    assert call[1]["json"]["season"] == 2024
    assert call[1]["allow_redirects"] is False
    assert response.credits_used == "2"


@pytest.mark.parametrize("status", [401, 403, 402, 429])
def test_stop_statuses(status):
    session = DummySession(
        DummyResponse(
            {"error": "blocked"},
            status_code=status,
            headers={"Content-Type": "application/json", "X-Credits-Used": "0"},
        )
    )
    with pytest.raises(StrikerAPIHTTPError) as exc:
        StrikerAPIClient(api_key="secret", session=session).call("list_games", {})
    assert exc.value.status_code == status


def test_redirect_is_fail_closed():
    session = DummySession(
        DummyResponse(
            {},
            status_code=302,
            headers={"Location": "https://example.invalid"},
        )
    )
    with pytest.raises(StrikerAPIHTTPError) as exc:
        StrikerAPIClient(api_key="secret", session=session).call("list_games", {})
    assert exc.value.location == "https://example.invalid"


def test_malformed_json():
    response = DummyResponse(None, raw=b"<html>")
    response._payload = ValueError("invalid")
    with pytest.raises(StrikerAPIEnvelopeError, match="malformed"):
        StrikerAPIClient(api_key="secret", session=DummySession(response)).call(
            "get_game", {"game_id": "1"}
        )


def test_missing_data_envelope():
    with pytest.raises(StrikerAPIEnvelopeError, match="data field"):
        StrikerAPIClient(
            api_key="secret",
            session=DummySession(DummyResponse({"games": []})),
        ).call("list_games", {})


def test_missing_zero_and_nonfinite_xg():
    assert finite_non_negative(0) is True
    assert finite_non_negative("0") is True
    assert finite_non_negative(None) is False
    assert finite_non_negative(-1) is False
    assert finite_non_negative(float("inf")) is False


def test_request_exception_has_no_authenticated_url():
    class FailedSession:
        def post(self, url, **kwargs):
            raise requests.Timeout(f"POST {url}?x-api-key=secret")

    with pytest.raises(RuntimeError) as exc:
        StrikerAPIClient(api_key="secret", session=FailedSession()).call(
            "get_game", {"game_id": "1"}
        )
    assert "secret" not in str(exc.value)


def test_probe_budget_reserves_attempt_and_credit(tmp_path):
    ledger = ProbeLedger(tmp_path, max_attempts=10, max_credits=60)
    entry = ledger.reserve("list_games", {"league": "soccer", "season": 2024})
    assert entry["documented_cost"] == 2
    assert entry["conservative_estimated_usage"] == 2
    assert ledger.entries[0]["attempt_status"] == "pending"


def test_probe_failed_attempt_never_refunds_reserved_cost(tmp_path):
    ledger = ProbeLedger(tmp_path, max_attempts=10, max_credits=60)
    entry = ledger.reserve("get_game", {"game_id": "1"})
    ledger.fail(entry, TimeoutError("timeout"))
    assert ledger.estimated_usage == 5
    assert entry["attempt_status"] == "failed"


def test_pilot_credit_guard_caps_get_game_reservations(tmp_path):
    ledger = ProbeLedger(tmp_path, max_attempts=30, max_credits=150)
    for game_id in range(30):
        ledger.reserve("get_game", {"game_id": str(game_id)})

    assert ledger.estimated_usage == 150
    assert len(ledger.entries) == 30
    assert ledger.can_reserve("get_game") is False
    with pytest.raises(RuntimeError, match="budget exhausted"):
        ledger.reserve("get_game", {"game_id": "31"})


def test_status_market_odds_documented_costs():
    from scripts.probe_strikerapi import TOOL_COST

    assert TOOL_COST["get_data_status"] == 1
    assert TOOL_COST["get_market_odds"] == 10
