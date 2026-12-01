import json

import pytest

from src.ingestion.footystats_client import (
    FootyStatsClient,
    FootyStatsHTTPError,
    FootyStatsResponse,
    FootyStatsResponseError,
    find_match_collection,
    finite_non_negative,
    normalize_match_sample,
)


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

    def get(self, url, **kwargs):
        self.calls.append((url, kwargs))
        return self.response


def test_missing_key_fails_without_request(monkeypatch):
    monkeypatch.delenv("FOOTYSTATS_API_KEY", raising=False)
    with pytest.raises(ValueError, match="FOOTYSTATS_API_KEY"):
        FootyStatsClient()


def test_success_preserves_envelope_and_hides_key():
    session = DummySession(DummyResponse({"success": True, "data": [], "page": 1}))
    client = FootyStatsClient(api_key="secret", session=session)
    response = client.get_league_list()
    assert response.payload["page"] == 1
    assert response.params == {}
    assert session.calls[0][1]["allow_redirects"] is False
    assert session.calls[0][1]["params"]["key"] == "secret"


def test_http_error_does_not_expose_key():
    session = DummySession(
        DummyResponse(
            {"error": "bad key"},
            status_code=401,
            headers={"Content-Type": "application/json", "Retry-After": "9"},
            raw=b'{"error":"key=secret"}',
        )
    )
    with pytest.raises(FootyStatsHTTPError) as error:
        FootyStatsClient(api_key="secret", session=session).get_league_list()
    assert "secret" not in str(error.value)
    assert error.value.retry_after == "9"


def test_malformed_json_fails_clearly():
    response = DummyResponse(None, raw=b"<html>blocked</html>")
    response._payload = ValueError("invalid")
    with pytest.raises(FootyStatsResponseError, match="non-JSON"):
        FootyStatsClient(api_key="secret", session=DummySession(response)).get_league_list()


def test_matches_preserve_pagination_without_fetching():
    session = DummySession(DummyResponse({"success": True, "data": [], "page": 2, "total_pages": 4}))
    response = FootyStatsClient(api_key="secret", session=session).get_league_matches(123)
    assert response.payload["total_pages"] == 4
    assert len(session.calls) == 1
    assert session.calls[0][1]["params"]["max_per_page"] == 1000


def test_ambiguous_match_collection_fails():
    with pytest.raises(FootyStatsResponseError, match="unambiguous"):
        find_match_collection({"data": [], "matches": []})


def test_xg_zero_and_null_remain_distinguishable():
    response = FootyStatsResponse(
        endpoint="league-matches",
        params={"season_id": 1},
        retrieved_at_utc="2026-11-10T00:00:00+00:00",
        status_code=200,
        content_type="application/json",
        response_size=1,
        location=None,
        payload={
            "data": [
                {
                    "id": 1,
                    "date_unix": 0,
                    "homeID": 10,
                    "awayID": 20,
                    "team_a_xg": 0,
                    "team_b_xg": None,
                    "status": "complete",
                }
            ]
        },
    )
    sample = normalize_match_sample(response, "2024/2025")
    assert sample.loc[0, "home_xg"] == 0
    assert sample.loc[0, "away_xg"] is None
    assert sample.loc[0, "provider_home_team_id"] == 10
    assert sample.loc[0, "provider_away_team_id"] == 20
    assert bool(sample.loc[0, "home_xg_present"])
    assert not bool(sample.loc[0, "away_xg_present"])


def test_timestamp_and_numeric_validation():
    response = FootyStatsResponse(
        "league-matches",
        {"season_id": 1},
        "2026-11-10T00:00:00+00:00",
        200,
        "application/json",
        1,
        None,
        {"data": [{"date_unix": 0}]},
    )
    sample = normalize_match_sample(response, "2024/2025")
    assert sample.loc[0, "kickoff_utc"] == "1970-01-01T00:00:00+00:00"
    assert finite_non_negative(0)
    assert not finite_non_negative(-1)
