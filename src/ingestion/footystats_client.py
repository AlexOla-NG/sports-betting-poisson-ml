"""Small authenticated FootyStats API client for isolated ingestion proofs.

This module belongs to the ingestion stage. It performs read-only requests,
preserves response envelopes and pagination metadata, and never writes to the
canonical fixture or feature tables.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime
import math
import os
import re
from typing import Any, Mapping, Protocol

import pandas as pd
import requests


class HttpResponse(Protocol):
    """Subset of an HTTP response required by the client."""

    status_code: int
    headers: Mapping[str, str]
    content: bytes

    def json(self) -> Any:
        """Decode the response body as JSON."""


class HttpSession(Protocol):
    """Subset of a requests session required by the client."""

    def get(self, url: str, **kwargs: Any) -> HttpResponse:
        """Perform an HTTP GET."""


class FootyStatsError(RuntimeError):
    """Base error for safe FootyStats proof failures."""


class FootyStatsHTTPError(FootyStatsError):
    """HTTP error with credential-safe response diagnostics."""

    def __init__(
        self,
        status_code: int,
        content_type: str,
        body_prefix: str,
        retry_after: str | None,
        location: str | None,
    ) -> None:
        self.status_code = status_code
        self.content_type = content_type
        self.body_prefix = body_prefix
        self.retry_after = retry_after
        self.location = location
        super().__init__(
            f"FootyStats HTTP {status_code}; content_type={content_type!r}; "
            f"retry_after={retry_after!r}; location={location!r}; "
            f"body_prefix={body_prefix!r}"
        )


class FootyStatsResponseError(FootyStatsError):
    """Malformed or unsuccessful FootyStats API response."""


@dataclass(frozen=True)
class FootyStatsResponse:
    """Parsed response and non-secret transport metadata."""

    endpoint: str
    params: dict[str, Any]
    retrieved_at_utc: str
    status_code: int
    content_type: str
    response_size: int
    location: str | None
    payload: Any


def _safe_prefix(content: bytes, limit: int = 240) -> str:
    """Return a short response prefix with credential-like values redacted."""
    text = content[:limit].decode("utf-8", errors="replace")
    return re.sub(r"(?i)(key|api[_-]?key|token)(\s*[=:]\s*)[^&\s,}\"']+", r"\1\2[REDACTED]", text)


def _public_params(params: Mapping[str, Any]) -> dict[str, Any]:
    """Return request parameters excluding the authentication key."""
    return {key: value for key, value in params.items() if key != "key"}


class FootyStatsClient:
    """Authenticated, bounded FootyStats API client for the ingestion proof."""

    def __init__(
        self,
        api_key: str | None = None,
        session: HttpSession | None = None,
        base_url: str = "https://api.football-data-api.com",
        timeout: tuple[float, float] = (5.0, 20.0),
    ) -> None:
        """Configure the client without performing a request."""
        key = api_key if api_key is not None else os.environ.get("FOOTYSTATS_API_KEY")
        if not key or key == "...":
            raise ValueError("FOOTYSTATS_API_KEY is required")
        self._api_key = key
        self._session = session or requests.Session()
        self._base_url = base_url.rstrip("/")
        self._timeout = timeout

    def _get(self, endpoint: str, params: Mapping[str, Any]) -> FootyStatsResponse:
        """Perform one authenticated GET without retries or redirects."""
        request_params = dict(params)
        request_params["key"] = self._api_key
        try:
            response = self._session.get(
                f"{self._base_url}/{endpoint.lstrip('/')}",
                params=request_params,
                timeout=self._timeout,
                allow_redirects=False,
            )
        except requests.RequestException as exc:
            raise FootyStatsError(
                f"FootyStats request failed for {endpoint}: {type(exc).__name__}"
            ) from None

        content_type = response.headers.get("Content-Type", "")
        location = response.headers.get("Location")
        if response.status_code >= 400:
            raise FootyStatsHTTPError(
                response.status_code,
                content_type,
                _safe_prefix(response.content),
                response.headers.get("Retry-After"),
                location,
            )
        try:
            payload = response.json()
        except ValueError as exc:
            raise FootyStatsResponseError(
                f"FootyStats returned non-JSON from {endpoint}; "
                f"status={response.status_code}; content_type={content_type!r}; "
                f"response_size={len(response.content)}; "
                f"body_prefix={_safe_prefix(response.content)!r}"
            ) from exc

        if not isinstance(payload, Mapping):
            raise FootyStatsResponseError("FootyStats response must be a JSON object")
        return FootyStatsResponse(
            endpoint=endpoint,
            params=_public_params(request_params),
            retrieved_at_utc=datetime.now(UTC).isoformat(),
            status_code=response.status_code,
            content_type=content_type,
            response_size=len(response.content),
            location=location,
            payload=payload,
        )

    @staticmethod
    def _require_success(response: FootyStatsResponse) -> Mapping[str, Any]:
        """Validate the documented response envelope without altering its data."""
        payload = response.payload
        if payload.get("success") is False:
            raise FootyStatsResponseError("FootyStats API reported success=false")
        return payload

    def get_league_list(self) -> FootyStatsResponse:
        """Retrieve the account-visible competition and season list."""
        response = self._get("league-list", {})
        self._require_success(response)
        return response

    def get_league_matches(
        self,
        season_id: int | str,
        max_per_page: int = 1000,
    ) -> FootyStatsResponse:
        """Retrieve one documented match page without automatic pagination."""
        if not 1 <= max_per_page <= 1000:
            raise ValueError("max_per_page must be between 1 and 1000")
        response = self._get(
            "league-matches",
            {"season_id": season_id, "max_per_page": max_per_page},
        )
        self._require_success(response)
        return response


def find_match_collection(payload: Mapping[str, Any]) -> list[Mapping[str, Any]]:
    """Find the documented match collection or fail on ambiguity."""
    candidates: list[list[Mapping[str, Any]]] = []
    for key in ("data", "matches", "results"):
        value = payload.get(key)
        if isinstance(value, list) and all(isinstance(item, Mapping) for item in value):
            candidates.append(value)
    if len(candidates) != 1:
        raise FootyStatsResponseError("response has no unambiguous match collection")
    return candidates[0]


def normalize_match_sample(
    response: FootyStatsResponse,
    season_label: str,
) -> pd.DataFrame:
    """Normalize verified match fields while preserving null and zero xG."""
    records = find_match_collection(response.payload)
    rows: list[dict[str, Any]] = []
    for record in records:
        kickoff = record.get("date_unix")
        kickoff_utc = None
        if kickoff is not None:
            try:
                kickoff_utc = datetime.fromtimestamp(float(kickoff), tz=UTC).isoformat()
            except (TypeError, ValueError, OverflowError, OSError):
                kickoff_utc = None
        home_xg = record.get("team_a_xg")
        away_xg = record.get("team_b_xg")
        rows.append(
            {
                "provider": "footystats",
                "provider_match_id": record.get("id"),
                "provider_season_id": response.params.get("season_id"),
                "season_label": season_label,
                "provider_home_team_id": record.get(
                    "homeID", record.get("home_id", record.get("team_a_id"))
                ),
                "provider_away_team_id": record.get(
                    "awayID", record.get("away_id", record.get("team_b_id"))
                ),
                "home_team": record.get("home_name", record.get("team_a")),
                "away_team": record.get("away_name", record.get("team_b")),
                "kickoff_utc": kickoff_utc,
                "raw_status": record.get("status"),
                "home_goals": record.get("homeGoalCount", record.get("team_a_score")),
                "away_goals": record.get("awayGoalCount", record.get("team_b_score")),
                "home_xg": home_xg,
                "away_xg": away_xg,
                "home_xg_present": home_xg is not None,
                "away_xg_present": away_xg is not None,
                "retrieved_at_utc": response.retrieved_at_utc,
            }
        )
    return pd.DataFrame(rows)


def finite_non_negative(value: Any) -> bool:
    """Return whether a value is numeric, finite, and non-negative."""
    try:
        number = float(value)
    except (TypeError, ValueError):
        return False
    return math.isfinite(number) and number >= 0
