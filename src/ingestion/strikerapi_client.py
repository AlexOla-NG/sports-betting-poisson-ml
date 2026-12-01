"""Small authenticated StrikerAPI client for isolated ingestion proofs.

This module belongs to the ingestion stage and performs read-only,
bounded REST calls. It does not write canonical fixtures or feature tables.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime
import math
import os
import re
from typing import Any, Mapping, Protocol

import requests


class HttpResponse(Protocol):
    """Subset of an HTTP response required by the client."""

    status_code: int
    headers: Mapping[str, str]
    content: bytes

    def json(self) -> Any:
        """Decode the JSON response body."""


class HttpSession(Protocol):
    """Subset of an HTTP session required by the client."""

    def post(self, url: str, **kwargs: Any) -> HttpResponse:
        """Perform an HTTP POST."""


class StrikerAPIError(RuntimeError):
    """Base credential-safe StrikerAPI error."""


class StrikerAPIHTTPError(StrikerAPIError):
    """HTTP failure with non-secret response diagnostics."""

    def __init__(
        self,
        status_code: int,
        content_type: str,
        body_prefix: str,
        credits_used: str | None,
        credits_remaining: str | None,
        location: str | None,
    ) -> None:
        self.status_code = status_code
        self.content_type = content_type
        self.body_prefix = body_prefix
        self.credits_used = credits_used
        self.credits_remaining = credits_remaining
        self.location = location
        super().__init__(
            f"StrikerAPI HTTP {status_code}; content_type={content_type!r}; "
            f"x-credits-used={credits_used!r}; "
            f"x-credits-remaining={credits_remaining!r}; "
            f"location={location!r}; body_prefix={body_prefix!r}"
        )


class StrikerAPIEnvelopeError(StrikerAPIError):
    """Malformed JSON or unsuccessful API envelope."""


@dataclass(frozen=True)
class StrikerAPIResponse:
    """Parsed StrikerAPI response and transport metadata."""

    tool: str
    body: dict[str, Any]
    retrieved_at_utc: str
    status_code: int
    content_type: str
    raw_response_size: int
    credits_used: str | None
    credits_remaining: str | None
    location: str | None
    payload: Mapping[str, Any]
    raw_content: bytes


def load_dotenv_key(path: str = ".env") -> str | None:
    """Read one key from dotenv syntax without executing dotenv contents."""
    try:
        with open(path, "r", encoding="utf-8") as handle:
            for raw_line in handle:
                line = raw_line.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                name, value = line.split("=", 1)
                if name.strip() != "STRIKERAPI_API_KEY":
                    continue
                value = value.strip()
                if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
                    value = value[1:-1]
                return value if value and value != "..." else None
    except FileNotFoundError:
        return None
    return None


def resolve_strikerapi_key(api_key: str | None = None) -> str:
    """Resolve the API key without exposing it in diagnostics."""
    key = api_key if api_key is not None else os.environ.get("STRIKERAPI_API_KEY")
    if not key or key == "...":
        key = load_dotenv_key()
    if not key or key == "...":
        raise ValueError("STRIKERAPI_API_KEY is required")
    return key


def _safe_prefix(content: bytes, limit: int = 240) -> str:
    """Return a short, credential-redacted response prefix."""
    text = content[:limit].decode("utf-8", errors="replace")
    text = re.sub(
        r"(?i)(x-api-key|api[_-]?key|authorization|token)(\s*[=:]\s*)[^&\s,}\"']+",
        r"\1\2[REDACTED]",
        text,
    )
    return text


class StrikerAPIClient:
    """Authenticated, redirect-disabled StrikerAPI REST client."""

    def __init__(
        self,
        api_key: str | None = None,
        session: HttpSession | None = None,
        base_url: str = "https://mcp.strikerapi.com",
        timeout: tuple[float, float] = (5.0, 20.0),
    ) -> None:
        """Configure the client without making a request."""
        self._api_key = resolve_strikerapi_key(api_key)
        self._session = session or requests.Session()
        self._base_url = base_url.rstrip("/")
        self._timeout = timeout

    def call(self, tool: str, body: Mapping[str, Any]) -> StrikerAPIResponse:
        """Perform one POST with no retries or redirects."""
        try:
            response = self._session.post(
                f"{self._base_url}/v1/{tool}",
                headers={"x-api-key": self._api_key, "Accept": "application/json"},
                json=dict(body),
                timeout=self._timeout,
                allow_redirects=False,
            )
        except requests.RequestException as exc:
            raise StrikerAPIError(
                f"StrikerAPI request failed for {tool}: {type(exc).__name__}"
            ) from None

        content_type = response.headers.get("Content-Type", "")
        headers = {str(key).lower(): str(value) for key, value in response.headers.items()}
        credits_used = headers.get("x-credits-used")
        credits_remaining = headers.get("x-credits-remaining")
        location = response.headers.get("Location")
        if response.status_code in (401, 403, 402, 429) or response.status_code >= 400:
            raise StrikerAPIHTTPError(
                response.status_code,
                content_type,
                _safe_prefix(response.content),
                credits_used,
                credits_remaining,
                location,
            )
        if location:
            raise StrikerAPIHTTPError(
                response.status_code,
                content_type,
                _safe_prefix(response.content),
                credits_used,
                credits_remaining,
                location,
            )
        try:
            payload = response.json()
        except ValueError as exc:
            raise StrikerAPIEnvelopeError(
                f"StrikerAPI returned malformed JSON for {tool}; "
                f"status={response.status_code}; content_type={content_type!r}; "
                f"response_size={len(response.content)}"
            ) from exc
        if not isinstance(payload, Mapping):
            raise StrikerAPIEnvelopeError("StrikerAPI response must be a JSON object")
        if "data" not in payload:
            raise StrikerAPIEnvelopeError("StrikerAPI response envelope has no data field")
        return StrikerAPIResponse(
            tool=tool,
            body=dict(body),
            retrieved_at_utc=datetime.now(UTC).isoformat(),
            status_code=response.status_code,
            content_type=content_type,
            raw_response_size=len(response.content),
            credits_used=credits_used,
            credits_remaining=credits_remaining,
            location=location,
            payload=payload,
            raw_content=response.content,
        )


def finite_non_negative(value: Any) -> bool:
    """Return whether a value is numeric, finite, and non-negative."""
    try:
        number = float(value)
    except (TypeError, ValueError):
        return False
    return math.isfinite(number) and number >= 0
