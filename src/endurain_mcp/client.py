"""Endurain API HTTP client with automatic token management."""

from __future__ import annotations

import logging
import os
import threading
import time
from collections.abc import Iterator
from typing import Any

import httpx

_log = logging.getLogger(__name__)


API_PREFIX = "/api/v1"
CLIENT_TYPE = "mobile"


class AuthenticationError(Exception):
    """Raised when authentication against Endurain fails."""


class EndurainAPIError(httpx.HTTPStatusError):
    """
    An Endurain API call came back with an error status.

    Subclasses ``httpx.HTTPStatusError`` so callers already catching the httpx
    exception keep working, and adds the server-supplied ``detail`` string,
    which ``raise_for_status()`` on its own throws away.
    """

    def __init__(
        self,
        message: str,
        *,
        request: httpx.Request,
        response: httpx.Response,
        detail: str | None = None,
    ) -> None:
        super().__init__(message, request=request, response=response)
        self.status_code = response.status_code
        self.detail = detail


def _detail_from_response(response: httpx.Response) -> str | None:
    """Extract FastAPI's ``detail`` field, falling back to the raw body."""
    try:
        payload = response.json()
    except ValueError:
        return response.text.strip()[:200] or None
    if isinstance(payload, dict) and payload.get("detail") is not None:
        detail = payload["detail"]
        return detail if isinstance(detail, str) else str(detail)
    return None


def _iter_body_parts(kwargs: dict[str, Any]) -> Iterator[tuple[str, Any]]:
    """Yield ``(label, payload)`` for every request body carried in kwargs."""
    content = kwargs.get("content")
    if content is not None:
        yield "content", content

    files = kwargs.get("files")
    if files is None:
        return
    items = files.items() if isinstance(files, dict) else files
    for field, value in items:
        # httpx takes either the raw payload or a (filename, payload, type) tuple
        if isinstance(value, tuple):
            value = value[1] if len(value) > 1 else None
        yield f"files[{field}]", value


def _reject_unreplayable_body(kwargs: dict[str, Any]) -> None:
    """
    Refuse request bodies that cannot survive the 401 retry.

    ``_request`` replays the call once after a forced re-login, reusing the
    same kwargs. A file object has already been consumed by then, so the retry
    would silently send zero bytes instead of the upload. Callers pass bytes.
    """
    for label, value in _iter_body_parts(kwargs):
        if hasattr(value, "read"):
            raise TypeError(
                f"{label} must be bytes, not a file-like object: the 401 retry "
                "would re-send an already-consumed stream"
            )


class EndurainClient:
    """
    Thread-safe HTTP client for the Endurain REST API.

    Handles OAuth2 password-flow authentication for mobile clients,
    automatic token refresh on expiry, and progressive re-login on
    refresh-token expiry.

    Configuration is read from environment variables:
        ENDURAIN_BASE_URL  – Base URL of the Endurain instance (required)
        ENDURAIN_USERNAME  – Login username (required)
        ENDURAIN_PASSWORD  – Login password (required)
    """

    def __init__(
        self,
        base_url: str | None = None,
        username: str | None = None,
        password: str | None = None,
    ) -> None:
        self._base_url = (base_url or os.environ.get("ENDURAIN_BASE_URL", "")).rstrip("/")
        self._username = username or os.environ.get("ENDURAIN_USERNAME", "")
        self._password = password or os.environ.get("ENDURAIN_PASSWORD", "")

        if not self._base_url:
            raise ValueError("ENDURAIN_BASE_URL must be set")
        if not self._username:
            raise ValueError("ENDURAIN_USERNAME must be set")
        if not self._password:
            raise ValueError("ENDURAIN_PASSWORD must be set")

        self._access_token: str | None = None
        self._refresh_token: str | None = None
        self._expires_at: float = 0.0  # epoch seconds
        self._lock = threading.Lock()

        self._http = httpx.Client(
            base_url=self._base_url,
            timeout=30.0,
            headers={"X-Client-Type": CLIENT_TYPE},
        )

    # ------------------------------------------------------------------
    # Authentication
    # ------------------------------------------------------------------

    def _login(self) -> None:
        """Perform username/password login and store tokens."""
        response = self._http.post(
            f"{API_PREFIX}/auth/login",
            data={"username": self._username, "password": self._password},
        )
        if response.status_code != 200:
            _log.debug("Login error response: %s", response.text)
            raise AuthenticationError(f"Login failed (HTTP {response.status_code})")
        data = response.json()
        self._store_tokens(data)

    def _refresh(self) -> bool:
        """
        Try to refresh the access token using the stored refresh token.

        Returns True on success, False when the refresh token has expired
        (caller should fall back to full re-login).
        """
        if not self._refresh_token:
            return False
        response = self._http.post(
            f"{API_PREFIX}/auth/refresh",
            headers={"Authorization": f"Bearer {self._refresh_token}"},
        )
        if response.status_code == 401:
            # Refresh token expired – need a new login
            return False
        if response.status_code != 200:
            _log.debug("Token refresh error response: %s", response.text)
            raise AuthenticationError(f"Token refresh failed (HTTP {response.status_code})")
        data = response.json()
        self._store_tokens(data)
        return True

    def _store_tokens(self, data: dict[str, Any]) -> None:
        self._access_token = data["access_token"]
        self._refresh_token = data.get("refresh_token")
        expires_in: int = data.get("expires_in", 900)
        # Subtract 30 s as a safety buffer
        self._expires_at = time.monotonic() + max(expires_in - 30, 0)

    def _ensure_authenticated(self) -> str:
        """Return a valid access token, refreshing or re-logging-in as needed."""
        with self._lock:
            now = time.monotonic()
            if self._access_token and now < self._expires_at:
                return self._access_token  # still valid

            # Try to refresh first (cheaper than full login)
            if self._refresh_token:
                if self._refresh():
                    return self._access_token  # type: ignore[return-value]

            # Fall back to full login
            self._login()
            return self._access_token  # type: ignore[return-value]

    # ------------------------------------------------------------------
    # HTTP helpers
    # ------------------------------------------------------------------

    def _auth_headers(self) -> dict[str, str]:
        token = self._ensure_authenticated()
        return {"Authorization": f"Bearer {token}"}

    def _request(self, method: str, path: str, **kwargs: Any) -> Any:
        """Execute a request, retrying once on 401 (token invalidated server-side)."""
        _reject_unreplayable_body(kwargs)
        headers = self._auth_headers()
        headers.update(kwargs.pop("headers", {}))
        response = self._http.request(method, f"{API_PREFIX}{path}", headers=headers, **kwargs)

        if response.status_code == 401:
            # Force re-login and retry exactly once
            with self._lock:
                self._access_token = None
                self._expires_at = 0.0
            headers = self._auth_headers()
            response = self._http.request(method, f"{API_PREFIX}{path}", headers=headers, **kwargs)

        if response.is_error:
            detail = _detail_from_response(response)
            message = f"HTTP {response.status_code} for {method} {API_PREFIX}{path}"
            raise EndurainAPIError(
                f"{message}: {detail}" if detail else message,
                request=response.request,
                response=response,
                detail=detail,
            )

        # Some endpoints return 204 No Content or an empty body
        if response.status_code == 204 or not response.content.strip():
            return None
        try:
            return response.json()
        except Exception:
            return None

    def get(self, path: str, **kwargs: Any) -> Any:
        return self._request("GET", path, **kwargs)

    def post(self, path: str, **kwargs: Any) -> Any:
        return self._request("POST", path, **kwargs)

    def put(self, path: str, **kwargs: Any) -> Any:
        return self._request("PUT", path, **kwargs)

    def delete(self, path: str, **kwargs: Any) -> Any:
        return self._request("DELETE", path, **kwargs)

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def close(self) -> None:
        self._http.close()

    def __enter__(self) -> "EndurainClient":
        return self

    def __exit__(self, *_: object) -> None:
        self.close()
