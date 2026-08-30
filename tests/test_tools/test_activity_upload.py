"""Tests for the activity upload tools, against a mocked Endurain API."""

from __future__ import annotations

import pytest

from endurain_mcp.client import API_PREFIX, EndurainClient
from endurain_mcp.tools.activities import (
    MAX_UPLOAD_BYTES,
    _explain_upload_failure,
    _upload_activity_file,
)

BASE_URL = "http://endurain.test"
UPLOAD_URL = f"{BASE_URL}{API_PREFIX}/activities/create/upload"

FIT_BYTES = b"\x0e\x10\x43\x08.FIT-ish payload"


@pytest.fixture()
def fit_file(tmp_path):
    path = tmp_path / "ride.fit"
    path.write_bytes(FIT_BYTES)
    return path


@pytest.fixture()
def offline_client() -> EndurainClient:
    """A client that must not reach the network (no httpx_mock registered)."""
    return EndurainClient(base_url=BASE_URL, username="admin", password="admin")


class TestUploadSucceeds:
    def test_returns_every_activity_the_file_produced(self, client, mock_transport, fit_file):
        # One .fit can carry several activities; the server returns them all.
        mock_transport.add_response(
            method="POST",
            url=UPLOAD_URL,
            status_code=201,
            json=[
                {"id": 901, "name": "Morning Ride", "pace": 0.25},
                {"id": 902, "name": "Evening Ride"},
            ],
        )

        result = _upload_activity_file(client, str(fit_file))

        assert result["file"] == "ride.fit"
        assert result["created_count"] == 2
        assert [a["id"] for a in result["activities"]] == [901, 902]
        # _enrich_activity still runs over the created activities
        assert "pace_formatted" in result["activities"][0]

    def test_sends_the_file_as_multipart(self, client, mock_transport, fit_file):
        mock_transport.add_response(method="POST", url=UPLOAD_URL, status_code=201, json=[])

        _upload_activity_file(client, str(fit_file))

        upload = [r for r in mock_transport.get_requests() if r.url.path.endswith("/upload")][0]
        assert upload.headers["content-type"].startswith("multipart/form-data")
        assert b'name="file"' in upload.content
        assert b'filename="ride.fit"' in upload.content
        assert FIT_BYTES in upload.content

    def test_flags_a_file_that_parsed_into_nothing(self, client, mock_transport, fit_file):
        # The endpoint answers 201 with a null body when it parses no activity.
        mock_transport.add_response(method="POST", url=UPLOAD_URL, status_code=201, json=None)

        result = _upload_activity_file(client, str(fit_file))

        assert result["created_count"] == 0
        assert "no activity" in result["note"]


class TestUploadRejectsLocally:
    """These must fail before any request is made, hence no mocked transport."""

    def test_missing_file(self, offline_client, tmp_path):
        with pytest.raises(FileNotFoundError):
            _upload_activity_file(offline_client, str(tmp_path / "nope.fit"))

    def test_unsupported_extension(self, offline_client, tmp_path):
        path = tmp_path / "ride.csv"
        path.write_bytes(b"whatever")
        with pytest.raises(ValueError, match="Unsupported extension"):
            _upload_activity_file(offline_client, str(path))

    def test_empty_file(self, offline_client, tmp_path):
        path = tmp_path / "ride.fit"
        path.write_bytes(b"")
        with pytest.raises(ValueError, match="empty"):
            _upload_activity_file(offline_client, str(path))

    def test_file_over_the_cap(self, offline_client, tmp_path, monkeypatch):
        monkeypatch.setattr("endurain_mcp.tools.activities.MAX_UPLOAD_BYTES", 8)
        path = tmp_path / "ride.fit"
        path.write_bytes(b"more than eight bytes")
        with pytest.raises(ValueError, match="cap"):
            _upload_activity_file(offline_client, str(path))


class TestUploadFailures:
    @pytest.mark.parametrize(
        ("status", "detail", "expected"),
        [
            (406, "File extension not supported.", "extension rejected"),
            (413, "Payload too large", "cap"),
            (400, "Filename is required", "rejected before parsing"),
            (500, "Internal Server Error", "only in the server log"),
        ],
    )
    def test_error_status_becomes_an_actionable_message(
        self, client, mock_transport, fit_file, status, detail, expected
    ):
        mock_transport.add_response(
            method="POST", url=UPLOAD_URL, status_code=status, json={"detail": detail}
        )

        with pytest.raises(RuntimeError, match=expected):
            _upload_activity_file(client, str(fit_file))

    def test_unmapped_status_still_carries_the_detail(self, client, mock_transport, fit_file):
        mock_transport.add_response(
            method="POST", url=UPLOAD_URL, status_code=418, json={"detail": "teapot"}
        )

        with pytest.raises(RuntimeError, match="HTTP 418.*teapot"):
            _upload_activity_file(client, str(fit_file))

    def test_the_500_message_names_the_known_cause(self):
        class _Err:
            status_code = 500
            detail = "Internal Server Error"

        message = _explain_upload_failure(_Err(), "watch.fit")
        assert "Samsung Health" in message


class TestUploadSurvivesTokenExpiry:
    def test_401_retry_resends_the_whole_file(self, client, mock_transport, fit_file):
        """
        The client replays the request once after re-logging in. A file handle
        would be exhausted by then and the retry would upload zero bytes.
        """
        mock_transport.add_response(method="POST", url=UPLOAD_URL, status_code=401, json=None)
        # The forced re-auth goes through /auth/refresh before the replay
        mock_transport.add_response(
            method="POST",
            url=f"{BASE_URL}{API_PREFIX}/auth/refresh",
            json={"access_token": "acc2", "refresh_token": "ref2", "expires_in": 900},
        )
        mock_transport.add_response(
            method="POST", url=UPLOAD_URL, status_code=201, json=[{"id": 903, "name": "Ride"}]
        )

        result = _upload_activity_file(client, str(fit_file))

        assert result["created_count"] == 1
        uploads = [r for r in mock_transport.get_requests() if r.url.path.endswith("/upload")]
        assert len(uploads) == 2
        assert all(FIT_BYTES in r.content for r in uploads)


def test_cap_matches_the_server_side_limit():
    # backend/app/core/file_uploads.py: _MAX_ACTIVITY_BYTES / _MAX_GZIP_BYTES
    assert MAX_UPLOAD_BYTES == 200 * 1024 * 1024
