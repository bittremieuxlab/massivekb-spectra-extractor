"""Tests for the pure-Python ProteoSAFe metadata downloader."""

from __future__ import annotations

import io
import urllib.error
import zipfile
from email.message import Message
from pathlib import Path
from typing import Any

import pytest

from massivekb_extractor.proteosafe import (
    DEFAULT_HTTP_TIMEOUT,
    MetadataDownloadError,
    download_proteosafe_metadata,
    parse_task_ids,
    validate_task_id,
)


def _make_zip_bytes(entries: dict[str, bytes]) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for name, data in entries.items():
            zf.writestr(name, data)
    return buf.getvalue()


def test_validate_task_id_accepts_safe_and_rejects_unsafe() -> None:
    assert validate_task_id("  abc123_def-4.5  ") == "abc123_def-4.5"
    for bad in (
        "",
        "   ",
        ".",
        "..",
        ".hidden",
        "a..b",
        "../etc",
        "a/b",
        "id;rm",
        "id?foo=1",
        "has space",
    ):
        with pytest.raises(ValueError, match="Invalid task_id"):
            validate_task_id(bad)


def test_download_proteosafe_metadata_extracts_first_tsv(
    tmp_path: Path,
) -> None:
    payload = _make_zip_bytes(
        {
            "params.xml": b"<params/>",
            "__MACOSX/._a.tsv": b"junk",
            "sub/b.tsv": b"filename\tscan\nb.mzML\t2\n",
            "sub/a.tsv": b"filename\tscan\na.mzML\t1\n",
        }
    )
    seen_requests: list[Any] = []

    def _fake_opener(req: Any, timeout: float = 60.0) -> io.BytesIO:
        seen_requests.append((req, timeout))
        return io.BytesIO(payload)

    out_tsv = tmp_path / "out" / "meta.tsv"
    res = download_proteosafe_metadata(
        "task_42",
        out_tsv,
        base_url="https://example.org/DownloadResult",
        view="custom_view",
        timeout=15.0,
        opener=_fake_opener,
    )

    assert res == out_tsv
    assert out_tsv.read_text(encoding="utf-8") == (
        "filename\tscan\na.mzML\t1\n"
    )
    assert len(seen_requests) == 1
    req, timeout = seen_requests[0]
    assert req.get_method() == "POST"
    assert req.get_header("User-agent").startswith(
        "massivekb-spectra-extractor/"
    )
    assert req.full_url == (
        "https://example.org/DownloadResult?view=custom_view&task=task_42"
    )
    assert timeout == pytest.approx(15.0)
    # Temp staging directory and .part files must be cleaned up.
    assert [p.name for p in out_tsv.parent.iterdir()] == ["meta.tsv"]


def test_download_proteosafe_metadata_retries_503_and_fails_404(
    tmp_path: Path,
) -> None:
    payload = _make_zip_bytes({"spectra.tsv": b"filename\tscan\nr.mzML\t5\n"})
    attempts = 0
    sleeps: list[float] = []

    def _flaky_opener(req: Any, timeout: float = 60.0) -> io.BytesIO:
        nonlocal attempts
        attempts += 1
        if attempts < 3:
            raise urllib.error.HTTPError(
                req.full_url, 503, "Service Unavailable", Message(), None
            )
        return io.BytesIO(payload)

    out = tmp_path / "retried.tsv"
    download_proteosafe_metadata(
        "task99",
        out,
        max_retries=3,
        backoff_sec=1.0,
        opener=_flaky_opener,
        sleep_fn=sleeps.append,
    )
    assert attempts == 3
    assert sleeps == [1.0, 2.0]
    assert "r.mzML" in out.read_text(encoding="utf-8")

    # Permanent 404 must not retry.
    calls_404 = 0

    def _opener_404(req: Any, timeout: float = 60.0) -> io.BytesIO:
        nonlocal calls_404
        calls_404 += 1
        raise urllib.error.HTTPError(
            req.full_url, 404, "Not Found", Message(), None
        )

    with pytest.raises(MetadataDownloadError, match="HTTP 404"):
        download_proteosafe_metadata(
            "missing",
            tmp_path / "nope.tsv",
            max_retries=3,
            opener=_opener_404,
            sleep_fn=lambda _s: None,
        )
    assert calls_404 == 1


def test_download_proteosafe_metadata_raises_when_no_tsv_in_zip(
    tmp_path: Path,
) -> None:
    payload = _make_zip_bytes({"params.xml": b"<params/>"})
    calls = 0

    def _opener(_req: Any, timeout: float = 60.0) -> io.BytesIO:
        nonlocal calls
        calls += 1
        return io.BytesIO(payload)

    with pytest.raises(MetadataDownloadError, match=r"No \.tsv file"):
        download_proteosafe_metadata(
            "notsv",
            tmp_path / "empty.tsv",
            max_retries=3,
            opener=_opener,
            sleep_fn=lambda _s: None,
        )
    # Permanent missing-.tsv archive error must not waste retries.
    assert calls == 1


def test_download_proteosafe_logs_warning_only_on_retry(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    payload = _make_zip_bytes({"spectra.tsv": b"filename\tscan\nr.mzML\t1\n"})
    with caplog.at_level("WARNING", logger="massivekb_extractor.proteosafe"):
        download_proteosafe_metadata(
            "task_clean",
            tmp_path / "clean.tsv",
            opener=lambda _req, timeout=60.0: io.BytesIO(payload),
            sleep_fn=lambda _s: None,
        )
    assert caplog.records == []

    attempts = 0

    def _flaky_opener(req: Any, timeout: float = 60.0) -> io.BytesIO:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise urllib.error.HTTPError(
                req.full_url, 503, "Service Unavailable", Message(), None
            )
        return io.BytesIO(payload)

    with caplog.at_level("WARNING", logger="massivekb_extractor.proteosafe"):
        download_proteosafe_metadata(
            "task_flaky",
            tmp_path / "flaky.tsv",
            max_retries=3,
            backoff_sec=2.0,
            opener=_flaky_opener,
            sleep_fn=lambda _s: None,
        )
    assert len(caplog.records) == 1
    msg = caplog.records[0].getMessage()
    assert "task_flaky" in msg
    assert "1/3" in msg
    assert "2.0s" in msg


def test_download_proteosafe_rejects_non_http_url_scheme(
    tmp_path: Path,
) -> None:
    with pytest.raises(ValueError, match="http"):
        download_proteosafe_metadata(
            "task1",
            tmp_path / "out.tsv",
            base_url="file:///etc/passwd",
        )


def test_download_proteosafe_default_timeout_handles_slow_responses(
    tmp_path: Path,
) -> None:
    payload = _make_zip_bytes({"spectra.tsv": b"filename\tscan\nr.mzML\t1\n"})
    seen_timeouts: list[float] = []

    def _opener(_req: Any, timeout: float = 0.0) -> io.BytesIO:
        seen_timeouts.append(timeout)
        return io.BytesIO(payload)

    assert pytest.approx(600.0) == DEFAULT_HTTP_TIMEOUT
    download_proteosafe_metadata(
        "slow_task",
        tmp_path / "slow.tsv",
        opener=_opener,
    )
    assert seen_timeouts == [pytest.approx(600.0)]


def test_parse_task_ids_single_comma_separated_and_sequence() -> None:
    assert parse_task_ids("abc123") == ["abc123"]
    assert parse_task_ids(" id1 , id2 ") == ["id1", "id2"]
    assert parse_task_ids(["id1", "id2", "id3"]) == ["id1", "id2", "id3"]
    assert parse_task_ids(("task_a", "task-b.1")) == ["task_a", "task-b.1"]


def test_parse_task_ids_rejects_empty_duplicates_booleans_and_unsafe() -> None:
    bad_inputs: list[Any] = [
        "",
        "   ",
        "id1,",
        ",id1",
        "id1,,id2",
        "id1, ,id2",
        [],
        ["id1", ""],
        ["id1", "id1"],
        "id1,id1",
        "id1, id1",
        "ok,../bad",
        "ok,has space",
        True,
        False,
        ["id1", True],
    ]
    for bad in bad_inputs:
        with pytest.raises(ValueError):
            parse_task_ids(bad)
