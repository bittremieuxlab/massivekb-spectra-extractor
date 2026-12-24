"""Tests for MassIVE FTP path rewriting, retries, and cleanup."""

from __future__ import annotations

import hashlib
from ftplib import error_perm, error_temp
from pathlib import Path
from typing import Any

import pytest

from massivekb_extractor.ftp import (
    FTPDownloader,
    PermanentDownloadError,
    TransientDownloadError,
    _is_ftp_not_found,
    candidate_ftp_roots,
    download_spectrum_file,
    extract_dataset_id,
    fetch_spectrum_file,
    normalize_remote_path,
)


def test_normalize_remote_path_rewrites_known_quirks() -> None:
    msv_80620 = "MSV000080620/ccms_peak/RAW/day1_a_b_c_ABC123_e_x.mzML"
    assert (
        normalize_remote_path(msv_80620)
        == "MSV000080620/ccms_peak/ABC/ABC123/day1_a_b_c_ABC123_e_x.mzXML"
    )
    # Malformed MSV000080620 path (!= 7 segments) does not crash.
    short_80620 = "MSV000080620/ccms_peak/RAW/unexpected.mzML"
    assert normalize_remote_path(short_80620) == short_80620

    msv_83508 = "MSV000083508/ccms_peak_centroided/run1.mzML"
    assert (
        normalize_remote_path(msv_83508) == "MSV000083508/ccms_peak/run1.mzML"
    )


def test_extract_dataset_id() -> None:
    assert (
        extract_dataset_id("MSV000080620/ccms_peak/run1.mzML")
        == "MSV000080620"
    )
    assert extract_dataset_id("PXD012345/raw/sample.mzML") == "PXD012345"
    assert extract_dataset_id("local/sample.mzML") is None


def test_candidate_ftp_roots_prioritizes_ccms_peak() -> None:
    assert candidate_ftp_roots("MSV000080620/ccms_peak/a.mzML") == (
        "z01",
        "x01",
        "v01",
    )
    assert candidate_ftp_roots("MSV000080620/peak/a.mzML") == (
        "v01",
        "x01",
        "z01",
    )


class _FakeFTP:
    """In-memory fake FTP client for testing download behavior."""

    def __init__(
        self,
        files: dict[str, bytes],
        transient_failures: int = 0,
        size_map: dict[str, int | None] | None = None,
        *,
        require_binary_for_size: bool = False,
    ) -> None:
        self.files = files
        self.transient_failures = transient_failures
        self.size_map = size_map or {}
        self.require_binary_for_size = require_binary_for_size
        self.binary_mode = False
        self.voidcmds: list[str] = []
        self.attempts = 0
        self.requested: list[str] = []

    def __enter__(self) -> _FakeFTP:
        return self

    def __exit__(self, *_args: Any) -> None:
        return None

    def login(self) -> None:
        return None

    def voidcmd(self, cmd: str) -> str:
        self.voidcmds.append(cmd)
        if cmd.upper() == "TYPE I":
            self.binary_mode = True
        return "200 OK"

    def size(self, path: str) -> int | None:
        if self.require_binary_for_size and not self.binary_mode:
            raise error_perm("550 SIZE not allowed in ASCII mode")
        if path in self.size_map:
            return self.size_map[path]
        if path in self.files:
            return len(self.files[path])
        raise error_perm("550 Not found")

    def retrbinary(self, cmd: str, callback: Any) -> None:
        self.attempts += 1
        remote_path = cmd.removeprefix("RETR ")
        self.requested.append(remote_path)
        if self.transient_failures > 0:
            self.transient_failures -= 1
            raise error_temp("421 Service temporarily unavailable")
        if remote_path not in self.files:
            raise error_perm(f"550 {remote_path}: No such file")
        callback(self.files[remote_path])


def test_download_falls_back_to_x01_and_cleans_part_file(
    tmp_path: Path,
) -> None:
    payload = b"<mzML>ok</mzML>"
    ftp = _FakeFTP({"x01/MSV000080001/peak/run1.mzML": payload})

    resolved, local = download_spectrum_file(
        "MSV000080001/peak/run1.mzML",
        dest_dir=tmp_path,
        ftp_factory=lambda _h, _t: ftp,
        sleep_fn=lambda _s: None,
    )

    assert resolved == "MSV000080001/peak/run1.mzML"
    assert local.read_bytes() == payload
    assert not (tmp_path / "run1.mzML.part").exists()
    assert ftp.requested == [
        "x01/MSV000080001/peak/run1.mzML",
    ]


def test_download_retries_transient_error_then_succeeds(
    tmp_path: Path,
) -> None:
    payload = b"<mzML>retried</mzML>"
    ftp = _FakeFTP(
        {"z01/MSV000080001/ccms_peak/run1.mzML": payload},
        transient_failures=2,
    )
    sleeps: list[float] = []

    _, local = download_spectrum_file(
        "MSV000080001/ccms_peak/run1.mzML",
        dest_dir=tmp_path,
        max_retries=3,
        ftp_factory=lambda _h, _t: ftp,
        sleep_fn=sleeps.append,
    )

    assert local.read_bytes() == payload
    assert len(sleeps) == 2


def test_download_raises_transient_after_exhausting_retries(
    tmp_path: Path,
) -> None:
    ftp = _FakeFTP(
        {"v01/MSV000080001/peak/run1.mzML": b"abc"},
        transient_failures=10,
    )

    with pytest.raises(TransientDownloadError):
        download_spectrum_file(
            "MSV000080001/peak/run1.mzML",
            dest_dir=tmp_path,
            max_retries=2,
            ftp_factory=lambda _h, _t: ftp,
            sleep_fn=lambda _s: None,
        )
    assert list(tmp_path.iterdir()) == []


def test_download_raises_permanent_when_missing_in_all_roots(
    tmp_path: Path,
) -> None:
    ftp = _FakeFTP({})

    with pytest.raises(PermanentDownloadError):
        download_spectrum_file(
            "MSV000080001/peak/missing.mzML",
            dest_dir=tmp_path,
            ftp_factory=lambda _h, _t: ftp,
            sleep_fn=lambda _s: None,
        )
    # Zero orphan files left behind.
    assert list(tmp_path.iterdir()) == []


def test_download_detects_truncated_transfer_as_transient(
    tmp_path: Path,
) -> None:
    ftp = _FakeFTP(
        {"v01/MSV000080001/peak/trunc.mzML": b"short"},
        size_map={"v01/MSV000080001/peak/trunc.mzML": 100},
    )

    with pytest.raises(TransientDownloadError, match="size mismatch"):
        download_spectrum_file(
            "MSV000080001/peak/trunc.mzML",
            dest_dir=tmp_path,
            max_retries=2,
            ftp_factory=lambda _h, _t: ftp,
            sleep_fn=lambda _s: None,
        )
    assert list(tmp_path.iterdir()) == []


def test_download_resolves_local_mirror_without_ftp(tmp_path: Path) -> None:
    mirror = tmp_path / "mirror"
    target = mirror / "MSV000080001" / "peak" / "run1.mzML"
    target.parent.mkdir(parents=True)
    target.write_bytes(b"<mzML>local</mzML>")

    def _fail_ftp(*_args: Any) -> Any:
        raise AssertionError("FTP should not be called when mirror hits")

    resolved, local = download_spectrum_file(
        "MSV000080001/peak/run1.mzML",
        dest_dir=tmp_path / "out",
        local_mirror_dir=mirror,
        ftp_factory=_fail_ftp,
    )
    assert resolved == "MSV000080001/peak/run1.mzML"
    assert local == target


def test_fetch_spectrum_file_records_exact_fallback_root_and_mirror(
    tmp_path: Path,
) -> None:
    payload = b"<mzML>x01</mzML>"
    ftp = _FakeFTP({"x01/MSV000080001/peak/run1.mzML": payload})

    dl = fetch_spectrum_file(
        "MSV000080001/peak/run1.mzML",
        dest_dir=tmp_path / "dl",
        host="ftp.example.org",
        ftp_factory=lambda _h, _t: ftp,
        sleep_fn=lambda _s: None,
    )
    assert dl.ftp_root == "x01"
    assert dl.from_mirror is False
    assert dl.source_location == "ftp://ftp.example.org/x01/MSV000080001/peak"

    mirror = tmp_path / "mirror"
    m_file = mirror / "MSV000080001" / "peak" / "run1.mzML"
    m_file.parent.mkdir(parents=True)
    m_file.write_bytes(payload)
    dl_mirror = fetch_spectrum_file(
        "MSV000080001/peak/run1.mzML",
        dest_dir=tmp_path / "unused",
        local_mirror_dir=mirror,
    )
    assert dl_mirror.from_mirror is True
    assert dl_mirror.ftp_root is None
    assert dl_mirror.source_location == m_file.resolve().parent.as_uri()


def test_ftp_downloader_reuses_connection_caches_root_and_disk_cache(
    tmp_path: Path,
) -> None:
    p1 = b"<mzML>run1</mzML>"
    p2 = b"<mzML>run2</mzML>"
    ftp = _FakeFTP(
        {
            "x01/MSV000080001/peak/r1.mzML": p1,
            "x01/MSV000080001/peak/r2.mzML": p2,
        }
    )
    connections = 0

    def _factory(_h: str, _t: float) -> _FakeFTP:
        nonlocal connections
        connections += 1
        return ftp

    cache_dir = tmp_path / "cache"
    with FTPDownloader(
        host="ftp.example.org",
        download_cache_dir=cache_dir,
        ftp_factory=_factory,
        sleep_fn=lambda _s: None,
    ) as dl:
        r1 = dl.fetch("MSV000080001/peak/r1.mzML", dest_dir=tmp_path / "w")
        r2 = dl.fetch("MSV000080001/peak/r2.mzML", dest_dir=tmp_path / "w")

    # Single FTP connection reused across runs; SHA-1 computed live.
    assert connections == 1
    assert r1.ftp_root == "x01"
    assert r2.ftp_root == "x01"
    assert r1.sha1 == hashlib.sha1(p1).hexdigest()
    assert r2.sha1 == hashlib.sha1(p2).hexdigest()
    assert r1.from_mirror is True
    assert r1.local_path == cache_dir / "MSV000080001/peak/r1.mzML"

    # Re-fetching with the same download_cache_dir makes zero FTP calls.
    def _fail_ftp(*_args: Any) -> Any:
        raise AssertionError("Cache hit must not contact FTP")

    r1_cached = fetch_spectrum_file(
        "MSV000080001/peak/r1.mzML",
        download_cache_dir=cache_dir,
        ftp_factory=_fail_ftp,
    )
    assert r1_cached.from_mirror is True
    assert r1_cached.cache_hit is True
    assert r1_cached.ftp_root == "x01"
    assert (
        r1_cached.source_location
        == "ftp://ftp.example.org/x01/MSV000080001/peak"
    )
    assert r1_cached.sha1 == hashlib.sha1(p1).hexdigest()
    assert r1_cached.local_path.read_bytes() == p1


def test_normalize_remote_path_can_disable_quirks_and_use_custom_map() -> None:
    msv_83508 = "MSV000083508/ccms_peak_centroided/run1.mzML"
    assert (
        normalize_remote_path(msv_83508, apply_massive_quirks=False)
        == msv_83508
    )
    assert (
        normalize_remote_path(
            "custom/raw/sample.mzML",
            apply_massive_quirks=False,
            path_replacements={"custom/raw": "custom/mzml"},
        )
        == "custom/mzml/sample.mzML"
    )


def test_rootless_ftp_and_mirror_raw_path_preservation(tmp_path: Path) -> None:
    payload = b"<mzML>rootless</mzML>"
    ftp = _FakeFTP({"pride/data/run1.mzML": payload})

    assert candidate_ftp_roots("pride/data/run1.mzML", roots=[""]) == ("",)
    assert candidate_ftp_roots("pride/data/run1.mzML", roots=["/"]) == ("",)

    dl = fetch_spectrum_file(
        "pride/data/run1.mzML",
        dest_dir=tmp_path / "dl",
        host="ftp.pride.ebi.ac.uk",
        roots=[""],
        apply_massive_quirks=False,
        ftp_factory=lambda _h, _t: ftp,
        sleep_fn=lambda _s: None,
    )
    assert dl.ftp_root == ""
    assert dl.source_location == "ftp://ftp.pride.ebi.ac.uk/pride/data"
    assert ftp.requested == ["pride/data/run1.mzML"]

    # Local mirror storing un-rewritten raw path preserves that path.
    mirror = tmp_path / "mirror"
    raw_rel = "MSV000083508/ccms_peak_centroided/run1.mzML"
    target = mirror / raw_rel
    target.parent.mkdir(parents=True)
    target.write_bytes(payload)
    dl_m = fetch_spectrum_file(raw_rel, local_mirror_dir=mirror)
    assert dl_m.from_mirror is True
    assert dl_m.resolved_path == raw_rel
    assert dl_m.local_path == target


def test_download_logs_warning_only_on_transient_retry(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    payload = b"<mzML>ok</mzML>"
    clean_ftp = _FakeFTP({"z01/MSV000080001/ccms_peak/clean.mzML": payload})
    with caplog.at_level("WARNING", logger="massivekb_extractor.ftp"):
        fetch_spectrum_file(
            "MSV000080001/ccms_peak/clean.mzML",
            dest_dir=tmp_path / "clean",
            ftp_factory=lambda _h, _t: clean_ftp,
            sleep_fn=lambda _s: None,
        )
    assert caplog.records == []

    flaky_ftp = _FakeFTP(
        {"z01/MSV000080001/ccms_peak/flaky.mzML": payload},
        transient_failures=1,
    )
    with caplog.at_level("WARNING", logger="massivekb_extractor.ftp"):
        fetch_spectrum_file(
            "MSV000080001/ccms_peak/flaky.mzML",
            dest_dir=tmp_path / "flaky",
            max_retries=3,
            backoff_sec=1.5,
            ftp_factory=lambda _h, _t: flaky_ftp,
            sleep_fn=lambda _s: None,
        )
    assert len(caplog.records) == 1
    msg = caplog.records[0].getMessage()
    assert "z01/MSV000080001/ccms_peak/flaky.mzML" in msg
    assert "1/3" in msg
    assert "1.5s" in msg


def test_ftp_switches_to_binary_mode_before_size(tmp_path: Path) -> None:
    payload = b"<mzML>strict-vsftpd</mzML>"
    ftp = _FakeFTP(
        {"v01/MSV000080001/peak/run1.mzML": payload},
        require_binary_for_size=True,
    )
    dl = fetch_spectrum_file(
        "MSV000080001/peak/run1.mzML",
        dest_dir=tmp_path,
        ftp_factory=lambda _h, _t: ftp,
        sleep_fn=lambda _s: None,
    )
    assert "TYPE I" in ftp.voidcmds
    assert dl.local_path.read_bytes() == payload
    assert not _is_ftp_not_found(
        error_perm("550 SIZE not allowed in ASCII mode")
    )
    assert _is_ftp_not_found(error_perm("550 No such file or directory"))


def test_ftp_downloader_reconnects_stale_pooled_socket_without_backoff(
    tmp_path: Path,
) -> None:
    p1 = b"<mzML>r1</mzML>"
    p2 = b"<mzML>r2</mzML>"
    files = {
        "v01/MSV000080001/peak/r1.mzML": p1,
        "v01/MSV000080001/peak/r2.mzML": p2,
    }
    conns: list[_FakeFTP] = []

    class _StaleAfterFirstFTP(_FakeFTP):
        def __init__(self, fail_second: bool) -> None:
            super().__init__(files)
            self._fail_second = fail_second
            self._calls = 0

        def size(self, path: str) -> int | None:
            self._calls += 1
            if self._fail_second and self._calls >= 2:
                raise EOFError("421 Idle timeout")
            return super().size(path)

    def _factory(_h: str, _t: float) -> _FakeFTP:
        conn = _StaleAfterFirstFTP(fail_second=len(conns) == 0)
        conns.append(conn)
        return conn

    sleeps: list[float] = []
    with FTPDownloader(
        max_retries=1,
        ftp_factory=_factory,
        sleep_fn=sleeps.append,
    ) as dl:
        r1 = dl.fetch("MSV000080001/peak/r1.mzML", dest_dir=tmp_path)
        r2 = dl.fetch("MSV000080001/peak/r2.mzML", dest_dir=tmp_path)

    assert len(conns) == 2
    assert sleeps == []
    assert r1.local_path.read_bytes() == p1
    assert r2.local_path.read_bytes() == p2


def test_normalize_remote_path_rejects_traversal_and_control_chars() -> None:
    assert (
        normalize_remote_path(r"MSV000080001\peak\run1.mzML")
        == "MSV000080001/peak/run1.mzML"
    )
    for bad in (
        "../secret.mzML",
        "MSV000080001/../../etc/passwd",
        "MSV000080001/peak/run.mzML\r\nDELE x",
        "MSV000080001/peak/run\x00.mzML",
    ):
        with pytest.raises(ValueError):
            normalize_remote_path(bad)


def test_missing_local_mirror_dir_raises_immediately(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="Local mirror directory"):
        FTPDownloader(local_mirror_dir=tmp_path / "does_not_exist")


def test_ftp_closes_fresh_connection_when_size_fails_transiently(
    tmp_path: Path,
) -> None:
    payload = b"<mzML>ok</mzML>"
    files = {"v01/MSV000080001/peak/r1.mzML": payload}
    closed: list[bool] = []

    class _DropOnFirstSizeFTP(_FakeFTP):
        def __init__(self, drop_size: bool) -> None:
            super().__init__(files)
            self._drop_size = drop_size

        def size(self, path: str) -> int | None:
            if self._drop_size:
                raise TimeoutError("control socket dropped during SIZE")
            return super().size(path)

        def retrbinary(self, cmd: str, callback: Any) -> None:
            if self._drop_size:
                raise AssertionError(
                    "retrbinary called on dead socket after SIZE timeout"
                )
            super().retrbinary(cmd, callback)

        def __exit__(self, *_args: Any) -> None:
            closed.append(True)

    calls = 0

    def _factory(_h: str, _t: float) -> _FakeFTP:
        nonlocal calls
        calls += 1
        return _DropOnFirstSizeFTP(drop_size=calls == 1)

    dl = fetch_spectrum_file(
        "MSV000080001/peak/r1.mzML",
        dest_dir=tmp_path,
        max_retries=2,
        ftp_factory=_factory,
        sleep_fn=lambda _s: None,
    )
    assert dl.local_path.read_bytes() == payload
    assert calls == 2
    assert len(closed) >= 1


def test_ftp_downloader_negotiates_explicit_tls_and_prot_p(
    tmp_path: Path,
) -> None:
    payload = b"<mzML>ftps</mzML>"

    class _FakeFTPS(_FakeFTP):
        def __init__(self) -> None:
            super().__init__({"z01/MSV000080001/ccms_peak/r1.mzML": payload})
            self.tls_control = False
            self.tls_data = False
            self.steps: list[str] = []

        def auth(self) -> str:
            self.tls_control = True
            self.steps.append("AUTH")
            return "234 AUTH TLS OK"

        def login(self) -> None:
            if not self.tls_control:
                raise error_temp("421 TLS is required")
            self.steps.append("LOGIN")

        def prot_p(self) -> str:
            if not self.tls_control:
                raise error_perm("503 AUTH required before PROT")
            self.tls_data = True
            self.steps.append("PROT P")
            return "200 OK"

        def voidcmd(self, cmd: str) -> str:
            self.steps.append(cmd)
            return super().voidcmd(cmd)

        def retrbinary(self, cmd: str, callback: Any) -> None:
            if not self.tls_data:
                raise error_perm("522 Data connection must be encrypted")
            super().retrbinary(cmd, callback)

    ftps = _FakeFTPS()
    dl = fetch_spectrum_file(
        "MSV000080001/ccms_peak/r1.mzML",
        dest_dir=tmp_path,
        max_retries=1,
        ftp_factory=lambda _h, _t: ftps,
        sleep_fn=lambda _s: None,
    )
    assert dl.local_path.read_bytes() == payload
    assert ftps.steps == ["AUTH", "LOGIN", "PROT P", "TYPE I"]


def test_default_ftp_factory_uses_ftps_and_falls_back_on_plain_server(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import massivekb_extractor.ftp as ftp_mod

    payload = b"<mzML>plain-fallback</mzML>"
    ftps_closed: list[bool] = []
    plain_ftp = _FakeFTP({"v01/MSV000080001/peak/r1.mzML": payload})

    class _NoTLSFTPS(_FakeFTP):
        def __init__(self, _host: str, timeout: float = 60.0) -> None:
            super().__init__({})
            self.timeout = timeout

        def auth(self) -> str:
            raise error_perm("500 AUTH not understood")

        def prot_p(self) -> str:
            raise AssertionError("prot_p must not be called after AUTH fails")

        def __exit__(self, *_args: Any) -> None:
            ftps_closed.append(True)

    monkeypatch.setattr(ftp_mod, "FTP_TLS", _NoTLSFTPS)
    monkeypatch.setattr(ftp_mod, "FTP", lambda _h, timeout=60.0: plain_ftp)

    dl = fetch_spectrum_file(
        "MSV000080001/peak/r1.mzML",
        dest_dir=tmp_path,
        max_retries=1,
        sleep_fn=lambda _s: None,
    )
    assert dl.local_path.read_bytes() == payload
    assert ftps_closed == [True]
    assert "TYPE I" in plain_ftp.voidcmds
