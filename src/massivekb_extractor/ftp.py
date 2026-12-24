"""Hardened MassIVE FTP downloader with session reuse and caching."""

from __future__ import annotations

import contextlib
import hashlib
import json
import logging
import posixpath
import re
import time
import uuid
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from ftplib import FTP, FTP_TLS, error_perm, error_temp
from pathlib import Path
from typing import Any

DEFAULT_FTP_HOST = "massive-ftp.ucsd.edu"
DEFAULT_FTP_TIMEOUT = 60.0
DEFAULT_MAX_RETRIES = 3
DEFAULT_BACKOFF_SEC = 2.0
# 256 KiB transfer chunks (vs 8 KiB stdlib default).
_FTP_BLOCKSIZE = 262144

FTP_REPLACEMENTS: dict[str, str] = {
    "MSV000083508/ccms_peak_centroided": "MSV000083508/ccms_peak",
}

_DATASET_ID_RE = re.compile(r"\b((?:MSV|PXD|MTBLS|ST)\d+)\b")
_SHA1_HEX_RE = re.compile(r"^[0-9a-f]{40}$")
logger = logging.getLogger(__name__)


class DownloadError(RuntimeError):
    """Base error for spectrum file download failures."""


class PermanentDownloadError(DownloadError):
    """Non-recoverable failure (e.g., file absent on all FTP roots)."""


class TransientDownloadError(DownloadError):
    """Recoverable error (timeout, 4xx FTP status, or truncation)."""


@dataclass(frozen=True)
class DownloadResult:
    """Resolved spectrum file location and provenance metadata.

    Attributes
    ----------
    resolved_path : str
        Normalized relative path (or raw path when matched verbatim in a
        local mirror).
    local_path : Path
        Path to the local spectrum file ready for reading.
    source_location : str
        Parent directory URI (``ftp://...`` or ``file://...``) of the
        exact root or local mirror from which the file was obtained.
    from_mirror : bool
        ``True`` if served from ``local_mirror_dir`` or
        ``download_cache_dir`` (caller must not delete ``local_path``).
    ftp_root : str or None, default=None
        FTP root prefix (e.g., ``"z01"``, ``"x01"``, ``"v01"``, or
        ``""`` for rootless FTP), or ``None`` when served locally
        without recorded remote provenance.
    sha1 : str or None, default=None
        Lowercase 40-char SHA-1 hex digest computed in-flight during
        transfer or read from a cache sidecar.
    cache_hit : bool, default=False
        ``True`` if served directly from ``download_cache_dir`` without
        contacting FTP.
    """

    resolved_path: str
    local_path: Path
    source_location: str
    from_mirror: bool
    ftp_root: str | None = None
    sha1: str | None = None
    cache_hit: bool = False


def extract_dataset_id(remote_path: str) -> str | None:
    """Extract a repository accession (e.g., ``MSV000080620``).

    Parameters
    ----------
    remote_path : str
        MassIVE-KB file path or identifier.

    Returns
    -------
    str or None
        Matched dataset accession, or ``None`` if absent.
    """
    match = _DATASET_ID_RE.search(remote_path)
    return match.group(1) if match else None


def _fix_msv000080620(remote_path: str) -> str:
    """Apply known path/extension rewrite for dataset MSV000080620."""
    prefix = "MSV000080620/ccms_peak/RAW/"
    if prefix not in remote_path:
        return remote_path
    parts = remote_path.split("/")
    if len(parts) < 4:
        return remote_path
    filename = parts[3]
    tokens = filename.split("_")
    if len(tokens) != 7:
        return remote_path
    sub_dir = tokens[4]
    if len(sub_dir) < 3:
        return remote_path
    rewritten_name = re.sub(
        r"\.mzML$", ".mzXML", filename, flags=re.IGNORECASE
    )
    return f"MSV000080620/ccms_peak/{sub_dir[:3]}/{sub_dir}/{rewritten_name}"


def normalize_remote_path(
    remote_path: str,
    *,
    apply_massive_quirks: bool = True,
    path_replacements: Mapping[str, str] | None = None,
) -> str:
    """Normalize known remote path inconsistencies.

    Parameters
    ----------
    remote_path : str
        Raw ``filename`` value from the metadata TSV.
    apply_massive_quirks : bool, default=True
        Apply known MassIVE-KB dataset path rewrites.
    path_replacements : mapping of str to str, optional
        Optional custom substring replacements applied after stripping
        leading slashes.

    Returns
    -------
    str
        Normalized remote path suitable for FTP retrieval.
    Raises
    ------
    ValueError
        If ``remote_path`` contains control characters (``\\r``,
        ``\\n``, ``\\x00``) or path traversal segments (``..``).
    """
    if any(ch in remote_path for ch in ("\r", "\n", "\x00")):
        raise ValueError(
            f"Remote path contains disallowed control characters: "
            f"{remote_path!r}"
        )
    normalized = remote_path.strip().replace("\\", "/").lstrip("/")
    if any(part == ".." for part in normalized.split("/")):
        raise ValueError(
            f"Remote path must not contain '..' traversal segments: "
            f"{remote_path!r}"
        )
    if apply_massive_quirks:
        normalized = _fix_msv000080620(normalized)
        for old, new in FTP_REPLACEMENTS.items():
            if old in normalized:
                normalized = normalized.replace(old, new)
                break
    if path_replacements:
        for old, new in path_replacements.items():
            if old in normalized:
                normalized = normalized.replace(old, new)
                break
    return normalized


def candidate_ftp_roots(
    remote_path: str,
    roots: Sequence[str] | None = None,
    preferred_root: str | None = None,
) -> tuple[str, ...]:
    """Return ordered FTP storage roots to try for a path.

    Parameters
    ----------
    remote_path : str
        Normalized remote file path.
    roots : sequence of str, optional
        Explicit root priority list. Pass ``[""]`` or ``["/"]`` for
        rootless FTP repositories (e.g., PRIDE). When omitted, selects
        ``z01`` first for ``ccms_peak`` paths and ``v01`` otherwise,
        falling back to ``x01`` and the remaining root.
    preferred_root : str, optional
        Previously discovered working root for the same dataset; placed
        first in the returned order if present.

    Returns
    -------
    tuple of str
        Deduplicated ordered FTP root prefixes (``""`` for rootless).
    """
    if roots is not None:
        cleaned = [r.strip().strip("/") for r in roots]
        base = tuple(dict.fromkeys(cleaned)) if cleaned else ("",)
    else:
        primary = "z01" if "ccms_peak" in remote_path else "v01"
        secondary = "v01" if primary == "z01" else "z01"
        base = (primary, "x01", secondary)

    if preferred_root is not None and preferred_root in base:
        return (preferred_root, *(r for r in base if r != preferred_root))
    return base


def _ftp_remote_path(root: str, normalized_path: str) -> str:
    return f"{root}/{normalized_path}" if root else normalized_path


def _ftp_location_uri(host: str, root: str, normalized_path: str) -> str:
    parent = posixpath.dirname(normalized_path).strip("/")
    parts = [p for p in (root, parent) if p]
    return f"ftp://{host}/{'/'.join(parts)}" if parts else f"ftp://{host}"


def _default_ftp_factory(host: str, timeout: float) -> FTP:
    return FTP_TLS(host, timeout=timeout)


def _ensure_within_dir(base_dir: Path, candidate: Path) -> Path:
    base_resolved = base_dir.resolve()
    cand_resolved = candidate.resolve()
    if not cand_resolved.is_relative_to(base_resolved):
        raise ValueError(
            f"Resolved path {candidate!r} escapes base directory {base_dir!r}"
        )
    return candidate


def _try_local_mirror(
    raw_path: str,
    normalized_path: str,
    roots: Sequence[str],
    mirror_dir: Path,
) -> tuple[str, Path] | None:
    raw_clean = raw_path.strip().replace("\\", "/").lstrip("/")
    candidates: list[tuple[str, Path]] = [
        (normalized_path, mirror_dir / normalized_path),
    ]
    if raw_clean != normalized_path and not any(
        part == ".." for part in raw_clean.split("/")
    ):
        candidates.append((raw_clean, mirror_dir / raw_clean))
    candidates.extend(
        (normalized_path, mirror_dir / root / normalized_path)
        for root in roots
        if root
    )
    for resolved, candidate in candidates:
        _ensure_within_dir(mirror_dir, candidate)
        if candidate.is_file():
            return resolved, candidate
    return None


def _sha1_sidecar_path(file_path: Path) -> Path:
    return file_path.with_name(f"{file_path.name}.sha1")


def _meta_sidecar_path(file_path: Path) -> Path:
    return file_path.with_name(f"{file_path.name}.meta.json")


def _read_sha1_sidecar(file_path: Path) -> str | None:
    sidecar = _sha1_sidecar_path(file_path)
    if not sidecar.is_file():
        return None
    try:
        text = sidecar.read_text(encoding="utf-8").strip().lower()
    except OSError:
        return None
    return text if _SHA1_HEX_RE.match(text) else None


def _read_cache_meta_sidecar(
    file_path: Path,
) -> tuple[str | None, str | None, str | None]:
    """Read ``(sha1, source_location, ftp_root)`` from cache sidecars."""
    meta_path = _meta_sidecar_path(file_path)
    if meta_path.is_file():
        try:
            data = json.loads(meta_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            data = None
        if isinstance(data, dict):
            raw_sha1 = data.get("sha1")
            sha1 = (
                raw_sha1.strip().lower()
                if isinstance(raw_sha1, str)
                and _SHA1_HEX_RE.match(raw_sha1.strip().lower())
                else None
            )
            raw_loc = data.get("source_location")
            loc = raw_loc if isinstance(raw_loc, str) and raw_loc else None
            raw_root = data.get("ftp_root")
            root = raw_root if isinstance(raw_root, str) else None
            return sha1 or _read_sha1_sidecar(file_path), loc, root
    return _read_sha1_sidecar(file_path), None, None


def persist_cache_sha1(file_path: Path, sha1_hex: str) -> None:
    """Atomically write a ``.sha1`` sidecar for a cached spectrum file."""
    _write_sha1_sidecar(file_path, sha1_hex)


def _write_sha1_sidecar(file_path: Path, sha1_hex: str) -> None:
    sidecar = _sha1_sidecar_path(file_path)
    tmp = sidecar.with_name(f".{sidecar.name}.{uuid.uuid4().hex}.tmp")
    try:
        tmp.write_text(f"{sha1_hex}\n", encoding="utf-8")
        tmp.replace(sidecar)
    except OSError:
        tmp.unlink(missing_ok=True)


def _write_cache_meta_sidecar(
    file_path: Path,
    *,
    sha1_hex: str,
    source_location: str,
    ftp_root: str,
) -> None:
    meta_path = _meta_sidecar_path(file_path)
    tmp = meta_path.with_name(f".{meta_path.name}.{uuid.uuid4().hex}.tmp")
    payload = {
        "sha1": sha1_hex,
        "source_location": source_location,
        "ftp_root": ftp_root,
    }
    try:
        tmp.write_text(json.dumps(payload) + "\n", encoding="utf-8")
        tmp.replace(meta_path)
    except OSError:
        tmp.unlink(missing_ok=True)


def _is_ftp_not_found(exc: error_perm) -> bool:
    """Return True if an FTP 5xx response means missing file (550)."""
    msg = str(exc).lstrip()
    if not msg.startswith("550"):
        return False
    lower = msg.lower()
    return "ascii" not in lower and "not allowed" not in lower


def _retrbinary_chunked(
    ftp: Any,
    cmd: str,
    callback: Callable[[bytes], Any],
) -> None:
    try:
        ftp.retrbinary(cmd, callback, blocksize=_FTP_BLOCKSIZE)
    except TypeError:
        ftp.retrbinary(cmd, callback)


class FTPDownloader:
    """Reusable FTP session with dataset root caching & local cache.

    Maintains a single persistent FTP connection across multiple runs
    in a dataset batch, caches the discovered working FTP root per
    dataset, computes SHA-1 digests in-flight during transfer, and
    supports an optional atomic write-through ``download_cache_dir``.
    """

    def __init__(
        self,
        *,
        host: str = DEFAULT_FTP_HOST,
        timeout: float = DEFAULT_FTP_TIMEOUT,
        max_retries: int = DEFAULT_MAX_RETRIES,
        backoff_sec: float = DEFAULT_BACKOFF_SEC,
        roots: Sequence[str] | None = None,
        apply_massive_quirks: bool = True,
        path_replacements: Mapping[str, str] | None = None,
        local_mirror_dir: str | Path | None = None,
        download_cache_dir: str | Path | None = None,
        ftp_factory: Callable[[str, float], Any] = _default_ftp_factory,
        sleep_fn: Callable[[float], None] = time.sleep,
    ) -> None:
        if max_retries < 1:
            raise ValueError(f"max_retries must be >= 1, got {max_retries}")
        self.host = host
        self.timeout = timeout
        self.max_retries = max_retries
        self.backoff_sec = backoff_sec
        self.roots = tuple(roots) if roots is not None else None
        self.apply_massive_quirks = apply_massive_quirks
        self.path_replacements = (
            dict(path_replacements) if path_replacements else None
        )
        if local_mirror_dir is not None:
            mirror_path = Path(local_mirror_dir)
            if not mirror_path.is_dir():
                raise FileNotFoundError(
                    f"Local mirror directory does not exist: {mirror_path}"
                )
            self.local_mirror_dir: Path | None = mirror_path
        else:
            self.local_mirror_dir = None
        self.download_cache_dir = (
            Path(download_cache_dir)
            if download_cache_dir is not None
            else None
        )
        self.ftp_factory = ftp_factory
        self.sleep_fn = sleep_fn
        self._conn: Any = None
        self._dataset_roots: dict[str, str] = {}
        self._fallback_plain_ftp: bool = False

    def __enter__(self) -> FTPDownloader:
        return self

    def __exit__(self, *_args: Any) -> None:
        self.close()

    def close(self) -> None:
        """Close any active FTP connection."""
        conn = self._conn
        self._conn = None
        if conn is None:
            return
        try:
            conn.__exit__(None, None, None)
        except Exception:
            with contextlib.suppress(Exception):
                conn.close()

    def _get_connection(self) -> tuple[Any, bool]:
        if self._conn is not None:
            return self._conn, True
        use_default = self.ftp_factory is _default_ftp_factory
        if use_default and self._fallback_plain_ftp:
            conn: Any = FTP(self.host, timeout=self.timeout)
        else:
            conn = self.ftp_factory(self.host, self.timeout)
        entered: Any = conn.__enter__()
        use_tls = hasattr(entered, "auth") and hasattr(entered, "prot_p")
        if use_tls:
            try:
                entered.auth()
            except error_perm:
                with contextlib.suppress(Exception):
                    conn.__exit__(None, None, None)
                if not use_default:
                    raise
                logger.info(
                    "FTP server %s rejected AUTH TLS; falling back to "
                    "plain FTP",
                    self.host,
                )
                self._fallback_plain_ftp = True
                conn = FTP(self.host, timeout=self.timeout)
                entered: Any = conn.__enter__()
                use_tls = False
            except BaseException:
                with contextlib.suppress(Exception):
                    conn.__exit__(None, None, None)
                raise
        try:
            entered.login()
            if use_tls:
                entered.prot_p()
            if hasattr(entered, "voidcmd"):
                entered.voidcmd("TYPE I")
        except BaseException:
            with contextlib.suppress(Exception):
                conn.__exit__(None, None, None)
            raise
        self._conn = entered
        return self._conn, False

    def fetch(
        self,
        mzml_file: str,
        dest_dir: str | Path = ".",
    ) -> DownloadResult:
        """Fetch one file using mirror, cache, or pooled FTP."""
        normalized = normalize_remote_path(
            mzml_file,
            apply_massive_quirks=self.apply_massive_quirks,
            path_replacements=self.path_replacements,
        )
        ds_id = extract_dataset_id(normalized)
        preferred = self._dataset_roots.get(ds_id) if ds_id else None
        ftp_roots = candidate_ftp_roots(
            normalized, roots=self.roots, preferred_root=preferred
        )

        # 1. Read-only local mirror check.
        if self.local_mirror_dir is not None:
            mirror_hit = _try_local_mirror(
                mzml_file, normalized, ftp_roots, self.local_mirror_dir
            )
            if mirror_hit is not None:
                resolved_mirror, local_mirror = mirror_hit
                return DownloadResult(
                    resolved_path=resolved_mirror,
                    local_path=local_mirror,
                    source_location=local_mirror.resolve().parent.as_uri(),
                    from_mirror=True,
                    ftp_root=None,
                    sha1=_read_sha1_sidecar(local_mirror),
                )

        # 2. Persistent write-through download cache check.
        use_cache = self.download_cache_dir is not None
        if self.download_cache_dir is not None:
            cache_target = _ensure_within_dir(
                self.download_cache_dir, self.download_cache_dir / normalized
            )
            if cache_target.is_file() and cache_target.stat().st_size > 0:
                c_sha1, c_loc, c_root = _read_cache_meta_sidecar(cache_target)
                return DownloadResult(
                    resolved_path=normalized,
                    local_path=cache_target,
                    source_location=(
                        c_loc
                        if c_loc is not None
                        else cache_target.resolve().parent.as_uri()
                    ),
                    from_mirror=True,
                    ftp_root=c_root,
                    sha1=c_sha1,
                    cache_hit=True,
                )
            cache_target.parent.mkdir(parents=True, exist_ok=True)
            local_file = cache_target
        else:
            out_dir = Path(dest_dir)
            out_dir.mkdir(parents=True, exist_ok=True)
            local_file = out_dir / Path(normalized).name

        # Unique temp name prevents cross-node/container worker races.
        part_file = local_file.with_name(
            f".{local_file.name}.{uuid.uuid4().hex}.part"
        )

        perm_errors: list[str] = []
        last_transient: Exception | None = None

        for root in ftp_roots:
            remote_path = _ftp_remote_path(root, normalized)
            root_label = root or "<root>"
            attempt = 1
            while attempt <= self.max_retries:
                reused_conn = False
                received_bytes = False
                try:
                    ftp, reused_conn = self._get_connection()
                    expected_size: int | None = None
                    try:
                        expected_size = ftp.size(remote_path)
                    except error_perm as exc:
                        if _is_ftp_not_found(exc):
                            perm_errors.append(f"{root_label}: {exc}")
                            break
                        expected_size = None
                    except (error_temp, TimeoutError, EOFError, OSError):
                        self.close()
                        if reused_conn:
                            # Idle pooled socket closed; reconnect once.
                            continue
                        raise

                    hasher = hashlib.sha1()
                    try:
                        with part_file.open("wb") as out_handle:

                            def _on_chunk(
                                chunk: bytes,
                                _fh: Any = out_handle,
                                _h: Any = hasher,
                            ) -> None:
                                nonlocal received_bytes
                                if chunk:
                                    received_bytes = True
                                _fh.write(chunk)
                                _h.update(chunk)

                            _retrbinary_chunked(
                                ftp, f"RETR {remote_path}", _on_chunk
                            )
                        actual_size = part_file.stat().st_size
                        if actual_size == 0:
                            raise TransientDownloadError(
                                f"Empty download for {remote_path}"
                            )
                        if (
                            expected_size is not None
                            and expected_size > 0
                            and actual_size != expected_size
                        ):
                            raise TransientDownloadError(
                                f"FTP size mismatch for {remote_path}: "
                                f"expected {expected_size}, got {actual_size}"
                            )
                        sha1_hex = hasher.hexdigest()
                        source_uri = _ftp_location_uri(
                            self.host, root, normalized
                        )
                        if use_cache:
                            # Write sidecars before publishing target so
                            # concurrent readers never observe a hit
                            # missing provenance or checksum metadata.
                            _write_sha1_sidecar(local_file, sha1_hex)
                            _write_cache_meta_sidecar(
                                local_file,
                                sha1_hex=sha1_hex,
                                source_location=source_uri,
                                ftp_root=root,
                            )
                        part_file.replace(local_file)
                        if ds_id:
                            self._dataset_roots[ds_id] = root
                        return DownloadResult(
                            resolved_path=normalized,
                            local_path=local_file,
                            source_location=source_uri,
                            from_mirror=use_cache,
                            ftp_root=root,
                            sha1=sha1_hex,
                            cache_hit=False,
                        )
                    except BaseException:
                        part_file.unlink(missing_ok=True)
                        raise
                except error_perm as exc:
                    perm_errors.append(f"{root_label}: {exc}")
                    break
                except (
                    TransientDownloadError,
                    error_temp,
                    TimeoutError,
                    ConnectionError,
                    EOFError,
                    OSError,
                ) as exc:
                    self.close()
                    if (
                        reused_conn
                        and not received_bytes
                        and not isinstance(exc, TransientDownloadError)
                    ):
                        # Reconnect once without consuming a retry.
                        continue
                    last_transient = exc
                    if attempt < self.max_retries:
                        delay = self.backoff_sec * (2 ** (attempt - 1))
                        logger.warning(
                            "Transient FTP error for %s (attempt %d/%d): "
                            "%s; retrying in %.1fs",
                            remote_path,
                            attempt,
                            self.max_retries,
                            exc,
                            delay,
                        )
                        self.sleep_fn(delay)
                    attempt += 1
            else:
                raise TransientDownloadError(
                    f"Transient FTP failure downloading {remote_path} after "
                    f"{self.max_retries} attempts: {last_transient}"
                ) from last_transient

        roots_str = ", ".join(r or "<root>" for r in ftp_roots)
        details = "; ".join(perm_errors) if perm_errors else "no roots tried"
        raise PermanentDownloadError(
            f"Failed to download {normalized} from roots [{roots_str}]: "
            f"{details}"
        )


def fetch_spectrum_file(
    mzml_file: str,
    dest_dir: str | Path = ".",
    host: str = DEFAULT_FTP_HOST,
    timeout: float = DEFAULT_FTP_TIMEOUT,
    max_retries: int = DEFAULT_MAX_RETRIES,
    backoff_sec: float = DEFAULT_BACKOFF_SEC,
    roots: Sequence[str] | None = None,
    apply_massive_quirks: bool = True,
    path_replacements: Mapping[str, str] | None = None,
    local_mirror_dir: str | Path | None = None,
    download_cache_dir: str | Path | None = None,
    ftp_factory: Callable[[str, float], Any] = _default_ftp_factory,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> DownloadResult:
    """Download a spectrum file with full source provenance."""
    with FTPDownloader(
        host=host,
        timeout=timeout,
        max_retries=max_retries,
        backoff_sec=backoff_sec,
        roots=roots,
        apply_massive_quirks=apply_massive_quirks,
        path_replacements=path_replacements,
        local_mirror_dir=local_mirror_dir,
        download_cache_dir=download_cache_dir,
        ftp_factory=ftp_factory,
        sleep_fn=sleep_fn,
    ) as downloader:
        return downloader.fetch(mzml_file, dest_dir=dest_dir)


def download_spectrum_file(
    mzml_file: str,
    dest_dir: str | Path = ".",
    host: str = DEFAULT_FTP_HOST,
    timeout: float = DEFAULT_FTP_TIMEOUT,
    max_retries: int = DEFAULT_MAX_RETRIES,
    backoff_sec: float = DEFAULT_BACKOFF_SEC,
    roots: Sequence[str] | None = None,
    apply_massive_quirks: bool = True,
    path_replacements: Mapping[str, str] | None = None,
    local_mirror_dir: str | Path | None = None,
    download_cache_dir: str | Path | None = None,
    ftp_factory: Callable[[str, float], Any] = _default_ftp_factory,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> tuple[str, Path]:
    """Download a spectrum file and return ``(path, local_file)``."""
    result = fetch_spectrum_file(
        mzml_file=mzml_file,
        dest_dir=dest_dir,
        host=host,
        timeout=timeout,
        max_retries=max_retries,
        backoff_sec=backoff_sec,
        roots=roots,
        apply_massive_quirks=apply_massive_quirks,
        path_replacements=path_replacements,
        local_mirror_dir=local_mirror_dir,
        download_cache_dir=download_cache_dir,
        ftp_factory=ftp_factory,
        sleep_fn=sleep_fn,
    )
    return result.resolved_path, result.local_path
