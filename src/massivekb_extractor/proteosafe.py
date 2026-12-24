"""Pure-Python ProteoSAFe metadata downloader without curl/unzip."""

from __future__ import annotations

import logging
import re
import shutil
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
import zipfile
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

from massivekb_extractor import __version__

DEFAULT_PROTEOSAFE_URL = "https://massive.ucsd.edu/ProteoSAFe/DownloadResult"
DEFAULT_PROTEOSAFE_VIEW = "candidate_library_spectra"
DEFAULT_HTTP_TIMEOUT = 600.0
DEFAULT_HTTP_MAX_RETRIES = 3
DEFAULT_HTTP_BACKOFF_SEC = 5.0

_TASK_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")
logger = logging.getLogger(__name__)


class MetadataDownloadError(RuntimeError):
    """Raised when ProteoSAFe metadata retrieval or extraction fails."""


class _PermanentMetadataError(MetadataDownloadError):
    """Non-retryable metadata archive error (e.g., missing .tsv)."""


def validate_task_id(task_id: str) -> str:
    """Validate and normalize a ProteoSAFe task identifier.

    Parameters
    ----------
    task_id : str
        Candidate ProteoSAFe task identifier.

    Returns
    -------
    str
        Validated task identifier with surrounding whitespace removed.

    Raises
    ------
    ValueError
        If ``task_id`` is empty or contains unsafe characters.
    """
    cleaned = task_id.strip()
    if not cleaned or not _TASK_ID_RE.match(cleaned) or ".." in cleaned:
        raise ValueError(
            f"Invalid task_id {task_id!r}: expected leading ASCII letter "
            "or digit followed by letters, digits, '.', '_', or '-' "
            "(without '..')."
        )
    return cleaned


def parse_task_ids(task_ids: str | Sequence[str]) -> list[str]:
    """Parse and validate one or more ProteoSAFe task identifiers.

    Accepts a single task ID, a comma-separated string of task IDs, or
    a non-empty sequence of task ID strings. Preserves input order and
    rejects empty segments, booleans, unsafe characters, and duplicates.

    Parameters
    ----------
    task_ids : str or sequence of str
        Single task ID, comma-separated task IDs (e.g. ``"id1,id2"``),
        or sequence of task ID strings.

    Returns
    -------
    list of str
        Validated, deduplicated-checked task IDs in input order.

    Raises
    ------
    ValueError
        If input is empty, contains invalid or blank entries, includes
        boolean values, or contains duplicate task identifiers.
    """
    if isinstance(task_ids, bool):
        raise ValueError(
            f"Invalid task_id {task_ids!r}: expected string or sequence."
        )

    raw_items: list[str]
    if isinstance(task_ids, str):
        if not task_ids.strip():
            raise ValueError("Invalid task_id '': must not be empty.")
        raw_items = task_ids.split(",")
    elif isinstance(task_ids, Sequence):
        if len(task_ids) == 0:
            raise ValueError("task_ids sequence must not be empty.")
        raw_items = []
        for item in task_ids:
            if isinstance(item, bool) or not isinstance(item, str):
                raise ValueError(
                    f"Invalid task_id entry {item!r}: expected string."
                )
            raw_items.append(item)
    else:
        raise ValueError(
            f"Invalid task_id {task_ids!r}: expected string or sequence."
        )

    seen: set[str] = set()
    parsed: list[str] = []
    for raw in raw_items:
        clean = validate_task_id(raw)
        if clean in seen:
            raise ValueError(f"Duplicate task_id {clean!r}.")
        seen.add(clean)
        parsed.append(clean)
    return parsed


def _build_download_url(base_url: str, view: str, task_id: str) -> str:
    parsed = urllib.parse.urlsplit(base_url)
    if parsed.scheme.lower() not in ("http", "https") or not parsed.netloc:
        raise ValueError(
            f"Unsupported ProteoSAFe base_url {base_url!r}: "
            "expected an http:// or https:// URL."
        )
    query = urllib.parse.urlencode({"view": view, "task": task_id})
    sep = "&" if "?" in base_url else "?"
    return f"{base_url}{sep}{query}"


def _extract_first_tsv(zip_path: Path, output_path: Path) -> None:
    """Stream the first deterministic ``.tsv`` member from a ZIP."""
    with zipfile.ZipFile(zip_path, "r") as zf:
        tsv_members = sorted(
            info.filename
            for info in zf.infolist()
            if not info.is_dir()
            and info.filename.lower().endswith(".tsv")
            and not info.filename.startswith("__MACOSX/")
        )
        if not tsv_members:
            raise _PermanentMetadataError(
                f"No .tsv file found inside metadata archive {zip_path.name}"
            )
        selected = tsv_members[0]
        part_path = output_path.with_name(
            f".{output_path.name}.{uuid.uuid4().hex}.part"
        )
        try:
            with (
                zf.open(selected, "r") as src_handle,
                part_path.open("wb") as dst_handle,
            ):
                shutil.copyfileobj(src_handle, dst_handle, length=1024 * 1024)
            part_path.replace(output_path)
        except BaseException:
            part_path.unlink(missing_ok=True)
            raise


def download_proteosafe_metadata(
    task_id: str,
    output_path: str | Path,
    *,
    base_url: str = DEFAULT_PROTEOSAFE_URL,
    view: str = DEFAULT_PROTEOSAFE_VIEW,
    timeout: float = DEFAULT_HTTP_TIMEOUT,
    max_retries: int = DEFAULT_HTTP_MAX_RETRIES,
    backoff_sec: float = DEFAULT_HTTP_BACKOFF_SEC,
    opener: Callable[..., Any] = urllib.request.urlopen,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> Path:
    """Download and extract a ProteoSAFe metadata TSV archive.

    Streams the ZIP response into a temporary file adjacent to
    ``output_path`` (avoiding system ``/tmp``), validates the archive,
    and atomically extracts the first ``.tsv`` member without invoking
    external ``curl`` or ``unzip`` binaries.

    Parameters
    ----------
    task_id : str
        ProteoSAFe / MassIVE-KB task identifier.
    output_path : str or Path
        Destination path for the extracted metadata TSV.
    base_url : str, optional
        ProteoSAFe DownloadResult endpoint URL
        (defaults to ``DEFAULT_PROTEOSAFE_URL``).
    view : str, default='candidate_library_spectra'
        ProteoSAFe result view name to request.
    timeout : float, default=600.0
        HTTP request timeout in seconds.
    max_retries : int, default=3
        Maximum HTTP download attempts for transient errors.
    backoff_sec : float, default=5.0
        Base exponential backoff delay in seconds between retries.
    opener : callable, optional
        URL opener matching ``urllib.request.urlopen`` (for testing).
    sleep_fn : callable, optional
        Sleep callable for retry backoff (injectable for tests).

    Returns
    -------
    Path
        Path to the extracted metadata TSV file.

    Raises
    ------
    ValueError
        If ``task_id`` is invalid or ``max_retries < 1``.
    MetadataDownloadError
        If download fails or the archive contains no ``.tsv`` file.
    """
    clean_id = validate_task_id(task_id)
    if max_retries < 1:
        raise ValueError(f"max_retries must be >= 1, got {max_retries}")

    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    url = _build_download_url(base_url, view, clean_id)
    request = urllib.request.Request(
        url,
        data=b"",
        method="POST",
        headers={
            "User-Agent": f"massivekb-spectra-extractor/{__version__}",
        },
    )

    last_err: Exception | None = None
    with tempfile.TemporaryDirectory(
        prefix=".proteosafe_dl_", dir=out_path.resolve().parent
    ) as tmpdir_str:
        zip_path = Path(tmpdir_str) / f"{clean_id}.zip"
        for attempt in range(1, max_retries + 1):
            try:
                with (
                    opener(request, timeout=timeout) as resp,
                    zip_path.open("wb") as zip_handle,
                ):
                    shutil.copyfileobj(resp, zip_handle, length=1024 * 1024)
                if zip_path.stat().st_size == 0:
                    raise MetadataDownloadError(
                        f"Empty metadata response for task {clean_id}"
                    )
                _extract_first_tsv(zip_path, out_path)
                return out_path
            except urllib.error.HTTPError as exc:
                last_err = exc
                is_transient = exc.code == 429 or exc.code >= 500
                if not is_transient or attempt >= max_retries:
                    raise MetadataDownloadError(
                        f"HTTP {exc.code} downloading metadata for task "
                        f"{clean_id}: {exc.reason}"
                    ) from exc
            except _PermanentMetadataError:
                raise
            except (
                urllib.error.URLError,
                TimeoutError,
                OSError,
                zipfile.BadZipFile,
                MetadataDownloadError,
            ) as exc:
                last_err = exc
                if attempt >= max_retries:
                    raise MetadataDownloadError(
                        f"Failed downloading metadata for task {clean_id} "
                        f"after {max_retries} attempts: {exc}"
                    ) from exc
            zip_path.unlink(missing_ok=True)
            delay = backoff_sec * (2 ** (attempt - 1))
            logger.warning(
                "Transient metadata download error for task %s "
                "(attempt %d/%d): %s; retrying in %.1fs",
                clean_id,
                attempt,
                max_retries,
                last_err,
                delay,
            )
            sleep_fn(delay)

    raise MetadataDownloadError(
        f"Failed downloading metadata for task {clean_id}: {last_err}"
    )
