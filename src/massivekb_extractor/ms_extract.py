"""Streaming MS1/MS2 extraction with O(1) slicing and 1-pass I/O."""

from __future__ import annotations

import csv
import gzip
import html
import io
import math
import re
import sys
from collections import deque
from collections.abc import Generator, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, BinaryIO, ClassVar

import numpy as np
from lxml import etree  # ty: ignore[missing-module-member]
from pyteomics import mzml, mzxml

from massivekb_extractor.ftp import extract_dataset_id
from massivekb_extractor.mzpeak_schema import DISSOCIATION_CURIES

_SCAN_TOKEN_RES: tuple[re.Pattern[str], ...] = (
    re.compile(r"\bscan=(\d+)\b"),
    re.compile(r"\bscanId=(\d+)\b"),
    re.compile(r"\bspectrum=(\d+)\b"),
)
_INDEX_TOKEN_RE = re.compile(r"\bindex=(\d+)\b")
_INT_ONLY_RE = re.compile(r"^\d+$")
_MS1_PAIR_SPLIT_RE = re.compile(r"[,/:]")

MS1FlankingInput = int | tuple[int, int] | str
MS1RtWindowInput = float | int | tuple[float, float] | str | None

_MZML_EXACT_ID_FORMATS: tuple[str, ...] = (
    "controllerType=0 controllerNumber=1 scan=%i",
    "scan=%i",
    "scanId=%i",
    "spectrum=%i",
)

_RT_SCALE_TO_SEC: dict[str, float] = {
    "second": 1.0,
    "seconds": 1.0,
    "sec": 1.0,
    "secs": 1.0,
    "s": 1.0,
    "uo:0000010": 1.0,
    "ms:1000039": 1.0,
    "minute": 60.0,
    "minutes": 60.0,
    "min": 60.0,
    "mins": 60.0,
    "uo:0000031": 60.0,
    "ms:1000038": 60.0,
    "millisecond": 1e-3,
    "milliseconds": 1e-3,
    "ms": 1e-3,
    "uo:0000028": 1e-3,
    "hour": 3600.0,
    "hours": 3600.0,
    "hr": 3600.0,
    "hrs": 3600.0,
    "h": 3600.0,
    "uo:0000032": 3600.0,
}

_KNOWN_DISSOCIATION_ACCESSIONS: frozenset[str] = frozenset(
    DISSOCIATION_CURIES.values()
)

_INDEX_LIST_OFFSET_RE = re.compile(
    rb"<indexListOffset>\s*(\d+)\s*</indexListOffset>"
)
_SPECTRUM_INDEX_BLOCK_RE = re.compile(
    rb"""<index\b[^>]*\bname=(["'])spectrum\1[^>]*>(.*?)</index>""",
    re.DOTALL,
)
_OFFSET_ENTRY_RE = re.compile(
    rb"""<offset\b[^>]*\bidRef=(["'])([^"']+)\1[^>]*>\s*(\d+)\s*</offset>"""
)
_REF_PARAM_GROUP_LIST_RE = re.compile(
    rb"<referenceableParamGroupList\b[^>]*>.*?</referenceableParamGroupList>",
    re.DOTALL,
)
_HEADER_READ_CHUNK = 8192
_MAX_PARAM_GROUP_HEADER_BYTES = 2 * 1024 * 1024
_MIN_MS1_LOOKBACK = 8
_CSV_FIELD_SIZE_LIMIT = 64 * 1024 * 1024


def _ensure_csv_field_size_limit() -> None:
    """Ensure csv.DictReader handles wide proteomics TSV fields."""
    target = min(sys.maxsize, _CSV_FIELD_SIZE_LIMIT)
    if csv.field_size_limit() < target:
        csv.field_size_limit(target)


class ScanLookupError(KeyError):
    """Raised when target scan numbers cannot be resolved in a run."""


@dataclass(frozen=True)
class TargetPSM:
    """Single target MS2 annotation row from a MassIVE-KB group TSV.

    Attributes
    ----------
    scan : int
        Requested MS2 scan number within the acquisition file.
    annotation : str or None
        Optional peptide / spectrum annotation string from metadata.
    charge : int or None
        PSM precursor charge state used as fallback if absent in the
        spectrum header.
    """

    scan: int
    annotation: str | None = None
    charge: int | None = None


@dataclass(frozen=True)
class RunBatchEntry:
    """Target PSMs for one run inside a grouped or batched TSV."""

    filename: str
    usi_ms_run: str | None
    target_psms: list[TargetPSM]


def parse_ms1_flanking_scans(value: MS1FlankingInput) -> tuple[int, int]:
    """Parse a symmetric or asymmetric ``before,after`` MS1 scan spec.

    Parameters
    ----------
    value : int, tuple[int, int], or str
        Non-negative integer ``N`` (symmetric ``(N, N)``), 2-tuple
        ``(before, after)``, or string ``"N"`` / ``"before,after"``
        (also accepting ``:`` or ``/`` separators). ``0`` or ``"0,0"``
        disables scan-count selection.

    Returns
    -------
    tuple of (int, int)
        Normalized ``(before, after)`` non-negative scan counts.

    Raises
    ------
    ValueError
        If ``value`` is negative, boolean, non-integer, or malformed.
    """
    if isinstance(value, bool):
        raise ValueError(
            f"flanking_scans must be >= 0 or 'before,after', got {value!r}"
        )
    if isinstance(value, int):
        if value < 0:
            raise ValueError(f"flanking_scans must be >= 0, got {value}")
        return (value, value)
    if isinstance(value, str):
        raw = value.strip()
        if not raw:
            raise ValueError(
                f"flanking_scans must not be empty, got {value!r}"
            )
        parts = [part.strip() for part in _MS1_PAIR_SPLIT_RE.split(raw)]
        if len(parts) not in (1, 2) or any(
            not _INT_ONLY_RE.match(part) for part in parts
        ):
            raise ValueError(
                "flanking_scans must be a non-negative integer or "
                f"'before,after' pair, got {value!r}"
            )
        nums = tuple(int(part) for part in parts)
        return (nums[0], nums[0]) if len(nums) == 1 else (nums[0], nums[1])
    if isinstance(value, tuple) and len(value) == 2:
        before, after = value
        if (
            isinstance(before, bool)
            or isinstance(after, bool)
            or not isinstance(before, int)
            or not isinstance(after, int)
            or before < 0
            or after < 0
        ):
            raise ValueError(
                "flanking_scans pair must contain non-negative ints, "
                f"got {value!r}"
            )
        return (before, after)
    raise ValueError(
        "flanking_scans must be a non-negative int, (before, after) "
        f"tuple, or 'before,after' string, got {value!r}"
    )


def _normalize_rt_float(val: float, raw: Any) -> float:
    if not math.isfinite(val) or val < 0.0:
        raise ValueError(f"rt_window_sec must be finite and >= 0, got {raw!r}")
    return 0.0 if val == 0.0 else val


def parse_ms1_rt_window(
    value: MS1RtWindowInput,
) -> tuple[float, float] | None:
    """Parse a symmetric or asymmetric ``before,after`` MS1 RT window.

    Parameters
    ----------
    value : float, int, tuple[float, float], str, or None
        ``None`` to omit, non-negative finite number ``W`` (symmetric
        ``(W, W)`` seconds), 2-tuple ``(before, after)``, or string
        ``"W"`` / ``"before,after"`` (also accepting ``:`` or ``/``).
        ``0`` or ``"0,0"`` parses to ``(0.0, 0.0)`` (disabled).

    Returns
    -------
    tuple of (float, float) or None
        Normalized ``(before_sec, after_sec)`` pair, or ``None``.

    Raises
    ------
    ValueError
        If ``value`` is negative, boolean, non-finite, or malformed.
    """
    if value is None:
        return None
    if isinstance(value, bool):
        raise ValueError(
            f"rt_window_sec must be >= 0 or 'before,after', got {value!r}"
        )
    if isinstance(value, (int, float)):
        num = _normalize_rt_float(float(value), value)
        return (num, num)
    if isinstance(value, str):
        raw = value.strip()
        if not raw:
            raise ValueError(f"rt_window_sec must not be empty, got {value!r}")
        parts = [part.strip() for part in _MS1_PAIR_SPLIT_RE.split(raw)]
        if len(parts) not in (1, 2) or any(not part for part in parts):
            raise ValueError(
                "rt_window_sec must be a non-negative number or "
                f"'before,after' pair, got {value!r}"
            )
        vals: list[float] = []
        for part in parts:
            try:
                parsed = float(part)
            except ValueError as exc:
                raise ValueError(
                    "rt_window_sec must be a non-negative number or "
                    f"'before,after' pair, got {value!r}"
                ) from exc
            vals.append(_normalize_rt_float(parsed, value))
        return (vals[0], vals[0]) if len(vals) == 1 else (vals[0], vals[1])
    if isinstance(value, tuple) and len(value) == 2:
        before, after = value
        if (
            isinstance(before, bool)
            or isinstance(after, bool)
            or not isinstance(before, (int, float))
            or not isinstance(after, (int, float))
        ):
            raise ValueError(
                "rt_window_sec pair must contain finite numbers >= 0, "
                f"got {value!r}"
            )
        return (
            _normalize_rt_float(float(before), value),
            _normalize_rt_float(float(after), value),
        )
    raise ValueError(
        "rt_window_sec must be a non-negative number, (before, after) "
        f"tuple, 'before,after' string, or None, got {value!r}"
    )


def _format_rt_scalar(val: float) -> str:
    clean = 0.0 if val == 0.0 else float(val)
    if clean.is_integer() and abs(clean) < 1e15:
        return str(int(clean))
    return repr(clean)


def format_ms1_flanking_scans_provenance(pair: tuple[int, int]) -> int | str:
    """Format a normalized MS1 scan pair for mzPeak provenance."""
    before, after = parse_ms1_flanking_scans(pair)
    return before if before == after else f"{before},{after}"


def format_ms1_rt_window_provenance(
    pair: tuple[float, float],
) -> float | str:
    """Format a normalized MS1 RT pair (seconds) for mzPeak metadata."""
    parsed = parse_ms1_rt_window(pair)
    assert parsed is not None
    before, after = parsed
    if before == after:
        return float(before)
    return f"{_format_rt_scalar(before)},{_format_rt_scalar(after)}"


@dataclass(frozen=True)
class MS1SelectionConfig:
    """Configuration controlling symmetric or asymmetric MS1 extraction.

    Attributes
    ----------
    flanking_scans : int, tuple[int, int], or str, default=0
        Maximum MS1 spectra selected before and after each target MS2:
        non-negative integer ``N`` (symmetric ``(N, N)``), ``(before,
        after)`` tuple, or ``"before,after"`` string (e.g., ``"1,0"``
        for parent MS1 only; ``0`` or ``"0,0"`` disables count
        selection). Normalized to ``tuple[int, int]``.
    rt_window_sec : float, int, tuple, str, or None, default=None
        Retention-time window in seconds before and after each target
        MS2: non-negative number ``W`` (symmetric ``(W, W)``),
        ``(before, after)`` tuple, ``"before,after"`` string, or
        ``None`` / ``0`` / ``"0,0"`` to disable. When both axes are
        active, constraints intersect per side. Normalized to
        ``tuple[float, float] | None``.
    """

    flanking_scans: MS1FlankingInput = 0
    rt_window_sec: MS1RtWindowInput = None

    def __post_init__(self) -> None:
        flank_pair = parse_ms1_flanking_scans(self.flanking_scans)
        rt_parsed = parse_ms1_rt_window(self.rt_window_sec)
        rt_pair = (
            None
            if rt_parsed is None
            or (rt_parsed[0] == 0.0 and rt_parsed[1] == 0.0)
            else rt_parsed
        )
        scans_active = flank_pair[0] > 0 or flank_pair[1] > 0
        if scans_active and rt_pair is not None:
            before_ok = flank_pair[0] > 0 and rt_pair[0] > 0.0
            after_ok = flank_pair[1] > 0 and rt_pair[1] > 0.0
            if not before_ok and not after_ok:
                raise ValueError(
                    "flanking_scans and rt_window_sec have no overlapping "
                    f"active side: flanking_scans={flank_pair}, "
                    f"rt_window_sec={rt_pair}"
                )
        object.__setattr__(self, "flanking_scans", flank_pair)
        object.__setattr__(self, "rt_window_sec", rt_pair)

    @property
    def flanking_pair(self) -> tuple[int, int]:
        """Return normalized ``(before, after)`` MS1 scan counts."""
        assert isinstance(self.flanking_scans, tuple)
        return self.flanking_scans

    @property
    def flanking_before(self) -> int:
        """Return maximum preceding MS1 scan count."""
        return self.flanking_pair[0]

    @property
    def flanking_after(self) -> int:
        """Return maximum following MS1 scan count."""
        return self.flanking_pair[1]

    @property
    def rt_window_pair(self) -> tuple[float, float] | None:
        """Return normalized ``(before_sec, after_sec)`` RT window."""
        assert self.rt_window_sec is None or isinstance(
            self.rt_window_sec, tuple
        )
        return self.rt_window_sec

    @property
    def rt_window_before_sec(self) -> float | None:
        """Return preceding RT half-window in seconds, if RT active."""
        pair = self.rt_window_pair
        return None if pair is None else pair[0]

    @property
    def rt_window_after_sec(self) -> float | None:
        """Return following RT half-window in seconds, if RT active."""
        pair = self.rt_window_pair
        return None if pair is None else pair[1]

    @property
    def scans_active(self) -> bool:
        """Return True if scan-count selection is active on any side."""
        before, after = self.flanking_pair
        return before > 0 or after > 0

    @property
    def rt_active(self) -> bool:
        """Return True if RT-window selection is active on any side."""
        return self.rt_window_pair is not None

    @property
    def before_enabled(self) -> bool:
        """Return True if preceding/parent MS1 selection is active."""
        rt_pair = self.rt_window_pair
        if self.scans_active and rt_pair is not None:
            return self.flanking_before > 0 and rt_pair[0] > 0.0
        if self.scans_active:
            return self.flanking_before > 0
        if rt_pair is not None:
            return rt_pair[0] > 0.0
        return False

    @property
    def after_enabled(self) -> bool:
        """Return True if following MS1 selection is active."""
        rt_pair = self.rt_window_pair
        if self.scans_active and rt_pair is not None:
            return self.flanking_after > 0 and rt_pair[1] > 0.0
        if self.scans_active:
            return self.flanking_after > 0
        if rt_pair is not None:
            return rt_pair[1] > 0.0
        return False

    @property
    def enabled(self) -> bool:
        """Return True if any MS1 extraction criterion is active."""
        return self.before_enabled or self.after_enabled

    @property
    def effective_flanking_before(self) -> int | None:
        """Return effective preceding MS1 cap (``None`` = uncapped)."""
        if not self.before_enabled:
            return 0
        return self.flanking_before if self.scans_active else None

    @property
    def effective_flanking_after(self) -> int | None:
        """Return effective following MS1 cap (``None`` = uncapped)."""
        if not self.after_enabled:
            return 0
        return self.flanking_after if self.scans_active else None

    @property
    def effective_rt_before_sec(self) -> float | None:
        """Return effective preceding RT window in seconds, or None."""
        if not self.before_enabled or self.rt_window_pair is None:
            return None
        return self.rt_window_pair[0]

    @property
    def effective_rt_after_sec(self) -> float | None:
        """Return effective following RT window in seconds, or None."""
        if not self.after_enabled or self.rt_window_pair is None:
            return None
        return self.rt_window_pair[1]


@dataclass(frozen=True)
class ScanHeader:
    """Lightweight spectrum header captured without binary decoding.

    Attributes
    ----------
    file_pos : int
        0-based sequential position of the spectrum in the input file.
    native_id : str
        Original native spectrum identifier (mzML ``id`` or mzXML
        ``num``).
    scan_number : int or None
        Parsed integer scan number if present in ``native_id``.
    ms_level : int
        MS level (1 for MS1, 2 for MS2, etc.).
    rt_sec : float or None
        Scan start retention time normalized to seconds.
    precursor_ref : str or None
        Native ID or scan number of the precursor scan, if recorded.
    """

    file_pos: int
    native_id: str
    scan_number: int | None
    ms_level: int
    rt_sec: float | None
    precursor_ref: str | None


@dataclass(frozen=True)
class SpectrumRecord:
    """Normalized MS1 or MS2 spectrum aligned with mzPeak metadata.

    Peak arrays follow strict dtype conventions: ``mz_array`` is 1D
    ``float64`` (Th) and ``intensity_array`` is 1D ``float32``.
    ``retention_time_sec`` is in seconds and ``polarity`` is ``+1``
    (positive), ``-1`` (negative), or ``None`` (unspecified).
    """

    spectrum_index: int
    dataset_id: str | None
    run_id: str
    source_file: str
    native_id: str
    scan_number: int | None
    usi: str | None
    ms_level: int
    retention_time_sec: float | None
    polarity: int | None
    spectrum_representation: str | None
    precursor_spectrum_index: int | None
    precursor_native_id: str | None
    precursor_mz: float | None
    precursor_charge: int | None
    precursor_intensity: float | None
    isolation_window_target_mz: float | None
    isolation_window_lower_offset: float | None
    isolation_window_upper_offset: float | None
    collision_energy: float | None
    dissociation_method: str | None
    annotation: str | None
    psm_charge: int | None
    mz_array: np.ndarray
    intensity_array: np.ndarray
    dissociation_accession: str | None = None
    normalized_collision_energy: float | None = None


@dataclass
class _BufferedMS1:
    """Rolling-window entry holding an undecoded MS1 until emitted."""

    file_pos: int
    native_id: str
    scan_number: int | None
    rt_sec: float | None
    raw_spec: dict[str, Any] | None
    emitted_out_idx: int | None = None


@dataclass
class _AfterWindow:
    """Active post-MS2 flanking MS1 acceptance window."""

    remaining_count: int | None
    target_rt: float | None


def _parse_optional_int(value: Any) -> int | None:
    if value is None:
        return None
    text = str(value).strip().rstrip("+-")
    if not text:
        return None
    try:
        num = float(text)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(num) or not num.is_integer():
        return None
    try:
        return int(num)
    except (OverflowError, ValueError):
        return None


def _parse_optional_float(value: Any) -> float | None:
    if value is None:
        return None
    try:
        num = float(value)
    except (TypeError, ValueError):
        return None
    return num if math.isfinite(num) else None


def load_batch_psms(
    tsv_path: str | Path,
    *,
    filename_column: str = "filename",
    scan_column: str = "scan",
    annotation_column: str | None = "annotation",
    charge_column: str | None = "charge",
) -> list[RunBatchEntry]:
    """Load one or more runs and their target PSMs from a batch TSV.

    Parameters
    ----------
    tsv_path : str or Path
        Per-run or dataset-batch TSV created by ``group_tsv``.
    filename_column : str, default='filename'
        Column containing spectrum file paths.
    scan_column : str, default='scan'
        Column containing integer MS2 scan numbers.
    annotation_column : str or None, default='annotation'
        Optional column containing peptide/spectrum annotations.
    charge_column : str or None, default='charge'
        Optional column containing fallback precursor charge states.

    Returns
    -------
    list of RunBatchEntry
        Runs sorted deterministically by ``filename``.

    Raises
    ------
    ValueError
        If the file is empty or missing required columns.
    """
    _ensure_csv_field_size_limit()
    path = Path(tsv_path)
    required = {filename_column, scan_column}
    by_run: dict[str, list[TargetPSM]] = {}
    usi_by_run: dict[str, str | None] = {}

    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        fields = set(reader.fieldnames or ())
        missing = required - fields
        if missing:
            raise ValueError(
                f"Missing required columns {sorted(missing)} in {path}"
            )
        has_ann = bool(annotation_column and annotation_column in fields)
        has_chg = bool(charge_column and charge_column in fields)
        has_usi_col = "usi_ms_run" in fields
        for row in reader:
            fname = (row[filename_column] or "").strip()
            if not fname:
                continue
            scan_num = _parse_optional_int(row[scan_column])
            if scan_num is None:
                raise ValueError(
                    f"Invalid scan value {row[scan_column]!r} in {path}"
                )
            ann_val: str | None = None
            if has_ann and annotation_column is not None:
                stripped = (row.get(annotation_column) or "").strip()
                ann_val = stripped or None
            chg_val: int | None = None
            if has_chg and charge_column is not None:
                chg_val = _parse_optional_int(row.get(charge_column))
            by_run.setdefault(fname, []).append(
                TargetPSM(
                    scan=scan_num,
                    annotation=ann_val,
                    charge=chg_val,
                )
            )
            if fname not in usi_by_run:
                usi_val = (
                    (row.get("usi_ms_run") or "").strip()
                    if has_usi_col
                    else ""
                )
                usi_by_run[fname] = usi_val or None

    if not by_run:
        raise ValueError(f"Group TSV contains no PSM rows: {path}")

    return [
        RunBatchEntry(
            filename=fname,
            usi_ms_run=usi_by_run[fname],
            target_psms=by_run[fname],
        )
        for fname in sorted(by_run.keys())
    ]


def load_group_psms(
    tsv_path: str | Path,
    *,
    filename_column: str = "filename",
    scan_column: str = "scan",
    annotation_column: str | None = "annotation",
    charge_column: str | None = "charge",
) -> tuple[str, list[TargetPSM]]:
    """Load run filename and target PSMs from a single-run group TSV."""
    entries = load_batch_psms(
        tsv_path,
        filename_column=filename_column,
        scan_column=scan_column,
        annotation_column=annotation_column,
        charge_column=charge_column,
    )
    return entries[0].filename, entries[0].target_psms


def detect_spectrum_format(path: str | Path) -> tuple[str, bool]:
    """Detect spectrum format (``mzml``/``mzxml``) and gzip state.

    Parameters
    ----------
    path : str or Path
        Spectrum file path.

    Returns
    -------
    tuple of (str, bool)
        ``(format_name, is_gzipped)`` with ``"mzml"`` or ``"mzxml"``.
    """
    name = Path(path).name.lower()
    is_gz = name.endswith(".gz")
    stem = name[:-3] if is_gz else name
    if stem.endswith(".mzml"):
        return "mzml", is_gz
    if stem.endswith(".mzxml"):
        return "mzxml", is_gz
    raise ValueError(f"Unsupported spectrum file type: {path}")


def _read_mzml_spectrum_index(
    path: Path,
) -> tuple[list[tuple[str, int]], int] | None:
    """Parse trailing ``<index name="spectrum">`` offsets in O(1) seek.

    Returns ``([(native_id, start_offset), ...], index_list_offset)`` or
    ``None`` when the file is unindexed or has a malformed index.
    """
    try:
        size = path.stat().st_size
        if size == 0:
            return None
        tail_len = min(size, 4096)
        with path.open("rb") as fh:
            fh.seek(size - tail_len)
            tail = fh.read(tail_len)
            match = _INDEX_LIST_OFFSET_RE.search(tail)
            if not match:
                return None
            idx_offset = int(match.group(1))
            if idx_offset <= 0 or idx_offset >= size:
                return None
            fh.seek(idx_offset)
            idx_bytes = fh.read()
    except OSError:
        return None

    block_match = _SPECTRUM_INDEX_BLOCK_RE.search(idx_bytes)
    if not block_match:
        return None

    entries: list[tuple[str, int]] = []
    prev_offset = -1
    for m in _OFFSET_ENTRY_RE.finditer(block_match.group(2)):
        nid = html.unescape(m.group(2).decode("utf-8", errors="replace"))
        off = int(m.group(3))
        if off <= prev_offset or off >= idx_offset:
            return None
        entries.append((nid, off))
        prev_offset = off

    return (entries, idx_offset) if entries else None


@dataclass(frozen=True)
class _CVTerm:
    name: str
    relationship: tuple[Any, ...] = ()


class _OfflineCV:
    """Minimal offline CV lookup avoiding psims OBO startup cost."""

    _UNITS: ClassVar[dict[str, _CVTerm]] = {
        "UO:0000010": _CVTerm("second"),
        "UO:0000031": _CVTerm("minute"),
        "UO:0000028": _CVTerm("millisecond"),
        "UO:0000032": _CVTerm("hour"),
        "MS:1000038": _CVTerm("minute"),
        "MS:1000039": _CVTerm("second"),
    }
    _EMPTY = _CVTerm("")

    def __getitem__(self, key: str) -> _CVTerm:
        return self._UNITS.get(key, self._EMPTY)


_OFFLINE_CV = _OfflineCV()


class _SafeMzXML(mzxml.MzXML):
    """Avoid pyteomics KeyError on empty ``<peaks/>`` when lazy-decoding."""

    def _decode_peaks(self, info: dict[str, Any]) -> None:
        if not self.decode_binary and isinstance(
            info.get("peaks"), (dict, list)
        ):
            peaks_obj = info.pop("peaks")
            arrays = (
                peaks_obj[0]
                if isinstance(peaks_obj, list) and peaks_obj
                else (peaks_obj if isinstance(peaks_obj, dict) else {})
            )
            for key in self._array_keys:
                info[key] = arrays.get(key)
            return
        super()._decode_peaks(info)


@contextmanager
def _open_reader(
    path: Path,
    fmt: str,
    is_gz: bool,
    *,
    use_index: bool,
    decode_binary: bool,
) -> Generator[Any, None, None]:
    reader_cls = mzml.MzML if fmt == "mzml" else _SafeMzXML
    extra_kwargs: dict[str, Any] = {"cv": _OFFLINE_CV} if fmt == "mzml" else {}
    if is_gz:
        with (
            gzip.open(path, "rb") as gz_handle,
            reader_cls(
                gz_handle,
                use_index=False,
                decode_binary=decode_binary,
                read_schema=False,
                **extra_kwargs,
            ) as reader,
        ):
            yield reader
    else:
        with reader_cls(
            str(path),
            use_index=use_index,
            decode_binary=decode_binary,
            read_schema=False,
            **extra_kwargs,
        ) as reader:
            yield reader


def extract_scan_number_from_id(native_id: str) -> int | None:
    """Parse an integer scan number from a native spectrum ID.

    Parameters
    ----------
    native_id : str
        Vendor nativeID (e.g., Thermo ``scan=42``, Agilent
        ``scanId=42``, Waters ``function=2 ... scan=42``, or mzXML
        ``"42"``).

    Returns
    -------
    int or None
        Extracted integer scan number, or ``None`` if absent.
    """
    if _INT_ONLY_RE.match(native_id):
        return int(native_id)
    for pattern in _SCAN_TOKEN_RES:
        match = pattern.search(native_id)
        if match:
            return int(match.group(1))
    return None


def _convert_rt_to_seconds(
    rt_val: Any,
    *,
    default_unit: str,
) -> float | None:
    num = _parse_optional_float(rt_val)
    if num is None:
        return None
    unit = getattr(rt_val, "unit_info", None)
    unit_key = (default_unit if unit is None else str(unit)).strip().lower()
    scale = _RT_SCALE_TO_SEC.get(unit_key)
    if scale is None:
        raise ValueError(f"Unknown retention time unit: {unit!r}")
    return num * scale


def _extract_rt_seconds(spectrum: dict[str, Any], fmt: str) -> float | None:
    if fmt == "mzml":
        scans = spectrum.get("scanList", {}).get("scan")
        if not scans:
            return None
        rt_val = scans[0].get("scan start time")
        return (
            _convert_rt_to_seconds(rt_val, default_unit="second")
            if rt_val is not None
            else None
        )

    rt_val = spectrum.get("retentionTime")
    return (
        _convert_rt_to_seconds(rt_val, default_unit="minute")
        if rt_val is not None
        else None
    )


def _extract_ms_level(spectrum: dict[str, Any], fmt: str) -> int:
    raw = spectrum.get("ms level" if fmt == "mzml" else "msLevel", 1)
    level = _parse_optional_int(raw)
    return level if level is not None and level >= 1 else 1


def _extract_precursor_ref(spectrum: dict[str, Any], fmt: str) -> str | None:
    if fmt == "mzml":
        precursors = spectrum.get("precursorList", {}).get("precursor")
        if not precursors:
            return None
        ref = precursors[0].get("spectrumRef")
        return str(ref) if ref else None

    precursors = spectrum.get("precursorMz")
    if not precursors:
        return None
    ref = precursors[0].get("precursorScanNum")
    return str(ref) if ref else None


def _decode_single_record(reader: Any, raw: Any) -> Any:
    if not hasattr(raw, "data"):
        return raw
    if not raw.data or not isinstance(raw.data, (str, bytes)):
        return np.empty(0, dtype=np.float64)
    return reader.decode_data_array(raw.data, raw.compression, raw.dtype)


def _decode_arrays(
    reader: Any,
    spectrum: dict[str, Any],
    fmt: str,
    decoded_already: bool,
) -> tuple[np.ndarray, np.ndarray]:
    mz_raw = spectrum.get("m/z array")
    int_raw = spectrum.get("intensity array")

    if mz_raw is None or int_raw is None:
        return np.empty(0, dtype=np.float64), np.empty(0, dtype=np.float32)

    if not decoded_already:
        if fmt == "mzxml" and hasattr(mz_raw, "data"):
            arr = _decode_single_record(reader, mz_raw)
            if len(arr) == 0:
                return (
                    np.empty(0, dtype=np.float64),
                    np.empty(0, dtype=np.float32),
                )
            mz_vals = arr["m/z array"]
            int_vals = arr["intensity array"]
        else:
            mz_vals = _decode_single_record(reader, mz_raw)
            int_vals = _decode_single_record(reader, int_raw)
    else:
        mz_vals = mz_raw
        int_vals = int_raw

    mz_arr = np.asarray(mz_vals, dtype=np.float64).ravel()
    int_arr = np.asarray(int_vals, dtype=np.float32).ravel()
    if mz_arr.shape != int_arr.shape:
        raise ValueError(
            f"Mismatched m/z ({mz_arr.shape}) and intensity "
            f"({int_arr.shape}) array lengths"
        )
    return mz_arr, int_arr


def _extract_polarity(spectrum: dict[str, Any], fmt: str) -> int | None:
    if fmt == "mzml":
        if "positive scan" in spectrum:
            return 1
        if "negative scan" in spectrum:
            return -1
        return None

    pol = str(spectrum.get("polarity", "")).strip()
    if pol == "+":
        return 1
    if pol == "-":
        return -1
    return None


def _extract_representation(spectrum: dict[str, Any], fmt: str) -> str | None:
    if fmt == "mzml":
        if "centroid spectrum" in spectrum:
            return "centroid"
        if "profile spectrum" in spectrum:
            return "profile"
        return None

    centroided = spectrum.get("centroided")
    if centroided is None:
        return None
    norm = str(centroided).strip().lower()
    if norm in ("1", "true"):
        return "centroid"
    if norm in ("0", "false"):
        return "profile"
    return None


def _extract_precursor_metadata(
    spectrum: dict[str, Any],
    fmt: str,
    fallback_charge: int | None,
) -> dict[str, Any]:
    meta: dict[str, Any] = {
        "precursor_native_id": _extract_precursor_ref(spectrum, fmt),
        "precursor_mz": None,
        "precursor_charge": None,
        "precursor_intensity": None,
        "isolation_window_target_mz": None,
        "isolation_window_lower_offset": None,
        "isolation_window_upper_offset": None,
        "collision_energy": None,
        "normalized_collision_energy": None,
        "dissociation_method": None,
        "dissociation_accession": None,
    }

    if fmt == "mzml":
        precursors = spectrum.get("precursorList", {}).get("precursor")
        if not precursors:
            meta["precursor_charge"] = fallback_charge
            return meta
        precursor = precursors[0]

        iso = precursor.get("isolationWindow") or {}
        iso_target = _parse_optional_float(
            iso.get("isolation window target m/z")
        )
        meta["isolation_window_target_mz"] = iso_target
        meta["isolation_window_lower_offset"] = _parse_optional_float(
            iso.get("isolation window lower offset")
        )
        meta["isolation_window_upper_offset"] = _parse_optional_float(
            iso.get("isolation window upper offset")
        )

        sel_ions = precursor.get("selectedIonList", {}).get("selectedIon")
        if sel_ions:
            sel = sel_ions[0]
            meta["precursor_mz"] = (
                _parse_optional_float(sel.get("selected ion m/z"))
                or iso_target
            )
            charge = _parse_optional_int(sel.get("charge state"))
            if charge is None:
                charge = _parse_optional_int(sel.get("possible charge state"))
            meta["precursor_charge"] = (
                charge if charge is not None else fallback_charge
            )
            meta["precursor_intensity"] = _parse_optional_float(
                sel.get("peak intensity")
            )
        else:
            meta["precursor_mz"] = iso_target
            meta["precursor_charge"] = fallback_charge

        activation = precursor.get("activation") or {}
        meta["collision_energy"] = _parse_optional_float(
            activation.get("collision energy")
        )
        meta["normalized_collision_energy"] = _parse_optional_float(
            activation.get("normalized collision energy")
        )
        fallback_dissoc: tuple[str, str | None] | None = None
        for key, val in activation.items():
            if val not in ("", None) or key in ("count",):
                continue
            key_str = str(key)
            key_lower = key_str.strip().lower()
            acc = getattr(key, "accession", None)
            acc_str = str(acc) if acc else None
            is_known = (
                (acc_str in _KNOWN_DISSOCIATION_ACCESSIONS)
                or (key_lower in DISSOCIATION_CURIES)
                or ("dissociation" in key_lower)
                or ("fragmentation" in key_lower)
            )
            if is_known:
                meta["dissociation_method"] = key_str
                meta["dissociation_accession"] = acc_str
                break
            if fallback_dissoc is None and "energy" not in key_lower:
                fallback_dissoc = (key_str, acc_str)
        if meta["dissociation_method"] is None and fallback_dissoc is not None:
            meta["dissociation_method"], meta["dissociation_accession"] = (
                fallback_dissoc
            )
        return meta

    # mzXML precursor metadata.
    precursors = spectrum.get("precursorMz")
    meta["collision_energy"] = _parse_optional_float(
        spectrum.get("collisionEnergy")
    )
    if not precursors:
        meta["precursor_charge"] = fallback_charge
        return meta
    precursor = precursors[0]
    pmz = _parse_optional_float(precursor.get("precursorMz"))
    meta["precursor_mz"] = pmz
    pcharge = _parse_optional_int(precursor.get("precursorCharge"))
    meta["precursor_charge"] = (
        pcharge if pcharge is not None else fallback_charge
    )
    meta["precursor_intensity"] = _parse_optional_float(
        precursor.get("precursorIntensity")
    )
    wideness = _parse_optional_float(precursor.get("windowWideness"))
    if wideness is not None and wideness > 0:
        half = wideness / 2.0
        meta["isolation_window_target_mz"] = pmz
        meta["isolation_window_lower_offset"] = half
        meta["isolation_window_upper_offset"] = half
    act_method = precursor.get("activationMethod") or spectrum.get(
        "activationMethod"
    )
    if act_method:
        meta["dissociation_method"] = str(act_method)
    return meta


def _parse_rt_cv_param(child: Any) -> float | None:
    """Parse ``MS:1000016`` (scan start time) cvParam into seconds."""
    val = _parse_optional_float(child.attrib.get("value"))
    if val is None:
        return None
    u_acc = child.attrib.get("unitAccession")
    u_name = child.attrib.get("unitName")
    if u_acc in _OfflineCV._UNITS:
        unit_key = _OfflineCV._UNITS[u_acc].name
    elif u_name:
        unit_key = u_name.strip().lower()
    elif u_acc:
        unit_key = u_acc.strip().lower()
    else:
        unit_key = "second"
    scale = _RT_SCALE_TO_SEC.get(unit_key)
    if scale is None:
        raise ValueError(f"Unknown retention time unit: {(u_name or u_acc)!r}")
    return val * scale


def _extract_cv_ms_level_and_rt(
    elem: Any,
) -> tuple[int | None, float | None]:
    """Extract ``(ms_level, rt_sec)`` from cvParam descendants."""
    ms_level: int | None = None
    rt_sec: float | None = None
    for child in elem.iter():
        tag = child.tag
        if tag.endswith("}cvParam") or tag == "cvParam":
            acc = child.attrib.get("accession")
            if acc == "MS:1000511" and ms_level is None:
                lvl = _parse_optional_int(child.attrib.get("value"))
                if lvl is not None and lvl >= 1:
                    ms_level = lvl
            elif acc == "MS:1000016" and rt_sec is None:
                rt_sec = _parse_rt_cv_param(child)
    return ms_level, rt_sec


def _read_mzml_param_groups(
    fh: BinaryIO,
    first_spec_offset: int,
) -> dict[str, tuple[int | None, float | None]]:
    """Parse ``<referenceableParamGroupList>`` header definitions once."""
    read_len = min(first_spec_offset, _MAX_PARAM_GROUP_HEADER_BYTES)
    if read_len <= 0:
        return {}
    fh.seek(0)
    header_bytes = fh.read(read_len)
    match = _REF_PARAM_GROUP_LIST_RE.search(header_bytes)
    if not match:
        return {}
    try:
        root = etree.fromstring(match.group(0))
    except etree.XMLSyntaxError:
        return {}
    groups: dict[str, tuple[int | None, float | None]] = {}
    for child in root:
        tag = child.tag
        if tag.endswith("}referenceableParamGroup") or (
            tag == "referenceableParamGroup"
        ):
            gid = child.attrib.get("id")
            if gid:
                groups[gid] = _extract_cv_ms_level_and_rt(child)
    return groups


def _read_mzml_slice_header(
    fh: BinaryIO,
    pos: int,
    native_id: str,
    start: int,
    end: int,
    param_groups: dict[str, tuple[int | None, float | None]] | None = None,
) -> ScanHeader:
    """Read only XML header bytes before ``<binaryDataArrayList>``."""
    fh.seek(start)
    remaining = end - start
    buf = fh.read(min(remaining, _HEADER_READ_CHUNK))
    bin_marker = b"<binaryDataArrayList"
    cut = buf.find(bin_marker)
    while cut == -1 and len(buf) < remaining:
        more = fh.read(min(remaining - len(buf), _HEADER_READ_CHUNK))
        if not more:
            break
        buf += more
        cut = buf.find(bin_marker)

    if cut != -1:
        xml_fragment = buf[:cut] + b"</spectrum>"
    else:
        close_idx = buf.rfind(b"</spectrum>")
        xml_fragment = (
            buf[: close_idx + len(b"</spectrum>")] if close_idx != -1 else buf
        )

    elem = etree.fromstring(xml_fragment)
    ms_level: int | None = None
    rt_sec: float | None = None
    precursor_ref: str | None = None

    for child in elem.iter():
        tag = child.tag
        if tag.endswith("}cvParam") or tag == "cvParam":
            acc = child.attrib.get("accession")
            if acc == "MS:1000511" and ms_level is None:
                lvl = _parse_optional_int(child.attrib.get("value"))
                if lvl is not None and lvl >= 1:
                    ms_level = lvl
            elif acc == "MS:1000016" and rt_sec is None:
                rt_sec = _parse_rt_cv_param(child)
        elif (
            param_groups
            and (
                tag.endswith("}referenceableParamGroupRef")
                or tag == "referenceableParamGroupRef"
            )
            and (ms_level is None or rt_sec is None)
        ):
            ref_id = child.attrib.get("ref")
            if ref_id and ref_id in param_groups:
                pg_lvl, pg_rt = param_groups[ref_id]
                if ms_level is None and pg_lvl is not None:
                    ms_level = pg_lvl
                if rt_sec is None and pg_rt is not None:
                    rt_sec = pg_rt
        elif (
            (tag.endswith("}precursor") or tag == "precursor")
            and precursor_ref is None
            and "spectrumRef" in child.attrib
        ):
            precursor_ref = child.attrib["spectrumRef"] or None

    return ScanHeader(
        file_pos=pos,
        native_id=native_id,
        scan_number=extract_scan_number_from_id(native_id),
        ms_level=ms_level if ms_level is not None else 1,
        rt_sec=rt_sec,
        precursor_ref=precursor_ref,
    )


def _decode_mzml_slice(
    fh: BinaryIO,
    reader: Any,
    start: int,
    end: int,
) -> tuple[dict[str, Any], np.ndarray, np.ndarray]:
    """Decode one exact ``<spectrum>...</spectrum>`` byte range."""
    fh.seek(start)
    chunk = fh.read(end - start)
    close_idx = chunk.rfind(b"</spectrum>")
    if close_idx == -1:
        raise ValueError(
            f"Incomplete <spectrum> slice at byte offsets [{start}, {end})"
        )
    spec_bytes = chunk[: close_idx + len(b"</spectrum>")]
    if hasattr(reader, "_get_info_smart"):
        elem = etree.fromstring(spec_bytes)
        spec = reader._get_info_smart(elem)
    else:
        wrapped = (
            b'<mzML xmlns="http://psi.hupo.org/ms/mzml" version="1.1.0">'
            b'<run id="slice"><spectrumList count="1">'
            + spec_bytes
            + b"</spectrumList></run></mzML>"
        )
        with mzml.MzML(
            io.BytesIO(wrapped),
            use_index=False,
            decode_binary=True,
            read_schema=False,
            cv=_OFFLINE_CV,
        ) as slice_reader:
            spec = next(slice_reader)
    mz_arr, int_arr = _decode_arrays(
        reader, spec, "mzml", decoded_already=True
    )
    return spec, mz_arr, int_arr


def _resolve_indexed_targets(
    entries: Sequence[tuple[str, int]],
    idx_end: int,
    fh: BinaryIO,
    target_scans: Sequence[int],
    header_cache: dict[int, ScanHeader],
    param_groups: dict[str, tuple[int | None, float | None]] | None = None,
    id_to_pos: dict[str, int] | None = None,
) -> dict[int, int]:
    """Resolve requested scan numbers from the mzML offset index."""
    if id_to_pos is None:
        id_to_pos = {nid: pos for pos, (nid, _) in enumerate(entries)}
    unique_scans = list(dict.fromkeys(target_scans))

    # Strategy 1: exact nativeID format match (O(k)).
    for id_fmt in _MZML_EXACT_ID_FORMATS:
        resolved: dict[int, int] = {}
        for scan in unique_scans:
            pos = id_to_pos.get(id_fmt % scan)
            if pos is None:
                break
            resolved[scan] = pos
        else:
            return resolved

    # Strategy 2: scan token regex, breaking ties by MS2+ header check.
    token_positions: dict[int, list[int]] = {}
    for pos, (nid, _) in enumerate(entries):
        snum = extract_scan_number_from_id(nid)
        if snum is not None:
            token_positions.setdefault(snum, []).append(pos)

    if token_positions:
        resolved = {}
        missing = False
        for scan in unique_scans:
            cands = token_positions.get(scan)
            if not cands:
                missing = True
                break
            if len(cands) == 1:
                resolved[scan] = cands[0]
            else:
                chosen = cands[0]
                for c_pos in cands:
                    hdr = header_cache.get(c_pos)
                    if hdr is None:
                        s_off = entries[c_pos][1]
                        e_off = (
                            entries[c_pos + 1][1]
                            if c_pos + 1 < len(entries)
                            else idx_end
                        )
                        hdr = _read_mzml_slice_header(
                            fh,
                            c_pos,
                            entries[c_pos][0],
                            s_off,
                            e_off,
                            param_groups=param_groups,
                        )
                        header_cache[c_pos] = hdr
                    if hdr.ms_level >= 2:
                        chosen = c_pos
                        break
                resolved[scan] = chosen
        if not missing:
            return resolved

    # Strategy 3: 1-based sequential/index fallback when no scan tokens.
    if not token_positions:
        index_to_pos: dict[int, int] = {}
        for pos, (nid, _) in enumerate(entries):
            idx_m = _INDEX_TOKEN_RE.search(nid)
            if idx_m:
                index_to_pos[int(idx_m.group(1)) + 1] = pos
            else:
                index_to_pos[pos + 1] = pos
        resolved = {}
        for scan in unique_scans:
            pos = index_to_pos.get(scan)
            if pos is None:
                break
            resolved[scan] = pos
        else:
            return resolved

    sample_ids = [nid for nid, _ in entries[:3]]
    unmatched = [
        s
        for s in unique_scans
        if s not in token_positions
        and all((f % s) not in id_to_pos for f in _MZML_EXACT_ID_FORMATS)
    ]
    raise ScanLookupError(
        f"Could not resolve scan numbers {unmatched[:10]} "
        f"(sample native IDs: {sample_ids})"
    )


def _build_record(
    *,
    spectrum_index: int,
    dataset_id: str | None,
    run_id: str,
    source_file: str,
    usi_ms_run: str,
    native_id: str,
    scan_number: int | None,
    ms_level: int,
    spectrum: dict[str, Any],
    fmt: str,
    mz_array: np.ndarray,
    intensity_array: np.ndarray,
    precursor_spectrum_index: int | None,
    precursor_native_id_override: str | None,
    target_psm: TargetPSM | None,
) -> SpectrumRecord:
    usi = (
        f"mzspec:{dataset_id}:{usi_ms_run}:scan:{scan_number}"
        if dataset_id is not None and scan_number is not None
        else None
    )
    rt_sec = _extract_rt_seconds(spectrum, fmt)
    polarity = _extract_polarity(spectrum, fmt)
    representation = _extract_representation(spectrum, fmt)

    if ms_level >= 2:
        pmeta = _extract_precursor_metadata(
            spectrum,
            fmt,
            fallback_charge=target_psm.charge if target_psm else None,
        )
        p_native_id = (
            pmeta["precursor_native_id"] or precursor_native_id_override
        )
    else:
        pmeta = {
            "precursor_mz": None,
            "precursor_charge": None,
            "precursor_intensity": None,
            "isolation_window_target_mz": None,
            "isolation_window_lower_offset": None,
            "isolation_window_upper_offset": None,
            "collision_energy": None,
            "normalized_collision_energy": None,
            "dissociation_method": None,
            "dissociation_accession": None,
        }
        p_native_id = None

    return SpectrumRecord(
        spectrum_index=spectrum_index,
        dataset_id=dataset_id,
        run_id=run_id,
        source_file=source_file,
        native_id=native_id,
        scan_number=scan_number,
        usi=usi,
        ms_level=ms_level,
        retention_time_sec=rt_sec,
        polarity=polarity,
        spectrum_representation=representation,
        precursor_spectrum_index=precursor_spectrum_index,
        precursor_native_id=p_native_id,
        precursor_mz=pmeta["precursor_mz"],
        precursor_charge=pmeta["precursor_charge"],
        precursor_intensity=pmeta["precursor_intensity"],
        isolation_window_target_mz=pmeta["isolation_window_target_mz"],
        isolation_window_lower_offset=pmeta["isolation_window_lower_offset"],
        isolation_window_upper_offset=pmeta["isolation_window_upper_offset"],
        collision_energy=pmeta["collision_energy"],
        dissociation_method=pmeta["dissociation_method"],
        dissociation_accession=pmeta["dissociation_accession"],
        normalized_collision_energy=pmeta["normalized_collision_energy"],
        annotation=target_psm.annotation if target_psm else None,
        psm_charge=target_psm.charge if target_psm else None,
        mz_array=mz_array,
        intensity_array=intensity_array,
    )


def _iter_indexed_mzml_slices(
    *,
    path: Path,
    entries: Sequence[tuple[str, int]],
    idx_end: int,
    run_id: str,
    dataset_id: str | None,
    source_file: str,
    usi_ms_run: str,
    target_psms: Sequence[TargetPSM],
    cfg: MS1SelectionConfig,
) -> Iterator[SpectrumRecord] | None:
    """Extract from indexed mzML via O(1) byte slices.

    Returns ``None`` if sparse local MS1 probing exceeds 25% of the
    file (in which case single-pass sequential streaming is faster).
    """
    n_total = len(entries)
    id_to_pos = {nid: pos for pos, (nid, _) in enumerate(entries)}
    header_cache: dict[int, ScanHeader] = {}

    def _slice_bounds(pos: int) -> tuple[int, int]:
        start = entries[pos][1]
        end = entries[pos + 1][1] if pos + 1 < n_total else idx_end
        return start, end

    try:
        with path.open("rb") as fh:
            param_groups = _read_mzml_param_groups(fh, entries[0][1])

            def _get_header(pos: int) -> ScanHeader:
                hdr = header_cache.get(pos)
                if hdr is None:
                    start, end = _slice_bounds(pos)
                    hdr = _read_mzml_slice_header(
                        fh,
                        pos,
                        entries[pos][0],
                        start,
                        end,
                        param_groups=param_groups,
                    )
                    header_cache[pos] = hdr
                return hdr

            scan_to_pos = _resolve_indexed_targets(
                entries,
                idx_end,
                fh,
                [p.scan for p in target_psms],
                header_cache,
                param_groups=param_groups,
                id_to_pos=id_to_pos,
            )
            psms_by_pos: dict[int, list[TargetPSM]] = {}
            for psm in target_psms:
                psms_by_pos.setdefault(scan_to_pos[psm.scan], []).append(psm)

            target_positions = sorted(psms_by_pos.keys())
            selected_ms1: set[int] = set()
            parent_map: dict[int, int | None] = {}

            if cfg.enabled:
                max_probes = max(256, n_total // 4)
                before_enabled = cfg.before_enabled
                after_enabled = cfg.after_enabled
                max_before = cfg.effective_flanking_before
                max_after = cfg.effective_flanking_after
                rt_before = cfg.effective_rt_before_sec
                rt_after = cfg.effective_rt_after_sec

                for ms2_pos in target_positions:
                    if len(header_cache) > max_probes:
                        return None
                    ms2_hdr = _get_header(ms2_pos)
                    ms2_rt = ms2_hdr.rt_sec

                    if before_enabled:
                        rt_before_blocked = (
                            rt_before is not None and ms2_rt is None
                        )
                        parent_pos: int | None = None
                        if ms2_hdr.precursor_ref is not None:
                            ref_pos = id_to_pos.get(ms2_hdr.precursor_ref)
                            if (
                                ref_pos is not None
                                and _get_header(ref_pos).ms_level == 1
                            ):
                                parent_pos = ref_pos

                        taken_before = 0
                        if parent_pos is not None:
                            selected_ms1.add(parent_pos)
                            taken_before = 1

                        need_back_walk = (parent_pos is None) or (
                            not rt_before_blocked
                            and (
                                max_before is None or taken_before < max_before
                            )
                        )
                        if need_back_walk:
                            for cand_pos in range(ms2_pos - 1, -1, -1):
                                if len(header_cache) > max_probes:
                                    return None
                                if cand_pos == parent_pos:
                                    continue
                                cand_hdr = _get_header(cand_pos)
                                if cand_hdr.ms_level != 1:
                                    continue
                                if parent_pos is None:
                                    parent_pos = cand_pos
                                    selected_ms1.add(cand_pos)
                                    taken_before += 1
                                    if rt_before_blocked or (
                                        max_before is not None
                                        and taken_before >= max_before
                                    ):
                                        break
                                    continue
                                if (
                                    max_before is not None
                                    and taken_before >= max_before
                                ):
                                    break
                                if rt_before is not None:
                                    if (
                                        ms2_rt is None
                                        or cand_hdr.rt_sec is None
                                    ):
                                        continue
                                    if abs(ms2_rt - cand_hdr.rt_sec) > (
                                        rt_before
                                    ):
                                        if cand_hdr.rt_sec < ms2_rt:
                                            break
                                        continue
                                selected_ms1.add(cand_pos)
                                taken_before += 1
                                if (
                                    max_before is not None
                                    and taken_before >= max_before
                                ):
                                    break

                        parent_map[ms2_pos] = parent_pos

                    if not after_enabled:
                        continue
                    if rt_after is not None and ms2_rt is None:
                        continue
                    taken_after = 0
                    for cand_pos in range(ms2_pos + 1, n_total):
                        if len(header_cache) > max_probes:
                            return None
                        if max_after is not None and taken_after >= max_after:
                            break
                        cand_hdr = _get_header(cand_pos)
                        if cand_hdr.ms_level != 1:
                            continue
                        if rt_after is not None:
                            if ms2_rt is None or cand_hdr.rt_sec is None:
                                continue
                            if abs(cand_hdr.rt_sec - ms2_rt) > rt_after:
                                if cand_hdr.rt_sec > ms2_rt:
                                    break
                                continue
                        selected_ms1.add(cand_pos)
                        taken_after += 1

            selected_positions = sorted(selected_ms1 | set(target_positions))

            # Validate boundary slices before yielding so shifted
            # offsets or root-inherited XML namespaces fall back to
            # single-pass streaming cleanly.
            check_positions = (
                (selected_positions[0], selected_positions[-1])
                if len(selected_positions) > 1
                else tuple(selected_positions)
            )
            for chk_pos in check_positions:
                s_off, e_off = _slice_bounds(chk_pos)
                fh.seek(s_off)
                raw_slice = fh.read(e_off - s_off)
                close_i = raw_slice.rfind(b"</spectrum>")
                if close_i == -1:
                    return None
                etree.fromstring(raw_slice[: close_i + len(b"</spectrum>")])
    except (etree.XMLSyntaxError, ValueError):
        return None

    # Pre-assign output indices so MS2 -> MS1 foreign keys resolve.
    ms1_pos_to_out_idx: dict[int, int] = {}
    next_idx = 0
    for pos in selected_positions:
        if pos in selected_ms1:
            ms1_pos_to_out_idx[pos] = next_idx
            next_idx += 1
        if pos in psms_by_pos:
            next_idx += len(psms_by_pos[pos])

    def _generator() -> Iterator[SpectrumRecord]:
        out_idx = 0
        with (
            path.open("rb") as fh_dec,
            _open_reader(
                path, "mzml", is_gz=False, use_index=False, decode_binary=True
            ) as reader,
        ):
            for pos in selected_positions:
                nid, start = entries[pos]
                end = entries[pos + 1][1] if pos + 1 < n_total else idx_end
                spec, mz_arr, int_arr = _decode_mzml_slice(
                    fh_dec, reader, start, end
                )
                snum = extract_scan_number_from_id(nid)

                if pos in selected_ms1:
                    yield _build_record(
                        spectrum_index=out_idx,
                        dataset_id=dataset_id,
                        run_id=run_id,
                        source_file=source_file,
                        usi_ms_run=usi_ms_run,
                        native_id=nid,
                        scan_number=snum,
                        ms_level=1,
                        spectrum=spec,
                        fmt="mzml",
                        mz_array=mz_arr,
                        intensity_array=int_arr,
                        precursor_spectrum_index=None,
                        precursor_native_id_override=None,
                        target_psm=None,
                    )
                    out_idx += 1

                if pos in psms_by_pos:
                    parent_pos = parent_map.get(pos)
                    parent_out_idx = (
                        ms1_pos_to_out_idx.get(parent_pos)
                        if parent_pos is not None
                        else None
                    )
                    parent_nid = (
                        entries[parent_pos][0]
                        if parent_pos is not None
                        else None
                    )
                    ms_lvl = _extract_ms_level(spec, "mzml")
                    for psm in psms_by_pos[pos]:
                        yield _build_record(
                            spectrum_index=out_idx,
                            dataset_id=dataset_id,
                            run_id=run_id,
                            source_file=source_file,
                            usi_ms_run=usi_ms_run,
                            native_id=nid,
                            scan_number=(
                                snum if snum is not None else psm.scan
                            ),
                            ms_level=ms_lvl,
                            spectrum=spec,
                            fmt="mzml",
                            mz_array=mz_arr,
                            intensity_array=int_arr,
                            precursor_spectrum_index=parent_out_idx,
                            precursor_native_id_override=parent_nid,
                            target_psm=psm,
                        )
                        out_idx += 1

    return _generator()


def _iter_single_pass_streaming(
    *,
    path: Path,
    fmt: str,
    is_gz: bool,
    run_id: str,
    dataset_id: str | None,
    source_file: str,
    usi_ms_run: str,
    target_psms: Sequence[TargetPSM],
    cfg: MS1SelectionConfig,
) -> Iterator[SpectrumRecord]:
    """Extract target MS2 + flanking MS1 in one streaming pass.

    Maintains a bounded rolling ``deque`` of undecoded MS1 scans
    covering the requested flanking window so binary arrays are decoded
    strictly for emitted spectra in O(window) memory and one file pass.
    """
    psms_by_scan: dict[int, list[TargetPSM]] = {}
    for psm in target_psms:
        psms_by_scan.setdefault(psm.scan, []).append(psm)

    matched_scans: set[int] = set()
    before_enabled = cfg.before_enabled
    after_enabled = cfg.after_enabled
    max_before = cfg.effective_flanking_before
    max_after = cfg.effective_flanking_after
    rt_before = cfg.effective_rt_before_sec
    rt_after = cfg.effective_rt_after_sec
    min_keep = max(max_before or 0, _MIN_MS1_LOOKBACK) if before_enabled else 0

    recent_ms1: deque[_BufferedMS1] = deque()
    active_after: list[_AfterWindow] = []
    seen_any_scan_token = False
    sample_ids: list[str] = []
    out_idx = 0

    def _emit_buffered_ms1(
        reader: Any,
        entry: _BufferedMS1,
    ) -> SpectrumRecord:
        nonlocal out_idx
        if entry.raw_spec is None:
            raise RuntimeError(
                f"Buffered MS1 {entry.native_id!r} was already emitted"
            )
        mz_arr, int_arr = _decode_arrays(
            reader, entry.raw_spec, fmt, decoded_already=False
        )
        rec = _build_record(
            spectrum_index=out_idx,
            dataset_id=dataset_id,
            run_id=run_id,
            source_file=source_file,
            usi_ms_run=usi_ms_run,
            native_id=entry.native_id,
            scan_number=entry.scan_number,
            ms_level=1,
            spectrum=entry.raw_spec,
            fmt=fmt,
            mz_array=mz_arr,
            intensity_array=int_arr,
            precursor_spectrum_index=None,
            precursor_native_id_override=None,
            target_psm=None,
        )
        entry.emitted_out_idx = out_idx
        entry.raw_spec = None
        out_idx += 1
        return rec

    def _prune_recent_ms1(current_rt: float | None) -> None:
        while len(recent_ms1) > min_keep:
            oldest = recent_ms1[0]
            if (
                rt_before is not None
                and current_rt is not None
                and oldest.rt_sec is not None
                and (current_rt - oldest.rt_sec) <= rt_before
            ):
                break
            recent_ms1.popleft()

    with _open_reader(
        path, fmt, is_gz=is_gz, use_index=False, decode_binary=False
    ) as reader:
        for file_pos, spec in enumerate(reader):
            raw_id = spec.get("id")
            if raw_id is None and fmt == "mzxml":
                raw_id = spec.get("num")
            native_id = str(raw_id) if raw_id is not None else str(file_pos)
            if len(sample_ids) < 3:
                sample_ids.append(native_id)

            scan_num = extract_scan_number_from_id(native_id)
            if scan_num is not None:
                seen_any_scan_token = True

            ms_level = _extract_ms_level(spec, fmt)

            if ms_level == 1:
                if not cfg.enabled:
                    continue
                rt_sec = _extract_rt_seconds(spec, fmt)
                wanted_after = False
                if active_after:
                    still_active: list[_AfterWindow] = []
                    for win in active_after:
                        if rt_after is not None:
                            if win.target_rt is None or rt_sec is None:
                                still_active.append(win)
                                continue
                            if abs(rt_sec - win.target_rt) <= rt_after:
                                wanted_after = True
                                if win.remaining_count is not None:
                                    win.remaining_count -= 1
                                    if win.remaining_count > 0:
                                        still_active.append(win)
                                else:
                                    still_active.append(win)
                            elif rt_sec <= win.target_rt:
                                still_active.append(win)
                            # rt_sec > target_rt + rt_after -> expired.
                        else:
                            wanted_after = True
                            if win.remaining_count is not None:
                                win.remaining_count -= 1
                                if win.remaining_count > 0:
                                    still_active.append(win)
                            else:
                                still_active.append(win)
                    active_after = still_active

                entry = _BufferedMS1(
                    file_pos=file_pos,
                    native_id=native_id,
                    scan_number=scan_num,
                    rt_sec=rt_sec,
                    raw_spec=spec,
                )
                if wanted_after:
                    yield _emit_buffered_ms1(reader, entry)
                if before_enabled:
                    recent_ms1.append(entry)
                    _prune_recent_ms1(rt_sec)

                if (
                    len(matched_scans) == len(psms_by_scan)
                    and not active_after
                ):
                    break
                continue

            # MS2+ scan: resolve candidate target scan key.
            candidate_scan = scan_num
            if (
                candidate_scan is None
                and fmt == "mzml"
                and not seen_any_scan_token
            ):
                idx_m = _INDEX_TOKEN_RE.search(native_id)
                candidate_scan = (
                    int(idx_m.group(1)) + 1 if idx_m else file_pos + 1
                )

            if (
                candidate_scan is None
                or candidate_scan not in psms_by_scan
                or candidate_scan in matched_scans
            ):
                continue

            # Target MS2 matched! Flush required preceding MS1s first.
            ms2_rt = _extract_rt_seconds(spec, fmt)
            parent_entry: _BufferedMS1 | None = None
            if before_enabled and recent_ms1:
                prec_ref = _extract_precursor_ref(spec, fmt)
                if prec_ref is not None:
                    for item in reversed(recent_ms1):
                        if item.native_id == prec_ref:
                            parent_entry = item
                            break
                if parent_entry is None:
                    parent_entry = recent_ms1[-1]

                to_emit: list[_BufferedMS1] = [parent_entry]
                seen_pos: set[int] = {parent_entry.file_pos}
                taken_before = 1
                for item in reversed(recent_ms1):
                    if max_before is not None and taken_before >= max_before:
                        break
                    if item.file_pos in seen_pos:
                        continue
                    if rt_before is not None:
                        if ms2_rt is None or item.rt_sec is None:
                            continue
                        if abs(ms2_rt - item.rt_sec) > rt_before:
                            if item.rt_sec < ms2_rt:
                                break
                            continue
                    to_emit.append(item)
                    seen_pos.add(item.file_pos)
                    taken_before += 1

                to_emit.sort(key=lambda e: e.file_pos)
                for item in to_emit:
                    if item.emitted_out_idx is None:
                        yield _emit_buffered_ms1(reader, item)

            mz_arr, int_arr = _decode_arrays(
                reader, spec, fmt, decoded_already=False
            )
            parent_out_idx = (
                parent_entry.emitted_out_idx
                if parent_entry is not None
                else None
            )
            parent_nid = (
                parent_entry.native_id if parent_entry is not None else None
            )
            for psm in psms_by_scan[candidate_scan]:
                yield _build_record(
                    spectrum_index=out_idx,
                    dataset_id=dataset_id,
                    run_id=run_id,
                    source_file=source_file,
                    usi_ms_run=usi_ms_run,
                    native_id=native_id,
                    scan_number=(
                        scan_num if scan_num is not None else psm.scan
                    ),
                    ms_level=ms_level,
                    spectrum=spec,
                    fmt=fmt,
                    mz_array=mz_arr,
                    intensity_array=int_arr,
                    precursor_spectrum_index=parent_out_idx,
                    precursor_native_id_override=parent_nid,
                    target_psm=psm,
                )
                out_idx += 1

            matched_scans.add(candidate_scan)
            if after_enabled and (rt_after is None or ms2_rt is not None):
                active_after.append(
                    _AfterWindow(remaining_count=max_after, target_rt=ms2_rt)
                )
            elif len(matched_scans) == len(psms_by_scan) and not active_after:
                break

    if len(matched_scans) != len(psms_by_scan):
        missing = sorted(set(psms_by_scan.keys()) - matched_scans)
        raise ScanLookupError(
            f"Could not resolve scan numbers {missing[:10]} "
            f"(sample native IDs: {sample_ids})"
        )


def iter_run_spectra(
    spectrum_file: str | Path,
    run_id: str,
    target_psms: Sequence[TargetPSM],
    ms1_config: MS1SelectionConfig | None = None,
    *,
    usi_ms_run: str | None = None,
) -> Iterator[SpectrumRecord]:
    """Stream target MS2 spectra and optional flanking MS1 spectra.

    Uses O(1) trailing ``<indexList>`` byte-slice decoding for indexed
    mzML files (when MS1 is disabled or targets are sparse), and a
    single-pass rolling-window streaming reader for gzipped, unindexed,
    mzXML, or dense-target runs. Peak memory is O(flanking window),
    never holding all decoded spectra of a run in RAM simultaneously.

    Parameters
    ----------
    spectrum_file : str or Path
        Local ``.mzML``, ``.mzXML``, or gzipped equivalent path.
    run_id : str
        Canonical run identifier (typically the MassIVE-KB remote path).
    target_psms : sequence of TargetPSM
        Annotated MS2 scans to extract from this run.
    ms1_config : MS1SelectionConfig, optional
        Flanking MS1 extraction configuration. Defaults to MS2-only.
    usi_ms_run : str, optional
        HUPO-PSI USI 1.0.0 ``msRun`` component (defaults to
        ``Path(run_id).name``, or ``[subFolder]filename`` when
        disambiguating duplicate basenames in the same dataset).

    Yields
    ------
    SpectrumRecord
        Extracted spectra in file acquisition order with local 0-based
        ``spectrum_index`` and resolved ``precursor_spectrum_index``
        foreign keys.
    """
    if not target_psms:
        return

    cfg = ms1_config or MS1SelectionConfig()
    path = Path(spectrum_file)
    fmt, is_gz = detect_spectrum_format(path)
    dataset_id = extract_dataset_id(run_id)
    source_file = Path(run_id).name
    ms_run_name = usi_ms_run or source_file

    # Fast O(1) indexed mzML byte-slice path (never calls get_by_id()).
    if fmt == "mzml" and not is_gz:
        idx_info = _read_mzml_spectrum_index(path)
        if idx_info is not None:
            entries, idx_end = idx_info
            n_entries = len(entries)
            unique_target_count = len({p.scan for p in target_psms})
            if not cfg.enabled:
                use_sparse_slice = unique_target_count <= max(
                    64, n_entries // 3
                )
            elif cfg.scans_active:
                est_probes = (
                    unique_target_count
                    * (cfg.flanking_before + cfg.flanking_after + 1)
                    * 10
                )
                use_sparse_slice = est_probes <= max(256, n_entries // 4)
            else:
                use_sparse_slice = unique_target_count <= max(
                    16, n_entries // 100
                )
            if use_sparse_slice:
                sliced = _iter_indexed_mzml_slices(
                    path=path,
                    entries=entries,
                    idx_end=idx_end,
                    run_id=run_id,
                    dataset_id=dataset_id,
                    source_file=source_file,
                    usi_ms_run=ms_run_name,
                    target_psms=target_psms,
                    cfg=cfg,
                )
                if sliced is not None:
                    yield from sliced
                    return

    # Single-pass streaming fallback (1 pass, O(window) memory).
    yield from _iter_single_pass_streaming(
        path=path,
        fmt=fmt,
        is_gz=is_gz,
        run_id=run_id,
        dataset_id=dataset_id,
        source_file=source_file,
        usi_ms_run=ms_run_name,
        target_psms=target_psms,
        cfg=cfg,
    )


def extract_run_spectra(
    spectrum_file: str | Path,
    run_id: str,
    target_psms: Sequence[TargetPSM],
    ms1_config: MS1SelectionConfig | None = None,
    *,
    usi_ms_run: str | None = None,
) -> list[SpectrumRecord]:
    """Materialize :func:`iter_run_spectra` into a list of records."""
    return list(
        iter_run_spectra(
            spectrum_file=spectrum_file,
            run_id=run_id,
            target_psms=target_psms,
            ms1_config=ms1_config,
            usi_ms_run=usi_ms_run,
        )
    )
