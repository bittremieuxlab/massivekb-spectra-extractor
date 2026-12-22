"""Streaming TSV grouping, dataset batching, and PSI USI naming."""

from __future__ import annotations

import csv
import hashlib
import posixpath
import re
import sys
from collections import OrderedDict
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol, TextIO

from massivekb_extractor.ftp import extract_dataset_id, normalize_remote_path
from massivekb_extractor.proforma import to_proforma


class _CsvWriter(Protocol):
    def writerow(self, row: Sequence[object]) -> object: ...
    def writerows(self, rows: Sequence[Sequence[object]]) -> object: ...


_SANITIZE_RE = re.compile(r"[^A-Za-z0-9._-]+")
_MAX_STEM_LEN = 80
_HASH_LEN = 12
_DEFAULT_WRITE_BUFFER_BYTES = 64 * 1024 * 1024
_CSV_FIELD_SIZE_LIMIT = 64 * 1024 * 1024


def _ensure_csv_field_size_limit() -> None:
    """Ensure csv.reader accepts wide proteomics TSV columns."""
    target = min(sys.maxsize, _CSV_FIELD_SIZE_LIMIT)
    if csv.field_size_limit() < target:
        csv.field_size_limit(target)


@dataclass(frozen=True)
class GroupManifestEntry:
    """Summary metadata for a single run in ``manifest.tsv``.

    Attributes
    ----------
    group_id : str
        Collision-proof per-run identifier.
    filename : str
        Canonical spectrum file path (normalized when requested).
    spectra_count : int
        Number of PSM rows assigned to this run.
    batch_id : str
        Batch TSV filename stem containing this run (equals
        ``group_id`` when ``runs_per_batch == 1``).
    dataset_id : str or None
        Repository accession parsed from ``filename`` (e.g.,
        ``MSV000080001``), or ``None``.
    usi_ms_run : str
        HUPO-PSI USI 1.0.0 ``msRun`` component (bare filename when
        unique within its dataset, or ``[subFolder]filename`` when
        duplicate basenames exist across folders in the same dataset).
    """

    group_id: str
    filename: str
    spectra_count: int
    batch_id: str = ""
    dataset_id: str | None = None
    usi_ms_run: str = ""

    def __post_init__(self) -> None:
        if not self.batch_id:
            object.__setattr__(self, "batch_id", self.group_id)
        if not self.usi_ms_run:
            object.__setattr__(
                self, "usi_ms_run", posixpath.basename(self.filename)
            )


def make_group_id(group_value: str) -> str:
    """Create a collision-proof, filesystem-safe group identifier.

    Parameters
    ----------
    group_value : str
        Raw grouping key (typically the MassIVE-KB spectrum file path).

    Returns
    -------
    str
        Safe identifier combining a truncated sanitized stem with a
        12-hex-char SHA-256 digest of the raw key.
    """
    digest = hashlib.sha256(group_value.encode("utf-8")).hexdigest()[
        :_HASH_LEN
    ]
    sanitized = _SANITIZE_RE.sub("_", group_value).strip("._")
    if not sanitized:
        sanitized = "run"
    if len(sanitized) > _MAX_STEM_LEN:
        sanitized = sanitized[-_MAX_STEM_LEN:].lstrip("._") or "run"
    return f"group_{sanitized}_{digest}"


def _make_batch_id(
    dataset_label: str,
    chunk_idx: int,
    run_paths: Sequence[str],
) -> str:
    """Build a deterministic, collision-proof dataset batch ID."""
    sanitized = _SANITIZE_RE.sub("_", dataset_label).strip("._") or "local"
    if len(sanitized) > 40:
        sanitized = sanitized[:40].rstrip("._") or "local"
    digest = hashlib.sha256("\n".join(run_paths).encode("utf-8")).hexdigest()[
        :_HASH_LEN
    ]
    return f"batch_{sanitized}_{chunk_idx:04d}_{digest}"


def _dataset_relative_subfolder(
    run_path: str,
    dataset_id: str | None,
) -> str:
    """Return dataset-relative subfolder for USI ``[subFolder]``."""
    clean = run_path.strip().lstrip("/")
    parent = posixpath.dirname(clean)
    if not parent:
        return ""
    if dataset_id:
        prefix = f"{dataset_id}/"
        if parent == dataset_id:
            return ""
        if parent.startswith(prefix):
            return parent[len(prefix) :]
        marker = f"/{dataset_id}/"
        idx = parent.find(marker)
        if idx != -1:
            return parent[idx + len(marker) :]
    return parent


def compute_usi_ms_runs(run_paths: Sequence[str]) -> dict[str, str]:
    """Assign HUPO-PSI USI 1.0.0 ``msRun`` strings to a set of runs.

    Per HUPO-PSI USI 1.0.0 Section 3.6.1:
    - When all run basenames within a dataset are unique, no path or
      subfolder is included (``filename.mzML``).
    - If and only if two or more distinct runs in the same dataset share
      the same basename in different subdirectories, each colliding run
      is prefixed with ``[subFolder]`` (nested folders separated by
      ``/`` inside a single pair of square brackets).

    Parameters
    ----------
    run_paths : sequence of str
        Canonical run paths across all datasets.

    Returns
    -------
    dict of str to str
        Mapping ``run_path -> usi_ms_run``.
    """
    unique_paths = sorted(set(run_paths))
    by_ds_base: dict[tuple[str | None, str], list[str]] = {}
    for path in unique_paths:
        ds_id = extract_dataset_id(path)
        base = posixpath.basename(path)
        by_ds_base.setdefault((ds_id, base), []).append(path)

    result: dict[str, str] = {}
    for (ds_id, base), paths in by_ds_base.items():
        if len(paths) == 1:
            result[paths[0]] = base
            continue
        for path in paths:
            subfolder = _dataset_relative_subfolder(path, ds_id)
            result[path] = f"[{subfolder}]{base}" if subfolder else base
    return result


def load_failed_run_filter(
    failed_csv_path: str | Path,
    *,
    apply_massive_quirks: bool = True,
) -> set[str]:
    """Load normalized failed paths from ``failed_processes.csv``."""
    failed: set[str] = set()
    with Path(failed_csv_path).open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            raw = (row.get("mzml_file") or row.get("filename") or "").strip()
            if raw:
                failed.add(
                    normalize_remote_path(
                        raw, apply_massive_quirks=apply_massive_quirks
                    )
                )
    return failed


def group_tsv(
    tsv_file_path: str | Path,
    group_column: str,
    groups_dir: str | Path,
    manifest_path: str | Path | None = None,
    max_open_files: int = 128,
    *,
    runs_per_batch: int = 1,
    normalize_paths: bool = False,
    apply_massive_quirks: bool = True,
    project_columns: bool = False,
    scan_column: str = "scan",
    annotation_column: str | None = "annotation",
    charge_column: str | None = "charge",
    convert_proforma: bool = False,
    retry_failed_csv: str | Path | None = None,
    write_buffer_bytes: int = _DEFAULT_WRITE_BUFFER_BYTES,
) -> list[GroupManifestEntry]:
    """Stream-split a MassIVE-KB TSV into per-run or dataset-batch TSVs.

    Uses two constant-memory passes with buffered block writes so
    arbitrarily many runs can be partitioned without exhausting file
    descriptors or thrashing handles on unsorted TSVs.

    Parameters
    ----------
    tsv_file_path : str or Path
        Input tab-separated metadata file.
    group_column : str
        Column name used to partition rows (typically ``filename``).
    groups_dir : str or Path
        Output directory for ``<batch_id>.tsv`` files.
    manifest_path : str or Path, optional
        If provided, write a deterministically sorted TSV manifest with
        columns ``group_id``, ``batch_id``, ``dataset_id``,
        ``filename``, ``usi_ms_run``, and ``spectra_count``.
    max_open_files : int, default=128
        Maximum number of simultaneously open output file handles.
    runs_per_batch : int, default=1
        Maximum number of distinct runs from the same dataset packed
        into each output TSV (e.g., 10-15 for HPC cluster workflows).
    normalize_paths : bool, default=False
        If True, normalize ``group_column`` via
        :func:`normalize_remote_path` before grouping so path aliases
        deduplicate into a single run.
    project_columns : bool, default=False
        If True and standard PSM columns (``filename``, ``scan``,
        ``annotation``, ``charge``) exist, emit only those columns plus
        ``usi_ms_run`` to shrink intermediate TSVs.
    convert_proforma : bool, default=False
        If True and ``annotation_column`` is present in the output,
        normalize non-blank peptide annotations to HUPO-PSI ProForma
        2.0 with per-call memoization.
    retry_failed_csv : str or Path, optional
        If provided, include only rows whose normalized path appears in
        the ``filename`` (or legacy ``mzml_file``) column of this
        ``failed_processes.csv``.
    write_buffer_bytes : int, default=67108864
        Global in-memory write buffer cap (bytes) across open batches
        before flushing the largest dirty buffers.

    Returns
    -------
    list of GroupManifestEntry
        Manifest entries sorted deterministically by ``group_id``.

    Raises
    ------
    ValueError
        If ``max_open_files < 1``, ``runs_per_batch < 1``, the TSV has
        no header, or ``group_column`` is absent from the header.
    """
    if max_open_files < 1:
        raise ValueError(f"max_open_files must be >= 1, got {max_open_files}")
    if runs_per_batch < 1:
        raise ValueError(f"runs_per_batch must be >= 1, got {runs_per_batch}")

    _ensure_csv_field_size_limit()
    src_path = Path(tsv_file_path)
    out_dir = Path(groups_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    failed_filter = (
        load_failed_run_filter(
            retry_failed_csv, apply_massive_quirks=apply_massive_quirks
        )
        if retry_failed_csv is not None
        else None
    )

    # Memoize path normalization across millions of PSM rows.
    norm_cache: dict[str, str] = {}

    def _norm(raw: str) -> str:
        cached = norm_cache.get(raw)
        if cached is None:
            cached = normalize_remote_path(
                raw, apply_massive_quirks=apply_massive_quirks
            )
            norm_cache[raw] = cached
        return cached

    # Pass 1: discover all runs (for USI naming) & filtered counts.
    all_keys: set[str] = set()
    counts: dict[str, int] = {}
    with src_path.open("r", encoding="utf-8", newline="") as in_handle:
        reader = csv.reader(in_handle, delimiter="\t")
        header = next(reader, None)
        if not header:
            raise ValueError(f"TSV file has no header: {src_path}")
        if group_column not in header:
            raise ValueError(
                f"Column '{group_column}' not found in {src_path}; "
                f"available columns: {header}"
            )
        col_idx = header.index(group_column)

        for row in reader:
            if not row or col_idx >= len(row):
                continue
            raw_key = row[col_idx].strip()
            if not raw_key:
                continue
            key = _norm(raw_key) if normalize_paths else raw_key
            all_keys.add(key)
            if failed_filter is not None:
                norm_key = key if normalize_paths else _norm(key)
                if norm_key not in failed_filter:
                    continue
            counts[key] = counts.get(key, 0) + 1

    # Assign collision-proof run IDs, USI msRun names, and batches.
    # Compute USI naming across ALL runs so --retry_failed matches
    # the initial run's [subFolder] names identically.
    sorted_keys = sorted(counts.keys())
    usi_map = compute_usi_ms_runs(sorted(all_keys))
    group_ids = {k: make_group_id(k) for k in sorted_keys}

    by_dataset: dict[str, list[str]] = {}
    for key in sorted_keys:
        ds = extract_dataset_id(key) or "local"
        by_dataset.setdefault(ds, []).append(key)

    key_to_batch: dict[str, str] = {}
    if runs_per_batch == 1:
        for key in sorted_keys:
            key_to_batch[key] = group_ids[key]
    else:
        for ds in sorted(by_dataset.keys()):
            ds_runs = by_dataset[ds]
            for chunk_idx, start in enumerate(
                range(0, len(ds_runs), runs_per_batch), start=1
            ):
                chunk = ds_runs[start : start + runs_per_batch]
                bid = _make_batch_id(ds, chunk_idx, chunk)
                for run_key in chunk:
                    key_to_batch[run_key] = bid

    # Determine projected output columns (preserving custom names).
    if project_columns and scan_column not in header:
        raise ValueError(
            f"Scan column '{scan_column}' not found in {src_path}; "
            f"available columns: {header}"
        )
    can_project = project_columns
    if can_project:
        desired: list[str] = [group_column, scan_column]
        for opt_col in (annotation_column, charge_column):
            if opt_col and opt_col in header and opt_col not in desired:
                desired.append(opt_col)
        out_cols = list(dict.fromkeys(desired))
        out_col_indices = [header.index(c) for c in out_cols]
        out_header = [*out_cols, "usi_ms_run"]
        include_usi_col = True
    else:
        out_col_indices = list(range(len(header)))
        out_header = list(header)
        include_usi_col = False

    # Pass 2: stream rows into buffered batch writers.
    initialized_batches: set[str] = set()
    open_handles: OrderedDict[str, tuple[TextIO, _CsvWriter]] = OrderedDict()
    buffers: dict[str, list[list[str]]] = {}
    buffer_sizes: dict[str, int] = {}
    total_buffered_bytes = 0

    def _get_writer(batch_id: str) -> _CsvWriter:
        if batch_id in open_handles:
            open_handles.move_to_end(batch_id)
            return open_handles[batch_id][1]
        if len(open_handles) >= max_open_files:
            _, (old_handle, _) = open_handles.popitem(last=False)
            old_handle.close()
        target = out_dir / f"{batch_id}.tsv"
        is_new = batch_id not in initialized_batches
        mode = "w" if is_new else "a"
        handle = target.open(mode, encoding="utf-8", newline="")
        writer = csv.writer(handle, delimiter="\t", lineterminator="\n")
        if is_new:
            writer.writerow(out_header)
            initialized_batches.add(batch_id)
        open_handles[batch_id] = (handle, writer)
        return writer

    def _flush_batch(batch_id: str) -> None:
        nonlocal total_buffered_bytes
        rows_to_write = buffers.pop(batch_id, None)
        size_freed = buffer_sizes.pop(batch_id, 0)
        total_buffered_bytes -= size_freed
        if not rows_to_write:
            return
        writer = _get_writer(batch_id)
        writer.writerows(rows_to_write)

    try:
        if counts:
            with src_path.open("r", encoding="utf-8", newline="") as in_handle:
                reader = csv.reader(in_handle, delimiter="\t")
                next(reader, None)  # skip header
                fname_out_pos = (
                    out_header.index(group_column)
                    if group_column in out_header
                    else -1
                )
                ann_out_pos = (
                    out_header.index(annotation_column)
                    if convert_proforma
                    and annotation_column
                    and annotation_column in out_header
                    else -1
                )
                proforma_cache: dict[str, str] = {}

                for row in reader:
                    if not row or col_idx >= len(row):
                        continue
                    raw_key = row[col_idx].strip()
                    if not raw_key:
                        continue
                    key = _norm(raw_key) if normalize_paths else raw_key
                    batch_id = key_to_batch.get(key)
                    if batch_id is None:
                        continue

                    if can_project:
                        out_row = [
                            row[i] if i < len(row) else ""
                            for i in out_col_indices
                        ]
                        if normalize_paths and fname_out_pos >= 0:
                            out_row[fname_out_pos] = key
                        if include_usi_col:
                            out_row.append(usi_map[key])
                    else:
                        out_row = list(row)
                        if normalize_paths:
                            out_row[col_idx] = key

                    if 0 <= ann_out_pos < len(out_row):
                        raw_ann = out_row[ann_out_pos]
                        if raw_ann and raw_ann.strip():
                            cached_ann = proforma_cache.get(raw_ann)
                            if cached_ann is None:
                                cached_ann = to_proforma(raw_ann)
                                proforma_cache[raw_ann] = cached_ann
                            out_row[ann_out_pos] = cached_ann

                    row_bytes = sum(map(len, out_row)) + 64 * len(out_row) + 64
                    buffers.setdefault(batch_id, []).append(out_row)
                    buffer_sizes[batch_id] = (
                        buffer_sizes.get(batch_id, 0) + row_bytes
                    )
                    total_buffered_bytes += row_bytes

                    if total_buffered_bytes >= write_buffer_bytes:
                        # Drain largest buffers to a 50% low-water mark
                        # to avoid handle thrashing at high fan-out.
                        low_water = write_buffer_bytes // 2
                        for bid, _ in sorted(
                            buffer_sizes.items(),
                            key=lambda kv: kv[1],
                            reverse=True,
                        ):
                            _flush_batch(bid)
                            if total_buffered_bytes <= low_water:
                                break

            for batch_id in list(buffers.keys()):
                _flush_batch(batch_id)
    finally:
        for handle, _ in open_handles.values():
            handle.close()

    entries = sorted(
        (
            GroupManifestEntry(
                group_id=group_ids[filename],
                filename=filename,
                spectra_count=counts[filename],
                batch_id=key_to_batch[filename],
                dataset_id=extract_dataset_id(filename),
                usi_ms_run=usi_map[filename],
            )
            for filename in sorted_keys
        ),
        key=lambda e: e.group_id,
    )

    if manifest_path is not None:
        m_path = Path(manifest_path)
        m_path.parent.mkdir(parents=True, exist_ok=True)
        with m_path.open("w", encoding="utf-8", newline="") as m_handle:
            writer = csv.writer(m_handle, delimiter="\t", lineterminator="\n")
            writer.writerow(
                [
                    "group_id",
                    "batch_id",
                    "dataset_id",
                    "filename",
                    "usi_ms_run",
                    "spectra_count",
                ]
            )
            for entry in entries:
                writer.writerow(
                    [
                        entry.group_id,
                        entry.batch_id,
                        entry.dataset_id or "",
                        entry.filename,
                        entry.usi_ms_run,
                        entry.spectra_count,
                    ]
                )

    return entries
