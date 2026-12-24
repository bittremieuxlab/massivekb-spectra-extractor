"""Streaming multi-task MassIVE-KB metadata TSV combination."""

from __future__ import annotations

import csv
import json
import math
import sys
import uuid
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.csv as pacsv

from massivekb_extractor.ftp import normalize_remote_path
from massivekb_extractor.proforma import parse_charge_value, to_proforma

_ARROW_BLOCK_SIZE: int = 16 * 1024 * 1024
_CSV_BATCH_ROWS: int = 65_536
_CSV_FIELD_SIZE_LIMIT: int = 64 * 1024 * 1024
_DEFAULT_COMPACT_THRESHOLD: int = 4_000_000
_CONFLICT_SENTINEL: int = -1
_U32_LIMIT: int = 1 << 32
_WIDE_KEY_DTYPE = np.dtype([("run", np.int64), ("scan", np.int64)])


@dataclass(frozen=True)
class SourceMetadataStats:
    """Row count contributed by one input metadata TSV.

    Attributes
    ----------
    label : str
        Human-readable source identifier (task ID or filename label).
    input_rows : int
        Number of valid PSM rows read from this source TSV.
    """

    label: str
    input_rows: int


@dataclass(frozen=True)
class CombineMetadataReport:
    """Accounting summary for combining multiple metadata TSVs.

    Attributes
    ----------
    sources : tuple of SourceMetadataStats
        Per-source input row counts in input order.
    total_input_rows : int
        Total valid PSM rows across all input TSVs.
    unique_scans : int
        Distinct ``(normalized_filename, scan)`` spectra observed.
    retained_rows : int
        Rows emitted to the combined TSV.
    retention_pct : float
        Percentage of ``total_input_rows`` retained (``0.0`` if empty).
    exact_duplicate_rows_dropped : int
        Redundant rows removed for agreeing ``(filename, scan)`` pairs.
    conflicting_scans_dropped : int
        Distinct ``(filename, scan)`` spectra dropped due to disagreeing
        ``(proforma_annotation, charge)`` identifications.
    conflicting_rows_dropped : int
        Total input rows removed across all conflicting scans.
    output_columns : tuple of str
        Ordered column header emitted in the combined TSV.
    """

    sources: tuple[SourceMetadataStats, ...]
    total_input_rows: int
    unique_scans: int
    retained_rows: int
    retention_pct: float
    exact_duplicate_rows_dropped: int
    conflicting_scans_dropped: int
    conflicting_rows_dropped: int
    output_columns: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        """Serialize report into a JSON-compatible dictionary."""
        return {
            "sources": [
                {"label": s.label, "input_rows": s.input_rows}
                for s in self.sources
            ],
            "total_input_rows": self.total_input_rows,
            "unique_scans": self.unique_scans,
            "retained_rows": self.retained_rows,
            "retention_pct": self.retention_pct,
            "exact_duplicate_rows_dropped": (
                self.exact_duplicate_rows_dropped
            ),
            "conflicting_scans_dropped": self.conflicting_scans_dropped,
            "conflicting_rows_dropped": self.conflicting_rows_dropped,
            "output_columns": list(self.output_columns),
        }


def _ensure_csv_field_size_limit() -> None:
    """Ensure ``csv.reader`` accepts wide proteomics TSV columns."""
    target = min(sys.maxsize, _CSV_FIELD_SIZE_LIMIT)
    if csv.field_size_limit() < target:
        csv.field_size_limit(target)


def _read_tsv_header(src_path: Path) -> list[str]:
    """Read and validate the header line of a TSV file."""
    _ensure_csv_field_size_limit()
    with src_path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.reader(handle, delimiter="\t")
        header = next(reader, None)
    if not header:
        raise ValueError(f"TSV file has no header: {src_path}")
    return header


_INT64_MIN: int = -(1 << 63)
_INT64_MAX: int = (1 << 63) - 1


def _parse_scan_int(raw: str, src_path: Path) -> int:
    """Parse one scan cell into an exact int64 or raise ValueError."""
    text = raw.strip()
    if not text:
        raise ValueError(f"Invalid empty scan value in {src_path}")
    if not text.isascii():
        raise ValueError(f"Invalid scan value {raw!r} in {src_path}")
    val: int
    if text.isdigit() or (
        len(text) > 1 and text[0] in "+-" and text[1:].isdigit()
    ):
        val = int(text)
    else:
        try:
            num = float(text)
        except ValueError as exc:
            raise ValueError(
                f"Invalid scan value {raw!r} in {src_path}"
            ) from exc
        if not math.isfinite(num) or not num.is_integer():
            raise ValueError(f"Invalid scan value {raw!r} in {src_path}")
        try:
            val = int(num)
        except (OverflowError, ValueError) as exc:
            raise ValueError(
                f"Invalid scan value {raw!r} in {src_path}"
            ) from exc
    if val < _INT64_MIN or val > _INT64_MAX:
        raise ValueError(f"Invalid scan value {raw!r} in {src_path}")
    return val


def _iter_tsv_column_batches(
    src_path: Path,
    cols: Sequence[str],
    *,
    force_csv: bool = False,
) -> Iterator[tuple[pa.Array | list[str], ...]]:
    """Stream selected TSV columns via PyArrow or chunked csv.reader."""
    if not force_csv:
        unique_cols = list(dict.fromkeys(cols))
        col_positions = [unique_cols.index(c) for c in cols]
        read_opts = pacsv.ReadOptions(block_size=_ARROW_BLOCK_SIZE)
        parse_opts = pacsv.ParseOptions(delimiter="\t")
        convert_opts = pacsv.ConvertOptions(
            include_columns=unique_cols,
            column_types={c: pa.large_string() for c in unique_cols},
            strings_can_be_null=False,
            quoted_strings_can_be_null=False,
            null_values=[],
        )
        with pacsv.open_csv(
            src_path,
            read_options=read_opts,
            parse_options=parse_opts,
            convert_options=convert_opts,
        ) as reader:
            while True:
                try:
                    batch = reader.read_next_batch()
                except StopIteration:
                    break
                if batch.num_rows > 0:
                    yield tuple(batch.column(i) for i in col_positions)
        return

    _ensure_csv_field_size_limit()
    with src_path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.reader(handle, delimiter="\t")
        header = next(reader, None)
        if not header:
            raise ValueError(f"TSV file has no header: {src_path}")
        col_indices = [header.index(c) for c in cols]
        n_cols = len(col_indices)
        buffers: list[list[str]] = [[] for _ in range(n_cols)]
        row_count = 0
        for row in reader:
            if not row:
                continue
            row_len = len(row)
            for out_i, col_i in enumerate(col_indices):
                buffers[out_i].append(row[col_i] if col_i < row_len else "")
            row_count += 1
            if row_count >= _CSV_BATCH_ROWS:
                yield tuple(buffers)
                buffers = [[] for _ in range(n_cols)]
                row_count = 0
        if row_count > 0:
            yield tuple(buffers)


def _encode_batch_column(
    col: pa.Array | list[str],
) -> tuple[list[str], np.ndarray]:
    """Dictionary-encode one Arrow array or Python string batch."""
    if isinstance(col, pa.Array):
        dict_arr = col.dictionary_encode()
        if dict_arr.null_count:
            raise pa.ArrowInvalid("Unexpected null value in TSV column.")
        vals = dict_arr.dictionary.to_pylist()
        indices = dict_arr.indices.to_numpy(zero_copy_only=False)
        return vals, indices

    seen: dict[str, int] = {}
    vals_list: list[str] = []
    idx_list: list[int] = []
    for item in col:
        code = seen.get(item)
        if code is None:
            code = len(vals_list)
            seen[item] = code
            vals_list.append(item)
        idx_list.append(code)
    return vals_list, np.asarray(idx_list, dtype=np.int32)


def _upgrade_keys_to_wide(keys: np.ndarray) -> np.ndarray:
    """Convert packed ``uint64`` keys to structured ``(run, scan)``."""
    if keys.dtype == _WIDE_KEY_DTYPE:
        return keys
    out = np.empty(keys.size, dtype=_WIDE_KEY_DTYPE)
    if keys.size > 0:
        out["run"] = (keys >> np.uint64(32)).astype(np.int64)
        out["scan"] = (keys & np.uint64(0xFFFFFFFF)).astype(np.int64)
    return out


def _build_batch_keys(
    run_ids: np.ndarray,
    scans: np.ndarray,
    *,
    use_wide: bool,
) -> tuple[np.ndarray, bool]:
    """Pack ``(run_id, scan)`` into ``uint64`` or wide 64-bit keys."""
    if not use_wide and run_ids.size > 0:
        max_run = int(run_ids.max())
        min_scan = int(scans.min())
        max_scan = int(scans.max())
        if max_run >= _U32_LIMIT or min_scan < 0 or max_scan >= _U32_LIMIT:
            use_wide = True

    if use_wide:
        wide = np.empty(run_ids.size, dtype=_WIDE_KEY_DTYPE)
        if run_ids.size > 0:
            wide["run"] = run_ids.astype(np.int64, copy=False)
            wide["scan"] = scans.astype(np.int64, copy=False)
        return wide, True

    packed = (run_ids.astype(np.uint64) << np.uint64(32)) | scans.astype(
        np.uint64
    )
    return packed, False


def _compact_key_states(
    buf_keys: list[np.ndarray],
    buf_states: list[np.ndarray],
    buf_counts: list[np.ndarray],
    *,
    use_wide: bool,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Merge buffered ``(key, state, count)`` arrays, marking conflicts."""
    if not buf_keys:
        empty_dtype = _WIDE_KEY_DTYPE if use_wide else np.uint64
        return (
            np.zeros(0, dtype=empty_dtype),
            np.zeros(0, dtype=np.int32),
            np.zeros(0, dtype=np.int64),
        )

    if use_wide:
        norm_keys = [_upgrade_keys_to_wide(k) for k in buf_keys]
    else:
        norm_keys = buf_keys
    keys = norm_keys[0] if len(norm_keys) == 1 else np.concatenate(norm_keys)
    states = (
        buf_states[0] if len(buf_states) == 1 else np.concatenate(buf_states)
    )
    counts = (
        buf_counts[0] if len(buf_counts) == 1 else np.concatenate(buf_counts)
    )
    if keys.size == 0:
        return keys, states, counts

    order = np.argsort(keys)
    keys_s = keys[order]
    states_s = states[order]
    counts_s = counts[order]
    if keys_s.size == 1:
        return keys_s, states_s, counts_s

    starts = np.empty(keys_s.size, dtype=bool)
    starts[0] = True
    starts[1:] = keys_s[1:] != keys_s[:-1]
    start_idx = np.flatnonzero(starts)
    if start_idx.size == keys_s.size:
        return keys_s, states_s, counts_s

    uniq_keys = keys_s[start_idx]
    min_states = np.minimum.reduceat(states_s, start_idx)
    max_states = np.maximum.reduceat(states_s, start_idx)
    is_conflict = (min_states < 0) | (min_states != max_states)
    merged_states = np.where(
        is_conflict, np.int32(_CONFLICT_SENTINEL), min_states
    ).astype(np.int32, copy=False)
    merged_counts = np.add.reduceat(counts_s, start_idx)
    return uniq_keys, merged_states, merged_counts


def _lookup_sorted(
    sorted_keys: np.ndarray,
    query_keys: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Vectorized membership lookup against a sorted key array."""
    n = query_keys.size
    if n == 0 or sorted_keys.size == 0:
        return np.zeros(n, dtype=np.int64), np.zeros(n, dtype=bool)
    pos = np.searchsorted(sorted_keys, query_keys)
    in_bounds = pos < sorted_keys.size
    safe_pos = np.where(in_bounds, pos, 0)
    matched = in_bounds & (sorted_keys[safe_pos] == query_keys)
    return safe_pos, matched


def _normalize_group_memo(
    raw: str,
    norm_cache: dict[str, str],
    *,
    normalize_paths: bool,
    apply_massive_quirks: bool,
) -> str:
    """Return memoized normalized run path (or ``""`` if blank)."""
    cached = norm_cache.get(raw)
    if cached is not None:
        return cached
    stripped = raw.strip()
    if not stripped:
        norm = ""
    elif normalize_paths:
        norm = normalize_remote_path(
            stripped, apply_massive_quirks=apply_massive_quirks
        )
    else:
        norm = stripped
    norm_cache[raw] = norm
    return norm


def _proforma_memo(raw: str, proforma_cache: dict[str, str]) -> str:
    """Return memoized ProForma 2.0 string for an annotation cell."""
    cached = proforma_cache.get(raw)
    if cached is None:
        stripped = raw.strip()
        cached = to_proforma(stripped) if stripped else ""
        proforma_cache[raw] = cached
    return cached


def _charge_memo(raw: str, charge_cache: dict[str, int | None]) -> int | None:
    """Return memoized parsed integer charge (or ``None``)."""
    if raw in charge_cache:
        return charge_cache[raw]
    parsed = parse_charge_value(raw)
    charge_cache[raw] = parsed
    return parsed


def _scan_one_file_pass1(
    src_path: Path,
    header: list[str],
    *,
    group_column: str,
    scan_column: str,
    annotation_column: str | None,
    charge_column: str | None,
    normalize_paths: bool,
    apply_massive_quirks: bool,
    force_csv: bool,
    compact_threshold: int,
    use_wide: bool,
    run_to_id: dict[str, int],
    ident_to_id: dict[tuple[str, int | None], int],
    norm_cache: dict[str, str],
    proforma_cache: dict[str, str],
    charge_cache: dict[str, int | None],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, int, bool]:
    """Stream one TSV and return compacted ``(keys, states, counts)``."""
    has_ann = bool(annotation_column and annotation_column in header)
    has_chg = bool(charge_column and charge_column in header)
    req_cols: list[str] = [group_column, scan_column]
    ann_pos = -1
    chg_pos = -1
    if has_ann and annotation_column is not None:
        ann_pos = len(req_cols)
        req_cols.append(annotation_column)
    if has_chg and charge_column is not None:
        chg_pos = len(req_cols)
        req_cols.append(charge_column)

    buf_keys: list[np.ndarray] = []
    buf_states: list[np.ndarray] = []
    buf_counts: list[np.ndarray] = []
    buffered_rows = 0
    next_compact = compact_threshold
    file_rows = 0

    for batch_cols in _iter_tsv_column_batches(
        src_path, req_cols, force_csv=force_csv
    ):
        g_vals, g_idx = _encode_batch_column(batch_cols[0])
        s_vals, s_idx = _encode_batch_column(batch_cols[1])

        g_run_ids = np.empty(len(g_vals), dtype=np.int64)
        for i, raw_g in enumerate(g_vals):
            norm_g = _normalize_group_memo(
                raw_g,
                norm_cache,
                normalize_paths=normalize_paths,
                apply_massive_quirks=apply_massive_quirks,
            )
            if not norm_g:
                g_run_ids[i] = -1
            else:
                rid = run_to_id.get(norm_g)
                if rid is None:
                    rid = len(run_to_id)
                    run_to_id[norm_g] = rid
                g_run_ids[i] = rid

        row_runs = g_run_ids[g_idx]
        valid_idx = np.flatnonzero(row_runs >= 0)
        if valid_idx.size == 0:
            continue

        valid_runs = row_runs[valid_idx]
        valid_s_idx = s_idx[valid_idx]
        # Parse only scan dictionary values referenced by non-blank rows.
        used_s_codes = np.unique(valid_s_idx)
        s_parsed = np.zeros(len(s_vals), dtype=np.int64)
        for sc in used_s_codes.tolist():
            s_parsed[sc] = _parse_scan_int(s_vals[sc], src_path)
        valid_scans = s_parsed[valid_s_idx]

        if ann_pos >= 0:
            a_vals, a_idx = _encode_batch_column(batch_cols[ann_pos])
            a_norm = [_proforma_memo(v, proforma_cache) for v in a_vals]
            row_a_idx = a_idx[valid_idx]
        else:
            a_norm = [""]
            row_a_idx = np.zeros(valid_idx.size, dtype=np.int32)

        if chg_pos >= 0:
            c_vals, c_idx = _encode_batch_column(batch_cols[chg_pos])
            c_parsed = [_charge_memo(v, charge_cache) for v in c_vals]
            row_c_idx = c_idx[valid_idx]
        else:
            c_parsed = [None]
            row_c_idx = np.zeros(valid_idx.size, dtype=np.int32)

        pair_keys = (row_a_idx.astype(np.uint64) << np.uint64(32)) | (
            row_c_idx.astype(np.uint64)
        )
        uniq_pairs, inv_pairs = np.unique(pair_keys, return_inverse=True)
        pair_ident_ids = np.empty(uniq_pairs.size, dtype=np.int32)
        for idx_p, pk in enumerate(uniq_pairs.tolist()):
            ident_key = (a_norm[pk >> 32], c_parsed[pk & 0xFFFFFFFF])
            iid = ident_to_id.get(ident_key)
            if iid is None:
                iid = len(ident_to_id)
                ident_to_id[ident_key] = iid
            pair_ident_ids[idx_p] = iid
        row_idents = pair_ident_ids[inv_pairs]

        batch_keys, now_wide = _build_batch_keys(
            valid_runs, valid_scans, use_wide=use_wide
        )
        if now_wide and not use_wide:
            use_wide = True
            buf_keys = [_upgrade_keys_to_wide(k) for k in buf_keys]

        n_valid = int(valid_idx.size)
        file_rows += n_valid
        buf_keys.append(batch_keys)
        buf_states.append(row_idents)
        buf_counts.append(np.ones(n_valid, dtype=np.int64))
        buffered_rows += n_valid

        if len(buf_keys) > 1 and buffered_rows >= next_compact:
            ck, cs, cc = _compact_key_states(
                buf_keys, buf_states, buf_counts, use_wide=use_wide
            )
            buf_keys = [ck]
            buf_states = [cs]
            buf_counts = [cc]
            buffered_rows = int(ck.size)
            next_compact = max(compact_threshold, 2 * buffered_rows)

    fk, fs, fc = _compact_key_states(
        buf_keys, buf_states, buf_counts, use_wide=use_wide
    )
    return fk, fs, fc, file_rows, use_wide


def combine_metadata_tsvs(
    tsv_paths: Sequence[str | Path],
    output_tsv_path: str | Path,
    *,
    source_labels: Sequence[str] | None = None,
    group_column: str = "filename",
    scan_column: str = "scan",
    annotation_column: str | None = "annotation",
    charge_column: str | None = "charge",
    normalize_paths: bool = True,
    apply_massive_quirks: bool = True,
    stats_json_path: str | Path | None = None,
    compact_threshold: int = _DEFAULT_COMPACT_THRESHOLD,
) -> CombineMetadataReport:
    """Combine multiple MassIVE-KB metadata TSVs, dropping conflicts.

    Aligns active PSM columns across input TSVs, normalizes run paths,
    peptide annotations (HUPO-PSI ProForma 2.0), and precursor charges,
    deduplicates exact ``(normalized_filename, scan, proforma, charge)``
    matches, and drops all rows for any ``(normalized_filename, scan)``
    where two or more distinct ``(proforma, charge)`` identities appear.

    Parameters
    ----------
    tsv_paths : sequence of str or Path
        One or more input metadata TSV paths to combine.
    output_tsv_path : str or Path
        Destination path for the combined, deduplicated TSV.
    source_labels : sequence of str, optional
        Optional display labels matching ``tsv_paths`` (defaults to each
        file's stem).
    group_column : str, default="filename"
        TSV column containing LC-MS spectrum file paths.
    scan_column : str, default="scan"
        TSV column containing integer target MS2 scan numbers.
    annotation_column : str or None, default="annotation"
        Optional TSV column with peptide annotations (``None`` or ``""``
        disables).
    charge_column : str or None, default="charge"
        Optional TSV column with precursor charge values (``None`` or
        ``""`` disables).
    normalize_paths : bool, default=True
        If ``True``, normalize ``group_column`` via
        :func:`normalize_remote_path` before matching and emission.
    apply_massive_quirks : bool, default=True
        If ``True``, apply MassIVE-KB dataset path rewrites during
        normalization.
    stats_json_path : str or Path or None, default=None
        Optional destination path for ``combine_metadata_stats.json``.
    compact_threshold : int, default=4_000_000
        Row buffer size before triggering in-memory key compaction.

    Returns
    -------
    CombineMetadataReport
        Per-source counts and deduplication/conflict accounting.

    Raises
    ------
    ValueError
        If ``tsv_paths`` is empty, ``source_labels`` length mismatches,
        ``output_tsv_path`` collides with an input, required columns are
        missing, or any scan value is non-integer.
    """
    if isinstance(compact_threshold, bool) or compact_threshold < 1:
        raise ValueError(
            f"compact_threshold must be >= 1, got {compact_threshold!r}"
        )
    paths = [Path(p) for p in tsv_paths]
    if not paths:
        raise ValueError("At least one input metadata TSV path is required.")

    out_path = Path(output_tsv_path)
    out_resolved = out_path.resolve()
    for src in paths:
        if src.resolve() == out_resolved:
            raise ValueError(
                "output_tsv_path must differ from input paths to avoid "
                f"truncating input: {src}"
            )

    if source_labels is not None:
        if len(source_labels) != len(paths):
            raise ValueError(
                f"source_labels length ({len(source_labels)}) must match "
                f"tsv_paths length ({len(paths)})."
            )
        labels = [str(lbl) for lbl in source_labels]
    else:
        labels = [p.stem or p.name for p in paths]

    ann_col = (annotation_column or "").strip() or None
    chg_col = (charge_column or "").strip() or None
    active_col_specs = [
        ("group_column", group_column),
        ("scan_column", scan_column),
    ]
    if ann_col is not None:
        active_col_specs.append(("annotation_column", ann_col))
    if chg_col is not None:
        active_col_specs.append(("charge_column", chg_col))
    seen_col_names: dict[str, str] = {}
    for role, col_name in active_col_specs:
        if col_name in seen_col_names:
            raise ValueError(
                f"Column name {col_name!r} is assigned to both "
                f"{seen_col_names[col_name]} and {role}."
            )
        seen_col_names[col_name] = role

    headers: list[list[str]] = []
    use_csv_flags: list[bool] = []
    for src in paths:
        header = _read_tsv_header(src)
        if group_column not in header:
            raise ValueError(
                f"Column '{group_column}' not found in {src}; "
                f"available columns: {header}"
            )
        if scan_column not in header:
            raise ValueError(
                f"Column '{scan_column}' not found in {src}; "
                f"available columns: {header}"
            )
        headers.append(header)
        use_csv_flags.append(len(header) != len(set(header)))

    include_ann = bool(ann_col and any(ann_col in h for h in headers))
    include_chg = bool(chg_col and any(chg_col in h for h in headers))
    desired_cols: list[str] = [group_column, scan_column]
    if include_ann and ann_col is not None:
        desired_cols.append(ann_col)
    if include_chg and chg_col is not None:
        desired_cols.append(chg_col)
    out_columns = tuple(dict.fromkeys(desired_cols))

    run_to_id: dict[str, int] = {}
    ident_to_id: dict[tuple[str, int | None], int] = {}
    norm_cache: dict[str, str] = {}
    proforma_cache: dict[str, str] = {}
    charge_cache: dict[str, int | None] = {}

    global_keys: list[np.ndarray] = []
    global_states: list[np.ndarray] = []
    global_counts: list[np.ndarray] = []
    global_buffered = 0
    next_global_compact = compact_threshold
    use_wide = False
    source_stats: list[SourceMetadataStats] = []

    # Pass 1: discover per-scan state (unique ident vs conflict sentinel).
    for idx, (src, header, label) in enumerate(
        zip(paths, headers, labels, strict=True)
    ):
        if use_csv_flags[idx]:
            fk, fs, fc, f_rows, use_wide = _scan_one_file_pass1(
                src,
                header,
                group_column=group_column,
                scan_column=scan_column,
                annotation_column=ann_col if include_ann else None,
                charge_column=chg_col if include_chg else None,
                normalize_paths=normalize_paths,
                apply_massive_quirks=apply_massive_quirks,
                force_csv=True,
                compact_threshold=compact_threshold,
                use_wide=use_wide,
                run_to_id=run_to_id,
                ident_to_id=ident_to_id,
                norm_cache=norm_cache,
                proforma_cache=proforma_cache,
                charge_cache=charge_cache,
            )
        else:
            try:
                fk, fs, fc, f_rows, use_wide = _scan_one_file_pass1(
                    src,
                    header,
                    group_column=group_column,
                    scan_column=scan_column,
                    annotation_column=ann_col if include_ann else None,
                    charge_column=chg_col if include_chg else None,
                    normalize_paths=normalize_paths,
                    apply_massive_quirks=apply_massive_quirks,
                    force_csv=False,
                    compact_threshold=compact_threshold,
                    use_wide=use_wide,
                    run_to_id=run_to_id,
                    ident_to_id=ident_to_id,
                    norm_cache=norm_cache,
                    proforma_cache=proforma_cache,
                    charge_cache=charge_cache,
                )
            except (pa.ArrowInvalid, pa.ArrowCapacityError):
                use_csv_flags[idx] = True
                fk, fs, fc, f_rows, use_wide = _scan_one_file_pass1(
                    src,
                    header,
                    group_column=group_column,
                    scan_column=scan_column,
                    annotation_column=ann_col if include_ann else None,
                    charge_column=chg_col if include_chg else None,
                    normalize_paths=normalize_paths,
                    apply_massive_quirks=apply_massive_quirks,
                    force_csv=True,
                    compact_threshold=compact_threshold,
                    use_wide=use_wide,
                    run_to_id=run_to_id,
                    ident_to_id=ident_to_id,
                    norm_cache=norm_cache,
                    proforma_cache=proforma_cache,
                    charge_cache=charge_cache,
                )

        source_stats.append(
            SourceMetadataStats(label=label, input_rows=f_rows)
        )
        if fk.size > 0:
            global_keys.append(fk)
            global_states.append(fs)
            global_counts.append(fc)
            global_buffered += int(fk.size)
            if len(global_keys) > 1 and global_buffered >= next_global_compact:
                ck, cs, cc = _compact_key_states(
                    global_keys,
                    global_states,
                    global_counts,
                    use_wide=use_wide,
                )
                global_keys = [ck]
                global_states = [cs]
                global_counts = [cc]
                global_buffered = int(ck.size)
                next_global_compact = max(
                    compact_threshold, 2 * global_buffered
                )

    if len(global_keys) == 1:
        final_keys = (
            _upgrade_keys_to_wide(global_keys[0])
            if use_wide
            else global_keys[0]
        )
        final_states = global_states[0]
        final_counts = global_counts[0]
    else:
        final_keys, final_states, final_counts = _compact_key_states(
            global_keys, global_states, global_counts, use_wide=use_wide
        )
    del global_keys, global_states, global_counts, ident_to_id

    is_conflict = final_states < 0
    conflicted_keys = np.ascontiguousarray(final_keys[is_conflict])
    dup_mask = (~is_conflict) & (final_counts > 1)
    dup_keys = np.ascontiguousarray(final_keys[dup_mask])
    dup_emitted = np.zeros(dup_keys.size, dtype=bool)

    total_input_rows = sum(s.input_rows for s in source_stats)
    unique_scans = int(final_keys.size)
    conflicting_scans_dropped = int(is_conflict.sum())
    conflicting_rows_dropped = int(final_counts[is_conflict].sum())
    retained_rows = int((~is_conflict).sum())
    exact_duplicate_rows_dropped = int((final_counts[~is_conflict] - 1).sum())
    del final_keys, final_states, final_counts, is_conflict, dup_mask

    # Pass 2: stream non-conflicting, deduplicated rows atomically.
    out_path.parent.mkdir(parents=True, exist_ok=True)
    part_path = out_path.with_name(f".{out_path.name}.{uuid.uuid4().hex}.part")
    emitted_rows = 0

    try:
        with part_path.open("w", encoding="utf-8", newline="") as out_handle:
            writer = csv.writer(
                out_handle, delimiter="\t", lineterminator="\n"
            )
            writer.writerow(out_columns)

            for src, header, use_csv in zip(
                paths, headers, use_csv_flags, strict=True
            ):
                has_ann = bool(include_ann and ann_col and ann_col in header)
                has_chg = bool(include_chg and chg_col and chg_col in header)
                req_cols: list[str] = [group_column, scan_column]
                ann_pos = -1
                chg_pos = -1
                if has_ann and ann_col is not None:
                    ann_pos = len(req_cols)
                    req_cols.append(ann_col)
                if has_chg and chg_col is not None:
                    chg_pos = len(req_cols)
                    req_cols.append(chg_col)

                for batch_cols in _iter_tsv_column_batches(
                    src, req_cols, force_csv=use_csv
                ):
                    g_vals, g_idx = _encode_batch_column(batch_cols[0])
                    s_vals, s_idx = _encode_batch_column(batch_cols[1])

                    g_norm_vals = [
                        _normalize_group_memo(
                            v,
                            norm_cache,
                            normalize_paths=normalize_paths,
                            apply_massive_quirks=apply_massive_quirks,
                        )
                        for v in g_vals
                    ]
                    g_run_ids = np.array(
                        [run_to_id[v] if v else -1 for v in g_norm_vals],
                        dtype=np.int64,
                    )
                    row_runs = g_run_ids[g_idx]
                    valid_idx = np.flatnonzero(row_runs >= 0)
                    if valid_idx.size == 0:
                        continue

                    valid_runs = row_runs[valid_idx]
                    valid_s_idx = s_idx[valid_idx]
                    used_s_codes = np.unique(valid_s_idx)
                    s_parsed = np.zeros(len(s_vals), dtype=np.int64)
                    s_strs = [""] * len(s_vals)
                    for sc in used_s_codes.tolist():
                        sv = _parse_scan_int(s_vals[sc], src)
                        s_parsed[sc] = sv
                        s_strs[sc] = str(sv)
                    valid_scans = s_parsed[valid_s_idx]

                    batch_keys, _ = _build_batch_keys(
                        valid_runs, valid_scans, use_wide=use_wide
                    )
                    _, conf_match = _lookup_sorted(conflicted_keys, batch_keys)
                    keep = ~conf_match
                    if not bool(keep.any()):
                        continue

                    if dup_keys.size > 0:
                        rem_local = np.flatnonzero(keep)
                        dup_pos, dup_match = _lookup_sorted(
                            dup_keys, batch_keys[rem_local]
                        )
                        if bool(dup_match.any()):
                            hit_indices = np.flatnonzero(dup_match)
                            for h_i in hit_indices.tolist():
                                d_pos = int(dup_pos[h_i])
                                if dup_emitted[d_pos]:
                                    keep[rem_local[h_i]] = False
                                else:
                                    dup_emitted[d_pos] = True

                    keep_local = np.flatnonzero(keep)
                    if keep_local.size == 0:
                        continue
                    keep_orig = valid_idx[keep_local]

                    if include_ann:
                        if ann_pos >= 0:
                            a_vals, a_idx = _encode_batch_column(
                                batch_cols[ann_pos]
                            )
                            a_norm = [
                                _proforma_memo(v, proforma_cache)
                                for v in a_vals
                            ]
                            a_keep = a_idx[keep_orig].tolist()
                        else:
                            a_norm = [""]
                            a_keep = [0] * keep_orig.size
                    else:
                        a_norm = []
                        a_keep = []

                    if include_chg:
                        if chg_pos >= 0:
                            c_vals, c_idx = _encode_batch_column(
                                batch_cols[chg_pos]
                            )
                            c_strs = [
                                ""
                                if (p := _charge_memo(v, charge_cache)) is None
                                else str(p)
                                for v in c_vals
                            ]
                            c_keep = c_idx[keep_orig].tolist()
                        else:
                            c_strs = [""]
                            c_keep = [0] * keep_orig.size
                    else:
                        c_strs = []
                        c_keep = []

                    g_keep = g_idx[keep_orig].tolist()
                    s_keep = s_idx[keep_orig].tolist()

                    rows_out: list[tuple[str, ...]] = []
                    if include_ann and include_chg:
                        for gi, si, ai, ci in zip(
                            g_keep, s_keep, a_keep, c_keep, strict=True
                        ):
                            rows_out.append(
                                (
                                    g_norm_vals[gi],
                                    s_strs[si],
                                    a_norm[ai],
                                    c_strs[ci],
                                )
                            )
                    elif include_ann:
                        for gi, si, ai in zip(
                            g_keep, s_keep, a_keep, strict=True
                        ):
                            rows_out.append(
                                (g_norm_vals[gi], s_strs[si], a_norm[ai])
                            )
                    elif include_chg:
                        for gi, si, ci in zip(
                            g_keep, s_keep, c_keep, strict=True
                        ):
                            rows_out.append(
                                (g_norm_vals[gi], s_strs[si], c_strs[ci])
                            )
                    else:
                        for gi, si in zip(g_keep, s_keep, strict=True):
                            rows_out.append((g_norm_vals[gi], s_strs[si]))

                    writer.writerows(rows_out)
                    emitted_rows += len(rows_out)

        if emitted_rows != retained_rows:
            raise RuntimeError(
                f"Pass 2 emitted {emitted_rows} rows, expected "
                f"{retained_rows}."
            )
        part_path.replace(out_path)
    except BaseException:
        part_path.unlink(missing_ok=True)
        raise

    retention_pct = (
        100.0 * retained_rows / total_input_rows
        if total_input_rows > 0
        else 0.0
    )
    report = CombineMetadataReport(
        sources=tuple(source_stats),
        total_input_rows=total_input_rows,
        unique_scans=unique_scans,
        retained_rows=retained_rows,
        retention_pct=retention_pct,
        exact_duplicate_rows_dropped=exact_duplicate_rows_dropped,
        conflicting_scans_dropped=conflicting_scans_dropped,
        conflicting_rows_dropped=conflicting_rows_dropped,
        output_columns=out_columns,
    )

    if stats_json_path is not None:
        s_path = Path(stats_json_path)
        s_path.parent.mkdir(parents=True, exist_ok=True)
        s_part = s_path.with_name(f".{s_path.name}.{uuid.uuid4().hex}.part")
        try:
            s_part.write_text(
                json.dumps(report.to_dict(), indent=2, allow_nan=False) + "\n",
                encoding="utf-8",
            )
            s_part.replace(s_path)
        except BaseException:
            s_part.unlink(missing_ok=True)
            raise

    return report
