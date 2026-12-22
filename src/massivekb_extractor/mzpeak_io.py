"""HUPO-PSI mzPeak v0.9.0 streaming writer and multi-source merger."""

from __future__ import annotations

import hashlib
import json
import math
import tempfile
import uuid
import zipfile
from collections.abc import Generator, Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from massivekb_extractor import __version__
from massivekb_extractor.ms_extract import (
    SpectrumRecord,
    extract_scan_number_from_id,
)
from massivekb_extractor.mzpeak_schema import (
    CV_LIST,
    DISSOCIATION_CURIES,
    MZPEAK_VERSION,
    POINT_STRUCT_TYPE,
    PRECURSORS_COLUMN_MAPPING,
    SCANS_COLUMN_MAPPING,
    SELECTED_IONS_COLUMN_MAPPING,
    SIGNAL_POINT_SCHEMA,
    SPECTRA_METADATA_COLUMN_MAPPING,
    SPECTRA_METADATA_SCHEMA,
    SPECTRA_PRECURSORS_SCHEMA,
    SPECTRA_SCANS_SCHEMA,
    SPECTRA_SELECTED_IONS_SCHEMA,
    signal_footer_metadata,
)

__all__ = [
    "MZPEAK_VERSION",
    "SIGNAL_POINT_SCHEMA",
    "SPECTRA_METADATA_SCHEMA",
    "SPECTRA_PRECURSORS_SCHEMA",
    "SPECTRA_SCANS_SCHEMA",
    "SPECTRA_SELECTED_IONS_SCHEMA",
    "MzPeakBatchWriter",
    "SourceFileMetadata",
    "compute_file_sha1",
    "merge_mzpeak_files",
    "write_mzpeak_file",
]

_SOFTWARE_ID = "massivekb-spectra-extractor"
_DP_ID = "massivekb_extraction"
_DEFAULT_IC_ID = 0

# Bounded streaming row-group targets (keeps RAM ~50-80 MB while
# avoiding tiny-row-group Parquet footer bloat across 50,000 runs).
_METADATA_ROW_GROUP_ROWS = 65_536
_SIGNAL_ROW_GROUP_POINTS = 1_048_576
_READ_BATCH_ROWS = 65_536
_ZIP_STREAM_CHUNK_BYTES = 4 * 1024 * 1024

_SPEC_IDX_COL = SPECTRA_METADATA_SCHEMA.get_field_index("index")
_SPEC_SF_COL = SPECTRA_METADATA_SCHEMA.get_field_index("opt_source_file_id")
_SCAN_SRC_COL = SPECTRA_SCANS_SCHEMA.get_field_index("source_index")
_SCAN_IDX_COL = SPECTRA_SCANS_SCHEMA.get_field_index("scan_index")
_SCAN_SF_COL = SPECTRA_SCANS_SCHEMA.get_field_index("opt_source_file_id")
_SCAN_REF_COL = SPECTRA_SCANS_SCHEMA.get_field_index("spectrum_reference")
_PREC_SRC_COL = SPECTRA_PRECURSORS_SCHEMA.get_field_index("source_index")
_PREC_PRE_COL = SPECTRA_PRECURSORS_SCHEMA.get_field_index("precursor_index")
_PREC_ID_COL = SPECTRA_PRECURSORS_SCHEMA.get_field_index("precursor_id")
_SEL_SRC_COL = SPECTRA_SELECTED_IONS_SCHEMA.get_field_index("source_index")
_SEL_PRE_COL = SPECTRA_SELECTED_IONS_SCHEMA.get_field_index("precursor_index")
_SEL_IDX_COL = SPECTRA_SELECTED_IONS_SCHEMA.get_field_index(
    "selected_ion_index"
)


@dataclass(frozen=True)
class SourceFileMetadata:
    """Provenance descriptor for an original acquisition run file.

    Attributes
    ----------
    name : str
        Source filename without parent directory (e.g., ``run1.mzML``).
    location : str
        URI of the parent directory containing the source file.
    run_id : str
        Canonical MassIVE-KB relative path for the run.
    file_format : str
        Normalized format tag: ``"mzml"`` or ``"mzxml"``.
    sha1 : str or None, default=None
        Optional 40-char lowercase SHA-1 hex digest of the source file.
    native_id_format : tuple of (str, str) or None, default=None
        Optional ``(CURIE, name)`` pair for the PSI-MS nativeID format.
    """

    name: str
    location: str
    run_id: str
    file_format: str
    sha1: str | None = None
    native_id_format: tuple[str, str] | None = None


def compute_file_sha1(path: str | Path) -> str:
    """Compute lowercase SHA-1 hex digest of a file."""
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha1").hexdigest()


def _infer_native_id_format(
    native_ids: Sequence[str],
    file_format: str,
) -> tuple[str, str]:
    if file_format == "mzxml":
        return ("MS:1000776", "scan number only nativeID format")
    for nid in native_ids:
        if "controllerType=" in nid:
            return ("MS:1000768", "Thermo nativeID format")
        if "scanId=" in nid:
            return ("MS:1000772", "Agilent MassHunter nativeID format")
        if "function=" in nid and "scan=" in nid:
            return ("MS:1000769", "Waters nativeID format")
        if "sample=" in nid and "cycle=" in nid:
            return ("MS:1000770", "WIFF nativeID format")
        if nid.startswith("scan="):
            return ("MS:1000776", "scan number only nativeID format")
    return ("MS:1000777", "spectrum identifier nativeID format")


def _resolve_dissociation_curie(
    accession: str | None,
    method: str | None,
) -> str:
    if accession and ":" in accession:
        return accession
    if method:
        mapped = DISSOCIATION_CURIES.get(method.strip().lower())
        if mapped:
            return mapped
    return "MS:1000044"


def _source_file_entry(
    sf_id: str,
    sf: SourceFileMetadata,
    native_ids: Sequence[str],
) -> dict[str, Any]:
    fmt_param = (
        {"accession": "MS:1000566", "name": "ISB mzXML format"}
        if sf.file_format == "mzxml"
        else {"accession": "MS:1000584", "name": "mzML format"}
    )
    nid_acc, nid_name = sf.native_id_format or _infer_native_id_format(
        native_ids, sf.file_format
    )
    params: list[dict[str, Any]] = [
        fmt_param,
        {"accession": nid_acc, "name": nid_name},
    ]
    if sf.sha1:
        params.append(
            {"accession": "MS:1000569", "name": "SHA-1", "value": sf.sha1}
        )
    return {
        "id": sf_id,
        "name": sf.name,
        "location": sf.location,
        "parameters": params,
    }


def _synthetic_empty_source_file(run_id: str) -> dict[str, Any]:
    empty_sha1 = hashlib.sha1(run_id.encode()).hexdigest()
    return {
        "id": "sf_000000",
        "name": f"{run_id}.tsv",
        "location": "file:///",
        "parameters": [
            {"accession": "MS:1000740", "name": "parameter file"},
            {
                "accession": "MS:1000777",
                "name": "spectrum identifier nativeID format",
            },
            {"accession": "MS:1000569", "name": "SHA-1", "value": empty_sha1},
        ],
    }


def _build_index_metadata(
    *,
    run_id: str,
    source_files: list[dict[str, Any]],
    has_ms1: bool,
    has_ms2: bool,
    extra_dp_params: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    contents: list[dict[str, Any]] = []
    if has_ms1:
        contents.append({"accession": "MS:1000579", "name": "MS1 spectrum"})
    if has_ms2 or not contents:
        contents.append({"accession": "MS:1000580", "name": "MSn spectrum"})

    dp_params: list[dict[str, Any]] = [
        {"accession": "MS:1000530", "name": "file format conversion"},
    ]
    if extra_dp_params:
        dp_params.extend(extra_dp_params)

    return {
        "version": MZPEAK_VERSION,
        "cv_list": CV_LIST,
        "file_description": {
            "contents": contents,
            "source_files": source_files,
        },
        "software_list": [
            {
                "id": _SOFTWARE_ID,
                "version": __version__,
                "parameters": [
                    {
                        "accession": "MS:1000799",
                        "name": "custom unreleased software tool",
                        "value": _SOFTWARE_ID,
                    }
                ],
            }
        ],
        "data_processing_method_list": [
            {
                "id": _DP_ID,
                "methods": [
                    {
                        "order": 1,
                        "software_id": _SOFTWARE_ID,
                        "parameters": dp_params,
                    }
                ],
            }
        ],
        "instrument_configuration_list": [
            {
                "id": _DEFAULT_IC_ID,
                "software_id": _SOFTWARE_ID,
                "parameters": [
                    {"accession": "MS:1000031", "name": "instrument model"}
                ],
                "components": [],
            }
        ],
        "scan_settings_list": [],
        "sample_list": [],
        "run": {
            "id": run_id,
            "default_data_processing_id": _DP_ID,
            "default_instrument_configuration_id": _DEFAULT_IC_ID,
            "default_source_file_id": source_files[0]["id"],
            "start_time": None,
            "parameters": [],
        },
    }


_FLOAT32_MAX = float(np.finfo(np.float32).max)
_INT16_MIN = -32768
_INT16_MAX = 32767
_INT32_MIN = -(2**31)
_INT32_MAX = 2**31 - 1
_UINT8_MAX = 255


def _safe_float32(val: float | None) -> float | None:
    if val is None or not math.isfinite(val):
        return None
    if val > _FLOAT32_MAX:
        return _FLOAT32_MAX
    if val < -_FLOAT32_MAX:
        return -_FLOAT32_MAX
    return val


def _safe_int16(val: int | None) -> int | None:
    if val is None:
        return None
    return val if _INT16_MIN <= val <= _INT16_MAX else None


def _safe_int32(val: int | None) -> int | None:
    if val is None:
        return None
    return val if _INT32_MIN <= val <= _INT32_MAX else None


def _pack_zip_archive(
    output_path: Path,
    member_specs: list[tuple[Path, str, str, str, list[dict[str, Any]]]],
    index_metadata: dict[str, Any],
) -> None:
    """Stream Parquet members into ZIP64 atomically while hashing once.

    Each temporary Parquet member is read sequentially once (in 4 MiB
    chunks) to both write into an uncompressed sibling ``.part`` ZIP64
    archive and update its SHA-512 digest, then immediately unlinked to
    minimize peak scratch disk footprint before atomically renaming the
    finished archive into place.
    """
    output_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_zip = output_path.with_name(
        f".{output_path.name}.{uuid.uuid4().hex}.part"
    )
    files_entries: list[dict[str, Any]] = []

    try:
        with zipfile.ZipFile(
            tmp_zip,
            mode="w",
            compression=zipfile.ZIP_STORED,
            allowZip64=True,
        ) as zf:
            for (
                file_path,
                member_name,
                entity_type,
                data_kind,
                col_map,
            ) in member_specs:
                hasher = hashlib.sha512()
                with (
                    file_path.open("rb") as src_fh,
                    zf.open(member_name, mode="w", force_zip64=True) as dst_fh,
                ):
                    while chunk := src_fh.read(_ZIP_STREAM_CHUNK_BYTES):
                        dst_fh.write(chunk)
                        hasher.update(chunk)
                file_path.unlink(missing_ok=True)
                files_entries.append(
                    {
                        "name": member_name,
                        "entity_type": entity_type,
                        "data_kind": data_kind,
                        "column_mapping": col_map,
                        "parameters": [],
                        "checksum": hasher.hexdigest(),
                    }
                )

            index_payload = json.dumps(
                {"files": files_entries, "metadata": index_metadata},
                indent=2,
            ).encode("utf-8")
            zf.writestr("mzpeak_index.json", index_payload)
        tmp_zip.replace(output_path)
    except BaseException:
        tmp_zip.unlink(missing_ok=True)
        raise


def _sorted_peak_arrays(
    mz: np.ndarray,
    intensity: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    if len(mz) <= 1 or bool(np.all(mz[:-1] <= mz[1:])):
        return mz, intensity
    order = np.argsort(mz, kind="mergesort")
    return mz[order], intensity[order]


class _RowGroupCoalescer:
    """Buffer Arrow RecordBatches and flush coalesced Parquet groups."""

    def __init__(
        self,
        writer: pq.ParquetWriter,
        schema: pa.Schema,
        target_rows: int,
    ) -> None:
        self._writer = writer
        self._schema = schema
        self._target_rows = target_rows
        self._batches: list[pa.RecordBatch] = []
        self._buffered_rows = 0
        self.total_rows = 0

    def append(self, batch: pa.RecordBatch) -> None:
        if batch.num_rows == 0:
            return
        self._batches.append(batch)
        self._buffered_rows += batch.num_rows
        self.total_rows += batch.num_rows
        if self._buffered_rows >= self._target_rows:
            self._flush_full_groups()

    def _flush_full_groups(self) -> None:
        table = pa.Table.from_batches(self._batches, schema=self._schema)
        self._batches.clear()
        offset = 0
        total = table.num_rows
        while total - offset >= self._target_rows:
            chunk = table.slice(offset, self._target_rows)
            self._writer.write_table(chunk, row_group_size=self._target_rows)
            offset += self._target_rows
        rem = total - offset
        if rem > 0:
            tail = table.slice(offset, rem)
            self._batches.extend(tail.to_batches())
        self._buffered_rows = rem

    def flush(self) -> None:
        if not self._batches:
            return
        table = pa.Table.from_batches(self._batches, schema=self._schema)
        self._writer.write_table(table, row_group_size=self._target_rows)
        self._batches.clear()
        self._buffered_rows = 0


class MzPeakBatchWriter:
    """Streaming multi-run HUPO-PSI mzPeak v0.9.0 archive writer.

    Streams spectra from one or more runs into chunked Parquet writers
    in bounded O(row group) memory, staging temporary Parquet members
    next to ``output_path`` (never in ``/tmp``) and packing them in a
    single read+SHA-512 pass upon close.
    """

    def __init__(
        self,
        output_path: str | Path,
        *,
        run_name: str,
        task_id: str | None = None,
        compression: str = "zstd",
        compression_level: int = 3,
        metadata_chunk_rows: int = _METADATA_ROW_GROUP_ROWS,
        signal_chunk_points: int = _SIGNAL_ROW_GROUP_POINTS,
        temp_dir: str | Path | None = None,
    ) -> None:
        self.output_path = Path(output_path)
        self.run_name = run_name
        self.task_id = task_id
        self.compression = compression
        self.compression_level = compression_level
        self.metadata_chunk_rows = metadata_chunk_rows
        self.signal_chunk_points = signal_chunk_points

        self.output_path.parent.mkdir(parents=True, exist_ok=True)
        stage_root = (
            Path(temp_dir) if temp_dir is not None else self.output_path.parent
        )
        stage_root.mkdir(parents=True, exist_ok=True)
        self._tmpdir_obj = tempfile.TemporaryDirectory(
            dir=stage_root, prefix=".mzpeak_tmp_"
        )
        tmpdir = Path(self._tmpdir_obj.name)

        self._spec_path = tmpdir / "spectra_metadata.parquet"
        self._scans_path = tmpdir / "spectra_metadata_scans.parquet"
        self._prec_path = tmpdir / "spectra_metadata_precursors.parquet"
        self._sel_path = tmpdir / "spectra_metadata_selected_ions.parquet"
        self._peaks_path = tmpdir / "spectra_peaks.parquet"
        self._data_path = tmpdir / "spectra_data.parquet"

        writer_kw: dict[str, Any] = {
            "compression": compression,
            "compression_level": compression_level,
            "write_page_index": True,
        }
        self._spec_w = pq.ParquetWriter(
            self._spec_path, SPECTRA_METADATA_SCHEMA, **writer_kw
        )
        self._scan_w = pq.ParquetWriter(
            self._scans_path, SPECTRA_SCANS_SCHEMA, **writer_kw
        )
        self._prec_w = pq.ParquetWriter(
            self._prec_path, SPECTRA_PRECURSORS_SCHEMA, **writer_kw
        )
        self._sel_w = pq.ParquetWriter(
            self._sel_path, SPECTRA_SELECTED_IONS_SCHEMA, **writer_kw
        )
        self._peaks_w = pq.ParquetWriter(
            self._peaks_path,
            SIGNAL_POINT_SCHEMA,
            use_dictionary=["point.spectrum_index"],
            use_byte_stream_split=["point.mz", "point.intensity"],
            **writer_kw,
        )
        self._data_w = pq.ParquetWriter(
            self._data_path,
            SIGNAL_POINT_SCHEMA,
            use_dictionary=["point.spectrum_index"],
            use_byte_stream_split=["point.mz", "point.intensity"],
            **writer_kw,
        )

        self._spec_cols: dict[str, list[Any]] = {
            name: [] for name in SPECTRA_METADATA_SCHEMA.names
        }
        self._scan_cols: dict[str, list[Any]] = {
            name: [] for name in SPECTRA_SCANS_SCHEMA.names
        }
        self._prec_cols: dict[str, list[Any]] = {
            name: [] for name in SPECTRA_PRECURSORS_SCHEMA.names
        }
        self._sel_cols: dict[str, list[Any]] = {
            name: [] for name in SPECTRA_SELECTED_IONS_SCHEMA.names
        }

        self._peak_spec_ids: list[int] = []
        self._peak_spec_counts: list[int] = []
        self._peak_mz_parts: list[np.ndarray] = []
        self._peak_int_parts: list[np.ndarray] = []
        self._peak_buf_pts = 0
        self._peak_rows_written = 0
        self._peak_spec_count = 0

        self._data_spec_ids: list[int] = []
        self._data_spec_counts: list[int] = []
        self._data_mz_parts: list[np.ndarray] = []
        self._data_int_parts: list[np.ndarray] = []
        self._data_buf_pts = 0
        self._data_rows_written = 0
        self._data_spec_count = 0

        self._source_files: list[dict[str, Any]] = []
        self._sf_counter = 0
        self._global_spec_idx = 0
        self._global_scan_idx = 0
        self._global_sel_idx = 0
        self._has_ms1 = False
        self._has_ms2 = False
        self._closed = False

    def __enter__(self) -> MzPeakBatchWriter:
        return self

    def __exit__(self, exc_type: Any, _exc_val: Any, _exc_tb: Any) -> None:
        if exc_type is None:
            self.close()
        else:
            self.abort()

    def _flush_metadata_buffers(self) -> None:
        if self._spec_cols["index"]:
            self._spec_w.write_table(
                pa.table(self._spec_cols, schema=SPECTRA_METADATA_SCHEMA),
                row_group_size=self.metadata_chunk_rows,
            )
            for lst in self._spec_cols.values():
                lst.clear()
        if self._scan_cols["source_index"]:
            self._scan_w.write_table(
                pa.table(self._scan_cols, schema=SPECTRA_SCANS_SCHEMA),
                row_group_size=self.metadata_chunk_rows,
            )
            for lst in self._scan_cols.values():
                lst.clear()
        if self._prec_cols["source_index"]:
            self._prec_w.write_table(
                pa.table(self._prec_cols, schema=SPECTRA_PRECURSORS_SCHEMA),
                row_group_size=self.metadata_chunk_rows,
            )
            for lst in self._prec_cols.values():
                lst.clear()
        if self._sel_cols["source_index"]:
            self._sel_w.write_table(
                pa.table(self._sel_cols, schema=SPECTRA_SELECTED_IONS_SCHEMA),
                row_group_size=self.metadata_chunk_rows,
            )
            for lst in self._sel_cols.values():
                lst.clear()

    def _flush_signal_buffer(self, *, is_profile: bool) -> None:
        if is_profile:
            spec_ids = self._data_spec_ids
            spec_counts = self._data_spec_counts
            mz_parts = self._data_mz_parts
            int_parts = self._data_int_parts
            writer = self._data_w
        else:
            spec_ids = self._peak_spec_ids
            spec_counts = self._peak_spec_counts
            mz_parts = self._peak_mz_parts
            int_parts = self._peak_int_parts
            writer = self._peaks_w

        if not spec_ids:
            return

        all_idx = np.repeat(
            np.asarray(spec_ids, dtype=np.uint64),
            np.asarray(spec_counts, dtype=np.intp),
        )
        all_mz = (
            mz_parts[0] if len(mz_parts) == 1 else np.concatenate(mz_parts)
        )
        all_int = (
            int_parts[0] if len(int_parts) == 1 else np.concatenate(int_parts)
        )
        struct_arr = pa.StructArray.from_arrays(
            [
                pa.array(all_idx, type=pa.uint64()),
                pa.array(all_mz, type=pa.float64()),
                pa.array(all_int, type=pa.float32()),
            ],
            fields=list(POINT_STRUCT_TYPE),
        )
        writer.write_table(
            pa.table({"point": struct_arr}, schema=SIGNAL_POINT_SCHEMA),
            row_group_size=self.signal_chunk_points,
        )
        n_pts = len(all_idx)
        spec_ids.clear()
        spec_counts.clear()
        mz_parts.clear()
        int_parts.clear()
        if is_profile:
            self._data_rows_written += n_pts
            self._data_buf_pts = 0
        else:
            self._peak_rows_written += n_pts
            self._peak_buf_pts = 0

    def add_run(
        self,
        records: Iterable[SpectrumRecord],
        source_file: SourceFileMetadata,
    ) -> tuple[int, int]:
        """Atomically stream all spectra from one run into the archive.

        On any exception while consuming ``records``, all uncommitted
        rows and counters for this run are rolled back so failed runs
        never leak phantom spectra or dangling ``opt_source_file_id``
        references into a multi-run batch archive.

        Returns ``(ms2_count, ms1_count)`` written for this run.
        """
        # Snapshot buffers & counters for O(1) rollback on error.
        snap_sf = self._sf_counter
        snap_spec_idx = self._global_spec_idx
        snap_scan_idx = self._global_scan_idx
        snap_sel_idx = self._global_sel_idx
        snap_has_ms1 = self._has_ms1
        snap_has_ms2 = self._has_ms2
        snap_peak_sc = self._peak_spec_count
        snap_data_sc = self._data_spec_count
        snap_peak_pts = self._peak_buf_pts
        snap_data_pts = self._data_buf_pts
        snap_spec_len = len(self._spec_cols["index"])
        snap_scan_len = len(self._scan_cols["source_index"])
        snap_prec_len = len(self._prec_cols["source_index"])
        snap_sel_len = len(self._sel_cols["source_index"])
        snap_peak_len = len(self._peak_spec_ids)
        snap_data_len = len(self._data_spec_ids)

        self._sf_counter += 1
        sf_id = f"sf_{self._sf_counter:06d}"

        run_base_idx = self._global_spec_idx
        seen_ids: dict[str, int] = {}
        local_idx_to_uid: dict[int, str] = {}
        sample_nids: list[str] = []
        ms1_count = 0
        ms2_count = 0

        try:
            for rec in records:
                if len(sample_nids) < 3:
                    sample_nids.append(rec.native_id)

                global_idx = run_base_idx + rec.spectrum_index
                self._global_spec_idx = max(
                    self._global_spec_idx, global_idx + 1
                )

                base_id = (
                    rec.usi
                    if rec.usi is not None
                    else f"{rec.run_id}:{rec.native_id}"
                )
                dup_count = seen_ids.get(base_id, 0)
                seen_ids[base_id] = dup_count + 1
                uid = base_id if dup_count == 0 else f"{base_id}#{dup_count}"
                local_idx_to_uid[rec.spectrum_index] = uid

                is_profile = rec.spectrum_representation == "profile"
                rep_curie = "MS:1000128" if is_profile else "MS:1000127"
                spec_type = "MS:1000579" if rec.ms_level == 1 else "MS:1000580"
                if rec.ms_level == 1:
                    self._has_ms1 = True
                    ms1_count += 1
                else:
                    self._has_ms2 = True
                    ms2_count += 1

                mz_sorted, int_sorted = _sorted_peak_arrays(
                    rec.mz_array, rec.intensity_array
                )
                n_pts = len(mz_sorted)

                if n_pts > 0:
                    low_mz: float | None = float(mz_sorted[0])
                    high_mz: float | None = float(mz_sorted[-1])
                    bp_pos = int(np.argmax(int_sorted))
                    bp_mz: float | None = float(mz_sorted[bp_pos])
                    bp_int = _safe_float32(float(int_sorted[bp_pos]))
                    tic_val = _safe_float32(
                        float(np.sum(int_sorted, dtype=np.float64))
                    )
                    tic = 0.0 if tic_val is None else tic_val
                    if is_profile:
                        self._data_spec_count += 1
                        self._data_spec_ids.append(global_idx)
                        self._data_spec_counts.append(n_pts)
                        self._data_mz_parts.append(mz_sorted)
                        self._data_int_parts.append(int_sorted)
                        self._data_buf_pts += n_pts
                    else:
                        self._peak_spec_count += 1
                        self._peak_spec_ids.append(global_idx)
                        self._peak_spec_counts.append(n_pts)
                        self._peak_mz_parts.append(mz_sorted)
                        self._peak_int_parts.append(int_sorted)
                        self._peak_buf_pts += n_pts
                else:
                    low_mz = None
                    high_mz = None
                    bp_mz = None
                    bp_int = None
                    tic = 0.0

                rt_min = (
                    rec.retention_time_sec / 60.0
                    if rec.retention_time_sec is not None
                    else None
                )

                self._spec_cols["index"].append(global_idx)
                self._spec_cols["id"].append(uid)
                self._spec_cols["ms_level"].append(
                    min(max(0, int(rec.ms_level)), _UINT8_MAX)
                )
                self._spec_cols["time"].append(rt_min)
                self._spec_cols["scan_polarity"].append(rec.polarity)
                self._spec_cols["spectrum_representation"].append(rep_curie)
                self._spec_cols["spectrum_type"].append(spec_type)
                self._spec_cols["lowest_observed_mz"].append(low_mz)
                self._spec_cols["highest_observed_mz"].append(high_mz)
                self._spec_cols["number_of_data_points"].append(
                    n_pts if is_profile else 0
                )
                self._spec_cols["number_of_peaks"].append(
                    0 if is_profile else n_pts
                )
                self._spec_cols["base_peak_mz"].append(bp_mz)
                self._spec_cols["base_peak_intensity"].append(bp_int)
                self._spec_cols["total_ion_current"].append(tic)
                self._spec_cols["data_processing_id"].append(None)
                self._spec_cols["parameters"].append([])
                self._spec_cols["auxiliary_arrays"].append([])
                self._spec_cols["number_of_auxiliary_arrays"].append(0)
                self._spec_cols["opt_source_file_id"].append(sf_id)
                self._spec_cols["opt_dataset_id"].append(rec.dataset_id)
                self._spec_cols["opt_run_id"].append(rec.run_id)
                self._spec_cols["opt_native_id"].append(rec.native_id)
                self._spec_cols["opt_scan_number"].append(rec.scan_number)
                self._spec_cols["opt_usi"].append(rec.usi)
                self._spec_cols["opt_annotation"].append(rec.annotation)
                self._spec_cols["opt_psm_charge"].append(
                    _safe_int16(rec.psm_charge)
                )

                scan_ref = (
                    rec.usi
                    if rec.usi is not None
                    else (
                        f"mzspec:USI000000:{sf_id}:scan:{rec.scan_number}"
                        if rec.scan_number is not None
                        else rec.native_id
                    )
                )
                self._scan_cols["source_index"].append(global_idx)
                self._scan_cols["scan_index"].append(self._global_scan_idx)
                self._scan_cols["scan_start_time"].append(rt_min)
                self._scan_cols["instrument_configuration_id"].append(
                    _DEFAULT_IC_ID
                )
                self._scan_cols["spectrum_reference"].append(scan_ref)
                self._scan_cols["opt_source_file_id"].append(sf_id)
                self._scan_cols["parameters"].append([])
                self._scan_cols["scan_windows"].append([])
                self._global_scan_idx += 1

                if rec.ms_level >= 2:
                    local_prec = rec.precursor_spectrum_index
                    global_prec = (
                        run_base_idx + local_prec
                        if local_prec is not None
                        else None
                    )
                    if (
                        local_prec is not None
                        and local_prec in local_idx_to_uid
                    ):
                        prec_id: str | None = local_idx_to_uid[local_prec]
                    elif rec.precursor_native_id is not None:
                        p_scan = extract_scan_number_from_id(
                            rec.precursor_native_id
                        )
                        if (
                            p_scan is not None
                            and rec.usi is not None
                            and ":scan:" in rec.usi
                        ):
                            usi_prefix = rec.usi.rsplit(":scan:", 1)[0]
                            prec_id = f"{usi_prefix}:scan:{p_scan}"
                        elif p_scan is not None and rec.dataset_id is not None:
                            prec_id = (
                                f"mzspec:{rec.dataset_id}:"
                                f"{rec.source_file}:scan:{p_scan}"
                            )
                        elif p_scan is not None:
                            prec_id = f"mzspec:USI000000:{sf_id}:scan:{p_scan}"
                        else:
                            prec_id = (
                                f"mzspec:USI000000:{sf_id}:"
                                f"nativeId:{rec.precursor_native_id}"
                            )
                    else:
                        prec_id = None

                    self._prec_cols["source_index"].append(global_idx)
                    self._prec_cols["precursor_index"].append(global_prec)
                    self._prec_cols["precursor_id"].append(prec_id)
                    self._prec_cols["isolation_window"].append(
                        {
                            "isolation_window_target": (
                                rec.isolation_window_target_mz
                            ),
                            "isolation_window_lower_offset": (
                                rec.isolation_window_lower_offset
                            ),
                            "isolation_window_upper_offset": (
                                rec.isolation_window_upper_offset
                            ),
                            "parameters": [],
                        }
                    )
                    act_params: list[dict[str, Any]] = []
                    if rec.normalized_collision_energy is not None:
                        act_params.append(
                            {
                                "value": {
                                    "integer": None,
                                    "float": float(
                                        rec.normalized_collision_energy
                                    ),
                                    "string": None,
                                    "boolean": None,
                                },
                                "accession": "MS:1000138",
                                "name": "normalized collision energy",
                                "unit": "UO:0000187",
                            }
                        )
                    self._prec_cols["activation"].append(
                        {
                            "dissociation_method": _resolve_dissociation_curie(
                                rec.dissociation_accession,
                                rec.dissociation_method,
                            ),
                            "collision_energy": _safe_float32(
                                rec.collision_energy
                            ),
                            "parameters": act_params,
                        }
                    )
                    self._prec_cols["ms_level"].append(
                        min(max(1, int(rec.ms_level) - 1), _UINT8_MAX)
                    )

                    if (
                        rec.precursor_mz is not None
                        or rec.precursor_charge is not None
                        or rec.precursor_intensity is not None
                    ):
                        self._sel_cols["source_index"].append(global_idx)
                        self._sel_cols["precursor_index"].append(global_prec)
                        self._sel_cols["selected_ion_index"].append(
                            self._global_sel_idx
                        )
                        self._sel_cols["selected_ion_mz"].append(
                            rec.precursor_mz
                        )
                        self._sel_cols["charge_state"].append(
                            _safe_int32(rec.precursor_charge)
                        )
                        self._sel_cols["peak_intensity"].append(
                            _safe_float32(rec.precursor_intensity)
                        )
                        self._sel_cols["parameters"].append([])
                        self._global_sel_idx += 1
        except BaseException:
            self._sf_counter = snap_sf
            self._global_spec_idx = snap_spec_idx
            self._global_scan_idx = snap_scan_idx
            self._global_sel_idx = snap_sel_idx
            self._has_ms1 = snap_has_ms1
            self._has_ms2 = snap_has_ms2
            self._peak_spec_count = snap_peak_sc
            self._data_spec_count = snap_data_sc
            self._peak_buf_pts = snap_peak_pts
            self._data_buf_pts = snap_data_pts
            for lst in self._spec_cols.values():
                del lst[snap_spec_len:]
            for lst in self._scan_cols.values():
                del lst[snap_scan_len:]
            for lst in self._prec_cols.values():
                del lst[snap_prec_len:]
            for lst in self._sel_cols.values():
                del lst[snap_sel_len:]
            del self._peak_spec_ids[snap_peak_len:]
            del self._peak_spec_counts[snap_peak_len:]
            del self._peak_mz_parts[snap_peak_len:]
            del self._peak_int_parts[snap_peak_len:]
            del self._data_spec_ids[snap_data_len:]
            del self._data_spec_counts[snap_data_len:]
            del self._data_mz_parts[snap_data_len:]
            del self._data_int_parts[snap_data_len:]
            raise

        self._source_files.append(
            _source_file_entry(sf_id, source_file, sample_nids)
        )
        if len(self._spec_cols["index"]) >= self.metadata_chunk_rows:
            self._flush_metadata_buffers()
        if self._peak_buf_pts >= self.signal_chunk_points:
            self._flush_signal_buffer(is_profile=False)
        if self._data_buf_pts >= self.signal_chunk_points:
            self._flush_signal_buffer(is_profile=True)
        return ms2_count, ms1_count

    def _close_writers(self) -> None:
        self._spec_w.close()
        self._scan_w.close()
        self._prec_w.close()
        self._sel_w.close()
        self._peaks_w.close()
        self._data_w.close()

    def abort(self) -> None:
        """Close writers and remove temporary files without packing."""
        if self._closed:
            return
        self._closed = True
        self._close_writers()
        self._tmpdir_obj.cleanup()

    def close(self) -> int:
        """Flush buffered tables and pack the final ZIP64 archive."""
        if self._closed:
            return self._global_spec_idx
        self._closed = True
        try:
            self._flush_metadata_buffers()
            self._flush_signal_buffer(is_profile=False)
            self._flush_signal_buffer(is_profile=True)
            self._peaks_w.add_key_value_metadata(
                signal_footer_metadata(
                    self._peak_spec_count, self._peak_rows_written
                )
            )
            self._data_w.add_key_value_metadata(
                signal_footer_metadata(
                    self._data_spec_count, self._data_rows_written
                )
            )
            self._close_writers()

            source_files = list(self._source_files)
            if not source_files:
                source_files.append(
                    _synthetic_empty_source_file(self.run_name)
                )

            members: list[
                tuple[Path, str, str, str, list[dict[str, Any]]]
            ] = []
            if self._peak_rows_written > 0:
                members.append(
                    (
                        self._peaks_path,
                        "spectra_peaks.parquet",
                        "spectrum",
                        "peaks",
                        [],
                    )
                )
            if self._data_rows_written > 0:
                members.append(
                    (
                        self._data_path,
                        "spectra_data.parquet",
                        "spectrum",
                        "data_arrays",
                        [],
                    )
                )
            members.extend(
                [
                    (
                        self._spec_path,
                        "spectra_metadata.parquet",
                        "spectrum",
                        "metadata",
                        SPECTRA_METADATA_COLUMN_MAPPING,
                    ),
                    (
                        self._scans_path,
                        "spectra_metadata_scans.parquet",
                        "spectrum",
                        "scans",
                        SCANS_COLUMN_MAPPING,
                    ),
                    (
                        self._prec_path,
                        "spectra_metadata_precursors.parquet",
                        "spectrum",
                        "precursors",
                        PRECURSORS_COLUMN_MAPPING,
                    ),
                    (
                        self._sel_path,
                        "spectra_metadata_selected_ions.parquet",
                        "spectrum",
                        "selected_ions",
                        SELECTED_IONS_COLUMN_MAPPING,
                    ),
                ]
            )

            extra_dp: list[dict[str, Any]] = []
            if self.task_id:
                extra_dp.append(
                    {
                        "name": "MassIVE-KB task_id",
                        "accession": None,
                        "value": self.task_id,
                    }
                )
            index_meta = _build_index_metadata(
                run_id=self.run_name,
                source_files=source_files,
                has_ms1=self._has_ms1,
                has_ms2=self._has_ms2,
                extra_dp_params=extra_dp,
            )
            _pack_zip_archive(self.output_path, members, index_meta)
        finally:
            self._tmpdir_obj.cleanup()
        return self._global_spec_idx


def write_mzpeak_file(
    records: Iterable[SpectrumRecord],
    output_path: str | Path,
    source_file: SourceFileMetadata,
    run_name: str,
    task_id: str | None = None,
    compression: str = "zstd",
    compression_level: int = 3,
    temp_dir: str | Path | None = None,
) -> int:
    """Stream spectra from one run into a conformant ``.mzpeak``.

    Profile spectra (``MS:1000128``) are written to
    ``spectra_data.parquet`` and centroid spectra (``MS:1000127``) to
    ``spectra_peaks.parquet`` using mzPeak v0.9.0 point layout sorted
    by ``(spectrum_index, mz)`` in bounded O(row group) memory.

    Parameters
    ----------
    records : iterable of SpectrumRecord
        Extracted MS1/MS2 spectra for a single run.
    output_path : str or Path
        Destination ``.mzpeak`` ZIP64 archive path.
    source_file : SourceFileMetadata
        Metadata describing the original run file.
    run_name : str
        Identifier for the logical ``metadata.run.id`` field.
    task_id : str, optional
        Optional MassIVE-KB task identifier recorded in processing meta.
    compression : str, default='zstd'
        Inner Parquet compression codec (outer ZIP is always stored).
    compression_level : int, default=3
        Inner Parquet Zstd compression level.

    Returns
    -------
    int
        Number of spectra written.
    """
    with MzPeakBatchWriter(
        output_path,
        run_name=run_name,
        task_id=task_id,
        compression=compression,
        compression_level=compression_level,
        temp_dir=temp_dir,
    ) as writer:
        writer.add_run(records, source_file=source_file)
    return writer.close()


def _remap_source_file_array(
    arr: pa.Array,
    remap: dict[str, str],
) -> pa.Array:
    if len(arr) == 0:
        return arr
    # Vectorized dictionary remap validates every non-null sf_id.
    encoded = arr.dictionary_encode()
    dict_vals = encoded.dictionary.to_pylist()
    mapped_vals: list[str | None] = []
    for val in dict_vals:
        if val is None:
            mapped_vals.append(None)
        elif val in remap:
            mapped_vals.append(remap[val])
        else:
            raise ValueError(
                f"Unmapped opt_source_file_id {val!r} absent from "
                "mzpeak_index.json source_files"
            )
    if all(
        old == new for old, new in zip(dict_vals, mapped_vals, strict=True)
    ):
        return arr
    if len(mapped_vals) == 1 and mapped_vals[0] is not None:
        return pa.repeat(
            pa.scalar(mapped_vals[0], type=pa.large_string()),
            len(arr),
        )
    remapped_dict = pa.array(mapped_vals, type=pa.large_string())
    return pc.call_function("take", [remapped_dict, encoded.indices])


def _remap_unpublished_usi_array(
    arr: pa.Array,
    remap: dict[str, str],
) -> pa.Array:
    """Update unpublished ``USI000000:<old_sf_id>`` references."""
    if len(arr) == 0 or not remap or all(k == v for k, v in remap.items()):
        return arr
    # Fast C++ check avoids Python strings for published runs.
    matches = pc.call_function(
        "starts_with",
        [arr],
        options=pc.MatchSubstringOptions("mzspec:USI000000:"),
    )
    if not bool(pc.call_function("any", [matches]).as_py()):
        return arr

    out: list[str | None] = []
    changed = False
    for val in arr.to_pylist():
        if val is not None and val.startswith("mzspec:USI000000:"):
            parts = val.split(":", 3)
            if len(parts) >= 4 and parts[2] in remap:
                out.append(f"mzspec:USI000000:{remap[parts[2]]}:{parts[3]}")
                changed = True
                continue
        out.append(val)
    return pa.array(out, type=pa.large_string()) if changed else arr


def _shift_uint64_column(arr: pa.Array, offset: int) -> pa.Array:
    if offset == 0:
        return arr
    return pc.call_function("add", [arr, pa.scalar(offset, type=pa.uint64())])


def _shift_signal_batch(
    batch: pa.RecordBatch,
    spec_offset: int,
) -> pa.RecordBatch:
    if spec_offset == 0:
        return pa.RecordBatch.from_arrays(
            batch.columns, schema=SIGNAL_POINT_SCHEMA
        )
    pt = batch.column("point")
    shifted_idx = _shift_uint64_column(pt.field("spectrum_index"), spec_offset)
    shifted_pt = pa.StructArray.from_arrays(
        [shifted_idx, pt.field("mz"), pt.field("intensity")],
        fields=list(POINT_STRUCT_TYPE),
    )
    return pa.RecordBatch.from_arrays([shifted_pt], schema=SIGNAL_POINT_SCHEMA)


def _stream_parquet_batches(
    zf: zipfile.ZipFile,
    member_name: str,
) -> Generator[pa.RecordBatch, None, None]:
    """Stream bounded Arrow RecordBatches from a stored ZIP Parquet."""
    with zf.open(member_name, "r") as member_handle:
        pf = pq.ParquetFile(member_handle)
        yield from pf.iter_batches(batch_size=_READ_BATCH_ROWS)


def _stream_signal_member(
    zf: zipfile.ZipFile,
    member_name: str,
    coalescer: _RowGroupCoalescer,
    spec_offset: int,
) -> None:
    for batch in _stream_parquet_batches(zf, member_name):
        if batch.num_rows == 0:
            continue
        coalescer.append(_shift_signal_batch(batch, spec_offset))


def merge_mzpeak_files(
    input_paths: Sequence[str | Path],
    output_path: str | Path,
    task_id: str = "unknown",
    run_id: str | None = None,
    ms1_flanking_scans: int = 0,
    ms1_rt_window_sec: float | None = None,
    compression: str = "zstd",
    compression_level: int = 3,
    metadata_row_group_rows: int = _METADATA_ROW_GROUP_ROWS,
    signal_row_group_points: int = _SIGNAL_ROW_GROUP_POINTS,
    temp_dir: str | Path | None = None,
) -> int:
    """Stream-merge per-run or batch ``.mzpeak`` files into one archive.

    Streams bounded batches directly from stored ZIP64 archives and
    coalesces output into uniform Parquet row groups (eliminating
    per-run tiny-row-group bloat at tens of thousands of runs), staging
    temporary Parquet files alongside ``output_path`` and hashing
    SHA-512 in a single ZIP-packing pass.

    Parameters
    ----------
    input_paths : sequence of str or Path
        Per-run or batch ``.mzpeak`` archives to combine.
    output_path : str or Path
        Destination multi-source ``.mzpeak`` ZIP64 archive path.
    task_id : str, default='unknown'
        MassIVE-KB task identifier for run metadata.
    ms1_flanking_scans : int, default=0
        Recorded in ``data_processing_method_list`` provenance params.
    ms1_rt_window_sec : float or None, default=None
        Recorded in ``data_processing_method_list`` provenance params.
    compression : str, default='zstd'
        Inner Parquet compression codec.
    compression_level : int, default=3
        Inner Parquet Zstd compression level.
    metadata_row_group_rows : int, default=65536
        Target coalesced row-group size for metadata tables.
    signal_row_group_points : int, default=1048576
        Target coalesced row-group size for signal point tables.

    Returns
    -------
    int
        Total number of spectra written to the combined archive.
    """
    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    effective_run_id = run_id or f"massivekb_{task_id}"
    stage_root = Path(temp_dir) if temp_dir is not None else out_path.parent
    stage_root.mkdir(parents=True, exist_ok=True)
    sorted_paths = sorted(
        (Path(p) for p in input_paths), key=lambda p: (p.name, str(p))
    )

    source_files: list[dict[str, Any]] = []
    sf_counter = 0
    spec_offset = 0
    scan_offset = 0
    sel_ion_offset = 0
    has_ms1 = False
    has_ms2 = False

    with tempfile.TemporaryDirectory(
        dir=stage_root, prefix=".mzpeak_merge_"
    ) as tmpdir_str:
        tmpdir = Path(tmpdir_str)
        spec_meta_path = tmpdir / "spectra_metadata.parquet"
        scans_path = tmpdir / "spectra_metadata_scans.parquet"
        prec_path = tmpdir / "spectra_metadata_precursors.parquet"
        sel_path = tmpdir / "spectra_metadata_selected_ions.parquet"
        peaks_path = tmpdir / "spectra_peaks.parquet"
        data_path = tmpdir / "spectra_data.parquet"

        writer_kw: dict[str, Any] = {
            "compression": compression,
            "compression_level": compression_level,
            "write_page_index": True,
        }

        with (
            pq.ParquetWriter(
                spec_meta_path, SPECTRA_METADATA_SCHEMA, **writer_kw
            ) as spec_w,
            pq.ParquetWriter(
                scans_path, SPECTRA_SCANS_SCHEMA, **writer_kw
            ) as scan_w,
            pq.ParquetWriter(
                prec_path, SPECTRA_PRECURSORS_SCHEMA, **writer_kw
            ) as prec_w,
            pq.ParquetWriter(
                sel_path, SPECTRA_SELECTED_IONS_SCHEMA, **writer_kw
            ) as sel_w,
            pq.ParquetWriter(
                peaks_path,
                SIGNAL_POINT_SCHEMA,
                use_dictionary=["point.spectrum_index"],
                use_byte_stream_split=["point.mz", "point.intensity"],
                **writer_kw,
            ) as peaks_w,
            pq.ParquetWriter(
                data_path,
                SIGNAL_POINT_SCHEMA,
                use_dictionary=["point.spectrum_index"],
                use_byte_stream_split=["point.mz", "point.intensity"],
                **writer_kw,
            ) as data_w,
        ):
            spec_c = _RowGroupCoalescer(
                spec_w, SPECTRA_METADATA_SCHEMA, metadata_row_group_rows
            )
            scan_c = _RowGroupCoalescer(
                scan_w, SPECTRA_SCANS_SCHEMA, metadata_row_group_rows
            )
            prec_c = _RowGroupCoalescer(
                prec_w, SPECTRA_PRECURSORS_SCHEMA, metadata_row_group_rows
            )
            sel_c = _RowGroupCoalescer(
                sel_w, SPECTRA_SELECTED_IONS_SCHEMA, metadata_row_group_rows
            )
            peaks_c = _RowGroupCoalescer(
                peaks_w, SIGNAL_POINT_SCHEMA, signal_row_group_points
            )
            data_c = _RowGroupCoalescer(
                data_w, SIGNAL_POINT_SCHEMA, signal_row_group_points
            )

            peak_spec_count = 0
            data_spec_count = 0
            num_peaks_col = SPECTRA_METADATA_SCHEMA.get_field_index(
                "number_of_peaks"
            )
            num_pts_col = SPECTRA_METADATA_SCHEMA.get_field_index(
                "number_of_data_points"
            )
            zero_u64 = pa.scalar(0, type=pa.uint64())

            for path in sorted_paths:
                with zipfile.ZipFile(path, "r") as zf:
                    idx_doc = json.loads(
                        zf.read("mzpeak_index.json").decode("utf-8")
                    )
                    member_names = set(zf.namelist())

                    # 1. spectra_metadata.parquet (single open)
                    run_spec_count = 0
                    with zf.open("spectra_metadata.parquet", "r") as mh:
                        pf_meta = pq.ParquetFile(mh)
                        if pf_meta.metadata.num_rows == 0:
                            continue

                        sf_remap: dict[str, str] = {}
                        for sf in idx_doc["metadata"]["file_description"][
                            "source_files"
                        ]:
                            sf_counter += 1
                            new_id = f"sf_{sf_counter:06d}"
                            sf_remap[sf["id"]] = new_id
                            cloned = dict(sf)
                            cloned["id"] = new_id
                            source_files.append(cloned)

                        in_contents = {
                            c.get("accession")
                            for c in idx_doc["metadata"][
                                "file_description"
                            ].get("contents", [])
                        }
                        has_ms1 = has_ms1 or ("MS:1000579" in in_contents)
                        has_ms2 = has_ms2 or ("MS:1000580" in in_contents)

                        for batch in pf_meta.iter_batches(
                            batch_size=_READ_BATCH_ROWS
                        ):
                            cols = list(batch.columns)
                            peak_spec_count += int(
                                pc.call_function(
                                    "sum",
                                    [
                                        pc.call_function(
                                            "greater",
                                            [cols[num_peaks_col], zero_u64],
                                        )
                                    ],
                                ).as_py()
                                or 0
                            )
                            data_spec_count += int(
                                pc.call_function(
                                    "sum",
                                    [
                                        pc.call_function(
                                            "greater",
                                            [cols[num_pts_col], zero_u64],
                                        )
                                    ],
                                ).as_py()
                                or 0
                            )
                            cols[_SPEC_IDX_COL] = _shift_uint64_column(
                                cols[_SPEC_IDX_COL], spec_offset
                            )
                            cols[_SPEC_SF_COL] = _remap_source_file_array(
                                cols[_SPEC_SF_COL], sf_remap
                            )
                            spec_c.append(
                                pa.RecordBatch.from_arrays(
                                    cols, schema=SPECTRA_METADATA_SCHEMA
                                )
                            )
                            run_spec_count += batch.num_rows

                    # 2. spectra_metadata_scans.parquet
                    run_scan_count = 0
                    if "spectra_metadata_scans.parquet" in member_names:
                        for batch in _stream_parquet_batches(
                            zf, "spectra_metadata_scans.parquet"
                        ):
                            cols = list(batch.columns)
                            cols[_SCAN_SRC_COL] = _shift_uint64_column(
                                cols[_SCAN_SRC_COL], spec_offset
                            )
                            cols[_SCAN_IDX_COL] = _shift_uint64_column(
                                cols[_SCAN_IDX_COL], scan_offset
                            )
                            cols[_SCAN_SF_COL] = _remap_source_file_array(
                                cols[_SCAN_SF_COL], sf_remap
                            )
                            cols[_SCAN_REF_COL] = _remap_unpublished_usi_array(
                                cols[_SCAN_REF_COL], sf_remap
                            )
                            scan_c.append(
                                pa.RecordBatch.from_arrays(
                                    cols, schema=SPECTRA_SCANS_SCHEMA
                                )
                            )
                            run_scan_count += batch.num_rows

                    # 3. spectra_metadata_precursors.parquet
                    if "spectra_metadata_precursors.parquet" in member_names:
                        for batch in _stream_parquet_batches(
                            zf, "spectra_metadata_precursors.parquet"
                        ):
                            cols = list(batch.columns)
                            cols[_PREC_SRC_COL] = _shift_uint64_column(
                                cols[_PREC_SRC_COL], spec_offset
                            )
                            cols[_PREC_PRE_COL] = _shift_uint64_column(
                                cols[_PREC_PRE_COL], spec_offset
                            )
                            cols[_PREC_ID_COL] = _remap_unpublished_usi_array(
                                cols[_PREC_ID_COL], sf_remap
                            )
                            prec_c.append(
                                pa.RecordBatch.from_arrays(
                                    cols, schema=SPECTRA_PRECURSORS_SCHEMA
                                )
                            )

                    # 4. spectra_metadata_selected_ions.parquet
                    run_sel_count = 0
                    if (
                        "spectra_metadata_selected_ions.parquet"
                        in member_names
                    ):
                        for batch in _stream_parquet_batches(
                            zf, "spectra_metadata_selected_ions.parquet"
                        ):
                            cols = list(batch.columns)
                            cols[_SEL_SRC_COL] = _shift_uint64_column(
                                cols[_SEL_SRC_COL], spec_offset
                            )
                            cols[_SEL_PRE_COL] = _shift_uint64_column(
                                cols[_SEL_PRE_COL], spec_offset
                            )
                            cols[_SEL_IDX_COL] = _shift_uint64_column(
                                cols[_SEL_IDX_COL], sel_ion_offset
                            )
                            sel_c.append(
                                pa.RecordBatch.from_arrays(
                                    cols,
                                    schema=SPECTRA_SELECTED_IONS_SCHEMA,
                                )
                            )
                            run_sel_count += batch.num_rows

                    # 5-6. Signal tables (centroid peaks & profile data)
                    if "spectra_peaks.parquet" in member_names:
                        _stream_signal_member(
                            zf, "spectra_peaks.parquet", peaks_c, spec_offset
                        )
                    if "spectra_data.parquet" in member_names:
                        _stream_signal_member(
                            zf, "spectra_data.parquet", data_c, spec_offset
                        )

                    spec_offset += run_spec_count
                    scan_offset += run_scan_count
                    sel_ion_offset += run_sel_count

            spec_c.flush()
            scan_c.flush()
            prec_c.flush()
            sel_c.flush()
            peaks_c.flush()
            data_c.flush()

            peak_rows_written = peaks_c.total_rows
            data_rows_written = data_c.total_rows
            peaks_w.add_key_value_metadata(
                signal_footer_metadata(peak_spec_count, peak_rows_written)
            )
            data_w.add_key_value_metadata(
                signal_footer_metadata(data_spec_count, data_rows_written)
            )

        if not source_files:
            source_files.append(_synthetic_empty_source_file(effective_run_id))

        members: list[tuple[Path, str, str, str, list[dict[str, Any]]]] = []
        if peak_rows_written > 0:
            members.append(
                (peaks_path, "spectra_peaks.parquet", "spectrum", "peaks", [])
            )
        if data_rows_written > 0:
            members.append(
                (
                    data_path,
                    "spectra_data.parquet",
                    "spectrum",
                    "data_arrays",
                    [],
                )
            )
        members.extend(
            [
                (
                    spec_meta_path,
                    "spectra_metadata.parquet",
                    "spectrum",
                    "metadata",
                    SPECTRA_METADATA_COLUMN_MAPPING,
                ),
                (
                    scans_path,
                    "spectra_metadata_scans.parquet",
                    "spectrum",
                    "scans",
                    SCANS_COLUMN_MAPPING,
                ),
                (
                    prec_path,
                    "spectra_metadata_precursors.parquet",
                    "spectrum",
                    "precursors",
                    PRECURSORS_COLUMN_MAPPING,
                ),
                (
                    sel_path,
                    "spectra_metadata_selected_ions.parquet",
                    "spectrum",
                    "selected_ions",
                    SELECTED_IONS_COLUMN_MAPPING,
                ),
            ]
        )

        extra_dp: list[dict[str, Any]] = [
            {
                "name": "MassIVE-KB task_id",
                "accession": None,
                "value": task_id,
            },
            {
                "name": "ms1_flanking_scans",
                "accession": None,
                "value": ms1_flanking_scans,
            },
        ]
        if ms1_rt_window_sec is not None:
            extra_dp.append(
                {
                    "name": "ms1_rt_window_sec",
                    "accession": None,
                    "value": ms1_rt_window_sec,
                }
            )

        index_meta = _build_index_metadata(
            run_id=effective_run_id,
            source_files=source_files,
            has_ms1=has_ms1,
            has_ms2=has_ms2,
            extra_dp_params=extra_dp,
        )
        _pack_zip_archive(out_path, members, index_meta)

    return spec_offset
