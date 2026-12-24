"""Streaming MGF spectrum writer, merger, and splitter I/O."""

from __future__ import annotations

import shutil
import uuid
from collections.abc import Iterable, Iterator, Mapping, Sequence
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path
from typing import Any, BinaryIO

import numpy as np
from pyteomics import auxiliary, mgf

from massivekb_extractor.ms_extract import SpectrumRecord


def _record_to_mgf_dict(record: SpectrumRecord) -> dict[str, Any]:
    scan_label = (
        record.scan_number
        if record.scan_number is not None
        else record.native_id
    )
    title = (
        record.usi
        if record.usi is not None
        else f"{record.run_id}:scan:{scan_label}"
    )
    params: dict[str, Any] = {"title": title}
    if record.retention_time_sec is not None:
        params["rtinseconds"] = record.retention_time_sec
    if record.precursor_mz is not None:
        if record.precursor_intensity is not None:
            params["pepmass"] = (
                record.precursor_mz,
                record.precursor_intensity,
            )
        else:
            params["pepmass"] = (record.precursor_mz,)
    if record.precursor_charge:
        z = abs(int(record.precursor_charge))
        sign = "-" if record.polarity == -1 else "+"
        params["charge"] = f"{z}{sign}"
    if record.annotation:
        params["seq"] = record.annotation

    return {
        "m/z array": record.mz_array,
        "intensity array": record.intensity_array,
        "params": params,
    }


def write_mgf_file(
    records: Iterable[SpectrumRecord],
    output_path: str | Path,
    fragment_format: str = "%.6f %.6g",
    *,
    append: bool = False,
) -> int:
    """Stream MS2 ``SpectrumRecord`` entries to an MGF via pyteomics.

    MGF only supports MS2+ spectra; MS1 records in ``records`` are
    skipped automatically without materializing all spectra in memory.

    Parameters
    ----------
    records : iterable of SpectrumRecord
        Extracted spectra (MS1 records are ignored).
    output_path : str or Path
        Destination ``.mgf`` file path.
    fragment_format : str, default='%.6f %.6g'
        ``printf``-style format for ``m/z intensity`` peak lines.
        Preserves sub-ppm m/z precision and low-abundance intensities.
    append : bool, default=False
        If True, append to an existing MGF file instead of overwriting.

    Returns
    -------
    int
        Number of MS2 spectra written.
    """
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    count = 0

    def _iter_ms2_dicts() -> Iterator[dict[str, Any]]:
        nonlocal count
        for rec in records:
            if rec.ms_level >= 2:
                count += 1
                yield _record_to_mgf_dict(rec)

    tmp_path = out.with_name(f".{out.name}.{uuid.uuid4().hex}.part")
    try:
        with tmp_path.open("w", encoding="utf-8") as handle:
            mgf.write(
                _iter_ms2_dicts(),
                handle,
                fragment_format=fragment_format,
                use_numpy=True,
            )
        if append:
            if count > 0:
                with (
                    tmp_path.open("rb") as src_fh,
                    out.open("ab") as dst_fh,
                ):
                    shutil.copyfileobj(src_fh, dst_fh, length=1024 * 1024)
            tmp_path.unlink(missing_ok=True)
        else:
            tmp_path.replace(out)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise
    return count


def merge_mgf_files(
    input_paths: Sequence[str | Path],
    output_path: str | Path,
) -> int:
    """Deterministically concatenate MGF files with newline separation.

    Parameters
    ----------
    input_paths : sequence of str or Path
        Per-run or batch MGF files to combine.
    output_path : str or Path
        Destination combined ``.mgf`` file.

    Returns
    -------
    int
        Number of non-empty input MGF files merged.
    """
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    sorted_paths = sorted(
        (Path(p) for p in input_paths), key=lambda p: (p.name, str(p))
    )

    merged_count = 0
    tmp_path = out.with_name(f".{out.name}.{uuid.uuid4().hex}.part")
    try:
        with tmp_path.open("wb") as out_handle:
            for path in sorted_paths:
                if path.stat().st_size == 0:
                    continue
                with path.open("rb") as in_handle:
                    shutil.copyfileobj(
                        in_handle, out_handle, length=1024 * 1024
                    )
                    # Ensure a trailing newline between merged files.
                    in_handle.seek(-1, 2)
                    if in_handle.read(1) != b"\n":
                        out_handle.write(b"\n")
                merged_count += 1
        tmp_path.replace(out)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise
    return merged_count


@dataclass(frozen=True)
class MgfFileScan:
    """Lightweight per-spectrum metadata scanned from an MGF file.

    Attributes
    ----------
    path : Path
        Scanned ``.mgf`` file path.
    num_spectra : int
        Number of ``BEGIN IONS``..``END IONS`` blocks found.
    annotations : list of str or None
        Per-spectrum ``SEQ=`` header value, or ``None`` if absent/empty.
    charges : list of int or None
        Per-spectrum signed precursor charge from ``CHARGE=``, or
        ``None`` if absent, zero, ambiguous, or unparseable.
    """

    path: Path
    num_spectra: int
    annotations: list[str | None]
    charges: list[int | None]


def _is_begin_ions(line: bytes) -> bool:
    return line == b"BEGIN IONS\n" or line.strip() == b"BEGIN IONS"


def _is_end_ions(line: bytes) -> bool:
    return line == b"END IONS\n" or line.strip() == b"END IONS"


def _parse_mgf_charge(
    raw_val: bytes,
    cache: dict[bytes, int | None],
) -> int | None:
    if raw_val in cache:
        return cache[raw_val]
    result: int | None = None
    text = raw_val.decode("utf-8", errors="replace").strip()
    if text:
        try:
            parsed = mgf.MGFBase.parse_precursor_charge(text, list_only=True)
        except (auxiliary.PyteomicsError, ValueError):
            parsed = []
        if len(parsed) == 1:
            z = int(parsed[0])
            if z != 0:
                result = z
    cache[raw_val] = result
    return result


def scan_mgf_metadata(path: str | Path) -> MgfFileScan:
    """Scan ``SEQ=`` and ``CHARGE=`` headers from an MGF file.

    Streams in binary mode without parsing peak lists so peak memory
    remains proportional to spectrum count only.

    Parameters
    ----------
    path : str or Path
        Input ``.mgf`` file path.

    Returns
    -------
    MgfFileScan
        Scanned annotations and charges in spectrum order.

    Raises
    ------
    ValueError
        If ``BEGIN IONS``/``END IONS`` framing is malformed.
    """
    src_path = Path(path)
    annotations: list[str | None] = []
    charges: list[int | None] = []
    charge_cache: dict[bytes, int | None] = {}
    in_ions = False
    cur_seq: str | None = None
    cur_charge: int | None = None

    with src_path.open("rb") as handle:
        for line_no, line in enumerate(handle, start=1):
            if not in_ions:
                if _is_begin_ions(line):
                    in_ions = True
                    cur_seq = None
                    cur_charge = None
                elif _is_end_ions(line):
                    raise ValueError(
                        f"Unexpected END IONS in {src_path}:{line_no}"
                    )
                continue

            if _is_end_ions(line):
                annotations.append(cur_seq)
                charges.append(cur_charge)
                in_ions = False
            elif _is_begin_ions(line):
                raise ValueError(f"Nested BEGIN IONS in {src_path}:{line_no}")
            elif b"=" in line:
                raw_key, _, raw_val = line.partition(b"=")
                key = raw_key.strip().lower()
                if key == b"seq":
                    val = raw_val.decode("utf-8", errors="replace").strip()
                    cur_seq = val or None
                elif key == b"charge":
                    cur_charge = _parse_mgf_charge(
                        raw_val.strip(), charge_cache
                    )

    if in_ions:
        raise ValueError(f"Unclosed BEGIN IONS block at EOF in {src_path}")

    return MgfFileScan(
        path=src_path,
        num_spectra=len(annotations),
        annotations=annotations,
        charges=charges,
    )


def partition_mgf_files(
    input_paths: Sequence[str | Path],
    split_assignments: Sequence[np.ndarray],
    output_paths: Mapping[int, str | Path],
) -> dict[int, int]:
    """Stream raw MGF spectrum blocks into per-split output files.

    Copies ``BEGIN IONS``..``END IONS`` blocks verbatim in a single
    streaming pass using sibling temporary files and atomic renames.

    Parameters
    ----------
    input_paths : sequence of str or Path
        Input ``.mgf`` paths paired with ``split_assignments``.
    split_assignments : sequence of np.ndarray
        Per-file 1D integer arrays assigning each spectrum to a key in
        ``output_paths``.
    output_paths : mapping of int to str or Path
        Destination ``.mgf`` path for each active split ID.

    Returns
    -------
    dict of int to int
        Number of spectra written per split ID.

    Raises
    ------
    ValueError
        If ``output_paths`` is empty, input/assignment counts disagree,
        an assignment array is not a 1D integer array, a split ID is
        not in ``output_paths``, or MGF framing is invalid.
    """
    if not output_paths:
        raise ValueError("output_paths must not be empty")
    if len(input_paths) != len(split_assignments):
        raise ValueError(
            "input_paths and split_assignments must have equal length"
        )

    assignments: list[np.ndarray] = []
    for idx, raw_assign in enumerate(split_assignments):
        arr = np.asarray(raw_assign)
        if arr.ndim != 1 or not np.issubdtype(arr.dtype, np.integer):
            raise ValueError(
                f"split_assignments[{idx}] must be a 1D integer array "
                f"(got ndim={arr.ndim}, dtype={arr.dtype})"
            )
        assignments.append(arr)

    dst_paths = {sid: Path(p) for sid, p in output_paths.items()}
    tmp_paths: dict[int, Path] = {}
    handles: dict[int, BinaryIO] = {}
    counts: dict[int, int] = dict.fromkeys(dst_paths, 0)

    try:
        with ExitStack() as stack:
            for sid, dst in dst_paths.items():
                dst.parent.mkdir(parents=True, exist_ok=True)
                tmp = dst.with_name(f".{dst.name}.{uuid.uuid4().hex}.part")
                tmp_paths[sid] = tmp
                handles[sid] = stack.enter_context(tmp.open("wb"))

            for raw_path, assign in zip(input_paths, assignments, strict=True):
                src_path = Path(raw_path)
                expected = len(assign)
                spec_idx = 0
                active_fh: BinaryIO | None = None

                with src_path.open("rb") as src_fh:
                    for line_no, line in enumerate(src_fh, start=1):
                        if active_fh is None:
                            if _is_begin_ions(line):
                                if spec_idx >= expected:
                                    raise ValueError(
                                        f"Input {src_path} spectrum count "
                                        f"exceeds assignments ({expected})"
                                    )
                                sid = int(assign[spec_idx])
                                active_fh = handles.get(sid)
                                if active_fh is None:
                                    raise ValueError(
                                        f"Unknown split ID {sid} for "
                                        f"{src_path} spectrum {spec_idx}"
                                    )
                                counts[sid] += 1
                                spec_idx += 1
                                active_fh.write(line)
                            elif _is_end_ions(line):
                                raise ValueError(
                                    f"Unexpected END IONS in "
                                    f"{src_path}:{line_no}"
                                )
                        else:
                            if _is_begin_ions(line):
                                raise ValueError(
                                    f"Nested BEGIN IONS in "
                                    f"{src_path}:{line_no}"
                                )
                            active_fh.write(line)
                            if _is_end_ions(line):
                                if not line.endswith(b"\n"):
                                    active_fh.write(b"\n")
                                active_fh.write(b"\n")
                                active_fh = None

                if active_fh is not None:
                    raise ValueError(
                        f"Unclosed BEGIN IONS block at EOF in {src_path}"
                    )
                if spec_idx != expected:
                    raise ValueError(
                        f"Input {src_path} spectrum count ({spec_idx}) "
                        f"does not match assignments ({expected})"
                    )

        for sid, tmp in tmp_paths.items():
            tmp.replace(dst_paths[sid])
    except BaseException:
        for tmp in tmp_paths.values():
            tmp.unlink(missing_ok=True)
        raise

    return counts
