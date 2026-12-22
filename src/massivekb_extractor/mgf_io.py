"""Streaming MGF spectrum writer and deterministic merger."""

from __future__ import annotations

import shutil
import uuid
from collections.abc import Iterable, Iterator, Sequence
from pathlib import Path
from typing import Any

from pyteomics import mgf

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
