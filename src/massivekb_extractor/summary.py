"""Pure-channel processing summary and failed-run report generator."""

from __future__ import annotations

import csv
import datetime
import json
import logging
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class SummaryReport:
    """Aggregate run-level and spectrum-level processing counts.

    Attributes
    ----------
    task_id : str
        MassIVE-KB task identifier.
    total_runs : int
        Total number of runs listed in ``manifest.tsv``.
    succeeded_runs : int
        Number of runs that completed extraction successfully.
    failed_runs : int
        Number of runs that failed or crashed without succeeding.
    total_ms2 : int
        Total extracted MS2+ spectra across all succeeded runs.
    total_ms1 : int
        Total extracted flanking MS1 spectra across all succeeded runs.
    total_spectra : int
        Combined total spectra extracted across all succeeded runs.
    total_target_psms : int, default=0
        Total requested PSM rows summed across ``manifest.tsv``.
    """

    task_id: str
    total_runs: int
    succeeded_runs: int
    failed_runs: int
    total_ms2: int
    total_ms1: int
    total_spectra: int
    total_target_psms: int = 0


def _load_manifest(
    manifest_path: Path,
) -> list[tuple[str, str, str, int]]:
    """Load ``(group_id, batch_id, filename, spectra_count)`` rows."""
    entries: list[tuple[str, str, str, int]] = []
    with manifest_path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        for row in reader:
            gid = (row.get("group_id") or "").strip()
            bid = (row.get("batch_id") or gid).strip()
            fname = (row.get("filename") or "").strip()
            if not gid:
                continue
            count = int(row.get("spectra_count") or 0)
            entries.append((gid, bid, fname, count))
    entries.sort(key=lambda item: item[0])
    return entries


def _load_trace_errors(trace_path: Path | None) -> dict[str, str]:
    """Read optional error messages from Nextflow trace workdirs."""
    if trace_path is None or not trace_path.is_file():
        return {}
    errors: dict[str, str] = {}
    with trace_path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        for row in reader:
            status = (row.get("status") or "").upper()
            if status not in ("FAILED", "ABORTED"):
                continue
            tag = (row.get("tag") or "").strip()
            workdir = (row.get("workdir") or "").strip()
            if not tag or not workdir:
                continue
            if "://" in workdir:
                exit_code = (row.get("exit") or "?").strip()
                errors[tag] = (
                    f"Task failed in remote workdir {workdir} "
                    f"(exit {exit_code})"
                )
                continue
            err_json = Path(workdir) / ".extractor_error.json"
            if err_json.is_file():
                try:
                    data = json.loads(err_json.read_text(encoding="utf-8"))
                    msg = str(data.get("error_message", "")).strip()
                    if msg:
                        errors[tag] = msg
                        continue
                except (OSError, ValueError):
                    pass
            cmd_err = Path(workdir) / ".command.err"
            if cmd_err.is_file():
                try:
                    tail = cmd_err.read_text(
                        encoding="utf-8", errors="replace"
                    ).strip()
                    if tail:
                        errors[tag] = tail.splitlines()[-1]
                except OSError:
                    pass
    return errors


def _ingest_stats_files(
    stats_paths: Sequence[str | Path],
) -> tuple[
    dict[str, dict[str, Any]],
    dict[str, dict[str, Any]],
    dict[str, str],
    dict[str, str],
]:
    """Parse single-run and batch ``*.stats.json`` payloads.

    Returns ``(ok_by_gid, ok_by_file, err_by_gid, err_by_file)``.
    """
    ok_by_gid: dict[str, dict[str, Any]] = {}
    ok_by_file: dict[str, dict[str, Any]] = {}
    err_by_gid: dict[str, str] = {}
    err_by_file: dict[str, str] = {}

    for raw_path in stats_paths:
        path = Path(raw_path)
        if not path.is_file():
            continue
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            logger.warning("Skipping unreadable stats file %s: %s", path, exc)
            continue
        if not isinstance(data, dict):
            logger.warning("Skipping non-object stats file %s", path)
            continue

        # Batch payload: {"batch_id": ..., "runs": [...]}
        if isinstance(data.get("runs"), list):
            for run_item in data["runs"]:
                gid = str(run_item.get("group_id") or "")
                fname = str(run_item.get("filename") or "")
                status = str(run_item.get("status") or "ok").lower()
                if status == "ok":
                    if gid:
                        ok_by_gid[gid] = run_item
                    if fname:
                        ok_by_file[fname] = run_item
                else:
                    msg = str(run_item.get("error_message") or "").strip()
                    if msg:
                        if gid:
                            err_by_gid[gid] = msg
                        if fname:
                            err_by_file[fname] = msg
            continue

        # Legacy single-run payload.
        gid = str(
            data.get("group_id") or path.name.removesuffix(".stats.json")
        )
        fname = str(data.get("filename") or "")
        ok_by_gid[gid] = data
        if fname:
            ok_by_file[fname] = data

    return ok_by_gid, ok_by_file, err_by_gid, err_by_file


def _format_task_id_line(task_id: str) -> str:
    """Format single or comma-separated task IDs for the summary."""
    parts = [part.strip() for part in task_id.split(",") if part.strip()]
    if len(parts) > 1:
        return f"Task IDs: {', '.join(parts)}"
    return f"Task ID: {task_id}"


def _load_combine_stats_lines(
    combine_stats_path: Path | None,
) -> list[str]:
    """Format optional metadata-combination stats for the summary."""
    if combine_stats_path is None or not combine_stats_path.is_file():
        return []
    try:
        data = json.loads(combine_stats_path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        logger.warning(
            "Skipping unreadable combine stats file %s: %s",
            combine_stats_path,
            exc,
        )
        return []
    if not isinstance(data, dict):
        logger.warning(
            "Skipping non-object combine stats file %s", combine_stats_path
        )
        return []
    try:
        raw_sources = data["sources"]
        if not isinstance(raw_sources, list):
            raise TypeError("sources must be a list")
        source_labels: list[str] = []
        source_counts: list[str] = []
        for entry in raw_sources:
            if not isinstance(entry, dict):
                raise TypeError("source entries must be objects")
            lbl = str(entry["label"])
            cnt = int(entry["input_rows"])
            source_labels.append(lbl)
            source_counts.append(f"{lbl}={cnt}")
        total_in = int(data["total_input_rows"])
        retained = int(data["retained_rows"])
        retention_pct = float(data["retention_pct"])
        dups_dropped = int(data["exact_duplicate_rows_dropped"])
        conf_scans = int(data["conflicting_scans_dropped"])
        conf_rows = int(data["conflicting_rows_dropped"])
    except (KeyError, TypeError, ValueError) as exc:
        logger.warning(
            "Skipping invalid combine stats file %s: %s",
            combine_stats_path,
            exc,
        )
        return []

    return [
        "",
        "=== METADATA COMBINATION ===",
        f"Input sources: {len(source_labels)} ({', '.join(source_labels)})",
        f"Source PSMs: {', '.join(source_counts)}",
        f"Total input PSMs: {total_in}",
        f"Retained PSMs: {retained}/{total_in} ({retention_pct:.2f}%)",
        f"Exact duplicates dropped: {dups_dropped}",
        f"Conflicting scans dropped: {conf_scans} ({conf_rows} rows)",
    ]


def _load_filter_coverage_lines(
    filter_stats_path: Path | None,
) -> list[str]:
    """Format optional filtering coverage stats for the summary."""
    if filter_stats_path is None or not filter_stats_path.is_file():
        return []
    try:
        data = json.loads(filter_stats_path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        logger.warning(
            "Skipping unreadable filter stats file %s: %s",
            filter_stats_path,
            exc,
        )
        return []
    if not isinstance(data, dict):
        logger.warning(
            "Skipping non-object filter stats file %s", filter_stats_path
        )
        return []
    try:
        ds_before = data["datasets_before"]
        ds_after = data["datasets_after"]
        runs_after = data["runs_after"]
        if not (
            isinstance(ds_before, dict)
            and isinstance(ds_after, dict)
            and isinstance(runs_after, dict)
        ):
            raise TypeError("source distribution blocks must be objects")
        max_psms = int(data["max_psms_per_peptidoform"])
        psms_before = int(data["psms_before"])
        psms_after = int(data["psms_after"])
        retention_pct = float(data["psm_retention_pct"])
        unique_ions = int(data["unique_peptidoform_ions"])
        ds_covered = int(ds_after["covered_sources"])
        ds_total = int(ds_after["total_sources"])
        ds_cov_pct = float(ds_after["coverage_pct"])
        run_covered = int(runs_after["covered_sources"])
        run_total = int(runs_after["total_sources"])
        run_cov_pct = float(runs_after["coverage_pct"])
        eff_ds_before = float(ds_before["effective_count"])
        eff_ds_after = float(ds_after["effective_count"])
    except (KeyError, TypeError, ValueError) as exc:
        logger.warning(
            "Skipping invalid filter stats file %s: %s",
            filter_stats_path,
            exc,
        )
        return []

    return [
        "",
        "=== SOURCE COVERAGE (FILTERING) ===",
        f"Max PSMs per peptidoform: {max_psms}",
        f"PSMs retained: {psms_after}/{psms_before} ({retention_pct:.2f}%)",
        f"Unique peptidoform ions: {unique_ions}",
        f"Dataset coverage: {ds_covered}/{ds_total} ({ds_cov_pct:.2f}%)",
        f"Run coverage: {run_covered}/{run_total} ({run_cov_pct:.2f}%)",
        f"Effective datasets: {eff_ds_before:.2f} -> {eff_ds_after:.2f}",
    ]


def generate_summary_and_failures(
    manifest_path: str | Path,
    stats_paths: Sequence[str | Path],
    summary_path: str | Path,
    failed_csv_path: str | Path,
    task_id: str,
    trace_path: str | Path | None = None,
    filter_stats_path: str | Path | None = None,
    combine_stats_path: str | Path | None = None,
) -> SummaryReport:
    """Build ``processing_summary.txt`` and ``failed_processes.csv``.

    Determines succeeded vs. failed runs from ``manifest.tsv`` and
    per-run or per-batch ``*.stats.json`` files emitted through Nextflow
    channels. Captures both in-batch run errors and full task crashes
    (OOM/SIGKILL/transient retry exhaustion) with zero side-effect
    writes outside Nextflow task directories.

    Parameters
    ----------
    manifest_path : str or Path
        TSV with columns ``group_id``, ``filename``, ``spectra_count``
        (and optional ``batch_id``).
    stats_paths : sequence of str or Path
        Per-run or per-batch ``*.stats.json`` files.
    summary_path : str or Path
        Destination path for ``processing_summary.txt``.
    failed_csv_path : str or Path
        Destination path for ``failed_processes.csv``.
    task_id : str
        MassIVE-KB task identifier.
    trace_path : str or Path, optional
        Optional Nextflow trace TSV used to enrich failed rows from
        crashed task workdirs.
    filter_stats_path : str or Path, optional
        Optional ``source_coverage_stats.json`` emitted by
        ``filter_psms_tsv`` to append a source-coverage section.
    combine_stats_path : str or Path, optional
        Optional ``combine_metadata_stats.json`` emitted by
        ``combine_metadata_tsvs`` to append a metadata-combination
        section.

    Returns
    -------
    SummaryReport
        Aggregate counts written to the summary.
    """
    manifest_entries = _load_manifest(Path(manifest_path))
    ok_by_gid, ok_by_file, err_by_gid, err_by_file = _ingest_stats_files(
        stats_paths
    )
    trace_errors = _load_trace_errors(
        Path(trace_path) if trace_path is not None else None
    )

    total_runs = len(manifest_entries)
    total_target_psms = 0
    succeeded_runs = 0
    failed_rows: list[tuple[str, str, str, int]] = []
    total_ms2 = 0
    total_ms1 = 0
    total_spectra = 0

    for gid, bid, filename, expected_count in manifest_entries:
        total_target_psms += expected_count
        stats = ok_by_gid.get(gid) or ok_by_file.get(filename)
        if stats is not None:
            succeeded_runs += 1
            total_ms2 += int(stats.get("ms2_count", 0))
            total_ms1 += int(stats.get("ms1_count", 0))
            total_spectra += int(stats.get("total_spectra", 0))
        else:
            err_msg = (
                err_by_gid.get(gid)
                or err_by_file.get(filename)
                or trace_errors.get(bid)
                or trace_errors.get(gid)
                or "Task failed (see Nextflow workdir .command.err)"
            )
            failed_rows.append((gid, filename, err_msg, expected_count))

    failed_runs = len(failed_rows)
    success_rate = (
        (succeeded_runs * 100.0 / total_runs) if total_runs > 0 else 0.0
    )

    # Use RFC-4180 CSV so multiline/quoted error messages stay valid.
    f_path = Path(failed_csv_path)
    f_path.parent.mkdir(parents=True, exist_ok=True)
    with f_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            ["group_id", "filename", "error_message", "spectra_count"]
        )
        for row in failed_rows:
            writer.writerow(row)

    now_utc = datetime.datetime.now(datetime.UTC).strftime(
        "%Y-%m-%d %H:%M:%S UTC"
    )
    lines = [
        "=== PROCESSING SUMMARY ===",
        f"Generated on: {now_utc}",
        _format_task_id_line(task_id),
        "",
        f"Total runs: {total_runs}",
        f"Succeeded: {succeeded_runs}",
        f"Failed: {failed_runs}",
        f"Success rate: {success_rate:.2f}%",
        "",
        f"Target PSMs requested: {total_target_psms}",
        f"MS2 spectra extracted: {total_ms2}",
        f"MS1 spectra extracted: {total_ms1}",
        f"Total spectra extracted: {total_spectra}",
    ]
    if failed_rows:
        lines.append("")
        lines.append("=== FAILED RUNS ===")
        for gid, filename, _, count in failed_rows:
            lines.append(f"{gid}\t{filename}\t({count} target PSMs)")

    lines.extend(
        _load_combine_stats_lines(
            Path(combine_stats_path)
            if combine_stats_path is not None
            else None
        )
    )
    lines.extend(
        _load_filter_coverage_lines(
            Path(filter_stats_path) if filter_stats_path is not None else None
        )
    )

    s_path = Path(summary_path)
    s_path.parent.mkdir(parents=True, exist_ok=True)
    s_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    return SummaryReport(
        task_id=task_id,
        total_runs=total_runs,
        succeeded_runs=succeeded_runs,
        failed_runs=failed_runs,
        total_ms2=total_ms2,
        total_ms1=total_ms1,
        total_spectra=total_spectra,
        total_target_psms=total_target_psms,
    )
