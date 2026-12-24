"""Command-line entrypoints for the MassIVE-KB extraction pipeline."""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pyarrow as pa

from massivekb_extractor import __version__
from massivekb_extractor.filtering import DiversityWeights, filter_psms_tsv
from massivekb_extractor.ftp import (
    DEFAULT_BACKOFF_SEC,
    DEFAULT_FTP_HOST,
    DEFAULT_FTP_TIMEOUT,
    DEFAULT_MAX_RETRIES,
    DownloadResult,
    FTPDownloader,
    TransientDownloadError,
    persist_cache_sha1,
)
from massivekb_extractor.grouping import group_tsv, make_group_id
from massivekb_extractor.metadata import combine_metadata_tsvs
from massivekb_extractor.mgf_io import merge_mgf_files, write_mgf_file
from massivekb_extractor.ms_extract import (
    MS1SelectionConfig,
    detect_spectrum_format,
    iter_run_spectra,
    load_batch_psms,
)
from massivekb_extractor.mzpeak_io import (
    MzPeakBatchWriter,
    SourceFileMetadata,
    compute_file_sha1,
    merge_mzpeak_files,
)
from massivekb_extractor.proteosafe import (
    DEFAULT_HTTP_BACKOFF_SEC,
    DEFAULT_HTTP_MAX_RETRIES,
    DEFAULT_HTTP_TIMEOUT,
    DEFAULT_PROTEOSAFE_URL,
    DEFAULT_PROTEOSAFE_VIEW,
    download_proteosafe_metadata,
)
from massivekb_extractor.splitting import (
    SPLIT_NAMES,
    SplitConfig,
    split_mgf_files,
    split_mzpeak_files,
)
from massivekb_extractor.summary import generate_summary_and_failures

EXIT_PERMANENT_ERROR = 1
# EX_TEMPFAIL: triggers automatic Nextflow retry on transient failures.
EXIT_TRANSIENT_ERROR = 75

logger = logging.getLogger(__name__)


def _configure_logging() -> None:
    """Configure concise timestamped stderr logging for CLI entrypoints."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
        stream=sys.stderr,
    )


def _configure_arrow_threads() -> None:
    """Cap PyArrow CPU/IO thread pools when ``ARROW_NUM_THREADS`` is set."""
    raw = os.environ.get("ARROW_NUM_THREADS", "").strip()
    if not raw:
        return
    try:
        threads = int(raw)
    except ValueError:
        return
    if threads >= 1:
        pa.set_cpu_count(threads)
        pa.set_io_thread_count(max(1, min(threads, 4)))


def _format_download_source(
    dl: DownloadResult,
    cache_dir: Path | None,
) -> str:
    """Return a concise origin label (mirror, cache, or ftp[:root])."""
    if dl.cache_hit:
        return "cache"
    if dl.ftp_root is not None:
        return f"ftp:{dl.ftp_root}" if dl.ftp_root else "ftp"
    if cache_dir is not None and dl.local_path.resolve().is_relative_to(
        cache_dir.resolve()
    ):
        return "cache"
    return "mirror"


def _add_version_argument(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--version",
        action="version",
        version=f"%(prog)s {__version__}",
    )


def _build_download_metadata_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Download and unzip a ProteoSAFe metadata TSV archive."
    )
    _add_version_argument(parser)
    parser.add_argument("task_id", help="ProteoSAFe / MassIVE-KB task ID")
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="Destination path for the extracted metadata TSV",
    )
    parser.add_argument(
        "--base-url",
        default=DEFAULT_PROTEOSAFE_URL,
        help="ProteoSAFe DownloadResult endpoint URL",
    )
    parser.add_argument(
        "--view",
        default=DEFAULT_PROTEOSAFE_VIEW,
        help="ProteoSAFe result view parameter",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=DEFAULT_HTTP_TIMEOUT,
        help="HTTP timeout in seconds",
    )
    parser.add_argument(
        "--max-retries",
        type=int,
        default=DEFAULT_HTTP_MAX_RETRIES,
        help="Maximum HTTP retry attempts for transient failures",
    )
    parser.add_argument(
        "--backoff",
        type=float,
        default=DEFAULT_HTTP_BACKOFF_SEC,
        help="Base exponential backoff delay in seconds",
    )
    return parser


def download_metadata_main(argv: list[str] | None = None) -> int:
    """Download ProteoSAFe metadata TSV from command-line arguments."""
    _configure_logging()
    args = _build_download_metadata_parser().parse_args(argv)
    t0 = time.monotonic()
    out = download_proteosafe_metadata(
        task_id=args.task_id,
        output_path=args.output,
        base_url=args.base_url,
        view=args.view,
        timeout=args.timeout,
        max_retries=args.max_retries,
        backoff_sec=args.backoff,
    )
    elapsed = time.monotonic() - t0
    print(
        f"Downloaded metadata TSV for {args.task_id} -> {out} ({elapsed:.1f}s)"
    )
    return 0


def _build_combine_metadata_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Combine multiple MassIVE-KB metadata TSVs, deduplicating exact "
            "matches and dropping conflicting scans."
        )
    )
    _add_version_argument(parser)
    parser.add_argument(
        "tsv_files",
        nargs="+",
        type=Path,
        help="Input metadata TSV files to combine",
    )
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="Destination path for the combined metadata TSV",
    )
    parser.add_argument(
        "--source-label",
        action="append",
        default=None,
        help=(
            "Repeatable display label matching each input TSV "
            "(defaults to input file stems)"
        ),
    )
    parser.add_argument(
        "--group-column",
        default="filename",
        help="TSV column identifying LC-MS run paths",
    )
    parser.add_argument(
        "--scan-column",
        default="scan",
        help="TSV column containing integer target MS2 scan numbers",
    )
    parser.add_argument(
        "--annotation-column",
        default="annotation",
        help="Optional TSV column with peptide annotations ('' disables)",
    )
    parser.add_argument(
        "--charge-column",
        default="charge",
        help="Optional TSV column with precursor charges ('' disables)",
    )
    parser.add_argument(
        "--normalize-paths",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Normalize remote paths before matching and emission",
    )
    parser.add_argument(
        "--no-massive-path-rewrites",
        action="store_true",
        help="Disable MassIVE-KB dataset-specific FTP path rewrites",
    )
    parser.add_argument(
        "--stats-output",
        type=Path,
        default=None,
        help="Optional output path for combine_metadata_stats.json",
    )
    return parser


def combine_metadata_main(argv: list[str] | None = None) -> int:
    """Combine multiple MassIVE-KB metadata TSVs from CLI arguments."""
    _configure_logging()
    _configure_arrow_threads()
    args = _build_combine_metadata_parser().parse_args(argv)
    t0 = time.monotonic()
    report = combine_metadata_tsvs(
        tsv_paths=args.tsv_files,
        output_tsv_path=args.output,
        source_labels=args.source_label,
        group_column=args.group_column,
        scan_column=args.scan_column,
        annotation_column=args.annotation_column or None,
        charge_column=args.charge_column or None,
        normalize_paths=args.normalize_paths,
        apply_massive_quirks=not args.no_massive_path_rewrites,
        stats_json_path=args.stats_output,
    )
    elapsed = time.monotonic() - t0
    print(
        f"Combined {len(report.sources)} metadata TSVs: "
        f"{report.retained_rows}/{report.total_input_rows} PSMs retained "
        f"({report.exact_duplicate_rows_dropped} duplicates dropped, "
        f"{report.conflicting_scans_dropped} conflicting scans / "
        f"{report.conflicting_rows_dropped} rows dropped) -> "
        f"{args.output} ({elapsed:.1f}s)"
    )
    return 0


def _build_filter_psms_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Convert annotations to ProForma 2.0 and cap PSMs per "
            "peptidoform ion for maximal source diversity."
        )
    )
    _add_version_argument(parser)
    parser.add_argument("tsv_file", type=Path, help="Input metadata TSV")
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="Destination path for the filtered ProForma TSV",
    )
    parser.add_argument(
        "--max-psms-per-peptidoform",
        type=int,
        default=1,
        help="Max retained PSMs per (peptidoform, charge) ion (default: 1)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Deterministic integer seed (default: 42)",
    )
    parser.add_argument(
        "--passes",
        type=int,
        default=3,
        help="Maximum optimization passes (default: 3)",
    )
    parser.add_argument(
        "--group-column",
        default="filename",
        help="TSV column identifying LC-MS run paths",
    )
    parser.add_argument(
        "--annotation-column",
        default="annotation",
        help="TSV column containing peptide annotations",
    )
    parser.add_argument(
        "--charge-column",
        default="charge",
        help="TSV column containing precursor charge values",
    )
    parser.add_argument(
        "--normalize-paths",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Normalize remote paths before identifying runs/datasets",
    )
    parser.add_argument(
        "--no-massive-path-rewrites",
        action="store_true",
        help="Disable MassIVE-KB dataset-specific FTP path rewrites",
    )
    parser.add_argument(
        "--dataset-weight",
        type=float,
        default=2.0,
        help="Global dataset diversity weight w_dataset (default: 2.0)",
    )
    parser.add_argument(
        "--run-weight",
        type=float,
        default=1.0,
        help="Global run diversity weight w_run (default: 1.0)",
    )
    parser.add_argument(
        "--local-dataset-weight",
        type=float,
        default=2.0,
        help="Per-peptidoform dataset weight u_dataset (default: 2.0)",
    )
    parser.add_argument(
        "--local-run-weight",
        type=float,
        default=1.0,
        help="Per-peptidoform run weight u_run (default: 1.0)",
    )
    parser.add_argument(
        "--report-output",
        type=Path,
        default=None,
        help="Optional output path for source_coverage_report.txt",
    )
    parser.add_argument(
        "--stats-output",
        type=Path,
        default=None,
        help="Optional output path for source_coverage_stats.json",
    )
    return parser


def filter_psms_main(argv: list[str] | None = None) -> int:
    """Filter PSMs for maximal source diversity from CLI arguments."""
    _configure_logging()
    _configure_arrow_threads()
    args = _build_filter_psms_parser().parse_args(argv)
    t0 = time.monotonic()
    weights = DiversityWeights(
        w_dataset=args.dataset_weight,
        w_run=args.run_weight,
        u_dataset=args.local_dataset_weight,
        u_run=args.local_run_weight,
    )
    report = filter_psms_tsv(
        tsv_file_path=args.tsv_file,
        output_tsv_path=args.output,
        max_psms_per_peptidoform=args.max_psms_per_peptidoform,
        group_column=args.group_column,
        annotation_column=args.annotation_column,
        charge_column=args.charge_column,
        seed=args.seed,
        max_passes=args.passes,
        normalize_paths=args.normalize_paths,
        apply_massive_quirks=not args.no_massive_path_rewrites,
        weights=weights,
        report_path=args.report_output,
        stats_json_path=args.stats_output,
    )
    elapsed = time.monotonic() - t0
    print(
        f"Filtered {report.psms_after}/{report.psms_before} PSMs "
        f"({report.psm_retention_pct:.2f}%) across "
        f"{report.datasets_after.covered_sources}/"
        f"{report.datasets_after.total_sources} datasets "
        f"({report.runs_after.covered_sources}/"
        f"{report.runs_after.total_sources} runs) -> "
        f"{args.output} ({elapsed:.1f}s)"
    )
    return 0


def _build_group_tsv_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Partition a MassIVE-KB TSV into dataset-scoped run batches."
        )
    )
    _add_version_argument(parser)
    parser.add_argument("tsv_file", type=Path, help="Input metadata TSV")
    parser.add_argument("group_column", help="Column name to group by")
    parser.add_argument("groups_dir", type=Path, help="Output directory")
    parser.add_argument(
        "--manifest",
        type=Path,
        default=None,
        help="Optional output path for manifest.tsv",
    )
    parser.add_argument(
        "--runs-per-task",
        type=int,
        default=1,
        help="Max distinct runs from the same dataset per batch TSV",
    )
    parser.add_argument(
        "--normalize-paths",
        action="store_true",
        help="Normalize remote paths before grouping to avoid duplicates",
    )
    parser.add_argument(
        "--no-massive-path-rewrites",
        action="store_true",
        help="Disable MassIVE-KB dataset-specific FTP path rewrites",
    )
    parser.add_argument(
        "--project-columns",
        action="store_true",
        help="Emit only required PSM columns plus usi_ms_run",
    )
    parser.add_argument(
        "--scan-column",
        default="scan",
        help="TSV column containing integer target MS2 scan numbers",
    )
    parser.add_argument(
        "--annotation-column",
        default="annotation",
        help="Optional TSV column with peptide annotations ('' disables)",
    )
    parser.add_argument(
        "--charge-column",
        default="charge",
        help="Optional TSV column with fallback charges ('' disables)",
    )
    parser.add_argument(
        "--convert-proforma",
        action="store_true",
        help="Normalize peptide annotations to HUPO-PSI ProForma 2.0",
    )
    parser.add_argument(
        "--retry-failed",
        type=Path,
        default=None,
        help="Optional failed_processes.csv to extract only failed runs",
    )
    parser.add_argument(
        "--max-open-files",
        type=int,
        default=128,
        help="Maximum simultaneously open batch file handles",
    )
    return parser


def group_tsv_main(argv: list[str] | None = None) -> int:
    """Run TSV grouping and dataset batching from CLI arguments."""
    _configure_logging()
    args = _build_group_tsv_parser().parse_args(argv)
    entries = group_tsv(
        tsv_file_path=args.tsv_file,
        group_column=args.group_column,
        groups_dir=args.groups_dir,
        manifest_path=args.manifest,
        max_open_files=args.max_open_files,
        runs_per_batch=args.runs_per_task,
        normalize_paths=args.normalize_paths,
        apply_massive_quirks=not args.no_massive_path_rewrites,
        project_columns=args.project_columns,
        scan_column=args.scan_column,
        annotation_column=args.annotation_column or None,
        charge_column=args.charge_column or None,
        convert_proforma=args.convert_proforma,
        retry_failed_csv=args.retry_failed,
    )
    total_rows = sum(e.spectra_count for e in entries)
    batch_count = len({e.batch_id for e in entries})
    print(
        f"Grouped {total_rows} rows ({len(entries)} runs) from "
        f"{args.tsv_file} into {batch_count} batches in {args.groups_dir}"
    )
    return 0


def _build_extract_run_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Download one run or dataset batch and stream MS2 + flanking "
            "MS1 spectra into mzPeak or MGF."
        )
    )
    _add_version_argument(parser)
    parser.add_argument(
        "group_tsv", type=Path, help="Per-run or dataset-batch TSV"
    )
    parser.add_argument(
        "--group-id",
        default=None,
        help="Batch/group identifier (defaults to group_tsv stem)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Output spectrum file path (.mzpeak or .mgf)",
    )
    parser.add_argument(
        "--stats-output",
        type=Path,
        default=None,
        help="Output path for batch/run stats JSON",
    )
    parser.add_argument(
        "--output-format",
        choices=("mzpeak", "mgf"),
        default="mzpeak",
        help="Output spectrum format (default: mzpeak)",
    )
    parser.add_argument(
        "--filename-column",
        default="filename",
        help="TSV column containing spectrum file paths",
    )
    parser.add_argument(
        "--scan-column",
        default="scan",
        help="TSV column containing integer MS2 scan numbers",
    )
    parser.add_argument(
        "--annotation-column",
        default="annotation",
        help="Optional TSV column with peptide annotations ('' disables)",
    )
    parser.add_argument(
        "--charge-column",
        default="charge",
        help="Optional TSV column with fallback charges ('' disables)",
    )
    parser.add_argument(
        "--ms1-flanking-scans",
        type=str,
        default="0",
        help=(
            "Flanking MS1 scans around each target MS2: N (symmetric), "
            "'before,after' (e.g. '1,0' for parent MS1 only), or 0 / '0,0' "
            "for MS2 only"
        ),
    )
    parser.add_argument(
        "--ms1-rt-window",
        type=str,
        default=None,
        help=(
            "Retention-time window in seconds around each target MS2: W "
            "(symmetric), 'before,after' (e.g. '30,0'), or 0 / '0,0' to "
            "disable"
        ),
    )
    parser.add_argument(
        "--task-id",
        default="unknown",
        help="MassIVE-KB task identifier for metadata",
    )
    parser.add_argument(
        "--compression-level",
        type=int,
        default=3,
        help="Parquet Zstd compression level (1=fast intermediate, 3=default)",
    )
    parser.add_argument(
        "--ftp-host",
        default=DEFAULT_FTP_HOST,
        help="MassIVE FTP hostname",
    )
    parser.add_argument(
        "--ftp-timeout",
        type=float,
        default=DEFAULT_FTP_TIMEOUT,
        help="FTP socket timeout in seconds",
    )
    parser.add_argument(
        "--ftp-max-retries",
        type=int,
        default=DEFAULT_MAX_RETRIES,
        help="In-process FTP retry attempts for transient failures",
    )
    parser.add_argument(
        "--ftp-backoff",
        type=float,
        default=DEFAULT_BACKOFF_SEC,
        help="Base exponential backoff delay in seconds",
    )
    parser.add_argument(
        "--ftp-roots",
        default=None,
        help="Comma-separated FTP root overrides ('' for rootless FTP)",
    )
    parser.add_argument(
        "--no-massive-path-rewrites",
        action="store_true",
        help="Disable MassIVE-KB dataset-specific FTP path rewrites",
    )
    parser.add_argument(
        "--local-mirror-dir",
        type=Path,
        default=None,
        help="Optional read-only local mirror checked before cache/FTP",
    )
    parser.add_argument(
        "--download-cache-dir",
        type=Path,
        default=None,
        help="Optional write-through download cache reused across reruns",
    )
    parser.add_argument(
        "--emit-failure-stats",
        action="store_true",
        help=(
            "On single-run permanent failure, emit stats JSON and an empty "
            "output archive (exit 0) so workflow summaries preserve errors"
        ),
    )
    return parser


def _parse_ftp_roots_arg(raw_roots: str | None) -> list[str] | None:
    if raw_roots is None:
        return None
    stripped = raw_roots.strip()
    if stripped == "":
        return [""]
    return [r.strip() for r in stripped.split(",")]


def _record_local_error(
    group_id: str,
    filename: str,
    spectra_count: int,
    error_message: str,
) -> None:
    """Write structured error JSON inside the current work directory."""
    payload = {
        "group_id": group_id,
        "filename": filename,
        "spectra_count": spectra_count,
        "error_message": error_message,
    }
    Path(".extractor_error.json").write_text(
        json.dumps(payload, indent=2) + "\n", encoding="utf-8"
    )
    print(f"EXTRACTOR_ERROR: {json.dumps(payload)}", file=sys.stderr)


def extract_run_main(argv: list[str] | None = None) -> int:
    """Execute streaming extraction for a run or dataset-batch TSV."""
    _configure_logging()
    _configure_arrow_threads()
    args = _build_extract_run_parser().parse_args(argv)
    batch_start = time.monotonic()
    batch_id = args.group_id or args.group_tsv.stem
    ext = "mzpeak" if args.output_format == "mzpeak" else "mgf"
    out_path = args.output or Path(f"{batch_id}.{ext}")
    stats_path = args.stats_output or Path(f"{batch_id}.stats.json")

    try:
        run_entries = load_batch_psms(
            args.group_tsv,
            filename_column=args.filename_column,
            scan_column=args.scan_column,
            annotation_column=args.annotation_column or None,
            charge_column=args.charge_column or None,
        )
        ms1_cfg = MS1SelectionConfig(
            flanking_scans=args.ms1_flanking_scans,
            rt_window_sec=args.ms1_rt_window,
        )
    except Exception as exc:
        _record_local_error(
            batch_id,
            str(args.group_tsv),
            0,
            f"{type(exc).__name__}: {exc}",
        )
        return EXIT_PERMANENT_ERROR

    roots = _parse_ftp_roots_arg(args.ftp_roots)
    apply_quirks = not args.no_massive_path_rewrites

    run_reports: list[dict[str, Any]] = []
    succeeded_runs = 0
    transient_failures = 0
    first_error_msg = ""
    total_ms2 = 0
    total_ms1 = 0
    is_single_run = len(run_entries) == 1

    mzpeak_writer: MzPeakBatchWriter | None = None
    mgf_started = False

    if args.output_format == "mzpeak":
        mzpeak_writer = MzPeakBatchWriter(
            out_path,
            run_name=batch_id,
            task_id=str(args.task_id),
            compression_level=args.compression_level,
        )
    else:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text("", encoding="utf-8")

    try:
        with FTPDownloader(
            host=args.ftp_host,
            timeout=args.ftp_timeout,
            max_retries=args.ftp_max_retries,
            backoff_sec=args.ftp_backoff,
            roots=roots,
            apply_massive_quirks=apply_quirks,
            local_mirror_dir=args.local_mirror_dir,
            download_cache_dir=args.download_cache_dir,
        ) as downloader:
            total_runs = len(run_entries)
            for idx, entry in enumerate(run_entries, start=1):
                run_start = time.monotonic()
                run_gid = (
                    batch_id
                    if is_single_run
                    else make_group_id(entry.filename)
                )
                target_count = len(entry.target_psms)
                downloaded_temp: Path | None = None
                try:
                    dl = downloader.fetch(entry.filename, dest_dir=Path.cwd())
                    if not dl.from_mirror:
                        downloaded_temp = dl.local_path

                    records_iter = iter_run_spectra(
                        spectrum_file=dl.local_path,
                        run_id=dl.resolved_path,
                        target_psms=entry.target_psms,
                        ms1_config=ms1_cfg,
                        usi_ms_run=entry.usi_ms_run,
                    )

                    if mzpeak_writer is not None:
                        file_fmt, _ = detect_spectrum_format(dl.local_path)
                        if dl.sha1 is not None:
                            sha1_hex = dl.sha1
                        else:
                            sha1_hex = compute_file_sha1(dl.local_path)
                            if (
                                args.download_cache_dir is not None
                                and dl.local_path.resolve().is_relative_to(
                                    args.download_cache_dir.resolve()
                                )
                            ):
                                persist_cache_sha1(dl.local_path, sha1_hex)
                        sf_meta = SourceFileMetadata(
                            name=Path(dl.resolved_path).name,
                            location=dl.source_location,
                            run_id=dl.resolved_path,
                            file_format=file_fmt,
                            sha1=sha1_hex,
                        )
                        ms2_c, ms1_c = mzpeak_writer.add_run(
                            records_iter, source_file=sf_meta
                        )
                    else:
                        ms2_c = write_mgf_file(
                            records_iter, out_path, append=mgf_started
                        )
                        mgf_started = True
                        ms1_c = 0

                    succeeded_runs += 1
                    total_ms2 += ms2_c
                    total_ms1 += ms1_c
                    elapsed = time.monotonic() - run_start
                    src = _format_download_source(dl, args.download_cache_dir)
                    logger.info(
                        "[%d/%d] %s: %d MS2, %d MS1 (%.1fs, %s)",
                        idx,
                        total_runs,
                        entry.filename,
                        ms2_c,
                        ms1_c,
                        elapsed,
                        src,
                    )
                    run_reports.append(
                        {
                            "group_id": run_gid,
                            "filename": entry.filename,
                            "resolved_path": dl.resolved_path,
                            "status": "ok",
                            "target_psms": target_count,
                            "ms2_count": ms2_c,
                            "ms1_count": ms1_c,
                            "total_spectra": ms2_c + ms1_c,
                            "output_format": args.output_format,
                        }
                    )
                except TransientDownloadError as exc:
                    transient_failures += 1
                    msg = str(exc)
                    if not first_error_msg:
                        first_error_msg = msg
                    elapsed = time.monotonic() - run_start
                    logger.warning(
                        "[%d/%d] %s: FAILED (%.1fs): %s",
                        idx,
                        total_runs,
                        entry.filename,
                        elapsed,
                        msg,
                    )
                    run_reports.append(
                        {
                            "group_id": run_gid,
                            "filename": entry.filename,
                            "status": "failed",
                            "transient": True,
                            "target_psms": target_count,
                            "error_message": msg,
                        }
                    )
                except Exception as exc:
                    msg = f"{type(exc).__name__}: {exc}"
                    if not first_error_msg:
                        first_error_msg = msg
                    elapsed = time.monotonic() - run_start
                    logger.warning(
                        "[%d/%d] %s: FAILED (%.1fs): %s",
                        idx,
                        total_runs,
                        entry.filename,
                        elapsed,
                        msg,
                    )
                    run_reports.append(
                        {
                            "group_id": run_gid,
                            "filename": entry.filename,
                            "status": "failed",
                            "transient": False,
                            "target_psms": target_count,
                            "error_message": msg,
                        }
                    )
                finally:
                    if downloaded_temp is not None:
                        downloaded_temp.unlink(missing_ok=True)
    except BaseException:
        if mzpeak_writer is not None:
            mzpeak_writer.abort()
        raise

    # If zero runs succeeded and any failure was transient, abort with
    # exit 75 so Nextflow retries the task automatically.
    if succeeded_runs == 0:
        if mzpeak_writer is not None:
            mzpeak_writer.abort()
        if transient_failures > 0:
            _record_local_error(
                batch_id,
                run_entries[0].filename,
                sum(len(e.target_psms) for e in run_entries),
                first_error_msg,
            )
            return EXIT_TRANSIENT_ERROR
        if is_single_run and not args.emit_failure_stats:
            _record_local_error(
                batch_id,
                run_entries[0].filename,
                len(run_entries[0].target_psms),
                first_error_msg,
            )
            return EXIT_PERMANENT_ERROR
        if args.output_format == "mzpeak":
            with MzPeakBatchWriter(
                out_path,
                run_name=batch_id,
                task_id=str(args.task_id),
                compression_level=args.compression_level,
            ):
                pass
    elif mzpeak_writer is not None:
        mzpeak_writer.close()

    stats_payload: dict[str, Any] = {
        "batch_id": batch_id,
        "group_id": batch_id,
        "output_format": args.output_format,
        "succeeded_runs": succeeded_runs,
        "failed_runs": len(run_entries) - succeeded_runs,
        "ms2_count": total_ms2,
        "ms1_count": total_ms1,
        "total_spectra": total_ms2 + total_ms1,
        "runs": run_reports,
    }
    stats_path.parent.mkdir(parents=True, exist_ok=True)
    stats_path.write_text(
        json.dumps(stats_payload, indent=2) + "\n", encoding="utf-8"
    )
    batch_elapsed = time.monotonic() - batch_start
    logger.info(
        "Batch %s: %d/%d runs succeeded (%d MS2, %d MS1) in %.1fs",
        batch_id,
        succeeded_runs,
        len(run_entries),
        total_ms2,
        total_ms1,
        batch_elapsed,
    )
    return 0


def _build_merge_spectra_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Deterministically merge per-run or batch spectrum files."
    )
    _add_version_argument(parser)
    parser.add_argument(
        "inputs",
        nargs="*",
        type=Path,
        help="Input per-run or batch spectrum files",
    )
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=None,
        help="Directory to scan for inputs (avoids ARG_MAX limits)",
    )
    parser.add_argument(
        "--glob",
        default=None,
        help="Glob pattern used with --input-dir (default: *.mzpeak/*.mgf)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="Combined output file path",
    )
    parser.add_argument(
        "--output-format",
        choices=("mzpeak", "mgf"),
        default="mzpeak",
        help="Format of input/output files (default: mzpeak)",
    )
    parser.add_argument(
        "--task-id",
        default="unknown",
        help="MassIVE-KB task identifier stored in mzPeak metadata",
    )
    parser.add_argument(
        "--run-id",
        default=None,
        help="Logical mzPeak metadata.run.id (defaults to massivekb_<task>)",
    )
    parser.add_argument(
        "--ms1-flanking-scans",
        type=str,
        default="0",
        help=(
            "Flanking MS1 scan setting recorded in mzPeak metadata "
            "(N or 'before,after'; 0 / '0,0' = disabled)"
        ),
    )
    parser.add_argument(
        "--ms1-rt-window",
        type=str,
        default=None,
        help=(
            "MS1 RT window setting in seconds recorded in mzPeak metadata "
            "(W or 'before,after'; 0 / '0,0' = disabled)"
        ),
    )
    parser.add_argument(
        "--compression-level",
        type=int,
        default=3,
        help="Parquet Zstd compression level for final merged mzPeak",
    )
    return parser


def _collect_inputs(
    explicit: list[Path],
    input_dir: Path | None,
    pattern: str,
    exclude_paths: Sequence[Path],
) -> list[Path]:
    resolved_excludes = {p.resolve() for p in exclude_paths}
    seen: set[Path] = set()
    candidates: list[Path] = []

    for path in explicit:
        if not path.is_file():
            raise FileNotFoundError(f"Input file not found: {path}")
        resolved = path.resolve()
        if resolved in resolved_excludes or resolved in seen:
            continue
        seen.add(resolved)
        candidates.append(path)

    if input_dir is not None:
        if not input_dir.is_dir():
            raise FileNotFoundError(f"Input directory not found: {input_dir}")
        for path in input_dir.glob(pattern):
            if not path.is_file():
                continue
            resolved = path.resolve()
            if resolved in resolved_excludes or resolved in seen:
                continue
            seen.add(resolved)
            candidates.append(path)

    return sorted(candidates, key=lambda p: (p.name, str(p)))


def merge_spectra_main(argv: list[str] | None = None) -> int:
    """Run spectrum merging from command-line arguments."""
    _configure_logging()
    _configure_arrow_threads()
    args = _build_merge_spectra_parser().parse_args(argv)
    t0 = time.monotonic()
    default_glob = "*.mzpeak" if args.output_format == "mzpeak" else "*.mgf"
    pattern = args.glob or default_glob
    input_paths = _collect_inputs(
        args.inputs, args.input_dir, pattern, [args.output]
    )

    if args.output_format == "mzpeak":
        total_rows = merge_mzpeak_files(
            input_paths,
            args.output,
            task_id=str(args.task_id),
            run_id=args.run_id,
            ms1_flanking_scans=args.ms1_flanking_scans,
            ms1_rt_window_sec=args.ms1_rt_window,
            compression_level=args.compression_level,
        )
        elapsed = time.monotonic() - t0
        print(
            f"Merged {len(input_paths)} mzPeak archives "
            f"({total_rows} spectra) into {args.output} ({elapsed:.1f}s)"
        )
    else:
        merged_files = merge_mgf_files(input_paths, args.output)
        elapsed = time.monotonic() - t0
        print(
            f"Merged {merged_files} MGF files into {args.output} "
            f"({elapsed:.1f}s)"
        )
    return 0


def _build_split_spectra_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Split mzPeak archives or MGF files into sequence-disjoint "
            "train/val/test sets."
        )
    )
    _add_version_argument(parser)
    parser.add_argument(
        "inputs",
        nargs="*",
        type=Path,
        help="Input per-run or batch .mzpeak or .mgf files",
    )
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=None,
        help="Directory to scan for inputs (avoids ARG_MAX limits)",
    )
    parser.add_argument(
        "--glob",
        default=None,
        help="Glob pattern used with --input-dir (default: *.mzpeak/*.mgf)",
    )
    parser.add_argument(
        "--output-format",
        choices=("mzpeak", "mgf"),
        default="mzpeak",
        help="Format of input/output files (default: mzpeak)",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("."),
        help="Directory for split files and reports (default: .)",
    )
    parser.add_argument(
        "--output-prefix",
        default=None,
        help=(
            "Output filename prefix (<prefix>_{train,val,test}.<ext>); "
            "defaults to input stem for a single positional file"
        ),
    )
    parser.add_argument(
        "--split-ratios",
        default=None,
        help=(
            "Train,val,test canonical peptide ratios, e.g. '80,10,10' or "
            "'0.8,0.1,0.1' (default: 80,10,10)"
        ),
    )
    parser.add_argument(
        "--val-size",
        type=int,
        default=None,
        help=(
            "Absolute validation split size in unique canonical peptides "
            "(pairs with --test-size)"
        ),
    )
    parser.add_argument(
        "--test-size",
        type=int,
        default=None,
        help=(
            "Absolute test split size in unique canonical peptides "
            "(pairs with --val-size)"
        ),
    )
    parser.add_argument(
        "--max-edit-distance",
        type=float,
        default=0.20,
        help=(
            "Maximum normalized Levenshtein distance to link peptides "
            "(default: 0.20)"
        ),
    )
    parser.add_argument(
        "--link-substrings",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Link nested missed-cleavage substrings across peptides",
    )
    parser.add_argument(
        "--min-substring-length",
        type=int,
        default=6,
        help="Minimum length for nested substring edges (default: 6)",
    )
    parser.add_argument(
        "--max-cluster-fraction",
        type=float,
        default=0.005,
        help=(
            "Maximum cluster peptide fraction cap in (0, 1] (default: 0.005)"
        ),
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for deterministic splitting (default: 42)",
    )
    parser.add_argument(
        "--ms1-flanking-scans",
        type=str,
        default=None,
        help=(
            "Override flanking MS1 scans (N or 'before,after'; 0 / '0,0' "
            "strips all MS1s; '1,0' keeps parent MS1 only; default: auto)"
        ),
    )
    parser.add_argument(
        "--ms1-rt-window",
        type=str,
        default=None,
        help=(
            "Override MS1 RT window in seconds (W or 'before,after'; "
            "0 / '0,0' strips all MS1s; default: auto)"
        ),
    )
    parser.add_argument(
        "--task-id",
        default="unknown",
        help="MassIVE-KB task identifier stored in mzPeak metadata",
    )
    parser.add_argument(
        "--compression-level",
        type=int,
        default=3,
        help="Parquet Zstd compression level for split mzPeak archives",
    )
    parser.add_argument(
        "--report-output",
        type=Path,
        default=None,
        help=(
            "Output path for split_report.txt "
            "(default: <output-dir>/split_report.txt)"
        ),
    )
    parser.add_argument(
        "--stats-output",
        type=Path,
        default=None,
        help=(
            "Output path for split_stats.json "
            "(default: <output-dir>/split_stats.json)"
        ),
    )
    return parser


def split_spectra_main(argv: list[str] | None = None) -> int:
    """Split mzPeak or MGF files into disjoint train/val/test sets."""
    _configure_logging()
    _configure_arrow_threads()
    args = _build_split_spectra_parser().parse_args(argv)

    if not args.inputs and args.input_dir is None:
        raise ValueError("Provide at least one input file or --input-dir")

    if args.output_prefix is not None:
        output_prefix = args.output_prefix.strip()
        if not output_prefix:
            raise ValueError("--output-prefix must not be empty")
    elif args.input_dir is None and len(args.inputs) == 1:
        output_prefix = args.inputs[0].stem.strip()
        if not output_prefix:
            raise ValueError(
                "Could not infer --output-prefix from input filename"
            )
    else:
        raise ValueError(
            "--output-prefix is required when using --input-dir or multiple "
            "input files"
        )

    config = SplitConfig.from_args(
        split_ratios=args.split_ratios,
        val_size=args.val_size,
        test_size=args.test_size,
        max_edit_distance=args.max_edit_distance,
        link_substrings=args.link_substrings,
        min_substring_length=args.min_substring_length,
        max_cluster_fraction=args.max_cluster_fraction,
        seed=args.seed,
    )

    ext = args.output_format
    exclude_paths = [
        args.output_dir / f"{output_prefix}_{split_name}.{ext}"
        for split_name in SPLIT_NAMES
    ]
    pattern = args.glob or f"*.{ext}"
    input_paths = _collect_inputs(
        args.inputs, args.input_dir, pattern, exclude_paths
    )
    if not input_paths:
        raise ValueError(f"No input .{ext} files matched the provided inputs")

    report_path = (
        args.report_output
        if args.report_output is not None
        else args.output_dir / "split_report.txt"
    )
    stats_path = (
        args.stats_output
        if args.stats_output is not None
        else args.output_dir / "split_stats.json"
    )

    t0 = time.monotonic()
    if args.output_format == "mzpeak":
        report = split_mzpeak_files(
            input_paths,
            args.output_dir,
            output_prefix,
            config=config,
            task_id=str(args.task_id),
            ms1_flanking_scans=args.ms1_flanking_scans,
            ms1_rt_window_sec=args.ms1_rt_window,
            compression_level=args.compression_level,
            report_path=report_path,
            stats_path=stats_path,
        )
        fmt_label = "mzPeak archives"
    else:
        report = split_mgf_files(
            input_paths,
            args.output_dir,
            output_prefix,
            config=config,
            report_path=report_path,
            stats_path=stats_path,
        )
        fmt_label = "MGF files"
    elapsed = time.monotonic() - t0
    train = report.splits["train"]
    val = report.splits["val"]
    test = report.splits["test"]
    print(
        f"Split {len(input_paths)} {fmt_label} "
        f"({report.total_ms2_psms} PSMs -> "
        f"train={train.actual_psms}, val={val.actual_psms}, "
        f"test={test.actual_psms}) "
        f"into {args.output_dir} ({elapsed:.1f}s)"
    )
    print(
        f"Peptides: {report.unique_canonical_peptides} canonical "
        f"({report.unique_raw_annotations} annotations, "
        f"{report.final_clusters} clusters) -> "
        f"train={train.unique_canonical_peptides}, "
        f"val={val.unique_canonical_peptides}, "
        f"test={test.unique_canonical_peptides}; "
        f"leakage: overlap={report.canonical_peptide_overlap}, "
        f"edit={report.edit_edges_cross_split}/{report.edit_edges} "
        f"({report.edit_edges_cross_split_pct:.2f}%), "
        f"substring={report.substring_edges_cross_split}/"
        f"{report.total_substring_edges} "
        f"({report.substring_edges_cross_split_pct:.2f}%)"
    )
    return 0


def _build_summarize_run_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Summarize extraction runs and report failures."
    )
    _add_version_argument(parser)
    parser.add_argument(
        "stats_files",
        nargs="*",
        type=Path,
        help="Per-run or batch *.stats.json files",
    )
    parser.add_argument(
        "--stats-dir",
        type=Path,
        default=None,
        help="Directory to scan for *.stats.json (avoids ARG_MAX limits)",
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        required=True,
        help="manifest.tsv emitted by group_tsv",
    )
    parser.add_argument(
        "--task-id",
        required=True,
        help="MassIVE-KB task identifier",
    )
    parser.add_argument(
        "--summary-output",
        type=Path,
        default=Path("processing_summary.txt"),
        help="Output path for processing_summary.txt",
    )
    parser.add_argument(
        "--failed-output",
        type=Path,
        default=Path("failed_processes.csv"),
        help="Output path for failed_processes.csv",
    )
    parser.add_argument(
        "--trace-file",
        type=Path,
        default=None,
        help="Optional Nextflow trace TSV to enrich failed error messages",
    )
    parser.add_argument(
        "--filter-stats",
        type=Path,
        default=None,
        help="Optional source_coverage_stats.json from massivekb-filter-psms",
    )
    parser.add_argument(
        "--combine-stats",
        type=Path,
        default=None,
        help=(
            "Optional combine_metadata_stats.json from "
            "massivekb-combine-metadata"
        ),
    )
    return parser


def summarize_run_main(argv: list[str] | None = None) -> int:
    """Run summary generation from command-line arguments."""
    _configure_logging()
    args = _build_summarize_run_parser().parse_args(argv)
    seen: set[Path] = set()
    stats_paths: list[Path] = []
    for path in args.stats_files:
        if not path.is_file():
            raise FileNotFoundError(f"Stats file not found: {path}")
        resolved = path.resolve()
        if resolved not in seen:
            seen.add(resolved)
            stats_paths.append(path)
    if args.stats_dir is not None:
        if not args.stats_dir.is_dir():
            raise FileNotFoundError(
                f"Stats directory not found: {args.stats_dir}"
            )
        for path in sorted(args.stats_dir.glob("*.stats.json")):
            if not path.is_file():
                continue
            resolved = path.resolve()
            if resolved not in seen:
                seen.add(resolved)
                stats_paths.append(path)

    report = generate_summary_and_failures(
        manifest_path=args.manifest,
        stats_paths=stats_paths,
        summary_path=args.summary_output,
        failed_csv_path=args.failed_output,
        task_id=args.task_id,
        trace_path=args.trace_file,
        filter_stats_path=args.filter_stats,
        combine_stats_path=args.combine_stats,
    )
    print(
        f"Summary for {report.task_id}: "
        f"{report.succeeded_runs}/{report.total_runs} runs succeeded "
        f"({report.total_ms2} MS2, {report.total_ms1} MS1)"
    )
    return 0
