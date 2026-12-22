"""Tests for pure-channel summary and failure CSV reporting."""

from __future__ import annotations

import csv
import json
from pathlib import Path

from massivekb_extractor.summary import generate_summary_and_failures


def _write_manifest(path: Path, rows: list[tuple[str, str, int]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, delimiter="\t")
        writer.writerow(["group_id", "filename", "spectra_count"])
        writer.writerows(rows)


def test_summary_reports_partial_failures_and_enriches_from_trace(
    tmp_path: Path,
) -> None:
    manifest = tmp_path / "manifest.tsv"
    _write_manifest(
        manifest,
        [
            ("group_a", "MSV000080001/a.mzML", 10),
            ("group_b", "MSV000080002/b.mzML", 5),
            ("group_c", "MSV000080003/c.mzML", 2),
        ],
    )

    stats_a = tmp_path / "group_a.stats.json"
    stats_a.write_text(
        json.dumps(
            {
                "group_id": "group_a",
                "filename": "MSV000080001/a.mzML",
                "ms2_count": 10,
                "ms1_count": 14,
                "total_spectra": 24,
            }
        ),
        encoding="utf-8",
    )

    # Simulate Nextflow workdir error metadata (multiline error).
    work_b = tmp_path / "work" / "ab" / "1234"
    work_b.mkdir(parents=True)
    (work_b / ".extractor_error.json").write_text(
        json.dumps(
            {
                "group_id": "group_b",
                "filename": "MSV000080002/b.mzML",
                "error_message": 'FTP 550 "not found"\nsecond line',
                "spectra_count": 5,
            }
        ),
        encoding="utf-8",
    )
    trace = tmp_path / "trace.tsv"
    with trace.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, delimiter="\t")
        writer.writerow(["name", "tag", "status", "exit", "workdir"])
        writer.writerow(
            ["EXTRACT_RUN (group_b)", "group_b", "FAILED", "1", str(work_b)]
        )

    summary_path = tmp_path / "processing_summary.txt"
    failed_csv = tmp_path / "failed_processes.csv"

    report = generate_summary_and_failures(
        manifest_path=manifest,
        stats_paths=[stats_a],
        summary_path=summary_path,
        failed_csv_path=failed_csv,
        task_id="task123",
        trace_path=trace,
    )

    assert report.total_runs == 3
    assert report.succeeded_runs == 1
    assert report.failed_runs == 2
    assert report.total_target_psms == 17
    assert report.total_ms2 == 10
    assert report.total_ms1 == 14

    summary_text = summary_path.read_text(encoding="utf-8")
    assert "Task ID: task123" in summary_text
    assert "Total runs: 3" in summary_text
    assert "Succeeded: 1" in summary_text
    assert "Failed: 2" in summary_text
    assert "Target PSMs requested: 17" in summary_text
    assert "MS2 spectra extracted: 10" in summary_text
    assert "MS1 spectra extracted: 14" in summary_text

    # Multiline quoted error message must round-trip via DictReader.
    with failed_csv.open("r", encoding="utf-8", newline="") as handle:
        f_rows = list(csv.DictReader(handle))
    assert len(f_rows) == 2
    by_gid = {r["group_id"]: r for r in f_rows}
    assert by_gid["group_b"]["filename"] == "MSV000080002/b.mzML"
    assert by_gid["group_b"]["spectra_count"] == "5"
    assert (
        by_gid["group_b"]["error_message"]
        == 'FTP 550 "not found"\nsecond line'
    )
    assert by_gid["group_c"]["filename"] == "MSV000080003/c.mzML"
    assert by_gid["group_c"]["spectra_count"] == "2"


def test_summary_handles_zero_successes_and_zero_failures(
    tmp_path: Path,
) -> None:
    manifest = tmp_path / "manifest.tsv"
    _write_manifest(manifest, [("group_a", "MSV000080001/a.mzML", 3)])

    # Case 1: 0 successes (all failed).
    summary_0 = tmp_path / "summary_zero.txt"
    failed_0 = tmp_path / "failed_zero.csv"
    rep_0 = generate_summary_and_failures(
        manifest_path=manifest,
        stats_paths=[],
        summary_path=summary_0,
        failed_csv_path=failed_0,
        task_id="t0",
    )
    assert rep_0.succeeded_runs == 0
    assert rep_0.failed_runs == 1
    assert failed_0.exists()

    # Case 2: 0 failures -> failed CSV has header only (0 rows).
    stats_a = tmp_path / "group_a.stats.json"
    stats_a.write_text(
        json.dumps(
            {
                "group_id": "group_a",
                "filename": "MSV000080001/a.mzML",
                "ms2_count": 3,
                "ms1_count": 0,
                "total_spectra": 3,
            }
        ),
        encoding="utf-8",
    )
    summary_all = tmp_path / "summary_all.txt"
    failed_all = tmp_path / "failed_all.csv"
    rep_all = generate_summary_and_failures(
        manifest_path=manifest,
        stats_paths=[stats_a],
        summary_path=summary_all,
        failed_csv_path=failed_all,
        task_id="t1",
    )
    assert rep_all.failed_runs == 0
    with failed_all.open("r", encoding="utf-8", newline="") as handle:
        assert list(csv.DictReader(handle)) == []


def test_summary_reads_in_batch_per_run_errors_without_trace(
    tmp_path: Path,
) -> None:
    manifest = tmp_path / "manifest.tsv"
    manifest.write_text(
        "group_id\tbatch_id\tdataset_id\tfilename\tusi_ms_run\tspectra_count\n"
        "g1\tb1\tMSV000080001\tMSV000080001/a.mzML\ta.mzML\t2\n"
        "g2\tb1\tMSV000080001\tMSV000080001/b.mzML\tb.mzML\t3\n",
        encoding="utf-8",
    )
    batch_stats = tmp_path / "b1.stats.json"
    batch_stats.write_text(
        json.dumps(
            {
                "batch_id": "b1",
                "runs": [
                    {
                        "group_id": "g1",
                        "filename": "MSV000080001/a.mzML",
                        "status": "ok",
                        "ms2_count": 2,
                        "ms1_count": 1,
                        "total_spectra": 3,
                    },
                    {
                        "group_id": "g2",
                        "filename": "MSV000080001/b.mzML",
                        "status": "failed",
                        "error_message": "PermanentDownloadError: 550 missing",
                    },
                ],
            }
        ),
        encoding="utf-8",
    )
    summary = tmp_path / "summary.txt"
    failed = tmp_path / "failed.csv"
    rep = generate_summary_and_failures(
        manifest_path=manifest,
        stats_paths=[batch_stats],
        summary_path=summary,
        failed_csv_path=failed,
        task_id="batch_t",
    )
    assert rep.succeeded_runs == 1
    assert rep.failed_runs == 1
    assert rep.total_target_psms == 5
    assert rep.total_ms2 == 2
    assert rep.total_ms1 == 1
    assert "Target PSMs requested: 5" in summary.read_text(encoding="utf-8")
    with failed.open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 1
    assert rows[0]["filename"] == "MSV000080001/b.mzML"
    assert rows[0]["error_message"] == "PermanentDownloadError: 550 missing"


def test_summary_handles_remote_cloud_workdir_in_trace(
    tmp_path: Path,
) -> None:
    manifest = tmp_path / "manifest.tsv"
    _write_manifest(manifest, [("group_remote", "MSV000080009/r.mzML", 4)])
    trace = tmp_path / "trace.tsv"
    with trace.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, delimiter="\t")
        writer.writerow(["name", "tag", "status", "exit", "workdir"])
        writer.writerow(
            [
                "EXTRACT_RUN (group_remote)",
                "group_remote",
                "FAILED",
                "1",
                "s3://example-bucket/work/ab/123456",
            ]
        )

    failed_csv = tmp_path / "failed_remote.csv"
    generate_summary_and_failures(
        manifest_path=manifest,
        stats_paths=[],
        summary_path=tmp_path / "summary_remote.txt",
        failed_csv_path=failed_csv,
        task_id="cloud_task",
        trace_path=trace,
    )
    with failed_csv.open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 1
    assert rows[0]["filename"] == "MSV000080009/r.mzML"
    assert "s3://example-bucket/work/ab/123456" in rows[0]["error_message"]


def test_summary_skips_corrupt_stats_json_instead_of_crashing(
    tmp_path: Path,
) -> None:
    manifest = tmp_path / "manifest.tsv"
    _write_manifest(manifest, [("group_a", "MSV000080001/a.mzML", 3)])
    bad_stats = tmp_path / "group_a.stats.json"
    bad_stats.write_text("{corrupt", encoding="utf-8")

    rep = generate_summary_and_failures(
        manifest_path=manifest,
        stats_paths=[bad_stats],
        summary_path=tmp_path / "summary.txt",
        failed_csv_path=tmp_path / "failed.csv",
        task_id="corrupt_t",
    )
    assert rep.succeeded_runs == 0
    assert rep.failed_runs == 1
