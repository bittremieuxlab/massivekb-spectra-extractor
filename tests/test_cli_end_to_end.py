"""End-to-end CLI tests covering argument wiring and pipeline stages."""

from __future__ import annotations

import csv
import importlib.metadata
import io
import json
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

import pyarrow.parquet as pq
import pytest
from conftest import (
    SyntheticSpectrum,
    make_test_record,
    read_dp_params,
    write_mzml,
    write_mzxml,
)
from pyteomics import mgf

from massivekb_extractor import __version__
from massivekb_extractor.cli import (
    combine_metadata_main,
    download_metadata_main,
    extract_run_main,
    filter_psms_main,
    group_tsv_main,
    merge_spectra_main,
    split_spectra_main,
    summarize_run_main,
)
from massivekb_extractor.mzpeak_io import (
    MzPeakBatchWriter,
    SourceFileMetadata,
)


def _resolve_cli(cmd_name: str) -> str:
    sibling = Path(sys.executable).parent / cmd_name
    if sibling.is_file():
        return str(sibling)
    found = shutil.which(cmd_name)
    assert found is not None, f"Installed CLI '{cmd_name}' not found"
    return found


def _run_cli(
    cmd_name: str, *args: str, cwd: Path
) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [_resolve_cli(cmd_name), *args],
        cwd=cwd,
        text=True,
        capture_output=True,
        check=False,
    )


def test_installed_cli_entrypoints_and_subprocess_smoke(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    expected_scripts = {
        "massivekb-download-metadata": download_metadata_main,
        "massivekb-combine-metadata": combine_metadata_main,
        "massivekb-filter-psms": filter_psms_main,
        "massivekb-group-tsv": group_tsv_main,
        "massivekb-extract-run": extract_run_main,
        "massivekb-merge-spectra": merge_spectra_main,
        "massivekb-split-spectra": split_spectra_main,
        "massivekb-summarize-run": summarize_run_main,
    }
    installed = {
        ep.name
        for ep in importlib.metadata.entry_points(group="console_scripts")
    }
    assert set(expected_scripts) <= installed

    for main_fn in expected_scripts.values():
        with pytest.raises(SystemExit) as exc_info:
            main_fn(["--version"])
        assert exc_info.value.code == 0
        out = capsys.readouterr().out
        assert __version__ in out

    # Real subprocess smoke test: success (exit 0) and failure contract.
    mirror = tmp_path / "mirror"
    ok_rel = "MSV000080001/peak/smoke.mzML"
    (mirror / ok_rel).parent.mkdir(parents=True)
    write_mzml(
        mirror / ok_rel,
        [
            SyntheticSpectrum("scan=1", 1, 10.0),
            SyntheticSpectrum(
                "scan=2",
                2,
                11.0,
                precursor_ref="scan=1",
                precursor_mz=400.2,
                precursor_charge=2,
            ),
        ],
    )
    ok_tsv = tmp_path / "ok.tsv"
    ok_tsv.write_text(
        f"filename\tscan\tannotation\tcharge\n{ok_rel}\t2\tPEPA\t2\n",
        encoding="utf-8",
    )
    out_mzp = tmp_path / "ok.mzpeak"
    out_stats = tmp_path / "ok.stats.json"
    ok_res = _run_cli(
        "massivekb-extract-run",
        str(ok_tsv),
        "--group-id",
        "ok",
        "--output",
        str(out_mzp),
        "--stats-output",
        str(out_stats),
        "--local-mirror-dir",
        str(mirror),
        cwd=tmp_path,
    )
    assert ok_res.returncode == 0, ok_res.stderr
    assert out_mzp.is_file()
    assert out_stats.is_file()

    fail_tsv = tmp_path / "missing.tsv"
    fail_tsv.write_text(
        "filename\tscan\tannotation\tcharge\n"
        "MSV000080001/peak/missing.mzML\t2\tMISS\t2\n",
        encoding="utf-8",
    )
    fail_res = _run_cli(
        "massivekb-extract-run",
        str(fail_tsv),
        "--group-id",
        "only_missing",
        "--ftp-host",
        "127.0.0.1",
        "--ftp-timeout",
        "1",
        "--ftp-max-retries",
        "1",
        "--ftp-backoff",
        "0.01",
        cwd=tmp_path,
    )
    assert fail_res.returncode in (1, 75)
    assert (
        fail_res.stderr.strip()
        .splitlines()[-1]
        .startswith("EXTRACTOR_ERROR: ")
    )


def test_full_pipeline_cli_mzpeak_with_ms1_and_partial_failure(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.chdir(tmp_path)
    mirror = tmp_path / "mirror"
    run1_rel = "MSV000080001/ccms_peak/run1.mzML"
    run2_rel = "MSV000080002/peak/run2.mzXML"
    run3_rel = "MSV000080003/peak/missing.mzML"

    run1_path = mirror / run1_rel
    run1_path.parent.mkdir(parents=True)
    write_mzml(
        run1_path,
        [
            SyntheticSpectrum(
                "scan=1",
                1,
                10.0,
                representation="profile",
                mzs=(400.0,),
                intensities=(1e4,),
            ),
            SyntheticSpectrum(
                "scan=2",
                2,
                11.0,
                precursor_ref="scan=1",
                precursor_mz=400.2,
                precursor_charge=2,
                mzs=(150.1, 250.2),
                intensities=(50.0, 80.0),
            ),
            SyntheticSpectrum(
                "scan=3",
                1,
                15.0,
                representation="profile",
                mzs=(405.0,),
                intensities=(1e4,),
            ),
        ],
        indexed=True,
    )

    run2_path = mirror / run2_rel
    run2_path.parent.mkdir(parents=True)
    write_mzxml(
        run2_path,
        [
            SyntheticSpectrum(
                "1",
                1,
                20.0,
                scan_num=1,
                mzs=(500.0,),
                intensities=(2e4,),
            ),
            SyntheticSpectrum(
                "2",
                2,
                22.0,
                scan_num=2,
                precursor_ref="1",
                precursor_mz=500.3,
                precursor_charge=3,
                mzs=(180.5,),
                intensities=(90.0,),
            ),
        ],
    )

    raw_tsv = tmp_path / "candidate_library_spectra.tsv"
    with raw_tsv.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, delimiter="\t")
        writer.writerow(["filename", "scan", "annotation", "charge"])
        writer.writerow([run1_rel, "2", "PEPTIDEA", "2"])
        writer.writerow([run2_rel, "2", "PEPTIDEB", "3"])
        writer.writerow([run3_rel, "5", "MISSINGPEP", "2"])

    # Stage 1: massivekb-group-tsv
    groups_dir = tmp_path / "groups"
    manifest = tmp_path / "manifest.tsv"
    assert (
        group_tsv_main(
            [
                str(raw_tsv),
                "filename",
                str(groups_dir),
                "--manifest",
                str(manifest),
            ]
        )
        == 0
    )

    # Stage 2: massivekb-extract-run per group (default output_format=mzpeak)
    per_run_mzpeaks: list[str] = []
    stats_files: list[str] = []
    failed_exit_codes: list[int] = []
    for grp_tsv in sorted(groups_dir.glob("*.tsv")):
        gid = grp_tsv.stem
        out_mzp = tmp_path / f"{gid}.mzpeak"
        out_stats = tmp_path / f"{gid}.stats.json"
        rc = extract_run_main(
            [
                str(grp_tsv),
                "--group-id",
                gid,
                "--output",
                str(out_mzp),
                "--stats-output",
                str(out_stats),
                "--ms1-flanking-scans",
                "1",
                "--local-mirror-dir",
                str(mirror),
                "--ftp-host",
                "127.0.0.1",
                "--ftp-timeout",
                "1",
                "--ftp-max-retries",
                "1",
                "--ftp-backoff",
                "0.01",
            ]
        )
        if rc == 0:
            per_run_mzpeaks.append(str(out_mzp))
            stats_files.append(str(out_stats))
        else:
            failed_exit_codes.append(rc)

    assert len(per_run_mzpeaks) == 2
    assert len(failed_exit_codes) == 1
    assert failed_exit_codes[0] in (1, 75)

    # Stage 3: massivekb-merge-spectra
    merged_mzp = tmp_path / "massivekb_testtask.mzpeak"
    assert (
        merge_spectra_main(
            [
                "--output",
                str(merged_mzp),
                "--task-id",
                "testtask",
                "--ms1-flanking-scans",
                "1",
                *per_run_mzpeaks,
            ]
        )
        == 0
    )

    with zipfile.ZipFile(merged_mzp, "r") as zf:
        idx = json.loads(zf.read("mzpeak_index.json").decode("utf-8"))
        assert idx["metadata"]["run"]["id"] == "massivekb_testtask"
        sfs = idx["metadata"]["file_description"]["source_files"]
        assert len(sfs) == 2
        sf_ids = {sf["id"] for sf in sfs}

        spec_tbl = pq.read_table(
            io.BytesIO(zf.read("spectra_metadata.parquet"))
        )
        # run1: 2 MS1 + 1 MS2 = 3; run2: 1 MS1 + 1 MS2 = 2.
        assert spec_tbl.num_rows == 5
        assert spec_tbl["index"].to_pylist() == [0, 1, 2, 3, 4]

        scan_tbl = pq.read_table(
            io.BytesIO(zf.read("spectra_metadata_scans.parquet"))
        )
        assert set(scan_tbl["opt_source_file_id"].to_pylist()) == sf_ids

        prec_tbl = pq.read_table(
            io.BytesIO(zf.read("spectra_metadata_precursors.parquet"))
        )
        assert prec_tbl.num_rows == 2
        ms_levels = spec_tbl["ms_level"].to_pylist()
        run_ids = spec_tbl["opt_run_id"].to_pylist()
        for src_i, pre_i in zip(
            prec_tbl["source_index"].to_pylist(),
            prec_tbl["precursor_index"].to_pylist(),
            strict=True,
        ):
            assert pre_i is not None
            assert ms_levels[src_i] == 2
            assert ms_levels[pre_i] == 1
            assert run_ids[pre_i] == run_ids[src_i]

    # Stage 4: massivekb-summarize-run
    summary_txt = tmp_path / "processing_summary.txt"
    failed_csv = tmp_path / "failed_processes.csv"
    assert (
        summarize_run_main(
            [
                "--manifest",
                str(manifest),
                "--task-id",
                "testtask",
                "--summary-output",
                str(summary_txt),
                "--failed-output",
                str(failed_csv),
                *stats_files,
            ]
        )
        == 0
    )
    summary_text = summary_txt.read_text(encoding="utf-8")
    assert "Succeeded: 2" in summary_text
    assert "Failed: 1" in summary_text


def test_full_pipeline_cli_mgf_mode(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.chdir(tmp_path)
    mirror = tmp_path / "mirror"
    run1_rel = "MSV000080001/ccms_peak/run1.mzML"
    run1_path = mirror / run1_rel
    run1_path.parent.mkdir(parents=True)
    write_mzml(
        run1_path,
        [
            SyntheticSpectrum("scan=1", 1, 10.0),
            SyntheticSpectrum(
                "scan=2",
                2,
                11.0,
                precursor_mz=400.2,
                precursor_charge=2,
                mzs=(150.123456,),
                intensities=(50.5,),
            ),
        ],
    )
    grp_tsv = tmp_path / "group_1.tsv"
    with grp_tsv.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, delimiter="\t")
        writer.writerow(["filename", "scan", "annotation", "charge"])
        writer.writerow([run1_rel, "2", "MGFPEP", "2"])

    out_mgf = tmp_path / "group_1.mgf"
    out_stats = tmp_path / "group_1.stats.json"
    assert (
        extract_run_main(
            [
                str(grp_tsv),
                "--group-id",
                "group_1",
                "--output",
                str(out_mgf),
                "--stats-output",
                str(out_stats),
                "--output-format",
                "mgf",
                "--local-mirror-dir",
                str(mirror),
            ]
        )
        == 0
    )

    merged = tmp_path / "merged.mgf"
    assert (
        merge_spectra_main(
            [
                "--output",
                str(merged),
                "--output-format",
                "mgf",
                str(out_mgf),
            ]
        )
        == 0
    )
    with mgf.MGF(str(merged)) as reader:
        spectra = list(reader)
    assert len(spectra) == 1
    assert spectra[0]["params"]["seq"] == "MGFPEP"


def test_merge_and_summarize_directory_modes_with_zero_files(
    tmp_path: Path,
) -> None:
    empty_inputs = tmp_path / "inputs"
    empty_inputs.mkdir()
    merged = tmp_path / "empty.mzpeak"
    assert (
        merge_spectra_main(
            [
                "--input-dir",
                str(empty_inputs),
                "--output",
                str(merged),
                "--output-format",
                "mzpeak",
                "--task-id",
                "empty_task",
                "--run-id",
                "custom_empty_run",
            ]
        )
        == 0
    )
    with zipfile.ZipFile(merged, "r") as zf:
        tbl = pq.read_table(io.BytesIO(zf.read("spectra_metadata.parquet")))
        assert tbl.num_rows == 0
        idx = json.loads(zf.read("mzpeak_index.json").decode("utf-8"))
        assert idx["metadata"]["run"]["id"] == "custom_empty_run"

    manifest = tmp_path / "manifest.tsv"
    manifest.write_text(
        "group_id\tfilename\tspectra_count\ng1\tMSV000000001/a.mzML\t4\n",
        encoding="utf-8",
    )
    empty_stats = tmp_path / "stats"
    empty_stats.mkdir()
    summary = tmp_path / "summary.txt"
    failed = tmp_path / "failed.csv"
    assert (
        summarize_run_main(
            [
                "--manifest",
                str(manifest),
                "--stats-dir",
                str(empty_stats),
                "--task-id",
                "empty_task",
                "--summary-output",
                str(summary),
                "--failed-output",
                str(failed),
            ]
        )
        == 0
    )
    summary_text = summary.read_text(encoding="utf-8")
    assert "Succeeded: 0" in summary_text
    assert "Failed: 1" in summary_text


def test_batched_extract_and_merge_emit_progress_and_cache_sidecar(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.chdir(tmp_path)
    mirror = tmp_path / "mirror"
    cache_dir = tmp_path / "cache"
    ok_rel = "MSV000080001/peak/run_ok.mzML"
    cached_rel = "MSV000080001/peak/run_cached.mzML"
    missing_rel = "MSV000080001/peak/run_missing.mzML"

    for base_dir, rel in ((mirror, ok_rel), (cache_dir, cached_rel)):
        p = base_dir / rel
        p.parent.mkdir(parents=True)
        write_mzml(
            p,
            [
                SyntheticSpectrum("scan=1", 1, 10.0),
                SyntheticSpectrum(
                    "scan=2",
                    2,
                    12.0,
                    precursor_ref="scan=1",
                    precursor_mz=400.2,
                    precursor_charge=2,
                ),
            ],
        )

    batch_tsv = tmp_path / "batch_msv.tsv"
    with batch_tsv.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, delimiter="\t")
        writer.writerow(["filename", "scan", "annotation", "charge"])
        writer.writerow([ok_rel, "2", "PEPA", "2"])
        writer.writerow([cached_rel, "2", "PEPB", "2"])
        writer.writerow([missing_rel, "2", "PEPC", "2"])

    out_mzp = tmp_path / "batch_msv.mzpeak"
    out_stats = tmp_path / "batch_msv.stats.json"
    with caplog.at_level("INFO", logger="massivekb_extractor.cli"):
        rc = extract_run_main(
            [
                str(batch_tsv),
                "--group-id",
                "batch_msv",
                "--output",
                str(out_mzp),
                "--stats-output",
                str(out_stats),
                "--ms1-flanking-scans",
                "1",
                "--local-mirror-dir",
                str(mirror),
                "--download-cache-dir",
                str(cache_dir),
                "--ftp-host",
                "127.0.0.1",
                "--ftp-timeout",
                "1",
                "--ftp-max-retries",
                "1",
                "--ftp-backoff",
                "0.01",
            ]
        )
    assert rc == 0
    messages = [rec.getMessage() for rec in caplog.records]
    assert any(
        f"[1/3] {cached_rel}: 1 MS2, 1 MS1 (" in m and ", cache)" in m
        for m in messages
    )
    assert any(f"[2/3] {missing_rel}: FAILED (" in m for m in messages)
    assert any(
        f"[3/3] {ok_rel}: 1 MS2, 1 MS1 (" in m and ", mirror)" in m
        for m in messages
    )
    assert any(
        "Batch batch_msv: 2/3 runs succeeded (2 MS2, 2 MS1)" in m
        for m in messages
    )

    merged = tmp_path / "merged.mzpeak"
    assert (
        merge_spectra_main(
            [
                "--output",
                str(merged),
                "--task-id",
                "logtask",
                str(out_mzp),
            ]
        )
        == 0
    )
    m_out = capsys.readouterr().out
    assert "Merged 1 mzPeak archives (4 spectra)" in m_out
    # Pre-seeded cache file without .sha1 gets a persisted .sha1 sidecar.
    assert (cache_dir / f"{cached_rel}.sha1").is_file()


def test_merge_cli_rejects_missing_and_deduplicates_inputs(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.chdir(tmp_path)
    mirror = tmp_path / "mirror"
    run1_rel = "MSV000080001/peak/r1.mzML"
    p = mirror / run1_rel
    p.parent.mkdir(parents=True)
    write_mzml(
        p,
        [
            SyntheticSpectrum("scan=1", 1, 10.0),
            SyntheticSpectrum(
                "scan=2",
                2,
                12.0,
                precursor_ref="scan=1",
                precursor_mz=400.2,
                precursor_charge=2,
            ),
        ],
    )
    tsv = tmp_path / "g1.tsv"
    tsv.write_text(
        f"filename\tscan\tannotation\tcharge\n{run1_rel}\t2\tPEPA\t2\n",
        encoding="utf-8",
    )
    out_mzp = tmp_path / "g1.mzpeak"
    assert (
        extract_run_main(
            [
                str(tsv),
                "--group-id",
                "g1",
                "--output",
                str(out_mzp),
                "--local-mirror-dir",
                str(mirror),
            ]
        )
        == 0
    )

    with pytest.raises(FileNotFoundError, match="Input file not found"):
        merge_spectra_main(
            [
                "--output",
                str(tmp_path / "bad.mzpeak"),
                str(out_mzp),
                str(tmp_path / "nonexistent.mzpeak"),
            ]
        )

    dedup = tmp_path / "dedup.mzpeak"
    capsys.readouterr()
    assert (
        merge_spectra_main(
            [
                "--output",
                str(dedup),
                str(out_mzp),
                str(out_mzp),
            ]
        )
        == 0
    )
    assert "Merged 1 mzPeak archives (1 spectra)" in capsys.readouterr().out


def test_extract_run_emit_failure_stats_preserves_single_run_error(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.chdir(tmp_path)
    mirror = tmp_path / "mirror"
    run1_rel = "MSV000080001/peak/bad_scan.mzML"
    p = mirror / run1_rel
    p.parent.mkdir(parents=True)
    write_mzml(p, [SyntheticSpectrum("scan=1", 1, 10.0)])

    tsv = tmp_path / "single.tsv"
    tsv.write_text(
        f"filename\tscan\tannotation\tcharge\n{run1_rel}\t999\tMISS\t2\n",
        encoding="utf-8",
    )
    out_mzp = tmp_path / "single.mzpeak"
    out_stats = tmp_path / "single.stats.json"
    assert (
        extract_run_main(
            [
                str(tsv),
                "--group-id",
                "single",
                "--output",
                str(out_mzp),
                "--stats-output",
                str(out_stats),
                "--local-mirror-dir",
                str(mirror),
                "--emit-failure-stats",
            ]
        )
        == 0
    )
    assert out_mzp.is_file()
    stats = json.loads(out_stats.read_text(encoding="utf-8"))
    assert stats["succeeded_runs"] == 0
    assert stats["failed_runs"] == 1
    assert "ScanLookupError" in stats["runs"][0]["error_message"]


def test_filter_psms_cli_end_to_end_and_group_convert_proforma(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    raw_tsv = tmp_path / "raw_psms.tsv"
    with raw_tsv.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, delimiter="\t")
        writer.writerow(["filename", "scan", "annotation", "charge"])
        writer.writerow(
            [
                "/MSV000083508/ccms_peak_centroided/r1.mzML",
                "10",
                "C+57.021M+15.995K",
                "2",
            ]
        )
        writer.writerow(
            [
                "MSV000083508/ccms_peak/r1.mzML",
                "11",
                "C+57.021M+15.995K",
                "2",
            ]
        )
        writer.writerow(
            [
                "MSV000080002/peak/r2.mzML",
                "20",
                "C+57.021M+15.995K",
                "2",
            ]
        )
        writer.writerow(
            [
                "MSV000080002/peak/r2.mzML",
                "21",
                "+42.011PEPTIDE",
                "3",
            ]
        )

    filtered_tsv = tmp_path / "filtered_psms.tsv"
    report_txt = tmp_path / "source_coverage_report.txt"
    stats_json = tmp_path / "source_coverage_stats.json"
    capsys.readouterr()
    assert (
        filter_psms_main(
            [
                str(raw_tsv),
                "--output",
                str(filtered_tsv),
                "--max-psms-per-peptidoform",
                "1",
                "--seed",
                "42",
                "--passes",
                "3",
                "--group-column",
                "filename",
                "--annotation-column",
                "annotation",
                "--charge-column",
                "charge",
                "--normalize-paths",
                "--dataset-weight",
                "2.0",
                "--run-weight",
                "1.0",
                "--local-dataset-weight",
                "2.0",
                "--local-run-weight",
                "1.0",
                "--report-output",
                str(report_txt),
                "--stats-output",
                str(stats_json),
            ]
        )
        == 0
    )
    f_out = capsys.readouterr().out
    assert "Filtered" in f_out
    assert "2/4" in f_out

    with filtered_tsv.open("r", encoding="utf-8", newline="") as handle:
        f_rows = list(csv.DictReader(handle, delimiter="\t"))
    assert len(f_rows) == 2
    assert {r["annotation"] for r in f_rows} == {
        "C[Carbamidomethyl]M[Oxidation]K",
        "[Acetyl]-PEPTIDE",
    }

    assert report_txt.is_file()
    assert "SOURCE COVERAGE & DIVERSITY REPORT" in report_txt.read_text(
        encoding="utf-8"
    )
    stats = json.loads(stats_json.read_text(encoding="utf-8"))
    assert stats["max_psms_per_peptidoform"] == 1
    assert stats["psms_before"] == 4
    assert stats["psms_after"] == 2
    assert stats["unique_peptidoform_ions"] == 2

    # Verify --no-normalize-paths preserves unmerged run aliases.
    raw_out = tmp_path / "filtered_raw_paths.tsv"
    raw_stats_json = tmp_path / "raw_source_coverage_stats.json"
    assert (
        filter_psms_main(
            [
                str(raw_tsv),
                "--output",
                str(raw_out),
                "--stats-output",
                str(raw_stats_json),
                "--no-normalize-paths",
                "--no-massive-path-rewrites",
            ]
        )
        == 0
    )
    assert stats["runs_before"]["total_sources"] == 2
    raw_stats = json.loads(raw_stats_json.read_text(encoding="utf-8"))
    assert raw_stats["runs_before"]["total_sources"] == 3

    # Downstream group-tsv --convert-proforma + summarize-run --filter-stats.
    groups_dir = tmp_path / "groups"
    manifest = tmp_path / "manifest.tsv"
    assert (
        group_tsv_main(
            [
                str(raw_tsv),
                "filename",
                str(groups_dir),
                "--manifest",
                str(manifest),
                "--project-columns",
                "--normalize-paths",
                "--convert-proforma",
            ]
        )
        == 0
    )
    grouped_anns: list[str] = []
    for batch_file in sorted(groups_dir.glob("*.tsv")):
        with batch_file.open("r", encoding="utf-8", newline="") as handle:
            grouped_anns.extend(
                r["annotation"] for r in csv.DictReader(handle, delimiter="\t")
            )
    assert set(grouped_anns) == {
        "C[Carbamidomethyl]M[Oxidation]K",
        "[Acetyl]-PEPTIDE",
    }

    stats_dir = tmp_path / "stats"
    stats_dir.mkdir()
    summary_txt = tmp_path / "processing_summary.txt"
    failed_csv = tmp_path / "failed_processes.csv"
    assert (
        summarize_run_main(
            [
                "--manifest",
                str(manifest),
                "--stats-dir",
                str(stats_dir),
                "--task-id",
                "filter_task",
                "--summary-output",
                str(summary_txt),
                "--failed-output",
                str(failed_csv),
                "--filter-stats",
                str(stats_json),
            ]
        )
        == 0
    )
    summary_text = summary_txt.read_text(encoding="utf-8")
    assert "=== SOURCE COVERAGE (FILTERING) ===" in summary_text
    assert "Max PSMs per peptidoform: 1" in summary_text
    assert "PSMs retained: 2/4 (50.00%)" in summary_text


def _write_cli_split_mzpeak(
    path: Path,
    peptides: list[str],
    *,
    run_name: str = "cli_run",
    with_ms1: bool = True,
) -> Path:
    """Write a small valid .mzpeak archive for CLI split tests."""
    sf = SourceFileMetadata(
        name=f"{run_name}.mzML",
        location=f"file:///MSV000080001/{run_name}.mzML",
        run_id=f"MSV000080001/{run_name}.mzML",
        file_format="mzml",
        sha1="a" * 40,
    )
    records = []
    spec_idx = 0
    for idx, pep in enumerate(peptides):
        ms1_idx: int | None = None
        if with_ms1:
            ms1_idx = spec_idx
            records.append(
                make_test_record(
                    spectrum_index=ms1_idx,
                    dataset_id="MSV000080001",
                    run_id=sf.run_id,
                    source_file=sf.name,
                    scan_number=spec_idx + 1,
                    ms_level=1,
                    rt_sec=float(idx * 2 + 1),
                    mzs=[400.0 + idx],
                    intensities=[1e4],
                )
            )
            spec_idx += 1
        records.append(
            make_test_record(
                spectrum_index=spec_idx,
                dataset_id="MSV000080001",
                run_id=sf.run_id,
                source_file=sf.name,
                scan_number=spec_idx + 1,
                ms_level=2,
                rt_sec=float(idx * 2 + 2),
                precursor_spectrum_index=ms1_idx,
                precursor_mz=500.0 + idx,
                precursor_charge=2 + (idx % 2),
                annotation=pep,
                mzs=[150.0, 250.0],
                intensities=[50.0, 80.0],
            )
        )
        spec_idx += 1

    with MzPeakBatchWriter(
        path,
        run_name=run_name,
        task_id="cli_task",
    ) as writer:
        writer.add_run(iter(records), source_file=sf)
    return path


def test_split_spectra_cli_single_and_multi_input(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    # 1) Single positional .mzpeak infers prefix from stem and defaults.
    single_in = _write_cli_split_mzpeak(
        tmp_path / "dataset.mzpeak",
        [
            "AAAAAAAA",
            "CCCCCCCC",
            "DDDDDDDD",
            "EEEEEEEE",
            "FFFFFFFF",
            "GGGGGGGG",
            "HHHHHHHH",
            "KKKKKKKK",
            "MMMMMMMM",
            "PPPPPPPP",
        ],
    )
    single_out = tmp_path / "single_out"
    capsys.readouterr()
    assert (
        split_spectra_main([str(single_in), "--output-dir", str(single_out)])
        == 0
    )
    single_stdout = capsys.readouterr().out
    assert "Split 1 mzPeak archives" in single_stdout
    assert "Peptides: 10 canonical (10 annotations," in single_stdout
    assert "leakage: overlap=0," in single_stdout
    for split_name in ("train", "val", "test"):
        assert (single_out / f"dataset_{split_name}.mzpeak").is_file()
    assert (single_out / "split_report.txt").is_file()
    assert (single_out / "split_stats.json").is_file()
    single_stats = json.loads(
        (single_out / "split_stats.json").read_text(encoding="utf-8")
    )
    assert single_stats["input"]["total_ms2_psms"] == 10
    assert single_stats["leakage"]["canonical_peptide_overlap"] == 0

    # 2) --input-dir == --output-dir excludes stale outputs, with/without glob.
    multi_dir = tmp_path / "multi_dir"
    multi_dir.mkdir()
    _write_cli_split_mzpeak(
        multi_dir / "part1.mzpeak",
        ["AAAAAAAA", "AAAAAAAAR", "CCCCCCCC", "DDDDDDDD", "EEEEEEEE"],
        run_name="part1",
    )
    _write_cli_split_mzpeak(
        multi_dir / "part2.mzpeak",
        ["FFFFFFFF", "GGGGGGGG", "HHHHHHHH", "KKKKKKKK", "MMMMMMMM"],
        run_name="part2",
    )
    for split_name in ("train", "val", "test"):
        (multi_dir / f"cohort_{split_name}.mzpeak").write_bytes(b"stale")

    custom_report = tmp_path / "custom" / "report.txt"
    custom_stats = tmp_path / "custom" / "stats.json"
    assert (
        split_spectra_main(
            [
                "--input-dir",
                str(multi_dir),
                "--glob",
                "part*.mzpeak",
                "--output-dir",
                str(multi_dir),
                "--output-prefix",
                "cohort",
                "--val-size",
                "3",
                "--test-size",
                "2",
                "--max-edit-distance",
                "0.0",
                "--no-link-substrings",
                "--min-substring-length",
                "7",
                "--max-cluster-fraction",
                "0.5",
                "--seed",
                "123",
                "--ms1-flanking-scans",
                "1",
                "--ms1-rt-window",
                "120.0",
                "--task-id",
                "cli_task_id",
                "--compression-level",
                "1",
                "--report-output",
                str(custom_report),
                "--stats-output",
                str(custom_stats),
            ]
        )
        == 0
    )
    assert custom_report.is_file()
    assert custom_stats.is_file()
    multi_stats = json.loads(custom_stats.read_text(encoding="utf-8"))
    assert multi_stats["splits"]["train"]["actual_psms"] == 5
    assert multi_stats["splits"]["val"]["actual_psms"] == 3
    assert multi_stats["splits"]["test"]["actual_psms"] == 2
    assert multi_stats["config"]["link_substrings"] is False
    assert multi_stats["config"]["max_edit_distance"] == 0.0
    assert multi_stats["config"]["seed"] == 123

    # Re-running without --glob skips the newly written cohort_*.mzpeak files.
    assert (
        split_spectra_main(
            [
                "--input-dir",
                str(multi_dir),
                "--output-dir",
                str(multi_dir),
                "--output-prefix",
                "cohort",
                "--val-size",
                "2",
                "--test-size",
                "2",
            ]
        )
        == 0
    )
    same_stats = json.loads(
        (multi_dir / "split_stats.json").read_text(encoding="utf-8")
    )
    assert same_stats["input"]["total_ms2_psms"] == 10

    # 3) Error cases: missing --output-prefix, conflicting flags,
    #    missing --test-size, and zero matching input files.
    p1 = multi_dir / "part1.mzpeak"
    p2 = multi_dir / "part2.mzpeak"

    with pytest.raises((ValueError, SystemExit)):
        split_spectra_main([str(p1), str(p2), "--output-dir", str(tmp_path)])

    with pytest.raises((ValueError, SystemExit)):
        split_spectra_main(
            ["--input-dir", str(multi_dir), "--output-dir", str(tmp_path)]
        )

    with pytest.raises((ValueError, SystemExit)):
        split_spectra_main(
            [
                str(single_in),
                "--output-dir",
                str(tmp_path),
                "--split-ratios",
                "80,10,10",
                "--val-size",
                "2",
                "--test-size",
                "2",
            ]
        )

    with pytest.raises((ValueError, SystemExit)):
        split_spectra_main(
            [str(single_in), "--output-dir", str(tmp_path), "--val-size", "2"]
        )

    empty_dir = tmp_path / "empty_in"
    empty_dir.mkdir()
    with pytest.raises((ValueError, SystemExit)):
        split_spectra_main(
            [
                "--input-dir",
                str(empty_dir),
                "--output-dir",
                str(tmp_path),
                "--output-prefix",
                "empty",
            ]
        )


def _write_cli_split_mgf(
    path: Path,
    annotations: list[str],
) -> Path:
    records = [
        make_test_record(
            spectrum_index=idx,
            dataset_id="MSV000080001",
            run_id="MSV000080001/peak/run1.mzML",
            source_file="run1.mzML",
            scan_number=idx + 1,
            ms_level=2,
            rt_sec=10.0 + idx,
            precursor_mz=450.0 + idx,
            precursor_charge=2 + (idx % 2),
            annotation=ann,
        )
        for idx, ann in enumerate(annotations)
    ]
    from massivekb_extractor.mgf_io import write_mgf_file

    write_mgf_file(records, path)
    return path


def test_split_spectra_cli_mgf_mode(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    in_dir = tmp_path / "mgf_in"
    in_dir.mkdir()
    _write_cli_split_mgf(
        in_dir / "part1.mgf",
        ["AAAAAAAA", "CCCCCCCC", "DDDDDDDD", "EEEEEEEE"],
    )
    _write_cli_split_mgf(
        in_dir / "part2.mgf",
        ["FFFFFFFF", "GGGGGGGG", "HHHHHHHH", "KKKKKKKK"],
    )

    # (a) 2-way MGF split ignores MS1/compression flags and omits test.
    out_two = tmp_path / "mgf_two"
    capsys.readouterr()
    assert (
        split_spectra_main(
            [
                "--input-dir",
                str(in_dir),
                "--output-dir",
                str(out_two),
                "--output-prefix",
                "cohort",
                "--output-format",
                "mgf",
                "--val-size",
                "2",
                "--test-size",
                "0",
                "--ms1-flanking-scans",
                "1",
                "--ms1-rt-window",
                "30",
                "--compression-level",
                "1",
            ]
        )
        == 0
    )
    stdout = capsys.readouterr().out
    assert "Split 2 MGF files" in stdout
    assert (out_two / "cohort_train.mgf").is_file()
    assert (out_two / "cohort_val.mgf").is_file()
    assert not (out_two / "cohort_test.mgf").exists()
    assert (out_two / "split_report.txt").is_file()
    assert (out_two / "split_stats.json").is_file()

    stats_two = json.loads(
        (out_two / "split_stats.json").read_text(encoding="utf-8")
    )
    assert stats_two["input"]["total_ms2_psms"] == 8
    assert stats_two["splits"]["train"]["actual_psms"] == 6
    assert stats_two["splits"]["val"]["actual_psms"] == 2
    assert stats_two["splits"]["test"]["actual_psms"] == 0
    assert stats_two["leakage"]["canonical_peptide_overlap"] == 0

    seqs_by_split: dict[str, set[str]] = {}
    for sname in ("train", "val"):
        with mgf.MGF(str(out_two / f"cohort_{sname}.mgf")) as reader:
            specs = list(reader)
        assert len(specs) == stats_two["splits"][sname]["actual_psms"]
        seqs_by_split[sname] = {s["params"]["seq"] for s in specs}
    assert not (seqs_by_split["train"] & seqs_by_split["val"])

    # (b) --input-dir == --output-dir excludes stale cohort_*.mgf.
    for sname in ("train", "val", "test"):
        (in_dir / f"cohort_{sname}.mgf").write_text(
            "BEGIN IONS\nTITLE=stale\nSEQ=ZZZZZZZZ\n100 10\nEND IONS\n",
            encoding="utf-8",
        )
    assert (
        split_spectra_main(
            [
                "--input-dir",
                str(in_dir),
                "--output-dir",
                str(in_dir),
                "--output-prefix",
                "cohort",
                "--output-format",
                "mgf",
                "--val-size",
                "2",
                "--test-size",
                "2",
            ]
        )
        == 0
    )
    stats_rerun = json.loads(
        (in_dir / "split_stats.json").read_text(encoding="utf-8")
    )
    assert stats_rerun["input"]["total_ms2_psms"] == 8
    for sname in ("train", "val", "test"):
        assert "ZZZZZZZZ" not in (in_dir / f"cohort_{sname}.mgf").read_text(
            encoding="utf-8"
        )


def test_cli_asymmetric_ms1_flanking_and_no_ms1_roundtrip(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.chdir(tmp_path)
    mirror = tmp_path / "mirror"
    run_rel = "MSV000080001/peak/run1.mzML"
    (mirror / run_rel).parent.mkdir(parents=True, exist_ok=True)
    write_mzml(
        mirror / run_rel,
        [
            SyntheticSpectrum(
                "scan=1", 1, 10.0, mzs=(400.0,), intensities=(100.0,)
            ),
            SyntheticSpectrum(
                "scan=2",
                2,
                12.0,
                precursor_ref="scan=1",
                precursor_mz=401.2,
                precursor_charge=2,
                mzs=(150.0,),
                intensities=(50.0,),
            ),
            SyntheticSpectrum(
                "scan=3", 1, 20.0, mzs=(410.0,), intensities=(110.0,)
            ),
        ],
    )
    group_tsv = tmp_path / "batch.tsv"
    with group_tsv.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh, delimiter="\t")
        writer.writerow(["filename", "scan", "annotation", "charge"])
        writer.writerow([run_rel, "2", "PEPTIDE", "2"])

    # 1) extract-run with 1,0 -> strictly parent MS1 + MS2.
    out_1_0 = tmp_path / "ext_1_0.mzpeak"
    stats_1_0 = tmp_path / "ext_1_0.stats.json"
    assert (
        extract_run_main(
            [
                str(group_tsv),
                "--output",
                str(out_1_0),
                "--stats-output",
                str(stats_1_0),
                "--local-mirror-dir",
                str(mirror),
                "--ms1-flanking-scans",
                "1,0",
                "--task-id",
                "cli_asym",
            ]
        )
        == 0
    )
    s_1_0 = json.loads(stats_1_0.read_text(encoding="utf-8"))
    assert s_1_0["ms1_count"] == 1
    assert s_1_0["ms2_count"] == 1

    # 2) extract-run with 0,0 -> strictly 0 MS1 (MS2-only).
    out_0_0 = tmp_path / "ext_0_0.mzpeak"
    stats_0_0 = tmp_path / "ext_0_0.stats.json"
    assert (
        extract_run_main(
            [
                str(group_tsv),
                "--output",
                str(out_0_0),
                "--stats-output",
                str(stats_0_0),
                "--local-mirror-dir",
                str(mirror),
                "--ms1-flanking-scans",
                "0,0",
                "--task-id",
                "cli_asym",
            ]
        )
        == 0
    )
    s_0_0 = json.loads(stats_0_0.read_text(encoding="utf-8"))
    assert s_0_0["ms1_count"] == 0
    assert s_0_0["ms2_count"] == 1

    # 3) extract-run with contradictory disjoint active sides -> exit 1.
    assert (
        extract_run_main(
            [
                str(group_tsv),
                "--output",
                str(tmp_path / "ext_bad.mzpeak"),
                "--stats-output",
                str(tmp_path / "ext_bad.stats.json"),
                "--local-mirror-dir",
                str(mirror),
                "--ms1-flanking-scans",
                "2,0",
                "--ms1-rt-window",
                "0,30",
                "--task-id",
                "cli_asym",
            ]
        )
        == 1
    )

    # 4) merge-spectra records asymmetric strings in provenance.
    merged = tmp_path / "merged_asym.mzpeak"
    assert (
        merge_spectra_main(
            [
                str(out_1_0),
                "--output",
                str(merged),
                "--task-id",
                "cli_asym",
                "--ms1-flanking-scans",
                "1,0",
                "--ms1-rt-window",
                "30,0",
            ]
        )
        == 0
    )
    dp_merge = read_dp_params(merged)
    assert dp_merge["ms1_flanking_scans"] == "1,0"
    assert dp_merge["ms1_rt_window_sec"] == "30,0"

    # 5) split-spectra: 1,0 keeps parent MS1s; 0 strips all MS1s.
    flank_in = _write_cli_split_mzpeak(
        tmp_path / "split_in.mzpeak",
        [
            "AAAAAAAA",
            "CCCCCCCC",
            "DDDDDDDD",
            "EEEEEEEE",
            "FFFFFFFF",
            "GGGGGGGG",
        ],
    )
    out_sp_10 = tmp_path / "sp_10"
    assert (
        split_spectra_main(
            [
                str(flank_in),
                "--output-dir",
                str(out_sp_10),
                "--output-prefix",
                "p10",
                "--val-size",
                "2",
                "--test-size",
                "0",
                "--ms1-flanking-scans",
                "1,0",
            ]
        )
        == 0
    )
    sp10_stats = json.loads(
        (out_sp_10 / "split_stats.json").read_text(encoding="utf-8")
    )
    assert sp10_stats["splits"]["train"]["ms1_spectra_written"] > 0
    assert sp10_stats["splits"]["val"]["ms1_spectra_written"] > 0
    assert (
        read_dp_params(out_sp_10 / "p10_train.mzpeak")["ms1_flanking_scans"]
        == "1,0"
    )

    out_sp_0 = tmp_path / "sp_zero"
    assert (
        split_spectra_main(
            [
                str(flank_in),
                "--output-dir",
                str(out_sp_0),
                "--output-prefix",
                "p_zero",
                "--val-size",
                "2",
                "--test-size",
                "0",
                "--ms1-flanking-scans",
                "0",
            ]
        )
        == 0
    )
    sp0_stats = json.loads(
        (out_sp_0 / "split_stats.json").read_text(encoding="utf-8")
    )
    assert sp0_stats["splits"]["train"]["ms1_spectra_written"] == 0
    assert sp0_stats["splits"]["val"]["ms1_spectra_written"] == 0
    assert (
        read_dp_params(out_sp_0 / "p_zero_train.mzpeak")["ms1_flanking_scans"]
        == 0
    )


def test_cli_combine_metadata_end_to_end_pipeline(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.chdir(tmp_path)
    mirror = tmp_path / "mirror"
    run1_rel = "MSV000080001/peak/run1.mzML"
    run2_rel = "MSV000080002/peak/run2.mzML"
    (mirror / run1_rel).parent.mkdir(parents=True)
    (mirror / run2_rel).parent.mkdir(parents=True)

    write_mzml(
        mirror / run1_rel,
        [
            SyntheticSpectrum(
                "scan=1", 1, 10.0, mzs=(400.0,), intensities=(1e4,)
            ),
            SyntheticSpectrum(
                "scan=2",
                2,
                12.0,
                precursor_ref="scan=1",
                precursor_mz=400.2,
                precursor_charge=2,
                dissociation="HCD",
                mzs=(150.1, 250.2),
                intensities=(50.0, 80.0),
            ),
            SyntheticSpectrum(
                "scan=3",
                2,
                14.0,
                precursor_ref="scan=1",
                precursor_mz=450.2,
                precursor_charge=2,
                dissociation="HCD",
                mzs=(160.1, 260.2),
                intensities=(60.0, 90.0),
            ),
            SyntheticSpectrum(
                "scan=4",
                2,
                16.0,
                precursor_ref="scan=1",
                precursor_mz=500.2,
                precursor_charge=2,
                dissociation="HCD",
                mzs=(170.1, 270.2),
                intensities=(70.0, 95.0),
            ),
        ],
        indexed=True,
    )
    write_mzml(
        mirror / run2_rel,
        [
            SyntheticSpectrum(
                "scan=1", 1, 20.0, mzs=(500.0,), intensities=(1e4,)
            ),
            SyntheticSpectrum(
                "scan=2",
                2,
                22.0,
                precursor_ref="scan=1",
                precursor_mz=500.2,
                precursor_charge=2,
                dissociation="HCD",
                mzs=(180.1, 280.2),
                intensities=(55.0, 85.0),
            ),
            SyntheticSpectrum(
                "scan=3",
                2,
                24.0,
                precursor_ref="scan=1",
                precursor_mz=550.2,
                precursor_charge=3,
                dissociation="HCD",
                mzs=(190.1, 290.2),
                intensities=(65.0, 75.0),
            ),
        ],
        indexed=True,
    )

    tsv1 = tmp_path / "taskA.tsv"
    tsv2 = tmp_path / "taskB.tsv"
    with tsv1.open("w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh, delimiter="\t", lineterminator="\n")
        w.writerow(["filename", "scan", "annotation", "charge"])
        w.writerow([run1_rel, "2", "M+15.995PEPTIDE", "2+"])
        w.writerow([run1_rel, "3", "CONFLICTA", "2"])
        w.writerow([run1_rel, "4", "SHAREDPEP", "2"])

    with tsv2.open("w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh, delimiter="\t", lineterminator="\n")
        w.writerow(["filename", "scan", "annotation", "charge"])
        w.writerow([run1_rel, "2", "M[Oxidation]PEPTIDE", "2"])
        w.writerow([run1_rel, "3", "CONFLICTB", "2"])
        w.writerow([run2_rel, "2", "SHAREDPEP", "2"])
        w.writerow([run2_rel, "3", "UNIQUEB", "3"])

    combined_tsv = tmp_path / "combined.tsv"
    combine_stats = tmp_path / "combine_metadata_stats.json"
    assert (
        combine_metadata_main(
            [
                str(tsv1),
                str(tsv2),
                "--output",
                str(combined_tsv),
                "--source-label",
                "taskA",
                "--source-label",
                "taskB",
                "--stats-output",
                str(combine_stats),
            ]
        )
        == 0
    )

    filtered_tsv = tmp_path / "filtered.tsv"
    filter_stats = tmp_path / "source_coverage_stats.json"
    assert (
        filter_psms_main(
            [
                str(combined_tsv),
                "--output",
                str(filtered_tsv),
                "--max-psms-per-peptidoform",
                "1",
                "--stats-output",
                str(filter_stats),
            ]
        )
        == 0
    )

    groups_dir = tmp_path / "groups"
    manifest = tmp_path / "manifest.tsv"
    assert (
        group_tsv_main(
            [
                str(filtered_tsv),
                "filename",
                str(groups_dir),
                "--manifest",
                str(manifest),
                "--runs-per-task",
                "10",
                "--normalize-paths",
                "--project-columns",
                "--convert-proforma",
            ]
        )
        == 0
    )

    extracted_dir = tmp_path / "extracted"
    stats_dir = tmp_path / "stats"
    extracted_dir.mkdir()
    stats_dir.mkdir()
    for grp_tsv in sorted(groups_dir.glob("*.tsv")):
        gid = grp_tsv.stem
        assert (
            extract_run_main(
                [
                    str(grp_tsv),
                    "--group-id",
                    gid,
                    "--output",
                    str(extracted_dir / f"{gid}.mzpeak"),
                    "--stats-output",
                    str(stats_dir / f"{gid}.stats.json"),
                    "--task-id",
                    "taskA,taskB",
                    "--local-mirror-dir",
                    str(mirror),
                ]
            )
            == 0
        )

    merged_mzpeak = tmp_path / "massivekb_taskA_taskB.mzpeak"
    assert (
        merge_spectra_main(
            [
                "--input-dir",
                str(extracted_dir),
                "--output",
                str(merged_mzpeak),
                "--task-id",
                "taskA,taskB",
                "--run-id",
                "massivekb_taskA_taskB",
            ]
        )
        == 0
    )

    summary_txt = tmp_path / "processing_summary.txt"
    failed_csv = tmp_path / "failed_processes.csv"
    assert (
        summarize_run_main(
            [
                "--manifest",
                str(manifest),
                "--stats-dir",
                str(stats_dir),
                "--task-id",
                "taskA,taskB",
                "--summary-output",
                str(summary_txt),
                "--failed-output",
                str(failed_csv),
                "--combine-stats",
                str(combine_stats),
                "--filter-stats",
                str(filter_stats),
            ]
        )
        == 0
    )

    dp_params = read_dp_params(merged_mzpeak)
    assert dp_params["MassIVE-KB task_id"] == "taskA,taskB"
    with zipfile.ZipFile(merged_mzpeak, "r") as zf:
        meta_tbl = pq.read_table(
            io.BytesIO(zf.read("spectra_metadata.parquet"))
        )

    anns = sorted(meta_tbl.column("opt_annotation").to_pylist())
    assert anns == ["M[Oxidation]PEPTIDE", "SHAREDPEP", "UNIQUEB"]

    summary_text = summary_txt.read_text(encoding="utf-8")
    assert "Task IDs: taskA, taskB" in summary_text
    assert "=== METADATA COMBINATION ===" in summary_text
    assert "Input sources: 2 (taskA, taskB)" in summary_text
    assert "Exact duplicates dropped: 1" in summary_text
    assert "Conflicting scans dropped: 1 (2 rows)" in summary_text
    assert "=== SOURCE COVERAGE (FILTERING) ===" in summary_text

    # Verify disabled annotation/charge flags and mismatched label error.
    no_ann_out = tmp_path / "no_ann.tsv"
    assert (
        combine_metadata_main(
            [
                str(tsv1),
                str(tsv2),
                "--output",
                str(no_ann_out),
                "--annotation-column",
                "",
                "--charge-column",
                "",
            ]
        )
        == 0
    )
    with no_ann_out.open("r", encoding="utf-8", newline="") as fh:
        assert next(csv.reader(fh, delimiter="\t")) == ["filename", "scan"]

    with pytest.raises(ValueError, match="source_labels"):
        combine_metadata_main(
            [
                str(tsv1),
                str(tsv2),
                "--output",
                str(tmp_path / "bad_lbl.tsv"),
                "--source-label",
                "only_one",
            ]
        )

    # Leading-dash source labels work via --source-label=<value>.
    dash_stats = tmp_path / "dash_stats.json"
    assert (
        combine_metadata_main(
            [
                str(tsv1),
                str(tsv2),
                "--output",
                str(tmp_path / "dash_out.tsv"),
                "--source-label=-cohortA.tsv",
                "--source-label=-cohortB.tsv",
                "--stats-output",
                str(dash_stats),
            ]
        )
        == 0
    )
    dash_payload = json.loads(dash_stats.read_text(encoding="utf-8"))
    assert [s["label"] for s in dash_payload["sources"]] == [
        "-cohortA.tsv",
        "-cohortB.tsv",
    ]
