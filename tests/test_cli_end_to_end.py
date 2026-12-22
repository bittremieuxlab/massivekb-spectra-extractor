"""End-to-end CLI tests simulating the full Nextflow pipeline stages."""

from __future__ import annotations

import csv
import io
import json
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

import pyarrow.parquet as pq
from conftest import SyntheticSpectrum, write_mzml, write_mzxml
from pyteomics import mgf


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


def test_full_pipeline_cli_mzpeak_with_ms1_and_partial_failure(
    tmp_path: Path,
) -> None:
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

    # Create raw MassIVE-KB TSV with 2 valid runs and 1 missing run.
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
    res = _run_cli(
        "massivekb-group-tsv",
        str(raw_tsv),
        "filename",
        str(groups_dir),
        "--manifest",
        str(manifest),
        cwd=tmp_path,
    )
    assert res.returncode == 0, res.stderr

    # Stage 2: massivekb-extract-run per group (default output_format=mzpeak)
    per_run_mzpeaks: list[str] = []
    stats_files: list[str] = []
    failed_exit_codes: list[int] = []
    for grp_tsv in sorted(groups_dir.glob("*.tsv")):
        gid = grp_tsv.stem
        out_mzp = tmp_path / f"{gid}.mzpeak"
        out_stats = tmp_path / f"{gid}.stats.json"
        ex = _run_cli(
            "massivekb-extract-run",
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
            cwd=tmp_path,
        )
        if ex.returncode == 0:
            per_run_mzpeaks.append(str(out_mzp))
            stats_files.append(str(out_stats))
        else:
            failed_exit_codes.append(ex.returncode)

    assert len(per_run_mzpeaks) == 2
    assert len(failed_exit_codes) == 1
    assert failed_exit_codes[0] in (1, 75)

    # Stage 3: massivekb-merge-spectra (default output_format=mzpeak)
    merged_mzp = tmp_path / "massivekb_testtask.mzpeak"
    m_res = _run_cli(
        "massivekb-merge-spectra",
        "--output",
        str(merged_mzp),
        "--task-id",
        "testtask",
        "--ms1-flanking-scans",
        "1",
        *per_run_mzpeaks,
        cwd=tmp_path,
    )
    assert m_res.returncode == 0, m_res.stderr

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
    s_res = _run_cli(
        "massivekb-summarize-run",
        "--manifest",
        str(manifest),
        "--task-id",
        "testtask",
        "--summary-output",
        str(summary_txt),
        "--failed-output",
        str(failed_csv),
        *stats_files,
        cwd=tmp_path,
    )
    assert s_res.returncode == 0, s_res.stderr
    assert "Succeeded: 2" in summary_txt.read_text(encoding="utf-8")
    assert "Failed: 1" in summary_txt.read_text(encoding="utf-8")


def test_full_pipeline_cli_mgf_mode(tmp_path: Path) -> None:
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
    res = _run_cli(
        "massivekb-extract-run",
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
        cwd=tmp_path,
    )
    assert res.returncode == 0, res.stderr

    merged = tmp_path / "merged.mgf"
    m_res = _run_cli(
        "massivekb-merge-spectra",
        "--output",
        str(merged),
        "--output-format",
        "mgf",
        str(out_mgf),
        cwd=tmp_path,
    )
    assert m_res.returncode == 0, m_res.stderr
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
    m_res = _run_cli(
        "massivekb-merge-spectra",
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
        cwd=tmp_path,
    )
    assert m_res.returncode == 0, m_res.stderr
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
    s_res = _run_cli(
        "massivekb-summarize-run",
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
        cwd=tmp_path,
    )
    assert s_res.returncode == 0, s_res.stderr
    assert "Succeeded: 0" in summary.read_text(encoding="utf-8")
    assert "Failed: 1" in summary.read_text(encoding="utf-8")


def test_batched_extract_and_merge_emit_progress_and_timing_logs(
    tmp_path: Path,
) -> None:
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
    ex = _run_cli(
        "massivekb-extract-run",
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
        cwd=tmp_path,
    )
    assert ex.returncode == 0, ex.stderr
    assert "[1/3]" in ex.stderr
    assert "[2/3]" in ex.stderr
    assert "[3/3]" in ex.stderr
    assert f"INFO [1/3] {cached_rel}: 1 MS2, 1 MS1 (" in ex.stderr
    assert ", cache)" in ex.stderr
    assert f"WARNING [2/3] {missing_rel}: FAILED (" in ex.stderr
    assert f"INFO [3/3] {ok_rel}: 1 MS2, 1 MS1 (" in ex.stderr
    assert ", mirror)" in ex.stderr
    assert (
        "INFO Batch batch_msv: 2/3 runs succeeded (2 MS2, 2 MS1) in "
        in ex.stderr
    )

    # Single-run permanent failure keeps EXTRACTOR_ERROR as the final line.
    fail_tsv = tmp_path / "only_missing.tsv"
    fail_tsv.write_text(
        f"filename\tscan\tannotation\tcharge\n{missing_rel}\t2\tPEPC\t2\n",
        encoding="utf-8",
    )
    fail_ex = _run_cli(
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
    assert fail_ex.returncode in (1, 75)
    assert (
        fail_ex.stderr.strip().splitlines()[-1].startswith("EXTRACTOR_ERROR: ")
    )

    merged = tmp_path / "merged.mzpeak"
    m_res = _run_cli(
        "massivekb-merge-spectra",
        "--output",
        str(merged),
        "--task-id",
        "logtask",
        str(out_mzp),
        cwd=tmp_path,
    )
    assert m_res.returncode == 0, m_res.stderr
    assert "Merged 1 mzPeak archives (4 spectra)" in m_res.stdout
    assert "s)" in m_res.stdout
    # Pre-seeded cache file without .sha1 gets a persisted .sha1 sidecar.
    assert (cache_dir / f"{cached_rel}.sha1").is_file()


def test_all_clis_report_version(tmp_path: Path) -> None:
    from massivekb_extractor import __version__

    for cmd in (
        "massivekb-download-metadata",
        "massivekb-filter-psms",
        "massivekb-group-tsv",
        "massivekb-extract-run",
        "massivekb-merge-spectra",
        "massivekb-summarize-run",
    ):
        res = _run_cli(cmd, "--version", cwd=tmp_path)
        assert res.returncode == 0, res.stderr
        assert __version__ in res.stdout


def test_merge_cli_rejects_missing_and_deduplicates_inputs(
    tmp_path: Path,
) -> None:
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
    ex = _run_cli(
        "massivekb-extract-run",
        str(tsv),
        "--group-id",
        "g1",
        "--output",
        str(out_mzp),
        "--local-mirror-dir",
        str(mirror),
        cwd=tmp_path,
    )
    assert ex.returncode == 0, ex.stderr

    # Missing explicit file must fail rather than silently skipping.
    bad_merge = _run_cli(
        "massivekb-merge-spectra",
        "--output",
        str(tmp_path / "bad.mzpeak"),
        str(out_mzp),
        str(tmp_path / "nonexistent.mzpeak"),
        cwd=tmp_path,
    )
    assert bad_merge.returncode != 0
    assert "Input file not found" in bad_merge.stderr

    # Duplicate explicit paths must be deduplicated cleanly.
    dedup = tmp_path / "dedup.mzpeak"
    ok_merge = _run_cli(
        "massivekb-merge-spectra",
        "--output",
        str(dedup),
        str(out_mzp),
        str(out_mzp),
        cwd=tmp_path,
    )
    assert ok_merge.returncode == 0, ok_merge.stderr
    assert "Merged 1 mzPeak archives (1 spectra)" in ok_merge.stdout


def test_extract_run_emit_failure_stats_preserves_single_run_error(
    tmp_path: Path,
) -> None:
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
    ex = _run_cli(
        "massivekb-extract-run",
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
        cwd=tmp_path,
    )
    assert ex.returncode == 0, ex.stderr
    assert out_mzp.is_file()
    stats = json.loads(out_stats.read_text(encoding="utf-8"))
    assert stats["succeeded_runs"] == 0
    assert stats["failed_runs"] == 1
    assert "ScanLookupError" in stats["runs"][0]["error_message"]


def test_filter_psms_cli_end_to_end_and_group_convert_proforma(
    tmp_path: Path,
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
    f_res = _run_cli(
        "massivekb-filter-psms",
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
        cwd=tmp_path,
    )
    assert f_res.returncode == 0, f_res.stderr
    assert "Filtered" in f_res.stdout
    assert "2/4" in f_res.stdout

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
    n_res = _run_cli(
        "massivekb-filter-psms",
        str(raw_tsv),
        "--output",
        str(raw_out),
        "--stats-output",
        str(raw_stats_json),
        "--no-normalize-paths",
        "--no-massive-path-rewrites",
        cwd=tmp_path,
    )
    assert n_res.returncode == 0, n_res.stderr
    with raw_out.open("r", encoding="utf-8", newline="") as handle:
        raw_rows = list(csv.DictReader(handle, delimiter="\t"))
    assert len(raw_rows) == 2
    assert stats["runs_before"]["total_sources"] == 2
    raw_stats = json.loads(raw_stats_json.read_text(encoding="utf-8"))
    assert raw_stats["runs_before"]["total_sources"] == 3

    # Downstream massivekb-group-tsv --convert-proforma on raw TSV.
    raw_groups = tmp_path / "raw_groups"
    raw_manifest = tmp_path / "raw_manifest.tsv"
    g_raw = _run_cli(
        "massivekb-group-tsv",
        str(raw_tsv),
        "filename",
        str(raw_groups),
        "--manifest",
        str(raw_manifest),
        "--project-columns",
        "--normalize-paths",
        "--convert-proforma",
        cwd=tmp_path,
    )
    assert g_raw.returncode == 0, g_raw.stderr
    grouped_anns: list[str] = []
    for batch_file in sorted(raw_groups.glob("*.tsv")):
        with batch_file.open("r", encoding="utf-8", newline="") as handle:
            grouped_anns.extend(
                r["annotation"] for r in csv.DictReader(handle, delimiter="\t")
            )
    assert set(grouped_anns) == {
        "C[Carbamidomethyl]M[Oxidation]K",
        "[Acetyl]-PEPTIDE",
    }

    # Downstream massivekb-group-tsv + summarize-run --filter-stats.
    groups_dir = tmp_path / "groups"
    manifest = tmp_path / "manifest.tsv"
    g_res = _run_cli(
        "massivekb-group-tsv",
        str(filtered_tsv),
        "filename",
        str(groups_dir),
        "--manifest",
        str(manifest),
        "--project-columns",
        "--convert-proforma",
        cwd=tmp_path,
    )
    assert g_res.returncode == 0, g_res.stderr

    stats_dir = tmp_path / "stats"
    stats_dir.mkdir()
    summary_txt = tmp_path / "processing_summary.txt"
    failed_csv = tmp_path / "failed_processes.csv"
    s_res = _run_cli(
        "massivekb-summarize-run",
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
        cwd=tmp_path,
    )
    assert s_res.returncode == 0, s_res.stderr
    summary_text = summary_txt.read_text(encoding="utf-8")
    assert "=== SOURCE COVERAGE (FILTERING) ===" in summary_text
    assert "Max PSMs per peptidoform: 1" in summary_text
    assert "PSMs retained: 2/4 (50.00%)" in summary_text
    assert "Unique peptidoform ions: 2" in summary_text
    assert "Dataset coverage:" in summary_text
    assert "Run coverage:" in summary_text
    assert "Effective datasets:" in summary_text
