"""Nextflow lint, stub, and end-to-end pipeline integration tests."""

from __future__ import annotations

import csv
import io
import json
import os
import shutil
import subprocess
import zipfile
from pathlib import Path

import pyarrow.parquet as pq
import pytest
from conftest import SyntheticSpectrum, write_mzml, write_mzxml
from pyteomics import mgf

from massivekb_extractor.mzpeak_io import merge_mzpeak_files

REPO_ROOT = Path(__file__).resolve().parent.parent
NEXTFLOW_BIN = shutil.which("nextflow")

pytestmark = pytest.mark.skipif(
    NEXTFLOW_BIN is None,
    reason="nextflow executable not available on PATH",
)


def _run_nextflow(cwd: Path, *args: str) -> subprocess.CompletedProcess[str]:
    assert NEXTFLOW_BIN is not None
    env = dict(os.environ)
    env["NXF_DISABLE_CHECK_LATEST"] = "true"
    return subprocess.run(
        [
            NEXTFLOW_BIN,
            "run",
            str(REPO_ROOT),
            "-ansi-log",
            "false",
            # Cap process_medium (16 GB default) for CI runners (~15.6 GB).
            "--max_cpus",
            "2",
            "--max_memory",
            "2.GB",
            "--max_time",
            "1.h",
            *args,
        ],
        cwd=cwd,
        env=env,
        text=True,
        capture_output=True,
        check=False,
    )


def test_nextflow_lint_passes(tmp_path: Path) -> None:
    assert NEXTFLOW_BIN is not None
    nf_files = sorted(
        [
            REPO_ROOT / "main.nf",
            REPO_ROOT / "nextflow.config",
            *(REPO_ROOT / "conf").glob("*.config"),
            *(REPO_ROOT / "workflows").glob("*.nf"),
            *(REPO_ROOT / "modules").rglob("*.nf"),
        ]
    )
    assert len(nf_files) == 13
    res = subprocess.run(
        [NEXTFLOW_BIN, "lint", *(str(p) for p in nf_files)],
        cwd=tmp_path,
        text=True,
        capture_output=True,
        check=False,
    )
    assert res.returncode == 0, res.stdout + res.stderr


def test_nextflow_stub_run_default_and_custom_outdir(tmp_path: Path) -> None:
    # Default outdir resolves to results_<task_id> inside cwd.
    default_cwd = tmp_path / "default_run"
    default_cwd.mkdir()
    res_def = _run_nextflow(
        default_cwd,
        "--task_id",
        "stubdef",
        "-stub-run",
    )
    assert res_def.returncode == 0, res_def.stdout + res_def.stderr
    assert sorted(
        p.name for p in (default_cwd / "results_stubdef").glob("*")
    ) == [
        "failed_processes.csv",
        "massivekb_stubdef.mzpeak",
        "processing_summary.txt",
        "source_coverage_report.txt",
        "source_coverage_stats.json",
    ]

    # Explicit --outdir overrides the default destination.
    custom_cwd = tmp_path / "custom_run"
    custom_cwd.mkdir()
    outdir = custom_cwd / "stub_results"
    res = _run_nextflow(
        custom_cwd,
        "--task_id",
        "stub123",
        "--outdir",
        str(outdir),
        "-stub-run",
    )
    assert res.returncode == 0, res.stdout + res.stderr
    assert sorted(p.name for p in outdir.glob("*")) == [
        "failed_processes.csv",
        "massivekb_stub123.mzpeak",
        "processing_summary.txt",
        "source_coverage_report.txt",
        "source_coverage_stats.json",
    ]

    # Uncapped mode (--max_psms_per_peptidoform 0) skips FILTER_PSMS.
    uncapped_cwd = tmp_path / "uncapped_run"
    uncapped_cwd.mkdir()
    res_uncapped = _run_nextflow(
        uncapped_cwd,
        "--task_id",
        "stub0",
        "--max_psms_per_peptidoform",
        "0",
        "-stub-run",
    )
    assert res_uncapped.returncode == 0, (
        res_uncapped.stdout + res_uncapped.stderr
    )
    assert sorted(
        p.name for p in (uncapped_cwd / "results_stub0").glob("*")
    ) == [
        "failed_processes.csv",
        "massivekb_stub0.mzpeak",
        "processing_summary.txt",
    ]


def test_nextflow_batched_usi_disambiguation_retry_failed_and_mgf(
    tmp_path: Path,
) -> None:
    mirror = tmp_path / "mirror"
    # Dataset 1 has two runs with the SAME basename in different folders
    # (exercises HUPO-PSI USI 1.0.0 [subFolder] prefix) + 1 missing run.
    r1 = "MSV000085129/peak/CaCo01/QC_2.mzML"
    r2 = "MSV000085129/peak/Ctrl01/QC_2.mzML"
    r3 = "MSV000085129/peak/missing_in_batch.mzML"
    r4 = "MSV000080002/peak/run2.mzXML"
    (mirror / r1).parent.mkdir(parents=True)
    (mirror / r2).parent.mkdir(parents=True)
    (mirror / r4).parent.mkdir(parents=True)

    write_mzml(
        mirror / r1,
        [
            SyntheticSpectrum(
                "controllerType=0 controllerNumber=1 scan=1",
                1,
                30.0,
                representation="profile",
                mzs=(400.0, 500.0),
                intensities=(1e4, 2e4),
            ),
            SyntheticSpectrum(
                "controllerType=0 controllerNumber=1 scan=2",
                2,
                33.0,
                precursor_ref="controllerType=0 controllerNumber=1 scan=1",
                precursor_mz=400.2,
                precursor_charge=2,
                dissociation="HCD",
                collision_energy=28.0,
                mzs=(150.1, 250.2),
                intensities=(50.0, 80.0),
            ),
            SyntheticSpectrum(
                "controllerType=0 controllerNumber=1 scan=3",
                1,
                36.0,
                representation="profile",
                mzs=(405.0,),
                intensities=(1e4,),
            ),
        ],
        indexed=True,
    )
    write_mzml(
        mirror / r2,
        [
            SyntheticSpectrum(
                "scan=1", 1, 40.0, mzs=(420.0,), intensities=(1e4,)
            ),
            SyntheticSpectrum(
                "scan=2",
                2,
                42.0,
                precursor_ref="scan=1",
                precursor_mz=420.2,
                precursor_charge=2,
                dissociation="HCD",
                mzs=(160.1,),
                intensities=(70.0,),
            ),
        ],
        indexed=True,
    )
    write_mzxml(
        mirror / r4,
        [
            SyntheticSpectrum(
                "1", 1, 10.0, scan_num=1, mzs=(500.0,), intensities=(2e4,)
            ),
            SyntheticSpectrum(
                "2",
                2,
                12.0,
                scan_num=2,
                precursor_ref="1",
                precursor_mz=500.3,
                precursor_charge=3,
                dissociation="HCD",
                mzs=(180.5,),
                intensities=(90.0,),
            ),
        ],
    )

    raw_tsv = tmp_path / "psms.tsv"
    with raw_tsv.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, delimiter="\t")
        writer.writerow(["filename", "scan", "annotation", "charge"])
        writer.writerow([r1, "2", "PEPTIDEA", "2"])
        writer.writerow([r2, "2", "PEPTIDEB", "2"])
        writer.writerow([r3, "2", "PEPTIDEC", "2"])
        writer.writerow([r4, "2", "PEPTIDED", "3"])

    run1_dir = tmp_path / "nf_run1"
    run1_dir.mkdir()
    out1 = run1_dir / "results"
    cache_dir = tmp_path / "dl_cache"
    common_args = [
        "--task_id",
        "nftest",
        "--metadata_tsv",
        str(raw_tsv),
        "--local_mirror_dir",
        str(mirror),
        "--download_cache_dir",
        str(cache_dir),
        "--runs_per_task",
        "10",
        "--ms1_flanking_scans",
        "1",
        "--ms1_rt_window",
        "30",
        "--ftp_host",
        "127.0.0.1",
        "--ftp_timeout",
        "1",
        "--ftp_max_retries",
        "1",
        "--max_retries",
        "1",
    ]

    # Run 1: r3 fails inside MSV000085129 batch; r1, r2, r4 succeed.
    res1 = _run_nextflow(run1_dir, *common_args, "--outdir", str(out1))
    assert res1.returncode == 0, res1.stdout + res1.stderr
    assert "MassIVE-KB Spectra Extractor" in res1.stdout
    assert "Flanking MS1" in res1.stdout
    assert "+/-1 scans" in res1.stdout
    assert "+/-30 s" in res1.stdout
    assert "10 runs/task" in res1.stdout
    assert "Local mirror" in res1.stdout
    assert "Download cache" in res1.stdout
    assert "Pipeline completed in " in res1.stdout
    assert "3/4 succeeded (75.00%), 1 failed" in res1.stdout
    assert "3 MS2, 4 MS1 (7 total; 4 target PSMs)" in res1.stdout
    assert "--retry_failed" in res1.stdout
    sum1 = (out1 / "processing_summary.txt").read_text(encoding="utf-8")
    assert "Succeeded: 3" in sum1
    assert "Failed: 1" in sum1

    # Verify PSI USI 1.0.0 [subFolder] disambiguation in merged mzPeak.
    merged1 = out1 / "massivekb_nftest.mzpeak"
    with zipfile.ZipFile(merged1, "r") as zf:
        idx = json.loads(zf.read("mzpeak_index.json").decode("utf-8"))
        assert idx["metadata"]["run"]["id"] == "massivekb_nftest"
        assert len(idx["metadata"]["file_description"]["source_files"]) == 3
        spec_tbl = pq.read_table(
            io.BytesIO(zf.read("spectra_metadata.parquet"))
        )
        # r1: 2 MS1 + 1 MS2, r2: 1 MS1 + 1 MS2, r4: 1 MS1 + 1 MS2 = 7.
        assert spec_tbl.num_rows == 7
        usis = set(spec_tbl["opt_usi"].to_pylist())
        assert "mzspec:MSV000085129:[peak/CaCo01]QC_2.mzML:scan:2" in usis
        assert "mzspec:MSV000085129:[peak/Ctrl01]QC_2.mzML:scan:2" in usis
        assert "mzspec:MSV000080002:run2.mzXML:scan:2" in usis

    # Fix r3 and retry ONLY failed runs via --retry_failed.
    (mirror / r3).parent.mkdir(parents=True, exist_ok=True)
    write_mzml(
        mirror / r3,
        [
            SyntheticSpectrum(
                "scan=1", 1, 50.0, mzs=(600.0,), intensities=(3e4,)
            ),
            SyntheticSpectrum(
                "scan=2",
                2,
                52.0,
                precursor_ref="scan=1",
                precursor_mz=600.4,
                precursor_charge=2,
                mzs=(220.2,),
                intensities=(120.0,),
            ),
        ],
    )
    retry_dir = tmp_path / "nf_retry"
    retry_dir.mkdir()
    out_retry = retry_dir / "results"
    res2 = _run_nextflow(
        retry_dir,
        *common_args,
        "--retry_failed",
        str(out1 / "failed_processes.csv"),
        "--outdir",
        str(out_retry),
    )
    assert res2.returncode == 0, res2.stdout + res2.stderr
    assert "Retry filter" in res2.stdout
    assert "1/1 succeeded (100.00%)" in res2.stdout
    assert "--retry_failed" not in res2.stdout
    sum2 = (out_retry / "processing_summary.txt").read_text(encoding="utf-8")
    assert "Total runs: 1" in sum2
    assert "Succeeded: 1" in sum2
    assert "Failed: 0" in sum2

    # Combine initial + retry archives into one final archive cleanly.
    final_combined = tmp_path / "final_combined.mzpeak"
    total_all = merge_mzpeak_files(
        [merged1, out_retry / "massivekb_nftest.mzpeak"],
        final_combined,
        task_id="nftest",
    )
    assert total_all == 9

    # MGF output mode end-to-end across batched datasets.
    mgf_dir = tmp_path / "nf_mgf"
    mgf_dir.mkdir()
    mgf_out = mgf_dir / "results"
    res_mgf = _run_nextflow(
        mgf_dir,
        "--task_id",
        "mgftest",
        "--metadata_tsv",
        str(raw_tsv),
        "--local_mirror_dir",
        str(mirror),
        "--runs_per_task",
        "10",
        "--output_format",
        "mgf",
        "--outdir",
        str(mgf_out),
    )
    assert res_mgf.returncode == 0, res_mgf.stdout + res_mgf.stderr
    with mgf.MGF(str(mgf_out / "massivekb_mgftest.mgf")) as reader:
        assert len(list(reader)) == 4


def test_nextflow_zero_success_run_completes_cleanly(tmp_path: Path) -> None:
    zero_tsv = tmp_path / "missing_only.tsv"
    zero_tsv.write_text(
        "filename\tscan\tannotation\tcharge\n"
        "MSV000099999/peak/nope.mzML\t1\tNOPE\t2\n",
        encoding="utf-8",
    )
    outdir = tmp_path / "zero_out"
    res = _run_nextflow(
        tmp_path,
        "--task_id",
        "zerotest",
        "--metadata_tsv",
        str(zero_tsv),
        "--ftp_host",
        "127.0.0.1",
        "--ftp_timeout",
        "1",
        "--ftp_max_retries",
        "1",
        "--max_retries",
        "1",
        "--outdir",
        str(outdir),
    )
    assert res.returncode == 0, res.stdout + res.stderr
    summary = (outdir / "processing_summary.txt").read_text(encoding="utf-8")
    assert "Succeeded: 0" in summary
    assert "Failed: 1" in summary
    assert (outdir / "massivekb_zerotest.mzpeak").is_file()


def test_nextflow_help_skips_completion_summary(tmp_path: Path) -> None:
    res_help = _run_nextflow(tmp_path, "--help")
    assert res_help.returncode == 0, res_help.stdout + res_help.stderr
    assert "MassIVE-KB Spectra Extractor" in res_help.stdout
    assert "Pipeline completed" not in res_help.stdout


def test_nextflow_runs_within_ci_runner_memory_limit(tmp_path: Path) -> None:
    """Verify integration helper fits inside a 15.6 GB CI runner.

    ``process_medium`` defaults to ``16.GB``, which exceeds GitHub
    Actions ``ubuntu-latest`` usable RAM (~15.6 GB) unless capped via
    ``--max_memory``.
    """
    cwd = tmp_path / "ci_runner_mem"
    cwd.mkdir()
    (cwd / "nextflow.config").write_text(
        "executor {\n    cpus = 4\n    memory = '15.6 GB'\n}\n",
        encoding="utf-8",
    )
    res = _run_nextflow(cwd, "--task_id", "cimem", "-stub-run")
    assert res.returncode == 0, res.stdout + res.stderr
    assert (cwd / "results_cimem" / "massivekb_cimem.mzpeak").is_file()


def _read_mzpeak_ms2_psms(
    mzpeak_path: Path,
) -> list[tuple[str, str | None, int | None]]:
    """Return sorted ``(opt_usi, opt_annotation, opt_psm_charge)``
    MS2 rows.
    """
    with zipfile.ZipFile(mzpeak_path, "r") as zf:
        spec_tbl = pq.read_table(
            io.BytesIO(zf.read("spectra_metadata.parquet"))
        )
    return sorted(
        (str(rec["opt_usi"]), rec["opt_annotation"], rec["opt_psm_charge"])
        for rec in spec_tbl.to_pylist()
        if rec["ms_level"] == 2
    )


def test_nextflow_diverse_filtering_proforma_and_uncapped_mode(
    tmp_path: Path,
) -> None:
    mirror = tmp_path / "mirror"
    r1a = "MSV000085129/peak/run1a.mzML"
    r1b = "MSV000085129/peak/run1b.mzML"
    r2a = "MSV000080002/peak/run2a.mzML"
    for rel in (r1a, r1b, r2a):
        (mirror / rel).parent.mkdir(parents=True, exist_ok=True)

    write_mzml(
        mirror / r1a,
        [
            SyntheticSpectrum(
                "scan=1", 1, 10.0, mzs=(400.0,), intensities=(1e4,)
            ),
            SyntheticSpectrum(
                "scan=2",
                2,
                11.0,
                precursor_ref="scan=1",
                precursor_mz=450.2,
                precursor_charge=2,
                mzs=(150.1,),
                intensities=(50.0,),
            ),
            SyntheticSpectrum(
                "scan=3",
                2,
                12.0,
                precursor_ref="scan=1",
                precursor_mz=450.2,
                precursor_charge=2,
                mzs=(160.1,),
                intensities=(60.0,),
            ),
            SyntheticSpectrum(
                "scan=4",
                2,
                13.0,
                precursor_ref="scan=1",
                precursor_mz=300.5,
                precursor_charge=3,
                mzs=(170.1,),
                intensities=(70.0,),
            ),
        ],
        indexed=True,
    )
    write_mzml(
        mirror / r1b,
        [
            SyntheticSpectrum(
                "scan=1", 1, 20.0, mzs=(410.0,), intensities=(1e4,)
            ),
            SyntheticSpectrum(
                "scan=2",
                2,
                21.0,
                precursor_ref="scan=1",
                precursor_mz=450.2,
                precursor_charge=2,
                mzs=(180.1,),
                intensities=(80.0,),
            ),
            SyntheticSpectrum(
                "scan=3",
                2,
                22.0,
                precursor_ref="scan=1",
                precursor_mz=450.2,
                precursor_charge=2,
                mzs=(190.1,),
                intensities=(90.0,),
            ),
        ],
        indexed=True,
    )
    write_mzml(
        mirror / r2a,
        [
            SyntheticSpectrum(
                "scan=1", 1, 30.0, mzs=(420.0,), intensities=(1e4,)
            ),
            SyntheticSpectrum(
                "scan=2",
                2,
                31.0,
                precursor_ref="scan=1",
                precursor_mz=450.2,
                precursor_charge=2,
                mzs=(200.1,),
                intensities=(100.0,),
            ),
        ],
        indexed=True,
    )

    raw_tsv = tmp_path / "skewed_psms.tsv"
    raw_ann = "+42.011PEPTIDEC+57.021K"
    expected_proforma = "[Acetyl]-PEPTIDEC[Carbamidomethyl]K"
    with raw_tsv.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, delimiter="\t")
        writer.writerow(["filename", "scan", "annotation", "charge"])
        writer.writerow([r1a, "2", raw_ann, "2"])
        writer.writerow([r1a, "3", raw_ann, "2"])
        writer.writerow([r1b, "2", raw_ann, "2"])
        writer.writerow([r1b, "3", raw_ann, "2"])
        writer.writerow([r2a, "2", raw_ann, "2"])
        writer.writerow([r1a, "4", raw_ann, "3"])

    common_args = [
        "--metadata_tsv",
        str(raw_tsv),
        "--local_mirror_dir",
        str(mirror),
        "--runs_per_task",
        "10",
        "--ftp_host",
        "127.0.0.1",
        "--ftp_timeout",
        "1",
        "--ftp_max_retries",
        "1",
        "--max_retries",
        "1",
    ]

    # Run 1: default cap (k = 1) emits ProForma 2.0 and coverage files.
    dir1 = tmp_path / "run_k1"
    dir1.mkdir()
    out1 = dir1 / "results"
    res1 = _run_nextflow(
        dir1,
        "--task_id",
        "div1",
        *common_args,
        "--outdir",
        str(out1),
    )
    assert res1.returncode == 0, res1.stdout + res1.stderr
    assert "Coverage       :" in res1.stdout
    assert "source_coverage_report.txt" in res1.stdout
    assert (out1 / "source_coverage_report.txt").is_file()
    assert (out1 / "source_coverage_stats.json").is_file()
    sum1 = (out1 / "processing_summary.txt").read_text(encoding="utf-8")
    assert "=== SOURCE COVERAGE (FILTERING) ===" in sum1

    rows1 = _read_mzpeak_ms2_psms(out1 / "massivekb_div1.mzpeak")
    assert len(rows1) == 2
    assert {r[1] for r in rows1} == {expected_proforma}
    assert sorted(r[2] for r in rows1 if r[2] is not None) == [2, 3]

    # Run 2: k = 2 selects 2 z=2 PSMs spanning both datasets (100% cov).
    dir2 = tmp_path / "run_k2"
    dir2.mkdir()
    out2 = dir2 / "results"
    res2 = _run_nextflow(
        dir2,
        "--task_id",
        "div2",
        "--max_psms_per_peptidoform",
        "2",
        *common_args,
        "--outdir",
        str(out2),
    )
    assert res2.returncode == 0, res2.stdout + res2.stderr
    stats2 = json.loads(
        (out2 / "source_coverage_stats.json").read_text(encoding="utf-8")
    )
    assert stats2["max_psms_per_peptidoform"] == 2
    assert stats2["psms_before"] == 6
    assert stats2["psms_after"] == 3
    assert stats2["datasets_after"]["covered_sources"] == 2
    assert stats2["datasets_after"]["total_sources"] == 2
    assert stats2["datasets_after"]["coverage_pct"] == 100.0

    rows2 = _read_mzpeak_ms2_psms(out2 / "massivekb_div2.mzpeak")
    assert len(rows2) == 3
    assert {r[1] for r in rows2} == {expected_proforma}
    z2_usis = [r[0] for r in rows2 if r[2] == 2]
    assert len(z2_usis) == 2
    assert {u.split(":")[1] for u in z2_usis} == {
        "MSV000085129",
        "MSV000080002",
    }

    # Verify --retry_failed determinism: hide r1b, fail, then retry.
    hidden_r1b = tmp_path / "hidden_run1b.mzML"
    (mirror / r1b).rename(hidden_r1b)
    dir2_part = tmp_path / "run_k2_part"
    dir2_part.mkdir()
    out2_part = dir2_part / "results"
    res2_part = _run_nextflow(
        dir2_part,
        "--task_id",
        "div2",
        "--max_psms_per_peptidoform",
        "2",
        *common_args,
        "--outdir",
        str(out2_part),
    )
    assert res2_part.returncode == 0, res2_part.stdout + res2_part.stderr
    with (out2_part / "failed_processes.csv").open(
        "r", encoding="utf-8", newline=""
    ) as fh:
        failed_rows = list(csv.DictReader(fh))
    assert len(failed_rows) == 1
    assert failed_rows[0]["filename"] == r1b

    hidden_r1b.rename(mirror / r1b)
    dir2_retry = tmp_path / "run_k2_retry"
    dir2_retry.mkdir()
    out2_retry = dir2_retry / "results"
    res2_retry = _run_nextflow(
        dir2_retry,
        "--task_id",
        "div2",
        "--max_psms_per_peptidoform",
        "2",
        "--retry_failed",
        str(out2_part / "failed_processes.csv"),
        *common_args,
        "--outdir",
        str(out2_retry),
    )
    assert res2_retry.returncode == 0, res2_retry.stdout + res2_retry.stderr
    rows2_combined = sorted(
        _read_mzpeak_ms2_psms(out2_part / "massivekb_div2.mzpeak")
        + _read_mzpeak_ms2_psms(out2_retry / "massivekb_div2.mzpeak")
    )
    assert rows2_combined == rows2

    # Run 3: k = 0 extracts all 6 PSMs, skips reports, keeps ProForma.
    dir3 = tmp_path / "run_k0"
    dir3.mkdir()
    out3 = dir3 / "results"
    res3 = _run_nextflow(
        dir3,
        "--task_id",
        "div0",
        "--max_psms_per_peptidoform",
        "0",
        *common_args,
        "--outdir",
        str(out3),
    )
    assert res3.returncode == 0, res3.stdout + res3.stderr
    assert not (out3 / "source_coverage_report.txt").exists()
    assert not (out3 / "source_coverage_stats.json").exists()
    sum3 = (out3 / "processing_summary.txt").read_text(encoding="utf-8")
    assert "=== SOURCE COVERAGE (FILTERING) ===" not in sum3

    rows3 = _read_mzpeak_ms2_psms(out3 / "massivekb_div0.mzpeak")
    assert len(rows3) == 6
    assert {r[1] for r in rows3} == {expected_proforma}
    assert sorted(r[2] for r in rows3 if r[2] is not None) == [
        2,
        2,
        2,
        2,
        2,
        3,
    ]


def test_nextflow_rejects_unsafe_task_id_and_preserves_single_run_error(
    tmp_path: Path,
) -> None:
    bad_res = _run_nextflow(tmp_path, "--task_id", "../bad")
    assert bad_res.returncode != 0
    assert "Invalid --task_id" in bad_res.stdout + bad_res.stderr

    # Default cap k = 1 fails fast when --annotation_column is empty.
    ann_res = _run_nextflow(
        tmp_path,
        "--task_id",
        "badann",
        "--annotation_column=",
    )
    assert ann_res.returncode != 0
    assert "--max_psms_per_peptidoform 0" in (ann_res.stdout + ann_res.stderr)

    # Verify empty string via -c config (Nextflow 26.04.6 CLI quirk).
    empty_ann_cfg = tmp_path / "empty_ann.config"
    empty_ann_cfg.write_text(
        "params.annotation_column = ''\n", encoding="utf-8"
    )
    ann_cfg_res = _run_nextflow(
        tmp_path,
        "-c",
        str(empty_ann_cfg),
        "--task_id",
        "badanncfg",
    )
    assert ann_cfg_res.returncode != 0
    assert "--max_psms_per_peptidoform 0" in (
        ann_cfg_res.stdout + ann_cfg_res.stderr
    )

    mirror = tmp_path / "mirror"
    run_rel = "MSV000080001/peak/only_ms1.mzML"
    p = mirror / run_rel
    p.parent.mkdir(parents=True)
    write_mzml(p, [SyntheticSpectrum("scan=1", 1, 10.0)])

    tsv = tmp_path / "single_err.tsv"
    tsv.write_text(
        f"filename\tscan\tannotation\tcharge\n{run_rel}\t999\tMISS\t2\n",
        encoding="utf-8",
    )
    outdir = tmp_path / "single_err_out"
    res = _run_nextflow(
        tmp_path,
        "--task_id",
        "singleerr",
        "--metadata_tsv",
        str(tsv),
        "--local_mirror_dir",
        str(mirror),
        "--outdir",
        str(outdir),
    )
    assert res.returncode == 0, res.stdout + res.stderr
    with (outdir / "failed_processes.csv").open(
        "r", encoding="utf-8", newline=""
    ) as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == 1
    assert "ScanLookupError" in rows[0]["error_message"]


def test_nextflow_split_dataset_relative_absolute_two_way_and_stub(
    tmp_path: Path,
) -> None:
    mirror = tmp_path / "mirror"
    run_rel = "MSV000080010/peak/split_run.mzML"
    mzml_path = mirror / run_rel
    mzml_path.parent.mkdir(parents=True)

    # 12 canonical peptides across 20 PSMs (PTM, I/L, N/D, Q/E).
    annotations = [
        ("AAVVWWHHKR", 2),
        ("AAVVWWHHKR", 3),
        ("CCDDFFGGMR", 2),
        ("CCDDFFGGM[Oxidation]R", 2),
        ("EEGGHHKKPR", 2),
        ("EEGGHHKKPR", 3),
        ("FFMMNNGGAR", 2),
        ("FFMMDNGGAR", 2),
        ("GGPPQQRRST", 2),
        ("GGPPEQRRST", 2),
        ("HHSSVVWWAK", 2),
        ("HHSSVVWWAK", 3),
        ("KKTTYYCCDP", 2),
        ("KKTTYYCCDP", 3),
        ("LLAAFFGGMR", 2),
        ("IIAAFFGGMR", 2),
        ("MMWWDDHHKK", 2),
        ("PPGGAAVVKR", 2),
        ("RRSSTTGGHK", 2),
        ("WWYYAAPPVR", 2),
    ]
    spectra: list[SyntheticSpectrum] = []
    tsv_rows: list[tuple[str, str, str, str]] = []
    scan_num = 1
    rt = 10.0
    for idx, (ann, chg) in enumerate(annotations):
        ms1_id = f"scan={scan_num}"
        spectra.append(
            SyntheticSpectrum(
                ms1_id,
                1,
                rt,
                mzs=(400.0 + idx,),
                intensities=(1e4,),
            )
        )
        scan_num += 1
        rt += 1.0
        ms2_id = f"scan={scan_num}"
        spectra.append(
            SyntheticSpectrum(
                ms2_id,
                2,
                rt,
                precursor_ref=ms1_id,
                precursor_mz=400.5 + idx,
                precursor_charge=chg,
                dissociation="HCD",
                mzs=(150.0 + idx, 250.0 + idx),
                intensities=(50.0, 80.0),
            )
        )
        tsv_rows.append((run_rel, str(scan_num), ann, str(chg)))
        scan_num += 1
        rt += 1.0
    # Trailing flanking MS1 for the final MS2 scan.
    spectra.append(
        SyntheticSpectrum(
            f"scan={scan_num}",
            1,
            rt,
            mzs=(500.0,),
            intensities=(1e4,),
        )
    )
    write_mzml(mzml_path, spectra, indexed=True)

    tsv_path = tmp_path / "split_psms.tsv"
    with tsv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, delimiter="\t")
        writer.writerow(["filename", "scan", "annotation", "charge"])
        writer.writerows(tsv_rows)

    # Default 80/10/10 relative split via --split_dataset.
    rel_cwd = tmp_path / "rel_run"
    rel_cwd.mkdir()
    rel_out = rel_cwd / "results"
    res_rel = _run_nextflow(
        rel_cwd,
        "--task_id",
        "splitrel",
        "--metadata_tsv",
        str(tsv_path),
        "--local_mirror_dir",
        str(mirror),
        "--ms1_flanking_scans",
        "1",
        "--split_dataset",
        "--outdir",
        str(rel_out),
    )
    assert res_rel.returncode == 0, res_rel.stdout + res_rel.stderr
    assert sorted(p.name for p in rel_out.glob("*")) == [
        "failed_processes.csv",
        "massivekb_splitrel_test.mzpeak",
        "massivekb_splitrel_train.mzpeak",
        "massivekb_splitrel_val.mzpeak",
        "processing_summary.txt",
        "source_coverage_report.txt",
        "source_coverage_stats.json",
        "split_report.txt",
        "split_stats.json",
    ]
    assert not (rel_out / "massivekb_splitrel.mzpeak").exists()
    rel_stats = json.loads(
        (rel_out / "split_stats.json").read_text(encoding="utf-8")
    )
    assert rel_stats["leakage"]["canonical_peptide_overlap"] == 0
    total_actual = sum(
        rel_stats["splits"][name]["actual_psms"]
        for name in ("train", "val", "test")
    )
    assert total_actual == 20
    assert rel_stats["splits"]["train"]["actual_psms"] == 16
    assert rel_stats["splits"]["val"]["actual_psms"] == 2
    assert rel_stats["splits"]["test"]["actual_psms"] == 2
    assert "massivekb_splitrel_train.mzpeak" in res_rel.stdout
    assert "massivekb_splitrel_val.mzpeak" in res_rel.stdout
    assert "massivekb_splitrel_test.mzpeak" in res_rel.stdout
    assert "split_report.txt" in res_rel.stdout
    assert "Splits         :" in res_rel.stdout
    assert "Peptides       :" in res_rel.stdout
    assert "12 canonical" in res_rel.stdout
    assert "Peptide len    :" in res_rel.stdout
    assert "cross-split substring=" in res_rel.stdout

    # 2-way absolute split (--val_size 2 --test_size 0).
    two_cwd = tmp_path / "two_way_run"
    two_cwd.mkdir()
    two_out = two_cwd / "results"
    res_two = _run_nextflow(
        two_cwd,
        "--task_id",
        "splittwo",
        "--metadata_tsv",
        str(tsv_path),
        "--local_mirror_dir",
        str(mirror),
        "--ms1_flanking_scans",
        "1",
        "--val_size",
        "2",
        "--test_size",
        "0",
        "--split_link_substrings",
        "false",
        "--outdir",
        str(two_out),
    )
    assert res_two.returncode == 0, res_two.stdout + res_two.stderr
    assert (two_out / "massivekb_splittwo_train.mzpeak").is_file()
    assert (two_out / "massivekb_splittwo_val.mzpeak").is_file()
    assert not (two_out / "massivekb_splittwo_test.mzpeak").exists()
    two_stats = json.loads(
        (two_out / "split_stats.json").read_text(encoding="utf-8")
    )
    assert two_stats["config"]["link_substrings"] is False
    assert two_stats["leakage"]["canonical_peptide_overlap"] == 0
    assert two_stats["splits"]["train"]["actual_psms"] == 18
    assert two_stats["splits"]["val"]["actual_psms"] == 2
    assert two_stats["splits"]["test"]["actual_psms"] == 0
    assert "Peptides       :" in res_two.stdout
    assert "Peptide len    :" in res_two.stdout
    pep_len_line = next(
        line
        for line in res_two.stdout.splitlines()
        if "Peptide len    :" in line
    )
    assert "train=" in pep_len_line
    assert "val=" in pep_len_line
    assert "test=" not in pep_len_line

    # Stub run publishes split placeholders, report, and stats.
    stub_cwd = tmp_path / "stub_split_run"
    stub_cwd.mkdir()
    stub_out = stub_cwd / "results"
    res_stub = _run_nextflow(
        stub_cwd,
        "--task_id",
        "splitstub",
        "--split_dataset",
        "--outdir",
        str(stub_out),
        "-stub-run",
    )
    assert res_stub.returncode == 0, res_stub.stdout + res_stub.stderr
    assert sorted(p.name for p in stub_out.glob("*")) == [
        "failed_processes.csv",
        "massivekb_splitstub_test.mzpeak",
        "massivekb_splitstub_train.mzpeak",
        "massivekb_splitstub_val.mzpeak",
        "processing_summary.txt",
        "source_coverage_report.txt",
        "source_coverage_stats.json",
        "split_report.txt",
        "split_stats.json",
    ]

    # Reusing a 3-way split outdir for a 2-way rerun omits stale test.
    res_two_reuse = _run_nextflow(
        rel_cwd,
        "--task_id",
        "splitrel",
        "--metadata_tsv",
        str(tsv_path),
        "--local_mirror_dir",
        str(mirror),
        "--ms1_flanking_scans",
        "1",
        "--val_size",
        "2",
        "--test_size",
        "0",
        "--outdir",
        str(rel_out),
    )
    assert res_two_reuse.returncode == 0, (
        res_two_reuse.stdout + res_two_reuse.stderr
    )
    assert "massivekb_splitrel_train.mzpeak" in res_two_reuse.stdout
    assert "massivekb_splitrel_val.mzpeak" in res_two_reuse.stdout
    assert "massivekb_splitrel_test.mzpeak" not in res_two_reuse.stdout

    # Reusing a split outdir for an unsplit run (--split_dataset false)
    # ignores stale report.
    res_unsplit_reuse = _run_nextflow(
        rel_cwd,
        "--task_id",
        "splitrel",
        "--metadata_tsv",
        str(tsv_path),
        "--local_mirror_dir",
        str(mirror),
        "--ms1_flanking_scans",
        "1",
        "--split_dataset",
        "false",
        "--outdir",
        str(rel_out),
    )
    assert res_unsplit_reuse.returncode == 0, (
        res_unsplit_reuse.stdout + res_unsplit_reuse.stderr
    )
    assert "massivekb_splitrel.mzpeak" in res_unsplit_reuse.stdout
    assert "split_report.txt" not in res_unsplit_reuse.stdout
    assert "Splits         :" not in res_unsplit_reuse.stdout
    assert "Peptides       :" not in res_unsplit_reuse.stdout
    assert "Peptide len    :" not in res_unsplit_reuse.stdout


@pytest.mark.parametrize(
    ("extra_args", "expected_msg"),
    [
        (["--split_dataset", "--output_format", "mgf"], "mzpeak"),
        (
            [
                "--split_ratios",
                "80,10,10",
                "--val_size",
                "5",
                "--test_size",
                "5",
            ],
            "not both",
        ),
        (["--val_size", "5"], "--test_size"),
        (["--split_dataset", "--annotation_column="], "annotation_column"),
        (["--split_dataset", "maybe"], "must be true or false"),
        (["--split_ratios", "80,10,5"], "sum to 1.0 or 100.0"),
    ],
)
def test_nextflow_split_upfront_validation_errors(
    tmp_path: Path,
    extra_args: list[str],
    expected_msg: str,
) -> None:
    res = _run_nextflow(tmp_path, "--task_id", "badsplit", *extra_args)
    assert res.returncode != 0
    combined = res.stdout + res.stderr
    assert expected_msg in combined, combined


def _read_nf_dp_params(archive: Path) -> dict[str, object]:
    with zipfile.ZipFile(archive, "r") as zf:
        idx = json.loads(zf.read("mzpeak_index.json").decode("utf-8"))
    params: dict[str, object] = {}
    for dp in idx["metadata"].get("data_processing_method_list", []):
        for method in dp.get("methods", []):
            for param in method.get("parameters", []):
                name = param.get("name")
                if name is not None and "value" in param:
                    params[name] = param["value"]
    return params


def test_nextflow_asymmetric_ms1_parent_only_and_no_ms1(
    tmp_path: Path,
) -> None:
    mirror = tmp_path / "mirror"
    run_rel = "MSV000080001/peak/asym.mzML"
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
    tsv_path = tmp_path / "single.tsv"
    with tsv_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh, delimiter="\t")
        writer.writerow(["filename", "scan", "annotation", "charge"])
        writer.writerow([run_rel, "2", "ACDEFGHKMP", "2"])

    # Run 1: parent-only MS1 via --ms1_flanking_scans 1,0.
    r1_cwd = tmp_path / "nf_1_0"
    r1_cwd.mkdir()
    r1_out = r1_cwd / "results"
    res1 = _run_nextflow(
        r1_cwd,
        "--task_id",
        "asym10",
        "--metadata_tsv",
        str(tsv_path),
        "--local_mirror_dir",
        str(mirror),
        "--ms1_flanking_scans",
        "1,0",
        "--outdir",
        str(r1_out),
    )
    assert res1.returncode == 0, res1.stdout + res1.stderr
    assert "1 before, 0 after scans" in res1.stdout
    assert "1 MS2, 1 MS1" in res1.stdout
    m1 = r1_out / "massivekb_asym10.mzpeak"
    assert _read_nf_dp_params(m1)["ms1_flanking_scans"] == "1,0"
    with zipfile.ZipFile(m1, "r") as zf:
        st = pq.read_table(io.BytesIO(zf.read("spectra_metadata.parquet")))
        pt = pq.read_table(
            io.BytesIO(zf.read("spectra_metadata_precursors.parquet"))
        )
        assert st["opt_scan_number"].to_pylist() == [1, 2]
        assert st["ms_level"].to_pylist() == [1, 2]
        assert pt["precursor_index"].to_pylist() == [0]

    # Run 2: explicit MS2-only (no MS1) via --ms1_flanking_scans 0,0.
    r2_cwd = tmp_path / "nf_0_0"
    r2_cwd.mkdir()
    r2_out = r2_cwd / "results"
    res2 = _run_nextflow(
        r2_cwd,
        "--task_id",
        "asym00",
        "--metadata_tsv",
        str(tsv_path),
        "--local_mirror_dir",
        str(mirror),
        "--ms1_flanking_scans",
        "0,0",
        "--outdir",
        str(r2_out),
    )
    assert res2.returncode == 0, res2.stdout + res2.stderr
    assert "disabled (MS2 only)" in res2.stdout
    assert "1 MS2, 0 MS1" in res2.stdout
    m2 = r2_out / "massivekb_asym00.mzpeak"
    assert _read_nf_dp_params(m2)["ms1_flanking_scans"] == 0
    with zipfile.ZipFile(m2, "r") as zf:
        st = pq.read_table(io.BytesIO(zf.read("spectra_metadata.parquet")))
        pt = pq.read_table(
            io.BytesIO(zf.read("spectra_metadata_precursors.parquet"))
        )
        assert st["opt_scan_number"].to_pylist() == [2]
        assert st["ms_level"].to_pylist() == [2]
        assert pt["precursor_index"].to_pylist() == [None]

    # Run 3: asymmetric RT-only window (15,0) with default scans=0.
    r3_cwd = tmp_path / "nf_rt_15_0"
    r3_cwd.mkdir()
    r3_out = r3_cwd / "results"
    res3 = _run_nextflow(
        r3_cwd,
        "--task_id",
        "rt150",
        "--metadata_tsv",
        str(tsv_path),
        "--local_mirror_dir",
        str(mirror),
        "--ms1_rt_window",
        "15,0",
        "--outdir",
        str(r3_out),
    )
    assert res3.returncode == 0, res3.stdout + res3.stderr
    assert "15 before, 0 after s" in res3.stdout
    m3 = r3_out / "massivekb_rt150.mzpeak"
    assert _read_nf_dp_params(m3)["ms1_rt_window_sec"] == "15,0"
    with zipfile.ZipFile(m3, "r") as zf:
        st = pq.read_table(io.BytesIO(zf.read("spectra_metadata.parquet")))
        assert st["opt_scan_number"].to_pylist() == [1, 2]

    # Run 4: dataset splitting with parent-only 1,0 MS1 flanking.
    run_split_rel = "MSV000080001/peak/asym_split.mzML"
    write_mzml(
        mirror / run_split_rel,
        [
            SyntheticSpectrum(
                "scan=1", 1, 10.0, mzs=(400.0,), intensities=(100.0,)
            ),
            SyntheticSpectrum(
                "scan=2",
                2,
                11.0,
                precursor_ref="scan=1",
                precursor_mz=401.0,
                precursor_charge=2,
                mzs=(150.0,),
                intensities=(50.0,),
            ),
            SyntheticSpectrum(
                "scan=3",
                2,
                12.0,
                precursor_ref="scan=1",
                precursor_mz=402.0,
                precursor_charge=2,
                mzs=(160.0,),
                intensities=(60.0,),
            ),
            SyntheticSpectrum(
                "scan=4", 1, 20.0, mzs=(410.0,), intensities=(110.0,)
            ),
            SyntheticSpectrum(
                "scan=5",
                2,
                21.0,
                precursor_ref="scan=4",
                precursor_mz=411.0,
                precursor_charge=2,
                mzs=(170.0,),
                intensities=(70.0,),
            ),
            SyntheticSpectrum(
                "scan=6",
                2,
                22.0,
                precursor_ref="scan=4",
                precursor_mz=412.0,
                precursor_charge=2,
                mzs=(180.0,),
                intensities=(80.0,),
            ),
            SyntheticSpectrum(
                "scan=7", 1, 30.0, mzs=(420.0,), intensities=(120.0,)
            ),
        ],
    )
    split_tsv = tmp_path / "split4.tsv"
    with split_tsv.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh, delimiter="\t")
        writer.writerow(["filename", "scan", "annotation", "charge"])
        writer.writerow([run_split_rel, "2", "ACDEFGHKMP", "2"])
        writer.writerow([run_split_rel, "3", "VWYRSTGHAC", "2"])
        writer.writerow([run_split_rel, "5", "KMPVWYRSAC", "2"])
        writer.writerow([run_split_rel, "6", "YRSGHACVWY", "2"])

    r4_cwd = tmp_path / "nf_split_1_0"
    r4_cwd.mkdir()
    r4_out = r4_cwd / "results"
    res4 = _run_nextflow(
        r4_cwd,
        "--task_id",
        "sp10",
        "--metadata_tsv",
        str(split_tsv),
        "--local_mirror_dir",
        str(mirror),
        "--ms1_flanking_scans",
        "1,0",
        "--split_dataset",
        "--val_size",
        "1",
        "--test_size",
        "0",
        "--outdir",
        str(r4_out),
    )
    assert res4.returncode == 0, res4.stdout + res4.stderr
    for sname in ("train", "val"):
        sp_arch = r4_out / f"massivekb_sp10_{sname}.mzpeak"
        assert _read_nf_dp_params(sp_arch)["ms1_flanking_scans"] == "1,0"
        with zipfile.ZipFile(sp_arch, "r") as zf:
            st = pq.read_table(io.BytesIO(zf.read("spectra_metadata.parquet")))
            ms1_scans = [
                sn
                for lv, sn in zip(
                    st["ms_level"].to_pylist(),
                    st["opt_scan_number"].to_pylist(),
                    strict=True,
                )
                if lv == 1
            ]
            assert 7 not in ms1_scans
            assert len(ms1_scans) >= 1


@pytest.mark.parametrize(
    ("extra_args", "expected_msg"),
    [
        (["--ms1_flanking_scans=-1"], "--ms1_flanking_scans"),
        (["--ms1_flanking_scans", "1,2,3"], "--ms1_flanking_scans"),
        (["--ms1_flanking_scans", "1.5"], "--ms1_flanking_scans"),
        (["--ms1_flanking_scans"], "--ms1_flanking_scans"),
        (["--ms1_rt_window=-5,0"], "--ms1_rt_window"),
        (
            ["--ms1_flanking_scans", "2,0", "--ms1_rt_window", "0,30"],
            "overlapping",
        ),
    ],
)
def test_nextflow_ms1_upfront_validation_errors(
    tmp_path: Path,
    extra_args: list[str],
    expected_msg: str,
) -> None:
    res = _run_nextflow(tmp_path, "--task_id", "badms1", *extra_args)
    assert res.returncode != 0
    combined = res.stdout + res.stderr
    assert expected_msg in combined, combined


def _java_hashcode_hex(text: str) -> str:
    h = 0
    for ch in text:
        h = ((31 * h) + ord(ch)) & 0xFFFFFFFF
    return f"{h:08x}"


def test_nextflow_multi_task_id_stub_defaults_and_validation(
    tmp_path: Path,
) -> None:
    # Two short task IDs default to results_<id1>_<id2> and combine stats.
    two_cwd = tmp_path / "two_ids"
    two_cwd.mkdir()
    res_two = _run_nextflow(
        two_cwd,
        "--task_id",
        "stubA,stubB",
        "-stub-run",
    )
    assert res_two.returncode == 0, res_two.stdout + res_two.stderr
    assert sorted(
        p.name for p in (two_cwd / "results_stubA_stubB").glob("*")
    ) == [
        "combine_metadata_stats.json",
        "failed_processes.csv",
        "massivekb_stubA_stubB.mzpeak",
        "processing_summary.txt",
        "source_coverage_report.txt",
        "source_coverage_stats.json",
    ]

    # Three 32-char IDs (> 80 chars joined) fall back to bounded hashed stem.
    id1 = "a" * 32
    id2 = "b" * 32
    id3 = "c" * 32
    joined_csv = f"{id1},{id2},{id3}"
    expected_stem = f"{id1}_plus2_{_java_hashcode_hex(joined_csv)}"
    three_cwd = tmp_path / "three_ids"
    three_cwd.mkdir()
    res_three = _run_nextflow(
        three_cwd,
        "--task_id",
        joined_csv,
        "-stub-run",
    )
    assert res_three.returncode == 0, res_three.stdout + res_three.stderr
    outdir_three = three_cwd / f"results_{expected_stem}"
    assert outdir_three.is_dir()
    assert (outdir_three / f"massivekb_{expected_stem}.mzpeak").is_file()
    assert (outdir_three / "combine_metadata_stats.json").is_file()

    # All-digit task ID (coerced to Integer/Long by Nextflow CLI) works.
    num_cwd = tmp_path / "num_id"
    num_cwd.mkdir()
    res_num = _run_nextflow(num_cwd, "--task_id", "12345", "-stub-run")
    assert res_num.returncode == 0, res_num.stdout + res_num.stderr
    assert (num_cwd / "results_12345" / "massivekb_12345.mzpeak").is_file()

    # Upfront rejection of malformed, boolean, or duplicate multi-ID values.
    bare_res = _run_nextflow(tmp_path, "--task_id", "-stub-run")
    assert bare_res.returncode != 0
    assert "--task_id" in (bare_res.stdout + bare_res.stderr)

    bool_cfg = tmp_path / "bool_tid.config"
    bool_cfg.write_text("params.task_id = true\n", encoding="utf-8")
    bool_res = _run_nextflow(tmp_path, "-c", str(bool_cfg), "-stub-run")
    assert bool_res.returncode != 0
    assert "--task_id" in (bool_res.stdout + bool_res.stderr)

    for bad_id in (
        "stubA,stubA",
        "stubA,",
        ",stubA",
        "stubA,,stubB",
        "stubA,../bad",
    ):
        bad_res = _run_nextflow(tmp_path, "--task_id", bad_id, "-stub-run")
        assert bad_res.returncode != 0, bad_id
        assert "--task_id" in (bad_res.stdout + bad_res.stderr)


def test_nextflow_multi_metadata_tsv_combine_and_joint_filtering(
    tmp_path: Path,
) -> None:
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

    # Identical basenames in distinct dirs verify stageAs collision safety.
    dir1 = tmp_path / "dir1"
    dir2 = tmp_path / "dir2"
    dir1.mkdir()
    dir2.mkdir()
    tsv1 = dir1 / "metadata.tsv"
    tsv2 = dir2 / "metadata.tsv"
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

    run_cwd = tmp_path / "multi_live"
    run_cwd.mkdir()
    res = _run_nextflow(
        run_cwd,
        "--task_id",
        "libA,libB",
        "--metadata_tsv",
        f"{tsv1},{tsv2}",
        "--local_mirror_dir",
        str(mirror),
    )
    assert res.returncode == 0, res.stdout + res.stderr

    outdir = run_cwd / "results_libA_libB"
    archive = outdir / "massivekb_libA_libB.mzpeak"
    assert archive.is_file()
    assert _read_nf_dp_params(archive)["MassIVE-KB task_id"] == "libA,libB"
    with zipfile.ZipFile(archive, "r") as zf:
        tbl = pq.read_table(io.BytesIO(zf.read("spectra_metadata.parquet")))
    assert sorted(tbl["opt_annotation"].to_pylist()) == [
        "M[Oxidation]PEPTIDE",
        "SHAREDPEP",
        "UNIQUEB",
    ]

    combine_json = json.loads(
        (outdir / "combine_metadata_stats.json").read_text(encoding="utf-8")
    )
    assert [s["label"] for s in combine_json["sources"]] == ["libA", "libB"]
    assert combine_json["total_input_rows"] == 7
    assert combine_json["retained_rows"] == 4
    assert combine_json["exact_duplicate_rows_dropped"] == 1
    assert combine_json["conflicting_scans_dropped"] == 1
    assert combine_json["conflicting_rows_dropped"] == 2

    summary_text = (outdir / "processing_summary.txt").read_text(
        encoding="utf-8"
    )
    assert "Task IDs: libA, libB" in summary_text
    assert "=== METADATA COMBINATION ===" in summary_text
    assert "=== SOURCE COVERAGE (FILTERING) ===" in summary_text

    # Single literal TSV path containing a comma must not be split.
    comma_tsv = tmp_path / "meta,v1.tsv"
    comma_tsv.write_text(
        f"filename\tscan\tannotation\tcharge\n{run1_rel}\t2\tCOMMAPEP\t2\n",
        encoding="utf-8",
    )
    comma_cwd = tmp_path / "comma_single"
    comma_cwd.mkdir()
    res_comma = _run_nextflow(
        comma_cwd,
        "--task_id",
        "commatest",
        "--metadata_tsv",
        str(comma_tsv),
        "--local_mirror_dir",
        str(mirror),
    )
    assert res_comma.returncode == 0, res_comma.stdout + res_comma.stderr
    assert not (
        comma_cwd / "results_commatest" / "combine_metadata_stats.json"
    ).exists()

    # Duplicate --metadata_tsv paths fail fast.
    dup_res = _run_nextflow(
        tmp_path,
        "--metadata_tsv",
        f"{tsv1},{tsv1}",
        "--local_mirror_dir",
        str(mirror),
    )
    assert dup_res.returncode != 0
    assert "Duplicate --metadata_tsv" in (dup_res.stdout + dup_res.stderr)
