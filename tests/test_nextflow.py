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
    assert len(nf_files) == 10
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


def test_nextflow_rejects_unsafe_task_id_and_preserves_single_run_error(
    tmp_path: Path,
) -> None:
    bad_res = _run_nextflow(tmp_path, "--task_id", "../bad")
    assert bad_res.returncode != 0
    assert "Invalid --task_id" in bad_res.stdout + bad_res.stderr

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
