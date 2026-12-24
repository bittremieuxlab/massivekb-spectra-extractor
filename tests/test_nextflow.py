"""Nextflow stub and end-to-end DSL2 pipeline integration tests."""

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
from conftest import SyntheticSpectrum, read_dp_params, write_mzml, write_mzxml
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


def _java_hashcode_hex(text: str) -> str:
    h = 0
    for ch in text:
        h = ((31 * h) + ord(ch)) & 0xFFFFFFFF
    return f"{h:08x}"


def test_nextflow_stub_run_outdir_and_branches(tmp_path: Path) -> None:
    # Default outdir resolves to results_<task_id> with filtering enabled.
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

    # Explicit --outdir + uncapped (k=0 skips FILTER_PSMS) + --split_dataset.
    split_cwd = tmp_path / "split_stub_run"
    split_cwd.mkdir()
    outdir = split_cwd / "custom_results"
    res_split = _run_nextflow(
        split_cwd,
        "--task_id",
        "stubsplit",
        "--outdir",
        str(outdir),
        "--max_psms_per_peptidoform",
        "0",
        "--split_dataset",
        "-stub-run",
    )
    assert res_split.returncode == 0, res_split.stdout + res_split.stderr
    assert sorted(p.name for p in outdir.glob("*")) == [
        "failed_processes.csv",
        "massivekb_stubsplit_test.mzpeak",
        "massivekb_stubsplit_train.mzpeak",
        "massivekb_stubsplit_val.mzpeak",
        "processing_summary.txt",
        "split_report.txt",
        "split_stats.json",
    ]

    # MGF split stub run emits .mgf split files.
    mgf_stub_cwd = tmp_path / "split_mgf_stub_run"
    mgf_stub_cwd.mkdir()
    mgf_stub_out = mgf_stub_cwd / "results"
    res_mgf_stub = _run_nextflow(
        mgf_stub_cwd,
        "--task_id",
        "stubmgfsplit",
        "--outdir",
        str(mgf_stub_out),
        "--output_format",
        "mgf",
        "--split_dataset",
        "--val_size",
        "2",
        "--test_size",
        "0",
        "-stub-run",
    )
    assert res_mgf_stub.returncode == 0, (
        res_mgf_stub.stdout + res_mgf_stub.stderr
    )
    assert sorted(p.name for p in mgf_stub_out.glob("*")) == [
        "failed_processes.csv",
        "massivekb_stubmgfsplit_train.mgf",
        "massivekb_stubmgfsplit_val.mgf",
        "processing_summary.txt",
        "source_coverage_report.txt",
        "source_coverage_stats.json",
        "split_report.txt",
        "split_stats.json",
    ]


def test_nextflow_multi_task_id_stub_defaults(tmp_path: Path) -> None:
    # Two short task IDs default to results_<id1>_<id2> and combine stats.
    two_cwd = tmp_path / "two_ids"
    two_cwd.mkdir()
    res_two = _run_nextflow(two_cwd, "--task_id", "stubA,stubB", "-stub-run")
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
    res_three = _run_nextflow(three_cwd, "--task_id", joined_csv, "-stub-run")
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


def test_nextflow_uncapped_proforma_and_split_with_asymmetric_ms1(
    tmp_path: Path,
) -> None:
    mirror = tmp_path / "mirror"
    run_rel = "MSV000080010/peak/combo_run.mzML"
    mzml_path = mirror / run_rel
    mzml_path.parent.mkdir(parents=True)

    raw_ann = "+42.011PEPTIDEC+57.021K"
    expected_proforma = "[Acetyl]-PEPTIDEC[Carbamidomethyl]K"
    # 9 PSMs across 7 distant canonical peptides:
    # - scans 2,3 share (proforma, z=2) -> capped to 1 under default k=1
    # - scan 4 is (proforma, z=3) -> retained alongside z=2
    # - scan 14 is a trailing MS1 (not parent of any MS2)
    spectra = [
        SyntheticSpectrum("scan=1", 1, 10.0, mzs=(400.0,), intensities=(1e4,)),
        SyntheticSpectrum(
            "scan=2",
            2,
            11.0,
            precursor_ref="scan=1",
            precursor_mz=450.2,
            precursor_charge=2,
            dissociation="HCD",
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
            dissociation="HCD",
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
            dissociation="HCD",
            mzs=(170.1,),
            intensities=(70.0,),
        ),
        SyntheticSpectrum("scan=5", 1, 20.0, mzs=(410.0,), intensities=(1e4,)),
        SyntheticSpectrum(
            "scan=6",
            2,
            21.0,
            precursor_ref="scan=5",
            precursor_mz=460.2,
            precursor_charge=2,
            dissociation="HCD",
            mzs=(180.1,),
            intensities=(80.0,),
        ),
        SyntheticSpectrum(
            "scan=7",
            2,
            22.0,
            precursor_ref="scan=5",
            precursor_mz=470.2,
            precursor_charge=2,
            dissociation="HCD",
            mzs=(190.1,),
            intensities=(90.0,),
        ),
        SyntheticSpectrum("scan=8", 1, 30.0, mzs=(420.0,), intensities=(1e4,)),
        SyntheticSpectrum(
            "scan=9",
            2,
            31.0,
            precursor_ref="scan=8",
            precursor_mz=480.2,
            precursor_charge=2,
            dissociation="HCD",
            mzs=(200.1,),
            intensities=(100.0,),
        ),
        SyntheticSpectrum(
            "scan=10",
            2,
            32.0,
            precursor_ref="scan=8",
            precursor_mz=490.2,
            precursor_charge=2,
            dissociation="HCD",
            mzs=(210.1,),
            intensities=(110.0,),
        ),
        SyntheticSpectrum(
            "scan=11", 1, 40.0, mzs=(430.0,), intensities=(1e4,)
        ),
        SyntheticSpectrum(
            "scan=12",
            2,
            41.0,
            precursor_ref="scan=11",
            precursor_mz=500.2,
            precursor_charge=2,
            dissociation="HCD",
            mzs=(220.1,),
            intensities=(120.0,),
        ),
        SyntheticSpectrum(
            "scan=13",
            2,
            42.0,
            precursor_ref="scan=11",
            precursor_mz=510.2,
            precursor_charge=2,
            dissociation="HCD",
            mzs=(230.1,),
            intensities=(130.0,),
        ),
        SyntheticSpectrum(
            "scan=14", 1, 50.0, mzs=(440.0,), intensities=(1e4,)
        ),
    ]
    write_mzml(mzml_path, spectra, indexed=True)

    tsv_path = tmp_path / "combo_psms.tsv"
    with tsv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, delimiter="\t")
        writer.writerow(["filename", "scan", "annotation", "charge"])
        writer.writerows(
            [
                (run_rel, "2", raw_ann, "2"),
                (run_rel, "3", raw_ann, "2"),
                (run_rel, "4", raw_ann, "3"),
                (run_rel, "6", "AAVVWWHHKR", "2"),
                (run_rel, "7", "CCDDFFGGMR", "2"),
                (run_rel, "9", "EEGGHHKKPR", "2"),
                (run_rel, "10", "FFMMNNGGAR", "2"),
                (run_rel, "12", "GGPPQQRRST", "2"),
                (run_rel, "13", "HHSSVVWWAK", "2"),
            ]
        )

    # Run 1: uncapped (k=0 skips FILTER_PSMS, keeps ProForma) + MS2-only 0,0.
    r1_cwd = tmp_path / "nf_uncapped_00"
    r1_cwd.mkdir()
    r1_out = r1_cwd / "results"
    res1 = _run_nextflow(
        r1_cwd,
        "--task_id",
        "uncapped0",
        "--metadata_tsv",
        str(tsv_path),
        "--local_mirror_dir",
        str(mirror),
        "--max_psms_per_peptidoform",
        "0",
        "--ms1_flanking_scans",
        "0,0",
        "--outdir",
        str(r1_out),
    )
    assert res1.returncode == 0, res1.stdout + res1.stderr
    assert "disabled (MS2 only)" in res1.stdout
    assert "9 MS2, 0 MS1" in res1.stdout
    assert not (r1_out / "source_coverage_report.txt").exists()
    assert not (r1_out / "source_coverage_stats.json").exists()
    sum1 = (r1_out / "processing_summary.txt").read_text(encoding="utf-8")
    assert "=== SOURCE COVERAGE (FILTERING) ===" not in sum1

    m1 = r1_out / "massivekb_uncapped0.mzpeak"
    assert read_dp_params(m1)["ms1_flanking_scans"] == 0
    with zipfile.ZipFile(m1, "r") as zf:
        st = pq.read_table(io.BytesIO(zf.read("spectra_metadata.parquet")))
        pt = pq.read_table(
            io.BytesIO(zf.read("spectra_metadata_precursors.parquet"))
        )
        assert st.num_rows == 9
        assert all(lv == 2 for lv in st["ms_level"].to_pylist())
        anns = st["opt_annotation"].to_pylist()
        assert anns.count(expected_proforma) == 3
        assert all(p is None for p in pt["precursor_index"].to_pylist())

    # Run 2: default k=1 filtering + 2-way split + asymmetric 1,0 / 30,0 MS1.
    r2_cwd = tmp_path / "nf_split_asym"
    r2_cwd.mkdir()
    r2_out = r2_cwd / "results"
    res2 = _run_nextflow(
        r2_cwd,
        "--task_id",
        "splitasym",
        "--metadata_tsv",
        str(tsv_path),
        "--local_mirror_dir",
        str(mirror),
        "--ms1_flanking_scans",
        "1,0",
        "--ms1_rt_window",
        "30,0",
        "--split_dataset",
        "--val_size",
        "2",
        "--test_size",
        "0",
        "--outdir",
        str(r2_out),
    )
    assert res2.returncode == 0, res2.stdout + res2.stderr
    assert "1 before, 0 after scans" in res2.stdout
    assert "30 before, 0 after s" in res2.stdout
    assert "Coverage       :" in res2.stdout
    assert "Splits         :" in res2.stdout
    assert "Peptides       :" in res2.stdout
    assert "7 canonical" in res2.stdout
    assert "Leakage        :" in res2.stdout
    pep_len_line = next(
        line for line in res2.stdout.splitlines() if "Peptide len    :" in line
    )
    assert "train=" in pep_len_line
    assert "val=" in pep_len_line
    assert "test=" not in pep_len_line

    assert sorted(p.name for p in r2_out.glob("*")) == [
        "failed_processes.csv",
        "massivekb_splitasym_train.mzpeak",
        "massivekb_splitasym_val.mzpeak",
        "processing_summary.txt",
        "source_coverage_report.txt",
        "source_coverage_stats.json",
        "split_report.txt",
        "split_stats.json",
    ]
    cov_stats = json.loads(
        (r2_out / "source_coverage_stats.json").read_text(encoding="utf-8")
    )
    assert cov_stats["psms_before"] == 9
    assert cov_stats["psms_after"] == 8

    split_stats = json.loads(
        (r2_out / "split_stats.json").read_text(encoding="utf-8")
    )
    assert split_stats["leakage"]["canonical_peptide_overlap"] == 0
    assert split_stats["splits"]["train"]["target_peptides"] == 5
    assert split_stats["splits"]["train"]["unique_canonical_peptides"] == 5
    assert split_stats["splits"]["val"]["target_peptides"] == 2
    assert split_stats["splits"]["val"]["unique_canonical_peptides"] == 2
    assert split_stats["splits"]["test"]["target_peptides"] == 0
    assert split_stats["splits"]["test"]["unique_canonical_peptides"] == 0
    assert (
        split_stats["splits"]["train"]["actual_psms"]
        + split_stats["splits"]["val"]["actual_psms"]
        == 8
    )
    assert split_stats["splits"]["test"]["actual_psms"] == 0

    for sname in ("train", "val"):
        arch = r2_out / f"massivekb_splitasym_{sname}.mzpeak"
        dp = read_dp_params(arch)
        assert dp["ms1_flanking_scans"] == "1,0"
        assert dp["ms1_rt_window_sec"] == "30,0"
        with zipfile.ZipFile(arch, "r") as zf:
            st = pq.read_table(io.BytesIO(zf.read("spectra_metadata.parquet")))
            pt = pq.read_table(
                io.BytesIO(zf.read("spectra_metadata_precursors.parquet"))
            )
            ms1_scans = [
                sn
                for lv, sn in zip(
                    st["ms_level"].to_pylist(),
                    st["opt_scan_number"].to_pylist(),
                    strict=True,
                )
                if lv == 1
            ]
            assert 14 not in ms1_scans
            assert len(ms1_scans) >= 1
            assert all(
                p is not None for p in pt["precursor_index"].to_pylist()
            )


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
    assert read_dp_params(archive)["MassIVE-KB task_id"] == "libA,libB"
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


@pytest.mark.parametrize(
    ("extra_args", "expected_msg"),
    [
        (["--task_id", "../bad"], "Invalid --task_id"),
        (["--task_id", "stubA,stubA"], "Duplicate --task_id"),
        (
            ["--task_id", "badann", "--annotation_column="],
            "--max_psms_per_peptidoform 0",
        ),
        (
            [
                "--task_id",
                "badsplit",
                "--split_dataset",
                "--val_size",
                "2",
            ],
            "--test_size",
        ),
        (
            [
                "--task_id",
                "badms1",
                "--ms1_flanking_scans",
                "2,0",
                "--ms1_rt_window",
                "0,30",
            ],
            "overlapping",
        ),
    ],
)
def test_nextflow_upfront_validation_errors(
    tmp_path: Path,
    extra_args: list[str],
    expected_msg: str,
) -> None:
    res = _run_nextflow(tmp_path, *extra_args)
    assert res.returncode != 0
    combined = res.stdout + res.stderr
    assert expected_msg in combined, combined


def test_nextflow_split_mgf_end_to_end(tmp_path: Path) -> None:
    mirror = tmp_path / "mirror"
    run_rel = "MSV000080011/peak/mgf_split_run.mzML"
    mzml_path = mirror / run_rel
    mzml_path.parent.mkdir(parents=True)

    peptides = [
        "AAVVWWHHKR",
        "CCDDFFGGMR",
        "EEGGHHKKPR",
        "FFMMNNGGAR",
        "GGPPQQRRST",
        "HHSSVVWWAK",
    ]
    spectra = [
        SyntheticSpectrum("scan=1", 1, 10.0, mzs=(400.0,), intensities=(1e4,)),
        *[
            SyntheticSpectrum(
                f"scan={i + 2}",
                2,
                11.0 + i,
                precursor_ref="scan=1",
                precursor_mz=450.0 + i,
                precursor_charge=2,
                dissociation="HCD",
                mzs=(150.1 + i,),
                intensities=(50.0 + i,),
            )
            for i in range(len(peptides))
        ],
    ]
    write_mzml(mzml_path, spectra, indexed=True)

    tsv_path = tmp_path / "mgf_split.tsv"
    with tsv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, delimiter="\t")
        writer.writerow(["filename", "scan", "annotation", "charge"])
        for i, pep in enumerate(peptides):
            writer.writerow([run_rel, str(i + 2), pep, "2"])

    outdir = tmp_path / "results_mgf_split"
    res = _run_nextflow(
        tmp_path,
        "--task_id",
        "mgfsplit",
        "--metadata_tsv",
        str(tsv_path),
        "--local_mirror_dir",
        str(mirror),
        "--output_format",
        "mgf",
        "--ms1_flanking_scans",
        "1",
        "--split_dataset",
        "--val_size",
        "2",
        "--test_size",
        "0",
        "--outdir",
        str(outdir),
    )
    assert res.returncode == 0, res.stdout + res.stderr
    assert "massivekb_mgfsplit_{train,val}.mgf (split mgf)" in res.stdout
    assert "massivekb_mgfsplit_train.mgf" in res.stdout
    assert "massivekb_mgfsplit_val.mgf" in res.stdout
    assert sorted(p.name for p in outdir.glob("*")) == [
        "failed_processes.csv",
        "massivekb_mgfsplit_train.mgf",
        "massivekb_mgfsplit_val.mgf",
        "processing_summary.txt",
        "source_coverage_report.txt",
        "source_coverage_stats.json",
        "split_report.txt",
        "split_stats.json",
    ]

    split_stats = json.loads(
        (outdir / "split_stats.json").read_text(encoding="utf-8")
    )
    assert split_stats["leakage"]["canonical_peptide_overlap"] == 0
    assert split_stats["splits"]["train"]["actual_psms"] == 4
    assert split_stats["splits"]["val"]["actual_psms"] == 2
    assert split_stats["splits"]["test"]["actual_psms"] == 0

    seqs: dict[str, set[str]] = {}
    for sname in ("train", "val"):
        with mgf.MGF(str(outdir / f"massivekb_mgfsplit_{sname}.mgf")) as rdr:
            specs = list(rdr)
        assert len(specs) == split_stats["splits"][sname]["actual_psms"]
        seqs[sname] = {s["params"]["seq"] for s in specs}
    assert not (seqs["train"] & seqs["val"])
    assert seqs["train"] | seqs["val"] == set(peptides)
