"""Tests for MGF spectrum writing and deterministic merging."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import numpy as np
import pytest
from conftest import make_test_record
from pyteomics import mgf

from massivekb_extractor.mgf_io import (
    MgfFileScan,
    merge_mgf_files,
    partition_mgf_files,
    scan_mgf_metadata,
    write_mgf_file,
)
from massivekb_extractor.ms_extract import SpectrumRecord


def test_write_and_merge_mgf_files_preserves_ms2_and_provenance(
    tmp_path: Path,
) -> None:
    mgf_a = tmp_path / "b.mgf"
    mgf_b = tmp_path / "a.mgf"

    write_mgf_file(
        [
            make_test_record(
                spectrum_index=0,
                dataset_id="MSV000080002",
                run_id="MSV000080002/peak/r2.mzML",
                source_file="r2.mzML",
                scan_number=10,
                ms_level=1,
                rt_sec=10.0,
            ),
            make_test_record(
                spectrum_index=1,
                dataset_id="MSV000080002",
                run_id="MSV000080002/peak/r2.mzML",
                source_file="r2.mzML",
                scan_number=11,
                ms_level=2,
                rt_sec=None,
                precursor_mz=600.5,
                precursor_charge=2,
                annotation="SECONDPEP",
                mzs=[123.45678],
                intensities=[0.04],
            ),
        ],
        mgf_a,
    )
    write_mgf_file(
        [
            make_test_record(
                spectrum_index=0,
                dataset_id="MSV000080001",
                run_id="MSV000080001/peak/r1.mzML",
                source_file="r1.mzML",
                scan_number=2,
                ms_level=2,
                rt_sec=12.5,
                precursor_mz=450.25,
                precursor_charge=3,
                annotation="FIRSTPEP",
            ),
        ],
        mgf_b,
    )

    merged = tmp_path / "merged.mgf"
    count = merge_mgf_files([mgf_a, mgf_b], merged)
    assert count == 2

    with mgf.MGF(str(merged)) as reader:
        spectra = list(reader)
    # Deterministic sort by filename: a.mgf first, then b.mgf.
    # MS1 spectrum is excluded from MGF export.
    assert len(spectra) == 2
    assert spectra[0]["params"]["title"] == (
        "mzspec:MSV000080001:r1.mzML:scan:2"
    )
    assert spectra[0]["params"]["seq"] == "FIRSTPEP"
    assert spectra[0]["params"]["pepmass"] == pytest.approx((450.25, 10000.0))
    assert list(spectra[0]["params"]["charge"]) == [3]
    assert spectra[1]["params"]["title"] == (
        "mzspec:MSV000080002:r2.mzML:scan:11"
    )
    assert "rtinseconds" not in spectra[1]["params"]
    # Low intensity 0.04 is NOT truncated to 0.0.
    assert spectra[1]["intensity array"][0] == pytest.approx(0.04, rel=1e-4)

    # Verify raw CHARGE polarity sign (+ / -) formatting.
    from dataclasses import replace

    neg_rec = replace(
        make_test_record(
            spectrum_index=0,
            dataset_id="MSV000080003",
            run_id="MSV000080003/peak/neg.mzML",
            source_file="neg.mzML",
            scan_number=7,
            ms_level=2,
            rt_sec=15.0,
            precursor_mz=350.5,
            precursor_charge=2,
            annotation="NEGPEP",
        ),
        polarity=-1,
    )
    neg_mgf = tmp_path / "neg.mgf"
    assert write_mgf_file([neg_rec], neg_mgf) == 1
    raw_txt = neg_mgf.read_text(encoding="utf-8")
    assert "CHARGE=2-" in raw_txt
    assert "PEPMASS=350.5 10000.0" in raw_txt
    with mgf.MGF(str(neg_mgf)) as reader:
        neg_parsed = list(reader)
    assert list(neg_parsed[0]["params"]["charge"]) == [-2]


def test_write_mgf_append_is_atomic_and_omits_zero_charge(
    tmp_path: Path,
) -> None:
    from dataclasses import replace

    mgf_path = tmp_path / "batch.mgf"
    rec1 = replace(
        make_test_record(
            spectrum_index=0,
            dataset_id="MSV000080001",
            run_id="MSV000080001/peak/r1.mzML",
            source_file="r1.mzML",
            scan_number=0,
            ms_level=2,
            rt_sec=10.0,
            precursor_mz=400.0,
            precursor_charge=0,
            annotation="RUN1",
        ),
        usi=None,
    )
    assert write_mgf_file([rec1], mgf_path, append=False) == 1
    text_after_r1 = mgf_path.read_text(encoding="utf-8")
    assert "CHARGE=" not in text_after_r1
    assert ":scan:0" in text_after_r1

    def _failing_iter() -> Iterator[SpectrumRecord]:
        yield make_test_record(
            spectrum_index=0,
            dataset_id="MSV000080001",
            run_id="MSV000080001/peak/r2.mzML",
            source_file="r2.mzML",
            scan_number=5,
            ms_level=2,
            rt_sec=12.0,
            precursor_mz=500.0,
            precursor_charge=2,
            annotation="PHANTOM",
        )
        raise RuntimeError("mid-run failure")

    with pytest.raises(RuntimeError, match="mid-run failure"):
        write_mgf_file(_failing_iter(), mgf_path, append=True)
    assert "PHANTOM" not in mgf_path.read_text(encoding="utf-8")


def test_scan_mgf_metadata_parses_headers_edge_cases(tmp_path: Path) -> None:
    empty_mgf = tmp_path / "empty.mgf"
    empty_mgf.write_bytes(b"")
    empty_scan = scan_mgf_metadata(empty_mgf)
    assert empty_scan == MgfFileScan(
        path=empty_mgf, num_spectra=0, annotations=[], charges=[]
    )

    sample = tmp_path / "edge.mgf"
    sample.write_bytes(
        b"# Global file comment\r\n"
        b"MASS=Monoisotopic\r\n"
        b"BEGIN IONS\r\n"
        b"TITLE=spec1\r\n"
        b"seq = PEPTIDEK \r\n"
        b"Charge=2+\r\n"
        b"# SEQ=IGNORED\r\n"
        b"100.1 50.0\r\n"
        b"END IONS\r\n"
        b"\r\n"
        b"BEGIN IONS\n"
        b"TITLE=spec2\n"
        b"SEQ=M[Oxidation]AK\n"
        b"CHARGE=2-\n"
        b"200.2 10.0\n"
        b"END IONS\n"
        b"BEGIN IONS\n"
        b"TITLE=spec3\n"
        b"SEQ=AMBIG\n"
        b"CHARGE=2+ and 3+\n"
        b"END IONS\n"
        b"BEGIN IONS\n"
        b"TITLE=spec4\n"
        b"SEQ=BADCHG\n"
        b"CHARGE=bad\n"
        b"END IONS\n"
        b"BEGIN IONS\n"
        b"TITLE=spec5\n"
        b"SEQ=ZEROCHG\n"
        b"CHARGE=0+\n"
        b"END IONS\n"
        b"BEGIN IONS\n"
        b"TITLE=spec6\n"
        b"PEPMASS=400.5\n"
        b"123.4 5.0\n"
        b"END IONS"
    )
    scan = scan_mgf_metadata(sample)
    assert scan.path == sample
    assert scan.num_spectra == 6
    assert scan.annotations == [
        "PEPTIDEK",
        "M[Oxidation]AK",
        "AMBIG",
        "BADCHG",
        "ZEROCHG",
        None,
    ]
    assert scan.charges == [2, -2, None, None, None, None]


def test_scan_mgf_metadata_rejects_malformed_framing(tmp_path: Path) -> None:
    nested = tmp_path / "nested.mgf"
    nested.write_text("BEGIN IONS\nSEQ=AAA\nBEGIN IONS\nEND IONS\n")
    with pytest.raises(ValueError, match="BEGIN IONS"):
        scan_mgf_metadata(nested)

    unclosed = tmp_path / "unclosed.mgf"
    unclosed.write_text("BEGIN IONS\nSEQ=AAA\n100.0 10.0\n")
    with pytest.raises(ValueError, match="Unclosed"):
        scan_mgf_metadata(unclosed)


def test_partition_mgf_files_streams_verbatim_and_is_atomic(
    tmp_path: Path,
) -> None:
    empty_in = tmp_path / "00_empty.mgf"
    empty_in.write_bytes(b"")

    data_in = tmp_path / "01_data.mgf"
    data_in.write_bytes(
        b"BEGIN IONS\r\n"
        b"TITLE=s0\r\n"
        b"PEPMASS=400.123456 999\r\n"
        b"CHARGE=2+\r\n"
        b"SEQ=AAA\r\n"
        b"111.111111 42.5\r\n"
        b"END IONS\r\n"
        b"\r\n"
        b"BEGIN IONS\n"
        b"TITLE=s1\n"
        b"PEPMASS=500.25\n"
        b"SEQ=BBB\n"
        b"222.222222 10\n"
        b"END IONS\n"
        b"BEGIN IONS\n"
        b"TITLE=s2\n"
        b"PEPMASS=600.5\n"
        b"SEQ=CCC\n"
        b"333.333333 1\n"
        b"END IONS"
    )

    out_dir = tmp_path / "out"
    outputs = {
        0: out_dir / "split_train.mgf",
        1: out_dir / "split_val.mgf",
        2: out_dir / "split_test.mgf",
    }
    counts = partition_mgf_files(
        [empty_in, data_in],
        [np.empty(0, dtype=np.int8), np.array([0, 1, 0], dtype=np.int8)],
        outputs,
    )
    assert counts == {0: 2, 1: 1, 2: 0}
    assert outputs[2].is_file()
    assert outputs[2].stat().st_size == 0

    with mgf.MGF(str(outputs[0])) as r0:
        s0 = list(r0)
    assert [s["params"]["title"] for s in s0] == ["s0", "s2"]
    assert [s["params"]["seq"] for s in s0] == ["AAA", "CCC"]
    assert s0[0]["m/z array"][0] == pytest.approx(111.111111)
    assert b"111.111111 42.5" in outputs[0].read_bytes()

    with mgf.MGF(str(outputs[1])) as r1:
        s1 = list(r1)
    assert [s["params"]["title"] for s in s1] == ["s1"]
    assert s1[0]["params"]["seq"] == "BBB"

    # Mismatched assignment length fails atomically with no .part files.
    fail_dir = tmp_path / "fail_len"
    fail_outs = {0: fail_dir / "a.mgf", 1: fail_dir / "b.mgf"}
    with pytest.raises(ValueError, match="spectrum count"):
        partition_mgf_files(
            [data_in],
            [np.array([0, 1], dtype=np.int8)],
            fail_outs,
        )
    assert not list(fail_dir.glob("*"))

    # Unknown split ID fails atomically without stray .part files.
    fail_id_dir = tmp_path / "fail_id"
    fail_id_outs = {0: fail_id_dir / "a.mgf"}
    with pytest.raises(ValueError, match="split ID"):
        partition_mgf_files(
            [data_in],
            [np.array([0, 9, 0], dtype=np.int8)],
            fail_id_outs,
        )
    assert not list(fail_id_dir.glob("*"))

    # Non-1D, float, and bool assignments fail upfront before I/O.
    for bad_assign in (
        np.array([[0, 1, 0]], dtype=np.int8),
        np.array([0.0, 1.0, 0.0], dtype=np.float64),
        np.array([False, True, False], dtype=bool),
    ):
        bad_dir = tmp_path / f"bad_{bad_assign.dtype}_{bad_assign.ndim}"
        with pytest.raises(ValueError, match="1D integer"):
            partition_mgf_files(
                [data_in],
                [bad_assign],
                {0: bad_dir / "a.mgf", 1: bad_dir / "b.mgf"},
            )
        assert not bad_dir.exists()
