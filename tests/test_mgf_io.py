"""Tests for MGF spectrum writing and deterministic merging."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import pytest
from conftest import make_test_record
from pyteomics import mgf

from massivekb_extractor.mgf_io import merge_mgf_files, write_mgf_file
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
