"""Tests for HUPO-PSI mzPeak v0.9.0 single-run and multi-source I/O."""

from __future__ import annotations

import hashlib
import io
import json
import zipfile
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import pytest
from conftest import make_test_record

from massivekb_extractor.ms_extract import SpectrumRecord
from massivekb_extractor.mzpeak_io import (
    MzPeakBatchWriter,
    SourceFileMetadata,
    merge_mzpeak_files,
    partition_mzpeak_files,
    scan_mzpeak_metadata,
    write_mzpeak_file,
)


def _verify_archive_container(path: Path) -> tuple[dict, zipfile.ZipFile]:
    zf = zipfile.ZipFile(path, "r")
    names = zf.namelist()
    assert "mzpeak_index.json" in names
    # All members MUST be stored uncompressed (ZIP_STORED).
    for info in zf.infolist():
        assert info.compress_type == zipfile.ZIP_STORED
    index_data = json.loads(zf.read("mzpeak_index.json").decode("utf-8"))
    listed_names = {entry["name"] for entry in index_data["files"]}
    actual_members = set(names) - {"mzpeak_index.json"}
    assert listed_names == actual_members
    # Verify every SHA-512 member checksum.
    for entry in index_data["files"]:
        raw = zf.read(entry["name"])
        expected = hashlib.sha512(raw).hexdigest()
        assert entry["checksum"] == expected
        assert len(entry["checksum"]) == 128
    return index_data, zf


def test_write_single_run_mzpeak_separates_profile_and_centroid(
    tmp_path: Path,
) -> None:
    # Unsorted MS1 m/z values verify ascending sort requirement.
    records = [
        make_test_record(
            spectrum_index=0,
            dataset_id="MSV000080001",
            run_id="MSV000080001/ccms_peak/run1.mzML",
            source_file="run1.mzML",
            scan_number=1,
            ms_level=1,
            rt_sec=60.0,
            representation="profile",
            mzs=[500.5, 400.25],
            intensities=[2500.0, 1000.0],
        ),
        make_test_record(
            spectrum_index=1,
            dataset_id="MSV000080001",
            run_id="MSV000080001/ccms_peak/run1.mzML",
            source_file="run1.mzML",
            scan_number=2,
            ms_level=2,
            rt_sec=75.0,
            representation="centroid",
            precursor_spectrum_index=0,
            precursor_mz=500.25,
            precursor_charge=2,
            annotation="PEPTIDE",
            mzs=[250.5, 150.1],
            intensities=[800.0, 400.0],
        ),
    ]
    sf = SourceFileMetadata(
        name="run1.mzML",
        location="ftp://massive-ftp.ucsd.edu/z01/MSV000080001/ccms_peak",
        run_id="MSV000080001/ccms_peak/run1.mzML",
        file_format="mzml",
        sha1="a" * 40,
    )
    out = tmp_path / "run1.mzpeak"
    written = write_mzpeak_file(
        records, out, source_file=sf, run_name="run1", task_id="task1"
    )
    assert written == 2

    index_data, zf = _verify_archive_container(out)
    with zf:
        meta = index_data["metadata"]
        assert meta["version"] == "0.9.0"
        assert len(meta["file_description"]["source_files"]) == 1
        sf_id = meta["file_description"]["source_files"][0]["id"]
        assert meta["run"]["default_source_file_id"] == sf_id

        spec_tbl = pq.read_table(
            io.BytesIO(zf.read("spectra_metadata.parquet"))
        )
        assert spec_tbl["index"].to_pylist() == [0, 1]
        # mzPeak requires time in minutes (UO:0000031).
        assert spec_tbl["time"].to_pylist() == pytest.approx([1.0, 1.25])
        assert spec_tbl["spectrum_representation"].to_pylist() == [
            "MS:1000128",
            "MS:1000127",
        ]
        assert spec_tbl["number_of_data_points"].to_pylist() == [2, 0]
        assert spec_tbl["number_of_peaks"].to_pylist() == [0, 2]
        assert spec_tbl["opt_source_file_id"].to_pylist() == [sf_id, sf_id]
        assert spec_tbl["opt_annotation"].to_pylist() == [None, "PEPTIDE"]

        scan_tbl = pq.read_table(
            io.BytesIO(zf.read("spectra_metadata_scans.parquet"))
        )
        assert scan_tbl["opt_source_file_id"].to_pylist() == [sf_id, sf_id]
        assert scan_tbl["spectrum_reference"].to_pylist() == [
            "mzspec:MSV000080001:run1.mzML:scan:1",
            "mzspec:MSV000080001:run1.mzML:scan:2",
        ]

        prec_tbl = pq.read_table(
            io.BytesIO(zf.read("spectra_metadata_precursors.parquet"))
        )
        assert prec_tbl["source_index"].to_pylist() == [1]
        assert prec_tbl["precursor_index"].to_pylist() == [0]
        assert (
            prec_tbl["activation"][0]["dissociation_method"].as_py()
            == "MS:1000422"
        )

        # Profile MS1 goes in spectra_data.parquet, sorted by m/z.
        with zf.open("spectra_data.parquet") as dh:
            pf_data = pq.ParquetFile(dh)
            assert pf_data.metadata.metadata[b"spectrum_count"] == b"1"
            assert (
                pf_data.metadata.metadata[b"spectrum_data_point_count"] == b"2"
            )
            data_tbl = pf_data.read()
        pts_data = data_tbl["point"].to_pylist()
        assert [(p["spectrum_index"], p["mz"]) for p in pts_data] == [
            (0, 400.25),
            (0, 500.5),
        ]
        assert [p["intensity"] for p in pts_data] == pytest.approx(
            [1000.0, 2500.0]
        )

        # Centroid MS2 goes in spectra_peaks.parquet, sorted by m/z.
        with zf.open("spectra_peaks.parquet") as ph:
            pf_peaks = pq.ParquetFile(ph)
            assert pf_peaks.metadata.metadata[b"spectrum_count"] == b"1"
            assert (
                pf_peaks.metadata.metadata[b"spectrum_data_point_count"]
                == b"2"
            )
            peaks_tbl = pf_peaks.read()
        pts_peaks = peaks_tbl["point"].to_pylist()
        assert [(p["spectrum_index"], p["mz"]) for p in pts_peaks] == [
            (1, 150.1),
            (1, 250.5),
        ]
        assert [p["intensity"] for p in pts_peaks] == pytest.approx(
            [400.0, 800.0]
        )


def test_merge_mzpeak_combines_multiple_sources_and_remaps_ids(
    tmp_path: Path,
) -> None:
    run_b_path = tmp_path / "b_run.mzpeak"
    run_a_path = tmp_path / "a_run.mzpeak"

    write_mzpeak_file(
        [
            make_test_record(
                spectrum_index=0,
                dataset_id="MSV000080001",
                run_id="MSV000080001/ccms_peak/r1.mzML",
                source_file="r1.mzML",
                scan_number=1,
                ms_level=1,
                rt_sec=30.0,
                representation="profile",
                mzs=[400.0],
                intensities=[1000.0],
            ),
            make_test_record(
                spectrum_index=1,
                dataset_id="MSV000080001",
                run_id="MSV000080001/ccms_peak/r1.mzML",
                source_file="r1.mzML",
                scan_number=2,
                ms_level=2,
                rt_sec=36.0,
                representation="centroid",
                precursor_spectrum_index=0,
                precursor_mz=400.2,
                precursor_charge=2,
                annotation="FIRSTPEP",
            ),
        ],
        run_a_path,
        source_file=SourceFileMetadata(
            name="r1.mzML",
            location="ftp://massive-ftp.ucsd.edu/z01/MSV000080001/ccms_peak",
            run_id="MSV000080001/ccms_peak/r1.mzML",
            file_format="mzml",
            sha1="1" * 40,
        ),
        run_name="r1",
    )

    write_mzpeak_file(
        [
            make_test_record(
                spectrum_index=0,
                dataset_id="MSV000080002",
                run_id="MSV000080002/peak/r2.mzXML",
                source_file="r2.mzXML",
                scan_number=10,
                ms_level=1,
                rt_sec=120.0,
                representation="centroid",
                mzs=[500.0],
                intensities=[2000.0],
            ),
            make_test_record(
                spectrum_index=1,
                dataset_id="MSV000080002",
                run_id="MSV000080002/peak/r2.mzXML",
                source_file="r2.mzXML",
                scan_number=11,
                ms_level=2,
                rt_sec=126.0,
                representation="centroid",
                precursor_spectrum_index=0,
                precursor_mz=500.3,
                precursor_charge=3,
                annotation="SECONDPEP",
            ),
            make_test_record(
                spectrum_index=2,
                dataset_id="MSV000080002",
                run_id="MSV000080002/peak/r2.mzXML",
                source_file="r2.mzXML",
                scan_number=12,
                ms_level=2,
                rt_sec=132.0,
                representation="centroid",
                precursor_spectrum_index=None,
                precursor_mz=510.4,
                precursor_charge=2,
                annotation="ORPHANPEP",
            ),
        ],
        run_b_path,
        source_file=SourceFileMetadata(
            name="r2.mzXML",
            location="ftp://massive-ftp.ucsd.edu/v01/MSV000080002/peak",
            run_id="MSV000080002/peak/r2.mzXML",
            file_format="mzxml",
            sha1="2" * 40,
        ),
        run_name="r2",
    )

    merged = tmp_path / "massivekb_t1.mzpeak"
    # Pass unsorted order; merger must sort by filename.
    total = merge_mzpeak_files([run_b_path, run_a_path], merged, task_id="t1")
    assert total == 5

    index_data, zf = _verify_archive_container(merged)
    assert index_data["metadata"]["run"]["id"] == "massivekb_t1"
    with zf:
        sfs = index_data["metadata"]["file_description"]["source_files"]
        assert len(sfs) == 2
        sf_by_id = {sf["id"]: sf for sf in sfs}
        assert [sf["name"] for sf in sfs] == ["r1.mzML", "r2.mzXML"]
        sf1_id, sf2_id = sfs[0]["id"], sfs[1]["id"]
        assert sf1_id != sf2_id

        spec_tbl = pq.read_table(
            io.BytesIO(zf.read("spectra_metadata.parquet"))
        )
        assert spec_tbl["index"].to_pylist() == [0, 1, 2, 3, 4]
        assert spec_tbl["opt_source_file_id"].to_pylist() == [
            sf1_id,
            sf1_id,
            sf2_id,
            sf2_id,
            sf2_id,
        ]
        # Every scan's opt_source_file_id resolves to file_description.
        scan_tbl = pq.read_table(
            io.BytesIO(zf.read("spectra_metadata_scans.parquet"))
        )
        assert scan_tbl["source_index"].to_pylist() == [0, 1, 2, 3, 4]
        assert scan_tbl["scan_index"].to_pylist() == [0, 1, 2, 3, 4]
        assert scan_tbl["opt_source_file_id"].to_pylist() == [
            sf1_id,
            sf1_id,
            sf2_id,
            sf2_id,
            sf2_id,
        ]
        for sf_ref in scan_tbl["opt_source_file_id"].to_pylist():
            assert sf_ref in sf_by_id

        # Precursor FKs shifted cleanly across runs.
        prec_tbl = pq.read_table(
            io.BytesIO(zf.read("spectra_metadata_precursors.parquet"))
        )
        assert prec_tbl["source_index"].to_pylist() == [1, 3, 4]
        assert prec_tbl["precursor_index"].to_pylist() == [0, 2, None]

        sel_tbl = pq.read_table(
            io.BytesIO(zf.read("spectra_metadata_selected_ions.parquet"))
        )
        assert sel_tbl["source_index"].to_pylist() == [1, 3, 4]
        assert sel_tbl["precursor_index"].to_pylist() == [0, 2, None]
        assert sel_tbl["selected_ion_index"].to_pylist() == [0, 1, 2]

        # Profile (0) in spectra_data; centroid (1, 2, 3, 4) in peaks.
        data_tbl = pq.read_table(io.BytesIO(zf.read("spectra_data.parquet")))
        data_idxs = {
            p["spectrum_index"] for p in data_tbl["point"].to_pylist()
        }
        assert data_idxs == {0}
        peaks_tbl = pq.read_table(io.BytesIO(zf.read("spectra_peaks.parquet")))
        assert {
            p["spectrum_index"] for p in peaks_tbl["point"].to_pylist()
        } == {1, 2, 3, 4}


def test_merge_mzpeak_empty_list_writes_valid_archive(tmp_path: Path) -> None:
    merged = tmp_path / "empty.mzpeak"
    assert merge_mzpeak_files([], merged, task_id="empty") == 0
    index_data, zf = _verify_archive_container(merged)
    with zf:
        spec_tbl = pq.read_table(
            io.BytesIO(zf.read("spectra_metadata.parquet"))
        )
        assert spec_tbl.num_rows == 0
        sfs = index_data["metadata"]["file_description"]["source_files"]
        assert len(sfs) == 1
        assert index_data["metadata"]["run"]["id"] == "massivekb_empty"
        assert sfs[0]["name"] == "massivekb_empty.tsv"


def test_merge_mzpeak_remaps_unpublished_usi_references(
    tmp_path: Path,
) -> None:
    run1 = tmp_path / "a_pub.mzpeak"
    run2 = tmp_path / "b_unpub.mzpeak"

    write_mzpeak_file(
        [
            make_test_record(
                spectrum_index=0,
                dataset_id="MSV000080001",
                run_id="MSV000080001/r1.mzML",
                source_file="r1.mzML",
                scan_number=1,
                ms_level=2,
                rt_sec=10.0,
                precursor_mz=400.0,
                precursor_charge=2,
                annotation="PUBPEP",
            ),
        ],
        run1,
        source_file=SourceFileMetadata(
            name="r1.mzML",
            location="file:///pub",
            run_id="MSV000080001/r1.mzML",
            file_format="mzml",
        ),
        run_name="r1",
    )
    write_mzpeak_file(
        [
            make_test_record(
                spectrum_index=0,
                dataset_id=None,
                run_id="local/r2.mzML",
                source_file="r2.mzML",
                scan_number=5,
                ms_level=2,
                rt_sec=20.0,
                precursor_spectrum_index=None,
                precursor_mz=500.0,
                precursor_charge=2,
                annotation="UNPUBPEP",
            ),
        ],
        run2,
        source_file=SourceFileMetadata(
            name="r2.mzML",
            location="file:///local",
            run_id="local/r2.mzML",
            file_format="mzml",
        ),
        run_name="r2",
    )

    merged = tmp_path / "merged_unpub.mzpeak"
    assert merge_mzpeak_files([run1, run2], merged, task_id="unpub") == 2
    _, zf = _verify_archive_container(merged)
    with zf:
        scan_tbl = pq.read_table(
            io.BytesIO(zf.read("spectra_metadata_scans.parquet"))
        )
        assert scan_tbl["spectrum_reference"].to_pylist() == [
            "mzspec:MSV000080001:r1.mzML:scan:1",
            "mzspec:USI000000:sf_000002:scan:5",
        ]
        prec_tbl = pq.read_table(
            io.BytesIO(zf.read("spectra_metadata_precursors.parquet"))
        )
        assert prec_tbl["precursor_id"].to_pylist() == [
            "mzspec:MSV000080001:r1.mzML:scan:1",
            "mzspec:USI000000:sf_000002:scan:1",
        ]


def test_batch_writer_and_merge_coalesce_row_groups(tmp_path: Path) -> None:
    # Stream 2 runs into 1 batch archive with small chunk thresholds.
    batch_a = tmp_path / "batch_a.mzpeak"
    with MzPeakBatchWriter(
        batch_a,
        run_name="batch_a",
        task_id="t_coal",
        compression_level=1,
        metadata_chunk_rows=2,
        signal_chunk_points=3,
    ) as writer:
        for i in range(2):
            writer.add_run(
                [
                    make_test_record(
                        spectrum_index=0,
                        dataset_id="MSV000080001",
                        run_id=f"MSV000080001/peak/r{i}.mzML",
                        source_file=f"r{i}.mzML",
                        scan_number=1,
                        ms_level=1,
                        rt_sec=10.0,
                        representation="centroid",
                        mzs=[400.0, 500.0],
                        intensities=[100.0, 200.0],
                    ),
                    make_test_record(
                        spectrum_index=1,
                        dataset_id="MSV000080001",
                        run_id=f"MSV000080001/peak/r{i}.mzML",
                        source_file=f"r{i}.mzML",
                        scan_number=2,
                        ms_level=2,
                        rt_sec=12.0,
                        representation="centroid",
                        precursor_spectrum_index=0,
                        precursor_mz=400.2,
                        precursor_charge=2,
                        annotation=f"PEP{i}",
                    ),
                ],
                source_file=SourceFileMetadata(
                    name=f"r{i}.mzML",
                    location="ftp://host/v01/MSV000080001/peak",
                    run_id=f"MSV000080001/peak/r{i}.mzML",
                    file_format="mzml",
                ),
            )

    # Create 10 small single-run archives + batch_a and merge with coalescing.
    inputs = [batch_a]
    for j in range(10):
        rp = tmp_path / f"run_{j:02d}.mzpeak"
        write_mzpeak_file(
            [
                make_test_record(
                    spectrum_index=0,
                    dataset_id="MSV000080002",
                    run_id=f"MSV000080002/peak/s{j}.mzML",
                    source_file=f"s{j}.mzML",
                    scan_number=5,
                    ms_level=2,
                    rt_sec=20.0,
                    precursor_mz=500.0,
                    precursor_charge=2,
                    annotation=f"S{j}",
                )
            ],
            rp,
            source_file=SourceFileMetadata(
                name=f"s{j}.mzML",
                location="ftp://host/v01/MSV000080002/peak",
                run_id=f"MSV000080002/peak/s{j}.mzML",
                file_format="mzml",
            ),
            run_name=f"s{j}",
        )
        inputs.append(rp)

    merged = tmp_path / "coalesced.mzpeak"
    total = merge_mzpeak_files(
        inputs,
        merged,
        task_id="t_coal",
        metadata_row_group_rows=100,
        signal_row_group_points=1000,
    )
    assert total == 14
    index_data, zf = _verify_archive_container(merged)
    with zf:
        assert (
            len(index_data["metadata"]["file_description"]["source_files"])
            == 12
        )
        with zf.open("spectra_metadata.parquet") as mh:
            pf_meta = pq.ParquetFile(mh)
            # 11 input archives coalesced into 1 row group (not 11).
            assert pf_meta.num_row_groups == 1
            assert pf_meta.metadata.num_rows == 14
        with zf.open("spectra_peaks.parquet") as ph:
            pf_peaks = pq.ParquetFile(ph)
            assert pf_peaks.num_row_groups == 1
            assert pf_peaks.metadata.metadata[b"spectrum_count"] == b"14"
            assert (
                pf_peaks.metadata.metadata[b"spectrum_data_point_count"]
                == b"28"
            )


def test_coalescer_emits_uniform_row_groups_and_preserves_nce(
    tmp_path: Path,
) -> None:
    from dataclasses import replace

    inputs: list[Path] = []
    for i in range(4):
        rec = replace(
            make_test_record(
                spectrum_index=0,
                dataset_id="MSV000080001",
                run_id=f"MSV000080001/peak/r{i}.mzML",
                source_file=f"r{i}.mzML",
                scan_number=i + 1,
                ms_level=2,
                rt_sec=10.0 + i,
                precursor_mz=500.0,
                precursor_charge=2,
                annotation=f"P{i}",
            ),
            collision_energy=None,
            normalized_collision_energy=27.5,
            psm_charge=99999,  # out-of-range int16 handled safely
        )
        p = tmp_path / f"in_{i:02d}.mzpeak"
        write_mzpeak_file(
            [rec, replace(rec, spectrum_index=1, scan_number=i + 100)],
            p,
            source_file=SourceFileMetadata(
                name=f"r{i}.mzML",
                location="ftp://host/v01/MSV000080001/peak",
                run_id=f"MSV000080001/peak/r{i}.mzML",
                file_format="mzml",
            ),
            run_name=f"r{i}",
        )
        inputs.append(p)

    # 8 spectra across 4 inputs with target row_group_rows=3 -> [3, 3, 2].
    merged = tmp_path / "uniform.mzpeak"
    assert (
        merge_mzpeak_files(
            inputs, merged, task_id="u1", metadata_row_group_rows=3
        )
        == 8
    )
    _, zf = _verify_archive_container(merged)
    with zf:
        with zf.open("spectra_metadata.parquet") as mh:
            pf = pq.ParquetFile(mh)
            sizes = [
                pf.metadata.row_group(i).num_rows
                for i in range(pf.num_row_groups)
            ]
            assert sizes == [3, 3, 2]
            spec_tbl = pf.read()
            assert spec_tbl["opt_psm_charge"].to_pylist() == [None] * 8
        prec_tbl = pq.read_table(
            io.BytesIO(zf.read("spectra_metadata_precursors.parquet"))
        )
        act0 = prec_tbl["activation"][0].as_py()
        assert act0["collision_energy"] is None
        assert len(act0["parameters"]) == 1
        assert act0["parameters"][0]["accession"] == "MS:1000138"
        assert act0["parameters"][0]["unit"] == "UO:0000187"
        assert act0["parameters"][0]["value"]["float"] == pytest.approx(27.5)


def test_merge_mzpeak_custom_run_id_and_temp_dir_staging(
    tmp_path: Path,
) -> None:
    stage_dir = tmp_path / "custom_stage"
    merged = tmp_path / "out" / "cohort_custom.mzpeak"
    total = merge_mzpeak_files(
        [],
        merged,
        task_id="local",
        run_id="cohort_custom",
        temp_dir=stage_dir,
    )
    assert total == 0
    assert stage_dir.is_dir()
    assert list(stage_dir.iterdir()) == []
    assert [p.name for p in merged.parent.iterdir()] == [
        "cohort_custom.mzpeak"
    ]
    index_data, zf = _verify_archive_container(merged)
    with zf:
        assert index_data["metadata"]["run"]["id"] == "cohort_custom"
        sf_name = index_data["metadata"]["file_description"]["source_files"][
            0
        ]["name"]
        assert sf_name == "cohort_custom.tsv"


def test_batch_writer_rolls_back_failed_run_without_corrupting_merge(
    tmp_path: Path,
) -> None:
    def _failing_run() -> Iterator[SpectrumRecord]:
        yield make_test_record(
            spectrum_index=0,
            dataset_id="MSV000080001",
            run_id="MSV000080001/peak/r2.mzML",
            source_file="r2.mzML",
            scan_number=1,
            ms_level=2,
            rt_sec=15.0,
            precursor_mz=500.0,
            precursor_charge=2,
            annotation="PHANTOM",
            mzs=[100.0, 200.0],
            intensities=[10.0, 20.0],
        )
        raise RuntimeError("truncated mzML mid-run")

    batch_out = tmp_path / "batch.mzpeak"
    with MzPeakBatchWriter(
        batch_out,
        run_name="b1",
        task_id="t1",
        metadata_chunk_rows=1,
        signal_chunk_points=1,
    ) as writer:
        writer.add_run(
            [
                make_test_record(
                    spectrum_index=0,
                    dataset_id="MSV000080001",
                    run_id="MSV000080001/peak/r1.mzML",
                    source_file="r1.mzML",
                    scan_number=1,
                    ms_level=2,
                    rt_sec=10.0,
                    precursor_mz=400.0,
                    precursor_charge=2,
                    annotation="RUN1",
                )
            ],
            source_file=SourceFileMetadata(
                name="r1.mzML",
                location="file:///r1",
                run_id="MSV000080001/peak/r1.mzML",
                file_format="mzml",
            ),
        )
        with pytest.raises(RuntimeError, match="truncated mzML"):
            writer.add_run(
                _failing_run(),
                source_file=SourceFileMetadata(
                    name="r2.mzML",
                    location="file:///r2",
                    run_id="MSV000080001/peak/r2.mzML",
                    file_format="mzml",
                ),
            )
        writer.add_run(
            [
                make_test_record(
                    spectrum_index=0,
                    dataset_id="MSV000080001",
                    run_id="MSV000080001/peak/r3.mzML",
                    source_file="r3.mzML",
                    scan_number=1,
                    ms_level=2,
                    rt_sec=20.0,
                    precursor_mz=600.0,
                    precursor_charge=2,
                    annotation="RUN3",
                )
            ],
            source_file=SourceFileMetadata(
                name="r3.mzML",
                location="file:///r3",
                run_id="MSV000080001/peak/r3.mzML",
                file_format="mzml",
            ),
        )

    merged_out = tmp_path / "merged.mzpeak"
    assert merge_mzpeak_files([batch_out], merged_out, task_id="t1") == 2
    idx, zf = _verify_archive_container(merged_out)
    with zf:
        sfs = {
            sf["id"]: sf["name"]
            for sf in idx["metadata"]["file_description"]["source_files"]
        }
        assert sfs == {"sf_000001": "r1.mzML", "sf_000002": "r3.mzML"}
        spec_tbl = pq.read_table(
            io.BytesIO(zf.read("spectra_metadata.parquet"))
        )
        assert spec_tbl["opt_annotation"].to_pylist() == ["RUN1", "RUN3"]
        assert spec_tbl["index"].to_pylist() == [0, 1]
        assert spec_tbl["opt_source_file_id"].to_pylist() == [
            "sf_000001",
            "sf_000002",
        ]


def test_signal_parquet_uses_byte_stream_split_for_floats(
    tmp_path: Path,
) -> None:
    out = tmp_path / "bss.mzpeak"
    write_mzpeak_file(
        [
            make_test_record(
                spectrum_index=0,
                dataset_id="MSV000080001",
                run_id="MSV000080001/peak/r1.mzML",
                source_file="r1.mzML",
                scan_number=1,
                ms_level=2,
                rt_sec=10.0,
                mzs=[100.1, 200.2, 300.3, 400.4],
                intensities=[10.0, 20.0, 30.0, 40.0],
            )
        ],
        out,
        source_file=SourceFileMetadata(
            name="r1.mzML",
            location="file:///r1",
            run_id="MSV000080001/peak/r1.mzML",
            file_format="mzml",
        ),
        run_name="r1",
    )
    merged = tmp_path / "bss_merged.mzpeak"
    merge_mzpeak_files([out], merged, task_id="bss")
    for archive in (out, merged):
        with (
            zipfile.ZipFile(archive, "r") as zf,
            zf.open("spectra_peaks.parquet", "r") as ph,
        ):
            rg = pq.ParquetFile(ph).metadata.row_group(0)
            encs = {
                rg.column(c).path_in_schema: rg.column(c).encodings
                for c in range(rg.num_columns)
            }
            assert "BYTE_STREAM_SPLIT" in encs["point.mz"]
            assert "BYTE_STREAM_SPLIT" in encs["point.intensity"]


def test_selected_ion_clamps_non_finite_and_out_of_range_values(
    tmp_path: Path,
) -> None:
    from dataclasses import replace

    rec = replace(
        make_test_record(
            spectrum_index=0,
            dataset_id="MSV000080001",
            run_id="MSV000080001/peak/r1.mzML",
            source_file="r1.mzML",
            scan_number=1,
            ms_level=2,
            rt_sec=10.0,
            precursor_mz=500.0,
            precursor_charge=2,
        ),
        precursor_intensity=1e50,
        precursor_charge=10**12,
    )
    out = tmp_path / "clamped.mzpeak"
    write_mzpeak_file(
        [rec],
        out,
        source_file=SourceFileMetadata(
            name="r1.mzML",
            location="file:///r1",
            run_id="MSV000080001/peak/r1.mzML",
            file_format="mzml",
        ),
        run_name="r1",
    )
    with zipfile.ZipFile(out, "r") as zf:
        sel = pq.read_table(
            io.BytesIO(zf.read("spectra_metadata_selected_ions.parquet"))
        )
        assert sel["charge_state"].to_pylist() == [None]
        assert sel["peak_intensity"].to_pylist()[0] is not None
        assert sel["peak_intensity"].to_pylist()[0] < float("inf")


def _read_dp_params_io(index_doc: dict) -> dict[str, object]:
    params: dict[str, object] = {}
    for dp in index_doc["metadata"].get("data_processing_method_list", []):
        for method in dp.get("methods", []):
            for param in method.get("parameters", []):
                name = param.get("name")
                if name is not None and "value" in param:
                    params[name] = param["value"]
    return params


def test_merge_and_scan_ms1_window_provenance_scalar_and_asymmetric(
    tmp_path: Path,
) -> None:
    src = tmp_path / "src.mzpeak"
    write_mzpeak_file(
        [
            make_test_record(
                spectrum_index=0,
                dataset_id="MSV000080001",
                run_id="MSV000080001/peak/r1.mzML",
                source_file="r1.mzML",
                scan_number=1,
                ms_level=1,
                rt_sec=10.0,
                representation="profile",
                mzs=[400.0],
                intensities=[100.0],
            ),
            make_test_record(
                spectrum_index=1,
                dataset_id="MSV000080001",
                run_id="MSV000080001/peak/r1.mzML",
                source_file="r1.mzML",
                scan_number=2,
                ms_level=2,
                rt_sec=12.0,
                precursor_spectrum_index=0,
                precursor_mz=400.5,
                precursor_charge=2,
                annotation="PEPTIDE",
            ),
        ],
        src,
        source_file=SourceFileMetadata(
            name="r1.mzML",
            location="file:///r1",
            run_id="MSV000080001/peak/r1.mzML",
            file_format="mzml",
        ),
        run_name="r1",
    )

    sym_out = tmp_path / "sym.mzpeak"
    merge_mzpeak_files(
        [src],
        sym_out,
        task_id="sym",
        ms1_flanking_scans=1,
        ms1_rt_window_sec=30.0,
    )
    idx_sym, zf_sym = _verify_archive_container(sym_out)
    with zf_sym:
        dp_sym = _read_dp_params_io(idx_sym)
        assert dp_sym["ms1_flanking_scans"] == 1
        assert type(dp_sym["ms1_flanking_scans"]) is int
        assert dp_sym["ms1_rt_window_sec"] == 30.0
        assert type(dp_sym["ms1_rt_window_sec"]) is float
    scan_sym = scan_mzpeak_metadata(sym_out)
    assert scan_sym.ms1_flanking_scans == (1, 1)
    assert scan_sym.ms1_rt_window_sec == (30.0, 30.0)

    asym_out = tmp_path / "asym.mzpeak"
    merge_mzpeak_files(
        [src],
        asym_out,
        task_id="asym",
        ms1_flanking_scans="1,0",
        ms1_rt_window_sec="30,0",
    )
    idx_asym, zf_asym = _verify_archive_container(asym_out)
    with zf_asym:
        dp_asym = _read_dp_params_io(idx_asym)
        assert dp_asym["ms1_flanking_scans"] == "1,0"
        assert dp_asym["ms1_rt_window_sec"] == "30,0"
    scan_asym = scan_mzpeak_metadata(asym_out)
    assert scan_asym.ms1_flanking_scans == (1, 0)
    assert scan_asym.ms1_rt_window_sec == (30.0, 0.0)

    off_out = tmp_path / "off.mzpeak"
    merge_mzpeak_files(
        [src],
        off_out,
        task_id="off",
        ms1_flanking_scans="0,0",
        ms1_rt_window_sec="0,0",
    )
    idx_off, zf_off = _verify_archive_container(off_out)
    with zf_off:
        dp_off = _read_dp_params_io(idx_off)
        assert dp_off["ms1_flanking_scans"] == 0
        assert type(dp_off["ms1_flanking_scans"]) is int
        assert "ms1_rt_window_sec" not in dp_off
    scan_off = scan_mzpeak_metadata(off_out)
    assert scan_off.ms1_flanking_scans == (0, 0)
    assert scan_off.ms1_rt_window_sec is None


def test_partition_mzpeak_allow_dropped_precursor_nullifies_or_raises(
    tmp_path: Path,
) -> None:
    src = tmp_path / "drop_prec.mzpeak"
    write_mzpeak_file(
        [
            make_test_record(
                spectrum_index=0,
                dataset_id="MSV000080001",
                run_id="MSV000080001/peak/r1.mzML",
                source_file="r1.mzML",
                scan_number=1,
                ms_level=1,
                rt_sec=10.0,
                representation="profile",
                mzs=[400.0],
                intensities=[100.0],
            ),
            make_test_record(
                spectrum_index=1,
                dataset_id="MSV000080001",
                run_id="MSV000080001/peak/r1.mzML",
                source_file="r1.mzML",
                scan_number=2,
                ms_level=2,
                rt_sec=12.0,
                precursor_spectrum_index=0,
                precursor_mz=400.5,
                precursor_charge=2,
                annotation="PEPTIDE",
            ),
        ],
        src,
        source_file=SourceFileMetadata(
            name="r1.mzML",
            location="file:///r1",
            run_id="MSV000080001/peak/r1.mzML",
            file_format="mzml",
        ),
        run_name="r1",
    )
    mask = np.asarray([0, 1], dtype=np.uint8)

    with pytest.raises(ValueError, match="precursor_index"):
        partition_mzpeak_files(
            [src],
            [mask],
            {0: tmp_path / "strict_train.mzpeak"},
            split_names={0: "train"},
        )

    out_path = tmp_path / "dropped_train.mzpeak"
    stats = partition_mzpeak_files(
        [src],
        [mask],
        {0: out_path},
        split_names={0: "train"},
        allow_dropped_precursor=[True],
    )
    assert stats[0].ms1_count == 0
    assert stats[0].ms2_count == 1
    idx_doc, zf = _verify_archive_container(out_path)
    with zf:
        contents = {
            c["accession"]
            for c in idx_doc["metadata"]["file_description"]["contents"]
        }
        assert "MS:1000579" not in contents
        prec_tbl = pq.read_table(
            io.BytesIO(zf.read("spectra_metadata_precursors.parquet"))
        )
        sel_tbl = pq.read_table(
            io.BytesIO(zf.read("spectra_metadata_selected_ions.parquet"))
        )
        assert prec_tbl["precursor_index"].to_pylist() == [None]
        assert prec_tbl["precursor_id"].to_pylist() == [
            "mzspec:MSV000080001:r1.mzML:scan:1"
        ]
        assert sel_tbl["precursor_index"].to_pylist() == [None]
