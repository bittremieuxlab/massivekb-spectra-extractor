"""Tests for streaming .mzpeak splitting and flanking MS1 retention."""

from __future__ import annotations

import hashlib
import io
import json
import zipfile
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from conftest import make_test_record

import massivekb_extractor
from massivekb_extractor import (
    SplitConfig,
    SplitReport,
    SplitTargets,
    canonicalize_peptide_sequence,
    format_split_report,
    mzpeak_io,
    parse_split_ratios,
    split_mzpeak_files,
)
from massivekb_extractor.mzpeak_io import (
    MzPeakBatchWriter,
    MzPeakFileScan,
    MzPeakSplitWriteStats,
    SourceFileMetadata,
    merge_mzpeak_files,
    partition_mzpeak_files,
    scan_mzpeak_metadata,
    write_mzpeak_file,
)


def _verify_mzpeak_archive(path: Path) -> tuple[dict, zipfile.ZipFile]:
    """Verify ZIP_STORED layout, members, and SHA-512 checksums."""
    zf = zipfile.ZipFile(path, "r")
    names = zf.namelist()
    assert "mzpeak_index.json" in names
    for info in zf.infolist():
        assert info.compress_type == zipfile.ZIP_STORED

    index_data = json.loads(zf.read("mzpeak_index.json").decode("utf-8"))
    listed_names = {entry["name"] for entry in index_data["files"]}
    assert listed_names == set(names) - {"mzpeak_index.json"}
    for entry in index_data["files"]:
        raw = zf.read(entry["name"])
        assert entry["checksum"] == hashlib.sha512(raw).hexdigest()
        assert len(entry["checksum"]) == 128
    return index_data, zf


def _read_dp_params(index_data: dict) -> dict[str, object]:
    """Collect data_processing_method_list parameters by name."""
    params: dict[str, object] = {}
    for dp in index_data["metadata"].get("data_processing_method_list", []):
        for method in dp.get("methods", []):
            for param in method.get("parameters", []):
                name = param.get("name")
                if name is not None and "value" in param:
                    params[name] = param["value"]
    return params


def _verify_signal_footer_and_indices(
    zf: zipfile.ZipFile,
    spec_tbl: pa.Table,
    member_name: str,
    count_col: str,
) -> dict[int, int]:
    """Verify signal Parquet footer counts and spectrum_index links."""
    valid_indices = set(spec_tbl["index"].to_pylist())
    expected_specs = sum(1 for n in spec_tbl[count_col].to_pylist() if n > 0)
    expected_pts = sum(spec_tbl[count_col].to_pylist())
    if member_name not in zf.namelist():
        assert expected_specs == 0
        assert expected_pts == 0
        return {}

    with zf.open(member_name, "r") as fh:
        pf = pq.ParquetFile(fh)
        meta = pf.metadata.metadata
        assert meta[b"spectrum_count"] == str(expected_specs).encode()
        assert meta[b"spectrum_data_point_count"] == (
            str(expected_pts).encode()
        )
        tbl = pf.read()

    pts = tbl["point"].to_pylist()
    assert len(pts) == expected_pts
    counts_by_idx: dict[int, int] = {}
    for pt in pts:
        idx = pt["spectrum_index"]
        assert idx in valid_indices
        counts_by_idx[idx] = counts_by_idx.get(idx, 0) + 1
    for idx, n_pts in zip(
        spec_tbl["index"].to_pylist(),
        spec_tbl[count_col].to_pylist(),
        strict=True,
    ):
        assert counts_by_idx.get(idx, 0) == n_pts
    return counts_by_idx


def _make_sf(name: str, *, published: bool = True) -> SourceFileMetadata:
    """Create a synthetic SourceFileMetadata entry."""
    ds = "MSV000080001" if published else "local"
    return SourceFileMetadata(
        name=name,
        location=f"file:///{ds}",
        run_id=f"{ds}/{name}",
        file_format="mzml",
        sha1="a" * 40,
    )


def _distinct_peptides() -> list[str]:
    """Return 30 mutually distant canonical peptides (len 10)."""
    # Pairwise edit distance is high (>= 7) so each forms a singleton.
    pool = [
        "ACDEFGHKMP",
        "VWYRSTGHAC",
        "DEFGHKMPVW",
        "KMPVWYRSAC",
        "GHACDEFKMP",
        "YRSGHACVWY",
        "FGHKMPVWYD",
        "CDEKMPVWYH",
        "RSTDEFGHKM",
        "MPVWYRSDEF",
        "HDEFKMPVWY",
        "WYRSTACDGH",
        "ACVWYRSDEF",
        "GHMPVWYRST",
        "EFACDEFYRS",
        "KCDGHMPVWY",
        "STGHACDMPR",
        "VYRSDEKMFG",
        "DKMPVWACRS",
        "PACSTVWYEF",
        "MRSTGHVWYK",
        "FGVYRSCDKP",
        "HEFWYACSMV",
        "CMKVWSTDFR",
        "RSGPYKDVWF",
        "WDHKSFMCYP",
        "TFGRYVMKSC",
        "KWHCPDYSMG",
        "YCFMPKRWTD",
        "GMSDVFKPYH",
    ]
    assert len(pool) == 30
    return pool


def test_public_exports_include_splitting_api() -> None:
    expected = {
        "SplitConfig",
        "SplitReport",
        "SplitTargets",
        "canonicalize_peptide_sequence",
        "format_split_report",
        "parse_split_ratios",
        "split_mzpeak_files",
    }
    assert expected.issubset(set(massivekb_extractor.__all__))
    assert SplitConfig is massivekb_extractor.SplitConfig
    assert SplitReport is massivekb_extractor.SplitReport
    assert SplitTargets is massivekb_extractor.SplitTargets
    assert (
        canonicalize_peptide_sequence
        is massivekb_extractor.canonicalize_peptide_sequence
    )
    assert format_split_report is massivekb_extractor.format_split_report
    assert parse_split_ratios is massivekb_extractor.parse_split_ratios
    assert split_mzpeak_files is massivekb_extractor.split_mzpeak_files


def test_split_mzpeak_ms2_only_strict_disjointness_and_integrity(
    tmp_path: Path,
) -> None:
    base_peps = _distinct_peptides()
    # Add PTM, charge, I/L, N/D, Q/E, 1-edit homolog, 6-mer substring,
    # and 2 unannotated MS2 spectra.
    run1_anns: list[tuple[str | None, int]] = [
        (pep, 2) for pep in base_peps[:15]
    ] + [
        ("M[Oxidation]ACDEFGHKMP", 3),  # PTM + charge variant (base[0])
        ("M+15.995ACDEFGHKMP", 2),  # legacy delta variant of base[0]
        ("VWYRSFGHAC", 2),  # 1-edit homolog of base[1] (T->F)
        ("ACDEFG", 2),  # 6-mer nested substring of base[0]
        (None, 2),
    ]
    run2_anns: list[tuple[str | None, int]] = [
        (pep, 2) for pep in base_peps[15:]
    ] + [
        ("ACDEFGHKMP/3", 3),  # charge tag variant of base[0]
        ("INDQACDEFG", 2),  # I->L, N->D, Q->E => LDDEACDEFG
        ("LBDEACDEFG", 3),  # B->D => LDDEACDEFG
    ]
    run3_anns: list[tuple[str | None, int]] = [
        ("QZACDEFGHK", 2),  # -> EEACDEFGHK
        ("EEACDEFGHK", 3),  # -> EEACDEFGHK
        ("  ", 2),  # whitespace-only -> unannotated
    ]

    in_a = tmp_path / "batch_01.mzpeak"
    in_b = tmp_path / "batch_02.mzpeak"
    in_empty = tmp_path / "batch_00_empty.mzpeak"

    with MzPeakBatchWriter(in_empty, run_name="empty", task_id="t0") as w:
        _ = w

    with MzPeakBatchWriter(in_a, run_name="batch_01", task_id="t1") as w:
        recs_r1 = [
            make_test_record(
                spectrum_index=i,
                dataset_id="MSV000080001",
                run_id="MSV000080001/run1.mzML",
                source_file="run1.mzML",
                scan_number=i + 1,
                ms_level=2,
                rt_sec=10.0 + i,
                precursor_spectrum_index=None,
                precursor_mz=500.0 + i,
                precursor_charge=chg,
                annotation=ann,
                mzs=[120.1 + i, 240.2 + i, 360.3 + i],
                intensities=[100.0, 200.0, 300.0],
            )
            for i, (ann, chg) in enumerate(run1_anns)
        ]
        w.add_run(recs_r1, source_file=_make_sf("run1.mzML"))

        recs_r2 = [
            make_test_record(
                spectrum_index=i,
                dataset_id="MSV000080001",
                run_id="MSV000080001/run2.mzML",
                source_file="run2.mzML",
                scan_number=100 + i,
                ms_level=2,
                rt_sec=50.0 + i,
                precursor_spectrum_index=None,
                precursor_mz=600.0 + i,
                precursor_charge=chg,
                annotation=ann,
                mzs=[150.1 + i, 250.2 + i],
                intensities=[400.0, 800.0],
            )
            for i, (ann, chg) in enumerate(run2_anns)
        ]
        w.add_run(recs_r2, source_file=_make_sf("run2.mzML"))

    write_mzpeak_file(
        [
            make_test_record(
                spectrum_index=i,
                dataset_id="MSV000080001",
                run_id="MSV000080001/run3.mzML",
                source_file="run3.mzML",
                scan_number=200 + i,
                ms_level=2,
                rt_sec=90.0 + i,
                precursor_spectrum_index=None,
                precursor_mz=700.0 + i,
                precursor_charge=chg,
                annotation=ann,
            )
            for i, (ann, chg) in enumerate(run3_anns)
        ],
        in_b,
        source_file=_make_sf("run3.mzML"),
        run_name="batch_02",
        task_id="t1",
    )

    total_expected = len(run1_anns) + len(run2_anns) + len(run3_anns)

    out_dir_1 = tmp_path / "out_1"
    report_path = out_dir_1 / "split_report.txt"
    stats_path = out_dir_1 / "split_stats.json"
    report_1 = split_mzpeak_files(
        [in_empty, in_a, in_b],
        out_dir_1,
        "demo",
        task_id="t1",
        report_path=report_path,
        stats_path=stats_path,
    )

    assert report_path.is_file()
    assert stats_path.is_file()
    stats_doc = json.loads(stats_path.read_text(encoding="utf-8"))
    assert stats_doc == report_1.to_dict()
    report_txt = report_path.read_text(encoding="utf-8")
    assert "Train PSMs:" in report_txt
    assert "Validation PSMs:" in report_txt
    assert "Test PSMs:" in report_txt
    assert "Cross-split edit edges:" in report_txt
    assert report_1.total_ms2_psms == total_expected
    assert report_1.unannotated_ms2_psms == 2
    assert report_1.canonical_peptide_overlap == 0
    assert report_1.input_ms1_spectra == 0

    # No scratch directories or .part files left behind.
    assert sorted(p.name for p in out_dir_1.iterdir()) == [
        "demo_test.mzpeak",
        "demo_train.mzpeak",
        "demo_val.mzpeak",
        "split_report.txt",
        "split_stats.json",
    ]

    canon_by_split: dict[str, set[str]] = {}
    uids_by_split_1: dict[str, list[str]] = {}
    total_ms2_read = 0
    for split_name in ("train", "val", "test"):
        archive = out_dir_1 / f"demo_{split_name}.mzpeak"
        index_data, zf = _verify_mzpeak_archive(archive)
        with zf:
            meta = index_data["metadata"]
            contents = {
                c["accession"] for c in meta["file_description"]["contents"]
            }
            assert contents == {"MS:1000580"}
            dp = _read_dp_params(index_data)
            assert dp["split_name"] == split_name
            assert dp["split_seed"] == 42
            assert dp["split_max_edit_distance"] == 0.20
            assert dp["split_link_substrings"] is True
            assert dp["split_min_substring_length"] == 6
            assert dp["split_max_cluster_fraction"] == 0.005

            sfs = meta["file_description"]["source_files"]
            sf_ids = {sf["id"] for sf in sfs}
            assert len(sf_ids) == len(sfs)
            assert sorted(sf_ids) == [
                f"sf_{i:06d}" for i in range(1, len(sfs) + 1)
            ]

            spec_tbl = pq.read_table(
                io.BytesIO(zf.read("spectra_metadata.parquet"))
            )
            n_spec = spec_tbl.num_rows
            total_ms2_read += n_spec
            assert n_spec == report_1.splits[split_name].actual_psms
            assert spec_tbl["index"].to_pylist() == list(range(n_spec))
            referenced_sfs = set(spec_tbl["opt_source_file_id"].to_pylist())
            # Source files must be strictly pruned to referenced IDs.
            assert referenced_sfs == sf_ids

            scan_tbl = pq.read_table(
                io.BytesIO(zf.read("spectra_metadata_scans.parquet"))
            )
            assert scan_tbl["scan_index"].to_pylist() == list(
                range(scan_tbl.num_rows)
            )
            assert scan_tbl["source_index"].to_pylist() == list(range(n_spec))

            sel_tbl = pq.read_table(
                io.BytesIO(zf.read("spectra_metadata_selected_ions.parquet"))
            )
            assert sel_tbl["selected_ion_index"].to_pylist() == list(
                range(sel_tbl.num_rows)
            )

            _verify_signal_footer_and_indices(
                zf, spec_tbl, "spectra_peaks.parquet", "number_of_peaks"
            )
            assert "spectra_data.parquet" not in zf.namelist()

            canon_set = {
                canonicalize_peptide_sequence(a)
                for a in spec_tbl["opt_annotation"].to_pylist()
            }
            canon_set.discard("")
            canon_by_split[split_name] = canon_set
            uids_by_split_1[split_name] = sorted(spec_tbl["id"].to_pylist())

    assert total_ms2_read == total_expected
    # Strict zero canonical overlap across all split pairs.
    assert canon_by_split["train"].isdisjoint(canon_by_split["val"])
    assert canon_by_split["train"].isdisjoint(canon_by_split["test"])
    assert canon_by_split["val"].isdisjoint(canon_by_split["test"])

    # Order-invariant determinism when input_paths order is reversed.
    out_dir_2 = tmp_path / "out_2"
    report_2 = split_mzpeak_files(
        [in_b, in_a, in_empty],
        out_dir_2,
        "demo",
        task_id="t1",
    )
    assert report_2.to_dict()["leakage"] == report_1.to_dict()["leakage"]
    assert report_2.to_dict()["graph"] == report_1.to_dict()["graph"]
    for split_name in ("train", "val", "test"):
        with zipfile.ZipFile(out_dir_2 / f"demo_{split_name}.mzpeak") as zf:
            tbl = pq.read_table(
                io.BytesIO(zf.read("spectra_metadata.parquet"))
            )
            assert sorted(tbl["id"].to_pylist()) == uids_by_split_1[split_name]
        assert (
            report_2.splits[split_name].actual_psms
            == report_1.splits[split_name].actual_psms
        )


def test_split_mzpeak_flanking_ms1_profile_and_unpublished_usi(
    tmp_path: Path,
) -> None:
    peps = _distinct_peptides()
    # Run 1 (published): 7 profile MS1s (RT=0,20,40,60,80,100,500s) and
    # 10 centroid MS2s placed between them so adjacent MS2s share
    # flanking MS1s across splits. MS1 at RT=500s is out-of-window.
    r1_records = []
    idx = 0
    ms1_rt_secs = [0.0, 20.0, 40.0, 60.0, 80.0, 100.0, 500.0]
    ms1_indices: list[int] = []
    for k, rt_s in enumerate(ms1_rt_secs):
        ms1_indices.append(idx)
        r1_records.append(
            make_test_record(
                spectrum_index=idx,
                dataset_id="MSV000080001",
                run_id="MSV000080001/prof1.mzML",
                source_file="prof1.mzML",
                scan_number=1000 + k,
                ms_level=1,
                rt_sec=rt_s,
                representation="profile",
                mzs=[400.0 + k, 401.0 + k, 402.0 + k],
                intensities=[100.0, 500.0, 120.0],
            )
        )
        idx += 1
        if k < 5:
            # Two MS2s between MS1 k and MS1 k+1.
            for j in range(2):
                pep = peps[k * 2 + j]
                r1_records.append(
                    make_test_record(
                        spectrum_index=idx,
                        dataset_id="MSV000080001",
                        run_id="MSV000080001/prof1.mzML",
                        source_file="prof1.mzML",
                        scan_number=2000 + k * 2 + j,
                        ms_level=2,
                        rt_sec=rt_s + 5.0 + j * 5.0,
                        representation="centroid",
                        precursor_spectrum_index=ms1_indices[k],
                        precursor_mz=500.0 + k * 2 + j,
                        precursor_charge=2,
                        annotation=pep,
                        mzs=[150.0, 300.0],
                        intensities=[800.0, 1200.0],
                    )
                )
                idx += 1

    # Run 2 (unpublished): profile MS1 + linked MS2 + orphan MS2.
    r2_records = [
        make_test_record(
            spectrum_index=0,
            dataset_id=None,
            run_id="local/unpub.mzML",
            source_file="unpub.mzML",
            scan_number=1,
            ms_level=1,
            rt_sec=30.0,
            representation="profile",
            mzs=[450.0, 451.0],
            intensities=[200.0, 600.0],
        ),
        make_test_record(
            spectrum_index=1,
            dataset_id=None,
            run_id="local/unpub.mzML",
            source_file="unpub.mzML",
            scan_number=2,
            ms_level=2,
            rt_sec=35.0,
            representation="centroid",
            precursor_spectrum_index=0,
            precursor_mz=450.5,
            precursor_charge=2,
            annotation=peps[10],
            mzs=[200.0, 350.0],
            intensities=[900.0, 500.0],
        ),
        make_test_record(
            spectrum_index=2,
            dataset_id=None,
            run_id="local/unpub.mzML",
            source_file="unpub.mzML",
            scan_number=3,
            ms_level=2,
            rt_sec=40.0,
            representation="centroid",
            precursor_spectrum_index=None,
            precursor_mz=550.5,
            precursor_charge=3,
            annotation=peps[11],
            mzs=[210.0, 360.0],
            intensities=[700.0, 400.0],
        ),
    ]

    p_r1 = tmp_path / "r1.mzpeak"
    p_r2 = tmp_path / "r2.mzpeak"
    write_mzpeak_file(
        r1_records, p_r1, source_file=_make_sf("prof1.mzML"), run_name="r1"
    )
    write_mzpeak_file(
        r2_records,
        p_r2,
        source_file=_make_sf("unpub.mzML", published=False),
        run_name="r2",
    )

    merged = tmp_path / "merged_flank.mzpeak"
    merge_mzpeak_files(
        [p_r1, p_r2],
        merged,
        task_id="flank",
        ms1_flanking_scans=1,
        ms1_rt_window_sec=30.0,
    )

    scan_info = scan_mzpeak_metadata(merged)
    assert isinstance(scan_info, MzPeakFileScan)
    assert scan_info.has_ms1 is True
    assert scan_info.has_ms2 is True
    assert scan_info.ms1_flanking_scans == (1, 1)
    assert scan_info.ms1_rt_window_sec == (30.0, 30.0)
    assert scan_info.num_spectra == len(r1_records) + len(r2_records)
    assert scan_info.source_file_codes.dtype == np.int32
    assert len(scan_info.source_file_vocab) == 2
    assert scan_info.precursor_pos is not None
    assert scan_info.precursor_pos.dtype == np.int64
    assert scan_info.precursor_src_indices.size == 0
    assert scan_info.precursor_target_indices.size == 0
    assert len(scan_info.source_file_ids) == scan_info.num_spectra
    assert len(scan_info.precursor_map) == 11

    # MS2-only scan skips opt_source_file_id, time, and precursors.
    scan_ms2 = scan_mzpeak_metadata(
        _write_ms2_only_probe(tmp_path / "ms2_probe.mzpeak", peps[:2])
    )
    assert scan_ms2.has_ms1 is False
    assert scan_ms2.has_ms2 is True
    assert scan_ms2.source_file_codes.size == 0
    assert scan_ms2.source_file_vocab == ()
    assert scan_ms2.times.size == 0
    assert scan_ms2.precursor_pos is None
    assert scan_ms2.precursor_src_indices.size == 0
    assert scan_ms2.precursor_target_indices.size == 0
    assert scan_ms2.source_file_ids == []
    assert scan_ms2.precursor_map == {}

    # Choose balanced 4/4/4 split so val and test get multiple MS2s and
    # share flanking MS1 scans with train.
    cfg = SplitConfig.from_args(val_size=4, test_size=4, seed=7)
    out_auto = tmp_path / "out_auto"
    report = split_mzpeak_files(
        [merged], out_auto, "flank", config=cfg, task_id="flank"
    )
    assert report.input_ms1_spectra == 8
    assert report.total_ms2_psms == 12

    ms1_seen_in_splits: dict[tuple[str, int], int] = {}
    orphan_verified = False
    unpub_usi_verified = False
    for split_name in ("train", "val", "test"):
        archive = out_auto / f"flank_{split_name}.mzpeak"
        index_data, zf = _verify_mzpeak_archive(archive)
        with zf:
            dp = _read_dp_params(index_data)
            assert dp["ms1_flanking_scans"] == 1
            assert dp["ms1_rt_window_sec"] == 30.0

            sfs = index_data["metadata"]["file_description"]["source_files"]
            sf_ids = {sf["id"] for sf in sfs}
            sf_name_by_id = {sf["id"]: sf["name"] for sf in sfs}

            spec_tbl = pq.read_table(
                io.BytesIO(zf.read("spectra_metadata.parquet"))
            )
            idx_list = spec_tbl["index"].to_pylist()
            assert idx_list == list(range(spec_tbl.num_rows))
            levels = spec_tbl["ms_level"].to_pylist()
            ids = spec_tbl["id"].to_pylist()
            scans_num = spec_tbl["opt_scan_number"].to_pylist()
            runs = spec_tbl["opt_run_id"].to_pylist()
            row_sf_ids = spec_tbl["opt_source_file_id"].to_pylist()
            row_by_idx = {
                idx_v: (lv, uid, sn, rn, sfid)
                for idx_v, lv, uid, sn, rn, sfid in zip(
                    idx_list,
                    levels,
                    ids,
                    scans_num,
                    runs,
                    row_sf_ids,
                    strict=True,
                )
            }

            # MS1 at RT=500s (scan 1006) is outside +-30s of every MS2.
            assert 1006 not in {
                sn for lv, sn in zip(levels, scans_num, strict=True) if lv == 1
            }

            for lv, rn, sn in zip(levels, runs, scans_num, strict=True):
                if lv == 1:
                    key = (rn, sn)
                    ms1_seen_in_splits[key] = (
                        ms1_seen_in_splits.get(key, 0) + 1
                    )

            # Verify precursor_index & precursor_id integrity.
            prec_tbl = pq.read_table(
                io.BytesIO(zf.read("spectra_metadata_precursors.parquet"))
            )
            sel_tbl = pq.read_table(
                io.BytesIO(zf.read("spectra_metadata_selected_ions.parquet"))
            )
            for s_i, p_i, p_id in zip(
                prec_tbl["source_index"].to_pylist(),
                prec_tbl["precursor_index"].to_pylist(),
                prec_tbl["precursor_id"].to_pylist(),
                strict=True,
            ):
                assert row_by_idx[s_i][0] == 2
                if p_i is None:
                    if row_by_idx[s_i][2] == 3:
                        orphan_verified = True
                else:
                    assert p_i in row_by_idx
                    assert row_by_idx[p_i][0] == 1
                    assert p_id == row_by_idx[p_i][1]
                if p_id is not None and p_id.startswith("mzspec:USI000000:"):
                    parts = p_id.split(":", 3)
                    assert parts[2] in sf_ids
                    assert sf_name_by_id[parts[2]] == "unpub.mzML"
                    unpub_usi_verified = True

            for s_i, p_i in zip(
                sel_tbl["source_index"].to_pylist(),
                sel_tbl["precursor_index"].to_pylist(),
                strict=True,
            ):
                assert s_i in row_by_idx
                if p_i is not None:
                    assert p_i in row_by_idx
                    assert row_by_idx[p_i][0] == 1

            scan_tbl = pq.read_table(
                io.BytesIO(zf.read("spectra_metadata_scans.parquet"))
            )
            for ref, sfid in zip(
                scan_tbl["spectrum_reference"].to_pylist(),
                scan_tbl["opt_source_file_id"].to_pylist(),
                strict=True,
            ):
                assert sfid in sf_ids
                if ref is not None and ref.startswith("mzspec:USI000000:"):
                    parts = ref.split(":", 3)
                    assert parts[2] == sfid
                    assert sf_name_by_id[sfid] == "unpub.mzML"

            _verify_signal_footer_and_indices(
                zf, spec_tbl, "spectra_data.parquet", "number_of_data_points"
            )
            _verify_signal_footer_and_indices(
                zf, spec_tbl, "spectra_peaks.parquet", "number_of_peaks"
            )

    assert orphan_verified is True
    assert unpub_usi_verified is True
    # Shared parent/flanking MS1 scan(s) copied into multiple splits.
    assert any(cnt >= 2 for cnt in ms1_seen_in_splits.values())

    # Explicit override ms1_flanking_scans="1,0" keeps only parent MS1s.
    out_parent_only = tmp_path / "out_parent_only"
    rep_parent = split_mzpeak_files(
        [merged],
        out_parent_only,
        "parent",
        config=cfg,
        ms1_flanking_scans="1,0",
    )
    assert sum(
        m.ms1_spectra_written for m in rep_parent.splits.values()
    ) <= sum(m.ms1_spectra_written for m in report.splits.values())
    for split_name in ("train", "val", "test"):
        with zipfile.ZipFile(
            out_parent_only / f"parent_{split_name}.mzpeak"
        ) as zf:
            idx_doc = json.loads(zf.read("mzpeak_index.json"))
            assert _read_dp_params(idx_doc)["ms1_flanking_scans"] == "1,0"
            spec_tbl = pq.read_table(
                io.BytesIO(zf.read("spectra_metadata.parquet"))
            )
            prec_tbl = pq.read_table(
                io.BytesIO(zf.read("spectra_metadata_precursors.parquet"))
            )
            row_meta = {
                i: (lv, rn, sn)
                for i, lv, rn, sn in zip(
                    spec_tbl["index"].to_pylist(),
                    spec_tbl["ms_level"].to_pylist(),
                    spec_tbl["opt_run_id"].to_pylist(),
                    spec_tbl["opt_scan_number"].to_pylist(),
                    strict=True,
                )
            }
            ms1_idxs = {i for i, (lv, _, _) in row_meta.items() if lv == 1}
            parent_idxs = {
                p
                for p in prec_tbl["precursor_index"].to_pylist()
                if p is not None
            }
            assert parent_idxs <= ms1_idxs
            has_orphan = any(
                p is None for p in prec_tbl["precursor_index"].to_pylist()
            )
            extra_ms1 = {
                (row_meta[i][1], row_meta[i][2])
                for i in (ms1_idxs - parent_idxs)
            }
            if has_orphan:
                assert extra_ms1 <= {("local/unpub.mzML", 1)}
            else:
                assert extra_ms1 == set()
            assert all(row_meta[i][2] not in (1005, 1006) for i in ms1_idxs)

    # Explicit overrides 0, "0,0", or RT "0,0" strip ALL MS1 spectra.
    no_ms1_cases: tuple[tuple[str, int | str | None, str | None], ...] = (
        ("zero_int", 0, None),
        ("zero_pair", "0,0", None),
        ("zero_rt", None, "0,0"),
    )
    for tag, flank_ov, rt_ov in no_ms1_cases:
        out_no_ms1 = tmp_path / f"out_no_ms1_{tag}"
        rep_no_ms1 = split_mzpeak_files(
            [merged],
            out_no_ms1,
            f"noms1_{tag}",
            config=cfg,
            ms1_flanking_scans=flank_ov,
            ms1_rt_window_sec=rt_ov,
        )
        assert all(
            m.ms1_spectra_written == 0 for m in rep_no_ms1.splits.values()
        )
        for split_name in ("train", "val", "test"):
            idx_doc, zf = _verify_mzpeak_archive(
                out_no_ms1 / f"noms1_{tag}_{split_name}.mzpeak"
            )
            with zf:
                assert _read_dp_params(idx_doc)["ms1_flanking_scans"] == 0
                assert "ms1_rt_window_sec" not in _read_dp_params(idx_doc)
                spec_tbl = pq.read_table(
                    io.BytesIO(zf.read("spectra_metadata.parquet"))
                )
                prec_tbl = pq.read_table(
                    io.BytesIO(zf.read("spectra_metadata_precursors.parquet"))
                )
                assert all(lv >= 2 for lv in spec_tbl["ms_level"].to_pylist())
                assert all(
                    p is None for p in prec_tbl["precursor_index"].to_pylist()
                )

    # Fallback mode: archive without recorded MS1 window metadata keeps
    # all MS1s for any run contributing >= 1 MS2 to that split
    # (including the RT=500s scan 1006 in prof1.mzML).
    out_fallback = tmp_path / "out_fallback"
    split_mzpeak_files([p_r1, p_r2], out_fallback, "fb", config=cfg)
    for split_name in ("train", "val", "test"):
        with zipfile.ZipFile(out_fallback / f"fb_{split_name}.mzpeak") as zf:
            spec_tbl = pq.read_table(
                io.BytesIO(zf.read("spectra_metadata.parquet"))
            )
            runs = spec_tbl["opt_run_id"].to_pylist()
            levels = spec_tbl["ms_level"].to_pylist()
            scans_num = spec_tbl["opt_scan_number"].to_pylist()
            r1_ms1s = {
                sn
                for rn, lv, sn in zip(runs, levels, scans_num, strict=True)
                if rn == "MSV000080001/prof1.mzML" and lv == 1
            }
            r1_ms2s = [
                sn
                for rn, lv, sn in zip(runs, levels, scans_num, strict=True)
                if rn == "MSV000080001/prof1.mzML" and lv == 2
            ]
            if r1_ms2s:
                assert r1_ms1s == set(range(1000, 1007))
            else:
                assert r1_ms1s == set()


def test_split_mzpeak_two_way_and_zero_annotated_error(
    tmp_path: Path,
) -> None:
    peps = _distinct_peptides()[:12]
    src = tmp_path / "twelve.mzpeak"
    write_mzpeak_file(
        [
            make_test_record(
                spectrum_index=i,
                dataset_id="MSV000080001",
                run_id="MSV000080001/r1.mzML",
                source_file="r1.mzML",
                scan_number=i + 1,
                ms_level=2,
                rt_sec=10.0 + i,
                precursor_mz=500.0 + i,
                precursor_charge=2,
                annotation=pep,
            )
            for i, pep in enumerate(peps)
        ],
        src,
        source_file=_make_sf("r1.mzML"),
        run_name="r1",
    )

    # 2-way split: val_size=4, test_size=0 omits _test.mzpeak.
    out_2way = tmp_path / "out_2way"
    rep_2way = split_mzpeak_files(
        [src],
        out_2way,
        "two",
        config=SplitConfig.from_args(val_size=4, test_size=0),
        report_path=out_2way / "split_report.txt",
    )
    assert (out_2way / "two_train.mzpeak").is_file()
    assert (out_2way / "two_val.mzpeak").is_file()
    assert not (out_2way / "two_test.mzpeak").exists()
    assert rep_2way.splits["train"].actual_psms == 8
    assert rep_2way.splits["val"].actual_psms == 4
    assert rep_2way.splits["test"].actual_psms == 0
    assert rep_2way.splits["test"].output_file is None
    assert "skipped (target=0)" in (out_2way / "split_report.txt").read_text(
        encoding="utf-8"
    )

    # Zero annotated MS2 archive raises ValueError.
    unann = tmp_path / "unann.mzpeak"
    write_mzpeak_file(
        [
            make_test_record(
                spectrum_index=0,
                dataset_id="MSV000080001",
                run_id="MSV000080001/u.mzML",
                source_file="u.mzML",
                scan_number=1,
                ms_level=2,
                rt_sec=10.0,
                precursor_mz=500.0,
                precursor_charge=2,
                annotation=None,
            )
        ],
        unann,
        source_file=_make_sf("u.mzML"),
        run_name="u",
    )
    with pytest.raises(ValueError, match="zero annotated"):
        split_mzpeak_files([unann], tmp_path / "out_unann", "u")

    # Tiny indivisible 2-peptide set: targets=(10, 5, 5) forces test=0
    # despite non-zero target -> valid empty _test.mzpeak + warning.
    tiny = tmp_path / "tiny.mzpeak"
    tiny_recs = [
        make_test_record(
            spectrum_index=i,
            dataset_id="MSV000080001",
            run_id="MSV000080001/tiny.mzML",
            source_file="tiny.mzML",
            scan_number=i + 1,
            ms_level=2,
            rt_sec=10.0 + i,
            precursor_mz=500.0,
            precursor_charge=2,
            annotation=peps[0] if i < 10 else peps[1],
        )
        for i in range(20)
    ]
    write_mzpeak_file(
        tiny_recs, tiny, source_file=_make_sf("tiny.mzML"), run_name="tiny"
    )
    out_tiny = tmp_path / "out_tiny"
    rep_tiny = split_mzpeak_files(
        [tiny],
        out_tiny,
        "tiny",
        config=SplitConfig.from_args(val_size=5, test_size=5),
        report_path=out_tiny / "split_report.txt",
    )
    assert rep_tiny.splits["test"].actual_psms == 0
    assert rep_tiny.splits["test"].source_files_count == 0
    assert rep_tiny.warnings
    assert "empty .mzpeak" in (out_tiny / "split_report.txt").read_text(
        encoding="utf-8"
    )
    empty_idx, zf = _verify_mzpeak_archive(out_tiny / "tiny_test.mzpeak")
    with zf:
        spec_tbl = pq.read_table(
            io.BytesIO(zf.read("spectra_metadata.parquet"))
        )
        assert spec_tbl.num_rows == 0
        sfs = empty_idx["metadata"]["file_description"]["source_files"]
        assert len(sfs) == 1
        assert sfs[0]["id"] == "sf_000000"


def test_partition_mzpeak_sparse_indices_and_cleanup_on_error(
    tmp_path: Path,
) -> None:
    # Build an archive with sparse, non-0-based local index values.
    src = tmp_path / "sparse.mzpeak"
    records = [
        make_test_record(
            spectrum_index=10,
            dataset_id="MSV000080001",
            run_id="MSV000080001/sp.mzML",
            source_file="sp.mzML",
            scan_number=10,
            ms_level=1,
            rt_sec=10.0,
            representation="profile",
            mzs=[400.0, 401.0],
            intensities=[100.0, 200.0],
        ),
        make_test_record(
            spectrum_index=25,
            dataset_id="MSV000080001",
            run_id="MSV000080001/sp.mzML",
            source_file="sp.mzML",
            scan_number=25,
            ms_level=2,
            rt_sec=12.0,
            representation="centroid",
            precursor_spectrum_index=10,
            precursor_mz=400.5,
            precursor_charge=2,
            annotation="ACDEFGHKMP",
        ),
        make_test_record(
            spectrum_index=40,
            dataset_id="MSV000080001",
            run_id="MSV000080001/sp.mzML",
            source_file="sp.mzML",
            scan_number=40,
            ms_level=2,
            rt_sec=14.0,
            representation="centroid",
            precursor_spectrum_index=None,
            precursor_mz=500.5,
            precursor_charge=3,
            annotation="VWYRSTGHAC",
        ),
    ]
    write_mzpeak_file(
        records, src, source_file=_make_sf("sp.mzML"), run_name="sparse"
    )

    stage_dir = tmp_path / "stage"
    out_train = tmp_path / "out" / "sp_train.mzpeak"
    out_val = tmp_path / "out" / "sp_val.mzpeak"
    masks = [np.array([0b01, 0b01, 0b10], dtype=np.uint8)]
    stats = partition_mzpeak_files(
        [src],
        masks,
        {0: out_train, 1: out_val},
        split_names={0: "train", 1: "val"},
        task_id="sp",
        run_id_prefix="sp",
        temp_dir=stage_dir,
    )
    assert isinstance(stats[0], MzPeakSplitWriteStats)
    assert stats[0].ms1_count == 1
    assert stats[0].ms2_count == 1
    assert stats[1].ms1_count == 0
    assert stats[1].ms2_count == 1
    assert list(stage_dir.iterdir()) == []

    _, zf_t = _verify_mzpeak_archive(out_train)
    with zf_t:
        st = pq.read_table(io.BytesIO(zf_t.read("spectra_metadata.parquet")))
        assert st["index"].to_pylist() == [0, 1]
        pt = pq.read_table(
            io.BytesIO(zf_t.read("spectra_metadata_precursors.parquet"))
        )
        assert pt["source_index"].to_pylist() == [1]
        assert pt["precursor_index"].to_pylist() == [0]

    _, zf_v = _verify_mzpeak_archive(out_val)
    with zf_v:
        st = pq.read_table(io.BytesIO(zf_v.read("spectra_metadata.parquet")))
        assert st["index"].to_pylist() == [0]
        pt = pq.read_table(
            io.BytesIO(zf_v.read("spectra_metadata_precursors.parquet"))
        )
        assert pt["source_index"].to_pylist() == [0]
        assert pt["precursor_index"].to_pylist() == [None]

    # Dropping a referenced precursor_index MS1 raises and cleans up.
    bad_masks = [np.array([0b00, 0b01, 0b10], dtype=np.uint8)]
    out_bad = tmp_path / "bad"
    with pytest.raises(ValueError, match="precursor_index"):
        partition_mzpeak_files(
            [src],
            bad_masks,
            {0: out_bad / "t.mzpeak", 1: out_bad / "v.mzpeak"},
            split_names={0: "train", 1: "val"},
            temp_dir=stage_dir,
        )
    assert list(stage_dir.iterdir()) == []
    assert not (out_bad / "t.mzpeak").exists()
    assert not (out_bad / "v.mzpeak").exists()


def _write_ms2_only_probe(path: Path, peps: list[str]) -> Path:
    """Write a minimal MS2-only .mzpeak archive for scan tests."""
    recs = [
        make_test_record(
            spectrum_index=i,
            dataset_id="MSV000080001",
            run_id="MSV000080001/probe.mzML",
            source_file="probe.mzML",
            scan_number=i + 1,
            ms_level=2,
            rt_sec=10.0 + i,
            precursor_mz=500.0 + i,
            precursor_charge=2,
            annotation=pep,
        )
        for i, pep in enumerate(peps)
    ]
    write_mzpeak_file(
        recs, path, source_file=_make_sf("probe.mzML"), run_name="probe"
    )
    return path


def test_split_mzpeak_mixed_window_and_fallback_provenance(
    tmp_path: Path,
) -> None:
    peps = _distinct_peptides()
    # File 1: recorded ms1_flanking_scans=1, ms1_rt_window_sec=30.0,
    # with an out-of-window MS1 at RT=500s (scan 1006).
    f1_raw = tmp_path / "f1_raw.mzpeak"
    f1_recs = [
        make_test_record(
            spectrum_index=0,
            dataset_id="MSV000080001",
            run_id="MSV000080001/win.mzML",
            source_file="win.mzML",
            scan_number=1001,
            ms_level=1,
            rt_sec=10.0,
            representation="profile",
            mzs=[400.0],
            intensities=[100.0],
        ),
        make_test_record(
            spectrum_index=1,
            dataset_id="MSV000080001",
            run_id="MSV000080001/win.mzML",
            source_file="win.mzML",
            scan_number=1002,
            ms_level=2,
            rt_sec=12.0,
            precursor_spectrum_index=0,
            precursor_mz=400.5,
            precursor_charge=2,
            annotation=peps[0],
        ),
        make_test_record(
            spectrum_index=2,
            dataset_id="MSV000080001",
            run_id="MSV000080001/win.mzML",
            source_file="win.mzML",
            scan_number=1003,
            ms_level=2,
            rt_sec=14.0,
            precursor_spectrum_index=0,
            precursor_mz=401.5,
            precursor_charge=2,
            annotation=peps[1],
        ),
        make_test_record(
            spectrum_index=3,
            dataset_id="MSV000080001",
            run_id="MSV000080001/win.mzML",
            source_file="win.mzML",
            scan_number=1006,
            ms_level=1,
            rt_sec=500.0,
            representation="profile",
            mzs=[410.0],
            intensities=[100.0],
        ),
    ]
    write_mzpeak_file(
        f1_recs, f1_raw, source_file=_make_sf("win.mzML"), run_name="win"
    )
    f1_windowed = tmp_path / "f1_windowed.mzpeak"
    merge_mzpeak_files(
        [f1_raw],
        f1_windowed,
        task_id="win",
        ms1_flanking_scans=1,
        ms1_rt_window_sec=30.0,
    )

    # File 2: MS1-bearing archive WITHOUT recorded window metadata,
    # also containing a distant MS1 at RT=500s (scan 2006).
    f2_fallback = tmp_path / "f2_fallback.mzpeak"
    f2_recs = [
        make_test_record(
            spectrum_index=0,
            dataset_id="MSV000080001",
            run_id="MSV000080001/fb.mzML",
            source_file="fb.mzML",
            scan_number=2001,
            ms_level=1,
            rt_sec=20.0,
            representation="profile",
            mzs=[420.0],
            intensities=[100.0],
        ),
        make_test_record(
            spectrum_index=1,
            dataset_id="MSV000080001",
            run_id="MSV000080001/fb.mzML",
            source_file="fb.mzML",
            scan_number=2002,
            ms_level=2,
            rt_sec=22.0,
            precursor_spectrum_index=0,
            precursor_mz=420.5,
            precursor_charge=2,
            annotation=peps[2],
        ),
        make_test_record(
            spectrum_index=2,
            dataset_id="MSV000080001",
            run_id="MSV000080001/fb.mzML",
            source_file="fb.mzML",
            scan_number=2003,
            ms_level=2,
            rt_sec=24.0,
            precursor_spectrum_index=0,
            precursor_mz=421.5,
            precursor_charge=2,
            annotation=peps[3],
        ),
        make_test_record(
            spectrum_index=3,
            dataset_id="MSV000080001",
            run_id="MSV000080001/fb.mzML",
            source_file="fb.mzML",
            scan_number=2006,
            ms_level=1,
            rt_sec=500.0,
            representation="profile",
            mzs=[430.0],
            intensities=[100.0],
        ),
    ]
    write_mzpeak_file(
        f2_recs, f2_fallback, source_file=_make_sf("fb.mzML"), run_name="fb"
    )

    out_mix = tmp_path / "out_mix"
    cfg = SplitConfig.from_args(val_size=1, test_size=0, seed=3)
    split_mzpeak_files([f1_windowed, f2_fallback], out_mix, "mix", config=cfg)
    for split_name in ("train", "val"):
        index_data, zf = _verify_mzpeak_archive(
            out_mix / f"mix_{split_name}.mzpeak"
        )
        with zf:
            dp = _read_dp_params(index_data)
            assert "ms1_flanking_scans" not in dp
            assert "ms1_rt_window_sec" not in dp
            spec_tbl = pq.read_table(
                io.BytesIO(zf.read("spectra_metadata.parquet"))
            )
            runs = spec_tbl["opt_run_id"].to_pylist()
            levels = spec_tbl["ms_level"].to_pylist()
            scans = spec_tbl["opt_scan_number"].to_pylist()
            win_ms1 = {
                sn
                for rn, lv, sn in zip(runs, levels, scans, strict=True)
                if rn == "MSV000080001/win.mzML" and lv == 1
            }
            fb_ms1 = {
                sn
                for rn, lv, sn in zip(runs, levels, scans, strict=True)
                if rn == "MSV000080001/fb.mzML" and lv == 1
            }
            fb_ms2 = [
                sn
                for rn, lv, sn in zip(runs, levels, scans, strict=True)
                if rn == "MSV000080001/fb.mzML" and lv == 2
            ]
            assert 1006 not in win_ms1
            if fb_ms2:
                assert fb_ms1 == {2001, 2006}
            else:
                assert fb_ms1 == set()


def test_partition_non_identity_usi_remap_and_packed_rollback(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    peps = _distinct_peptides()
    p_pub = tmp_path / "pub.mzpeak"
    p_unpub = tmp_path / "unpub.mzpeak"
    write_mzpeak_file(
        [
            make_test_record(
                spectrum_index=0,
                dataset_id="MSV000080001",
                run_id="MSV000080001/pub.mzML",
                source_file="pub.mzML",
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
                run_id="MSV000080001/pub.mzML",
                source_file="pub.mzML",
                scan_number=2,
                ms_level=2,
                rt_sec=12.0,
                precursor_spectrum_index=0,
                precursor_mz=400.5,
                precursor_charge=2,
                annotation=peps[0],
            ),
        ],
        p_pub,
        source_file=_make_sf("pub.mzML", published=True),
        run_name="pub",
    )
    write_mzpeak_file(
        [
            make_test_record(
                spectrum_index=0,
                dataset_id=None,
                run_id="local/unpub.mzML",
                source_file="unpub.mzML",
                scan_number=10,
                ms_level=1,
                rt_sec=20.0,
                representation="profile",
                mzs=[450.0],
                intensities=[100.0],
            ),
            make_test_record(
                spectrum_index=1,
                dataset_id=None,
                run_id="local/unpub.mzML",
                source_file="unpub.mzML",
                scan_number=11,
                ms_level=2,
                rt_sec=22.0,
                precursor_spectrum_index=0,
                precursor_mz=450.5,
                precursor_charge=2,
                annotation=peps[1],
            ),
            make_test_record(
                spectrum_index=2,
                dataset_id=None,
                run_id="local/unpub.mzML",
                source_file="unpub.mzML",
                scan_number=12,
                ms_level=2,
                rt_sec=24.0,
                precursor_spectrum_index=None,
                precursor_mz=455.5,
                precursor_charge=3,
                annotation=peps[2],
            ),
        ],
        p_unpub,
        source_file=_make_sf("unpub.mzML", published=False),
        run_name="unpub",
    )
    merged = tmp_path / "merged_usi.mzpeak"
    merge_mzpeak_files([p_pub, p_unpub], merged, task_id="usi")

    # Confirm unpub rows start with sf_000002 in the merged input.
    with zipfile.ZipFile(merged, "r") as zf:
        in_spec = pq.read_table(
            io.BytesIO(zf.read("spectra_metadata.parquet"))
        )
        in_sf_ids = in_spec["opt_source_file_id"].to_pylist()
    assert in_sf_ids == [
        "sf_000001",
        "sf_000001",
        "sf_000002",
        "sf_000002",
        "sf_000002",
    ]
    old_sf_id = "sf_000002"

    # Send pub rows to split 0 and unpub rows to split 1 -> sf_000001.
    masks = [np.array([0b01, 0b01, 0b10, 0b10, 0b10], dtype=np.uint8)]
    out_dir = tmp_path / "out_remap"
    partition_mzpeak_files(
        [merged],
        masks,
        {0: out_dir / "t.mzpeak", 1: out_dir / "v.mzpeak"},
        split_names={0: "train", 1: "val"},
    )
    _, zf_v = _verify_mzpeak_archive(out_dir / "v.mzpeak")
    with zf_v:
        scan_tbl = pq.read_table(
            io.BytesIO(zf_v.read("spectra_metadata_scans.parquet"))
        )
        prec_tbl = pq.read_table(
            io.BytesIO(zf_v.read("spectra_metadata_precursors.parquet"))
        )
        new_sf_ids = set(scan_tbl["opt_source_file_id"].to_pylist())
        assert new_sf_ids == {"sf_000001"}
        new_sf_id = "sf_000001"
        assert old_sf_id != new_sf_id
        refs = scan_tbl["spectrum_reference"].to_pylist()
        assert refs == [
            f"mzspec:USI000000:{new_sf_id}:scan:10",
            f"mzspec:USI000000:{new_sf_id}:scan:11",
            f"mzspec:USI000000:{new_sf_id}:scan:12",
        ]
        assert prec_tbl["precursor_id"].to_pylist() == [
            "local/unpub.mzML:controllerType=0 controllerNumber=1 scan=10",
            f"mzspec:USI000000:{new_sf_id}:scan:1",
        ]

    # Exercise packed_paths rollback: first archive packs, second fails.
    real_pack = mzpeak_io._pack_zip_archive
    call_count = 0

    def _fail_on_second(
        output_path: Path,
        member_specs: list[tuple[Path, str, str, str, list[dict[str, Any]]]],
        index_metadata: dict[str, Any],
    ) -> None:
        nonlocal call_count
        call_count += 1
        if call_count == 2:
            raise RuntimeError("pack failure")
        real_pack(output_path, member_specs, index_metadata)

    monkeypatch.setattr(mzpeak_io, "_pack_zip_archive", _fail_on_second)
    rb_dir = tmp_path / "out_rollback"
    stage_dir = tmp_path / "stage_rollback"
    with pytest.raises(RuntimeError, match="pack failure"):
        partition_mzpeak_files(
            [merged],
            masks,
            {0: rb_dir / "t.mzpeak", 1: rb_dir / "v.mzpeak"},
            split_names={0: "train", 1: "val"},
            temp_dir=stage_dir,
        )
    assert call_count == 2
    assert not (rb_dir / "t.mzpeak").exists()
    assert not (rb_dir / "v.mzpeak").exists()
    assert list(stage_dir.iterdir()) == []


def test_split_mzpeak_sparse_indices_scan_and_split(tmp_path: Path) -> None:
    peps = _distinct_peptides()[:4]
    src = tmp_path / "sparse_split.mzpeak"
    records = [
        make_test_record(
            spectrum_index=10,
            dataset_id="MSV000080001",
            run_id="MSV000080001/sp.mzML",
            source_file="sp.mzML",
            scan_number=10,
            ms_level=1,
            rt_sec=10.0,
            representation="profile",
            mzs=[400.0],
            intensities=[100.0],
        ),
        make_test_record(
            spectrum_index=25,
            dataset_id="MSV000080001",
            run_id="MSV000080001/sp.mzML",
            source_file="sp.mzML",
            scan_number=25,
            ms_level=2,
            rt_sec=12.0,
            precursor_spectrum_index=10,
            precursor_mz=400.5,
            precursor_charge=2,
            annotation=peps[0],
        ),
        make_test_record(
            spectrum_index=40,
            dataset_id="MSV000080001",
            run_id="MSV000080001/sp.mzML",
            source_file="sp.mzML",
            scan_number=40,
            ms_level=2,
            rt_sec=14.0,
            precursor_spectrum_index=10,
            precursor_mz=401.5,
            precursor_charge=3,
            annotation=peps[1],
        ),
        make_test_record(
            spectrum_index=55,
            dataset_id="MSV000080001",
            run_id="MSV000080001/sp.mzML",
            source_file="sp.mzML",
            scan_number=55,
            ms_level=2,
            rt_sec=16.0,
            precursor_spectrum_index=None,
            precursor_mz=402.5,
            precursor_charge=2,
            annotation=peps[2],
        ),
    ]
    write_mzpeak_file(
        records, src, source_file=_make_sf("sp.mzML"), run_name="sparse"
    )
    scan_info = scan_mzpeak_metadata(src)
    assert scan_info.precursor_pos is None
    assert scan_info.precursor_src_indices.tolist() == [25, 40]
    assert scan_info.precursor_target_indices.tolist() == [10, 10]
    assert scan_info.precursor_map == {25: 10, 40: 10}

    out_dir = tmp_path / "out_sparse"
    cfg = SplitConfig.from_args(val_size=1, test_size=0, seed=5)
    report = split_mzpeak_files(
        [src], out_dir, "sp", config=cfg, ms1_flanking_scans="1,0"
    )
    assert report.total_ms2_psms == 3
    for sname in ("train", "val"):
        _, zf = _verify_mzpeak_archive(out_dir / f"sp_{sname}.mzpeak")
        with zf:
            pt = pq.read_table(
                io.BytesIO(zf.read("spectra_metadata_precursors.parquet"))
            )
            st = pq.read_table(io.BytesIO(zf.read("spectra_metadata.parquet")))
            idx_lv = dict(
                zip(
                    st["index"].to_pylist(),
                    st["ms_level"].to_pylist(),
                    strict=True,
                )
            )
            for p_i in pt["precursor_index"].to_pylist():
                if p_i is not None:
                    assert idx_lv[p_i] == 1

    out_sparse_zero = tmp_path / "out_sparse_zero"
    rep_zero = split_mzpeak_files(
        [src], out_sparse_zero, "sp0", config=cfg, ms1_flanking_scans=0
    )
    assert all(m.ms1_spectra_written == 0 for m in rep_zero.splits.values())
    for sname in ("train", "val"):
        _, zf = _verify_mzpeak_archive(out_sparse_zero / f"sp0_{sname}.mzpeak")
        with zf:
            pt = pq.read_table(
                io.BytesIO(zf.read("spectra_metadata_precursors.parquet"))
            )
            assert all(p is None for p in pt["precursor_index"].to_pylist())


def test_split_mzpeak_asymmetric_windows_non_adjacent_parent_and_auto_detect(
    tmp_path: Path,
) -> None:
    peps = _distinct_peptides()[:4]
    raw_src = tmp_path / "non_adj_raw.mzpeak"
    records = [
        make_test_record(
            spectrum_index=0,
            dataset_id="MSV000080001",
            run_id="MSV000080001/na.mzML",
            source_file="na.mzML",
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
            run_id="MSV000080001/na.mzML",
            source_file="na.mzML",
            scan_number=2,
            ms_level=1,
            rt_sec=12.0,
            representation="profile",
            mzs=[410.0],
            intensities=[110.0],
        ),
        make_test_record(
            spectrum_index=2,
            dataset_id="MSV000080001",
            run_id="MSV000080001/na.mzML",
            source_file="na.mzML",
            scan_number=3,
            ms_level=2,
            rt_sec=14.0,
            precursor_spectrum_index=0,
            precursor_mz=401.2,
            precursor_charge=2,
            annotation=peps[0],
        ),
        make_test_record(
            spectrum_index=3,
            dataset_id="MSV000080001",
            run_id="MSV000080001/na.mzML",
            source_file="na.mzML",
            scan_number=4,
            ms_level=2,
            rt_sec=15.0,
            precursor_spectrum_index=0,
            precursor_mz=402.2,
            precursor_charge=2,
            annotation=peps[1],
        ),
        make_test_record(
            spectrum_index=4,
            dataset_id="MSV000080001",
            run_id="MSV000080001/na.mzML",
            source_file="na.mzML",
            scan_number=5,
            ms_level=1,
            rt_sec=20.0,
            representation="profile",
            mzs=[420.0],
            intensities=[120.0],
        ),
    ]
    write_mzpeak_file(
        records, raw_src, source_file=_make_sf("na.mzML"), run_name="na"
    )
    cfg = SplitConfig.from_args(val_size=1, test_size=0, seed=11)

    # 1,0 keeps strictly non-adjacent parent scan=1 (not scan=2 or 5).
    out_1_0 = tmp_path / "out_1_0"
    split_mzpeak_files(
        [raw_src], out_1_0, "p10", config=cfg, ms1_flanking_scans="1,0"
    )
    for sname in ("train", "val"):
        idx_doc, zf = _verify_mzpeak_archive(out_1_0 / f"p10_{sname}.mzpeak")
        with zf:
            assert _read_dp_params(idx_doc)["ms1_flanking_scans"] == "1,0"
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
            assert ms1_scans == [1]

    # 2,0 keeps non-adjacent parent scan=1 plus scan=2 (not scan=5).
    out_2_0 = tmp_path / "out_2_0"
    split_mzpeak_files(
        [raw_src], out_2_0, "p20", config=cfg, ms1_flanking_scans="2,0"
    )
    for sname in ("train", "val"):
        idx_doc, zf = _verify_mzpeak_archive(out_2_0 / f"p20_{sname}.mzpeak")
        with zf:
            assert _read_dp_params(idx_doc)["ms1_flanking_scans"] == "2,0"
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
            assert ms1_scans == [1, 2]

    # 0,1 keeps only following MS1 scan=5 and nullifies precursor_index.
    out_0_1 = tmp_path / "out_0_1"
    split_mzpeak_files(
        [raw_src], out_0_1, "p01", config=cfg, ms1_flanking_scans="0,1"
    )
    for sname in ("train", "val"):
        idx_doc, zf = _verify_mzpeak_archive(out_0_1 / f"p01_{sname}.mzpeak")
        with zf:
            assert _read_dp_params(idx_doc)["ms1_flanking_scans"] == "0,1"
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
            assert ms1_scans == [5]
            assert all(p is None for p in pt["precursor_index"].to_pylist())

    # Provenance "1,0" auto-detected cleanly when no override is given.
    prov_src = tmp_path / "prov_1_0.mzpeak"
    merge_mzpeak_files(
        [raw_src], prov_src, task_id="prov10", ms1_flanking_scans="1,0"
    )
    out_auto = tmp_path / "out_auto_1_0"
    split_mzpeak_files([prov_src], out_auto, "auto10", config=cfg)
    for sname in ("train", "val"):
        idx_doc, zf = _verify_mzpeak_archive(
            out_auto / f"auto10_{sname}.mzpeak"
        )
        with zf:
            assert _read_dp_params(idx_doc)["ms1_flanking_scans"] == "1,0"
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
            assert ms1_scans == [1]

    # Contradictory disjoint active sides fail fast.
    with pytest.raises(ValueError, match="overlapping"):
        split_mzpeak_files(
            [raw_src],
            tmp_path / "out_bad",
            "bad",
            config=cfg,
            ms1_flanking_scans="2,0",
            ms1_rt_window_sec="0,30",
        )


def test_split_mzpeak_orphan_ms2_retains_fallback_parent_under_rt_window(
    tmp_path: Path,
) -> None:
    peps = _distinct_peptides()[:2]
    src = tmp_path / "orphan_rt.mzpeak"
    records = [
        make_test_record(
            spectrum_index=0,
            dataset_id="MSV000080001",
            run_id="MSV000080001/orp.mzML",
            source_file="orp.mzML",
            scan_number=1,
            ms_level=1,
            rt_sec=10.0,
            representation="profile",
            mzs=[400.0],
            intensities=[100.0],
        ),
        # Orphan MS2 20 s after MS1 (outside rt_before=5 s).
        make_test_record(
            spectrum_index=1,
            dataset_id="MSV000080001",
            run_id="MSV000080001/orp.mzML",
            source_file="orp.mzML",
            scan_number=2,
            ms_level=2,
            rt_sec=30.0,
            precursor_spectrum_index=None,
            precursor_mz=401.2,
            precursor_charge=2,
            annotation=peps[0],
        ),
        # Orphan MS2 with missing RT (NaN in Parquet).
        make_test_record(
            spectrum_index=2,
            dataset_id="MSV000080001",
            run_id="MSV000080001/orp.mzML",
            source_file="orp.mzML",
            scan_number=3,
            ms_level=2,
            rt_sec=None,
            precursor_spectrum_index=None,
            precursor_mz=402.2,
            precursor_charge=2,
            annotation=peps[1],
        ),
        make_test_record(
            spectrum_index=3,
            dataset_id="MSV000080001",
            run_id="MSV000080001/orp.mzML",
            source_file="orp.mzML",
            scan_number=4,
            ms_level=1,
            rt_sec=31.0,
            representation="profile",
            mzs=[410.0],
            intensities=[110.0],
        ),
    ]
    write_mzpeak_file(
        records, src, source_file=_make_sf("orp.mzML"), run_name="orp"
    )
    cfg = SplitConfig.from_args(val_size=1, test_size=0, seed=7)
    out_dir = tmp_path / "out_orphan_rt"
    split_mzpeak_files(
        [src],
        out_dir,
        "orp",
        config=cfg,
        ms1_flanking_scans="1,0",
        ms1_rt_window_sec="5,0",
    )
    for sname in ("train", "val"):
        _, zf = _verify_mzpeak_archive(out_dir / f"orp_{sname}.mzpeak")
        with zf:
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
            assert ms1_scans == [1]
