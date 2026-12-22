"""Tests for streaming TSV grouping and manifest generation."""

from __future__ import annotations

import csv
from pathlib import Path

import pytest

from massivekb_extractor.grouping import (
    compute_usi_ms_runs,
    group_tsv,
    make_group_id,
)


def _write_tsv(path: Path, header: list[str], rows: list[list[str]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, delimiter="\t")
        writer.writerow(header)
        writer.writerows(rows)


def test_make_group_id_prevents_path_sanitization_collisions() -> None:
    id_slash = make_group_id("MSV000080001/peak/a/b.mzML")
    id_underscore = make_group_id("MSV000080001/peak/a_b.mzML")
    assert id_slash != id_underscore
    assert id_slash == make_group_id("MSV000080001/peak/a/b.mzML")


def test_make_group_id_bounds_filename_length() -> None:
    very_long = "MSV000080001/" + ("long_segment_" * 40) + "run.mzML"
    group_id = make_group_id(very_long)
    assert len(group_id) <= 120
    assert "/" not in group_id


def test_group_tsv_splits_rows_and_writes_manifest(tmp_path: Path) -> None:
    src = tmp_path / "psms.tsv"
    groups_dir = tmp_path / "groups"
    manifest_path = tmp_path / "manifest.tsv"
    _write_tsv(
        src,
        ["filename", "scan", "annotation", "charge"],
        [
            ["MSV000080001/peak/a/b.mzML", "10", "PEPTIDE", "2"],
            ["MSV000080001/peak/a_b.mzML", "20", "ACDEFGH", "3"],
            ["MSV000080001/peak/a/b.mzML", "15", "KLMNPQR", "2"],
        ],
    )

    entries = group_tsv(
        src,
        group_column="filename",
        groups_dir=groups_dir,
        manifest_path=manifest_path,
    )

    assert len(entries) == 2
    by_file = {e.filename: e for e in entries}
    assert by_file["MSV000080001/peak/a/b.mzML"].spectra_count == 2
    assert by_file["MSV000080001/peak/a_b.mzML"].spectra_count == 1
    assert (
        by_file["MSV000080001/peak/a/b.mzML"].group_id
        != by_file["MSV000080001/peak/a_b.mzML"].group_id
    )

    # Verify grouped TSV contents preserve header and rows.
    first_group = (
        groups_dir / f"{by_file['MSV000080001/peak/a/b.mzML'].group_id}.tsv"
    )
    with first_group.open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle, delimiter="\t"))
    assert [r["scan"] for r in rows] == ["10", "15"]
    assert [r["annotation"] for r in rows] == ["PEPTIDE", "KLMNPQR"]

    # Verify manifest TSV is sorted deterministically by group_id.
    with manifest_path.open("r", encoding="utf-8", newline="") as handle:
        m_rows = list(csv.DictReader(handle, delimiter="\t"))
    assert len(m_rows) == 2
    assert [r["group_id"] for r in m_rows] == sorted(
        r["group_id"] for r in m_rows
    )
    m_by_file = {r["filename"]: int(r["spectra_count"]) for r in m_rows}
    assert m_by_file == {
        "MSV000080001/peak/a/b.mzML": 2,
        "MSV000080001/peak/a_b.mzML": 1,
    }


def test_group_tsv_handles_many_groups_with_bounded_handles(
    tmp_path: Path,
) -> None:
    src = tmp_path / "many.tsv"
    groups_dir = tmp_path / "groups"
    # Interleave 60 groups across 2 passes with max_open_files=8.
    rows = [
        [
            f"MSV000090001/run_{i:03d}.mzML",
            str(round_idx * 100 + i + 1),
            "PEPTIDE",
            "2",
        ]
        for round_idx in range(2)
        for i in range(60)
    ]
    _write_tsv(src, ["filename", "scan", "annotation", "charge"], rows)

    entries = group_tsv(
        src,
        group_column="filename",
        groups_dir=groups_dir,
        max_open_files=8,
    )

    assert len(entries) == 60
    assert all(e.spectra_count == 2 for e in entries)
    for entry in entries:
        path = groups_dir / f"{entry.group_id}.tsv"
        with path.open("r", encoding="utf-8", newline="") as handle:
            parsed = list(csv.DictReader(handle, delimiter="\t"))
        assert len(parsed) == 2


def test_group_tsv_raises_on_missing_group_column(tmp_path: Path) -> None:
    src = tmp_path / "bad.tsv"
    _write_tsv(src, ["other_col", "scan"], [["x", "1"]])

    with pytest.raises(ValueError, match="filename"):
        group_tsv(src, group_column="filename", groups_dir=tmp_path / "groups")


def test_group_tsv_skips_empty_group_values_and_handles_empty_tsv(
    tmp_path: Path,
) -> None:
    src = tmp_path / "empty.tsv"
    manifest_path = tmp_path / "manifest.tsv"
    _write_tsv(src, ["filename", "scan", "annotation", "charge"], [])

    entries = group_tsv(
        src,
        group_column="filename",
        groups_dir=tmp_path / "groups",
        manifest_path=manifest_path,
    )
    assert entries == []
    assert manifest_path.exists()


def test_compute_usi_ms_runs_follows_psi_usi_subfolder_spec() -> None:
    runs = [
        "MSV000080001/peak/unique.mzML",
        "MSV000085129/peak/CaCo01/QC_2.mzML",
        "MSV000085129/peak/Ctrl01/QC_2.mzML",
        "MSV000085129/peak/other.mzML",
        # Same basename in a DIFFERENT dataset -> no [subFolder] prefix.
        "MSV000080002/peak/unique.mzML",
    ]
    usi_map = compute_usi_ms_runs(runs)
    assert usi_map["MSV000080001/peak/unique.mzML"] == "unique.mzML"
    assert usi_map["MSV000080002/peak/unique.mzML"] == "unique.mzML"
    assert usi_map["MSV000085129/peak/other.mzML"] == "other.mzML"
    assert (
        usi_map["MSV000085129/peak/CaCo01/QC_2.mzML"]
        == "[peak/CaCo01]QC_2.mzML"
    )
    assert (
        usi_map["MSV000085129/peak/Ctrl01/QC_2.mzML"]
        == "[peak/Ctrl01]QC_2.mzML"
    )


def test_group_tsv_dataset_batching_normalizes_projects_and_retries(
    tmp_path: Path,
) -> None:
    src = tmp_path / "psms.tsv"
    groups_dir = tmp_path / "batches"
    manifest_path = tmp_path / "manifest.tsv"
    _write_tsv(
        src,
        ["filename", "scan", "annotation", "charge", "extra_unused"],
        [
            # Two aliases for the same run deduplicate into one run.
            [
                "/MSV000083508/ccms_peak_centroided/r1.mzML",
                "10",
                "PEPA",
                "2",
                "junk",
            ],
            ["MSV000083508/ccms_peak/r1.mzML", "11", "PEPB", "2", "junk"],
            ["MSV000083508/ccms_peak/r2.mzML", "20", "PEPC", "3", "junk"],
            ["MSV000083508/ccms_peak/r3.mzML", "30", "PEPD", "2", "junk"],
            ["MSV000080002/peak/x1.mzML", "5", "PEPE", "2", "junk"],
        ],
    )

    entries = group_tsv(
        src,
        group_column="filename",
        groups_dir=groups_dir,
        manifest_path=manifest_path,
        runs_per_batch=2,
        normalize_paths=True,
        project_columns=True,
    )
    # 4 unique normalized runs: 3 in MSV000083508 (2 batches) + 1 in 80002.
    assert len(entries) == 4
    by_file = {e.filename: e for e in entries}
    assert by_file["MSV000083508/ccms_peak/r1.mzML"].spectra_count == 2
    batch_ids = {e.batch_id for e in entries}
    assert len(batch_ids) == 3

    # Verify projected columns omit extra_unused and include usi_ms_run.
    sample_batch = sorted(groups_dir.glob("*.tsv"))[0]
    with sample_batch.open("r", encoding="utf-8", newline="") as handle:
        header = next(csv.reader(handle, delimiter="\t"))
    assert header == ["filename", "scan", "annotation", "charge", "usi_ms_run"]

    # Retry-failed filter extracts only the requested failed run.
    failed_csv = tmp_path / "failed_processes.csv"
    with failed_csv.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            ["group_id", "mzml_file", "error_message", "spectra_count"]
        )
        writer.writerow(["g1", "MSV000080002/peak/x1.mzML", "550", "1"])

    retry_dir = tmp_path / "retry_batches"
    retry_entries = group_tsv(
        src,
        group_column="filename",
        groups_dir=retry_dir,
        runs_per_batch=10,
        normalize_paths=True,
        project_columns=True,
        retry_failed_csv=failed_csv,
    )
    assert [e.filename for e in retry_entries] == ["MSV000080002/peak/x1.mzML"]


def test_group_tsv_retry_failed_preserves_usi_subfolder_disambiguation(
    tmp_path: Path,
) -> None:
    src = tmp_path / "psms.tsv"
    r1 = "MSV000085129/peak/CaCo01/QC_2.mzML"
    r2 = "MSV000085129/peak/Ctrl01/QC_2.mzML"
    _write_tsv(
        src,
        ["filename", "scan", "annotation", "charge"],
        [
            [r1, "2", "PEPA", "2"],
            [r2, "4", "PEPB", "2"],
        ],
    )
    failed_csv = tmp_path / "failed_processes.csv"
    with failed_csv.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            ["group_id", "filename", "error_message", "spectra_count"]
        )
        writer.writerow(["g2", r2, "timeout", "1"])

    retry_dir = tmp_path / "retry"
    retry_entries = group_tsv(
        src,
        group_column="filename",
        groups_dir=retry_dir,
        runs_per_batch=10,
        normalize_paths=True,
        project_columns=True,
        retry_failed_csv=failed_csv,
    )
    assert len(retry_entries) == 1
    assert retry_entries[0].usi_ms_run == "[peak/Ctrl01]QC_2.mzML"
    batch_file = next(retry_dir.glob("*.tsv"))
    with batch_file.open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle, delimiter="\t"))
    assert rows[0]["usi_ms_run"] == "[peak/Ctrl01]QC_2.mzML"


def test_group_tsv_handles_wide_fields_and_low_water_buffer_flushing(
    tmp_path: Path,
) -> None:
    src = tmp_path / "wide.tsv"
    wide_proteins = ";".join(f"PROT_{i:06d}" for i in range(15000))
    assert len(wide_proteins) > 131072
    rows = [
        [f"MSV000090001/run_{i % 10:02d}.mzML", str(i + 1), "PEP", "2", "x"]
        for i in range(40)
    ]
    rows[0][4] = wide_proteins
    _write_tsv(
        src, ["filename", "scan", "annotation", "charge", "prots"], rows
    )

    entries = group_tsv(
        src,
        group_column="filename",
        groups_dir=tmp_path / "out",
        max_open_files=4,
        runs_per_batch=1,
        project_columns=True,
        write_buffer_bytes=512,
    )
    assert len(entries) == 10
    assert sum(e.spectra_count for e in entries) == 40


def test_group_tsv_project_columns_fails_fast_when_scan_column_missing(
    tmp_path: Path,
) -> None:
    src = tmp_path / "no_scan.tsv"
    _write_tsv(src, ["filename", "annotation"], [["MSV000080001/r.mzML", "P"]])
    with pytest.raises(ValueError, match="scan"):
        group_tsv(
            src,
            group_column="filename",
            groups_dir=tmp_path / "out",
            project_columns=True,
            scan_column="scan",
        )


def test_group_tsv_converts_annotations_to_proforma_when_enabled(
    tmp_path: Path,
) -> None:
    src = tmp_path / "mods.tsv"
    _write_tsv(
        src,
        ["filename", "scan", "annotation", "charge", "extra"],
        [
            [
                "MSV000080001/peak/r1.mzML",
                "10",
                "C+57.021M+15.995K",
                "2",
                "x",
            ],
            ["MSV000080001/peak/r1.mzML", "11", "+42.011PEPTIDE", "2", "y"],
            [
                "MSV000080001/peak/r1.mzML",
                "12",
                "C+57.021M+15.995K",
                "3",
                "z",
            ],
            ["MSV000080001/peak/r1.mzML", "13", "", "2", "empty"],
            ["MSV000080001/peak/r1.mzML", "14", "   ", "2", "ws"],
        ],
    )
    expected = [
        "C[Carbamidomethyl]M[Oxidation]K",
        "[Acetyl]-PEPTIDE",
        "C[Carbamidomethyl]M[Oxidation]K",
        "",
        "   ",
    ]
    raw_expected = [
        "C+57.021M+15.995K",
        "+42.011PEPTIDE",
        "C+57.021M+15.995K",
        "",
        "   ",
    ]

    # Default (convert_proforma=False) leaves annotations untouched.
    out_default = tmp_path / "default"
    entries_default = group_tsv(
        src, group_column="filename", groups_dir=out_default
    )
    batch_default = out_default / f"{entries_default[0].batch_id}.tsv"
    with batch_default.open("r", encoding="utf-8", newline="") as handle:
        rows_default = list(csv.DictReader(handle, delimiter="\t"))
    assert [r["annotation"] for r in rows_default] == raw_expected

    # Both projected and non-projected modes convert when enabled.
    for project in (False, True):
        out_dir = tmp_path / f"proforma_proj_{project}"
        entries = group_tsv(
            src,
            group_column="filename",
            groups_dir=out_dir,
            project_columns=project,
            convert_proforma=True,
        )
        batch_file = out_dir / f"{entries[0].batch_id}.tsv"
        with batch_file.open("r", encoding="utf-8", newline="") as handle:
            rows = list(csv.DictReader(handle, delimiter="\t"))
        assert [r["annotation"] for r in rows] == expected
        if project:
            assert list(rows[0].keys()) == [
                "filename",
                "scan",
                "annotation",
                "charge",
                "usi_ms_run",
            ]
        else:
            assert "extra" in rows[0]

    # Absent annotation_column is ignored cleanly when enabled.
    out_no_ann = tmp_path / "no_ann"
    no_ann_src = tmp_path / "no_ann.tsv"
    _write_tsv(
        no_ann_src, ["filename", "scan"], [["MSV000080001/r.mzML", "1"]]
    )
    entries_no_ann = group_tsv(
        no_ann_src,
        group_column="filename",
        groups_dir=out_no_ann,
        annotation_column="annotation",
        convert_proforma=True,
    )
    assert len(entries_no_ann) == 1
