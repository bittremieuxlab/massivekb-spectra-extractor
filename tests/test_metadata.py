"""Tests for streaming multi-task MassIVE-KB metadata TSV combination."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import pytest

from massivekb_extractor.metadata import (
    CombineMetadataReport,
    SourceMetadataStats,
    combine_metadata_tsvs,
)


def _write_tsv(
    path: Path,
    header: list[str],
    rows: list[list[str]],
) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, delimiter="\t", lineterminator="\n")
        writer.writerow(header)
        writer.writerows(rows)
    return path


def _read_tsv(path: Path) -> tuple[list[str], list[list[str]]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.reader(handle, delimiter="\t")
        header = next(reader)
        rows = list(reader)
    return header, rows


def test_combine_metadata_order_independence_and_equivalent_encodings(
    tmp_path: Path,
) -> None:
    tsv_a = _write_tsv(
        tmp_path / "task_a.tsv",
        ["filename", "scan", "annotation", "charge"],
        [
            # Exact duplicate with task_b under MassIVE path + ProForma + chg
            [
                "MSV000083508/ccms_peak_centroided/r1.mzML",
                "10",
                "M+15.995PEPTIDE",
                "2+",
            ],
            # Peptide conflict with task_b (leading slash + backslash alias)
            ["\\MSV000080001\\peak\\r1.mzML", "20", "PEPTIDEA", "2"],
            # Charge conflict with task_b
            ["/MSV000080001/peak/r1.mzML", "30", "PEPTIDEC", "2"],
            # Unique to task_a
            ["MSV000080001/peak/r2.mzML", "40", "C+57.021PEPTIDE", "3"],
        ],
    )
    tsv_b = _write_tsv(
        tmp_path / "task_b.tsv",
        ["filename", "scan", "annotation", "charge"],
        [
            [
                "/MSV000083508/ccms_peak/r1.mzML",
                "10.0",
                "M[Oxidation]PEPTIDE",
                "2.0",
            ],
            ["MSV000080001/peak/r1.mzML", "20", "PEPTIDEB", "2"],
            ["MSV000080001/peak/r1.mzML", "30", "PEPTIDEC", "3"],
            ["MSV000080002/peak/r3.mzML", "50", "UNIQUEB", "2"],
        ],
    )

    out_ab = tmp_path / "combined_ab.tsv"
    stats_ab = tmp_path / "stats_ab.json"
    rep_ab = combine_metadata_tsvs(
        [tsv_a, tsv_b],
        out_ab,
        source_labels=["taskA", "taskB"],
        stats_json_path=stats_ab,
    )

    out_ba = tmp_path / "combined_ba.tsv"
    rep_ba = combine_metadata_tsvs(
        [tsv_b, tsv_a],
        out_ba,
        source_labels=["taskB", "taskA"],
    )

    assert isinstance(rep_ab, CombineMetadataReport)
    assert rep_ab.sources == (
        SourceMetadataStats(label="taskA", input_rows=4),
        SourceMetadataStats(label="taskB", input_rows=4),
    )
    assert rep_ab.total_input_rows == 8
    assert rep_ab.unique_scans == 5
    assert rep_ab.retained_rows == 3
    assert rep_ab.exact_duplicate_rows_dropped == 1
    assert rep_ab.conflicting_scans_dropped == 2
    assert rep_ab.conflicting_rows_dropped == 4
    assert rep_ab.total_input_rows == (
        rep_ab.retained_rows
        + rep_ab.exact_duplicate_rows_dropped
        + rep_ab.conflicting_rows_dropped
    )
    assert rep_ab.unique_scans == (
        rep_ab.retained_rows + rep_ab.conflicting_scans_dropped
    )
    assert rep_ab.retention_pct == pytest.approx(37.5)
    assert rep_ab.output_columns == (
        "filename",
        "scan",
        "annotation",
        "charge",
    )

    header_ab, rows_ab = _read_tsv(out_ab)
    header_ba, rows_ba = _read_tsv(out_ba)
    assert header_ab == ["filename", "scan", "annotation", "charge"]
    assert header_ba == header_ab

    expected_set = {
        ("MSV000083508/ccms_peak/r1.mzML", "10", "M[Oxidation]PEPTIDE", "2"),
        ("MSV000080001/peak/r2.mzML", "40", "C[Carbamidomethyl]PEPTIDE", "3"),
        ("MSV000080002/peak/r3.mzML", "50", "UNIQUEB", "2"),
    }
    assert {tuple(r) for r in rows_ab} == expected_set
    assert {tuple(r) for r in rows_ba} == expected_set
    assert rep_ba.retained_rows == rep_ab.retained_rows
    assert (
        rep_ba.exact_duplicate_rows_dropped
        == rep_ab.exact_duplicate_rows_dropped
    )
    assert rep_ba.conflicting_scans_dropped == rep_ab.conflicting_scans_dropped
    assert rep_ba.conflicting_rows_dropped == rep_ab.conflicting_rows_dropped

    payload = json.loads(stats_ab.read_text(encoding="utf-8"))
    assert payload == rep_ab.to_dict()
    assert payload["sources"] == [
        {"label": "taskA", "input_rows": 4},
        {"label": "taskB", "input_rows": 4},
    ]


def test_combine_metadata_three_way_and_intra_file_conflicts(
    tmp_path: Path,
) -> None:
    tsv_1 = _write_tsv(
        tmp_path / "t1.tsv",
        ["filename", "scan", "annotation", "charge"],
        [
            # 2 agree (t1, t2) and 1 disagrees (t3) -> all 3 dropped
            ["MSV000080001/peak/r1.mzML", "1", "PEPONE", "2"],
            # Intra-file conflict -> both dropped
            ["MSV000080001/peak/r1.mzML", "2", "INTRA_A", "2"],
            ["MSV000080001/peak/r1.mzML", "2", "INTRA_B", "2"],
            # Intra-file exact duplicate -> kept once
            ["MSV000080001/peak/r1.mzML", "3", "DUPSELF", "2"],
            ["MSV000080001/peak/r1.mzML", "3", "DUPSELF", "2+"],
        ],
    )
    tsv_2 = _write_tsv(
        tmp_path / "t2.tsv",
        ["filename", "scan", "annotation", "charge"],
        [
            ["MSV000080001/peak/r1.mzML", "1", "PEPONE", "2"],
            ["MSV000080001/peak/r1.mzML", "4", "ONLYTWO", "3"],
        ],
    )
    tsv_3 = _write_tsv(
        tmp_path / "t3.tsv",
        ["filename", "scan", "annotation", "charge"],
        [
            ["MSV000080001/peak/r1.mzML", "1", "PEPTWO", "2"],
        ],
    )

    out = tmp_path / "combined.tsv"
    rep = combine_metadata_tsvs([tsv_1, tsv_2, tsv_3], out)

    assert rep.total_input_rows == 8
    assert rep.conflicting_scans_dropped == 2
    assert rep.conflicting_rows_dropped == 5
    assert rep.exact_duplicate_rows_dropped == 1
    assert rep.retained_rows == 2
    _, rows = _read_tsv(out)
    assert {tuple(r) for r in rows} == {
        ("MSV000080001/peak/r1.mzML", "3", "DUPSELF", "2"),
        ("MSV000080001/peak/r1.mzML", "4", "ONLYTWO", "3"),
    }


def test_combine_metadata_heterogeneous_columns_and_optional_fields(
    tmp_path: Path,
) -> None:
    # Shuffled columns and disjoint extra columns
    tsv_1 = _write_tsv(
        tmp_path / "h1.tsv",
        ["score", "charge", "scan", "filename", "annotation", "protein"],
        [
            ["0.99", "2", "10", "MSV000080001/peak/r1.mzML", "PEPA", "P1"],
            ["0.95", "3", "20", "MSV000080001/peak/r1.mzML", "PEPB", "P2"],
        ],
    )
    tsv_2 = _write_tsv(
        tmp_path / "h2.tsv",
        ["fdr", "filename", "scan", "charge", "annotation"],
        [
            ["0.01", "MSV000080001/peak/r1.mzML", "10", "2", "PEPA"],
            ["0.01", "MSV000080002/peak/r2.mzML", "30", "2", "PEPC"],
        ],
    )
    out_het = tmp_path / "out_het.tsv"
    rep_het = combine_metadata_tsvs([tsv_1, tsv_2], out_het)
    header, rows = _read_tsv(out_het)
    assert header == ["filename", "scan", "annotation", "charge"]
    assert rep_het.retained_rows == 3
    assert rep_het.exact_duplicate_rows_dropped == 1
    assert {tuple(r) for r in rows} == {
        ("MSV000080001/peak/r1.mzML", "10", "PEPA", "2"),
        ("MSV000080001/peak/r1.mzML", "20", "PEPB", "3"),
        ("MSV000080002/peak/r2.mzML", "30", "PEPC", "2"),
    }

    # One TSV lacks optional annotation column; overlapping scan conflicts
    tsv_with_ann = _write_tsv(
        tmp_path / "with_ann.tsv",
        ["filename", "scan", "annotation"],
        [
            ["MSV000080001/peak/r1.mzML", "1", "PEPA"],
            ["MSV000080001/peak/r1.mzML", "2", "PEPB"],
        ],
    )
    tsv_no_ann = _write_tsv(
        tmp_path / "no_ann.tsv",
        ["filename", "scan"],
        [
            ["MSV000080001/peak/r1.mzML", "1"],
            ["MSV000080001/peak/r1.mzML", "3"],
        ],
    )
    out_partial = tmp_path / "out_partial.tsv"
    rep_partial = combine_metadata_tsvs(
        [tsv_with_ann, tsv_no_ann], out_partial
    )
    header_p, rows_p = _read_tsv(out_partial)
    assert header_p == ["filename", "scan", "annotation"]
    assert rep_partial.conflicting_scans_dropped == 1
    assert rep_partial.conflicting_rows_dropped == 2
    assert {tuple(r) for r in rows_p} == {
        ("MSV000080001/peak/r1.mzML", "2", "PEPB"),
        ("MSV000080001/peak/r1.mzML", "3", ""),
    }

    # Neither TSV has annotation/charge (or disabled)
    tsv_min_1 = _write_tsv(
        tmp_path / "min1.tsv",
        ["filename", "scan"],
        [
            ["MSV000080001/peak/r1.mzML", "1"],
            ["MSV000080001/peak/r1.mzML", "2"],
        ],
    )
    tsv_min_2 = _write_tsv(
        tmp_path / "min2.tsv",
        ["filename", "scan"],
        [
            ["MSV000080001/peak/r1.mzML", "1"],
            ["MSV000080001/peak/r1.mzML", "3"],
        ],
    )
    out_min = tmp_path / "out_min.tsv"
    rep_min = combine_metadata_tsvs(
        [tsv_min_1, tsv_min_2],
        out_min,
        annotation_column=None,
        charge_column=None,
    )
    header_m, rows_m = _read_tsv(out_min)
    assert header_m == ["filename", "scan"]
    assert rep_min.conflicting_scans_dropped == 0
    assert rep_min.exact_duplicate_rows_dropped == 1
    assert rep_min.retained_rows == 3
    assert {tuple(r) for r in rows_m} == {
        ("MSV000080001/peak/r1.mzML", "1"),
        ("MSV000080001/peak/r1.mzML", "2"),
        ("MSV000080001/peak/r1.mzML", "3"),
    }


def test_combine_metadata_all_conflicts_and_empty_inputs(
    tmp_path: Path,
) -> None:
    tsv_c1 = _write_tsv(
        tmp_path / "c1.tsv",
        ["filename", "scan", "annotation", "charge"],
        [["MSV000080001/peak/r1.mzML", "5", "PEPA", "2"]],
    )
    tsv_c2 = _write_tsv(
        tmp_path / "c2.tsv",
        ["filename", "scan", "annotation", "charge"],
        [["MSV000080001/peak/r1.mzML", "5", "PEPB", "2"]],
    )
    out_all_conf = tmp_path / "all_conf.tsv"
    rep_conf = combine_metadata_tsvs([tsv_c1, tsv_c2], out_all_conf)
    header_c, rows_c = _read_tsv(out_all_conf)
    assert header_c == ["filename", "scan", "annotation", "charge"]
    assert rows_c == []
    assert rep_conf.retained_rows == 0
    assert rep_conf.retention_pct == pytest.approx(0.0)
    assert rep_conf.conflicting_scans_dropped == 1
    assert rep_conf.conflicting_rows_dropped == 2

    # One header-only TSV and one populated TSV
    tsv_empty = _write_tsv(
        tmp_path / "empty.tsv",
        ["filename", "scan", "annotation", "charge"],
        [],
    )
    tsv_pop = _write_tsv(
        tmp_path / "pop.tsv",
        ["filename", "scan", "annotation", "charge"],
        [
            ["MSV000080001/peak/r1.mzML", "1", "PEPA", "2"],
            ["MSV000080001/peak/r1.mzML", "2", "PEPB", "3"],
        ],
    )
    out_one_empty = tmp_path / "one_empty.tsv"
    rep_one = combine_metadata_tsvs(
        [tsv_empty, tsv_pop],
        out_one_empty,
        source_labels=["empty_src", "pop_src"],
    )
    assert rep_one.sources == (
        SourceMetadataStats(label="empty_src", input_rows=0),
        SourceMetadataStats(label="pop_src", input_rows=2),
    )
    assert rep_one.retained_rows == 2
    assert rep_one.retention_pct == pytest.approx(100.0)

    # Both header-only TSVs
    tsv_empty_2 = _write_tsv(
        tmp_path / "empty2.tsv",
        ["filename", "scan", "annotation", "charge"],
        [],
    )
    out_both_empty = tmp_path / "both_empty.tsv"
    rep_both = combine_metadata_tsvs([tsv_empty, tsv_empty_2], out_both_empty)
    _, rows_both = _read_tsv(out_both_empty)
    assert rows_both == []
    assert rep_both.total_input_rows == 0
    assert rep_both.retained_rows == 0
    assert rep_both.retention_pct == pytest.approx(0.0)


def test_combine_metadata_edge_cases_compaction_64bit_and_csv_fallback(
    tmp_path: Path,
) -> None:
    # Multi-chunk compaction (compact_threshold=2) across 3 TSVs
    tsv_1 = _write_tsv(
        tmp_path / "k1.tsv",
        ["filename", "scan", "annotation", "charge"],
        [
            ["MSV000080001/peak/r1.mzML", "1", "A", "2"],
            [
                "MSV000080001/peak/r1.mzML",
                "1",
                "B",
                "2",
            ],  # conflict in chunk 1
            ["MSV000080001/peak/r1.mzML", "2", "C", "2"],  # dup across chunks
            ["MSV000080001/peak/r1.mzML", "3", "D", "2"],  # conflict later
        ],
    )
    tsv_2 = _write_tsv(
        tmp_path / "k2.tsv",
        ["filename", "scan", "annotation", "charge"],
        [
            ["MSV000080001/peak/r1.mzML", "1", "A", "2"],  # stays conflicted
            ["MSV000080001/peak/r1.mzML", "2", "C", "2"],
            ["MSV000080001/peak/r1.mzML", "3", "E", "2"],  # triggers conflict
            ["MSV000080001/peak/r1.mzML", "4", "F", "2"],
        ],
    )
    tsv_3 = _write_tsv(
        tmp_path / "k3.tsv",
        ["filename", "scan", "annotation", "charge"],
        [
            ["MSV000080001/peak/r1.mzML", "2", "C", "2"],
            ["MSV000080001/peak/r1.mzML", "5", "G", "3"],
        ],
    )
    out_default = tmp_path / "default_compact.tsv"
    out_small = tmp_path / "small_compact.tsv"
    rep_def = combine_metadata_tsvs([tsv_1, tsv_2, tsv_3], out_default)
    rep_small = combine_metadata_tsvs(
        [tsv_1, tsv_2, tsv_3], out_small, compact_threshold=2
    )
    assert rep_small == rep_def
    assert _read_tsv(out_small) == _read_tsv(out_default)
    assert rep_small.conflicting_scans_dropped == 2
    assert rep_small.conflicting_rows_dropped == 5
    assert rep_small.exact_duplicate_rows_dropped == 2
    assert rep_small.retained_rows == 3

    # 64-bit scan number >= 2**32 fallback
    huge_scan = str((1 << 33) + 7)
    huge_conflict = str((1 << 33) + 9)
    tsv_64a = _write_tsv(
        tmp_path / "s64a.tsv",
        ["filename", "scan", "annotation", "charge"],
        [
            ["MSV000080001/peak/r1.mzML", huge_scan, "HUGEOK", "2"],
            ["MSV000080001/peak/r1.mzML", huge_conflict, "HUGEA", "2"],
        ],
    )
    tsv_64b = _write_tsv(
        tmp_path / "s64b.tsv",
        ["filename", "scan", "annotation", "charge"],
        [
            ["MSV000080001/peak/r1.mzML", huge_scan, "HUGEOK", "2"],
            ["MSV000080001/peak/r1.mzML", huge_conflict, "HUGEB", "2"],
        ],
    )
    out_64 = tmp_path / "out_64.tsv"
    rep_64 = combine_metadata_tsvs(
        [tsv_64a, tsv_64b], out_64, compact_threshold=1
    )
    assert rep_64.retained_rows == 1
    assert rep_64.exact_duplicate_rows_dropped == 1
    assert rep_64.conflicting_scans_dropped == 1
    assert rep_64.conflicting_rows_dropped == 2
    _, rows_64 = _read_tsv(out_64)
    assert rows_64 == [["MSV000080001/peak/r1.mzML", huge_scan, "HUGEOK", "2"]]

    # Duplicate column name forces csv.reader fallback
    tsv_dup_hdr = _write_tsv(
        tmp_path / "dup_hdr.tsv",
        ["filename", "scan", "extra", "extra", "annotation", "charge"],
        [["MSV000080001/peak/r1.mzML", "7", "x", "y", "FALLBACK", "2"]],
    )
    out_fb = tmp_path / "out_fb.tsv"
    rep_fb = combine_metadata_tsvs([tsv_dup_hdr, tsv_pop := tsv_64a], out_fb)
    assert rep_fb.retained_rows == 3
    assert tsv_pop.exists()

    # Invalid inputs raise ValueError and leave no stale .part files
    bad_scan = _write_tsv(
        tmp_path / "bad_scan.tsv",
        ["filename", "scan", "annotation", "charge"],
        [["MSV000080001/peak/r1.mzML", "not_a_scan", "PEP", "2"]],
    )
    err_dir = tmp_path / "err_out"
    with pytest.raises(ValueError, match="scan"):
        combine_metadata_tsvs([bad_scan], err_dir / "out.tsv")
    assert not list(err_dir.glob("*.part")) if err_dir.exists() else True

    missing_col = _write_tsv(
        tmp_path / "missing_col.tsv",
        ["filename", "annotation"],
        [["MSV000080001/peak/r1.mzML", "PEP"]],
    )
    with pytest.raises(ValueError, match="scan"):
        combine_metadata_tsvs([missing_col], tmp_path / "m_out.tsv")

    with pytest.raises(ValueError, match="At least one"):
        combine_metadata_tsvs([], tmp_path / "empty_list.tsv")

    with pytest.raises(ValueError, match="source_labels"):
        combine_metadata_tsvs(
            [tsv_1, tsv_2], tmp_path / "lbl.tsv", source_labels=["only_one"]
        )

    with pytest.raises(ValueError, match="differ from input"):
        combine_metadata_tsvs([tsv_1, tsv_2], tsv_1)


def test_combine_metadata_geometric_compaction_avoids_thrashing(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import massivekb_extractor.metadata as metadata_mod

    # 12 batches of 2 distinct scans each = 24 unique scans > threshold=4.
    # Fixed threshold would compact on almost every batch (>= 10 times);
    # geometric growth (max(threshold, 2 * retained)) keeps it <= 5 calls.
    monkeypatch.setattr(metadata_mod, "_CSV_BATCH_ROWS", 2)
    tsv_a = _write_tsv(
        tmp_path / "geom_a.tsv",
        ["filename", "scan", "extra", "extra", "annotation", "charge"],
        [
            ["MSV000080001/peak/r1.mzML", str(i), "x", "y", f"PEP{i}", "2"]
            for i in range(1, 25)
        ],
    )
    tsv_b = _write_tsv(
        tmp_path / "geom_b.tsv",
        ["filename", "scan", "extra", "extra", "annotation", "charge"],
        [
            ["MSV000080001/peak/r1.mzML", str(i), "x", "y", f"PEP{i}", "2"]
            for i in range(25, 37)
        ],
    )

    real_compact = metadata_mod._compact_key_states
    calls = 0

    def _counting_compact(*args, **kwargs):
        nonlocal calls
        calls += 1
        return real_compact(*args, **kwargs)

    monkeypatch.setattr(metadata_mod, "_compact_key_states", _counting_compact)
    out = tmp_path / "geom_out.tsv"
    rep = combine_metadata_tsvs([tsv_a, tsv_b], out, compact_threshold=4)

    assert rep.retained_rows == 36
    # 2 per-file finals + 1 global final + logarithmic mid-stream compactions.
    assert calls <= 8, f"Expected logarithmic compactions, got {calls}"


def test_combine_metadata_rejects_int64_overflow_unicode_and_arrow_fallback(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import pyarrow as pa
    import pyarrow.csv as pacsv

    # int64 overflow and non-ASCII Unicode digits must raise contextual
    # ValueError (never OverflowError or silent Arabic-Indic parsing).
    for bad_val in ("99999999999999999999", "1e20", "²", "٢"):
        bad_tsv = _write_tsv(
            tmp_path / f"bad_{abs(hash(bad_val))}.tsv",
            ["filename", "scan", "annotation", "charge"],
            [["MSV000080001/peak/r1.mzML", bad_val, "PEP", "2"]],
        )
        with pytest.raises(ValueError, match="Invalid scan value"):
            combine_metadata_tsvs([bad_tsv], tmp_path / "bad_out.tsv")

    # Simulated runtime pa.ArrowInvalid during Pass 1 falls back cleanly
    # to csv.reader without duplicating or dropping rows.
    tsv_1 = _write_tsv(
        tmp_path / "arrow_fb1.tsv",
        ["filename", "scan", "annotation", "charge"],
        [
            ["MSV000080001/peak/r1.mzML", "1", "PEPA", "2"],
            ["MSV000080001/peak/r1.mzML", "2", "CONFA", "2"],
        ],
    )
    tsv_2 = _write_tsv(
        tmp_path / "arrow_fb2.tsv",
        ["filename", "scan", "annotation", "charge"],
        [
            ["MSV000080001/peak/r1.mzML", "1", "PEPA", "2"],
            ["MSV000080001/peak/r1.mzML", "2", "CONFB", "2"],
            ["MSV000080001/peak/r1.mzML", "3", "PEPC", "3"],
        ],
    )

    def _boom_open_csv(*_args, **_kwargs):
        raise pa.ArrowInvalid("simulated arrow parse failure")

    monkeypatch.setattr(pacsv, "open_csv", _boom_open_csv)
    out_fb = tmp_path / "arrow_fb_out.tsv"
    rep = combine_metadata_tsvs([tsv_1, tsv_2], out_fb)
    assert rep.retained_rows == 2
    assert rep.exact_duplicate_rows_dropped == 1
    assert rep.conflicting_scans_dropped == 1
    assert rep.conflicting_rows_dropped == 2
    _, rows = _read_tsv(out_fb)
    assert {tuple(r) for r in rows} == {
        ("MSV000080001/peak/r1.mzML", "1", "PEPA", "2"),
        ("MSV000080001/peak/r1.mzML", "3", "PEPC", "3"),
    }
