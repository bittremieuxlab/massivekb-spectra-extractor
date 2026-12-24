"""Tests for MS2 and flanking MS1 spectrum extraction."""

from __future__ import annotations

import base64
import struct
import zlib
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from conftest import SyntheticSpectrum, write_mzml, write_mzxml

from massivekb_extractor.ms_extract import (
    MS1SelectionConfig,
    ScanLookupError,
    TargetPSM,
    _parse_optional_int,
    extract_run_spectra,
    format_ms1_flanking_scans_provenance,
    format_ms1_rt_window_provenance,
    iter_run_spectra,
    load_group_psms,
    parse_ms1_flanking_scans,
    parse_ms1_rt_window,
)


def _standard_dda_spectra() -> list[SyntheticSpectrum]:
    """Build a realistic DDA run: 5 MS1s interleaved with MS2 scans.

    Scan timeline (seconds):
    - scan=1  MS1 @ 10.0s (profile)
    - scan=2  MS2 @ 12.0s (parent scan=1)
    - scan=3  MS1 @ 20.0s (profile)
    - scan=4  MS2 @ 22.0s (parent scan=3)  <- target 1
    - scan=5  MS2 @ 24.0s (parent scan=3)  <- target 2 (shared MS1s)
    - scan=6  MS1 @ 30.0s (centroid)
    - scan=7  MS2 @ 32.0s (parent scan=6)
    - scan=8  MS1 @ 45.0s (centroid)
    - scan=9  MS1 @ 90.0s (centroid)
    """
    tid = "controllerType=0 controllerNumber=1 scan="
    return [
        SyntheticSpectrum(
            f"{tid}1",
            1,
            10.0,
            mzs=(400.0, 500.0),
            intensities=(100.0, 200.0),
            representation="profile",
        ),
        SyntheticSpectrum(
            f"{tid}2",
            2,
            12.0,
            precursor_ref=f"{tid}1",
            precursor_mz=401.2,
            precursor_charge=2,
        ),
        SyntheticSpectrum(
            f"{tid}3",
            1,
            20.0,
            mzs=(450.0, 550.0),
            intensities=(300.0, 400.0),
            representation="profile",
        ),
        SyntheticSpectrum(
            f"{tid}4",
            2,
            22.0,
            mzs=(150.123456, 250.654321),
            intensities=(50.5, 900.25),
            precursor_ref=f"{tid}3",
            precursor_mz=500.25,
            precursor_charge=2,
            precursor_intensity=1e5,
            iso_target=500.3,
            iso_lower=0.7,
            iso_upper=0.7,
            collision_energy=28.0,
            dissociation="HCD",
        ),
        SyntheticSpectrum(
            f"{tid}5",
            2,
            24.0,
            mzs=(180.5, 310.7),
            intensities=(75.0, 420.0),
            precursor_ref=f"{tid}3",
            precursor_mz=550.3,
            precursor_charge=3,
        ),
        SyntheticSpectrum(
            f"{tid}6",
            1,
            30.0,
            mzs=(455.0, 555.0),
            intensities=(250.0, 350.0),
            representation="centroid",
        ),
        SyntheticSpectrum(
            f"{tid}7",
            2,
            32.0,
            precursor_ref=f"{tid}6",
            precursor_mz=600.4,
            precursor_charge=2,
        ),
        SyntheticSpectrum(
            f"{tid}8",
            1,
            45.0,
            mzs=(460.0,),
            intensities=(150.0,),
            representation="centroid",
        ),
        SyntheticSpectrum(
            f"{tid}9",
            1,
            90.0,
            mzs=(470.0,),
            intensities=(120.0,),
            representation="centroid",
        ),
    ]


@pytest.mark.parametrize("indexed", [False, True])
def test_extract_ms2_only_preserves_metadata_and_precision(
    tmp_path: Path, indexed: bool
) -> None:
    mzml_path = write_mzml(
        tmp_path / "run.mzML", _standard_dda_spectra(), indexed=indexed
    )
    psms = [TargetPSM(scan=4, annotation="PEPT[+79.966]IDE", charge=2)]

    records = extract_run_spectra(
        mzml_path,
        run_id="MSV000080001/ccms_peak/run.mzML",
        target_psms=psms,
        ms1_config=MS1SelectionConfig(),
    )

    assert len(records) == 1
    rec = records[0]
    assert rec.spectrum_index == 0
    assert rec.dataset_id == "MSV000080001"
    assert rec.run_id == "MSV000080001/ccms_peak/run.mzML"
    assert rec.source_file == "run.mzML"
    assert rec.scan_number == 4
    assert rec.usi == "mzspec:MSV000080001:run.mzML:scan:4"
    assert rec.ms_level == 2
    assert rec.retention_time_sec == pytest.approx(22.0)
    assert rec.polarity == 1
    assert rec.spectrum_representation == "centroid"
    assert rec.precursor_spectrum_index is None
    assert rec.precursor_native_id == (
        "controllerType=0 controllerNumber=1 scan=3"
    )
    assert rec.precursor_mz == pytest.approx(500.25)
    assert rec.precursor_charge == 2
    assert rec.precursor_intensity == pytest.approx(1e5)
    assert rec.isolation_window_target_mz == pytest.approx(500.3)
    assert rec.isolation_window_lower_offset == pytest.approx(0.7)
    assert rec.isolation_window_upper_offset == pytest.approx(0.7)
    assert rec.collision_energy == pytest.approx(28.0)
    assert (
        rec.dissociation_method == "beam-type collision-induced dissociation"
    )
    assert rec.annotation == "PEPT[+79.966]IDE"
    assert rec.psm_charge == 2
    assert rec.mz_array.dtype == np.float64
    assert rec.intensity_array.dtype == np.float32
    np.testing.assert_allclose(rec.mz_array, [150.123456, 250.654321])
    np.testing.assert_allclose(rec.intensity_array, [50.5, 900.25])


def test_extract_flanking_ms1_by_scan_count_deduplicates_and_links(
    tmp_path: Path,
) -> None:
    mzml_path = write_mzml(tmp_path / "run.mzML", _standard_dda_spectra())
    psms = [
        TargetPSM(scan=4, annotation="PEPTIDE", charge=2),
        TargetPSM(scan=5, annotation="ACDEFGH", charge=3),
    ]

    records = extract_run_spectra(
        mzml_path,
        run_id="MSV000080001/ccms_peak/run.mzML",
        target_psms=psms,
        ms1_config=MS1SelectionConfig(flanking_scans=1),
    )

    # Flanking 1 on each side of scan 4 and 5 -> MS1 scan 3 & 6.
    # Deduplicated: scans 3, 4, 5, 6 in acquisition order.
    assert [r.scan_number for r in records] == [3, 4, 5, 6]
    assert [r.ms_level for r in records] == [1, 2, 2, 1]
    assert [r.spectrum_index for r in records] == [0, 1, 2, 3]
    # Both MS2s link to scan 3 (index 0).
    assert records[0].annotation is None
    assert records[0].spectrum_representation == "profile"
    assert records[1].precursor_spectrum_index == 0
    assert records[2].precursor_spectrum_index == 0
    assert records[3].precursor_spectrum_index is None


def test_extract_flanking_ms1_by_rt_window_and_combined_cap(
    tmp_path: Path,
) -> None:
    mzml_path = write_mzml(tmp_path / "run.mzML", _standard_dda_spectra())
    psms = [TargetPSM(scan=4, annotation="PEPTIDE", charge=2)]

    # RT window +/-25s around scan=4 (RT=22s) -> MS1 scans 1, 3, 6, 8.
    rt_only = extract_run_spectra(
        mzml_path,
        run_id="MSV000080001/run.mzML",
        target_psms=psms,
        ms1_config=MS1SelectionConfig(rt_window_sec=25.0),
    )
    assert [r.scan_number for r in rt_only] == [1, 3, 4, 6, 8]
    ms2_rec = next(r for r in rt_only if r.ms_level == 2)
    assert ms2_rec.precursor_spectrum_index == 1  # scan=3 is at index 1

    # Combined flanking_scans=1 + rt_window_sec=25.0 caps to 1/side.
    capped = extract_run_spectra(
        mzml_path,
        run_id="MSV000080001/run.mzML",
        target_psms=psms,
        ms1_config=MS1SelectionConfig(flanking_scans=1, rt_window_sec=25.0),
    )
    assert [r.scan_number for r in capped] == [3, 4, 6]

    # Tight RT window +/-5s around RT=22s -> [17, 27s]: only MS1 scan 3.
    tight = extract_run_spectra(
        mzml_path,
        run_id="MSV000080001/run.mzML",
        target_psms=psms,
        ms1_config=MS1SelectionConfig(flanking_scans=3, rt_window_sec=5.0),
    )
    assert [r.scan_number for r in tight] == [3, 4]


def test_extract_handles_chimeric_duplicate_ms2_and_ms2_only_file(
    tmp_path: Path,
) -> None:
    # MS2-only file (no MS1 spectra at all).
    spectra = [
        SyntheticSpectrum(
            "scan=10",
            2,
            1.5,
            rt_unit="minute",
            precursor_mz=412.5,
            precursor_charge=None,
            possible_charge=None,
            mzs=(),
            intensities=(),  # empty spectrum edge case
        ),
    ]
    mzml_path = write_mzml(tmp_path / "ms2only.MZML", spectra)
    psms = [
        TargetPSM(scan=10, annotation="PEPTIDEA", charge=2),
        TargetPSM(scan=10, annotation="PEPTIDEB", charge=3),
    ]

    records = extract_run_spectra(
        mzml_path,
        run_id="MSV000080002/ms2only.MZML",
        target_psms=psms,
        ms1_config=MS1SelectionConfig(flanking_scans=2, rt_window_sec=30.0),
    )

    assert len(records) == 2
    assert [r.annotation for r in records] == ["PEPTIDEA", "PEPTIDEB"]
    assert [r.precursor_charge for r in records] == [2, 3]
    assert all(r.retention_time_sec == pytest.approx(90.0) for r in records)
    assert all(r.precursor_spectrum_index is None for r in records)
    assert all(len(r.mz_array) == 0 for r in records)


def test_extract_supports_vendor_native_ids_and_gzip(tmp_path: Path) -> None:
    # Waters-style function=1 (MS1) and function=2 (MS2) sharing scan=5,
    # plus gzipped mzML.
    waters = [
        SyntheticSpectrum("function=1 process=0 scan=5", 1, 10.0),
        SyntheticSpectrum(
            "function=2 process=0 scan=5",
            2,
            11.0,
            iso_target=510.2,  # missing selectedIonList fallback!
        ),
        SyntheticSpectrum("function=1 process=0 scan=6", 1, 15.0),
    ]
    gz_path = write_mzml(tmp_path / "waters.mzML.gz", waters, gzipped=True)
    recs = extract_run_spectra(
        gz_path,
        run_id="MSV000080003/waters.mzML.gz",
        target_psms=[TargetPSM(scan=5, annotation="WPEPTIDE", charge=2)],
        ms1_config=MS1SelectionConfig(flanking_scans=1),
    )
    assert [r.ms_level for r in recs] == [1, 2, 1]
    assert recs[1].native_id == "function=2 process=0 scan=5"
    assert recs[1].precursor_mz == pytest.approx(510.2)
    assert recs[1].precursor_spectrum_index == 0

    # Sciex/WIFF without scan= token -> 1-based sequential fallback.
    wiff = [
        SyntheticSpectrum("sample=1 period=1 cycle=1 experiment=1", 1, 5.0),
        SyntheticSpectrum(
            "sample=1 period=1 cycle=1 experiment=2",
            2,
            6.0,
            precursor_mz=620.3,
            possible_charge=3,
        ),
    ]
    wiff_path = write_mzml(tmp_path / "wiff.mzML", wiff)
    w_recs = extract_run_spectra(
        wiff_path,
        run_id="MSV000080004/wiff.mzML",
        target_psms=[TargetPSM(scan=2, annotation="SCIEXPEP", charge=2)],
        ms1_config=MS1SelectionConfig(flanking_scans=1),
    )
    assert [r.ms_level for r in w_recs] == [1, 2]
    assert w_recs[1].precursor_charge == 3
    assert w_recs[1].precursor_spectrum_index == 0


def test_extract_mzxml_and_mzxml_gz_with_rt_units_and_ms1(
    tmp_path: Path,
) -> None:
    spectra = [
        SyntheticSpectrum(
            "1",
            1,
            60.0,
            rt_unit="second",
            scan_num=1,
            mzs=(300.0, 400.0),
            intensities=(500.0, 600.0),
        ),
        SyntheticSpectrum(
            "2",
            2,
            1.25,
            rt_unit="minute",
            scan_num=2,
            precursor_ref="1",
            precursor_mz=400.2,
            precursor_charge=2,
            precursor_intensity=9000.0,
            iso_lower=1.0,
            iso_upper=1.0,
            dissociation="HCD",
            mzs=(120.5, 220.5),
            intensities=(40.0, 80.0),
        ),
        SyntheticSpectrum(
            "3",
            1,
            90.0,
            rt_unit="second",
            scan_num=3,
            mzs=(310.0,),
            intensities=(510.0,),
        ),
    ]
    mzxml_path = write_mzxml(tmp_path / "run.mzXML.gz", spectra, gzipped=True)

    records = extract_run_spectra(
        mzxml_path,
        run_id="MSV000080620/ccms_peak/run.mzXML.gz",
        target_psms=[TargetPSM(scan=2, annotation="XMLPEP", charge=2)],
        ms1_config=MS1SelectionConfig(flanking_scans=1),
    )

    assert [r.scan_number for r in records] == [1, 2, 3]
    assert [r.retention_time_sec for r in records] == pytest.approx(
        [60.0, 75.0, 90.0]
    )
    assert records[1].precursor_spectrum_index == 0
    assert records[1].precursor_mz == pytest.approx(400.2)
    assert records[1].isolation_window_lower_offset == pytest.approx(1.0)
    assert records[1].dissociation_method == "HCD"


def test_extract_handles_rt_units_and_missing_scan_error(
    tmp_path: Path,
) -> None:
    spectra = [
        SyntheticSpectrum(
            "scanId=7",
            2,
            1500.0,
            rt_unit="millisecond",
            precursor_mz=500.0,
            precursor_charge=2,
        ),
        SyntheticSpectrum(
            "scanId=8",
            2,
            None,
            precursor_mz=510.0,
            precursor_charge=2,
        ),
    ]
    mzml_path = write_mzml(tmp_path / "agilent.mzML", spectra)
    recs = extract_run_spectra(
        mzml_path,
        run_id="MSV000080005/agilent.mzML",
        target_psms=[
            TargetPSM(scan=7, annotation="MSPEP", charge=2),
            TargetPSM(scan=8, annotation="NORTPEP", charge=2),
        ],
    )
    assert recs[0].retention_time_sec == pytest.approx(1.5)
    assert recs[1].retention_time_sec is None

    with pytest.raises(ScanLookupError, match="999"):
        extract_run_spectra(
            mzml_path,
            run_id="MSV000080005/agilent.mzML",
            target_psms=[TargetPSM(scan=999, annotation="MISS", charge=2)],
        )


@pytest.mark.parametrize("indexed", [False, True])
def test_indexed_slice_and_streaming_paths_match_with_usi_subfolder(
    tmp_path: Path, indexed: bool
) -> None:
    mzml_path = write_mzml(
        tmp_path / "run.mzML", _standard_dda_spectra(), indexed=indexed
    )
    psms = [
        TargetPSM(scan=4, annotation="PEPTIDEA", charge=2),
        TargetPSM(scan=5, annotation="PEPTIDEB", charge=3),
    ]
    records = list(
        iter_run_spectra(
            mzml_path,
            run_id="MSV000085129/peak/CaCo01/QC_2.mzML",
            target_psms=psms,
            ms1_config=MS1SelectionConfig(flanking_scans=1, rt_window_sec=15),
            usi_ms_run="[peak/CaCo01]QC_2.mzML",
        )
    )
    assert [r.scan_number for r in records] == [3, 4, 5, 6]
    assert [r.ms_level for r in records] == [1, 2, 2, 1]
    assert records[1].precursor_spectrum_index == 0
    assert records[2].precursor_spectrum_index == 0
    assert (
        records[1].usi == "mzspec:MSV000085129:[peak/CaCo01]QC_2.mzML:scan:4"
    )


def test_load_group_psms_supports_custom_and_optional_columns(
    tmp_path: Path,
) -> None:
    tsv = tmp_path / "custom.tsv"
    tsv.write_text(
        "spectrum_file\tscan_num\nPXD000001/runA.mzML\t42\n",
        encoding="utf-8",
    )
    fname, psms = load_group_psms(
        tsv,
        filename_column="spectrum_file",
        scan_column="scan_num",
        annotation_column="annotation",
        charge_column="charge",
    )
    assert fname == "PXD000001/runA.mzML"
    assert psms == [TargetPSM(scan=42, annotation=None, charge=None)]


def _enc_f64(vals: tuple[float, ...]) -> str:
    raw = zlib.compress(struct.pack(f"<{len(vals)}d", *vals))
    return base64.b64encode(raw).decode("ascii")


def test_indexed_mzml_resolves_referenceable_param_group_ms_level(
    tmp_path: Path,
) -> None:
    mz_b64 = _enc_f64((150.1, 250.2))
    int_b64 = _enc_f64((50.0, 80.0))
    header = (
        '<?xml version="1.0" encoding="utf-8"?>\n'
        '<indexedmzML xmlns="http://psi.hupo.org/ms/mzml">\n'
        '<mzML xmlns="http://psi.hupo.org/ms/mzml" version="1.1.0">\n'
        '  <referenceableParamGroupList count="1">\n'
        '    <referenceableParamGroup id="ms2Group">\n'
        '      <cvParam cvRef="MS" accession="MS:1000511" '
        'name="ms level" value="2"/>\n'
        '      <cvParam cvRef="MS" accession="MS:1000127" '
        'name="centroid spectrum"/>\n'
        "    </referenceableParamGroup>\n"
        "  </referenceableParamGroupList>\n"
        '  <run id="ref_test">\n'
        '    <spectrumList count="3">\n'
    )
    bin_block = (
        '        <binaryDataArrayList count="2">\n'
        "          <binaryDataArray>"
        '<cvParam cvRef="MS" accession="MS:1000523" name="64-bit float"/>'
        '<cvParam cvRef="MS" accession="MS:1000574" name="zlib compression"/>'
        '<cvParam cvRef="MS" accession="MS:1000514" name="m/z array"/>'
        f"<binary>{mz_b64}</binary></binaryDataArray>\n"
        "          <binaryDataArray>"
        '<cvParam cvRef="MS" accession="MS:1000523" name="64-bit float"/>'
        '<cvParam cvRef="MS" accession="MS:1000574" name="zlib compression"/>'
        '<cvParam cvRef="MS" accession="MS:1000515" name="intensity array"/>'
        f"<binary>{int_b64}</binary></binaryDataArray>\n"
        "        </binaryDataArrayList>\n"
        "      </spectrum>\n"
    )
    s1 = (
        '      <spectrum index="0" id="scan=1" defaultArrayLength="2">\n'
        '        <cvParam cvRef="MS" accession="MS:1000511" '
        'name="ms level" value="1"/>\n'
        '        <scanList count="1"><scan>'
        '<cvParam cvRef="MS" accession="MS:1000016" name="scan start time" '
        'value="1.0" unitCvRef="MS" unitAccession="MS:1000038"/>'
        "</scan></scanList>\n" + bin_block
    )
    s2 = (
        '      <spectrum index="1" id="scan=2" defaultArrayLength="2">\n'
        '        <referenceableParamGroupRef ref="ms2Group"/>\n'
        '        <scanList count="1"><scan>'
        '<cvParam cvRef="MS" accession="MS:1000016" name="scan start time" '
        'value="62.0" unitName="Second"/>'
        "</scan></scanList>\n" + bin_block
    )
    s3 = (
        '      <spectrum index="2" id="scan=3" defaultArrayLength="2">\n'
        '        <cvParam cvRef="MS" accession="MS:1000511" '
        'name="ms level" value="2"/>\n'
        '        <scanList count="1"><scan>'
        '<cvParam cvRef="MS" accession="MS:1000016" name="scan start time" '
        'value="65.0" unitName="Second"/>'
        "</scan></scanList>\n"
        '        <precursorList count="1"><precursor>\n'
        "          <activation>\n"
        '            <cvParam cvRef="MS" accession="MS:1000509" '
        'name="activation energy"/>\n'
        '            <cvParam cvRef="MS" accession="MS:1000422" '
        'name="beam-type collision-induced dissociation"/>\n'
        '            <cvParam cvRef="MS" accession="MS:1000138" '
        'name="normalized collision energy" value="30.0"/>\n'
        "          </activation>\n"
        "        </precursor></precursorList>\n" + bin_block
    )
    footer = "    </spectrumList>\n  </run>\n</mzML>\n"
    o1 = len(header.encode())
    o2 = o1 + len(s1.encode())
    o3 = o2 + len(s2.encode())
    ioff = o3 + len(s3.encode()) + len(footer.encode())
    # Single-quoted index and reordered <offset> attributes.
    idx = (
        "  <indexList count='1'><index name='spectrum'>\n"
        f"    <offset scanTime='60' idRef='scan=1'>{o1}</offset>\n"
        f"    <offset scanTime='62' idRef='scan=2'>{o2}</offset>\n"
        f"    <offset scanTime='65' idRef='scan=3'>{o3}</offset>\n"
        "  </index></indexList>\n"
        f"  <indexListOffset>{ioff}</indexListOffset>\n"
        "</indexedmzML>\n"
    )
    mzml_path = tmp_path / "ref_group.mzML"
    mzml_path.write_bytes((header + s1 + s2 + s3 + footer + idx).encode())

    recs = extract_run_spectra(
        mzml_path,
        run_id="MSV000080001/ref_group.mzML",
        target_psms=[TargetPSM(scan=3, annotation="PEPTIDE", charge=2)],
        ms1_config=MS1SelectionConfig(flanking_scans=1),
    )
    # Scan 2 is MS2 via referenceableParamGroupRef -> must pick scan 1 (MS1).
    assert [(r.scan_number, r.ms_level) for r in recs] == [(1, 1), (3, 2)]
    assert recs[0].retention_time_sec == pytest.approx(60.0)
    assert recs[1].retention_time_sec == pytest.approx(65.0)
    assert recs[1].precursor_spectrum_index == 0
    assert recs[1].dissociation_accession == "MS:1000422"
    assert recs[1].collision_energy is None
    assert recs[1].normalized_collision_energy == pytest.approx(30.0)


def test_parse_optional_int_and_streaming_ms1_pruning_without_rt(
    tmp_path: Path,
) -> None:
    assert _parse_optional_int("inf") is None
    assert _parse_optional_int("-inf") is None
    assert _parse_optional_int("nan") is None
    assert _parse_optional_int("1.5") is None
    assert _parse_optional_int("42.0") == 42

    spectra: list[SyntheticSpectrum] = [
        SyntheticSpectrum(f"scan={i}", 1, None) for i in range(1, 51)
    ]
    spectra.append(
        SyntheticSpectrum(
            "scan=51",
            2,
            100.0,
            precursor_mz=500.0,
            precursor_charge=2,
        )
    )
    mzml_path = write_mzml(tmp_path / "no_rt_ms1.mzML", spectra, indexed=False)
    recs = extract_run_spectra(
        mzml_path,
        run_id="MSV000080001/no_rt_ms1.mzML",
        target_psms=[TargetPSM(scan=51, annotation="NORT", charge=2)],
        ms1_config=MS1SelectionConfig(flanking_scans=1, rt_window_sec=10.0),
    )
    assert [r.scan_number for r in recs] == [50, 51]
    assert recs[1].precursor_spectrum_index == 0


def test_indexed_mzml_falls_back_to_streaming_on_bad_offset_or_ns(
    tmp_path: Path,
) -> None:
    mz_b64 = _enc_f64((150.1, 250.2))
    int_b64 = _enc_f64((50.0, 80.0))
    header = (
        '<?xml version="1.0" encoding="utf-8"?>\n'
        '<indexedmzML xmlns="http://psi.hupo.org/ms/mzml">\n'
        '<mzML xmlns="http://psi.hupo.org/ms/mzml" '
        'xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance" '
        'version="1.1.0">\n'
        '  <run id="r"><spectrumList count="1">\n'
    )
    spec = (
        '<spectrum index="0" id="scan=1" xsi:nil="false" '
        'defaultArrayLength="2">'
        '<cvParam cvRef="MS" accession="MS:1000511" name="ms level" '
        'value="2"/>'
        '<binaryDataArrayList count="2">'
        '<binaryDataArray><cvParam cvRef="MS" accession="MS:1000523" '
        'name="64-bit float"/>'
        '<cvParam cvRef="MS" accession="MS:1000574" '
        'name="zlib compression"/>'
        '<cvParam cvRef="MS" accession="MS:1000514" name="m/z array"/>'
        f"<binary>{mz_b64}</binary></binaryDataArray>"
        '<binaryDataArray><cvParam cvRef="MS" accession="MS:1000523" '
        'name="64-bit float"/>'
        '<cvParam cvRef="MS" accession="MS:1000574" '
        'name="zlib compression"/>'
        '<cvParam cvRef="MS" accession="MS:1000515" name="intensity array"/>'
        f"<binary>{int_b64}</binary></binaryDataArray>"
        "</binaryDataArrayList></spectrum>\n"
    )
    footer = "</spectrumList></run></mzML>\n"
    o1 = len(header.encode())
    ioff = o1 + len(spec.encode()) + len(footer.encode())

    # Case 1: valid offset, but spectrum uses root-declared xsi prefix.
    ns_path = tmp_path / "ns_prefix.mzML"
    idx_ok = (
        '<indexList count="1"><index name="spectrum">'
        f'<offset idRef="scan=1">{o1}</offset></index></indexList>'
        f"<indexListOffset>{ioff}</indexListOffset></indexedmzML>\n"
    )
    ns_path.write_bytes((header + spec + footer + idx_ok).encode())
    ns_recs = extract_run_spectra(
        ns_path, "MSV000080001/ns.mzML", [TargetPSM(scan=1)]
    )
    assert len(ns_recs) == 1
    assert ns_recs[0].scan_number == 1

    # Case 2: offset shifted into middle of <spectrum> tag.
    bad_off_path = tmp_path / "bad_offset.mzML"
    idx_bad = (
        '<indexList count="1"><index name="spectrum">'
        f'<offset idRef="scan=1">{o1 + 3}</offset></index></indexList>'
        f"<indexListOffset>{ioff}</indexListOffset></indexedmzML>\n"
    )
    bad_off_path.write_bytes((header + spec + footer + idx_bad).encode())
    bad_recs = extract_run_spectra(
        bad_off_path, "MSV000080001/bad_off.mzML", [TargetPSM(scan=1)]
    )
    assert len(bad_recs) == 1
    assert bad_recs[0].scan_number == 1


def test_streaming_deduplicates_multifunction_ms2_scan_numbers(
    tmp_path: Path,
) -> None:
    spectra = [
        SyntheticSpectrum("function=1 process=0 scan=5", 1, 10.0),
        SyntheticSpectrum(
            "function=2 process=0 scan=5",
            2,
            11.0,
            precursor_mz=500.0,
            precursor_charge=2,
        ),
        SyntheticSpectrum(
            "function=3 process=0 scan=5",
            2,
            12.0,
            precursor_mz=600.0,
            precursor_charge=3,
        ),
        SyntheticSpectrum(
            "function=2 process=0 scan=6",
            2,
            13.0,
            precursor_mz=650.0,
            precursor_charge=2,
        ),
    ]
    unidx = write_mzml(tmp_path / "multi.mzML", spectra, indexed=False)
    recs = extract_run_spectra(
        unidx,
        run_id="MSV000080001/multi.mzML",
        target_psms=[
            TargetPSM(scan=5, annotation="PEPTIDE", charge=2),
            TargetPSM(scan=6, annotation="PEPTIDE2", charge=2),
        ],
    )
    assert [r.native_id for r in recs] == [
        "function=2 process=0 scan=5",
        "function=2 process=0 scan=6",
    ]


def test_parse_ms1_window_specs_and_config_validation() -> None:
    assert parse_ms1_flanking_scans(0) == (0, 0)
    assert parse_ms1_flanking_scans("0") == (0, 0)
    assert parse_ms1_flanking_scans("0,0") == (0, 0)
    assert parse_ms1_flanking_scans(2) == (2, 2)
    assert parse_ms1_flanking_scans("1,0") == (1, 0)
    assert parse_ms1_flanking_scans(" 2 : 1 ") == (2, 1)
    assert parse_ms1_flanking_scans("0/3") == (0, 3)
    assert parse_ms1_flanking_scans((1, 0)) == (1, 0)

    bad_flanks: tuple[Any, ...] = (
        True,
        -1,
        1.5,
        "1.5",
        "-1,0",
        "1,",
        ",1",
        "1,2,3",
        "",
        (1, -1),
        (True, 0),
    )
    for bad_flank in bad_flanks:
        with pytest.raises(ValueError):
            parse_ms1_flanking_scans(bad_flank)

    assert parse_ms1_rt_window(None) is None
    assert parse_ms1_rt_window(0) == (0.0, 0.0)
    assert parse_ms1_rt_window("0,0") == (0.0, 0.0)
    assert parse_ms1_rt_window(30) == (30.0, 30.0)
    assert parse_ms1_rt_window("30,0") == (30.0, 0.0)
    assert parse_ms1_rt_window("0:15.5") == (0.0, 15.5)
    assert parse_ms1_rt_window("10/5") == (10.0, 5.0)
    assert parse_ms1_rt_window((25.0, 0.0)) == (25.0, 0.0)

    bad_rts: tuple[Any, ...] = (
        False,
        -1.0,
        "nan",
        "inf,0",
        "-5,10",
        "1,2,3",
        "",
        (1.0, float("inf")),
        (True, 0.0),
    )
    for bad_rt in bad_rts:
        with pytest.raises(ValueError):
            parse_ms1_rt_window(bad_rt)

    assert format_ms1_flanking_scans_provenance((0, 0)) == 0
    assert format_ms1_flanking_scans_provenance((1, 1)) == 1
    assert format_ms1_flanking_scans_provenance((1, 0)) == "1,0"
    assert format_ms1_rt_window_provenance((30.0, 30.0)) == 30.0
    assert format_ms1_rt_window_provenance((30.0, 0.0)) == "30,0"
    assert format_ms1_rt_window_provenance((0.0, 15.5)) == "0,15.5"

    cfg_default = MS1SelectionConfig()
    assert cfg_default == MS1SelectionConfig(flanking_scans=0)
    assert cfg_default == MS1SelectionConfig(flanking_scans="0,0")
    assert cfg_default == MS1SelectionConfig(rt_window_sec="0,0")
    assert cfg_default.enabled is False
    assert cfg_default.before_enabled is False
    assert cfg_default.after_enabled is False

    cfg_parent = MS1SelectionConfig(flanking_scans="1,0")
    assert cfg_parent.flanking_before == 1
    assert cfg_parent.flanking_after == 0
    assert cfg_parent.before_enabled is True
    assert cfg_parent.after_enabled is False
    assert cfg_parent.effective_flanking_before == 1
    assert cfg_parent.effective_flanking_after == 0

    cfg_rt_before = MS1SelectionConfig(rt_window_sec="30,0")
    assert cfg_rt_before.before_enabled is True
    assert cfg_rt_before.after_enabled is False
    assert cfg_rt_before.effective_flanking_before is None
    assert cfg_rt_before.effective_rt_before_sec == pytest.approx(30.0)
    assert cfg_rt_before.effective_rt_after_sec is None

    cfg_both = MS1SelectionConfig(flanking_scans="2,0", rt_window_sec=30.0)
    assert cfg_both.before_enabled is True
    assert cfg_both.after_enabled is False
    assert cfg_both.effective_flanking_before == 2
    assert cfg_both.effective_flanking_after == 0
    assert cfg_both.effective_rt_before_sec == pytest.approx(30.0)

    with pytest.raises(ValueError, match="overlapping"):
        MS1SelectionConfig(flanking_scans="2,0", rt_window_sec="0,30")
    with pytest.raises(ValueError, match="overlapping"):
        MS1SelectionConfig(flanking_scans="0,1", rt_window_sec="10,0")


@pytest.mark.parametrize("indexed", [False, True])
def test_extract_asymmetric_ms1_and_no_ms1_indexed_and_streaming_parity(
    tmp_path: Path, indexed: bool
) -> None:
    mzml_path = write_mzml(
        tmp_path / "run.mzML", _standard_dda_spectra(), indexed=indexed
    )
    psms = [TargetPSM(scan=4, annotation="PEPTIDE", charge=2)]
    run_id = "MSV000080001/ccms_peak/run.mzML"
    expected_ref = "controllerType=0 controllerNumber=1 scan=3"

    for no_ms1_cfg in (
        MS1SelectionConfig(flanking_scans="0,0"),
        MS1SelectionConfig(rt_window_sec="0,0"),
        MS1SelectionConfig(flanking_scans="0,0", rt_window_sec="0"),
    ):
        recs = extract_run_spectra(
            mzml_path, run_id=run_id, target_psms=psms, ms1_config=no_ms1_cfg
        )
        assert [r.scan_number for r in recs] == [4]
        assert recs[0].precursor_spectrum_index is None
        assert recs[0].precursor_native_id == expected_ref

    cases: list[tuple[MS1SelectionConfig, list[int], int | None]] = [
        (MS1SelectionConfig(flanking_scans="1,0"), [3, 4], 0),
        (MS1SelectionConfig(flanking_scans="2,0"), [1, 3, 4], 1),
        (MS1SelectionConfig(flanking_scans="0,1"), [4, 6], None),
        (MS1SelectionConfig(flanking_scans="2,1"), [1, 3, 4, 6], 1),
        (MS1SelectionConfig(rt_window_sec="25,0"), [1, 3, 4], 1),
        (MS1SelectionConfig(rt_window_sec="0,10"), [4, 6], None),
        (
            MS1SelectionConfig(flanking_scans="2,0", rt_window_sec=30.0),
            [1, 3, 4],
            1,
        ),
        (
            MS1SelectionConfig(flanking_scans=2, rt_window_sec="30,0"),
            [1, 3, 4],
            1,
        ),
        (
            MS1SelectionConfig(flanking_scans="2,1", rt_window_sec="5,25"),
            [3, 4, 6],
            0,
        ),
    ]
    for cfg, expected_scans, expected_prec_idx in cases:
        recs = extract_run_spectra(
            mzml_path, run_id=run_id, target_psms=psms, ms1_config=cfg
        )
        assert [r.scan_number for r in recs] == expected_scans
        ms2 = next(r for r in recs if r.ms_level == 2)
        assert ms2.precursor_spectrum_index == expected_prec_idx
        assert ms2.precursor_native_id == expected_ref


@pytest.mark.parametrize("indexed", [False, True])
def test_extract_non_adjacent_parent_ms1_counts_toward_before_budget(
    tmp_path: Path, indexed: bool
) -> None:
    spectra = [
        SyntheticSpectrum(
            "scan=1", 1, 10.0, mzs=(400.0,), intensities=(100.0,)
        ),
        SyntheticSpectrum(
            "scan=2", 1, 12.0, mzs=(410.0,), intensities=(110.0,)
        ),
        SyntheticSpectrum(
            "scan=3",
            2,
            14.0,
            precursor_ref="scan=1",
            precursor_mz=401.2,
            precursor_charge=2,
            mzs=(150.0,),
            intensities=(50.0,),
        ),
        SyntheticSpectrum(
            "scan=4", 1, 20.0, mzs=(420.0,), intensities=(120.0,)
        ),
    ]
    mzml_path = write_mzml(tmp_path / "non_adj.mzML", spectra, indexed=indexed)
    psms = [TargetPSM(scan=3, annotation="PEPTIDE", charge=2)]
    run_id = "MSV000080001/non_adj.mzML"

    recs_1_0 = extract_run_spectra(
        mzml_path,
        run_id=run_id,
        target_psms=psms,
        ms1_config=MS1SelectionConfig(flanking_scans="1,0"),
    )
    assert [r.scan_number for r in recs_1_0] == [1, 3]
    assert recs_1_0[1].precursor_spectrum_index == 0

    recs_2_0 = extract_run_spectra(
        mzml_path,
        run_id=run_id,
        target_psms=psms,
        ms1_config=MS1SelectionConfig(flanking_scans="2,0"),
    )
    assert [r.scan_number for r in recs_2_0] == [1, 2, 3]
    assert recs_2_0[2].precursor_spectrum_index == 0

    recs_0_1 = extract_run_spectra(
        mzml_path,
        run_id=run_id,
        target_psms=psms,
        ms1_config=MS1SelectionConfig(flanking_scans="0,1"),
    )
    assert [r.scan_number for r in recs_0_1] == [3, 4]
    assert recs_0_1[0].precursor_spectrum_index is None
    assert recs_0_1[0].precursor_native_id == "scan=1"


def test_streaming_parent_only_stops_early_and_mzxml_asymmetric(
    tmp_path: Path,
) -> None:
    xml_spectra = [
        SyntheticSpectrum(
            "1", 1, 10.0, scan_num=1, mzs=(400.0,), intensities=(100.0,)
        ),
        SyntheticSpectrum(
            "2",
            2,
            12.0,
            scan_num=2,
            precursor_ref="1",
            precursor_mz=401.2,
            precursor_charge=2,
            mzs=(150.0,),
            intensities=(50.0,),
        ),
        SyntheticSpectrum(
            "3", 1, 20.0, scan_num=3, mzs=(410.0,), intensities=(110.0,)
        ),
    ]
    mzxml_path = write_mzxml(
        tmp_path / "asym.mzXML.gz", xml_spectra, gzipped=True
    )
    xml_recs = extract_run_spectra(
        mzxml_path,
        run_id="MSV000080620/asym.mzXML.gz",
        target_psms=[TargetPSM(scan=2, annotation="XMLPEP", charge=2)],
        ms1_config=MS1SelectionConfig(flanking_scans="1,0"),
    )
    assert [r.scan_number for r in xml_recs] == [1, 2]
    assert xml_recs[1].precursor_spectrum_index == 0

    # Trailing MS1 with invalid RT unit raises if read past target MS2.
    unidx_spectra = [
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
            "scan=3",
            1,
            20.0,
            rt_unit="fortnight",
            mzs=(410.0,),
            intensities=(110.0,),
        ),
    ]
    unidx_path = write_mzml(
        tmp_path / "early_stop.mzML", unidx_spectra, indexed=False
    )
    early_recs = list(
        iter_run_spectra(
            unidx_path,
            run_id="MSV000080001/early_stop.mzML",
            target_psms=[TargetPSM(scan=2, annotation="EARLY", charge=2)],
            ms1_config=MS1SelectionConfig(flanking_scans="1,0"),
        )
    )
    assert [r.scan_number for r in early_recs] == [1, 2]
    assert early_recs[1].precursor_spectrum_index == 0


def test_mzxml_empty_nil_peaks_does_not_crash_streaming(
    tmp_path: Path,
) -> None:
    import base64
    import struct

    peaks_bin = base64.b64encode(
        struct.pack(">4f", 150.25, 100.0, 250.5, 200.0)
    ).decode("ascii")
    mzxml_text = (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        '<mzXML xmlns="http://sashimi.sourceforge.net/schema_revision/'
        'mzXML_3.2" xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance">\n'
        '  <msRun scanCount="3">\n'
        '    <scan num="1" msLevel="1" peaksCount="2" polarity="+" '
        'retentionTime="PT10.0S">\n'
        '      <peaks precision="32" byteOrder="network" '
        f'pairOrder="m/z-int">{peaks_bin}</peaks>\n'
        '      <scan num="2" msLevel="2" peaksCount="0" polarity="+" '
        'retentionTime="PT10.5S">\n'
        '        <precursorMz precursorScanNum="1" precursorCharge="2">'
        "500.0</precursorMz>\n"
        '        <peaks xsi:nil="true" compressionType="none" '
        'compressedLen="0" precision="32" byteOrder="network" '
        'contentType="m/z-int"/>\n'
        "      </scan>\n"
        '      <scan num="3" msLevel="2" peaksCount="2" polarity="+" '
        'retentionTime="PT11.0S">\n'
        '        <precursorMz precursorScanNum="1" precursorCharge="2">'
        "450.2</precursorMz>\n"
        '        <peaks precision="32" byteOrder="network" '
        f'pairOrder="m/z-int">{peaks_bin}</peaks>\n'
        "      </scan>\n"
        "    </scan>\n"
        "  </msRun>\n"
        "</mzXML>\n"
    )
    mzxml_path = tmp_path / "with_nil_peaks.mzXML"
    mzxml_path.write_text(mzxml_text, encoding="utf-8")

    # Extracting both an unrelated scan after a nil-peaks scan and the
    # empty nil-peaks scan itself must succeed without KeyError.
    recs = extract_run_spectra(
        mzxml_path,
        run_id="MSV000079514/with_nil_peaks.mzXML",
        target_psms=[
            TargetPSM(scan=2, annotation="EMPTYSCAN", charge=2),
            TargetPSM(scan=3, annotation="VALIDSCAN", charge=2),
        ],
        ms1_config=MS1SelectionConfig(flanking_scans=1),
    )
    assert [r.scan_number for r in recs] == [1, 2, 3]
    assert len(recs[1].mz_array) == 0
    assert len(recs[1].intensity_array) == 0
    assert len(recs[2].mz_array) == 2
    assert recs[2].precursor_spectrum_index == 0
