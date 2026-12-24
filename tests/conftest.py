"""Shared synthetic mzML/mzXML fixture helpers for pytest."""

from __future__ import annotations

import base64
import gzip
import hashlib
import json
import struct
import zipfile
import zlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from massivekb_extractor.ms_extract import SpectrumRecord


def make_test_record(
    *,
    spectrum_index: int,
    dataset_id: str | None,
    run_id: str,
    source_file: str,
    scan_number: int,
    ms_level: int,
    rt_sec: float | None,
    representation: str | None = "centroid",
    precursor_spectrum_index: int | None = None,
    precursor_mz: float | None = None,
    precursor_charge: int | None = None,
    annotation: str | None = None,
    mzs: list[float] | None = None,
    intensities: list[float] | None = None,
    dissociation_method: str | None = "HCD",
    dissociation_accession: str | None = "MS:1000422",
) -> SpectrumRecord:
    """Build a synthetic ``SpectrumRecord`` for unit tests."""
    mz_vals = [100.123456, 200.654321] if mzs is None else mzs
    int_vals = [500.5, 1200.25] if intensities is None else intensities
    usi = (
        f"mzspec:{dataset_id}:{source_file}:scan:{scan_number}"
        if dataset_id is not None
        else None
    )
    return SpectrumRecord(
        spectrum_index=spectrum_index,
        dataset_id=dataset_id,
        run_id=run_id,
        source_file=source_file,
        native_id=f"controllerType=0 controllerNumber=1 scan={scan_number}",
        scan_number=scan_number,
        usi=usi,
        ms_level=ms_level,
        retention_time_sec=rt_sec,
        polarity=1,
        spectrum_representation=representation,
        precursor_spectrum_index=precursor_spectrum_index,
        precursor_native_id=(
            "controllerType=0 controllerNumber=1 scan=1"
            if ms_level == 2
            else None
        ),
        precursor_mz=precursor_mz,
        precursor_charge=precursor_charge,
        precursor_intensity=10000.0 if ms_level == 2 else None,
        isolation_window_target_mz=precursor_mz,
        isolation_window_lower_offset=0.7 if ms_level == 2 else None,
        isolation_window_upper_offset=0.7 if ms_level == 2 else None,
        collision_energy=28.0 if ms_level == 2 else None,
        dissociation_method=dissociation_method if ms_level == 2 else None,
        dissociation_accession=(
            dissociation_accession if ms_level == 2 else None
        ),
        annotation=annotation,
        psm_charge=precursor_charge if ms_level == 2 else None,
        mz_array=np.asarray(mz_vals, dtype=np.float64),
        intensity_array=np.asarray(int_vals, dtype=np.float32),
    )


def verify_mzpeak_archive(
    path: Path,
) -> tuple[dict[str, Any], zipfile.ZipFile]:
    """Verify mzPeak ZIP_STORED layout, members, and SHA-512 digests."""
    zf = zipfile.ZipFile(path, "r")
    names = zf.namelist()
    assert "mzpeak_index.json" in names
    for info in zf.infolist():
        assert info.compress_type == zipfile.ZIP_STORED

    index_data: dict[str, Any] = json.loads(
        zf.read("mzpeak_index.json").decode("utf-8")
    )
    listed_names = {entry["name"] for entry in index_data["files"]}
    assert listed_names == set(names) - {"mzpeak_index.json"}
    for entry in index_data["files"]:
        raw = zf.read(entry["name"])
        assert entry["checksum"] == hashlib.sha512(raw).hexdigest()
        assert len(entry["checksum"]) == 128
    return index_data, zf


def read_dp_params(source: Path | dict[str, Any]) -> dict[str, object]:
    """Collect data_processing_method_list parameters by name."""
    if isinstance(source, Path):
        with zipfile.ZipFile(source, "r") as zf:
            index_doc: dict[str, Any] = json.loads(
                zf.read("mzpeak_index.json").decode("utf-8")
            )
    else:
        index_doc = source

    params: dict[str, object] = {}
    for dp in index_doc["metadata"].get("data_processing_method_list", []):
        for method in dp.get("methods", []):
            for param in method.get("parameters", []):
                name = param.get("name")
                if name is not None and "value" in param:
                    params[name] = param["value"]
    return params


@dataclass(frozen=True)
class SyntheticSpectrum:
    """Specification for a synthetic spectrum in mzML/mzXML fixtures."""

    native_id: str
    ms_level: int
    rt: float | None
    rt_unit: str = "second"
    mzs: tuple[float, ...] = (100.0, 200.0)
    intensities: tuple[float, ...] = (1000.0, 2000.0)
    polarity: int | None = 1
    representation: str | None = "centroid"
    precursor_ref: str | None = None
    precursor_mz: float | None = None
    precursor_charge: int | None = None
    precursor_intensity: float | None = None
    iso_target: float | None = None
    iso_lower: float | None = None
    iso_upper: float | None = None
    collision_energy: float | None = None
    dissociation: str | None = None
    possible_charge: int | None = None
    scan_num: int | None = None


def _encode_mzml_f64(values: tuple[float, ...], compress: bool = True) -> str:
    raw = struct.pack(f"<{len(values)}d", *values) if values else b""
    if compress and raw:
        raw = zlib.compress(raw)
    return base64.b64encode(raw).decode("ascii")


def _encode_mzxml_peaks(
    mzs: tuple[float, ...],
    intensities: tuple[float, ...],
) -> str:
    interleaved: list[float] = []
    for mz, inten in zip(mzs, intensities, strict=True):
        interleaved.extend((mz, inten))
    raw = (
        struct.pack(f">{len(interleaved)}f", *interleaved)
        if interleaved
        else b""
    )
    return base64.b64encode(raw).decode("ascii")


def build_mzml_bytes(
    spectra: list[SyntheticSpectrum],
    indexed: bool = False,
) -> bytes:
    """Render synthetic spectra as valid mzML/indexedmzML XML bytes."""
    lines = [
        '<?xml version="1.0" encoding="utf-8"?>',
    ]
    if indexed:
        lines.append('<indexedmzML xmlns="http://psi.hupo.org/ms/mzml">')
    lines.extend(
        [
            '<mzML xmlns="http://psi.hupo.org/ms/mzml" version="1.1.0">',
            '  <run id="test_run">',
            f'    <spectrumList count="{len(spectra)}">',
        ]
    )

    offsets: list[tuple[str, int]] = []
    header_bytes = ("\n".join(lines) + "\n").encode("utf-8")
    chunks: list[bytes] = [header_bytes]
    cursor = len(header_bytes)

    unit_acc = {
        "second": ("UO:0000010", "second"),
        "minute": ("UO:0000031", "minute"),
        "millisecond": ("UO:0000028", "millisecond"),
        "hour": ("UO:0000032", "hour"),
    }

    for idx, spec in enumerate(spectra):
        offsets.append((spec.native_id, cursor))
        s_lines = [
            f'      <spectrum index="{idx}" id="{spec.native_id}" '
            f'defaultArrayLength="{len(spec.mzs)}">',
            '        <cvParam cvRef="MS" accession="MS:1000511" '
            f'name="ms level" value="{spec.ms_level}"/>',
        ]
        if spec.representation == "centroid":
            s_lines.append(
                '        <cvParam cvRef="MS" accession="MS:1000127" '
                'name="centroid spectrum"/>'
            )
        elif spec.representation == "profile":
            s_lines.append(
                '        <cvParam cvRef="MS" accession="MS:1000128" '
                'name="profile spectrum"/>'
            )
        if spec.polarity == 1:
            s_lines.append(
                '        <cvParam cvRef="MS" accession="MS:1000130" '
                'name="positive scan"/>'
            )
        elif spec.polarity == -1:
            s_lines.append(
                '        <cvParam cvRef="MS" accession="MS:1000129" '
                'name="negative scan"/>'
            )

        if spec.rt is not None:
            if spec.rt_unit in unit_acc:
                acc, name = unit_acc[spec.rt_unit]
                unit_attr = (
                    f' unitCvRef="UO" unitAccession="{acc}" unitName="{name}"'
                )
            else:
                unit_attr = f' unitName="{spec.rt_unit}"'
            s_lines.append(
                '        <scanList count="1"><scan>'
                '<cvParam cvRef="MS" accession="MS:1000016" '
                f'name="scan start time" value="{spec.rt}"{unit_attr}/>'
                "</scan></scanList>"
            )

        if spec.ms_level >= 2 and (
            spec.precursor_mz is not None
            or spec.iso_target is not None
            or spec.precursor_ref is not None
        ):
            ref_attr = (
                f' spectrumRef="{spec.precursor_ref}"'
                if spec.precursor_ref
                else ""
            )
            s_lines.append(
                f'        <precursorList count="1"><precursor{ref_attr}>'
            )
            if spec.iso_target is not None:
                s_lines.append("          <isolationWindow>")
                s_lines.append(
                    '            <cvParam cvRef="MS" accession="MS:1000827" '
                    'name="isolation window target m/z" '
                    f'value="{spec.iso_target}"/>'
                )
                if spec.iso_lower is not None:
                    s_lines.append(
                        '            <cvParam cvRef="MS" '
                        'accession="MS:1000828" '
                        'name="isolation window lower offset" '
                        f'value="{spec.iso_lower}"/>'
                    )
                if spec.iso_upper is not None:
                    s_lines.append(
                        '            <cvParam cvRef="MS" '
                        'accession="MS:1000829" '
                        'name="isolation window upper offset" '
                        f'value="{spec.iso_upper}"/>'
                    )
                s_lines.append("          </isolationWindow>")

            if spec.precursor_mz is not None:
                s_lines.append(
                    '          <selectedIonList count="1"><selectedIon>'
                )
                s_lines.append(
                    '            <cvParam cvRef="MS" accession="MS:1000744" '
                    f'name="selected ion m/z" value="{spec.precursor_mz}"/>'
                )
                if spec.precursor_charge is not None:
                    s_lines.append(
                        '            <cvParam cvRef="MS" '
                        'accession="MS:1000041" name="charge state" '
                        f'value="{spec.precursor_charge}"/>'
                    )
                elif spec.possible_charge is not None:
                    s_lines.append(
                        '            <cvParam cvRef="MS" '
                        'accession="MS:1000633" '
                        'name="possible charge state" '
                        f'value="{spec.possible_charge}"/>'
                    )
                if spec.precursor_intensity is not None:
                    s_lines.append(
                        '            <cvParam cvRef="MS" '
                        'accession="MS:1000042" '
                        'name="peak intensity" '
                        f'value="{spec.precursor_intensity}"/>'
                    )
                s_lines.append("          </selectedIon></selectedIonList>")

            if spec.dissociation or spec.collision_energy is not None:
                s_lines.append("          <activation>")
                if spec.dissociation == "HCD":
                    s_lines.append(
                        '            <cvParam cvRef="MS" '
                        'accession="MS:1000422" '
                        'name="beam-type collision-induced dissociation"/>'
                    )
                elif spec.dissociation == "CID":
                    s_lines.append(
                        '            <cvParam cvRef="MS" '
                        'accession="MS:1000133" '
                        'name="collision-induced dissociation"/>'
                    )
                if spec.collision_energy is not None:
                    s_lines.append(
                        '            <cvParam cvRef="MS" '
                        'accession="MS:1000045" '
                        'name="collision energy" '
                        f'value="{spec.collision_energy}"/>'
                    )
                s_lines.append("          </activation>")

            s_lines.append("        </precursor></precursorList>")

        mz_b64 = _encode_mzml_f64(spec.mzs, compress=True)
        int_b64 = _encode_mzml_f64(spec.intensities, compress=True)
        s_lines.extend(
            [
                '        <binaryDataArrayList count="2">',
                "          <binaryDataArray>",
                '            <cvParam cvRef="MS" accession="MS:1000523" '
                'name="64-bit float"/>',
                '            <cvParam cvRef="MS" accession="MS:1000574" '
                'name="zlib compression"/>',
                '            <cvParam cvRef="MS" accession="MS:1000514" '
                'name="m/z array"/>',
                f"            <binary>{mz_b64}</binary>",
                "          </binaryDataArray>",
                "          <binaryDataArray>",
                '            <cvParam cvRef="MS" accession="MS:1000523" '
                'name="64-bit float"/>',
                '            <cvParam cvRef="MS" accession="MS:1000574" '
                'name="zlib compression"/>',
                '            <cvParam cvRef="MS" accession="MS:1000515" '
                'name="intensity array"/>',
                f"            <binary>{int_b64}</binary>",
                "          </binaryDataArray>",
                "        </binaryDataArrayList>",
                "      </spectrum>",
            ]
        )
        block = ("\n".join(s_lines) + "\n").encode("utf-8")
        chunks.append(block)
        cursor += len(block)

    footer = b"    </spectrumList>\n  </run>\n</mzML>\n"
    chunks.append(footer)
    cursor += len(footer)

    if indexed:
        index_offset = cursor
        idx_lines = [
            '  <indexList count="1">',
            '    <index name="spectrum">',
        ]
        for nid, off in offsets:
            idx_lines.append(f'      <offset idRef="{nid}">{off}</offset>')
        idx_lines.extend(
            [
                "    </index>",
                "  </indexList>",
                f"  <indexListOffset>{index_offset}</indexListOffset>",
                "</indexedmzML>\n",
            ]
        )
        chunks.append("\n".join(idx_lines).encode("utf-8"))

    return b"".join(chunks)


def write_mzml(
    path: Path,
    spectra: list[SyntheticSpectrum],
    indexed: bool = False,
    gzipped: bool = False,
) -> Path:
    """Write a synthetic mzML file (optionally indexed or gzipped)."""
    payload = build_mzml_bytes(spectra, indexed=indexed)
    if gzipped:
        with gzip.open(path, "wb") as handle:
            handle.write(payload)
    else:
        path.write_bytes(payload)
    return path


def write_mzxml(
    path: Path,
    spectra: list[SyntheticSpectrum],
    gzipped: bool = False,
) -> Path:
    """Write a synthetic mzXML file (optionally gzipped)."""
    lines = [
        '<?xml version="1.0" encoding="utf-8"?>',
        '<mzXML xmlns="http://sashimi.sourceforge.net/schema_revision/mzXML_3.2">',
        f'  <msRun scanCount="{len(spectra)}">',
    ]
    for i, spec in enumerate(spectra, start=1):
        num = spec.scan_num if spec.scan_num is not None else i
        attrs = [
            f'num="{num}"',
            f'msLevel="{spec.ms_level}"',
            f'peaksCount="{len(spec.mzs)}"',
        ]
        if spec.polarity == 1:
            attrs.append('polarity="+"')
        elif spec.polarity == -1:
            attrs.append('polarity="-"')
        if spec.representation == "centroid":
            attrs.append('centroided="1"')
        elif spec.representation == "profile":
            attrs.append('centroided="0"')
        if spec.rt is not None:
            if spec.rt_unit == "minute":
                attrs.append(f'retentionTime="PT{spec.rt}M"')
            else:
                attrs.append(f'retentionTime="PT{spec.rt}S"')
        lines.append(f"    <scan {' '.join(attrs)}>")

        if spec.ms_level >= 2 and spec.precursor_mz is not None:
            p_attrs: list[str] = []
            if spec.precursor_ref is not None:
                p_attrs.append(f'precursorScanNum="{spec.precursor_ref}"')
            if spec.precursor_intensity is not None:
                p_attrs.append(
                    f'precursorIntensity="{spec.precursor_intensity}"'
                )
            if spec.precursor_charge is not None:
                p_attrs.append(f'precursorCharge="{spec.precursor_charge}"')
            if spec.iso_lower is not None and spec.iso_upper is not None:
                width = spec.iso_lower + spec.iso_upper
                p_attrs.append(f'windowWideness="{width}"')
            if spec.dissociation:
                p_attrs.append(f'activationMethod="{spec.dissociation}"')
            attr_str = (" " + " ".join(p_attrs)) if p_attrs else ""
            lines.append(
                f"      <precursorMz{attr_str}>"
                f"{spec.precursor_mz}</precursorMz>"
            )

        peaks_b64 = _encode_mzxml_peaks(spec.mzs, spec.intensities)
        lines.append(
            '      <peaks precision="32" byteOrder="network" '
            f'contentType="m/z-int">{peaks_b64}</peaks>'
        )
        lines.append("    </scan>")

    lines.extend(["  </msRun>", "</mzXML>\n"])
    payload = "\n".join(lines).encode("utf-8")
    if gzipped:
        with gzip.open(path, "wb") as handle:
            handle.write(payload)
    else:
        path.write_bytes(payload)
    return path
