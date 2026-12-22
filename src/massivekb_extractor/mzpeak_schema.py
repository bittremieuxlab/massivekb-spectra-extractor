"""HUPO-PSI mzPeak v0.9.0 Arrow schemas, CV terms, and column maps."""

from __future__ import annotations

import json
from typing import Any

import pyarrow as pa

MZPEAK_VERSION = "0.9.0"

CV_LIST: list[dict[str, str]] = [
    {
        "full_name": (
            "Proteomics Standards Initiative Mass Spectrometry Ontology"
        ),
        "id": "MS",
        "uri": "http://purl.obolibrary.org/obo/ms/4.1.249/psi-ms.obo",
        "version": "4.1.249",
    },
    {
        "full_name": "Units of measurement ontology",
        "id": "UO",
        "uri": "http://purl.obolibrary.org/obo/uo/releases/2026-01-16/uo.obo",
        "version": "2026-01-16",
    },
]

DISSOCIATION_CURIES: dict[str, str] = {
    "hcd": "MS:1000422",
    "beam-type collision-induced dissociation": "MS:1000422",
    "higher-energy collisional dissociation": "MS:1000422",
    "cid": "MS:1000133",
    "collision-induced dissociation": "MS:1000133",
    "trap-type collision-induced dissociation": "MS:1002472",
    "etd": "MS:1000598",
    "electron transfer dissociation": "MS:1000598",
    "ethcd": "MS:1002631",
    "electron-transfer/higher-energy collision dissociation": "MS:1002631",
    "etcid": "MS:1003182",
    "ecd": "MS:1000250",
    "electron capture dissociation": "MS:1000250",
    "pqd": "MS:1000599",
    "pulsed q dissociation": "MS:1000599",
    "irmpd": "MS:1000435",
    "infrared multiphoton dissociation": "MS:1000435",
}

PARAM_VALUE_TYPE = pa.struct(
    [
        pa.field("integer", pa.int64(), nullable=True),
        pa.field("float", pa.float64(), nullable=True),
        pa.field("string", pa.large_string(), nullable=True),
        pa.field("boolean", pa.bool_(), nullable=True),
    ]
)

PARAM_STRUCT_TYPE = pa.struct(
    [
        pa.field("value", PARAM_VALUE_TYPE, nullable=True),
        pa.field("accession", pa.string(), nullable=True),
        pa.field("name", pa.large_string(), nullable=True),
        pa.field("unit", pa.string(), nullable=True),
    ]
)

PARAM_LIST_TYPE = pa.large_list(PARAM_STRUCT_TYPE)

AUX_ARRAY_STRUCT_TYPE = pa.struct(
    [
        pa.field(
            "data",
            pa.large_list(pa.field("item", pa.uint8(), nullable=False)),
            nullable=True,
        ),
        pa.field("name", PARAM_STRUCT_TYPE, nullable=True),
        pa.field("data_type", pa.string(), nullable=True),
        pa.field("compression", pa.string(), nullable=True),
        pa.field("items", pa.uint64(), nullable=True),
        pa.field("unit", pa.string(), nullable=True),
        pa.field("parameters", PARAM_LIST_TYPE, nullable=True),
        pa.field("data_processing_id", pa.large_string(), nullable=True),
    ]
)

SCAN_WINDOW_STRUCT_TYPE = pa.struct(
    [
        pa.field("scan_window_lower_limit", pa.float32(), nullable=True),
        pa.field("scan_window_upper_limit", pa.float32(), nullable=True),
        pa.field("parameters", PARAM_LIST_TYPE, nullable=True),
    ]
)

ISOLATION_WINDOW_STRUCT_TYPE = pa.struct(
    [
        pa.field("isolation_window_target", pa.float64(), nullable=True),
        pa.field("isolation_window_lower_offset", pa.float64(), nullable=True),
        pa.field("isolation_window_upper_offset", pa.float64(), nullable=True),
        pa.field("parameters", PARAM_LIST_TYPE, nullable=True),
    ]
)

ACTIVATION_STRUCT_TYPE = pa.struct(
    [
        pa.field("dissociation_method", pa.string(), nullable=True),
        pa.field("collision_energy", pa.float32(), nullable=True),
        pa.field("parameters", PARAM_LIST_TYPE, nullable=True),
    ]
)

POINT_STRUCT_TYPE = pa.struct(
    [
        pa.field("spectrum_index", pa.uint64(), nullable=False),
        pa.field("mz", pa.float64(), nullable=False),
        pa.field("intensity", pa.float32(), nullable=False),
    ]
)

SPECTRA_METADATA_SCHEMA = pa.schema(
    [
        pa.field("index", pa.uint64(), nullable=False),
        pa.field("id", pa.large_string(), nullable=False),
        pa.field("ms_level", pa.uint8(), nullable=False),
        pa.field("time", pa.float64(), nullable=True),
        pa.field("scan_polarity", pa.int8(), nullable=True),
        pa.field("spectrum_representation", pa.string(), nullable=False),
        pa.field("spectrum_type", pa.string(), nullable=False),
        pa.field("lowest_observed_mz", pa.float64(), nullable=True),
        pa.field("highest_observed_mz", pa.float64(), nullable=True),
        pa.field("number_of_data_points", pa.uint64(), nullable=False),
        pa.field("number_of_peaks", pa.uint64(), nullable=False),
        pa.field("base_peak_mz", pa.float64(), nullable=True),
        pa.field("base_peak_intensity", pa.float32(), nullable=True),
        pa.field("total_ion_current", pa.float32(), nullable=True),
        pa.field("data_processing_id", pa.large_string(), nullable=True),
        pa.field("parameters", PARAM_LIST_TYPE, nullable=False),
        pa.field(
            "auxiliary_arrays",
            pa.large_list(AUX_ARRAY_STRUCT_TYPE),
            nullable=False,
        ),
        pa.field("number_of_auxiliary_arrays", pa.uint32(), nullable=False),
        pa.field("opt_source_file_id", pa.large_string(), nullable=False),
        pa.field("opt_dataset_id", pa.large_string(), nullable=True),
        pa.field("opt_run_id", pa.large_string(), nullable=False),
        pa.field("opt_native_id", pa.large_string(), nullable=False),
        pa.field("opt_scan_number", pa.int64(), nullable=True),
        pa.field("opt_usi", pa.large_string(), nullable=True),
        pa.field("opt_annotation", pa.large_string(), nullable=True),
        pa.field("opt_psm_charge", pa.int16(), nullable=True),
    ]
)

SPECTRA_SCANS_SCHEMA = pa.schema(
    [
        pa.field("source_index", pa.uint64(), nullable=False),
        pa.field("scan_index", pa.uint64(), nullable=False),
        pa.field("scan_start_time", pa.float64(), nullable=True),
        pa.field("instrument_configuration_id", pa.uint32(), nullable=False),
        pa.field("spectrum_reference", pa.large_string(), nullable=True),
        pa.field("opt_source_file_id", pa.large_string(), nullable=False),
        pa.field("parameters", PARAM_LIST_TYPE, nullable=False),
        pa.field(
            "scan_windows",
            pa.large_list(SCAN_WINDOW_STRUCT_TYPE),
            nullable=False,
        ),
    ]
)

SPECTRA_PRECURSORS_SCHEMA = pa.schema(
    [
        pa.field("source_index", pa.uint64(), nullable=False),
        pa.field("precursor_index", pa.uint64(), nullable=True),
        pa.field("precursor_id", pa.large_string(), nullable=True),
        pa.field(
            "isolation_window", ISOLATION_WINDOW_STRUCT_TYPE, nullable=False
        ),
        pa.field("activation", ACTIVATION_STRUCT_TYPE, nullable=False),
        pa.field("ms_level", pa.uint8(), nullable=True),
    ]
)

SPECTRA_SELECTED_IONS_SCHEMA = pa.schema(
    [
        pa.field("source_index", pa.uint64(), nullable=False),
        pa.field("precursor_index", pa.uint64(), nullable=True),
        pa.field("selected_ion_index", pa.uint64(), nullable=False),
        pa.field("selected_ion_mz", pa.float64(), nullable=True),
        pa.field("charge_state", pa.int32(), nullable=True),
        pa.field("peak_intensity", pa.float32(), nullable=True),
        pa.field("parameters", PARAM_LIST_TYPE, nullable=False),
    ]
)

SPECTRUM_ARRAY_INDEX: dict[str, Any] = {
    "prefix": "point",
    "entries": [
        {
            "context": "spectrum",
            "path": "point.spectrum_index",
            "data_type": "MS:1000522",
            "array_type": "MS:1003870",
            "array_name": "index array",
            "unit": None,
            "buffer_format": "index",
            "transform": None,
            "data_processing_id": None,
            "buffer_priority": "primary",
            "sorting_rank": 0,
        },
        {
            "context": "spectrum",
            "path": "point.mz",
            "data_type": "MS:1000523",
            "array_type": "MS:1000514",
            "array_name": "m/z array",
            "unit": "MS:1000040",
            "buffer_format": "point",
            "transform": None,
            "data_processing_id": None,
            "buffer_priority": "primary",
            "sorting_rank": 1,
        },
        {
            "context": "spectrum",
            "path": "point.intensity",
            "data_type": "MS:1000521",
            "array_type": "MS:1000515",
            "array_name": "intensity array",
            "unit": "MS:1000131",
            "buffer_format": "point",
            "transform": None,
            "data_processing_id": None,
            "buffer_priority": "primary",
            "sorting_rank": None,
        },
    ],
}

SPECTRUM_ARRAY_INDEX_BYTES = json.dumps(SPECTRUM_ARRAY_INDEX).encode("utf-8")

SIGNAL_POINT_SCHEMA = pa.schema(
    [pa.field("point", POINT_STRUCT_TYPE, nullable=False)],
    metadata={b"spectrum_array_index": SPECTRUM_ARRAY_INDEX_BYTES},
)

SPECTRA_METADATA_COLUMN_MAPPING: list[dict[str, Any]] = [
    {"name": "ms level", "path": "ms_level", "accession": "MS:1000511"},
    {
        "name": "scan polarity",
        "path": "scan_polarity",
        "accession": "MS:1000465",
    },
    {
        "name": "spectrum representation",
        "path": "spectrum_representation",
        "accession": "MS:1000525",
        "term_marker": True,
    },
    {
        "name": "spectrum type",
        "path": "spectrum_type",
        "accession": "MS:1000559",
        "term_marker": True,
    },
    {
        "name": "lowest observed m/z",
        "path": "lowest_observed_mz",
        "accession": "MS:1000528",
        "unit": "MS:1000040",
    },
    {
        "name": "highest observed m/z",
        "path": "highest_observed_mz",
        "accession": "MS:1000527",
        "unit": "MS:1000040",
    },
    {
        "name": "number of data points",
        "path": "number_of_data_points",
        "accession": "MS:1003060",
    },
    {
        "name": "number of peaks",
        "path": "number_of_peaks",
        "accession": "MS:1003059",
    },
    {
        "name": "base peak m/z",
        "path": "base_peak_mz",
        "accession": "MS:1000504",
        "unit": "MS:1000040",
    },
    {
        "name": "base peak intensity",
        "path": "base_peak_intensity",
        "accession": "MS:1000505",
        "unit": "MS:1000131",
    },
    {
        "name": "total ion current",
        "path": "total_ion_current",
        "accession": "MS:1000285",
        "unit": "MS:1000131",
    },
    {
        "name": "source file id",
        "path": "opt_source_file_id",
        "accession": None,
    },
    {"name": "dataset id", "path": "opt_dataset_id", "accession": None},
    {"name": "run id", "path": "opt_run_id", "accession": None},
    {"name": "native id", "path": "opt_native_id", "accession": None},
    {"name": "scan number", "path": "opt_scan_number", "accession": None},
    {
        "name": "universal spectrum identifier",
        "path": "opt_usi",
        "accession": None,
    },
    {
        "name": "peptide annotation",
        "path": "opt_annotation",
        "accession": None,
    },
    {"name": "psm charge", "path": "opt_psm_charge", "accession": None},
]

SCANS_COLUMN_MAPPING: list[dict[str, Any]] = [
    {
        "name": "scan start time",
        "path": "scan_start_time",
        "accession": "MS:1000016",
        "unit": "UO:0000031",
    },
    {
        "name": "source file id",
        "path": "opt_source_file_id",
        "accession": None,
    },
    {
        "name": "scan window lower limit",
        "path": "scan_windows.scan_window_lower_limit",
        "accession": "MS:1000501",
        "unit": "MS:1000040",
    },
    {
        "name": "scan window upper limit",
        "path": "scan_windows.scan_window_upper_limit",
        "accession": "MS:1000500",
        "unit": "MS:1000040",
    },
]

PRECURSORS_COLUMN_MAPPING: list[dict[str, Any]] = [
    {
        "name": "isolation window target m/z",
        "path": "isolation_window.isolation_window_target",
        "accession": "MS:1000827",
        "unit": "MS:1000040",
    },
    {
        "name": "isolation window lower offset",
        "path": "isolation_window.isolation_window_lower_offset",
        "accession": "MS:1000828",
        "unit": "MS:1000040",
    },
    {
        "name": "isolation window upper offset",
        "path": "isolation_window.isolation_window_upper_offset",
        "accession": "MS:1000829",
        "unit": "MS:1000040",
    },
    {
        "name": "dissociation method",
        "path": "activation.dissociation_method",
        "accession": "MS:1000044",
        "term_marker": True,
    },
    {
        "name": "collision energy",
        "path": "activation.collision_energy",
        "accession": "MS:1000045",
        "unit": "UO:0000266",
    },
    {
        "name": "ms level",
        "path": "ms_level",
        "accession": "MS:1000511",
    },
]

SELECTED_IONS_COLUMN_MAPPING: list[dict[str, Any]] = [
    {
        "name": "selected ion m/z",
        "path": "selected_ion_mz",
        "accession": "MS:1000744",
        "unit": "MS:1000040",
    },
    {
        "name": "charge state",
        "path": "charge_state",
        "accession": "MS:1000041",
    },
    {
        "name": "peak intensity",
        "path": "peak_intensity",
        "accession": "MS:1000042",
        "unit": "MS:1000131",
    },
]


def signal_footer_metadata(
    spectrum_count: int,
    point_count: int,
) -> dict[bytes, bytes]:
    """Return mzPeak v0.9.0 Parquet footer count metadata."""
    return {
        b"spectrum_count": str(spectrum_count).encode("utf-8"),
        b"spectrum_data_point_count": str(point_count).encode("utf-8"),
    }
