"""Core library for the MassIVE-KB spectral reference extractor."""

from __future__ import annotations

from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("massivekb-spectra-extractor")
except PackageNotFoundError:  # pragma: no cover
    __version__ = "0.2.0"

from massivekb_extractor.ftp import (
    DownloadError,
    DownloadResult,
    FTPDownloader,
    PermanentDownloadError,
    TransientDownloadError,
    fetch_spectrum_file,
)
from massivekb_extractor.grouping import GroupManifestEntry, group_tsv
from massivekb_extractor.mgf_io import merge_mgf_files, write_mgf_file
from massivekb_extractor.ms_extract import (
    MS1SelectionConfig,
    ScanLookupError,
    SpectrumRecord,
    TargetPSM,
    extract_run_spectra,
    iter_run_spectra,
)
from massivekb_extractor.mzpeak_io import (
    MzPeakBatchWriter,
    SourceFileMetadata,
    merge_mzpeak_files,
    write_mzpeak_file,
)
from massivekb_extractor.proteosafe import (
    MetadataDownloadError,
    download_proteosafe_metadata,
)
from massivekb_extractor.summary import (
    SummaryReport,
    generate_summary_and_failures,
)

__all__ = [
    "DownloadError",
    "DownloadResult",
    "FTPDownloader",
    "GroupManifestEntry",
    "MS1SelectionConfig",
    "MetadataDownloadError",
    "MzPeakBatchWriter",
    "PermanentDownloadError",
    "ScanLookupError",
    "SourceFileMetadata",
    "SpectrumRecord",
    "SummaryReport",
    "TargetPSM",
    "TransientDownloadError",
    "__version__",
    "download_proteosafe_metadata",
    "extract_run_spectra",
    "fetch_spectrum_file",
    "generate_summary_and_failures",
    "group_tsv",
    "iter_run_spectra",
    "merge_mgf_files",
    "merge_mzpeak_files",
    "write_mgf_file",
    "write_mzpeak_file",
]
