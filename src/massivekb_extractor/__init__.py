"""Core library for the MassIVE-KB spectral reference extractor."""

from __future__ import annotations

from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("massivekb-spectra-extractor")
except PackageNotFoundError:  # pragma: no cover
    __version__ = "0.2.0"

from massivekb_extractor.filtering import (
    DiversityWeights,
    FilterCoverageReport,
    SourceDistributionStats,
    filter_psms_tsv,
    format_coverage_report,
)
from massivekb_extractor.ftp import (
    DownloadError,
    DownloadResult,
    FTPDownloader,
    PermanentDownloadError,
    TransientDownloadError,
    fetch_spectrum_file,
)
from massivekb_extractor.grouping import GroupManifestEntry, group_tsv
from massivekb_extractor.metadata import (
    CombineMetadataReport,
    SourceMetadataStats,
    combine_metadata_tsvs,
)
from massivekb_extractor.mgf_io import merge_mgf_files, write_mgf_file
from massivekb_extractor.ms_extract import (
    MS1SelectionConfig,
    ScanLookupError,
    SpectrumRecord,
    TargetPSM,
    extract_run_spectra,
    iter_run_spectra,
    parse_ms1_flanking_scans,
    parse_ms1_rt_window,
)
from massivekb_extractor.mzpeak_io import (
    MzPeakBatchWriter,
    SourceFileMetadata,
    merge_mzpeak_files,
    write_mzpeak_file,
)
from massivekb_extractor.proforma import to_proforma
from massivekb_extractor.proteosafe import (
    MetadataDownloadError,
    download_proteosafe_metadata,
    parse_task_ids,
)
from massivekb_extractor.splitting import (
    SplitConfig,
    SplitReport,
    SplitTargets,
    canonicalize_peptide_sequence,
    format_split_report,
    parse_split_ratios,
    split_mgf_files,
    split_mzpeak_files,
)
from massivekb_extractor.summary import (
    SummaryReport,
    generate_summary_and_failures,
)

__all__ = [
    "CombineMetadataReport",
    "DiversityWeights",
    "DownloadError",
    "DownloadResult",
    "FTPDownloader",
    "FilterCoverageReport",
    "GroupManifestEntry",
    "MS1SelectionConfig",
    "MetadataDownloadError",
    "MzPeakBatchWriter",
    "PermanentDownloadError",
    "ScanLookupError",
    "SourceDistributionStats",
    "SourceFileMetadata",
    "SourceMetadataStats",
    "SpectrumRecord",
    "SplitConfig",
    "SplitReport",
    "SplitTargets",
    "SummaryReport",
    "TargetPSM",
    "TransientDownloadError",
    "__version__",
    "canonicalize_peptide_sequence",
    "combine_metadata_tsvs",
    "download_proteosafe_metadata",
    "extract_run_spectra",
    "fetch_spectrum_file",
    "filter_psms_tsv",
    "format_coverage_report",
    "format_split_report",
    "generate_summary_and_failures",
    "group_tsv",
    "iter_run_spectra",
    "merge_mgf_files",
    "merge_mzpeak_files",
    "parse_ms1_flanking_scans",
    "parse_ms1_rt_window",
    "parse_split_ratios",
    "parse_task_ids",
    "split_mgf_files",
    "split_mzpeak_files",
    "to_proforma",
    "write_mgf_file",
    "write_mzpeak_file",
]
