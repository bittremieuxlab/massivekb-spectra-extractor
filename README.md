# MassIVE-KB Spectra Extractor

A Nextflow DSL2 pipeline and Python library for extracting MassIVE-KB MS2 spectra, and optionally their flanking MS1 scans from the same LC-MS runs, into a single HUPO-PSI mzPeak archive (or legacy MGF).

## Quick Start

### Prerequisites

Install via `uv` (`pyproject.toml`, plus Nextflow ≥ 24.04 and Java 17+) or run with containers (`-profile docker`, `singularity`, `apptainer`, or `podman`):

```bash
git clone https://github.com/bittremieux-lab/massivekb-spectra-extractor.git
cd massivekb-spectra-extractor

# Install Python package & console scripts with uv
uv sync --all-groups

# Offline smoke test (uses bundled assets/test fixture via local uv env)
nextflow run . -profile test,uv

# Or build the container image locally and run the smoke test in Docker
docker build -t massivekb-spectra-extractor:local .
nextflow run . -profile test,docker --container_image massivekb-spectra-extractor:local
```

### Usage

```bash
# Display all parameters and profiles
nextflow run . --help

# Default: MS2 spectra in a single combined multi-source mzPeak archive
# (ProForma 2.0 annotations, max 1 diverse PSM per peptidoform ion,
# batched at 10 runs per dataset task)
nextflow run . --task_id YOUR_MASSIVE_TASK_ID

# Keep up to 5 diverse PSMs per (peptidoform, charge) ion with a custom seed
nextflow run . \
    --task_id YOUR_MASSIVE_TASK_ID \
    --max_psms_per_peptidoform 5 \
    --filter_seed 42

# Disable PSM capping (keep all PSMs; ProForma 2.0 conversion stays enabled)
nextflow run . \
    --task_id YOUR_MASSIVE_TASK_ID \
    --max_psms_per_peptidoform 0

# Include flanking MS1 spectra (up to 2 before & 2 after each MS2 within +/-30 s)
# with a persistent write-through download cache for fast reruns
nextflow run . \
    --task_id YOUR_MASSIVE_TASK_ID \
    --ms1_flanking_scans 2 \
    --ms1_rt_window 30 \
    --runs_per_task 12 \
    --download_cache_dir /scratch/massive_cache

# Retry only failed runs from a previous run's failed_processes.csv
nextflow run . \
    --task_id YOUR_MASSIVE_TASK_ID \
    --retry_failed results_YOUR_MASSIVE_TASK_ID/failed_processes.csv \
    --outdir results_retry

# Combine initial + retried archives into one final mzPeak file
uv run massivekb-merge-spectra \
    --output massivekb_YOUR_MASSIVE_TASK_ID_complete.mzpeak \
    --task-id YOUR_MASSIVE_TASK_ID \
    results_YOUR_MASSIVE_TASK_ID/massivekb_YOUR_MASSIVE_TASK_ID.mzpeak \
    results_retry/massivekb_YOUR_MASSIVE_TASK_ID.mzpeak

# Legacy MS2-only MGF output
nextflow run . \
    --task_id YOUR_MASSIVE_TASK_ID \
    --output_format mgf

# Run on an HPC cluster using your site's Nextflow config and a container
nextflow run . \
    -profile singularity \
    -c /path/to/institutional.config \
    --container_image /path/to/massivekb-spectra-extractor.sif \
    --task_id YOUR_MASSIVE_TASK_ID \
    --publish_dir_mode link
```

> **Storage & container notes:**
> - For large extractions on shared filesystems where `work/` and `--outdir` reside on the same volume, pass `--publish_dir_mode link` to avoid copying the final merged `.mzpeak` archive twice while preserving `-resume` (`move` saves disk space too, but removes outputs from `work/` and invalidates `-resume`). Expect peak scratch disk usage of roughly 3× the final archive size with `link` (or 4× with `copy`) during `MERGE_SPECTRA`.
> - When using `--download_cache_dir` with container profiles (`docker`, `podman`, `singularity`, `apptainer`), ensure the cache path is bind-mounted into the container (e.g., via `docker.runOptions` / `singularity.runOptions` in a custom `-c` config).
> - `-profile uv` is intended only for local development in an editable clone where `uv sync` has been run in the repository directory.

### Key Parameters

| Parameter | Default | Description |
|-----------|---------|-------------|
| `--task_id` | `null` | MassIVE-KB ProteoSAFe task ID |
| `--metadata_tsv` | `null` | Optional local metadata TSV (skips `DOWNLOAD_METADATA`) |
| `--outdir` | `results_<task_id>` | Output directory |
| `--output_prefix` | `massivekb_<task_id>` | Output filename stem and mzPeak `metadata.run.id` |
| `--output_format` | `mzpeak` | `mzpeak` (MS1 + MS2, default) or `mgf` (MS2 only) |
| `--ms1_flanking_scans` | `0` | Max flanking MS1 spectra on each side of each target MS2 (`0` disables count selection) |
| `--ms1_rt_window` | `null` | Retention-time half-window in seconds around each target MS2 (`null` disables RT window; intersects with `--ms1_flanking_scans` when both are set) |
| `--max_psms_per_peptidoform` | `1` | Max retained PSMs per unique `(peptidoform, charge)` ion selected for maximal dataset and run diversity (`0` or `null` disables capping while keeping ProForma 2.0 conversion active) |
| `--filter_seed` | `42` | Deterministic integer RNG seed for tie-breaking and within-run PSM sampling |
| `--filter_passes` | `3` | Max diversity optimization passes (greedy initialization plus block coordinate ascent sweeps) |
| `--runs_per_task` | `10` | Max runs from the same dataset packed into each parallel `EXTRACT_RUN` batch task (10–15 recommended on HPC clusters) |
| `--max_download_forks` | `10` | Maximum concurrent `EXTRACT_RUN` batch tasks |
| `--max_retries` | `3` | Nextflow retries on transient failures (exit `75` or scheduler OOM/timeout) |
| `--local_mirror_dir` | `null` | Optional read-only local mirror checked before cache and FTP |
| `--download_cache_dir` | `null` | Optional atomic write-through download cache reused across reruns and parameter sweeps |
| `--retry_failed` | `null` | Optional `failed_processes.csv` to extract only previously failed runs |
| `--intermediate_compression_level` | `1` | Fast Parquet Zstd level for ephemeral per-batch archives |
| `--compression_level` | `3` | Parquet Zstd level for the final merged `.mzpeak` archive |
| `--publish_dir_mode` | `copy` | Nextflow `publishDir` mode (`copy`, `link`, `move`, `symlink`, `rellink`) |

See [`nextflow_schema.json`](nextflow_schema.json) or run `nextflow run . --help` for the complete parameter list (custom TSV columns, rootless FTP / PRIDE mirrors, resource limits, and container profiles).

## Repository Structure

```text
.
├── main.nf                         # Thin Nextflow entry point & --help message
├── nextflow.config                 # Parameters, profiles (standard/uv/docker/singularity/apptainer/podman/test)
├── nextflow_schema.json            # JSON Schema for pipeline parameters
├── Dockerfile                      # Multi-stage uv OCI container image
├── assets/test/                    # Offline test fixture for `-profile test`
├── conf/
│   ├── base.config                 # Dynamic attempt-scaled resource labels + resourceLimits
│   └── modules.config              # Per-process retry policies and publishDir destinations
├── workflows/
│   └── massivekb_extract.nf        # Primary DSL2 workflow and parameter validation
├── modules/local/                  # Modular Nextflow processes invoking massivekb-* CLIs
│   ├── download_metadata/main.nf
│   ├── filter_psms/main.nf
│   ├── group_tsv/main.nf
│   ├── extract_run/main.nf
│   ├── merge_spectra/main.nf
│   └── summarize_runs/main.nf
├── src/massivekb_extractor/        # Installable Python package (extraction, FTP, ProteoSAFe, mzPeak/MGF I/O, CLI)
├── tests/                          # pytest unit, CLI, and live Nextflow integration tests
└── pyproject.toml                  # Python packaging (uv_build), console scripts, Ruff, ty, & pytest config
```

## Pipeline Overview

```mermaid
flowchart TD
    T["--task_id (MassIVE-KB)"] --> DL["DOWNLOAD_METADATA"]
    M["--metadata_tsv (local)"] --> FILT["FILTER_PSMS (optional, default k=1)"]
    DL --> FILT
    FILT -->|"filtered ProForma TSV"| GRP["GROUP_TSV"]
    FILT -.->|"source_coverage_stats.json"| SUM["SUMMARIZE_RUNS"]
    FILT --> COV["source_coverage_report.txt & .json"]

    GRP -->|"dataset-scoped batches (--runs_per_task)"| E1["EXTRACT_RUN (Batch 1)"]
    GRP --> E2["EXTRACT_RUN (Batch 2)"]
    GRP --> EN["EXTRACT_RUN (Batch N)"]

    subgraph Parallel ["Parallel extraction (up to --max_download_forks)"]
        E1
        E2
        EN
    end

    E1 -->|"batch spectra"| MERGE["MERGE_SPECTRA"]
    E2 --> MERGE
    EN --> MERGE

    E1 -.->|"batch stats"| SUM
    E2 -.-> SUM
    EN -.-> SUM
    GRP -.->|"manifest.tsv"| SUM

    MERGE --> OUT["Combined .mzpeak / .mgf"]
    SUM --> REP["processing_summary.txt & failed_processes.csv"]
```

1. **`DOWNLOAD_METADATA`**: Fetches the MassIVE-KB PSM metadata table for `--task_id` (skipped when `--metadata_tsv` is supplied).
2. **`FILTER_PSMS`** *(optional, active when `--max_psms_per_peptidoform > 0`, default `1`)*: Normalizes peptide annotations to HUPO-PSI ProForma 2.0, caps retained PSMs per unique `(peptidoform, charge)` ion via coupled submodular source-diversity optimization, and publishes `source_coverage_report.txt` and `source_coverage_stats.json` (also available standalone via `massivekb-filter-psms`). Skipped when `--max_psms_per_peptidoform` is `0` or `null`.
3. **`GROUP_TSV`**: Converts annotations to ProForma 2.0 (`--convert-proforma`, guaranteeing ProForma 2.0 output even when capping is disabled), deduplicates LC-MS runs, optionally filters to `--retry_failed`, and partitions runs into dataset-scoped batches (`--runs_per_task`) along with a `manifest.tsv`.
4. **`EXTRACT_RUN`** *(parallel)*: Processes up to `--max_download_forks` batches concurrently—checking `--local_mirror_dir` and `--download_cache_dir` before FTP—and extracts target MS2 spectra plus optional flanking MS1 scans. Per-run errors are isolated so one bad file does not abort the rest of its batch.
5. **`MERGE_SPECTRA`**: Combines all extracted batches into a single `<output_prefix>.mzpeak` (or `.mgf`) archive.
6. **`SUMMARIZE_RUNS`**: Writes `processing_summary.txt` (including a source-coverage section when `FILTER_PSMS` ran) and `failed_processes.csv` (which can be passed to `--retry_failed` to reprocess only failed runs).

## Output Format (mzPeak)

By default, the pipeline writes a single HUPO-PSI mzPeak v0.9.0 archive (`<output_prefix>.mzpeak`)—a ZIP container of Parquet tables plus a JSON index that can be read with mzPeak libraries or standard Parquet tools (PyArrow, Polars, DuckDB, pandas):

| Archive member | Contents |
|----------------|----------|
| `mzpeak_index.json` | Run metadata and the list of contributing source LC-MS files (filename, source URI, format, and SHA-1 checksum). |
| `spectra_metadata.parquet` | One row per spectrum: `index`, `ms_level`, retention time in minutes (`time`), polarity, summary metrics (TIC, base peak, m/z range), and MassIVE-KB annotations (`opt_source_file_id`, `opt_dataset_id`, `opt_run_id`, `opt_scan_number`, `opt_usi`, `opt_annotation`, `opt_psm_charge`). |
| `spectra_metadata_scans.parquet` | Per-scan acquisition metadata, Universal Spectrum Identifier (`spectrum_reference`), and source file reference (`opt_source_file_id`). |
| `spectra_metadata_precursors.parquet` | Links each MS2 spectrum (`source_index`) to its parent MS1 (`precursor_index` / `precursor_id`), along with isolation window, dissociation method, and collision energy. |
| `spectra_metadata_selected_ions.parquet` | Precursor m/z, charge state, and peak intensity. |
| `spectra_peaks.parquet` | m/z and intensity values for centroid spectra (omitted if none are present). |
| `spectra_data.parquet` | m/z and intensity values for profile spectra (omitted if none are present). |

> **Reader note:** Because spectra from multiple LC-MS runs are combined into one archive, retention times are per-run rather than globally monotonic; filter by `opt_source_file_id` before performing time-axis queries.
>
> **Annotation & coverage notes:** Peptide annotations in `opt_annotation` (and MGF `SEQ`) are always normalized to HUPO-PSI ProForma 2.0 using UNIMOD names with signed `[+delta]` / `[-delta]` mass-shift fallback, keeping precursor charge separate in `opt_psm_charge` (never `/charge`). When PSM filtering is active (`--max_psms_per_peptidoform >= 1`), the pipeline also publishes before/after diversity reports as `source_coverage_report.txt` and `source_coverage_stats.json` in `--outdir`.

## Testing & Linting

```bash
uv run pytest -v
uv run ruff format --check src/ tests/
uv run ruff check src/ tests/
uv run ty check src/ tests/
uv run python -m json.tool nextflow_schema.json > /dev/null
uv run nextflow lint main.nf nextflow.config conf/*.config workflows/*.nf modules/local/*/main.nf
nextflow run . -profile test,uv
```
