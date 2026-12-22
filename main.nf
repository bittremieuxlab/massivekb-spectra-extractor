#!/usr/bin/env nextflow

/*
 * MassIVE-KB spectral reference extraction pipeline entry point.
 */

include { MASSIVEKB_EXTRACT } from './workflows/massivekb_extract'

def helpMessage() {
    log.info """
    =========================================================================
     MassIVE-KB Spectra Extractor (v${workflow.manifest.version})
    =========================================================================
    Usage:
      nextflow run bittremieux-lab/massivekb-spectra-extractor --task_id <ID> [options]
      nextflow run . -profile test,uv

    Input / Output:
      --task_id                        MassIVE-KB ProteoSAFe task ID (or use --metadata_tsv)
      --metadata_tsv                   Local metadata TSV (skips DOWNLOAD_METADATA)
      --outdir                         Output directory (default: results_<task_id>)
      --output_prefix                  Merged file prefix (default: massivekb_<task_id>)
      --output_format                  'mzpeak' (default) or 'mgf'
      --publish_dir_mode               publishDir mode: copy, link, move, symlink (default: copy)
      --intermediate_compression_level Per-batch Zstd compression level (default: 1)
      --compression_level              Final merged Zstd compression level (default: 3)

    Flanking MS1 Selection:
      --ms1_flanking_scans             Flanking MS1 scans per side of each MS2 (default: 0)
      --ms1_rt_window                  RT half-window in seconds around each MS2 (default: null)

    Metadata TSV Columns:
      --group_column                   Column with spectrum file paths (default: filename)
      --scan_column                    Column with integer MS2 scan numbers (default: scan)
      --annotation_column              Optional annotation column (default: annotation)
      --charge_column                  Optional fallback charge column (default: charge)

    PSM Diversity Filtering:
      --max_psms_per_peptidoform       Max PSMs per (peptidoform, charge) ion; 0/null disables (default: 1)
      --filter_seed                    RNG seed for tie-breaking and PSM sampling (default: 42)
      --filter_passes                  Max diversity optimization passes (default: 3)

    Batching, Download, Caching & Retry:
      --runs_per_task                  Max runs per dataset batch task (default: 10)
      --max_download_forks             Max concurrent EXTRACT_RUN batch tasks (default: 10)
      --max_retries                    Nextflow retries on transient failures (default: 3)
      --proteosafe_url                 ProteoSAFe DownloadResult URL
      --proteosafe_view                ProteoSAFe result view (default: candidate_library_spectra)
      --http_timeout                   HTTP timeout in seconds (default: 60)
      --http_max_retries               HTTP retry count for metadata download (default: 3)
      --ftp_host                       FTP hostname (default: massive-ftp.ucsd.edu)
      --ftp_timeout                    FTP socket timeout in seconds (default: 60)
      --ftp_max_retries                In-process FTP retry attempts (default: 3)
      --ftp_roots                      Comma-separated FTP roots ('' for rootless FTP)
      --massive_path_rewrites          Apply MassIVE-KB path rewrites (default: true)
      --local_mirror_dir               Read-only local spectrum mirror checked before FTP
      --download_cache_dir             Optional write-through download cache for fast reruns
      --retry_failed                   Optional failed_processes.csv to retry only failed runs

    Compute & Profiles:
      --max_cpus                       Max CPUs per process (default: 16)
      --max_memory                     Max memory per process (default: 128.GB)
      --max_time                       Max walltime per process (default: 72.h)
      --container_image                Container image for container profiles
      -profile                         standard (default), uv, docker, singularity,
                                       apptainer, podman, test
    """.stripIndent()
}

def logCompletionSummary() {
    if (!workflow.success) {
        def err_lines = [
            "=========================================================================",
            " Pipeline failed after ${workflow.duration}",
            " Error          : ${workflow.errorMessage ?: 'See .nextflow.log for details'}",
            "=========================================================================",
        ]
        log.error err_lines.join('\n')
        return
    }

    def effective_task_id = params.task_id ?: 'local'
    def effective_prefix = params.output_prefix ?: "massivekb_${effective_task_id}"
    def outdir_str = params.outdir ? params.outdir.toString() : "results_${effective_task_id}"
    def stats = [:]
    def coverage_report_exists = false
    try {
        def outdir_path = file(outdir_str)
        def summary_file = outdir_path.resolve('processing_summary.txt')
        if (summary_file.isFile()) {
            summary_file.readLines('UTF-8').each { line ->
                def sep = line.indexOf(':')
                if (sep > 0 && !line.startsWith('===')) {
                    stats[line.substring(0, sep).trim()] = line.substring(sep + 1).trim()
                }
            }
        }
        coverage_report_exists = outdir_path.resolve('source_coverage_report.txt').isFile()
    } catch (Exception _ignored) {
        // Non-fatal: e.g. remote object store or stub run.
    }

    def failed_n = stats['Failed'] ? (stats['Failed'] as int) : 0
    def done_lines = [
        "=========================================================================",
        " Pipeline completed in ${workflow.duration}",
    ]
    if (stats['Total runs']) {
        def fail_suffix = failed_n > 0 ? ", ${failed_n} failed" : ''
        done_lines << " Runs           : ${stats['Succeeded']}/${stats['Total runs']} succeeded (${stats['Success rate']})${fail_suffix}"
        def target_str = stats['Target PSMs requested'] ? "; ${stats['Target PSMs requested']} target PSMs" : ''
        done_lines << " Spectra        : ${stats['MS2 spectra extracted']} MS2, ${stats['MS1 spectra extracted']} MS1 (${stats['Total spectra extracted']} total${target_str})"
    }
    if (stats['Dataset coverage']) {
        def retained_str = stats['PSMs retained'] ? "${stats['PSMs retained']} PSMs retained; " : ''
        def run_cov_str = stats['Run coverage'] ? ", runs ${stats['Run coverage']}" : ''
        def eff_str = stats['Effective datasets'] ? "; effective datasets ${stats['Effective datasets']}" : ''
        done_lines << " Coverage       : ${retained_str}datasets ${stats['Dataset coverage']}${run_cov_str}${eff_str}"
    }
    done_lines << " Outputs        : ${outdir_str}/${effective_prefix}.${params.output_format}"
    done_lines << "                  ${outdir_str}/processing_summary.txt"
    if (coverage_report_exists) {
        done_lines << "                  ${outdir_str}/source_coverage_report.txt"
    }
    if (failed_n > 0) {
        done_lines << " Failures       : ${outdir_str}/failed_processes.csv"
        done_lines << "                  Re-run with --retry_failed ${outdir_str}/failed_processes.csv"
    }
    done_lines << "========================================================================="
    log.info done_lines.join('\n')
}

workflow {
    if (params.help) {
        helpMessage()
        return
    }
    workflow.onComplete = { logCompletionSummary() }
    MASSIVEKB_EXTRACT()
}
