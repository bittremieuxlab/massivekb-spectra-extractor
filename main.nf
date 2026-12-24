#!/usr/bin/env nextflow

/*
 * MassIVE-KB spectral reference extraction pipeline entry point.
 */

include { MASSIVEKB_EXTRACT; resolveDefaultTaskStem } from './workflows/massivekb_extract'

def helpMessage() {
    log.info """
    =========================================================================
     MassIVE-KB Spectra Extractor (v${workflow.manifest.version})
    =========================================================================
    Usage:
      nextflow run bittremieux-lab/massivekb-spectra-extractor --task_id <ID> [options]
      nextflow run . -profile test,uv

    Input / Output:
      --task_id                        MassIVE-KB ProteoSAFe task ID (or comma-separated IDs to combine; or use --metadata_tsv)
      --metadata_tsv                   Local metadata TSV path (or comma-separated paths to combine; skips DOWNLOAD_METADATA)
      --outdir                         Output directory (default: results_<task_id(s)>)
      --output_prefix                  Merged file prefix (default: massivekb_<task_id(s)>)
      --output_format                  'mzpeak' (default) or 'mgf'
      --publish_dir_mode               publishDir mode: copy, link, move, symlink (default: copy)
      --intermediate_compression_level Per-batch Zstd compression level (default: 1)
      --compression_level              Final merged Zstd compression level (default: 3)

    Flanking MS1 Selection:
      --ms1_flanking_scans             Flanking MS1 scans: N (symmetric), 'before,after' (e.g. '1,0' for parent MS1 only), or 0/'0,0' for MS2 only (default: 0)
      --ms1_rt_window                  RT window in seconds: W (symmetric), 'before,after' (e.g. '30,0'), or null/0/'0,0' to disable (default: null)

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
      --http_timeout                   HTTP timeout in seconds (default: 600)
      --http_max_retries               HTTP retry count for metadata download (default: 3)
      --ftp_host                       FTP hostname (default: massive-ftp.ucsd.edu)
      --ftp_timeout                    FTP socket timeout in seconds (default: 60)
      --ftp_max_retries                In-process FTP retry attempts (default: 3)
      --ftp_roots                      Comma-separated FTP roots ('' for rootless FTP)
      --massive_path_rewrites          Apply MassIVE-KB path rewrites (default: true)
      --local_mirror_dir               Read-only local spectrum mirror checked before FTP
      --download_cache_dir             Optional write-through download cache for fast reruns
      --retry_failed                   Optional failed_processes.csv to retry only failed runs

    Dataset Splitting (optional; disabled by default):
      --split_dataset                  Enable sequence-disjoint train/val/test splitting (default: false)
      --split_ratios                   Train,val,test canonical peptide ratios, e.g. '80,10,10' (default: null -> 80,10,10)
      --val_size                       Absolute validation canonical peptide target; pair with --test_size (default: null)
      --test_size                      Absolute test canonical peptide target; pair with --val_size (default: null)
      --split_max_edit_distance        Max normalized Levenshtein distance in [0, 1) (default: 0.2)
      --split_link_substrings          Link nested missed-cleavage substrings (default: true)
      --split_min_substring_length     Min nested substring length in residues (default: 6)
      --split_max_cluster_fraction     Max cluster peptide fraction cap in (0, 1] (default: 0.005)
      --split_seed                     Random seed for deterministic splitting (default: 42)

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

    def default_stem = resolveDefaultTaskStem(params.task_id)
    def effective_prefix = params.output_prefix ?: "massivekb_${default_stem}"
    def outdir_str = params.outdir ? params.outdir.toString() : "results_${default_stem}"
    def split_flag = (
        (params.split_dataset instanceof Boolean)
            ? params.split_dataset
            : (params.split_dataset != null && params.split_dataset.toString().trim().toLowerCase() == 'true')
    )
    def split_enabled = (
        split_flag ||
        params.split_ratios != null ||
        params.val_size != null ||
        params.test_size != null
    )
    def stats = [:]
    def combine_stats_exists = false
    def coverage_report_exists = false
    def split_report_file = null
    def split_stats = [:]
    def split_sections = [:]
    def split_files = []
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
        combine_stats_exists = outdir_path.resolve('combine_metadata_stats.json').isFile()
        coverage_report_exists = outdir_path.resolve('source_coverage_report.txt').isFile()
        def cand_report = outdir_path.resolve('split_report.txt')
        if (split_enabled && cand_report.isFile()) {
            split_report_file = cand_report
            def current_section = null
            def skipped_splits = [] as Set
            cand_report.readLines('UTF-8').each { line ->
                def trimmed = line.trim()
                if (trimmed in ['[train]', '[val]', '[test]']) {
                    current_section = trimmed.substring(1, trimmed.length() - 1)
                    split_sections[current_section] = [:]
                    return
                }
                if (current_section != null && !line.startsWith(' ') && !trimmed.isEmpty()) {
                    current_section = null
                }
                if (current_section != null && line.startsWith(' ')) {
                    def sec_sep = trimmed.indexOf(':')
                    if (sec_sep > 0) {
                        def sec_key = trimmed.substring(0, sec_sep).trim()
                        def sec_val = trimmed.substring(sec_sep + 1).trim()
                        split_sections[current_section][sec_key] = sec_val
                        if (sec_key == 'Output file' && sec_val.contains('skipped (target=0)')) {
                            skipped_splits << current_section
                        }
                    }
                    return
                }
                def sep = line.indexOf(':')
                if (
                    sep > 0 &&
                    !line.startsWith(' ') &&
                    !line.startsWith('===') &&
                    !line.startsWith('---') &&
                    !line.startsWith('[')
                ) {
                    split_stats[line.substring(0, sep).trim()] = line.substring(sep + 1).trim()
                }
            }
            def out_ext = params.output_format ? params.output_format.toString() : 'mzpeak'
            ['train', 'val', 'test'].each { sname ->
                if (skipped_splits.contains(sname)) {
                    return
                }
                def spath = outdir_path.resolve("${effective_prefix}_${sname}.${out_ext}")
                if (spath.isFile()) {
                    split_files << "${outdir_str}/${effective_prefix}_${sname}.${out_ext}"
                }
            }
        }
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
    if (stats['Input sources']) {
        def dup_str = stats['Exact duplicates dropped'] ? ", ${stats['Exact duplicates dropped']} duplicates dropped" : ''
        def conf_str = stats['Conflicting scans dropped'] ? ", ${stats['Conflicting scans dropped']} conflicting scans dropped" : ''
        done_lines << " Combined       : ${stats['Input sources']}; ${stats['Retained PSMs'] ?: ''} PSMs retained${dup_str}${conf_str}"
    }
    if (stats['Dataset coverage']) {
        def retained_str = stats['PSMs retained'] ? "${stats['PSMs retained']} PSMs retained; " : ''
        def run_cov_str = stats['Run coverage'] ? ", runs ${stats['Run coverage']}" : ''
        def eff_str = stats['Effective datasets'] ? "; effective datasets ${stats['Effective datasets']}" : ''
        done_lines << " Coverage       : ${retained_str}datasets ${stats['Dataset coverage']}${run_cov_str}${eff_str}"
    }
    if (split_report_file != null) {
        def first_out = split_files ? split_files[0] : "${outdir_str}/split_report.txt"
        done_lines << " Outputs        : ${first_out}"
        split_files.drop(1).each { sf ->
            done_lines << "                  ${sf}"
        }
        if (split_files) {
            done_lines << "                  ${outdir_str}/split_report.txt"
        }
        done_lines << "                  ${outdir_str}/split_stats.json"
        done_lines << "                  ${outdir_str}/processing_summary.txt"
        if (combine_stats_exists) {
            done_lines << "                  ${outdir_str}/combine_metadata_stats.json"
        }
        if (coverage_report_exists) {
            done_lines << "                  ${outdir_str}/source_coverage_report.txt"
        }
        if (split_stats['Train peptides'] || split_stats['Validation peptides'] || split_stats['Test peptides']) {
            done_lines << " Splits         : train=${split_stats['Train peptides'] ?: '0'} | val=${split_stats['Validation peptides'] ?: '0'} | test=${split_stats['Test peptides'] ?: '0'}"
        }
        if (split_stats['Train PSMs'] || split_stats['Validation PSMs'] || split_stats['Test PSMs']) {
            done_lines << " Split PSMs     : train=${split_stats['Train PSMs'] ?: '0'} | val=${split_stats['Validation PSMs'] ?: '0'} | test=${split_stats['Test PSMs'] ?: '0'}"
        }
        if (split_sections) {
            def pep_parts = ['train', 'val', 'test'].collect { sname ->
                def sec = split_sections[sname] ?: [:]
                def canon_n = sec['Unique canonical peptides'] ?: '0'
                def ann_n = sec['Unique raw annotations'] ?: '0'
                return "${sname}=${canon_n} (${ann_n} ann.)"
            }
            def tot_parts = []
            if (split_stats['Unique canonical peptides']) {
                tot_parts << "${split_stats['Unique canonical peptides']} canonical"
            }
            if (split_stats['Unique raw annotations']) {
                tot_parts << "${split_stats['Unique raw annotations']} ann."
            }
            if (split_stats['Final clusters']) {
                tot_parts << "${split_stats['Final clusters']} clusters"
            }
            def tot_suffix = tot_parts ? " [${tot_parts.join(', ')} total]" : ''
            done_lines << " Peptides       : ${pep_parts.join(' | ')}${tot_suffix}"

            def len_parts = []
            ['train', 'val', 'test'].each { sname ->
                def sec = split_sections[sname] ?: [:]
                def raw_len = sec['Canonical length stats']
                if (!raw_len || raw_len == 'n/a') {
                    return
                }
                def lmap = [:]
                raw_len.split(',').each { tok ->
                    def kv = tok.trim().split('=', 2)
                    if (kv.size() == 2) {
                        lmap[kv[0].trim()] = kv[1].trim()
                    }
                }
                if (lmap['median'] && lmap['mean']) {
                    len_parts << "${sname}=${lmap['median']} med (mean ${lmap['mean']})"
                }
            }
            if (len_parts) {
                done_lines << " Peptide len    : ${len_parts.join(' | ')}"
            }
        }
        if (split_stats['Cross-split edit edges']) {
            def sub_suffix = split_stats['Cross-split substring edges']
                ? ", cross-split substring=${split_stats['Cross-split substring edges']}"
                : ''
            done_lines << " Leakage        : canonical overlap=${split_stats['Canonical peptide overlap'] ?: '0'}, cross-split edit=${split_stats['Cross-split edit edges']}${sub_suffix}"
        }
    } else {
        done_lines << " Outputs        : ${outdir_str}/${effective_prefix}.${params.output_format}"
        done_lines << "                  ${outdir_str}/processing_summary.txt"
        if (combine_stats_exists) {
            done_lines << "                  ${outdir_str}/combine_metadata_stats.json"
        }
        if (coverage_report_exists) {
            done_lines << "                  ${outdir_str}/source_coverage_report.txt"
        }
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
