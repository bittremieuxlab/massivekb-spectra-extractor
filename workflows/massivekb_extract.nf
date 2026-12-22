/*
 * Primary DSL2 workflow: download (or read local) MassIVE-KB PSM metadata,
 * partition into dataset-scoped run batches, stream-extract MS2 + optional
 * flanking MS1 spectra, merge into a single multi-source mzPeak (or MGF)
 * archive, and summarize outcomes.
 */

include { DOWNLOAD_METADATA } from '../modules/local/download_metadata/main'
include { FILTER_PSMS       } from '../modules/local/filter_psms/main'
include { GROUP_TSV         } from '../modules/local/group_tsv/main'
include { EXTRACT_RUN       } from '../modules/local/extract_run/main'
include { MERGE_SPECTRA     } from '../modules/local/merge_spectra/main'
include { SUMMARIZE_RUNS    } from '../modules/local/summarize_runs/main'

workflow MASSIVEKB_EXTRACT {
    main:
    if (!params.task_id && !params.metadata_tsv) {
        error "Provide --task_id YOUR_MASSIVE_TASK_ID (or --metadata_tsv PATH)."
    }
    def safe_id_regex = '^[A-Za-z0-9][A-Za-z0-9._-]*$'
    if (params.task_id != null) {
        def raw_tid = params.task_id.toString()
        if (!raw_tid.matches(safe_id_regex) || raw_tid.contains('..')) {
            error "Invalid --task_id '${raw_tid}': must match ^[A-Za-z0-9][A-Za-z0-9._-]*\$ without '..'."
        }
    }
    if (params.output_prefix != null) {
        def raw_pref = params.output_prefix.toString()
        if (!raw_pref.matches(safe_id_regex) || raw_pref.contains('..')) {
            error "Invalid --output_prefix '${raw_pref}': must match ^[A-Za-z0-9][A-Za-z0-9._-]*\$ without '..'."
        }
    }
    if (!(params.output_format in ['mzpeak', 'mgf'])) {
        error "Unsupported --output_format '${params.output_format}'. Use 'mzpeak' or 'mgf'."
    }
    if ((params.ms1_flanking_scans as int) < 0) {
        error "--ms1_flanking_scans must be >= 0 (got ${params.ms1_flanking_scans})."
    }
    if (params.ms1_rt_window != null && (params.ms1_rt_window as double) <= 0) {
        error "--ms1_rt_window must be > 0 when specified (got ${params.ms1_rt_window})."
    }
    if ((params.runs_per_task as int) < 1) {
        error "--runs_per_task must be >= 1 (got ${params.runs_per_task})."
    }
    if (params.max_psms_per_peptidoform != null && (params.max_psms_per_peptidoform as int) < 0) {
        error "--max_psms_per_peptidoform must be >= 0 or null (got ${params.max_psms_per_peptidoform})."
    }
    if (params.filter_seed == null || params.filter_seed instanceof Boolean) {
        error "--filter_seed must be an integer (got ${params.filter_seed})."
    }
    def effective_filter_seed = params.filter_seed as long
    if ((params.filter_passes as int) < 1) {
        error "--filter_passes must be >= 1 (got ${params.filter_passes})."
    }
    if ((params.intermediate_compression_level as int) < 1 || (params.intermediate_compression_level as int) > 22) {
        error "--intermediate_compression_level must be in 1..22 (got ${params.intermediate_compression_level})."
    }
    if ((params.compression_level as int) < 1 || (params.compression_level as int) > 22) {
        error "--compression_level must be in 1..22 (got ${params.compression_level})."
    }
    if ((params.max_download_forks as int) < 1) {
        error "--max_download_forks must be >= 1 (got ${params.max_download_forks})."
    }
    if ((params.max_retries as int) < 0) {
        error "--max_retries must be >= 0 (got ${params.max_retries})."
    }
    if ((params.http_timeout as double) <= 0) {
        error "--http_timeout must be > 0 (got ${params.http_timeout})."
    }
    if ((params.http_max_retries as int) < 1) {
        error "--http_max_retries must be >= 1 (got ${params.http_max_retries})."
    }
    if ((params.ftp_timeout as double) <= 0) {
        error "--ftp_timeout must be > 0 (got ${params.ftp_timeout})."
    }
    if ((params.ftp_max_retries as int) < 1) {
        error "--ftp_max_retries must be >= 1 (got ${params.ftp_max_retries})."
    }
    if (!(params.publish_dir_mode in ['copy', 'link', 'move', 'symlink', 'rellink'])) {
        error "Unsupported --publish_dir_mode '${params.publish_dir_mode}'."
    }

    def string_params = [
        group_column     : params.group_column,
        scan_column      : params.scan_column,
        annotation_column: params.annotation_column,
        charge_column    : params.charge_column,
        proteosafe_url   : params.proteosafe_url,
        proteosafe_view  : params.proteosafe_view,
        ftp_host         : params.ftp_host,
        ftp_roots        : params.ftp_roots,
    ]
    string_params.each { k, v ->
        if (v != null && (v.toString().contains('\n') || v.toString().contains('\r') || v.toString().contains('\0'))) {
            error "Parameter --${k} must not contain control characters."
        }
    }

    def effective_task_id = params.task_id ?: 'local'
    def effective_prefix = params.output_prefix ?: "massivekb_${effective_task_id}"
    def effective_outdir = params.outdir ?: "results_${effective_task_id}"
    def rt_window_str = params.ms1_rt_window != null ? params.ms1_rt_window.toString() : ''
    def ftp_roots_str = params.ftp_roots != null ? params.ftp_roots.toString() : '__AUTO__'
    def mirror_str = params.local_mirror_dir ? params.local_mirror_dir.toString() : ''
    def local_mirror_input = params.local_mirror_dir
        ? file(params.local_mirror_dir, checkIfExists: true)
        : []
    def cache_str = ''
    if (params.download_cache_dir) {
        def raw_cache = params.download_cache_dir.toString()
        cache_str = raw_cache.contains('://')
            ? raw_cache
            : file(raw_cache).toAbsolutePath().toString()
    }
    def ann_col = params.annotation_column ?: ''
    def chg_col = params.charge_column ?: ''
    def filter_enabled = (params.max_psms_per_peptidoform != null && (params.max_psms_per_peptidoform as int) > 0)
    if (filter_enabled && (!ann_col.toString().trim() || !chg_col.toString().trim())) {
        error "--max_psms_per_peptidoform requires both --annotation_column and --charge_column (or set --max_psms_per_peptidoform 0 to disable filtering)."
    }
    def retry_failed_file = params.retry_failed
        ? file(params.retry_failed, checkIfExists: true)
        : []

    def input_desc = params.metadata_tsv
        ? "metadata_tsv=${params.metadata_tsv}"
        : "task_id=${effective_task_id} (ProteoSAFe)"
    def ms1_parts = []
    if ((params.ms1_flanking_scans as int) > 0) {
        ms1_parts << "+/-${params.ms1_flanking_scans} scans"
    }
    if (params.ms1_rt_window != null) {
        ms1_parts << "+/-${params.ms1_rt_window} s"
    }
    def ms1_desc = ms1_parts ? ms1_parts.join(', ') : 'disabled (MS2 only)'
    def filter_desc = filter_enabled
        ? "max ${params.max_psms_per_peptidoform} PSMs/peptidoform ion (seed=${effective_filter_seed}, passes=${params.filter_passes}, ProForma 2.0)"
        : 'disabled (all PSMs retained, ProForma 2.0 conversion enabled)'
    def banner_lines = [
        "=========================================================================",
        " MassIVE-KB Spectra Extractor v${workflow.manifest.version}",
        "=========================================================================",
        " Input          : ${input_desc}",
        " Output         : ${effective_outdir}/${effective_prefix}.${params.output_format} (${params.output_format})",
        " Flanking MS1   : ${ms1_desc}",
        " PSM filtering  : ${filter_desc}",
        " Batching       : ${params.runs_per_task} runs/task, max ${params.max_download_forks} concurrent tasks",
    ]
    if (mirror_str) {
        banner_lines << " Local mirror   : ${mirror_str}"
    }
    if (cache_str) {
        banner_lines << " Download cache : ${cache_str}"
    }
    if (params.retry_failed) {
        banner_lines << " Retry filter   : ${params.retry_failed}"
    }
    banner_lines << "========================================================================="
    log.info banner_lines.join('\n')

    metadata_ch = params.metadata_tsv
        ? channel.fromPath(params.metadata_tsv, checkIfExists: true)
        : DOWNLOAD_METADATA(
            effective_task_id,
            params.proteosafe_url,
            params.proteosafe_view,
            params.http_timeout,
            params.http_max_retries,
        ).metadata_tsv

    if (filter_enabled) {
        filtered = FILTER_PSMS(
            metadata_ch,
            params.group_column,
            ann_col,
            chg_col,
            params.max_psms_per_peptidoform as int,
            effective_filter_seed,
            params.filter_passes as int,
            params.massive_path_rewrites,
        )
        group_input_ch = filtered.filtered_tsv
        filter_stats_input = filtered.coverage_stats
        coverage_report_ch = filtered.coverage_report
        coverage_stats_ch = filtered.coverage_stats
    } else {
        group_input_ch = metadata_ch
        filter_stats_input = []
        coverage_report_ch = channel.empty()
        coverage_stats_ch = channel.empty()
    }

    grouped = GROUP_TSV(
        group_input_ch,
        params.group_column,
        params.scan_column,
        ann_col,
        chg_col,
        params.runs_per_task,
        params.massive_path_rewrites,
        retry_failed_file,
    )

    group_ch = grouped.group_tsvs
        .flatMap { items -> (items instanceof List) ? items : [items] }
        .map { tsv -> tuple(tsv.baseName, tsv) }

    extracted = EXTRACT_RUN(
        group_ch,
        params.output_format,
        params.group_column,
        params.scan_column,
        ann_col,
        chg_col,
        params.ms1_flanking_scans,
        rt_window_str,
        effective_task_id,
        params.intermediate_compression_level,
        params.ftp_host,
        params.ftp_timeout,
        params.ftp_max_retries,
        ftp_roots_str,
        params.massive_path_rewrites,
        local_mirror_input,
        cache_str,
    )

    merged = MERGE_SPECTRA(
        extracted.spectra.toList(),
        params.output_format,
        effective_task_id,
        effective_prefix,
        params.ms1_flanking_scans,
        rt_window_str,
        params.compression_level,
    )

    summarized = SUMMARIZE_RUNS(
        grouped.manifest,
        extracted.stats.toList(),
        effective_task_id,
        filter_stats_input,
    )

    emit:
    spectra         = merged.merged
    summary         = summarized.summary
    failed_csv      = summarized.failed_csv
    coverage_report = coverage_report_ch
    coverage_stats  = coverage_stats_ch
}
