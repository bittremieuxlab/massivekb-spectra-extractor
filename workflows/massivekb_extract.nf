/*
 * Primary DSL2 workflow: download (or read local) MassIVE-KB PSM metadata,
 * partition into dataset-scoped run batches, stream-extract MS2 + optional
 * flanking MS1 spectra, merge into a single multi-source mzPeak (or MGF)
 * archive or split into sequence-disjoint train/val/test mzPeak archives,
 * and summarize outcomes.
 */

include { DOWNLOAD_METADATA } from '../modules/local/download_metadata/main'
include { COMBINE_METADATA  } from '../modules/local/combine_metadata/main'
include { FILTER_PSMS       } from '../modules/local/filter_psms/main'
include { GROUP_TSV         } from '../modules/local/group_tsv/main'
include { EXTRACT_RUN       } from '../modules/local/extract_run/main'
include { MERGE_SPECTRA     } from '../modules/local/merge_spectra/main'
include { SPLIT_SPECTRA     } from '../modules/local/split_spectra/main'
include { SUMMARIZE_RUNS    } from '../modules/local/summarize_runs/main'

def parseBoolParam(String flagName, Object rawVal) {
    if (rawVal instanceof Boolean) {
        return rawVal
    }
    if (rawVal instanceof CharSequence) {
        def norm = rawVal.toString().trim().toLowerCase()
        if (norm == 'true') {
            return true
        }
        if (norm == 'false') {
            return false
        }
    }
    error "${flagName} must be true or false (got ${rawVal})."
}

def formatRtNum(double val) {
    def clean = (val == 0.0d) ? 0.0d : val
    if (clean == Math.rint(clean) && Math.abs(clean) < 1e15d) {
        return Long.toString(clean as long)
    }
    return Double.toString(clean)
}

def parseMs1FlankingScans(Object rawVal) {
    if (rawVal == null || rawVal instanceof Boolean) {
        error "--ms1_flanking_scans must be a non-negative integer or 'before,after' pair (got ${rawVal})."
    }
    def text = rawVal.toString().trim()
    if (!text) {
        error "--ms1_flanking_scans must not be empty."
    }
    def parts = text.split('[,/:]', -1) as List
    if (!(parts.size() in [1, 2]) || !parts.every { p -> p.toString().trim().matches('^[0-9]+$') }) {
        error "--ms1_flanking_scans must be a non-negative integer or 'before,after' pair (got ${rawVal})."
    }
    def nums = parts.collect { p ->
        try {
            return Integer.parseInt(p.toString().trim())
        } catch (NumberFormatException _exc) {
            error "--ms1_flanking_scans value out of integer range (got ${rawVal})."
        }
    }
    def before = nums[0] as int
    def after = (nums.size() == 1 ? nums[0] : nums[1]) as int
    def canonical = (before == after) ? "${before}" : "${before},${after}"
    return [before: before, after: after, canonical: canonical]
}

def parseMs1RtWindow(Object rawVal) {
    if (rawVal == null) {
        return null
    }
    if (rawVal instanceof Boolean) {
        error "--ms1_rt_window must be a non-negative number or 'before,after' pair (got ${rawVal})."
    }
    def text = rawVal.toString().trim()
    if (!text) {
        error "--ms1_rt_window must not be empty when specified."
    }
    def num_regex = '^(?:\\d+(?:\\.\\d*)?|\\.\\d+)(?:[eE][+-]?\\d+)?$'
    def parts = text.split('[,/:]', -1) as List
    if (!(parts.size() in [1, 2]) || !parts.every { p -> p.toString().trim().matches(num_regex) }) {
        error "--ms1_rt_window must be a non-negative number or 'before,after' pair (got ${rawVal})."
    }
    def vals = parts.collect { p ->
        def v = Double.parseDouble(p.toString().trim())
        if (!Double.isFinite(v) || v < 0.0d) {
            error "--ms1_rt_window must be finite and >= 0 (got ${rawVal})."
        }
        return (v == 0.0d) ? 0.0d : v
    }
    def before = vals[0] as double
    def after = (vals.size() == 1 ? vals[0] : vals[1]) as double
    def beforeStr = formatRtNum(before)
    def afterStr = formatRtNum(after)
    def canonical = (before == after) ? beforeStr : "${beforeStr},${afterStr}"
    return [
        before   : before,
        after    : after,
        beforeStr: beforeStr,
        afterStr : afterStr,
        canonical: canonical,
    ]
}

def parseTaskIds(Object rawVal) {
    if (rawVal == null) {
        return []
    }
    if (rawVal instanceof Boolean) {
        error "Invalid --task_id '${rawVal}': expected one or more comma-separated task IDs."
    }
    def raw_items = []
    if (rawVal instanceof List) {
        if (rawVal.isEmpty()) {
            error "Invalid --task_id: list must not be empty."
        }
        rawVal.each { item ->
            if (item == null || item instanceof Boolean) {
                error "Invalid --task_id entry '${item}': expected string or integer."
            }
            if (!(item instanceof CharSequence || item instanceof Integer || item instanceof Long || item instanceof BigInteger)) {
                error "Invalid --task_id entry '${item}': expected string or integer."
            }
            raw_items << item.toString()
        }
    } else if (rawVal instanceof CharSequence) {
        def text = rawVal.toString()
        if (!text.trim()) {
            error "Invalid --task_id '${rawVal}': must not be empty."
        }
        raw_items = text.split(',', -1) as List
    } else if (rawVal instanceof Integer || rawVal instanceof Long || rawVal instanceof BigInteger) {
        raw_items = [rawVal.toString()]
    } else {
        error "Invalid --task_id '${rawVal}': expected string, integer, or list."
    }

    def safe_id_regex = '^[A-Za-z0-9][A-Za-z0-9._-]*$'
    def seen = [] as Set
    def parsed = []
    raw_items.each { raw ->
        def tid = raw.toString().trim()
        if (tid.toLowerCase() in ['true', 'false']) {
            error "Invalid --task_id '${rawVal}': boolean value not allowed; provide one or more task IDs."
        }
        if (!tid || !tid.matches(safe_id_regex) || tid.contains('..')) {
            error "Invalid --task_id '${rawVal}': each ID must match ^[A-Za-z0-9][A-Za-z0-9._-]*\$ without '..'."
        }
        if (seen.contains(tid)) {
            error "Duplicate --task_id '${tid}' in '${rawVal}'."
        }
        seen << tid
        parsed << tid
    }
    return parsed
}

def resolveDefaultTaskStem(Object rawVal) {
    if (rawVal == null || rawVal instanceof Boolean) {
        return 'local'
    }
    def raw_items = (rawVal instanceof List)
        ? rawVal.collect { item -> item != null ? item.toString().trim() : '' }
        : rawVal.toString().split(',', -1).collect { item -> item.trim() }
    def ids = raw_items.findAll { item -> item }
    if (!ids) {
        return 'local'
    }
    if (ids.size() == 1) {
        return ids[0]
    }
    def joined = ids.join('_')
    if (joined.length() <= 80) {
        return joined
    }
    def tag = Integer.toHexString(ids.join(',').hashCode()).padLeft(8, '0')
    def lead = ids[0].length() > 32 ? ids[0].substring(0, 32) : ids[0]
    return "${lead}_plus${ids.size() - 1}_${tag}"
}

def parseMetadataTsvs(Object rawVal) {
    if (rawVal == null) {
        return []
    }
    if (rawVal instanceof Boolean) {
        error "Invalid --metadata_tsv '${rawVal}': expected one or more file paths."
    }
    def raw_items = []
    if (rawVal instanceof List) {
        if (rawVal.isEmpty()) {
            error "Invalid --metadata_tsv: list must not be empty."
        }
        rawVal.each { item ->
            if (item == null || item instanceof Boolean) {
                error "Invalid --metadata_tsv entry '${item}': expected file path."
            }
            raw_items << item.toString().trim()
        }
    } else if (rawVal instanceof CharSequence) {
        def raw_str = rawVal.toString().trim()
        if (!raw_str) {
            error "Invalid --metadata_tsv '${rawVal}': must not be empty."
        }
        if (raw_str.contains(',') && !file(raw_str, glob: false).isFile()) {
            raw_items = (raw_str.split(',', -1) as List).collect { p -> p.toString().trim() }
        } else {
            raw_items = [raw_str]
        }
    } else {
        error "Invalid --metadata_tsv '${rawVal}': expected file path(s)."
    }

    def seen = [] as Set
    def resolved = []
    raw_items.each { item ->
        if (!item) {
            error "Invalid --metadata_tsv '${rawVal}': empty path segment."
        }
        def p = file(item, glob: false, checkIfExists: true)
        if (!p.isFile()) {
            error "Invalid --metadata_tsv '${item}': expected a file path, not a directory."
        }
        def norm_key = item.contains('://')
            ? p.toUriString()
            : p.toAbsolutePath().normalize().toString()
        if (seen.contains(norm_key)) {
            error "Duplicate --metadata_tsv path '${item}'."
        }
        seen << norm_key
        resolved << p
    }
    return resolved
}

def deriveMetadataSourceLabels(List metadataFiles, List taskIds) {
    if (taskIds && taskIds.size() == metadataFiles.size()) {
        return taskIds
    }
    def names = metadataFiles.collect { p -> p.name.toString() }
    if (names.toSet().size() == names.size()) {
        return names
    }
    def parent_names = metadataFiles.collect { p ->
        def parent = p.parent
        return parent ? "${parent.name}/${p.name}" : p.name.toString()
    }
    if (parent_names.toSet().size() == parent_names.size()) {
        return parent_names
    }
    def indexed = []
    metadataFiles.eachWithIndex { p, idx ->
        indexed << "${p.name}#${idx + 1}"
    }
    return indexed
}

workflow MASSIVEKB_EXTRACT {
    main:
    def task_ids = parseTaskIds(params.task_id)
    def metadata_files = parseMetadataTsvs(params.metadata_tsv)
    if (!task_ids && !metadata_files) {
        error "Provide --task_id YOUR_MASSIVE_TASK_ID (comma-separated for multiple) or --metadata_tsv PATH."
    }
    def safe_id_regex = '^[A-Za-z0-9][A-Za-z0-9._-]*$'
    if (params.output_prefix != null) {
        def raw_pref = params.output_prefix.toString()
        if (!raw_pref.matches(safe_id_regex) || raw_pref.contains('..')) {
            error "Invalid --output_prefix '${raw_pref}': must match ^[A-Za-z0-9][A-Za-z0-9._-]*\$ without '..'."
        }
    }
    if (!(params.output_format in ['mzpeak', 'mgf'])) {
        error "Unsupported --output_format '${params.output_format}'. Use 'mzpeak' or 'mgf'."
    }
    def flank_spec = parseMs1FlankingScans(params.ms1_flanking_scans)
    def rt_spec = parseMs1RtWindow(params.ms1_rt_window)
    def scans_active = (flank_spec.before > 0 || flank_spec.after > 0)
    def rt_active = (rt_spec != null && (rt_spec.before > 0.0d || rt_spec.after > 0.0d))
    if (scans_active && rt_active) {
        def before_ok = (flank_spec.before > 0 && rt_spec.before > 0.0d)
        def after_ok = (flank_spec.after > 0 && rt_spec.after > 0.0d)
        if (!before_ok && !after_ok) {
            error "--ms1_flanking_scans (${flank_spec.canonical}) and --ms1_rt_window (${rt_spec.canonical}) have no overlapping active side."
        }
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
        split_ratios     : params.split_ratios,
    ]
    string_params.each { k, v ->
        if (v != null && (v.toString().contains('\n') || v.toString().contains('\r') || v.toString().contains('\0'))) {
            error "Parameter --${k} must not contain control characters."
        }
    }

    def split_dataset_flag = parseBoolParam('--split_dataset', params.split_dataset)
    def split_enabled = (
        split_dataset_flag ||
        params.split_ratios != null ||
        params.val_size != null ||
        params.test_size != null
    )
    def effective_ratios_str = ''
    def val_size_str = ''
    def test_size_str = ''
    def active_split_names = ['train', 'val', 'test']
    def split_link_substrings_flag = true
    if (split_enabled) {
        if (params.output_format != 'mzpeak') {
            error "Dataset splitting requires --output_format 'mzpeak' (got '${params.output_format}')."
        }
        if (params.annotation_column == null || params.annotation_column instanceof Boolean || params.annotation_column.toString().trim() == '') {
            error "Dataset splitting requires a non-empty --annotation_column."
        }
        def has_ratios = params.split_ratios != null
        def has_val = params.val_size != null
        def has_test = params.test_size != null
        if (has_ratios && (has_val || has_test)) {
            error "Specify either --split_ratios or both --val_size and --test_size, not both."
        }
        if (has_val != has_test) {
            error "Both --val_size and --test_size must be specified together for absolute split sizing."
        }
        def num_regex = '^(?:\\d+(?:\\.\\d*)?|\\.\\d+)(?:[eE][+-]?\\d+)?$'
        def int_regex = '^-?\\d+$'
        if (has_ratios) {
            def raw_ratios = params.split_ratios.toString().trim()
            def parts = raw_ratios.split('[,/:]', -1) as List
            if (parts.size() != 3 || !parts.every { p -> p.toString().trim().matches(num_regex) }) {
                error "Invalid --split_ratios '${raw_ratios}': expected three non-negative numbers (train,val,test)."
            }
            def vals = parts.collect { p -> p.toString().trim() as double }
            if (!vals.every { v -> Double.isFinite(v) && v >= 0.0 }) {
                error "Invalid --split_ratios '${raw_ratios}': values must be finite and non-negative."
            }
            def total = vals[0] + vals[1] + vals[2]
            def is_fraction = vals.every { v -> v <= 1.0 } && Math.abs(total - 1.0) <= 1e-6
            def is_percent = Math.abs(total - 100.0) <= 1e-4
            if (!(is_fraction || is_percent)) {
                error "--split_ratios must sum to 1.0 or 100.0 (got ${total} from '${raw_ratios}')."
            }
            if (vals[0] <= 0.0) {
                error "--split_ratios train value must be > 0 (got '${raw_ratios}')."
            }
            if ((vals[1] + vals[2]) <= 0.0) {
                error "--split_ratios must allocate > 0 to val or test (got '${raw_ratios}')."
            }
            effective_ratios_str = raw_ratios
            def names = ['train', 'val', 'test']
            active_split_names = [0, 1, 2].findAll { idx -> vals[idx] > 0.0 }.collect { idx -> names[idx] }
        } else if (has_val && has_test) {
            def raw_val = params.val_size.toString().trim()
            def raw_test = params.test_size.toString().trim()
            if (
                params.val_size instanceof Boolean ||
                params.test_size instanceof Boolean ||
                !raw_val.matches(int_regex) ||
                !raw_test.matches(int_regex)
            ) {
                error "--val_size and --test_size must be integers (got val_size=${params.val_size}, test_size=${params.test_size})."
            }
            def val_num = raw_val as long
            def test_num = raw_test as long
            if (val_num < 0L || test_num < 0L) {
                error "--val_size and --test_size must be >= 0 (got val_size=${raw_val}, test_size=${raw_test})."
            }
            if ((val_num + test_num) <= 0L) {
                error "At least one of --val_size or --test_size must be > 0 (got val_size=${raw_val}, test_size=${raw_test})."
            }
            val_size_str = raw_val
            test_size_str = raw_test
            active_split_names = ['train']
            if (val_num > 0L) {
                active_split_names << 'val'
            }
            if (test_num > 0L) {
                active_split_names << 'test'
            }
        } else {
            effective_ratios_str = '80,10,10'
        }

        if (
            params.split_max_edit_distance == null ||
            params.split_max_edit_distance instanceof Boolean ||
            !params.split_max_edit_distance.toString().trim().matches(num_regex)
        ) {
            error "--split_max_edit_distance must be a number in [0, 1) (got ${params.split_max_edit_distance})."
        }
        def max_edit_val = params.split_max_edit_distance.toString().trim() as double
        if (!Double.isFinite(max_edit_val) || max_edit_val < 0.0 || max_edit_val >= 1.0) {
            error "--split_max_edit_distance must be in [0, 1) (got ${params.split_max_edit_distance})."
        }
        split_link_substrings_flag = parseBoolParam(
            '--split_link_substrings',
            params.split_link_substrings,
        )
        if (
            params.split_min_substring_length == null ||
            params.split_min_substring_length instanceof Boolean ||
            !params.split_min_substring_length.toString().trim().matches(int_regex) ||
            (params.split_min_substring_length.toString().trim() as long) < 1L
        ) {
            error "--split_min_substring_length must be >= 1 (got ${params.split_min_substring_length})."
        }
        if (
            params.split_max_cluster_fraction == null ||
            params.split_max_cluster_fraction instanceof Boolean ||
            !params.split_max_cluster_fraction.toString().trim().matches(num_regex)
        ) {
            error "--split_max_cluster_fraction must be a number in (0, 1] (got ${params.split_max_cluster_fraction})."
        }
        def max_cluster_val = params.split_max_cluster_fraction.toString().trim() as double
        if (!Double.isFinite(max_cluster_val) || max_cluster_val <= 0.0 || max_cluster_val > 1.0) {
            error "--split_max_cluster_fraction must be in (0, 1] (got ${params.split_max_cluster_fraction})."
        }
        if (
            params.split_seed == null ||
            params.split_seed instanceof Boolean ||
            !params.split_seed.toString().trim().matches(int_regex) ||
            (params.split_seed.toString().trim() as long) < 0L
        ) {
            error "--split_seed must be a non-negative integer (got ${params.split_seed})."
        }
    }

    def effective_task_id = task_ids ? task_ids.join(',') : 'local'
    def default_stem = resolveDefaultTaskStem(task_ids)
    def effective_prefix = params.output_prefix ?: "massivekb_${default_stem}"
    def effective_outdir = params.outdir ?: "results_${default_stem}"
    def flank_str = flank_spec.canonical
    def rt_window_str = rt_active ? rt_spec.canonical : ''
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

    def input_desc = metadata_files
        ? (
            metadata_files.size() == 1
                ? "metadata_tsv=${metadata_files[0]}"
                : "metadata_tsv=${metadata_files.collect { p -> p.toString() }.join(', ')} (${metadata_files.size()} local files)"
        )
        : (
            task_ids.size() == 1
                ? "task_id=${task_ids[0]} (ProteoSAFe)"
                : "task_ids=${task_ids.join(', ')} (${task_ids.size()} ProteoSAFe tasks)"
        )
    def ms1_parts = []
    if (scans_active) {
        if (flank_spec.before == flank_spec.after) {
            ms1_parts << "+/-${flank_spec.before} scans"
        } else {
            ms1_parts << "${flank_spec.before} before, ${flank_spec.after} after scans"
        }
    }
    if (rt_active) {
        if (rt_spec.before == rt_spec.after) {
            ms1_parts << "+/-${rt_spec.canonical} s"
        } else {
            ms1_parts << "${rt_spec.beforeStr} before, ${rt_spec.afterStr} after s"
        }
    }
    def ms1_desc = ms1_parts ? ms1_parts.join(', ') : 'disabled (MS2 only)'
    def filter_desc = filter_enabled
        ? "max ${params.max_psms_per_peptidoform} PSMs/peptidoform ion (seed=${effective_filter_seed}, passes=${params.filter_passes}, ProForma 2.0)"
        : 'disabled (all PSMs retained, ProForma 2.0 conversion enabled)'
    def output_desc = split_enabled
        ? "${effective_outdir}/${effective_prefix}_{${active_split_names.join(',')}}.mzpeak (split mzpeak)"
        : "${effective_outdir}/${effective_prefix}.${params.output_format} (${params.output_format})"
    def banner_lines = [
        "=========================================================================",
        " MassIVE-KB Spectra Extractor v${workflow.manifest.version}",
        "=========================================================================",
        " Input          : ${input_desc}",
        " Output         : ${output_desc}",
        " Flanking MS1   : ${ms1_desc}",
        " PSM filtering  : ${filter_desc}",
        " Batching       : ${params.runs_per_task} runs/task, max ${params.max_download_forks} concurrent tasks",
    ]
    if (split_enabled) {
        def split_size_desc = effective_ratios_str
            ? "ratios=${effective_ratios_str}"
            : "val_size=${val_size_str}, test_size=${test_size_str}"
        def sub_desc = split_link_substrings_flag
            ? "on (min_len=${params.split_min_substring_length})"
            : "off"
        banner_lines << " Splitting      : ${split_size_desc}, max_edit=${params.split_max_edit_distance}, substrings=${sub_desc}, max_cluster=${params.split_max_cluster_fraction}, seed=${params.split_seed}"
    }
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

    def needs_combine = (metadata_files.size() > 1) || (!metadata_files && task_ids.size() > 1)
    if (metadata_files) {
        if (metadata_files.size() == 1) {
            metadata_ch = channel.of(metadata_files[0])
            combine_stats_input = []
            combine_stats_ch = channel.empty()
        } else {
            def meta_labels = deriveMetadataSourceLabels(metadata_files, task_ids)
            combine_in_ch = channel.of(tuple(meta_labels, metadata_files))
        }
    } else {
        downloaded = DOWNLOAD_METADATA(
            channel.fromList(task_ids),
            params.proteosafe_url,
            params.proteosafe_view,
            params.http_timeout,
            params.http_max_retries,
        )
        if (task_ids.size() == 1) {
            metadata_ch = downloaded.metadata_tsv
            combine_stats_input = []
            combine_stats_ch = channel.empty()
        } else {
            combine_in_ch = downloaded.metadata
                .toList()
                .map { pairs ->
                    def order_map = [:]
                    task_ids.eachWithIndex { tid, idx -> order_map[tid] = idx }
                    def sorted_pairs = pairs.sort(false) { a, b -> order_map[a[0]] <=> order_map[b[0]] }
                    return tuple(
                        sorted_pairs.collect { pair -> pair[0] },
                        sorted_pairs.collect { pair -> pair[1] },
                    )
                }
        }
    }

    if (needs_combine) {
        combined = COMBINE_METADATA(
            combine_in_ch,
            params.group_column,
            params.scan_column,
            ann_col,
            chg_col,
            params.massive_path_rewrites,
        )
        metadata_ch = combined.combined_tsv
        combine_stats_input = combined.combine_stats
        combine_stats_ch = combined.combine_stats
    }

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
        flank_str,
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

    batch_spectra_ch = extracted.spectra.toList()
    merge_input_ch   = split_enabled ? channel.empty() : batch_spectra_ch
    split_input_ch   = split_enabled ? batch_spectra_ch : channel.empty()

    merged = MERGE_SPECTRA(
        merge_input_ch,
        params.output_format,
        effective_task_id,
        effective_prefix,
        flank_str,
        rt_window_str,
        params.compression_level,
    )

    split_res = SPLIT_SPECTRA(
        split_input_ch,
        effective_task_id,
        effective_prefix,
        flank_str,
        rt_window_str,
        params.compression_level,
        effective_ratios_str,
        val_size_str,
        test_size_str,
        params.split_max_edit_distance,
        split_link_substrings_flag,
        params.split_min_substring_length,
        params.split_max_cluster_fraction,
        params.split_seed,
    )

    summarized = SUMMARIZE_RUNS(
        grouped.manifest,
        extracted.stats.toList(),
        effective_task_id,
        filter_stats_input,
        combine_stats_input,
    )

    emit:
    spectra         = merged.merged.mix(split_res.splits)
    summary         = summarized.summary
    failed_csv      = summarized.failed_csv
    combine_stats   = combine_stats_ch
    coverage_report = coverage_report_ch
    coverage_stats  = coverage_stats_ch
    split_report    = split_res.report
    split_stats     = split_res.stats
}
