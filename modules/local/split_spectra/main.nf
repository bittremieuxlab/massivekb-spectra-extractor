process SPLIT_SPECTRA {
    tag "${output_prefix}"
    label 'process_medium'

    input:
    path spectrum_files, stageAs: 'inputs/*'
    val output_format
    val task_id
    val output_prefix
    val ms1_flanking_scans
    val ms1_rt_window
    val compression_level
    val split_ratios
    val val_size
    val test_size
    val max_edit_distance
    val link_substrings
    val min_substring_length
    val max_cluster_fraction
    val split_seed

    output:
    path "${output_prefix}_*.${output_format}", emit: splits
    path "split_report.txt",                    emit: report
    path "split_stats.json",                    emit: stats

    script:
    def q_prefix = output_prefix.toString().replace("'", "'\"'\"'")
    def q_fmt = output_format.toString().replace("'", "'\"'\"'")
    def q_tid = task_id.toString().replace("'", "'\"'\"'")
    def has_ratios = split_ratios != null && split_ratios.toString() != ''
    def has_val = val_size != null && val_size.toString() != ''
    def has_test = test_size != null && test_size.toString() != ''
    def q_ratios = has_ratios ? split_ratios.toString().replace("'", "'\"'\"'") : ""
    def q_val = has_val ? val_size.toString().replace("'", "'\"'\"'") : ""
    def q_test = has_test ? test_size.toString().replace("'", "'\"'\"'") : ""
    def has_rt = ms1_rt_window != null && ms1_rt_window.toString() != ''
    def has_flank = ms1_flanking_scans != null && ms1_flanking_scans.toString() != ''
    def q_rt = has_rt ? ms1_rt_window.toString().replace("'", "'\"'\"'") : ""
    def q_flank = has_flank ? ms1_flanking_scans.toString().replace("'", "'\"'\"'") : ""
    def rt_arg = has_rt ? "--ms1-rt-window '${q_rt}'" : ""
    def flank_arg = has_flank ? "--ms1-flanking-scans '${q_flank}'" : ""
    def sub_enabled = (
        (link_substrings instanceof Boolean)
            ? link_substrings
            : (link_substrings != null && link_substrings.toString().trim().toLowerCase() == 'true')
    )
    def sub_arg = sub_enabled ? "--link-substrings" : "--no-link-substrings"
    def size_parts = []
    if (has_ratios) {
        size_parts << "--split-ratios '${q_ratios}'"
    }
    if (has_val) {
        size_parts << "--val-size '${q_val}'"
    }
    if (has_test) {
        size_parts << "--test-size '${q_test}'"
    }
    def size_args = size_parts.join(' ')
    """
    export OMP_NUM_THREADS=${task.cpus} OPENBLAS_NUM_THREADS=${task.cpus} MKL_NUM_THREADS=${task.cpus} ARROW_NUM_THREADS=${task.cpus}
    mkdir -p inputs
    massivekb-split-spectra \
        --input-dir inputs \
        --output-dir . \
        --output-prefix '${q_prefix}' \
        --output-format '${q_fmt}' \
        --max-edit-distance ${max_edit_distance} \
        ${sub_arg} \
        --min-substring-length ${min_substring_length} \
        --max-cluster-fraction ${max_cluster_fraction} \
        --seed ${split_seed} \
        --task-id '${q_tid}' \
        --compression-level ${compression_level} \
        --report-output split_report.txt \
        --stats-output split_stats.json \
        ${size_args} \
        ${flank_arg} \
        ${rt_arg}
    """

    stub:
    def q_prefix = output_prefix.toString().replace("'", "'\"'\"'")
    def q_fmt = output_format.toString().replace("'", "'\"'\"'")
    def has_ratios = split_ratios != null && split_ratios.toString() != ''
    def has_val = val_size != null && val_size.toString() != ''
    def has_test = test_size != null && test_size.toString() != ''
    def active_splits = ['train', 'val', 'test']
    if (has_ratios) {
        def parts = split_ratios.toString().trim().split('[,/:]', -1) as List
        if (parts.size() == 3) {
            def names = ['train', 'val', 'test']
            active_splits = [0, 1, 2].findAll { idx -> (parts[idx].toString().trim() as double) > 0.0 }.collect { idx -> names[idx] }
        }
    } else if (has_val && has_test) {
        active_splits = ['train']
        if ((val_size.toString().trim() as long) > 0L) {
            active_splits << 'val'
        }
        if ((test_size.toString().trim() as long) > 0L) {
            active_splits << 'test'
        }
    }
    def touch_cmds = active_splits.collect { s -> "touch '${q_prefix}_${s}.${q_fmt}'" }.join('\n    ')
    """
    ${touch_cmds}
    printf 'Peptide Dataset Split Report\\n============================\\nTrain peptides: 0 (0.00%%, target=0, delta=+0)\\nValidation peptides: 0 (0.00%%, target=0, delta=+0)\\nTest peptides: 0 (0.00%%, target=0, delta=+0)\\nTrain PSMs: 0 (0.00%%)\\nValidation PSMs: 0 (0.00%%)\\nTest PSMs: 0 (0.00%%)\\nCanonical peptide overlap: 0\\nCross-split edit edges: 0 / 0 (0.00%%)\\n' > split_report.txt
    printf '{"config":{"split_mode":"stub"},"splits":{},"leakage":{"canonical_peptide_overlap":0},"warnings":[]}\\n' > split_stats.json
    """
}
