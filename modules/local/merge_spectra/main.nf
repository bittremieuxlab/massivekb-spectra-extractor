process MERGE_SPECTRA {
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

    output:
    path "${output_prefix}.${output_format}", emit: merged

    script:
    def q_prefix = output_prefix.toString().replace("'", "'\"'\"'")
    def q_fmt = output_format.toString().replace("'", "'\"'\"'")
    def q_tid = task_id.toString().replace("'", "'\"'\"'")
    def q_flank = ms1_flanking_scans.toString().replace("'", "'\"'\"'")
    def has_rt = ms1_rt_window != null && ms1_rt_window.toString() != ''
    def q_rt = has_rt ? ms1_rt_window.toString().replace("'", "'\"'\"'") : ""
    def rt_arg = has_rt ? "--ms1-rt-window '${q_rt}'" : ""
    """
    export OMP_NUM_THREADS=${task.cpus} OPENBLAS_NUM_THREADS=${task.cpus} MKL_NUM_THREADS=${task.cpus} ARROW_NUM_THREADS=${task.cpus}
    mkdir -p inputs
    massivekb-merge-spectra \
        --input-dir inputs \
        --output '${q_prefix}.${q_fmt}' \
        --output-format '${q_fmt}' \
        --task-id '${q_tid}' \
        --run-id '${q_prefix}' \
        --ms1-flanking-scans '${q_flank}' \
        --compression-level ${compression_level} \
        ${rt_arg}
    """

    stub:
    def q_prefix = output_prefix.toString().replace("'", "'\"'\"'")
    def q_fmt = output_format.toString().replace("'", "'\"'\"'")
    """
    touch '${q_prefix}.${q_fmt}'
    """
}
