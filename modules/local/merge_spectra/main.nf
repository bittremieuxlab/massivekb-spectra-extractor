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
    def rt_arg = ms1_rt_window ? "--ms1-rt-window ${ms1_rt_window}" : ""
    """
    export OMP_NUM_THREADS=${task.cpus} OPENBLAS_NUM_THREADS=${task.cpus} MKL_NUM_THREADS=${task.cpus} ARROW_NUM_THREADS=${task.cpus}
    mkdir -p inputs
    massivekb-merge-spectra \
        --input-dir inputs \
        --output '${q_prefix}.${q_fmt}' \
        --output-format '${q_fmt}' \
        --task-id '${q_tid}' \
        --run-id '${q_prefix}' \
        --ms1-flanking-scans ${ms1_flanking_scans} \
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
