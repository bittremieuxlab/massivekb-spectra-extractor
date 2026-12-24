process EXTRACT_RUN {
    tag "${group_id}"
    label 'process_low'

    input:
    tuple val(group_id), path(group_tsv)
    val output_format
    val filename_column
    val scan_column
    val annotation_column
    val charge_column
    val ms1_flanking_scans
    val ms1_rt_window
    val task_id
    val compression_level
    val ftp_host
    val ftp_timeout
    val ftp_max_retries
    val ftp_roots
    val massive_path_rewrites
    path local_mirror_dir
    val download_cache_dir

    output:
    path "${group_id}.${output_format}", emit: spectra
    path "${group_id}.stats.json", emit: stats

    script:
    def q_tsv = group_tsv.toString().replace("'", "'\"'\"'")
    def q_gid = group_id.toString().replace("'", "'\"'\"'")
    def q_fmt = output_format.toString().replace("'", "'\"'\"'")
    def q_fcol = filename_column.toString().replace("'", "'\"'\"'")
    def q_scol = scan_column.toString().replace("'", "'\"'\"'")
    def q_acol = annotation_column.toString().replace("'", "'\"'\"'")
    def q_ccol = charge_column.toString().replace("'", "'\"'\"'")
    def q_tid = task_id.toString().replace("'", "'\"'\"'")
    def q_host = ftp_host.toString().replace("'", "'\"'\"'")
    def q_roots = ftp_roots.toString().replace("'", "'\"'\"'")
    def q_mirror = local_mirror_dir ? local_mirror_dir.toString().replace("'", "'\"'\"'") : ""
    def q_cache = download_cache_dir ? download_cache_dir.toString().replace("'", "'\"'\"'") : ""
    def q_flank = ms1_flanking_scans.toString().replace("'", "'\"'\"'")
    def has_rt = ms1_rt_window != null && ms1_rt_window.toString() != ''
    def q_rt = has_rt ? ms1_rt_window.toString().replace("'", "'\"'\"'") : ""
    def rt_arg = has_rt ? "--ms1-rt-window '${q_rt}'" : ""
    def roots_arg = ftp_roots == '__AUTO__' ? "" : "--ftp-roots '${q_roots}'"
    def quirks_arg = massive_path_rewrites ? "" : "--no-massive-path-rewrites"
    def mirror_arg = local_mirror_dir ? "--local-mirror-dir '${q_mirror}'" : ""
    def cache_arg = download_cache_dir ? "--download-cache-dir '${q_cache}'" : ""
    def ann_arg = annotation_column ? "--annotation-column '${q_acol}'" : "--annotation-column ''"
    def chg_arg = charge_column ? "--charge-column '${q_ccol}'" : "--charge-column ''"
    """
    export OMP_NUM_THREADS=${task.cpus} OPENBLAS_NUM_THREADS=${task.cpus} MKL_NUM_THREADS=${task.cpus} ARROW_NUM_THREADS=${task.cpus}
    massivekb-extract-run '${q_tsv}' \
        --group-id '${q_gid}' \
        --output '${q_gid}.${q_fmt}' \
        --stats-output '${q_gid}.stats.json' \
        --output-format '${q_fmt}' \
        --filename-column '${q_fcol}' \
        --scan-column '${q_scol}' \
        ${ann_arg} \
        ${chg_arg} \
        --ms1-flanking-scans '${q_flank}' \
        --task-id '${q_tid}' \
        --compression-level ${compression_level} \
        --ftp-host '${q_host}' \
        --ftp-timeout ${ftp_timeout} \
        --ftp-max-retries ${ftp_max_retries} \
        --emit-failure-stats \
        ${rt_arg} \
        ${roots_arg} \
        ${quirks_arg} \
        ${mirror_arg} \
        ${cache_arg}
    """

    stub:
    def q_gid = group_id.toString().replace("'", "'\"'\"'")
    def q_fmt = output_format.toString().replace("'", "'\"'\"'")
    """
    touch '${q_gid}.${q_fmt}'
    printf '{"batch_id":"%s","group_id":"%s","ms2_count":0,"ms1_count":0,"total_spectra":0,"runs":[]}\\n' '${q_gid}' '${q_gid}' > '${q_gid}.stats.json'
    """
}
