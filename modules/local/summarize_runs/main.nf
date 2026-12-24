process SUMMARIZE_RUNS {
    tag "${task_id}"
    label 'process_low'

    input:
    path manifest
    path stats_files, stageAs: 'stats/*'
    val task_id
    path filter_stats
    path combine_stats

    output:
    path "processing_summary.txt", emit: summary
    path "failed_processes.csv", emit: failed_csv

    script:
    def q_manifest = manifest.toString().replace("'", "'\"'\"'")
    def q_tid = task_id.toString().replace("'", "'\"'\"'")
    def q_fstats = filter_stats ? filter_stats.toString().replace("'", "'\"'\"'") : ""
    def filter_stats_arg = filter_stats ? "--filter-stats '${q_fstats}'" : ""
    def q_cstats = combine_stats ? combine_stats.toString().replace("'", "'\"'\"'") : ""
    def combine_stats_arg = combine_stats ? "--combine-stats '${q_cstats}'" : ""
    """
    mkdir -p stats
    massivekb-summarize-run \
        --manifest '${q_manifest}' \
        --stats-dir stats \
        --task-id '${q_tid}' \
        --summary-output processing_summary.txt \
        --failed-output failed_processes.csv \
        ${filter_stats_arg} \
        ${combine_stats_arg}
    """

    stub:
    """
    touch processing_summary.txt
    printf "group_id,filename,error_message,spectra_count\\n" > failed_processes.csv
    """
}
