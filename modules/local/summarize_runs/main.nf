process SUMMARIZE_RUNS {
    tag "${task_id}"
    label 'process_low'

    input:
    path manifest
    path stats_files, stageAs: 'stats/*'
    val task_id

    output:
    path "processing_summary.txt", emit: summary
    path "failed_processes.csv", emit: failed_csv

    script:
    def q_manifest = manifest.toString().replace("'", "'\"'\"'")
    def q_tid = task_id.toString().replace("'", "'\"'\"'")
    """
    mkdir -p stats
    massivekb-summarize-run \
        --manifest '${q_manifest}' \
        --stats-dir stats \
        --task-id '${q_tid}' \
        --summary-output processing_summary.txt \
        --failed-output failed_processes.csv
    """

    stub:
    """
    touch processing_summary.txt
    printf "group_id,filename,error_message,spectra_count\\n" > failed_processes.csv
    """
}
