process DOWNLOAD_METADATA {
    tag "${task_id}"
    label 'process_low'

    input:
    val task_id
    val proteosafe_url
    val proteosafe_view
    val http_timeout
    val http_max_retries

    output:
    path "candidate_library_spectra_${task_id}.tsv", emit: metadata_tsv
    tuple val(task_id), path("candidate_library_spectra_${task_id}.tsv"), emit: metadata

    script:
    def q_task_id = task_id.toString().replace("'", "'\"'\"'")
    def q_url = proteosafe_url.toString().replace("'", "'\"'\"'")
    def q_view = proteosafe_view.toString().replace("'", "'\"'\"'")
    """
    massivekb-download-metadata '${q_task_id}' \
        --output 'candidate_library_spectra_${q_task_id}.tsv' \
        --base-url '${q_url}' \
        --view '${q_view}' \
        --timeout ${http_timeout} \
        --max-retries ${http_max_retries}
    """

    stub:
    def q_task_id = task_id.toString().replace("'", "'\"'\"'")
    """
    printf "filename\\tscan\\tannotation\\tcharge\\n" > 'candidate_library_spectra_${q_task_id}.tsv'
    """
}
