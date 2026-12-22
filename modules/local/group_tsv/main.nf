process GROUP_TSV {
    tag "group_tsv"
    label 'process_low'

    input:
    path psms_tsv
    val group_column
    val scan_column
    val annotation_column
    val charge_column
    val runs_per_task
    val massive_path_rewrites
    path retry_failed

    output:
    path "groups/*.tsv", optional: true, emit: group_tsvs
    path "manifest.tsv", emit: manifest

    script:
    def q_psms = psms_tsv.toString().replace("'", "'\"'\"'")
    def q_group_col = group_column.toString().replace("'", "'\"'\"'")
    def q_scan_col = scan_column.toString().replace("'", "'\"'\"'")
    def q_ann_col = annotation_column.toString().replace("'", "'\"'\"'")
    def q_chg_col = charge_column.toString().replace("'", "'\"'\"'")
    def q_retry = retry_failed ? retry_failed.toString().replace("'", "'\"'\"'") : ""
    def retry_arg = retry_failed ? "--retry-failed '${q_retry}'" : ""
    def quirks_arg = massive_path_rewrites ? "" : "--no-massive-path-rewrites"
    def ann_arg = annotation_column ? "--annotation-column '${q_ann_col}'" : "--annotation-column ''"
    def chg_arg = charge_column ? "--charge-column '${q_chg_col}'" : "--charge-column ''"
    """
    massivekb-group-tsv '${q_psms}' '${q_group_col}' groups \
        --manifest manifest.tsv \
        --runs-per-task ${runs_per_task} \
        --normalize-paths \
        --project-columns \
        --convert-proforma \
        --scan-column '${q_scan_col}' \
        ${ann_arg} \
        ${chg_arg} \
        ${quirks_arg} \
        ${retry_arg}
    """

    stub:
    """
    mkdir -p groups
    printf "filename\\tscan\\tannotation\\tcharge\\tusi_ms_run\\nMSV000000001/stub.mzML\\t1\\tPEPTIDE\\t2\\tstub.mzML\\n" > groups/batch_MSV000000001_0001_stub.tsv
    printf "group_id\\tbatch_id\\tdataset_id\\tfilename\\tusi_ms_run\\tspectra_count\\ngroup_stub\\tbatch_MSV000000001_0001_stub\\tMSV000000001\\tMSV000000001/stub.mzML\\tstub.mzML\\t1\\n" > manifest.tsv
    """
}
