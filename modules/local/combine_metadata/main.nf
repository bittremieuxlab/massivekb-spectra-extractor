process COMBINE_METADATA {
    tag "${source_labels.size()} sources"
    label 'process_medium'

    input:
    tuple val(source_labels), path(input_tsvs, stageAs: 'inputs/input_?.tsv')
    val group_column
    val scan_column
    val annotation_column
    val charge_column
    val massive_path_rewrites

    output:
    path "combined_metadata.tsv", emit: combined_tsv
    path "combine_metadata_stats.json", emit: combine_stats

    script:
    def staged_list = (input_tsvs instanceof List) ? input_tsvs : [input_tsvs]
    def label_list = (source_labels instanceof List) ? source_labels : [source_labels]
    def inputs_args = staged_list.collect { p -> "'${p.toString().replace("'", "'\"'\"'")}'" }.join(' ')
    def label_args = label_list.collect { s -> "--source-label='${s.toString().replace("'", "'\"'\"'")}'" }.join(' ')
    def q_group_col = group_column.toString().replace("'", "'\"'\"'")
    def q_scan_col = scan_column.toString().replace("'", "'\"'\"'")
    def q_ann_col = annotation_column.toString().replace("'", "'\"'\"'")
    def q_chg_col = charge_column.toString().replace("'", "'\"'\"'")
    def quirks_arg = massive_path_rewrites ? "" : "--no-massive-path-rewrites"
    def ann_arg = annotation_column ? "--annotation-column '${q_ann_col}'" : "--annotation-column ''"
    def chg_arg = charge_column ? "--charge-column '${q_chg_col}'" : "--charge-column ''"
    """
    export OMP_NUM_THREADS=${task.cpus} OPENBLAS_NUM_THREADS=${task.cpus} MKL_NUM_THREADS=${task.cpus} ARROW_NUM_THREADS=${task.cpus}
    massivekb-combine-metadata ${inputs_args} \
        --output combined_metadata.tsv \
        ${label_args} \
        --group-column '${q_group_col}' \
        --scan-column '${q_scan_col}' \
        ${ann_arg} \
        ${chg_arg} \
        --normalize-paths \
        --stats-output combine_metadata_stats.json \
        ${quirks_arg}
    """

    stub:
    def label_list = (source_labels instanceof List) ? source_labels : [source_labels]
    def src_entries = label_list.collect { s ->
        def esc = s.toString()
            .replace('\\', '\\\\')
            .replace('"', '\\"')
            .replace('\r', '\\r')
            .replace('\n', '\\n')
            .replace('\t', '\\t')
            .replace("'", "'\"'\"'")
        return "{\"label\":\"${esc}\",\"input_rows\":1}"
    }.join(',')
    def n_src = label_list.size()
    """
    printf "filename\\tscan\\tannotation\\tcharge\\nMSV000000001/stub.mzML\\t1\\tPEPTIDE\\t2\\n" > combined_metadata.tsv
    printf '%s\\n' '{"sources":[${src_entries}],"total_input_rows":${n_src},"unique_scans":1,"retained_rows":1,"retention_pct":100.0,"exact_duplicate_rows_dropped":${n_src > 1 ? n_src - 1 : 0},"conflicting_scans_dropped":0,"conflicting_rows_dropped":0,"output_columns":["filename","scan","annotation","charge"]}' > combine_metadata_stats.json
    """
}
