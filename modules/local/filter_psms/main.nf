process FILTER_PSMS {
    tag "filter_psms"
    label 'process_medium'

    input:
    path psms_tsv
    val group_column
    val annotation_column
    val charge_column
    val max_psms_per_peptidoform
    val filter_seed
    val filter_passes
    val massive_path_rewrites

    output:
    path "filtered_psms.tsv", emit: filtered_tsv
    path "source_coverage_report.txt", emit: coverage_report
    path "source_coverage_stats.json", emit: coverage_stats

    script:
    def q_psms = psms_tsv.toString().replace("'", "'\"'\"'")
    def q_group_col = group_column.toString().replace("'", "'\"'\"'")
    def q_ann_col = annotation_column.toString().replace("'", "'\"'\"'")
    def q_chg_col = charge_column.toString().replace("'", "'\"'\"'")
    def quirks_arg = massive_path_rewrites ? "" : "--no-massive-path-rewrites"
    """
    export OMP_NUM_THREADS=${task.cpus} OPENBLAS_NUM_THREADS=${task.cpus} MKL_NUM_THREADS=${task.cpus} ARROW_NUM_THREADS=${task.cpus}
    massivekb-filter-psms '${q_psms}' \
        --output filtered_psms.tsv \
        --max-psms-per-peptidoform ${max_psms_per_peptidoform} \
        --seed ${filter_seed} \
        --passes ${filter_passes} \
        --group-column '${q_group_col}' \
        --annotation-column '${q_ann_col}' \
        --charge-column '${q_chg_col}' \
        --normalize-paths \
        --report-output source_coverage_report.txt \
        --stats-output source_coverage_stats.json \
        ${quirks_arg}
    """

    stub:
    """
    printf "filename\\tscan\\tannotation\\tcharge\\nMSV000000001/stub.mzML\\t1\\tPEPTIDE\\t2\\n" > filtered_psms.tsv
    printf "=== SOURCE COVERAGE REPORT ===\\nMax PSMs per peptidoform: %s\\nPSMs retained: 1/1 (100.00%%)\\nDataset coverage: 1/1 (100.00%%)\\nRun coverage: 1/1 (100.00%%)\\n" '${max_psms_per_peptidoform}' > source_coverage_report.txt
    printf '{"max_psms_per_peptidoform":%s,"psms_before":1,"psms_after":1,"psm_retention_pct":100.0,"unique_peptidoform_ions":1,"datasets_before":{"total_sources":1,"covered_sources":1,"coverage_pct":100.0,"effective_count":1.0},"datasets_after":{"total_sources":1,"covered_sources":1,"coverage_pct":100.0,"effective_count":1.0},"runs_before":{"total_sources":1,"covered_sources":1,"coverage_pct":100.0,"effective_count":1.0},"runs_after":{"total_sources":1,"covered_sources":1,"coverage_pct":100.0,"effective_count":1.0}}\\n' '${max_psms_per_peptidoform}' > source_coverage_stats.json
    """
}
