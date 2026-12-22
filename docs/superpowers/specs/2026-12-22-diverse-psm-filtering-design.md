# Diverse PSM Filtering Design

**Date:** 2026-12-22
**Status:** Draft (pending user approval)
**Scope:** Optional, source-diversity-maximizing PSM subsampling per unique peptidoform ion (`(modified sequence, charge)`) with before/after source coverage reporting, integrated into the MassIVE-KB Spectra Extractor pipeline and exposed as a standalone CLI.

---

## 1. Intent & Why

When extracting MassIVE-KB spectra to train machine learning models (e.g., spectrum prediction, rescoring, de novo sequencing), abundant peptidoform ions can have thousands of PSMs heavily concentrated in a few large datasets or LC-MS runs. Naive random subsampling per peptidoform preserves that source skew, risking overfitting to lab-, instrument-, or run-specific patterns.

This feature adds an optional filtering step that caps the number of retained PSMs per unique `(modified sequence, charge)` to a user-specified maximum `k`, choosing which PSMs to keep by optimizing source coverage and balance across **datasets** and **runs**—both globally across the full extracted table and locally within each peptidoform ion—and reports source coverage statistics before and after filtering.

---

## 2. Goals, Non-Goals, and Anti-Goals

### Goals
- **Hard per-peptidoform-ion cap:** Retain all PSMs for every `(modified sequence, charge)` with `<= k` PSMs, and retain exactly `k` PSMs for every `(modified sequence, charge)` with `> k` PSMs.
- **Ignore flanking residues:** Strip optional flanking amino acids (e.g., `K.PEPTIDE.R` → `PEPTIDE`) when forming the modified-sequence key so identical peptidoforms from different protein contexts group together.
- **Maximize global & local source diversity:** Simultaneously maximize dataset and run set coverage, globally balance PSM counts across datasets and runs (preventing mega-datasets/runs from dominating), and spread each capped peptidoform ion's `k` picks across its available datasets and runs—prioritizing dataset diversity over run diversity within the same dataset.
- **Source coverage reporting:** Produce clear before-vs-after source coverage and diversity statistics (human-readable text report + machine-readable JSON) whenever filtering is enabled.
- **Optional full-pipeline integration:** Off by default (zero behavioral or output-file change when disabled); enabled via a single optional Nextflow parameter (`--max_psms_per_peptidoform`), running before spectrum downloads so dropped PSMs and untouched runs are never downloaded or extracted.
- **MassIVE-KB scale & reproducibility:** Handle tens of millions of PSM rows within modest memory (well within Nextflow `process_medium`, 16 GB base) with deterministic, seed-controlled output compatible with `--retry_failed` and `-resume`.

### Non-Goals
- **Score- or FDR-based PSM ranking:** Selection within a chosen `(peptidoform, charge, run)` and tie-breaking among equally diverse sources use seeded uniform random choice rather than preferring high-scoring PSMs (avoids biasing ML training toward unusually clean/high-SNR spectra).
- **Minimizing download volume:** Maximizing source coverage across runs and datasets intentionally spreads picks across more LC-MS files than packing picks into fewer runs.
- **Peptide/PTM canonicalization beyond flanking residues:** Mass-notation harmonization across search engines (e.g., rewriting `+15.995` to `[UNIMOD:35]`) is out of scope; modified sequence strings are compared verbatim after whitespace trimming and flanking-residue stripping.
- **Post-extraction re-balancing on FTP failures:** Filtering happens strictly on the metadata table before downloads; if a selected run fails permanently on FTP, the pipeline does not re-run filtering to backfill from other runs.

### Anti-Goals
- **Silent data dropping or silent column fallback:** Never silently drop rows with missing annotations or silently disable charge grouping if required columns are missing.
- **Heavy new dependencies:** Do not add compiled optimization solvers (`ortools`, `scipy`, `networkx`) or dense $O(N^2)$ similarity libraries to `pyproject.toml`.
- **Breaking existing un-filtered behavior:** When filtering is not specified, pipeline outputs (`outdir` file list, `processing_summary.txt`, `manifest.tsv`, `.mzpeak`/`.mgf`) must remain completely unchanged.

---

## 3. Constraints

- **Python & tooling:** Python `>= 3.11`; dependencies restricted to existing runtime packages (`numpy`, `pyarrow`, `pyteomics`, `lxml`, `psims`, stdlib); code line length `<= 79` chars, docstrings/comments `<= 72` chars; must pass `ruff format --check`, `ruff check`, `ty check`, `pytest`, `nextflow lint`, and `tests/test_release_hygiene.py`.
- **Parameter parity:** Every Nextflow parameter added to `nextflow.config` must match defaults in `nextflow_schema.json` and appear in `main.nf`'s `helpMessage()` (enforced by `test_nextflow_config_schema_and_help_parameter_parity`).
- **Wide proteomics TSVs:** All TSV readers must raise `csv.field_size_limit` (matching `grouping._ensure_csv_field_size_limit`) to tolerate wide protein-accession columns.
- **Memory & streaming:** Full input TSV rows must never be materialized in RAM. The optimizer operates only on compact integer CSR arrays for over-cap `(peptidoform, run)` multiplicities; output row emission streams via online exact-count sampling.
- **Determinism & retry safety:** Given identical input TSV, `k`, and `seed`, filtering must produce byte-for-byte identical filtered TSV output independent of `--retry_failed` (filtering runs before `--retry_failed` filtering in `GROUP_TSV`).

---

## 4. Approaches Considered

We evaluated three serious approaches (having discarded naive per-peptidoform random sampling because it preserves mega-dataset skew, and pairwise $O(N^2)$ facility-location submodular methods because they cannot scale to tens of millions of PSMs):

1. **Approach 1 — Local Hierarchical Stratification (Per-Peptidoform Only):**
   Round-robin each over-cap peptidoform's `k` picks across its datasets and runs independently. Simplest and $O(|E|)$, but blind to global dataset/run imbalance: mega-datasets still dominate the overall dataset, and small datasets are missed whenever a peptide appears in `> k` datasets.
2. **Approach 2 — Coupled Concave-over-Modular Submodular Optimization via Tree-Greedy + Coordinate Refinement *(Selected by user)*:**
   Maximizes a monotone submodular concave-over-modular objective (`g(x) = log(1 + x)`) combining global dataset/run coverage & balance with per-peptidoform dataset/run spread, initialized on mandatory (`<= k`) baseline counts, solved per-peptidoform via exact tree-greedy in most-constrained-first order, and refined with block coordinate ascent sweeps. Runs in pure Python/NumPy on compact CSR integer arrays with zero new dependencies, low memory, and near-global optimality in 2–3 sweeps.
3. **Approach 3 — Global Exact Convex Min-Cost Flow or Global Minoux Lazy Greedy:**
   Solves the exact same coupled objective either via a 3-layer separable convex min-cost flow (`source -> p -> (p, d) -> r -> d -> sink`) or a single global max-heap across all edges. Achieves provable global optimality (flow) or a formal global greedy $1/2$-approx guarantee, but requires either a heavy compiled solver dependency + piecewise-linear arc expansion or a multi-GB Python priority queue for `< 1%` gain over Approach 2. *(A small pure-Python exact convex min-cost flow solver will still be used in unit tests as an independent reference oracle on synthetic instances.)*

**Why Approach 2 was selected:** Best balance of mathematical strength (global set coverage + global load balance + per-peptidoform spread), runtime/memory scalability at full MassIVE-KB scale, and zero dependency bloat.

---

## 5. Detailed Design

### 5.1 Peptidoform Ion Keying & Source Identification

- **Grouping key (user decision):** `(stripped_annotation, charge)`.
- **Flanking-residue stripping (user decision + design call):**
  - `[Design call]` `strip_flanking_residues(annotation: str) -> str`: strip surrounding whitespace; if the string matches `^[A-Za-z_-]\.(.+)\.[A-Za-z_-]$`, return group 1; otherwise return the stripped string unchanged. This strips standard MassIVE-KB/MS-GF+ single-character flanks (`K.PEPT+79.966IDE.R`, `-.M+15.995PEPTIDE.K`, `_.PEPTIDE._`) without corrupting decimal mass shifts (`+42.011PEPTIDE`, `PEPT+79.966IDE`).
  - `[Design call]` Charge parsing reuses integer-like normalization (`"2"`, `"2+"`, `"2.0"` → `2`; preserves negative signs like `"-2"` or `"2-"` → `-2`).
- **Missing annotation / missing charge rows `[Design call]`:**
  - Rows with an empty/whitespace `annotation` are treated as **unkeyed**: they are kept untouched (never silently discarded), counted in `unkeyed_psms`, and included in baseline dataset/run tallies.
  - Rows with a non-empty `annotation` but empty/unparseable `charge` are keyed as `(stripped_annotation, None)` so they are still capped at `k` rather than crashing or leaking uncapped.
  - Rows with an empty `group_column` (`filename`) are skipped to match `group_tsv` behavior.
- **Required columns when filtering is enabled `[Design call]`:**
  - Both `annotation_column` and `charge_column` must be non-empty strings and present in the TSV header; otherwise fail fast with a clear `ValueError` (and workflow validation error in Nextflow if either column parameter is set to empty/null while `--max_psms_per_peptidoform` is set).
- **Run & dataset keys `[Design call]`:**
  - Run key = `normalize_remote_path(raw_filename, apply_massive_quirks=...)` when `normalize_paths=True` (default in pipeline), else `raw_filename.strip()`.
  - Dataset key = `extract_dataset_id(run_key) or "local"`, matching `grouping.py` and `manifest.tsv` so dataset counts match 1-to-1 across outputs.

### 5.2 Submodular Optimization Formulation (Approach 2)

Let $k \ge 1$ be `max_psms_per_peptidoform`, $n_{p,r}$ be the count of PSMs for peptidoform ion $p$ in run $r$ (with dataset $d = d(r)$), and $n_p = \sum_r n_{p,r}$.

- **Mandatory partition ($n_p \le k$) + unkeyed rows:** Every PSM is retained unconditionally. Their counts form the fixed baseline $c_r^{(0)}, c_d^{(0)}$.
- **Over-cap partition ($\mathcal{P}_{>k} = \{p : n_p > k\}$):** Choose integer quotas $x_{p,r} \in \{0, \dots, \min(n_{p,r}, k)\}$ with $\sum_r x_{p,r} = k$.
- **Objective:**
  $$F(x) = w_D \sum_{d \in \mathcal{D}} g(c_d) + w_R \sum_{r \in \mathcal{R}} g(c_r) + u_D \sum_{p \in \mathcal{P}_{>k}} \sum_{d} g(c_{p,d}) + u_R \sum_{p \in \mathcal{P}_{>k}} \sum_{r} g(c_{p,r})$$
  where:
  - $c_{p,r} = x_{p,r}$, $c_{p,d} = \sum_{r \in d} x_{p,r}$, $c_r = c_r^{(0)} + \sum_{p \in \mathcal{P}_{>k}} x_{p,r}$, $c_d = c_d^{(0)} + \sum_{p \in \mathcal{P}_{>k}} c_{p,d}$.
  - $g(c) = \log(1 + c)$ (natural logarithm), with marginal gain computed stably as $\Delta g(c) = \operatorname{log1p}(1 / (c + 1))$ to avoid floating-point cancellation at large $c$.
  - `[Design call]` Default weights encapsulated in a `DiversityWeights` dataclass:
    `w_dataset = 2.0`, `w_run = 1.0`, `u_dataset = 2.0`, `u_run = 1.0`.
    Dataset terms carry 2× the weight of run terms so spreading across distinct datasets strictly takes priority over spreading across runs within the same dataset, while balanced global and local weights ensure uncovered sources ($c = 0 \to 1$) get maximal priority, abundant peptidoforms avoid mega-datasets, and peptidoforms present in `< k` datasets still sample across all of their available datasets and runs.

### 5.3 Streaming + Compact CSR Execution Pipeline

1. **Pass 1a (Streaming discovery):**
   - Stream the input TSV once; normalize run paths (memoized), collect sorted unique runs (`run_id` in `0..R-1`), sorted unique datasets (`ds_id` in `0..D-1`), `run_to_ds: np.ndarray[int32]`, and total counts per peptidoform ion.
   - Identify `over_cap` peptidoforms (`n_p > k`), sort their keys deterministically to assign `pep_id` in `0..M-1`, and free the full `pep_totals` map.
   - Fast path: if `M == 0`, skip optimization, copy/stream all valid rows through, and compute exact before==after coverage statistics.
2. **Pass 1b (Over-cap multiplicity graph & baseline counts):**
   - Stream the TSV a second time to accumulate:
     - Pre-filter totals `orig_run_counts[R]`, `orig_ds_counts[D]`, and per-over-cap-peptidoform distinct dataset/run availability.
     - Baseline `base_run_counts[R]` and `base_ds_counts[D]` from all mandatory (`n_p <= k`) and unkeyed rows.
     - Over-cap `(pep_id, run_id) -> count` multiplicities.
   - Pack over-cap edges into compact CSR NumPy arrays (`indptr: int64[M+1]`, `edge_run_ids: int32[E]`, `edge_counts: int32[E]`, `edge_quotas: int32[E]`), with each peptidoform's slice sorted by `run_id`, and free temporary Python dicts.
3. **Pass 1c (Exact Tree-Greedy Initialization + Block Coordinate Ascent):**
   - Initialize global `c_d = base_ds_counts.copy()`, `c_r = base_run_counts.copy()`.
   - **Deterministic tie-breaking `[Design call]`:** Assign each edge `e` (keyed by `(seed, pep_id, run_id)` via a deterministic 64-bit hash, e.g., SplitMix64) a fixed uniform tie-break key `tie_key[e]`. Ties in marginal gain (within `1e-12`) are broken by `tie_key[e]`. Because `tie_key` is fixed across passes, tied solutions never oscillate.
   - **Per-peptidoform exact solver:** For a single peptidoform `p` (with all other peptidoforms held fixed in `c_d, c_r`), candidate PSMs form a 2-level tree `dataset -> run -> PSM` over separable concave terms, so greedy selection of `k` picks is **globally exact** for `p`. Use a local lazy max-heap (only over `p`'s edges) so picking `k` items takes $O(\text{deg}(p) + k \log \text{deg}(p))$ with minimal re-evaluations.
   - **Pass 1 (Constrained-first order):** Sort `0..M-1` ascending by `(num_distinct_datasets[p], num_distinct_runs[p], total_psms[p], p)` so constrained peptidoforms claim their limited sources first and ubiquitous peptidoforms fill global gaps. Record `objective_initial` after Pass 1.
   - **Passes `2..max_passes` (Block Coordinate Ascent, `[Design call]` default `max_passes = 3`):**
     Sweep over `0..M-1` (in deterministic seeded permutation per pass or ascending order): subtract `p`'s current allocation from `c_d, c_r`, compute its marginal contribution `old_delta = F(S) - F(S \ S_p)`, re-solve `p` exactly to get `new_alloc` and `new_delta`, accept iff `new_delta > old_delta + 1e-12` (otherwise restore old allocation), and add back to `c_d, c_r`. Stop early if zero peptidoforms change in a sweep (`converged = True`).
4. **Pass 2 (Streaming Row Emission via Exact-Count Algorithm S):**
   - Partition edges with `quota > 0` into `full_edges` (`quota == count`, emit every row without RNG calls) and `partial_edges` (`0 < quota < count`, track `[remaining_to_pick, remaining_total]`). Edges with `quota == 0` are omitted (skipped).
   - Stream the input TSV one final time, preserving the exact original header and all columns verbatim (preserving raw column values so downstream `GROUP_TSV` / external tools see an authentic filtered metadata TSV).
   - For each row: emit immediately if unkeyed, mandatory (`<= k`), or in `full_edges`; skip if over-cap and not selected; if in `partial_edges`, apply Knuth/Vitter online exact-`k` Algorithm S using a single deterministic `np.random.Generator(np.random.PCG64(seed))` (`accept iff u * rem_total < rem_pick`), guaranteeing exact quota satisfaction in $O(1)$ per-row memory and 100% reproducibility.

### 5.4 Source Coverage & Diversity Statistics Report

Whenever filtering runs, write two artifacts (both published to `--outdir` in Nextflow):
- `source_coverage_report.txt`: Human-readable summary report.
- `source_coverage_stats.json`: Machine-readable JSON payload with full metrics.

**Metrics reported `[Design call]`:**
- **Configuration & optimization diagnostics:** `max_psms_per_peptidoform`, `seed`, `max_passes`, `passes_completed`, `converged`, `weights`, `objective_after_init`, `objective_final`.
- **PSM & peptidoform summary:** `psms_before`, `psms_after`, `psm_retention_pct`, `unique_peptidoform_ions`, `uncapped_peptidoform_ions` (`<= k`), `capped_peptidoform_ions` (`> k`), `unkeyed_psms`, and per-peptidoform PSM distribution (`min`, `median`, `mean`, `p95`, `max`) before vs. after.
- **Global dataset coverage & balance (before vs. after):**
  - `datasets_total`, `datasets_covered`, `dataset_coverage_pct`
  - Active-source (`count > 0`) PSM distribution: `min`, `median`, `mean`, `p95`, `max`
  - Concentration / diversity metrics over active sources: `top1_share_pct`, `top5_share_pct`, `top10_share_pct`, `gini_coefficient` (`0.0` if `<= 1` source), `effective_count` ($\exp(H)$, Hill number / perplexity), `normalized_entropy` ($H / \ln(D_{\text{active}})$, defined as `1.0` if `D_active == 1`, `0.0` if `0`).
- **Global run coverage & balance (before vs. after):**
  - `runs_total`, `runs_covered`, `run_coverage_pct`, plus the same distribution and concentration/diversity metrics (`top1_share_pct`, `top10_share_pct`, `gini_coefficient`, `effective_count`, `normalized_entropy`).
- **Per-peptidoform source diversity (across capped peptidoforms `n_p > k`):**
  - Mean & median distinct datasets per capped peptidoform (selected vs. theoretical cap `min(k, available_datasets)`), mean dataset diversity saturation `%` (`selected_datasets / min(k, available_datasets)`), and fraction hitting 100% max dataset diversity.
  - Mean & median distinct runs per capped peptidoform (selected vs. `min(k, available_runs)`), mean run diversity saturation `%`, and fraction hitting 100% max run diversity.
- **Top 10 datasets before vs. after table** (in text report and JSON list): dataset ID, PSMs before (% share), PSMs after (% share), runs covered before/after.

### 5.5 Pipeline & CLI Integration

- **Python package & standalone CLI `[Design call]`:**
  - New module `src/massivekb_extractor/filtering.py` exporting `DiversityWeights`, `SourceDistributionStats`, `FilterCoverageReport`, `strip_flanking_residues`, `filter_psms_tsv`, `format_coverage_report`.
  - New console script `massivekb-filter-psms` in `pyproject.toml` / `cli.py` accepting input TSV, `--output`, `--max-psms-per-peptidoform`, `--seed`, `--passes`, column flags (`--group-column`, `--annotation-column`, `--charge-column`), path-normalization flags (`--normalize-paths`, `--no-massive-path-rewrites`), optional weight overrides, and `--report-output` / `--stats-output`.
- **Nextflow workflow integration `[Design call]`:**
  - New optional parameters in `nextflow.config`, `nextflow_schema.json`, `main.nf`, and `workflows/massivekb_extract.nf`:
    - `--max_psms_per_peptidoform` (default `null`; integer `>= 1` enables filtering)
    - `--filter_seed` (default `42`; integer RNG seed)
    - `--filter_passes` (default `3`; integer `>= 1` max coordinate-ascent passes)
  - New Nextflow process `modules/local/filter_psms/main.nf` (`FILTER_PSMS`, `label 'process_medium'`):
    - Runs **only** when `params.max_psms_per_peptidoform != null`, placed cleanly between `DOWNLOAD_METADATA` (or local `--metadata_tsv`) and `GROUP_TSV`:
      `DOWNLOAD_METADATA / --metadata_tsv → [optional FILTER_PSMS] → GROUP_TSV → EXTRACT_RUN → MERGE_SPECTRA & SUMMARIZE_RUNS`.
    - Emits `filtered_tsv`, `coverage_report` (`source_coverage_report.txt`), and `coverage_stats` (`source_coverage_stats.json`).
    - Publishes `source_coverage_report.txt` and `source_coverage_stats.json` to `--outdir` via `conf/modules.config` (only when `FILTER_PSMS` runs).
    - Because `FILTER_PSMS` precedes `GROUP_TSV`, Nextflow `-resume` caches the filtered TSV across changes to `--runs_per_task`, `--retry_failed`, or MS1 settings, and `--retry_failed` sees the exact same filtered PSM set.
    - *USI note:* `GROUP_TSV` computes HUPO-PSI USI `[subFolder]` disambiguation over the runs entering `GROUP_TSV` (which is identical between initial and `--retry_failed` runs). If maximum set coverage drops a colliding duplicate-basename run to 0 PSMs, the remaining run no longer collides within the extracted archive.
  - **Summary & completion log integration `[Design call]`:**
    - `SUMMARIZE_RUNS` accepts an optional `filter_stats` file (`[]` when filtering is disabled). When provided, `processing_summary.txt` appends a concise `=== SOURCE COVERAGE (FILTERING) ===` block (PSMs kept, dataset coverage %, run coverage %, effective datasets before → after).
    - `workflows/massivekb_extract.nf` startup banner displays the active cap/seed when enabled; `main.nf` completion log displays the source coverage summary and published `source_coverage_report.txt` path when present.
    - `workflows/massivekb_extract.nf` emits `coverage_report` and `coverage_stats` (empty channel when filtering is disabled).
    - When `--max_psms_per_peptidoform` is `null`, `FILTER_PSMS` is skipped completely and existing outputs (`processing_summary.txt`, `failed_processes.csv`, `.mzpeak`/`.mgf`) are unchanged.

### 5.6 Verification & Reference Testing Strategy

- **Exact reference oracle test:** Implement a small pure-Python exact separable convex min-cost flow solver (successive shortest paths on `source -> p -> (p, d) -> r -> d -> sink`) in `tests/test_filtering.py` and verify Approach 2 achieves `>= 99%` of the exact global optimum across diverse randomized topologies (skewed mega-datasets, singleton rare datasets, overlapping multi-run datasets, mandatory baseline skew).
- **Invariants & edge cases:** Exact cap `<= k` per `(stripped_annotation, charge)`, 100% retention of `<= k` peptidoforms, flanking-residue equivalence (`K.PEPT+79.966IDE.R` == `R.PEPT+79.966IDE.K` == `PEPT+79.966IDE`), missing annotations kept untouched, missing charges grouped as `(ann, None)`, determinism across repeated runs, strict monotone objective improvement across coordinate-ascent passes, `M == 0` fast path, empty TSV, single-dataset / single-run entropy & Gini edge cases, and wide (>128 KB) TSV fields.
- **Pipeline & CLI integration tests:** Standalone `massivekb-filter-psms` CLI test, full Nextflow end-to-end test with `--max_psms_per_peptidoform` verifying filtered `.mzpeak` contents, published `source_coverage_report.txt` / `source_coverage_stats.json`, `processing_summary.txt` coverage section, `--retry_failed` consistency, and unchanged behavior when `--max_psms_per_peptidoform` is omitted.

---

## 6. Left to the Builder

- Exact internal function decomposition and helper names inside `src/massivekb_extractor/filtering.py`.
- Choice of SplitMix64 vs equivalent deterministic 64-bit mixing hash for fixed edge tie-breakers.
- Choice of exact CSR lookup structure in Pass 2 (`full_edges`/`partial_edges` packed-int maps vs `bisect_left` on sorted CSR slices), provided peak memory stays proportional to over-cap edges and rows stream in $O(1)$ row memory.
- Exact whitespace alignment and ASCII table formatting in `source_coverage_report.txt` (as long as all metrics from Section 5.4 are clearly labeled and machine-parseable `Key: value` lines exist for completion-summary integration where needed).
- Exact wording of README documentation section and parameter table rows.
