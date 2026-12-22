# Diverse PSM Filtering & ProForma 2.0 Conversion Design

**Date:** 2026-12-22
**Status:** Approved design decisions incorporated (ready for implementation plan)
**Scope:** High-efficiency conversion of MassIVE-KB peptide annotations to HUPO-PSI ProForma 2.0 (UNIMOD names with `[+delta]` fallback) and source-diversity-maximizing PSM subsampling per unique `(peptidoform, charge)` (default `1` PSM per peptidoform ion, configurable or disableable via `0`/`null`) with before/after source coverage reporting, integrated into the MassIVE-KB Spectra Extractor pipeline and exposed as a standalone CLI.

---

## 1. Intent & Why

When extracting MassIVE-KB spectra to train machine learning models (e.g., spectrum prediction, rescoring, de novo sequencing), abundant peptidoform ions can have thousands of PSMs heavily concentrated in a few large datasets or LC-MS runs. Naive random subsampling per peptidoform preserves that source skew, risking overfitting to lab-, instrument-, or run-specific patterns. In addition, MassIVE-KB metadata TSVs encode modified peptides in legacy search-engine notation (e.g., `+42.011PEPTIDEC+57.021M+15.995K`) rather than standardized HUPO-PSI ProForma 2.0.

This change:
1. Converts MassIVE-KB peptide annotations to **ProForma 2.0** using **UNIMOD names** with `[+delta]` / `[-delta]` fallback (keeping precursor charge in its separate column).
2. Caps retained PSMs per unique `(ProForma 2.0 peptidoform, charge)`—defaulting to **1 PSM per peptidoform ion**, configurable to any `k >= 1`, or disabled via `0`/`null`—by optimizing source coverage and balance across **datasets** and **runs**, both globally and per peptidoform ion.
3. Reports comprehensive before-vs-after **source coverage statistics** whenever filtering is active.

---

## 2. Goals, Non-Goals, and Anti-Goals

### Goals
- **ProForma 2.0 annotation normalization (always on):** Convert MassIVE-KB modified peptide strings to valid HUPO-PSI ProForma 2.0 using official UNIMOD names (e.g., `C[Carbamidomethyl]`, `M[Oxidation]`, `[Acetyl]-PEPTIDE`) with lossless signed mass-shift fallback (`[+delta]` / `[+delta]-`) for unrecognized modifications. Store charge separately (never append `/charge`). Apply conversion even when PSM capping is disabled (`0`/`null`), so `.mzpeak` (`opt_annotation`) and `.mgf` (`SEQ`) always emit ProForma 2.0.
- **Per-peptidoform-ion cap (default `1`):** Retain all PSMs for every `(peptidoform, charge)` with `<= k` PSMs, and retain exactly `k` PSMs for every `(peptidoform, charge)` with `> k` PSMs. Default `k = 1`; setting `0` or `null` disables capping and retains all PSMs.
- **No flanking-residue handling:** Input sequences have no flanking residues; annotations are trimmed and converted directly without stripping `X. ... .Y` patterns.
- **Maximize global & local source diversity:** Maximize dataset and run set coverage, globally balance PSM counts across datasets and runs, and spread each capped peptidoform ion's `k` picks across distinct datasets and runs (dataset diversity prioritized over run diversity within a dataset).
- **Source coverage reporting:** Emit human-readable (`source_coverage_report.txt`) and machine-readable (`source_coverage_stats.json`) before/after coverage and diversity reports whenever filtering is enabled.
- **Maximum runtime & memory efficiency:** Handle tens of millions of MassIVE-KB PSM rows within modest memory (Nextflow `process_medium`, 16 GB base) using C++ PyArrow streaming column scans, dictionary-encoded memoization, compact NumPy CSR arrays, pre-folding of single-run peptidoforms, O(1)-cached marginal gain tables, and a dedicated `k = 1` fast path.
- **Determinism & retry safety:** Identical input TSV, `k`, and `seed` always produce byte-for-byte identical filtered TSV output independent of `--retry_failed`.

### Non-Goals
- **Score- or FDR-based PSM ranking:** Selection within a chosen `(peptidoform, charge, run)` and tie-breaking among equally diverse sources use seeded uniform random choice rather than preferring high-scoring PSMs.
- **Flanking-residue stripping:** Explicitly not needed (no flanking residues in input).
- **Minimizing download volume:** Maximizing source coverage across runs and datasets intentionally spreads picks across more LC-MS files than packing picks into fewer runs.
- **Post-extraction re-balancing on FTP failures:** Filtering happens strictly on the metadata table before downloads.

### Anti-Goals
- **Silent data dropping or silent column fallback:** Never silently drop rows with missing annotations or silently bypass required columns when capping is enabled.
- **Heavy new dependencies:** Restrict strictly to existing runtime packages (`numpy`, `pyarrow`, `pyteomics`, `lxml`, `psims`, Python stdlib).

---

## 3. Constraints

- **Python & tooling:** Python `>= 3.11`; code line length `<= 79` chars, docstrings/comments `<= 72` chars; must pass `ruff format --check`, `ruff check`, `ty check`, `pytest`, `nextflow lint`, and `tests/test_release_hygiene.py`.
- **Parameter parity:** Every Nextflow parameter added to `nextflow.config` must match defaults in `nextflow_schema.json` and appear in `main.nf`'s `helpMessage()`.
- **Wide proteomics TSVs:** TSV readers must handle >128 KB fields (e.g., wide protein-accession columns) cleanly.
- **Memory & streaming:** Full input TSV rows must never be materialized in RAM.
- **ProForma 2.0 compliance:** Every converted string must parse cleanly under `pyteomics.proforma.parse` and use official UNIMOD names verified against `pyteomics.proforma.UnimodResolver`.

---

## 4. Approaches Considered

We evaluated three optimization approaches (discarding naive per-peptidoform random sampling because it preserves mega-dataset skew, and $O(N^2)$ pairwise facility-location methods because they cannot scale to tens of millions of PSMs):

1. **Approach 1 — Local Hierarchical Stratification (Per-Peptidoform Only):**
   Round-robin each over-cap peptidoform's `k` picks across its datasets and runs independently. Simple and $O(|E|)$, but blind to global dataset/run imbalance.
2. **Approach 2 — Coupled Concave-over-Modular Submodular Optimization via Tree-Greedy + Coordinate Refinement *(Selected)*:**
   Maximizes a monotone submodular concave-over-modular objective (`g(c) = log(1 + c)`) combining global dataset/run coverage & balance with per-peptidoform dataset/run spread, initialized on mandatory (`<= k`) and single-run baseline counts, solved in most-constrained-first order (with a dedicated `O(deg)` argmax fast path for the `k = 1` default and exact local tree-greedy for `k >= 2`), and refined via block coordinate ascent sweeps. Runs in pure Python/NumPy/PyArrow with zero new dependencies, compact CSR memory, and near-global optimality in 2–3 sweeps.
3. **Approach 3 — Global Exact Convex Min-Cost Flow or Global Minoux Lazy Greedy:**
   Solves the exact same coupled objective globally via a 3-layer convex network flow (`source -> p -> (p, d) -> r -> d -> sink`) or a global priority queue over all edges. Requires either a heavy compiled solver + arc expansion or a multi-GB Python heap for `< 1%` gain over Approach 2. *(A small pure-Python exact convex min-cost flow solver is used in unit tests as an independent reference oracle.)*

---

## 5. Detailed Design

### 5.1 ProForma 2.0 Conversion (`src/massivekb_extractor/proforma.py`)

- **Input formats handled:**
  - Unmodified uppercase sequences (fast path: `seq.isalpha() and seq.isupper()` → returned immediately unchanged).
  - MassIVE-KB / MS-GF+ unbracketed signed mass shifts:
    - N-terminal (one or more leading signed deltas before the first residue): `+42.011PEPTIDE` → `[Acetyl]-PEPTIDE`, `+43.006-17.027QPEPTIDE` → `[Carbamyl][Ammonia-loss]-QPEPTIDE`.
    - Residue-attached (one or more signed deltas after a residue): `C+57.021M+15.995K` → `C[Carbamidomethyl]M[Oxidation]K`, `M+15.995+15.995` → `M[Oxidation][Oxidation]`.
  - Parenthesized or bracketed numeric deltas: `M(+15.995)`, `M[+15.995]`, `M(15.995)`, `[+42.011]-PEPTIDE`, `(+42.011)PEPTIDE` → normalized identically via the same `(site, mass)` UNIMOD lookup, with explicit sign (`[+delta]` / `[-delta]`) on fallback.
  - Existing ProForma 2.0 non-numeric tags (e.g., `M[Oxidation]`, `C[UNIMOD:4]`, `[Acetyl]-PEPTIDE`, `PEPTIDE-[Amidated]`): preserved idempotently without mangling.
  - Optional C-terminal signed numeric shifts (`PEPTIDE-[+delta]`): preserved/normalized as `-[UNIMOD_or_+delta]`.
- **UNIMOD Name Resolution (`(site, monoisotopic_mass)` lookup table):**
  - Curated, verified table of standard MassIVE-KB modifications using official UNIMOD names verified against `pyteomics.proforma.UnimodResolver`:
    - **N-term:** `Acetyl` (+42.010565), `Carbamyl` (+43.005814), `Ammonia-loss` (-17.026549), `Dehydrated` (-18.010565), `Formyl` (+27.994915), `TMT6plex` (+229.162932), `TMTpro` (+304.207146), `iTRAQ4plex` (+144.102063), `iTRAQ8plex` (+304.205360), `Dimethyl` (+28.031300), `Dimethyl:2H(4)` (+32.056407), `Dimethyl:2H(6)13C(2)` (+36.075670), `Carbamidomethyl` (+57.021464), `Propionyl` (+56.026215).
    - **Residues:**
      - `C`: `Carbamidomethyl` (+57.021464), `Carboxymethyl` (+58.005479), `Pyro-carbamidomethyl` (+39.994915), `Ammonia-loss` (-17.026549), `Methylthio` (+45.987721), `Propionamide` (+71.037114), `NEM` (+125.047679), `Oxidation` (+15.994915), `Dioxidation` (+31.989829), `Trioxidation` (+47.984744).
      - `M`: `Oxidation` (+15.994915), `Dioxidation` (+31.989829).
      - `N`, `Q`: `Deamidated` (+0.984016); `Q`: `Gln->pyro-Glu` (-17.026549); `E`: `Glu->pyro-Glu` (-18.010565).
      - `S`, `T`, `Y`: `Phospho` (+79.966331); `S`, `T`: `Dehydrated` (-18.010565); `Y`: `Nitro` (+44.985078).
      - `K`: `Acetyl` (+42.010565), `Carbamyl` (+43.005814), `GG` (+114.042927), `Methyl` (+14.015650), `Dimethyl` (+28.031300), `Trimethyl` (+42.046950), `Formyl` (+27.994915), `Succinyl` (+100.016044), `Propionyl` (+56.026215), `Crotonyl` (+68.026215), `Malonyl` (+86.000394), `TMT6plex` (+229.162932), `TMTpro` (+304.207146), `iTRAQ4plex` (+144.102063), `iTRAQ8plex` (+304.205360), `Biotin` (+226.077598), `Label:13C(6)15N(2)` (+8.014199), `Label:13C(6)` (+6.020129), `Label:2H(4)` (+4.025107).
      - `R`: `Methyl` (+14.015650), `Dimethyl` (+28.031300), `Deamidated` (+0.984016), `Label:13C(6)15N(4)` (+10.008269), `Label:13C(6)` (+6.020129).
      - `P`, `W`, `H`, `D`, `F`, `Y`: `Oxidation` (+15.994915); `W`: `Dioxidation` (+31.989829).
  - **Matching tolerance:** `0.0015 Da` (`1.5 mDa`); selects the nearest entry on that site within tolerance if either unique or separated from the second-nearest entry by `>= 0.0005 Da` (cleanly distinguishing 3-decimal rounded `+304.207` `TMTpro` vs `+304.205` `iTRAQ8plex`), otherwise falls back to signed `[+delta]` / `[-delta]` preserving the original numeric string (adding leading `+` if unsigned).
- **Performance:** Memoized in a plain dict (`proforma_cache: dict[str, str]`) per pipeline pass (plus batch `dictionary_encode` in PyArrow scans), so conversion runs once per unique annotation string rather than once per PSM row.
- **Charge:** Kept strictly separate in `charge` / `opt_psm_charge` / MGF `CHARGE`; never appended as `/charge`.

### 5.2 Peptidoform Ion Keying & Source Identification

- **Grouping key:** `(proforma_sequence, parsed_charge)`.
  - Charge parsing normalizes `"2"`, `"2+"`, `"2.0"` → `2`, and preserves negative charges `"-2"` / `"2-"` → `-2`.
- **Missing annotation / charge rows:**
  - Empty/whitespace `annotation`: treated as **unkeyed**—retained untouched, counted in `unkeyed_psms`, and included in baseline dataset/run tallies.
  - Non-empty `annotation` with missing/unparseable `charge`: keyed as `(proforma_sequence, None)` so it is still capped at `k`.
  - Empty `group_column` (`filename`): skipped to match `group_tsv`.
- **Required columns when capping is enabled (`max_psms_per_peptidoform >= 1`):**
  - Both `annotation_column` and `charge_column` must be non-empty and present in the TSV header; otherwise fail fast with an actionable error mentioning `--max_psms_per_peptidoform 0` to disable capping.
- **Run & dataset keys:**
  - Run key = `normalize_remote_path(raw_filename, apply_massive_quirks=...)` when `normalize_paths=True`, else `raw_filename.strip()`.
  - Dataset key = `extract_dataset_id(run_key) or "local"`, matching `grouping.py` and `manifest.tsv`.

### 5.3 Submodular Optimization Formulation (Approach 2)

Let $k \ge 1$ be `max_psms_per_peptidoform`, $n_{p,r}$ the count of PSMs for peptidoform ion $p$ in run $r$ (dataset $d = d(r)$), and $n_p = \sum_r n_{p,r}$.

- **Fixed/baseline partition:** All mandatory peptidoforms ($n_p \le k$), all unkeyed rows, AND all single-run over-cap peptidoforms ($\text{deg}(p) = 1$, whose quota on their sole run is fixed at $k$) contribute their fixed counts directly into $c_r^{(0)}, c_d^{(0)}$.
- **Active over-cap partition ($\mathcal{P}_{\text{act}} = \{p : n_p > k \text{ and } \text{deg}(p) \ge 2\}$):** Choose integer quotas $x_{p,r} \in \{0, \dots, \min(n_{p,r}, k)\}$ with $\sum_r x_{p,r} = k$.
- **Objective:**
  $$F(x) = w_D \sum_{d \in \mathcal{D}} g(c_d) + w_R \sum_{r \in \mathcal{R}} g(c_r) + u_D \sum_{p \in \mathcal{P}_{\text{act}}} \sum_{d} g(c_{p,d}) + u_R \sum_{p \in \mathcal{P}_{\text{act}}} \sum_{r} g(c_{p,r})$$
  with $g(c) = \log(1 + c)$, marginal gain $\Delta g(c) = \operatorname{log1p}(1 / (c + 1))$, and default `DiversityWeights(w_dataset=2.0, w_run=1.0, u_dataset=2.0, u_run=1.0)`.

### 5.4 High-Efficiency Streaming + Compact CSR Execution Architecture

1. **Fast Pass 1a (PyArrow C++ streaming column scan with `csv.reader` fallback):**
   - Stream ONLY `[group_column, annotation_column, charge_column]` as `pa.large_string()` in 16 MB blocks via `pyarrow.csv.open_csv` (fallback to `csv.reader` with widened `csv.field_size_limit` if PyArrow rejects malformed/ragged TSVs).
   - Dictionary-encode each batch (`pc.dictionary_encode`) so path normalization, ProForma 2.0 conversion, and charge parsing run only on each batch's unique strings (memoized across batches).
   - Accumulate `pep_totals` in a compact integer `array('I')` / NumPy array indexed by `pep_id`, and collect all unique runs and datasets.
   - Assign deterministic sorted IDs (`run_id` in `0..R-1`, `ds_id` in `0..D-1`, `overcap_pep_id` in `0..M-1` for `n_p > k`), then discard all non-over-cap keys from the peptidoform dictionary.
   - Fast path when `M == 0`: skip Pass 1b and solver, emit ProForma-converted rows directly, and compute exact before==after statistics.
2. **Fast Pass 1b (Vectorized NumPy CSR builder):**
   - Stream the same 3 columns once more (hot in OS page cache).
   - Update `orig_run_counts` and `base_run_counts` (for mandatory + unkeyed rows) via vectorized `np.bincount`.
   - For over-cap rows, pack `uint64` `(pep_id << 32) | run_id`, collapse each batch via `np.unique(..., return_counts=True)`, and periodically compact buffered `(keys, counts)` via `argsort` + `np.add.reduceat`.
   - Produces sorted CSR arrays (`indptr: int64[M+1]`, `edge_run_ids: int32[E]`, `edge_ds_ids: int32[E]`, `edge_counts: int32[E]`, `edge_quotas: int32[E]`) with zero Python per-edge dict overhead.
3. **High-Efficiency Solver (Pass 1c):**
   - **Pre-fold single-run peptidoforms (`deg == 1`):** Set `edge_quotas[indptr[p]] = k`, add `k` to `base_run_counts` / `base_ds_counts`, and exclude them from active optimization.
   - **Vectorized deterministic tie-breakers:** Compute fixed `uint64` SplitMix64 `edge_ties` across all edges in one NumPy call from `(seed, pep_id, run_id)` so ties are uniformly randomized yet fixed across passes (guaranteeing oscillation-free convergence).
   - **O(1)-updated cached marginal gain tables:** Maintain `gain_d[d] = w_D * log1p(1 / (c_d[d] + 1))` and `gain_r[r] = w_R * log1p(1 / (c_r[r] + 1))`, updated only for the touched run/dataset on count changes—eliminating `log1p` calls from the inner edge scan.
   - **Constrained-first Pass 1 order:** Sort active peptidoforms ascending by `(num_distinct_datasets, deg, total_psms, pep_id)`.
   - **Dedicated `k == 1` fast path (the default!):** Because local terms `(u_D + u_R) * log(2)` are constant across all candidate runs when `k == 1`, each peptidoform solve is a single exact `argmax` over `gain_d[d] + gain_r[r]` (tight scalar loop for `deg <= 128`, vectorized NumPy for `deg > 128`)—zero heap, zero inner loop.
   - **General `k >= 2` exact tree-greedy solver:** Local lazy max-heap over `p`'s edges using cached `gain_d`, `gain_r` and precomputed `local_dlog[0..k]`.
   - **Block Coordinate Ascent (`passes 2..max_passes`, default `max_passes = 3`):** Sweep active peptidoforms, subtract `p`'s current allocation, re-solve `p` exactly, accept strictly iff `new_delta > old_delta + 1e-12`, and stop early when `changed == 0` (`converged = True`).
4. **Fast Streaming Pass 2 (ProForma emission + Algorithm S):**
   - Split selected over-cap edges (`quota > 0`) into `full_edges` (`quota == count`, take all with zero RNG calls) and `partial_edges` (`0 < quota < count`).
   - When `k == 1`, pre-sample one target row index `rng.randrange(count)` per partial edge before streaming so Pass 2 performs **zero RNG calls per row** (just an integer countdown). For `k >= 2`, apply Knuth/Vitter online exact-`k` Algorithm S with a seeded `random.Random(seed)`.
   - Stream the input TSV via `csv.reader`/`csv.writer` with an 8 MB I/O buffer, replacing only `row[ann_idx]` with the memoized ProForma 2.0 string and preserving all other columns and header verbatim.

### 5.5 Source Coverage & Diversity Statistics Report

Whenever filtering runs (`max_psms_per_peptidoform >= 1`), emit two published artifacts:
- `source_coverage_report.txt` (human-readable)
- `source_coverage_stats.json` (machine-readable)

Metrics included:
- **Configuration & optimization diagnostics:** `max_psms_per_peptidoform`, `seed`, `max_passes`, `passes_completed`, `converged`, `weights`, `objective_after_init`, `objective_final`.
- **PSM & peptidoform summary:** `psms_before`, `psms_after`, `psm_retention_pct`, `unique_peptidoform_ions`, `uncapped_peptidoform_ions` (`<= k`), `capped_peptidoform_ions` (`> k`), `unkeyed_psms`, per-peptidoform PSM distribution (`min`, `median`, `mean`, `p95`, `max`) before vs. after.
- **Global dataset & run coverage and balance (before vs. after):** `datasets_total`, `datasets_covered`, `dataset_coverage_pct`, `runs_total`, `runs_covered`, `run_coverage_pct`; active-source (`count > 0`) PSM distribution (`min`, `median`, `mean`, `p95`, `max`); concentration/diversity metrics over active sources (`top1_share_pct`, `top5_share_pct` [datasets], `top10_share_pct`, `gini_coefficient`, `effective_count` = $\exp(H)$, `normalized_entropy` = $H / \ln(N_{\text{active}})$ with `1.0` for `1` active source and `0.0` for `0`).
- **Per-peptidoform source diversity (across capped peptidoforms `n_p > k`):** mean & median distinct datasets/runs selected vs. theoretical maximum `min(k, available)`, mean diversity saturation `%`, and fraction reaching 100% of theoretical max diversity.
- **Top 10 datasets before vs. after table:** dataset ID, PSMs before (% share), PSMs after (% share), runs covered before/after.

### 5.6 Pipeline & CLI Integration

- **Python package & standalone CLI:**
  - `src/massivekb_extractor/proforma.py`: `to_proforma(sequence: str) -> str`, `UNIMOD_MODIFICATIONS`, `resolve_unimod_name(...)`.
  - `src/massivekb_extractor/filtering.py`: `DiversityWeights`, `SourceDistributionStats`, `FilterCoverageReport`, `filter_psms_tsv(...)`, `format_coverage_report(...)`.
  - Console script `massivekb-filter-psms` in `pyproject.toml` / `cli.py`.
  - `grouping.py` / `massivekb-group-tsv`: optional `--convert-proforma` flag (`convert_proforma: bool = False` in Python API for backward compatibility; enabled in Nextflow `GROUP_TSV`) so annotations are still converted to ProForma 2.0 when capping is disabled (`--max_psms_per_peptidoform 0`).
- **Nextflow workflow integration:**
  - New parameters in `nextflow.config`, `nextflow_schema.json`, `main.nf`, and `workflows/massivekb_extract.nf`:
    - `--max_psms_per_peptidoform` (default `1`; integer `>= 1` enables filtering; `0` or `null` disables capping)
    - `--filter_seed` (default `42`; integer RNG seed)
    - `--filter_passes` (default `3`; integer `>= 1` max coordinate-ascent passes)
  - New optional Nextflow process `modules/local/filter_psms/main.nf` (`FILTER_PSMS`, `label 'process_medium'`):
    - Runs when `params.max_psms_per_peptidoform != null && (params.max_psms_per_peptidoform as int) > 0`, placed between `DOWNLOAD_METADATA` / `--metadata_tsv` and `GROUP_TSV`.
    - Publishes `source_coverage_report.txt` and `source_coverage_stats.json` to `--outdir` via `conf/modules.config`.
    - `GROUP_TSV` receives `filtered_tsv` when filtering is active (or raw `metadata_ch` when disabled) and always passes `--convert-proforma` so ProForma 2.0 output is guaranteed in both modes.
    - `SUMMARIZE_RUNS` takes an optional `filter_stats` input (`[]` when filtering is disabled) and appends a concise `=== SOURCE COVERAGE (FILTERING) ===` section to `processing_summary.txt` when present.
    - `workflows/massivekb_extract.nf` startup banner displays the active cap/seed (or `disabled (all PSMs)` when `0`/`null`) and emits `coverage_report` and `coverage_stats`; `main.nf` completion log displays headline coverage stats and report path when present.

### 5.7 Verification & Reference Testing Strategy

- **ProForma 2.0 compliance tests:** Validate all UNIMOD names in our lookup table against `pyteomics.proforma.UnimodResolver`, validate every converted output with `pyteomics.proforma.parse`, verify MassIVE-KB edge cases (`+42.011`, `+43.006-17.027`, `C+57.021`, `M+15.995`, `N+0.984`, `Q-17.027`, `E-18.011`, `S/T/Y+79.966`, `TMTpro` vs `iTRAQ8plex`, unrecognized `+delta` fallback, idempotency on ProForma 2.0, unsigned parenthesized deltas, multi-mod on one residue, empty/unmodified fast path).
- **Exact reference oracle test:** Pure-Python exact separable convex min-cost flow solver (successive shortest paths on `source -> p -> (p, d) -> r -> d -> sink`) in `tests/test_filtering.py`, verifying Approach 2 achieves `>= 99%` of the exact global optimum for both `k = 1` (fast path) and `k >= 2` (tree-greedy) across diverse randomized topologies.
- **Correctness, edge-case, & integration tests:** Hard `<= k` cap per `(proforma, charge)`, 100% retention of `<= k` peptidoforms, single-run pre-folding equivalence, PyArrow vs `csv.reader` fallback equivalence (including ragged/quoted/wide >128 KB fields), determinism across runs, strict monotone objective improvement, `M == 0` fast path, empty TSV, single-dataset/single-run Gini & entropy edge cases, standalone CLI test, and Nextflow end-to-end tests for both default (`k = 1`), multi-PSM (`k = 2`), `--retry_failed`, and uncapped (`k = 0`, verifying ProForma conversion still runs and `FILTER_PSMS` is skipped).

---

## 6. Left to the Builder

- Internal helper naming inside `proforma.py` and `filtering.py`.
- Exact batch compaction threshold during Pass 1b (e.g., 4M entries) and degree cutoff between tight scalar loop vs NumPy vectorization in the `k = 1` fast path (e.g., `deg <= 128`).
- Exact ASCII table column alignment in `source_coverage_report.txt` (provided all Section 5.5 metrics are clearly presented and key summary lines are parseable).
- Exact wording of README documentation updates.
