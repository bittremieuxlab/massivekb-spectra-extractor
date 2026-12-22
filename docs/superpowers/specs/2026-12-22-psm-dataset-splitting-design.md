# PSM Dataset Splitting Design

**Date:** 2026-12-22
**Status:** Draft (pending user approval)
**Scope:** Sequence-disjoint, similarity-aware splitting of extracted MassIVE-KB PSMs into separate training, validation, and test HUPO-PSI `.mzpeak` archives—with flexible relative/absolute split sizing, PTM/charge/I-L/N-D/Q-E canonicalization, nested missed-cleavage linking, giant-component-safe graph clustering, diagnostics reporting, standalone CLI, and Nextflow pipeline integration.

---

## 1. Intent & Why

When training and evaluating proteomics machine learning models (e.g., *de novo* peptide sequencing, fragment-intensity prediction, rescoring) on extracted MassIVE-KB spectra, naive random PSM splitting leaks identical peptides across splits, and standard exact-sequence disjoint splitting (after stripping PTMs, ignoring charge, and equating `I`/`L` and deamidated `N`/`Q` with `D`/`E`) still leaks **homologous point-mutation variants** and **nested missed-cleavage peptides** (which share identical `b`- or `y`-ion ladders) across train, validation, and test sets.

On real reviewed human tryptic peptides (`1.24M` unique normalized sequences, 0–1 missed cleavages), exact-sequence random splitting leaves **86%** of validation/test peptides that have a close neighbor ($\le 0.20$ normalized edit distance) with a neighbor in `train`, and leaves **48.7%** of all validation/test peptides with an exact nested missed-cleavage partner in `train`.

This feature adds a scalable, pure-Python/NumPy splitting engine and streaming `.mzpeak` partitioner—usable both as a standalone CLI (`massivekb-split-spectra`) on any extracted `.mzpeak` archive(s) and as an optional Nextflow pipeline stage—that partitions **all** extracted PSMs into separate `<prefix>_train.mzpeak`, `<prefix>_val.mzpeak`, and `<prefix>_test.mzpeak` archives with strict canonical-peptide disjointness, minimal cross-split sequence similarity, unbiased covariate distributions, and exact user-specified split sizes.

---

## 2. Goals, Non-Goals, and Anti-Goals

### Goals
- **Flexible, user-friendly split sizing:** Support relative percentages/fractions (default `80,10,10`; also accepts `80/10/10` or `0.8,0.1,0.1`) and absolute PSM targets for validation and test (`--val_size` + `--test_size`, with all remaining PSMs assigned to `train`), including explicit `0` for `val` or `test` when a 2-way split is desired.
- **Strict chemical & MS canonical equivalence:** Normalize every peptide annotation by stripping all PTM notations (both legacy MassIVE-KB signed mass deltas and ProForma 2.0 bracketed/global/labile tags), ignoring precursor charge, and mapping `I/J → L`, `N/B → D`, `Q/Z → E` (without stripping flanking residues, verified absent in MassIVE-KB outputs). All PSMs sharing a canonical sequence are guaranteed to land in the same split (`0` canonical overlap).
- **Strong similarity separation without giant components or dropped PSMs:** Group peptides within normalized Levenshtein edit distance $\le \tau$ (default `0.20`) and exact nested missed-cleavage substrings ($\text{length} \ge 6$, default enabled) via **Hybrid Bounded Connected Components + Multi-Level Weighted Louvain** so normal peptide families stay 100% intact, giant percolation components are sliced cleanly along their sparsest bottlenecks, **100% of extracted PSMs are retained**, and `train`/`val`/`test` stay unbiased in peptide length and cluster-size distributions.
- **Self-contained, conformant `.mzpeak` outputs:** Emit separate HUPO-PSI mzPeak v0.9.0 archives per active split with contiguous re-indexed `index` / `scan_index` / `selected_ion_index` / `precursor_index`, pruned `source_files`, accurate Parquet footer counts, and (when MS1 scans are present) the parent and flanking MS1 scans needed by each split's MS2 spectra.
- **Transparent split diagnostics:** Emit `split_report.txt` and `split_stats.json` documenting split sizes, normalization collapse, graph/clustering statistics, per-split length/charge balance, and exact measured residual cross-split similarity edges and peptides.
- **Zero-overhead Nextflow integration:** Off by default (zero behavioral or output-file change to existing single-archive runs); when enabled, `SPLIT_SPECTRA` consumes `EXTRACT_RUN` batch archives directly instead of writing and re-reading a giant combined `.mzpeak` archive first.
- **MassIVE-KB scale & reproducibility:** Handle millions of unique peptides and tens of millions of PSMs within Nextflow `process_medium` memory (16 GB base) with deterministic, seed-controlled output and zero new runtime dependencies.

### Non-Goals
- **Legacy MGF splitting:** Splitting targets `.mzpeak` archives only; combining split parameters with `--output_format mgf` fails fast with an actionable error.
- **External sequence aligner binaries:** Do not bundle MMseqs2 or CD-HIT binaries.
- **Data-dropping homology pruning (GraphPart removal mode):** Never discard bridging PSMs to force zero edges above percolation; retain 100% of extracted PSMs and report exact residual cross-split edge counts transparently.
- **Run- or dataset-disjoint splitting:** Splits are sequence/similarity-disjoint, not LC-MS-run-disjoint (sharing an LC-MS run across splits is expected; shared flanking MS1 scans are copied into whichever split needs them).
- **Flanking-residue stripping:** MassIVE-KB `candidate_library_spectra` annotations have no flanking residues (verified across 240 live ProteoSAFe rows and `main`'s ProForma 2.0 spec); do not strip flanking characters.

### Anti-Goals
- **Silent ambiguity or silent data loss:** Never silently allow conflicting relative and absolute size flags, never silently infer a missing `--test_size` as `0` if only `--val_size` is provided, never silently accept ratios that do not sum to 1 or 100, and never silently drop unannotated MS2 rows.
- **Heavy new dependencies:** Do not add compiled clustering/graph packages (`scipy`, `igraph`, `leidenalg`, `networkx`, `rapidfuzz`, `mmseqs`) to `pyproject.toml`.
- **Size-biased greedy packing:** Never pack largest clusters first into `val`/`test` (which biases evaluation toward abundant/homologous peptide families), and never dump an unsplit short-peptide giant component into `train` (which strips short peptides out of `val`/`test`).

---

## 3. Constraints

- **Python & tooling:** Python `>= 3.11`; runtime dependencies strictly limited to existing `pyproject.toml` packages (`numpy`, `pyarrow`, `pyteomics`, `lxml`, `psims`, stdlib); code line length `<= 79` chars, comments/docstrings `<= 72` chars; NumPy-style docstrings on public APIs; must pass `ruff format --check`, `ruff check`, `ty check`, `pytest`, `nextflow lint`, and `tests/test_release_hygiene.py`.
- **Parameter parity:** Every Nextflow parameter added to `nextflow.config` must have an identical default in `nextflow_schema.json` and appear in `main.nf`'s `helpMessage()` (enforced by `test_nextflow_config_schema_and_help_parameter_parity`).
- **Memory & streaming:** Peak arrays (`spectra_peaks.parquet`, `spectra_data.parquet`) must never be materialized in memory across the whole dataset. Pass 1 reads only lightweight metadata columns; Pass 2 streams each input `.mzpeak` archive in bounded Arrow batches (`65,536` rows) through `_RowGroupCoalescer` into sibling temporary Parquet files (never `/tmp`) before atomic ZIP64 packing.
- **Determinism:** Given identical input `.mzpeak` file(s) and parameters (`seed`, thresholds, targets), output split membership, statistics, and `.mzpeak` archives must be deterministic across repeated runs (with input paths sorted deterministically as in `merge_mzpeak_files`).

---

## 4. Approaches Considered

We empirically benchmarked six strategies on the reviewed human Swiss-Prot proteome (trypsin, 0–1 missed cleavages, normalized `I→L`, `N→D`, `Q→E`; 245k–268k peptides for full sweeps and **1,240,451** unique peptides at full proteome scale, 80/10/10 split):

1. **Exact-Sequence Disjoint Random Split (Field baseline):**
   Deduplicates canonical peptides and splits randomly. Fast ($O(N)$) and exact balance, but leaks **86.0%** of non-singleton val/test peptides ($\tau = 0.20$) and **48.7%** of all val/test peptides via nested missed-cleavage substrings.
2. **Subsampled Pairwise Distance Matrix + Landmark Clustering + Voronoi Nearest-Neighbor:**
   Subsamples $S$ landmarks, clusters their $S \times S$ distance matrix, and assigns all remaining peptides to their nearest landmark's split. Empirically **refuted in discrete peptide space** by the curse of dimensionality: across $S = 500$ to $10{,}000$ landmarks, median nearest-landmark distance stays `0.455–0.556`, **36.7%–44.7% of all peptides have an exact tie (`d1 == d2`) on a Voronoi boundary**, and **86.5%–93.5%** sit within `0.10` of a boundary. Even in Voronoi's minimum-boundary 3-ball limit (which induces length covariate shift), it leaked **37.8%** ($\tau = 0.20$) to **51.8%** ($\tau = 0.30$) of non-singletons (47%–60% for $K = 30\text{--}100$), had noisier split balance (±1–3%), and scales poorly at $O(N \cdot S)$ (hours for $2\text{M} \times 10\text{k}$).
3. **Pure $k$-mer Overlap Graph (No Edit Distance):**
   Connects peptides sharing any $k$-mer ($k = 5, 6, 7$) without edit-distance verification. Fails in both directions: pure 5/6/7-mer overlap produces **63%–97% spurious edges** (`dist > 0.40`), collapses **87%–99.6%** of the proteome into a giant component ($k = 5, 6$), *and* still misses **69%–84%** of same-length homologous point mutations. Keeping vectorized 64-bit Myers edit-distance verification adds only ~2 s per 267k peptides (faster than clustering millions of spurious $k$-mer edges).
4. **Pure Connected Components on Similarity Graph $G_\tau$ (Single-Linkage):**
   Zero cross-split edges, but undergoes a sharp **percolation giant-component transition** driven by short (length 6–9) peptides: max component reaches **5.7%–7.9%** on 1.24M peptides at $\tau = 0.15\text{--}0.20$, **10.8%–20.4%** on 245k peptides at $\tau = 0.25\text{--}0.30$, and **38.2%** when adding length-6 nested substrings. Placing an unsplit giant component in `train` breaks split balance and systematically strips short peptides from `val`/`test`.
5. **Greedy Representative / Star Clustering (CD-HIT / Linclust style) or GraphPart Deletion:**
   Greedy star clustering eliminates giant components (`max <= 0.02%`) in $O(N)$, but slices dense multi-hop families (14.5%–18.2% cut edges; 24%–32% non-singleton leakage—6×–20× worse than Strategy 6). GraphPart-style node removal achieves 0% leakage above percolation only by discarding ~5%–20% of PSMs, violating the requirement to split all extracted PSMs. *(External MMseqs2 also requires a non-Python binary dependency.)*
6. **Hybrid Bounded Connected Components + Multi-Level Weighted Louvain on Sparse $k$-mer/Spaced-Seed + Exact Levenshtein + Nested-Substring Graph *(Selected by user)*:**
   Builds the exact verified similarity graph in pure NumPy (~70 s for 1.24M peptides), keeps every normal connected component intact (0% leakage), partitions *only* oversized/giant components via size-bounded multi-level weighted Louvain (giving edit-distance edges higher weight than substring-only bridges), and assigns clusters in seeded randomized capacity-aware order. Delivers exact split sizes, capped max cluster ($\le 0.5\%$), zero dropped PSMs, zero length covariate shift, and an order-of-magnitude less residual leakage than Greedy Star or Voronoi (e.g., `0.79%` cut edges at $\tau = 0.25$; `1.89%` substring-6 cuts vs `24.87%` without substring linking).

---

## 5. Detailed Design

### 5.1 Split Size Specification & Validation

- **Split specification modes (user decision):**
  1. **Relative mode (`ratios`):** Three non-negative floats `(train, val, test)` parsed from a string separated by `,`, `/`, or `:` (e.g. `"80,10,10"`, `"80/10/10"`, `"0.8,0.1,0.1"`, `"90,10,0"`).
     - `[Design call]` Strict sum validation: accept iff either (a) all three values are in `[0.0, 1.0]` and `abs(sum - 1.0) <= 1e-6`, OR (b) `abs(sum - 100.0) <= 1e-4` (divided by `100.0`). Reject ambiguous sums (e.g. `"80,10,5"`) with a clear `ValueError`.
     - Require `train > 0` and `val + test > 0`.
     - Integer PSM targets from total `N_psm`: `T_val = round(r_val * N_psm)`, `T_test = round(r_test * N_psm)`, `T_train = N_psm - T_val - T_test`. If `r_val > 0` and `T_val == 0` (on tiny datasets with `N_psm >= active_splits`), bump `T_val = 1` (likewise `T_test`), deducting from `T_train`; fail fast if `N_psm < count(r_s > 0)` (not enough PSMs to populate requested non-zero splits).
  2. **Absolute mode (`absolute`):** Explicit non-negative integer PSM counts `val_size` and `test_size`; `T_train = N_psm - val_size - test_size`.
     - `[Design call]` Require **both** `val_size` and `test_size` to be explicitly provided (either may be `0`, provided `val_size + test_size > 0`) so omitting one by accident never silently produces a 0-PSM split.
     - Fail fast with a clear `ValueError` if `val_size + test_size >= N_psm` (leaving `<= 0` PSMs for `train`).
  - **Mutual exclusivity:** Specifying `split_ratios` together with `val_size` or `test_size` fails fast with a `ValueError` (both in CLI and Nextflow).
  - **Default:** When splitting is enabled without explicit sizes (e.g., Nextflow `--split_dataset` or CLI `massivekb-split-spectra` with no size flags), default to relative `"80,10,10"`.

### 5.2 Peptide Sequence Canonicalization

- **Function:** `canonicalize_peptide_sequence(annotation: str) -> str` (memoized across PSM rows in a per-pass `dict[str, str]`).
- **Rules (user decisions + `[Design call]` edge cases):**
  1. Strip surrounding whitespace; return `""` if empty.
  2. Do **not** strip flanking residues (MassIVE-KB annotations have none).
  3. `[Design call]` Reject unsupported multi-chain / chimeric annotations containing `//` (inter-chain crosslinks) or `+` after a charge tag (`PEPTIDE/2+OTHER/3`) with a clear `ValueError` (matching `pyteomics.proforma.parse`).
  4. `[Design call]` Strip optional trailing charge tag matching `/[+-]?\d+$` (defensive handling for external archives that embed `/2` in `opt_annotation`).
  5. `[Design call]` Strip all balanced modification delimiters in a single linear scan with explicit ProForma 2.0 `(...)` disambiguation (verified against `pyteomics.proforma.parse`):
     - Always strip balanced `[...]`, `{...}`, and `<...>` (handling nested delimiters such as `K[Dimethyl:2H(4)]`, ProForma 2.0 global rules `<[Carbamidomethyl]@C>`, and labile mods `{Glycan:Hex}`).
     - For balanced `(...)`:
       - If content starts with `?` (`(?DQ)NGTWEM[Oxidation]K`): ProForma 2.0 ambiguous-order sequence — unwrap `(?...)` and **keep** the inner residues.
       - Else if `(...)` is immediately followed by `[` (`A(BC)[Phospho]D`, `A(B[Oxidation]C)[Phospho]D`): ProForma 2.0 modified sequence range — unwrap `(...)` and **keep** the inner peptide content (while stripping `[...]`).
       - Otherwise (`M(Oxidation)K`, `M(+15.995)K`, `M(15.995)K`, `K(GG)PEPTIDE`, `(Acetyl)PEPTIDE`): legacy parenthesized PTM — strip `(...)` completely.
     - Any unbalanced delimiter (`[`, `]`, `(`, `)`, `{`, `}`, `<`, `>`) raises `ValueError`.
  6. Strip unlocalized/terminal ProForma markers (`\^\d+`, `-`, `?`, `|`) and legacy MassIVE-KB/MS-GF+ signed numeric deltas (`[+-]\d+(?:\.\d+)?`, including compound N-terminal and internal shifts like `+43.006-17.027Q...` and `M+15.995+15.995`).
  7. `[Design call]` Validate remaining characters strictly: after uppercase conversion, every remaining character must be an ASCII letter `A..Z`. Any stray digits outside PTM tokens (e.g., unsigned `M15.995K`), stray symbols (`+`, `/`), non-ASCII characters, or empty result from a non-empty input (e.g., `"[Oxidation]"`) raises `ValueError` with the offending annotation so corrupted data is never silently mis-split.
  8. Apply chemical/MS equivalence mapping via `str.translate`:
     - `I → L`, `J → L` (`J` = ambiguous `I/L`)
     - `N → D`, `B → D` (`B` = ambiguous `N/D`; global `N→D` ensures transitivity across unmodified `N` ≡ `N[Deamidated]` ≡ `D`)
     - `Q → E`, `Z → E` (`Z` = ambiguous `Q/E`; global `Q→E` ensures transitivity across unmodified `Q` ≡ `Q[Deamidated]` ≡ `E`)
     - Rare valid residues (`U`, `O`, `X`) are preserved as distinct characters in the 26-letter alphabet.
- **Unannotated MS2 spectra `[Design call]`:**
  - `None` or empty/whitespace-only `opt_annotation` is valid unannotated input (never raises).
  - If an archive has zero annotated MS2 spectra (all `opt_annotation` null/empty), fail fast with a `ValueError`.
  - If some MS2 spectra have null/empty `opt_annotation` alongside annotated MS2s, keep every unannotated MS2 (never silently drop), assign each as an isolated weight-1 unit via the same randomized capacity-aware allocator, and report `unannotated_ms2_psms` explicitly in the split report.

### 5.3 Similarity Graph Construction ($G = (V, E, \omega)$)

Let unique non-empty canonical peptides be sorted lexicographically as node IDs `0..N-1`, with PSM weights `psm_weights: int64[N]`.

- **Fast path:** If `max_edit_distance == 0.0` and `not link_substrings`, skip graph construction entirely (`E = 0`; every canonical peptide is its own cluster).
- **Compact encoding `[Design call]`:**
  - Map ASCII letters `A..Z` to integer codes `0..25` (with pad code `26`) in a `uint8[N, L_enc]` array where `L_enc = min(max_len, 64)` (sequences with `len > 64` retain their Python strings for exact banded DP fallback), alongside `lengths: int32[N]` and 26-column amino-acid composition counts `counts: int16[N, 26]` (only 52 B/peptide, ~104 MB for 2M peptides).
- **Stage A — Normalized Edit-Distance Edges (`max_edit_distance > 0.0`, default `0.20`):**
  - Edge condition: $d_{\text{Lev}}(a, b) / \max(|a|, |b|) \le \tau$, equivalently $d_{\text{Lev}}(a, b) \le \lfloor \tau \cdot \max(|a|, |b|) + 10^{-9} \rfloor$.
  - **Multi-seed radix-sorted inverted index `[Design call]`:**
    - Extract seeds over the compact `uint8` matrix and deduplicate `(seed_hash, seq_id)` via `np.unique` on packed `uint64` (using base-27 polynomial encoding; `27^5 = 14,348,907 < 2^24`, so `(hash << 32) | seq_id` fits cleanly in one `uint64` up to $N < 2^{32}$):
      - Short-peptide seeds (applied to sequences with `len <= ceil(10 / (1 - tau))`, capped at `len <= 16`): contiguous 4-mer `(0, 1, 2, 3)` and spaced 4-mer `(0, 1, 3, 4)` (ensures high recall on length 6–10 peptides where 1–2 edits leave no 5-mer intact).
      - All-length seeds: contiguous 5-mer `(0, 1, 2, 3, 4)` and two spaced 5-mers `(0, 1, 3, 4, 5)` and `(0, 1, 2, 4, 5)`.
      - `[Design call]` If `tau > 0.25`, additionally include spaced 4-mer `(0, 2, 4, 5)` on sequences with `len <= 20` to maintain high recall at loose thresholds.
      - `[Design call]` For ultra-short peptides (`len < 4`, rare non-tryptic edge case): compare all pairs within the tiny length-`[1..5]` subset directly so even length 1–3 synthetic test peptides never miss an edit edge.
    - **Bounded bucket expansion `[Design call]`:**
      - Small buckets (`2 <= size <= max_exact_bucket`, default `32`): fully vectorized NumPy upper-triangle expansion (`mat[:, ii]`, `mat[:, jj]`).
      - Large buckets (`size > max_exact_bucket`): sort bucket members by `(length, seq_id)` and pair every member with the longest member (Linclust center) plus sliding-window neighbors `shift = 1..16`, guaranteeing $O(N)$ candidate generation even on poly-A/poly-E repeat buckets.
  - **Exact lossless two-stage prefilter:**
    1. Length bound: $|L_a - L_b| \le e_{\max}$.
    2. Multiset lower bound: $\max\!\big(\sum_c \max(c_a - c_b, 0),\ \sum_c \max(c_b - c_a, 0)\big) \le e_{\max}$ (exact lower bound on Levenshtein distance; eliminates >92% of raw candidates).
  - **Exact Levenshtein verification:**
    - Vectorized 64-bit Myers bit-parallel Levenshtein in chunks (`batch_size = 400_000`) for all pairs with `max(L_a, L_b) <= 64`.
    - Exact Ukkonen banded DP (`O(e_max * L)`) fallback for any pair with `max(L_a, L_b) > 64`.
- **Stage B — Exact Nested-Substring Edges (`link_substrings = True`, `min_substring_length = 6` — user decision):**
  - Connect `(u, v)` whenever `len(short) >= min_substring_length`, `len(long) > len(short)`, and `short in long`.
  - **Indexed lookup `[Design call]`:**
    - Let `k = min_substring_length` (default `6`). Build a radix-sorted inverted index over all contiguous $k$-mers of all sequences of length `> k` (for `k <= 6`, exact base-27 hash fits in 29 bits, packed into `uint64` with `seq_id`; for `k > 6`, use a 64-bit SplitMix/rolling hash paired with `seq_id` and exact string verification).
    - For each shorter sequence `i` with `len(peps[i]) >= k`, binary-search its prefix `peps[i][:k]` via `np.searchsorted`, scan only candidates `j` in that bucket with `len(peps[j]) > len(peps[i])`, and emit `(min(i, j), max(i, j))` when `peps[i] in peps[j]` (automatic when `len(peps[i]) == k` and hash is collision-free for `k <= 6`).
- **Combined Weighted Edge List `[Design call]`:**
  - Deduplicate all undirected edges `(u < v)` and track:
    - `edge_kind: uint8[E]` bitmask (`1 = edit`, `2 = substring`, `3 = both`).
    - `edge_weight: float32[E]`: `2.0` if edit edge (`edge_kind & 1 != 0`), else `1.0` for substring-only edges. Higher weight on edit edges biases Louvain to sever accidental 6-mer substring bridges before cutting true edit-distance homologs.

### 5.4 Strategy 6: Hybrid Bounded Connected Components + Multi-Level Weighted Louvain

1. **Effective cluster weight caps `[Design call]`:**
   - Let $S_{\min} = \min\{T_s : T_s > 0\}$ be the smallest active split's target PSM count, and $f_{\max} =$ `max_cluster_fraction` (default `0.005`, valid in `(0.0, 1.0]`).
   - If `f_max == 1.0`: **Pure Connected Components mode** (no Louvain partitioning).
   - Otherwise (`0.0 < f_max < 1.0`):
     $$C_{\max}^{\text{PSM}} = \min\!\Big(\max(2, T_{\text{train}}),\ \max\!\big(2,\ \min(25, S_{\min}),\ \lfloor f_{\max} \cdot N_{\text{PSM}} \rfloor\big)\Big)$$
     $$C_{\max}^{\text{pep}} = \max\!\big(2,\ \min(25, \lfloor N / 4 \rfloor),\ \lfloor f_{\max} \cdot N \rfloor\big)$$
   - The `>= 2` and `min(25, ...)` floors prevent either cap from ever degenerating to `1` on small/medium datasets (which would sever 100% of similarity edges), while preserving exact `0.5%` capping at MassIVE-KB scale (`N >= 5,000`) and avoiding shredding normal homologous families under small absolute holdouts (e.g., `--val_size 500` on 1M PSMs keeps `C_max_psm = 5,000`, letting oversized families land in `train` while `val`/`test` draw from normal clusters `<= 500`).
   - **Small-holdout feasibility guard:** If after Louvain, the total PSM weight residing in clusters of weight `<= S_min` is strictly less than `T_val + T_test` (possible only if oversized clusters absorb almost all PSMs), automatically re-partition oversized components using tightened cap `min(C_max_psm, max(2, S_min // 2))` so `val`/`test` can always be populated.
   - Any single indivisible canonical peptide with `psm_weights[i] > C_max_psm` remains atomic (never split across splits); Louvain prevents other nodes from merging onto it.
2. **Connected Components (Union-Find):**
   - Compute connected components of `G` in $O(N + E \cdot \alpha(N))$.
   - Every component with `comp_psms <= C_max_psm` **and** `comp_peps <= C_max_pep` (or containing only 1 canonical peptide) is kept **100% intact** (`0` cut edges).
3. **Size-Bounded Multi-Level Weighted Louvain (Oversized Components Only):**
   - For each oversized component (processed deterministically in sorted component-ID order):
     - Build the component's induced weighted adjacency list where each node carries `(node_psms, node_peps)` and total incident edge weight $d_u$, with $2m = \sum_u d_u$.
     - **Phase 1 (Local moves):** For up to `8` passes in seeded shuffled node order (`PCG64(seed)`), evaluate moving supernode `u` from community `c_old` to each neighboring community `c` satisfying `comm_psms[c] + node_psms[u] <= C_max_psm` and `comm_peps[c] + node_peps[u] <= C_max_pep`. Maximize exact Newman–Girvan modularity gain:
       $$\Delta Q \propto k_{u,\text{in}}(c) - \frac{d_u \cdot \Sigma_{\text{tot}}(c)}{2m}$$
       with deterministic tie-breaking by lowest community ID (`1e-12` tolerance). Stop when zero nodes move.
     - **Phase 2 (Graph coarsening):** Collapse communities into supernodes (summing `node_psms`, `node_peps`, and inter-community edge weights) and repeat up to `6` hierarchy levels until no move improves modularity.
   - Map final community IDs back to all original canonical peptides `0..N-1`.

### 5.5 Unbiased Capacity-Aware Split Assignment

1. **Cluster table:** Aggregate final clusters (plus any isolated unannotated MS2 units) into `(cluster_id, psm_weight)`, sorted deterministically by `cluster_id`.
2. **Oversized atomic singletons `[Design call]`:** Any cluster whose `psm_weight` exceeds the target of every non-train split (only possible when a single indivisible peptide has more PSMs than `T_val`/`T_test`) is assigned first to the active split with largest remaining capacity (typically `train`).
3. **Seeded randomized capacity-aware placement `[Design call]`:**
   - Permute all remaining clusters uniformly using `np.random.default_rng(seed)`.
   - Place each cluster `c` (weight `w`) into the active split `s` (`T_s > 0`) maximizing relative remaining deficit `(T_s - cur_s) / T_s` among splits with `cur_s < T_s`; if all active splits are already `>= T_s` (or placing `c` overshoots), pick the active split minimizing `(cur_s + w - T_s) / T_s`.
   - Because cluster order is uniformly random rather than largest-first, `train`, `val`, and `test` receive identically distributed cluster sizes, peptide lengths, charges, and PTMs.
4. **Local L1 target polish `[Design call]`:**
   - If total L1 error $\sum_s |\text{cur}_s - T_s| > 0$, perform a single deterministic bounded pass over small clusters (weight $\le \max_s |\text{cur}_s - T_s|$) checking single-cluster moves from over-target splits (`cur_a > T_a`) to under-target splits (`cur_b < T_b`) that strictly reduce $\sum_s |\text{cur}_s - T_s|$. (Stops immediately at `0` error; typically lands within 0–2 PSMs of exact target.)

### 5.6 Streaming `.mzpeak` Partitioner & Flanking MS1 Preservation

- **Multi-input streaming architecture (`split_mzpeak_files` in `mzpeak_io.py` + `splitting.py`):**
  - Accepts one or more input `.mzpeak` paths (sorted deterministically by `(p.name, str(p))`, matching `merge_mzpeak_files`).
  - **Pass 1 (Lightweight metadata scan):**
    - For each input `.mzpeak`, read `mzpeak_index.json` (checking `MS:1000579` for MS1 presence and `ms1_flanking_scans` / `ms1_rt_window_sec` provenance params) and stream only `["index", "ms_level", "opt_annotation", "opt_source_file_id", "time", "opt_scan_number", "opt_psm_charge"]` from `spectra_metadata.parquet`.
    - Record canonical sequence ID (or unannotated marker) per MS2 spectrum and accumulate PSM counts, raw annotation counts, and per-sequence length/charge stats.
    - If `has_ms1`, also read `["source_index", "precursor_index"]` from `spectra_metadata_precursors.parquet`.
  - **Split computation:** Run Sections 5.2–5.5 on the deduplicated canonical peptides to obtain `ms2_split` for every MS2 spectrum across all input files.
  - **Per-file MS1 inclusion mask (when `has_ms1`) `[Design call]`:**
    - Build `split_mask: uint8[M_f]` per input file (`bit s = 1` iff spectrum belongs to split `s`).
    - For each MS2 spectrum in split `s`:
      - Set bit `s` on its `precursor_index` MS1 (if non-null) so `precursor_index` links never dangle.
      - Resolve active MS1 window: explicit CLI/Nextflow `--ms1-flanking-scans` / `--ms1-rt-window` if supplied, else auto-read from input `mzpeak_index.json` `data_processing_method_list`.
      - When a window is known (`flanking_scans > 0` or `rt_window_sec is not None`): within each `opt_source_file_id`, select the up to `flanking_scans` MS1s immediately preceding and following each MS2 (in archive scan order, matching `ms_extract.py`) intersected with `|time_ms1 - time_ms2| <= rt_window_sec / 60.0` (when `rt_window_sec` is set), and set bit `s` on those MS1s.
      - Fallback when an input `.mzpeak` contains MS1 spectra with no recorded/supplied window parameters (e.g., standalone split of an external or unmerged archive): include all MS1 spectra of any `opt_source_file_id` that contributes at least one MS2 to split `s`, guaranteeing no missing flanking MS1 context.
  - **Pass 2 (Single streaming partition pass per input file):**
    - Open one streaming Parquet writer bundle (`spectra_metadata`, `scans`, `precursors`, `selected_ions`, `spectra_peaks`, `spectra_data`, each wrapped in `_RowGroupCoalescer`) per active split (`target_psms > 0`), staging temporary Parquet files in `temp_dir` or `output_dir` (never `/tmp`).
    - For each input `.mzpeak` file `f` and each active split `s` with `>= 1` kept spectrum:
      - Compute `keep_s = (split_mask & (1 << s)) != 0` and dense remapped `new_idx_s: int64[M_f]` (`-1` for dropped spectra, contiguous `split_spec_offset[s]..` for kept spectra).
      - Prune & remap `source_files`: copy only `source_files` entries whose `id` is referenced by kept spectra in split `s`, assigning contiguous `sf_000001..` IDs and updating `opt_source_file_id` and unpublished `mzspec:USI000000:<sf_id>` references (reusing `_remap_source_file_array` and `_remap_unpublished_usi_array`).
      - Stream all 6 Parquet tables in `65,536`-row Arrow batches, filtering by `keep_s`, remapping `index` / `source_index` / `precursor_index` (preserving nulls) / `point.spectrum_index`, re-numbering `scan_index` and `selected_ion_index` contiguously from split offsets, and tracking `peak_spec_count`, `data_spec_count`, `has_ms1`, `has_ms2`.
    - Close writers, attach mzPeak v0.9.0 `signal_footer_metadata`, record split provenance in `data_processing_method_list` (`split_name`, `split_seed`, `split_max_edit_distance`, `split_link_substrings`, `split_min_substring_length`), and pack each active split atomically via `_pack_zip_archive` into `<output_dir>/<output_prefix>_{train,val,test}.mzpeak`.
  - **2-way splits (`val_size == 0` or `test_size == 0`):** Only emit `.mzpeak` archives for splits with `target > 0`; a `0`-target split produces no file (recorded as `"skipped (target=0)"` in `split_report.txt`). If a non-zero target split receives `0` spectra due to indivisible clusters on a tiny dataset, emit a valid empty `.mzpeak` (via `_synthetic_empty_source_file`) and emit a warning in `split_report.txt`.

### 5.7 Diagnostics Report (`split_report.txt` & `split_stats.json`)

Whenever splitting runs, write both a human-readable `split_report.txt` and machine-readable `split_stats.json` containing:
- **Configuration:** `split_mode`, requested ratios/sizes, `max_edit_distance`, `link_substrings`, `min_substring_length`, `max_cluster_fraction`, `seed`, effective cluster caps (`max_cluster_psms`, `max_cluster_peptides`).
- **Input & canonicalization summary:** `total_ms2_psms`, `annotated_ms2_psms`, `unannotated_ms2_psms`, `input_ms1_spectra`, `unique_raw_annotations`, `unique_canonical_peptides`, `normalization_collapse_pct`.
- **Graph & clustering summary:** `edit_edges`, `substring_only_edges`, `total_edges`, `non_singleton_peptides`, `raw_connected_components`, `raw_max_component_peptides`, `raw_max_component_psms`, `raw_max_component_psm_pct`, `oversized_components_partitioned`, `final_clusters`, `final_max_cluster_peptides`, `final_max_cluster_psms`, `final_max_cluster_psm_pct`.
- **Per-split metrics (`train`, `val`, `test`):** `output_file`, `target_psms`, `actual_psms`, `actual_psm_pct`, `psm_delta`, `unique_canonical_peptides`, `unique_raw_annotations`, `clusters_assigned`, `ms1_spectra_written`, `total_spectra_written`, `source_files_count`, canonical peptide length stats (`min`, `median`, `mean`, `p95`, `max`), and charge-state histogram.
- **Cross-split leakage audit:**
  - `canonical_peptide_overlap` (verified `0` across all split pairs).
  - `edit_edges_cross_split` (count & % of all edit edges) and `substring_edges_cross_split` (count & % of all substring edges).
  - For both `val` and `test`: count & % of canonical peptides (and PSMs) having at least one `train` edit-distance neighbor ($\le \tau$) or `train` nested-substring partner ($\ge L_{\min}$).
- Machine-parseable `Key: value` lines in `split_report.txt` (e.g., `Train PSMs: ...`, `Validation PSMs: ...`, `Test PSMs: ...`, `Cross-split edit edges: ...`) so `main.nf`'s completion summary can display split highlights cleanly.

### 5.8 Python API, Standalone CLI, and Nextflow Integration

- **Python modules & exports `[Design call]`:**
  - New module `src/massivekb_extractor/splitting.py` exporting `SplitConfig`, `SplitPlan`, `SplitStats`, `SplitReport`, `parse_split_ratios`, `canonicalize_peptide_sequence`, `build_similarity_graph`, `cluster_peptides`, `assign_clusters_to_splits`, `split_mzpeak_files`, `format_split_report`.
  - Add low-level streaming `.mzpeak` partition helper(s) in `src/massivekb_extractor/mzpeak_io.py` (reusing existing schemas, `_RowGroupCoalescer`, `_remap_source_file_array`, `_remap_unpublished_usi_array`, `_pack_zip_archive`) and re-export primary public symbols in `src/massivekb_extractor/__init__.py`.
- **Standalone CLI (`massivekb-split-spectra` in `pyproject.toml` / `cli.py`) `[Design call]`:**
  - Positional `inputs` (`nargs="*"`) plus `--input-dir` / `--glob` (default `*.mzpeak`), matching `massivekb-merge-spectra`.
  - `--output-dir` (default `.`), `--output-prefix` (required when multiple inputs or `--input-dir`; defaults to input stem when a single `.mzpeak` file is given).
  - `--split-ratios` (default `"80,10,10"` when neither `--val-size` nor `--test-size` is set), `--val-size`, `--test-size`.
  - `--max-edit-distance` (default `0.20`), `--link-substrings` / `--no-link-substrings` (default `True`), `--min-substring-length` (default `6`), `--max-cluster-fraction` (default `0.005`), `--seed` (default `42`).
  - `--ms1-flanking-scans` (default `None` = auto from `mzpeak_index.json`), `--ms1-rt-window` (default `None` = auto from `mzpeak_index.json`).
  - `--task-id` (default `"unknown"`), `--compression-level` (default `3`), `--report-output` (default `<output_dir>/split_report.txt`), `--stats-output` (default `<output_dir>/split_stats.json`).
- **Nextflow pipeline integration (user decision + `[Design call]` wiring):**
  - New parameters in `nextflow.config`, `nextflow_schema.json`, `main.nf` (`helpMessage()`), and `workflows/massivekb_extract.nf`:
    - `--split_dataset` (`false`)
    - `--split_ratios` (`null`; defaults to `'80,10,10'` when `--split_dataset` is `true` and no absolute sizes are given)
    - `--val_size` (`null`)
    - `--test_size` (`null`)
    - `--split_max_edit_distance` (`0.20`)
    - `--split_link_substrings` (`true`)
    - `--split_min_substring_length` (`6`)
    - `--split_max_cluster_fraction` (`0.005`)
    - `--split_seed` (`42`)
  - **Activation rule:** `split_enabled = params.split_dataset || params.split_ratios != null || params.val_size != null || params.test_size != null`.
  - **Upfront workflow validation (before any downloads run!):**
    - Reject `--output_format != 'mzpeak'` when `split_enabled`.
    - Reject empty/null `--annotation_column` when `split_enabled`.
    - Reject simultaneous `--split_ratios` and `--val_size`/`--test_size`.
    - Reject specifying only one of `--val_size` / `--test_size` without the other.
    - Validate parameter ranges (`0 <= split_max_edit_distance < 1`, `split_min_substring_length >= 1`, `0 < split_max_cluster_fraction <= 1`, valid ratios syntax/sum, `val_size >= 0`, `test_size >= 0`, `val_size + test_size > 0`).
  - **New Nextflow process `modules/local/split_spectra/main.nf` (`SPLIT_SPECTRA`, `label 'process_medium'`):**
    - Replaces `MERGE_SPECTRA` in `workflows/massivekb_extract.nf` when `split_enabled` is `true`, consuming `extracted.spectra.toList()` directly so large datasets are never merged and re-compressed twice.
    - Emits `splits` (`path "${output_prefix}_{train,val,test}.mzpeak"`), `report` (`split_report.txt`), and `stats` (`split_stats.json`), all published to `--outdir` via `conf/modules.config` (`mode: params.publish_dir_mode`).
    - When `split_enabled` is `false`, `MERGE_SPECTRA` runs identically to today and `split_report` / `split_stats` workflow outputs are empty channels.
  - **Startup banner & completion summary:**
    - `workflows/massivekb_extract.nf` banner prints split mode/ratios/sizes, threshold, substring linking, and seed when enabled.
    - `main.nf` `logCompletionSummary()` prints the published split `.mzpeak` paths, `split_report.txt`, and train/val/test PSM counts when `split_report.txt` is present in `outdir`.

### 5.9 Verification & Testing Strategy

- **Independent reference oracles:**
  - Verify vectorized 64-bit Myers bit-parallel Levenshtein and banded Ukkonen DP (`len > 64`) against an independent pure-Python Wagner–Fischer DP oracle across randomized strings (lengths 1–90, edge cases, exact threshold boundaries).
  - Verify `canonicalize_peptide_sequence` against `pyteomics.proforma.parse` on single-chain ProForma 2.0 sequences (including `[...]`, `{...}`, `<...>`, `(?...)`, `(...)[...]`, `^n?`, C-term mods, and `/charge`), plus direct unit tests for legacy MassIVE-KB signed deltas, compound N-term mods, legacy parenthesized mods (`M(Oxidation)K`, `M(+15.995)K`), `I/J→L`, `N/B→D`, `Q/Z→E`, non-stripping of flanking-like characters, and `ValueError` rejection of malformed/crosslinked (`//`)/chimeric annotations.
  - Verify $k$-mer/spaced-seed graph recall against brute-force all-pairs Levenshtein on synthetic peptide benchmarks (lengths 6–30, 1–2 substitutions/indels, missed-cleavage substrings).
- **Splitting invariants & edge cases:**
  - Strict `0` canonical-peptide overlap across splits under PTMs, charges, `I/L`, and `N/D`/`Q/E` variants.
  - Exact nested-substring linking (`min_substring_length = 6` vs disabled).
  - Giant-component percolation test verifying Strategy 6 caps max cluster size while achieving far lower cross-split edge rate than Greedy Star / random and preserving balanced length distributions; plus `max_cluster_fraction = 1.0` Pure CC mode and `max_edit_distance = 0.0` exact-only mode.
  - Relative (`80,10,10`, `80/10/10`, `0.8,0.1,0.1`, `90,10,0`), absolute (`--val_size` + `--test_size`, including `0`), invalid combinations (`val_size + test_size >= N_psm`, mismatched sums, conflicting flags, missing partner).
  - Determinism across repeated runs and input-file permutations; unannotated MS2 handling; single oversized indivisible peptide handling.
- **`.mzpeak` partitioner & end-to-end tests:**
  - Round-trip verification of all 6 Parquet tables + `mzpeak_index.json` SHA-512 checksums + footer counts + `precursor_index` referential integrity + flanking MS1 retention (both `ms1_flanking_scans` and `ms1_rt_window`, shared MS1s across splits, and MS2-only archives) + multi-input archive splitting.
  - Standalone `massivekb-split-spectra` CLI tests and live Nextflow end-to-end tests (`--split_dataset`, `--split_ratios`, `--val_size`/`--test_size`, `--output_format mgf` fast-fail, and unchanged unsplit pipeline behavior).
  - Full quality gate: `pytest`, `ruff format --check`, `ruff check`, `ty check`, `nextflow lint`, and `test_release_hygiene.py`.

---

## 6. Left to the Builder

- Exact internal function decomposition and helper names inside `src/massivekb_extractor/splitting.py` and `src/massivekb_extractor/mzpeak_io.py`.
- Exact memory-chunking tuning (`batch_size` for Myers verification, bucket-expansion threshold `max_exact_bucket = 32`, sliding-window width `16`) provided recall, determinism, and `process_medium` RAM limits are preserved.
- Choice of exact 64-bit string hash for `min_substring_length > 6` substring indexing (e.g., deterministic polynomial/SplitMix64 hash with exact `short in long` verification).
- Exact ASCII table formatting and alignment in `split_report.txt` (provided all metrics from Section 5.7 and machine-parseable `Key: value` summary lines for `main.nf` are present).
- Exact wording of README documentation updates and parameter table rows.
