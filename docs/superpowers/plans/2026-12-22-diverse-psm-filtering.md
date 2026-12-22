# Diverse PSM Filtering & ProForma 2.0 Conversion Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Convert MassIVE-KB peptide annotations to HUPO-PSI ProForma 2.0 (UNIMOD names with `[+delta]` fallback, charge separate), cap PSMs per unique `(peptidoform, charge)` (default `1`, disableable via `0`/`null`) via fast coupled submodular optimization maximizing dataset and run source diversity, and publish before/after source coverage statistics across the CLI and Nextflow pipeline.

**Architecture:** A new `proforma.py` module normalizes MassIVE-KB modified sequences to ProForma 2.0 using a curated, `pyteomics`-verified `(site, mass)` UNIMOD table with memoization. A new `filtering.py` module streams large TSVs via C++ PyArrow (`pyarrow.csv.open_csv` with `csv.reader` fallback), packs over-cap `(peptidoform, run)` multiplicities into NumPy CSR arrays, solves Approach 2 (coupled `log(1 + c)` concave-over-modular optimization with single-run pre-folding, O(1)-cached marginal gains, a dedicated `k = 1` argmax fast path, general `k >= 2` local lazy-heap tree-greedy, and block coordinate ascent), emits filtered ProForma TSV rows via online exact-`k` sampling, and writes text/JSON coverage reports. Nextflow runs an optional `FILTER_PSMS` process (`process_medium`) before `GROUP_TSV` when `--max_psms_per_peptidoform > 0`, while `GROUP_TSV` always passes `--convert-proforma` so ProForma 2.0 output holds even when capping is disabled.

**Tech Stack:** Python `>= 3.11`, `numpy`, `pyarrow`, `pyteomics`, Nextflow DSL2 (`>= 24.04`), `pytest`, `ruff`, `ty`.

**Spec:** [docs/superpowers/specs/2026-12-22-diverse-psm-filtering-design.md](../specs/2026-12-22-diverse-psm-filtering-design.md)

## Global Constraints

- Python `>= 3.11`; zero new runtime dependencies beyond existing `pyproject.toml` (`lxml`, `numpy`, `psims`, `pyarrow`, `pyteomics`, stdlib).
- Code lines `<= 79` chars; comments/docstrings `<= 72` chars; NumPy-style docstrings for public APIs; must pass `ruff format --check`, `ruff check`, `ty check`, `pytest`, `nextflow lint`, and `tests/test_release_hygiene.py`.
- No flanking-residue stripping; ProForma 2.0 uses UNIMOD names with signed `[+delta]` / `[-delta]` fallback and keeps charge separate (never `/charge`).
- Every converted annotation must parse under `pyteomics.proforma.parse`; every UNIMOD name in the lookup table must resolve under `pyteomics.proforma.UnimodResolver`.
- Default `--max_psms_per_peptidoform` is `1`; `0` or `null` disables capping while keeping ProForma 2.0 conversion active.
- Nextflow parameter parity across `nextflow.config`, `nextflow_schema.json`, and `main.nf` (`helpMessage()`).
- Full input TSV rows must never be materialized in memory; wide fields (`> 128 KB`) must be supported.
- Deterministic output for identical `(input_tsv, k, seed)` independent of `--retry_failed`.

## Review Focus

- **Compound, near-isobaric, or non-standard MassIVE-KB deltas** (`+43.006-17.027Q...`, `-17.027C+57.021...`, `+304.207` TMTpro vs `+304.205` iTRAQ8plex, unsigned `M(15.995)`, unknown `+99.123`, already-ProForma `C[UNIMOD:4]` / `M[Oxidation]`): must never mislabel ambiguous masses, always emit signed mass fallbacks, remain idempotent on valid ProForma 2.0, and parse under `pyteomics.proforma.parse` (pinned in Task 1).
- **Ragged, quoted, or wide (`> 128 KB`) proteomics TSVs**: when `pyarrow.csv.open_csv` fails on malformed/ragged rows or huge fields, `filter_psms_tsv` must transparently fall back to `csv.reader` and produce identical filtered rows and coverage statistics (pinned in Task 3).
- **Missing annotation, missing/signed/decimal charge cells, and empty filenames** (`""`, `"NA"`, `"2+"`, `"2.0"`, `"-2"`, `"2-"`): empty annotations stay untouched (counted in `unkeyed_psms` and global baselines), missing charges cap under `(proforma, None)`, negative charges retain their sign, and empty filenames are skipped consistently with `group_tsv` (pinned in Task 3).
- **Degenerate distributions & boundary counts** (`k = 1`, `M = 0`, single dataset, single run, all-single-run over-cap peptidoforms, empty TSV): must produce finite JSON metrics (no `NaN`/`Infinity` or zero-division errors) and pre-fold single-run over-cap peptidoforms into baselines before optimization (pinned in Tasks 2 & 3).
- **Retry determinism, uncapped ProForma emission (`k = 0`), and missing-column fast failure**: `--retry_failed` must extract the exact same PSMs and USIs as the initial run; `--max_psms_per_peptidoform 0` must skip `FILTER_PSMS` (no coverage reports published) while still emitting ProForma 2.0 in `.mzpeak`; `--annotation_column ''` with default cap `1` must fail fast with actionable guidance (pinned in Tasks 4 & 6).

---

## File Structure

| File | Action | Responsibility |
|------|--------|----------------|
| `src/massivekb_extractor/proforma.py` | Create | MassIVE-KB → ProForma 2.0 converter, curated UNIMOD table, charge parser |
| `src/massivekb_extractor/filtering.py` | Create | CSR submodular solver (`k=1` fast path + `k>=2` tree-greedy + BCA), streaming TSV filter, source coverage statistics & report formatter |
| `src/massivekb_extractor/grouping.py` | Modify | Optional memoized `convert_proforma` during Pass 2 batch writing |
| `src/massivekb_extractor/summary.py` | Modify | Optional `filter_stats_path` appending source coverage section to `processing_summary.txt` |
| `src/massivekb_extractor/cli.py` | Modify | `massivekb-filter-psms` CLI, `--convert-proforma` on `group-tsv`, `--filter-stats` on `summarize-run` |
| `src/massivekb_extractor/__init__.py` | Modify | Export new public filtering & ProForma APIs in `__all__` |
| `pyproject.toml` | Modify | Register `massivekb-filter-psms` console script |
| `modules/local/filter_psms/main.nf` | Create | Nextflow `FILTER_PSMS` process (`process_medium`) + stub |
| `modules/local/group_tsv/main.nf` | Modify | Always pass `--convert-proforma` |
| `modules/local/summarize_runs/main.nf` | Modify | Accept optional `path filter_stats` and pass `--filter-stats` |
| `workflows/massivekb_extract.nf` | Modify | Validate/wire `--max_psms_per_peptidoform`, `--filter_seed`, `--filter_passes`, conditional `FILTER_PSMS`, emit coverage channels |
| `main.nf`, `nextflow.config`, `nextflow_schema.json`, `conf/modules.config`, `README.md` | Modify | Parameters, help, completion log, `FILTER_PSMS` `publishDir`, docs |
| `tests/test_proforma.py` | Create | Unit & `pyteomics` validation tests for ProForma 2.0 conversion |
| `tests/test_filtering.py` | Create | Exact convex min-cost flow reference oracle, solver invariants, streaming I/O & coverage stats tests |
| `tests/test_grouping.py`, `tests/test_summary.py`, `tests/test_cli_end_to_end.py`, `tests/test_nextflow.py` | Modify | Integration coverage across grouping, summary, CLI, and Nextflow |

---

### Task 1: ProForma 2.0 Converter & Charge Parser (`proforma.py`)

**Files:**
- Create: `src/massivekb_extractor/proforma.py`
- Test: `tests/test_proforma.py`

**Interfaces:**
- Consumes: `pyteomics.proforma` (used only in tests for verification; runtime module uses stdlib only for zero startup overhead).
- Produces:
  - `UNIMOD_MASS_TOLERANCE: float = 0.0015`
  - `UNIMOD_MODIFICATIONS: Mapping[str, tuple[tuple[float, str], ...]]` (keys `"N-term"` plus single-letter amino acids from Spec Section 5.1)
  - `resolve_unimod_name(site: str, mass_delta: float, tolerance: float = UNIMOD_MASS_TOLERANCE) -> str | None`
  - `to_proforma(sequence: str) -> str`
  - `parse_charge_value(value: object) -> int | None` (handles `"2"`, `"2+"`, `"2.0"` → `2`, `"-2"`, `"2-"` → `-2`, empty/non-finite/non-integer → `None`)

- [ ] **Step 1: Write failing tests in `tests/test_proforma.py`**

```python
import pytest
from pyteomics import proforma as pyteo_proforma

from massivekb_extractor.proforma import (
    UNIMOD_MODIFICATIONS,
    parse_charge_value,
    resolve_unimod_name,
    to_proforma,
)


def test_unimod_table_matches_pyteomics_resolver() -> None:
    resolver = pyteo_proforma.UnimodResolver()
    for site, entries in UNIMOD_MODIFICATIONS.items():
        for mass_val, name in entries:
            resolved = resolver.resolve(name=name)
            assert resolved["name"] == name
            assert abs(float(resolved["mass"]) - mass_val) < 1e-4, (
                f"{site}:{name}"
            )


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("", ""),
        ("PEPTIDE", "PEPTIDE"),
        ("  PEPTIDE  ", "PEPTIDE"),
        ("C+57.021M+15.995K", "C[Carbamidomethyl]M[Oxidation]K"),
        ("+42.011PEPTIDE", "[Acetyl]-PEPTIDE"),
        ("+43.006PEPTIDE", "[Carbamyl]-PEPTIDE"),
        ("-17.027QPEPTIDE", "[Ammonia-loss]-QPEPTIDE"),
        (
            "+43.006-17.027QPEPTIDE",
            "[Carbamyl][Ammonia-loss]-QPEPTIDE",
        ),
        (
            "-17.027C+57.021PEPTIDE",
            "[Ammonia-loss]-C[Carbamidomethyl]PEPTIDE",
        ),
        ("Q-17.027PEPTIDE", "Q[Gln->pyro-Glu]PEPTIDE"),
        ("E-18.011PEPTIDE", "E[Glu->pyro-Glu]PEPTIDE"),
        ("N+0.984Q+0.984S+79.966T+79.966Y+79.966",
         "N[Deamidated]Q[Deamidated]S[Phospho]T[Phospho]Y[Phospho]"),
        ("K+304.207PEPTIDE", "K[TMTpro]PEPTIDE"),
        ("K+304.205PEPTIDE", "K[iTRAQ8plex]PEPTIDE"),
        ("K+304.206PEPTIDE", "K[+304.206]PEPTIDE"),
        ("M(15.995)K(+42.011)", "M[Oxidation]K[Acetyl]"),
        ("M[+15.995]K[+42.047]", "M[Oxidation]K[Trimethyl]"),
        ("[+42.011]-PEPTIDE", "[Acetyl]-PEPTIDE"),
        ("M+15.995+15.995K", "M[Oxidation][Oxidation]K"),
        ("+99.123PEPTIDEX+123.456K", "[+99.123]-PEPTIDEX[+123.456]K"),
        ("M[Oxidation]C[UNIMOD:4]K", "M[Oxidation]C[UNIMOD:4]K"),
        ("[Acetyl]-PEPTIDE-[Amidated]", "[Acetyl]-PEPTIDE-[Amidated]"),
        ("PEPTIDE-[+14.016]", "PEPTIDE-[+14.016]"),
    ],
)
def test_to_proforma_conversions_and_pyteomics_parse(
    raw: str, expected: str
) -> None:
    out = to_proforma(raw)
    assert out == expected
    assert to_proforma(out) == out  # idempotent
    if out:
        seq, _ = pyteo_proforma.parse(out)
        assert len(seq) > 0


def test_parse_charge_value_preserves_sign_and_handles_edge_cases() -> None:
    assert parse_charge_value("2") == 2
    assert parse_charge_value("2+") == 2
    assert parse_charge_value("3.0") == 3
    assert parse_charge_value("-2") == -2
    assert parse_charge_value("2-") == -2
    assert parse_charge_value("") is None
    assert parse_charge_value("NA") is None
    assert parse_charge_value("2.5") is None
    assert parse_charge_value("nan") is None
    assert parse_charge_value(None) is None
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `uv run pytest tests/test_proforma.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'massivekb_extractor.proforma'`.

- [ ] **Step 3: Implement `src/massivekb_extractor/proforma.py`**

Implement `UNIMOD_MODIFICATIONS` (exact table from Spec Section 5.1), `resolve_unimod_name`, `to_proforma`, and `parse_charge_value`:
- Fast-path in `to_proforma`: strip whitespace; if empty or (`seq.isalpha() and seq.isupper()`), return immediately.
- Parse in one linear regex/scanner pass:
  1. Leading N-terminal modification tokens before the first amino acid letter: repeated `[...]`, `(...)`, or unbracketed `[+-]\d+(?:\.\d+)?`, followed by an optional `-` separator. Emit each N-term tag as `[UNIMOD_or_signed_delta]` and join with trailing `-` before the sequence.
  2. Sequence body: each amino acid `[A-Za-z]` (uppercased) followed by zero or more modification tokens (`[...]`, `(...)`, or `[+-]\d+(?:\.\d+)?`). Non-numeric `[...]` tags pass through verbatim; numeric tokens (whether bare, `(...)`, or `[...]`) resolve via `resolve_unimod_name(aa, float(token))`, falling back to signed `[+num]` / `[-num]` (preserving original digits, prepending `+` when unsigned).
  3. Optional trailing C-terminal `-[...]` or `-(...)` or `-[+-]\d+(?:\.\d+)?` token: keep non-numeric `[...]` verbatim; format numeric deltas as `-[+num]` / `-[-num]`.
- In `resolve_unimod_name(site, mass_delta, tolerance=0.0015)`: find all `(ref_mass, name)` in `UNIMOD_MODIFICATIONS.get(site, ())` with `abs(mass_delta - ref_mass) <= tolerance`; if 1 match return `name`; if `>= 2` matches return nearest iff `(second_dist - best_dist) >= 0.0005` else `None`.
- In `parse_charge_value(value)`: strip whitespace; detect trailing `-` (e.g. `"2-"`) or leading `-` to preserve negative sign, strip `+`, parse via `float` checking `math.isfinite(num) and num.is_integer()`, and return `int(num)` (rejecting `0`? Wait: keep `int(num)` for any valid integer charge, returning `None` on empty/non-numeric/non-integer/non-finite).

- [ ] **Step 4: Run tests, lint, and type-check**

Run: `uv run pytest tests/test_proforma.py -v && uv run ruff check src/massivekb_extractor/proforma.py tests/test_proforma.py && uv run ty check src/massivekb_extractor/proforma.py tests/test_proforma.py`
Expected: PASS with 0 errors.

- [ ] **Step 5: Commit**

```bash
git add -- src/massivekb_extractor/proforma.py tests/test_proforma.py
git commit -m "feat: add ProForma 2.0 converter with UNIMOD names and delta fallback" -- src/massivekb_extractor/proforma.py tests/test_proforma.py
```

---

### Task 2: Coupled Submodular Diversity Optimizer Core (`filtering.py`)

**Files:**
- Create: `src/massivekb_extractor/filtering.py`
- Create: `tests/test_filtering.py`

**Interfaces:**
- Consumes: `numpy`, stdlib (`dataclasses`, `heapq`, `math`, `random`).
- Produces:
  - `@dataclass(frozen=True) class DiversityWeights`: `w_dataset: float = 2.0`, `w_run: float = 1.0`, `u_dataset: float = 2.0`, `u_run: float = 1.0` (validates all finite and `>= 0.0`, at least one `> 0.0`).
  - `@dataclass(frozen=True) class SolverResult`:
    - `edge_quotas: np.ndarray` (`int32[E]`, `0 <= q <= min(edge_counts, max_psms)`, row sums `== max_psms`)
    - `run_counts: np.ndarray` (`int64[R]`, final total counts including baselines)
    - `ds_counts: np.ndarray` (`int64[D]`, final total counts including baselines)
    - `passes_completed: int`
    - `converged: bool`
    - `objective_after_init: float`
    - `objective_final: float`
  - `compute_objective(ds_counts: np.ndarray, run_counts: np.ndarray, indptr: np.ndarray, edge_ds_ids: np.ndarray, edge_quotas: np.ndarray, weights: DiversityWeights) -> float`
  - `solve_diverse_quotas(indptr: np.ndarray, edge_run_ids: np.ndarray, edge_counts: np.ndarray, run_to_ds: np.ndarray, base_run_counts: np.ndarray, base_ds_counts: np.ndarray, *, max_psms: int, seed: int = 42, max_passes: int = 3, weights: DiversityWeights | None = None) -> SolverResult`

- [ ] **Step 1: Write failing tests in `tests/test_filtering.py` (including exact convex min-cost flow reference oracle)**

Include tests for:
1. `test_solver_matches_exact_convex_min_cost_flow_oracle`:
   - Write a self-contained pure-Python exact successive-shortest-augmenting-path (Bellman-Ford/SPFA) min-cost flow solver over `source -> p -> (p, d) -> r -> d -> sink` with unit-capacity piecewise-linear convex edge costs `-w * math.log1p(1.0 / (c + 1))`.
   - Test across 10 randomized topologies (skewed mega-datasets + singleton rare datasets + overlapping runs + non-zero `base_run_counts` / `base_ds_counts`) for `max_psms in (1, 2, 3, 5)`.
   - Assert exact feasibility (`sum_r q_{p,r} == k`, `0 <= q_{p,r} <= edge_counts`), `result.objective_final >= result.objective_after_init - 1e-12`, and `result.objective_final >= 0.99 * exact_flow_objective` (and verify improvement over naive random baseline).
2. `test_solver_k1_fast_path_matches_general_tree_greedy`:
   - Verify the `k == 1` fast path produces the exact same quotas and objective as the general solver on identical inputs (including `deg > 128` wide peptidoform exercising the vectorized NumPy branch).
3. `test_solver_prefolds_single_run_peptidoforms_into_baseline`:
   - Build an instance where 20 single-run over-cap peptidoforms all sit in Dataset A (`deg == 1`) and 1 multi-dataset peptidoform spans Datasets A and B (`k = 1`). Verify the single-run peptidoforms receive quota `k`, fold into Dataset A's baseline before active optimization, and steer the active peptidoform to Dataset B.
4. `test_solver_determinism_seed_sensitivity_and_monotone_convergence`:
   - Same seed gives bit-for-bit identical `edge_quotas`; different seeds break exact ties across runs without alphabetical bias (`MSV000080001` does not win 100% of ties across seeds); `passes_completed <= max_passes`; empty over-cap graph (`M == 0`) returns zero-length `edge_quotas` with unchanged baselines.
5. `test_solver_prioritizes_dataset_coverage_over_run_coverage`:
   - With `k = 2`, Dataset A (2 runs) and Dataset B (1 run), verify picks split 1 from A and 1 from B rather than 2 from A.

- [ ] **Step 2: Run tests to verify they fail**

Run: `uv run pytest tests/test_filtering.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'massivekb_extractor.filtering'`.

- [ ] **Step 3: Implement `DiversityWeights`, `SolverResult`, `compute_objective`, and `solve_diverse_quotas` in `src/massivekb_extractor/filtering.py`**

Key algorithmic requirements (from Spec Section 5.4):
- Validate `max_psms >= 1`, `max_passes >= 1`, and CSR array shapes.
- Precompute `edge_ds_ids = run_to_ds[edge_run_ids]` and vectorized `uint64` SplitMix64 `edge_ties` from `(seed, edge_pep_ids, edge_run_ids)`.
- Pre-fold `deg == 1` peptidoforms: set `edge_quotas[indptr[p]] = max_psms` (asserting `edge_counts >= max_psms`), increment `c_r` and `c_d`, keep `active_peps = np.flatnonzero(deg > 1)`.
- Maintain `c_d`, `c_r` and O(1)-updated cached marginal gain arrays `gain_d[d] = w_D * log1p(1 / (c_d[d] + 1))` and `gain_r[r] = w_R * log1p(1 / (c_r[r] + 1))`.
- Pass 1 order: sort `active_peps` ascending by `(num_distinct_ds, deg, total_psms, pep_id)`.
- Dedicated `k == 1` solver: for `deg <= 128` tight Python scalar scan over `gain_d[d] + gain_r[r]` with `(score, tie)` comparison (`tol = 1e-12`); for `deg > 128` vectorized NumPy `scores = gain_d_arr[ds_slice] + gain_r_arr[run_slice]` resolving near-ties within `1e-12` by `edge_ties`.
- General `k >= 2` solver: local lazy max-heap over `p`'s edges (`start..end`), tracking local `c_pd`, `c_pr`, `cap = min(edge_counts[e], max_psms)`, and precomputed `local_dlog[0..max_psms]`; temporarily incrementing global `c_d`, `c_r` (and cached gains) as each of the `k` picks is placed.
- Block coordinate ascent (`passes 2..max_passes`): for each `p` in `active_peps`, subtract `p`'s current allocation from `c_d`/`c_r` (updating cached gains), evaluate `old_delta = F(S) - F(S \ S_p)` over `p`'s touched runs/datasets, re-solve `p` for `new_alloc`/`new_delta`, accept strictly iff `new_delta > old_delta + 1e-12` (otherwise restore old allocation), add kept allocation back, and break early when `changed == 0` (`converged = True`).

- [ ] **Step 4: Run tests, lint, and type-check**

Run: `uv run pytest tests/test_filtering.py -v && uv run ruff check src/massivekb_extractor/filtering.py tests/test_filtering.py && uv run ty check src/massivekb_extractor/filtering.py tests/test_filtering.py`
Expected: PASS (including `>= 99%` match against exact convex min-cost flow oracle on all randomized topologies).

- [ ] **Step 5: Commit**

```bash
git add -- src/massivekb_extractor/filtering.py tests/test_filtering.py
git commit -m "feat: add coupled submodular PSM diversity optimizer with exact flow oracle tests" -- src/massivekb_extractor/filtering.py tests/test_filtering.py
```

---

### Task 3: Streaming TSV Filter & Source Coverage Statistics (`filtering.py`)

**Files:**
- Modify: `src/massivekb_extractor/filtering.py`
- Modify: `tests/test_filtering.py`

**Interfaces:**
- Consumes:
  - `to_proforma`, `parse_charge_value` from `massivekb_extractor.proforma`
  - `extract_dataset_id`, `normalize_remote_path` from `massivekb_extractor.ftp`
  - `DiversityWeights`, `solve_diverse_quotas` from Task 2
- Produces:
  - `@dataclass(frozen=True) class SourceDistributionStats`: `total_sources: int`, `covered_sources: int`, `coverage_pct: float`, `min_psms: int`, `median_psms: float`, `mean_psms: float`, `p95_psms: float`, `max_psms: int`, `top1_share_pct: float`, `top5_share_pct: float`, `top10_share_pct: float`, `gini_coefficient: float`, `effective_count: float`, `normalized_entropy: float`
  - `@dataclass(frozen=True) class PerPeptidoformDiversityStats`: `capped_peptidoforms: int`, `mean_datasets: float`, `median_datasets: float`, `mean_max_possible_datasets: float`, `dataset_saturation_pct: float`, `full_dataset_diversity_pct: float`, `mean_runs: float`, `median_runs: float`, `mean_max_possible_runs: float`, `run_saturation_pct: float`, `full_run_diversity_pct: float`
  - `@dataclass(frozen=True) class DatasetShiftEntry`: `dataset_id: str`, `psms_before: int`, `share_before_pct: float`, `psms_after: int`, `share_after_pct: float`, `runs_before: int`, `runs_after: int`
  - `@dataclass(frozen=True) class FilterCoverageReport`: all Section 5.5 fields + `.to_dict() -> dict[str, Any]`
  - `format_coverage_report(report: FilterCoverageReport) -> str`
  - `filter_psms_tsv(tsv_file_path: str | Path, output_tsv_path: str | Path, *, max_psms_per_peptidoform: int = 1, group_column: str = "filename", annotation_column: str = "annotation", charge_column: str = "charge", seed: int = 42, max_passes: int = 3, normalize_paths: bool = True, apply_massive_quirks: bool = True, weights: DiversityWeights | None = None, report_path: str | Path | None = None, stats_json_path: str | Path | None = None) -> FilterCoverageReport`

- [ ] **Step 1: Append failing streaming I/O, edge-case, and coverage-report tests to `tests/test_filtering.py`**

Add tests covering:
1. `test_filter_psms_tsv_caps_converts_proforma_and_reports_coverage`:
   - Skewed multi-dataset TSV where Dataset A (`MSV000080001`, 3 runs) dominates 20 PSMs of `C+57.021M+15.995K` (z=2), while Datasets B (`MSV000080002`) and C (`MSV000080003`) each have 1–2 PSMs, plus a distinct charge state `z=3` of the same sequence, plus a mandatory (`<= k`) peptidoform.
   - Run with `max_psms_per_peptidoform=2`, writing `report_path` and `stats_json_path`.
   - Assert:
     - Output TSV preserves header and all extra columns verbatim, while `annotation` is converted to `C[Carbamidomethyl]M[Oxidation]K` (ProForma 2.0, charge separate).
     - `C[Carbamidomethyl]M[Oxidation]K` at `z=2` has exactly 2 rows from 2 distinct datasets (favoring underrepresented B/C over mega-dataset A); `z=3` is capped independently.
     - `report.datasets_after.gini_coefficient < report.datasets_before.gini_coefficient`, `report.datasets_after.effective_count > report.datasets_before.effective_count`, `report.per_peptidoform_diversity.dataset_saturation_pct == 100.0`.
     - `stats_json_path` is valid JSON with finite numbers (`allow_nan=False` round-trip); `report_path` contains formatted summary & top-datasets shift table.
2. `test_filter_psms_tsv_pyarrow_and_csv_fallback_produce_identical_output`:
   - Include a wide field (`> 150 KB` protein list), quoted tab/quote cell, and a ragged short row so PyArrow triggers fallback to `csv.reader`.
   - Also compare explicit PyArrow path vs forced `csv.reader` fallback on a clean TSV and assert byte-for-byte identical filtered TSV and identical JSON stats!
3. `test_filter_psms_tsv_handles_unkeyed_missing_charge_negative_charge_and_empty_filename`:
   - Rows with empty annotation are kept untouched (`report.unkeyed_psms == 2`) and counted in global baselines; rows with non-empty annotation and empty/`NA` charge are capped under `(proforma, None)`; `"-2"` and `"2-"` group together under `-2`; empty `filename` rows are skipped.
4. `test_filter_psms_tsv_degenerate_inputs_and_fast_paths`:
   - Empty TSV (header only): returns zero counts, `0.0` percentages/entropy/Gini, valid JSON (no `NaN`/`ZeroDivisionError`).
   - `M == 0` fast path (all peptidoforms already `<= k`): keeps all rows, still converts annotations to ProForma 2.0, `psms_before == psms_after`, `coverage_pct == 100.0`.
   - Single-dataset / single-run TSV: `normalized_entropy == 1.0`, `gini_coefficient == 0.0`.
   - Missing required columns (`annotation_column` or `charge_column` absent or empty string) raises `ValueError`.
5. `test_filter_psms_tsv_k1_exact_deterministic_sampling`:
   - Verify `k = 1` with multiple PSMs inside the winning run selects exactly 1 row deterministically for a fixed seed, and varies the selected scan across different seeds.

- [ ] **Step 2: Run tests to verify they fail**

Run: `uv run pytest tests/test_filtering.py -v`
Expected: FAIL with `ImportError: cannot import name 'filter_psms_tsv'`.

- [ ] **Step 3: Implement streaming PyArrow/CSV scanning, Pass 2 emission, and coverage statistics in `src/massivekb_extractor/filtering.py`**

Key implementation details (from Spec Sections 5.4 & 5.5):
- Validate `max_psms_per_peptidoform >= 1`, `max_passes >= 1`, non-empty `group_column`/`annotation_column`/`charge_column`, and header presence (raise `ValueError` otherwise).
- Header inspection + wide-field limit (`_ensure_csv_field_size_limit()`).
- Dual-backend column batch iterator `_iter_column_batches(src_path, cols, *, force_csv=False)`:
  - Primary: `pyarrow.csv.open_csv` with `ReadOptions(block_size=16 * 1024 * 1024)`, `ParseOptions(delimiter="\t")`, `ConvertOptions(include_columns=cols, column_types={c: pa.large_string() for c in cols}, strings_can_be_null=False)` yielding Arrow string arrays (using `pc.dictionary_encode` per batch so `normalize_remote_path`, `to_proforma`, and `parse_charge_value` execute only on batch-unique strings, memoized across batches).
  - Fallback on `pa.ArrowInvalid` / `pa.ArrowCapacityError` (or empty/ragged file): chunked `csv.reader(..., delimiter="\t")` yielding equivalent lists.
- Pass 1a: discover unique runs, datasets, `pep_totals`, and `unkeyed_psms`; assign deterministic sorted `run_id` (`0..R-1`), `ds_id` (`0..D-1`), and `over_cap_id` (`0..M-1` for `n_p > k`).
- Pass 1b (skipped if `M == 0`): vectorized `np.bincount` for `orig_run_counts` and `base_run_counts`; packed `uint64` `(overcap_id << 32) | run_id` batch `np.unique(..., return_counts=True)` with periodic compaction (`argsort` + `np.add.reduceat` at 4M buffered entries) into sorted CSR arrays.
- Pass 1c: invoke `solve_diverse_quotas(...)`.
- Pass 2: stream `src_path` via `csv.reader`/`csv.writer` (`buffering=8 * 1024 * 1024`), rewriting only `row[ann_idx] = proforma_cache[raw_ann]`.
  - For `k == 1`: pre-draw one `rng.randrange(count)` countdown target per partial edge before streaming (zero RNG calls inside Pass 2!).
  - For `k >= 2`: Knuth/Vitter online Algorithm S with `random.Random(seed)` on `partial_edges` (`0 < quota < count`); `full_edges` (`quota == count`) emit unconditionally.
- Coverage statistics helper: compute exact Gini ($\frac{\sum_{i=1}^n (2i - n - 1) a_i}{n \sum a_i}$ on ascending active counts; `0.0` if `n <= 1`), Shannon entropy $H = -\sum p_i \ln p_i$, effective count $\exp(H)$, normalized entropy ($H / \ln n$, `1.0` if `n == 1`, `0.0` if `n == 0`), active-source percentiles, per-peptidoform diversity saturation over capped peptidoforms (`M` peptidoforms), and top-10 datasets sorted by `psms_before` descending. Write JSON with `allow_nan=False`.

- [ ] **Step 4: Run tests, lint, and type-check**

Run: `uv run pytest tests/test_filtering.py -v && uv run ruff check src/massivekb_extractor/filtering.py tests/test_filtering.py && uv run ty check src/massivekb_extractor/filtering.py tests/test_filtering.py`
Expected: PASS with 0 errors.

- [ ] **Step 5: Commit**

```bash
git add -- src/massivekb_extractor/filtering.py tests/test_filtering.py
git commit -m "feat: add streaming PyArrow/CSV PSM filter and source coverage reporting" -- src/massivekb_extractor/filtering.py tests/test_filtering.py
```

---

### Task 4: Grouping ProForma Support, Summary Coverage Section, CLI Entrypoints, & Exports

**Files:**
- Modify: `src/massivekb_extractor/grouping.py`
- Modify: `src/massivekb_extractor/summary.py`
- Modify: `src/massivekb_extractor/cli.py`
- Modify: `src/massivekb_extractor/__init__.py`
- Modify: `pyproject.toml`
- Test: `tests/test_grouping.py`, `tests/test_summary.py`, `tests/test_cli_end_to_end.py`, `tests/test_release_hygiene.py`

**Interfaces:**
- Consumes:
  - `to_proforma` from `massivekb_extractor.proforma`
  - `DiversityWeights`, `FilterCoverageReport`, `filter_psms_tsv`, `format_coverage_report` from `massivekb_extractor.filtering`
- Produces:
  - `group_tsv(..., convert_proforma: bool = False)` (memoized conversion of `annotation_column` in Pass 2 when `True` and column present)
  - `generate_summary_and_failures(..., filter_stats_path: str | Path | None = None)` (appends `=== SOURCE COVERAGE (FILTERING) ===` block to `processing_summary.txt` when file provided)
  - Console script `massivekb-filter-psms = "massivekb_extractor.cli:filter_psms_main"` with flags: `tsv_file`, `--output` (required), `--max-psms-per-peptidoform` (default `1`), `--seed` (default `42`), `--passes` (default `3`), `--group-column`, `--annotation-column`, `--charge-column`, `--normalize-paths` / `--no-normalize-paths` (default `True`), `--no-massive-path-rewrites`, `--dataset-weight`, `--run-weight`, `--local-dataset-weight`, `--local-run-weight`, `--report-output`, `--stats-output`
  - `--convert-proforma` flag on `massivekb-group-tsv`
  - `--filter-stats` option on `massivekb-summarize-run`
  - Updated `massivekb_extractor.__all__` exporting `DiversityWeights`, `FilterCoverageReport`, `SourceDistributionStats`, `filter_psms_tsv`, `format_coverage_report`, `to_proforma`

- [ ] **Step 1: Write failing tests in `tests/test_grouping.py`, `tests/test_summary.py`, and `tests/test_cli_end_to_end.py`**

Add:
- `tests/test_grouping.py::test_group_tsv_converts_annotations_to_proforma_when_enabled`: verify `C+57.021M+15.995K` and `+42.011PEPTIDE` are emitted as `C[Carbamidomethyl]M[Oxidation]K` and `[Acetyl]-PEPTIDE` in both projected and non-projected modes when `convert_proforma=True`, and left untouched when `convert_proforma=False` (default).
- `tests/test_summary.py::test_summary_appends_source_coverage_section_when_filter_stats_provided`: pass a valid `source_coverage_stats.json` via `filter_stats_path` and assert `processing_summary.txt` contains `=== SOURCE COVERAGE (FILTERING) ===`, `PSMs retained:`, `Dataset coverage:`, `Run coverage:`, and `Effective datasets:`. Also verify existing tests without `filter_stats_path` do NOT contain that section.
- `tests/test_cli_end_to_end.py::test_filter_psms_cli_end_to_end_and_group_convert_proforma`: run `massivekb-filter-psms` on a multi-dataset TSV with modified MassIVE-KB sequences, verify filtered TSV, `source_coverage_report.txt`, `source_coverage_stats.json`, and downstream `massivekb-group-tsv --convert-proforma` + `massivekb-summarize-run --filter-stats`.

- [ ] **Step 2: Run targeted tests to verify they fail**

Run: `uv run pytest tests/test_grouping.py tests/test_summary.py tests/test_cli_end_to_end.py -k "proforma or filter_stats or filter_psms" -v`
Expected: FAIL (new parameters/CLI not yet implemented).

- [ ] **Step 3: Implement updates in `grouping.py`, `summary.py`, `cli.py`, `__init__.py`, and `pyproject.toml`, then sync console scripts**

- `grouping.py`: add `convert_proforma: bool = False` keyword parameter; in Pass 2 when `convert_proforma` and `annotation_column` is in `out_header`, memoize `raw -> to_proforma(raw)` in a local dict and rewrite `out_row[ann_out_pos]`.
- `summary.py`: add `filter_stats_path: str | Path | None = None`; if provided and file exists, parse JSON and append a concise `=== SOURCE COVERAGE (FILTERING) ===` block with `Max PSMs per peptidoform`, `PSMs retained`, `Unique peptidoform ions`, `Dataset coverage`, `Run coverage`, and `Effective datasets`.
- `cli.py`: implement `_build_filter_psms_parser()` + `filter_psms_main()`, add `--convert-proforma` to `_build_group_tsv_parser()`, and add `--filter-stats` to `_build_summarize_run_parser()`.
- `pyproject.toml`: add `massivekb-filter-psms = "massivekb_extractor.cli:filter_psms_main"` under `[project.scripts]`.
- `__init__.py`: export new public symbols in sorted `__all__`.
- Run `uv sync --all-groups` so the new `massivekb-filter-psms` console script is installed in `.venv/bin/`.

- [ ] **Step 4: Run tests, lint, and type-check**

Run: `uv sync --all-groups && uv run pytest tests/test_grouping.py tests/test_summary.py tests/test_cli_end_to_end.py tests/test_release_hygiene.py -v && uv run ruff check src/ tests/ && uv run ty check src/ tests/`
Expected: PASS with 0 errors.

- [ ] **Step 5: Commit**

```bash
git add -- src/massivekb_extractor/grouping.py src/massivekb_extractor/summary.py src/massivekb_extractor/cli.py src/massivekb_extractor/__init__.py pyproject.toml tests/test_grouping.py tests/test_summary.py tests/test_cli_end_to_end.py
git commit -m "feat: add massivekb-filter-psms CLI, ProForma grouping flag, and coverage summary block" -- src/massivekb_extractor/grouping.py src/massivekb_extractor/summary.py src/massivekb_extractor/cli.py src/massivekb_extractor/__init__.py pyproject.toml tests/test_grouping.py tests/test_summary.py tests/test_cli_end_to_end.py
```

---

### Task 5: Nextflow Module (`FILTER_PSMS`), Workflow Wiring, Schema, & Docs

**Files:**
- Create: `modules/local/filter_psms/main.nf`
- Modify: `modules/local/group_tsv/main.nf`
- Modify: `modules/local/summarize_runs/main.nf`
- Modify: `workflows/massivekb_extract.nf`
- Modify: `main.nf`
- Modify: `nextflow.config`
- Modify: `nextflow_schema.json`
- Modify: `conf/modules.config`
- Modify: `README.md`

**Interfaces:**
- Consumes:
  - `massivekb-filter-psms` CLI (Task 4)
  - `massivekb-group-tsv --convert-proforma` (Task 4)
  - `massivekb-summarize-run --filter-stats` (Task 4)
- Produces:
  - Nextflow parameters:
    - `params.max_psms_per_peptidoform = 1` (`0` or `null` disables capping)
    - `params.filter_seed = 42`
    - `params.filter_passes = 3`
  - Nextflow process `FILTER_PSMS` (`label 'process_medium'`) emitting `filtered_tsv`, `coverage_report` (`source_coverage_report.txt`), `coverage_stats` (`source_coverage_stats.json`)
  - Published `source_coverage_report.txt` and `source_coverage_stats.json` in `outdir` whenever `FILTER_PSMS` runs
  - Workflow emit channels `coverage_report` and `coverage_stats` (empty channel when capping disabled)

- [ ] **Step 1: Create `modules/local/filter_psms/main.nf`**

Implement `process FILTER_PSMS` (`tag "filter_psms"`, `label 'process_medium'`):
- Inputs: `path psms_tsv`, `val group_column`, `val annotation_column`, `val charge_column`, `val max_psms_per_peptidoform`, `val filter_seed`, `val filter_passes`, `val massive_path_rewrites`.
- Outputs: `path "filtered_psms.tsv", emit: filtered_tsv`, `path "source_coverage_report.txt", emit: coverage_report`, `path "source_coverage_stats.json", emit: coverage_stats`.
- Script: invoke `massivekb-filter-psms` with shell-quoted inputs (`--output filtered_psms.tsv`, `--report-output source_coverage_report.txt`, `--stats-output source_coverage_stats.json`, `--normalize-paths`, `--no-massive-path-rewrites` when false).
- Stub: create minimal valid `filtered_psms.tsv`, `source_coverage_report.txt`, and `source_coverage_stats.json`.

- [ ] **Step 2: Update `modules/local/group_tsv/main.nf`, `modules/local/summarize_runs/main.nf`, and `conf/modules.config`**

- `modules/local/group_tsv/main.nf`: add `--convert-proforma` to `massivekb-group-tsv` invocation.
- `modules/local/summarize_runs/main.nf`: add `path filter_stats` input (`[]` when filtering disabled); pass `--filter-stats '${q_fstats}'` when truthy.
- `conf/modules.config`: add `withName: '(.*:)?FILTER_PSMS'` publishing `source_coverage_report.txt` and `source_coverage_stats.json` (`pattern: 'source_coverage_*'`) to `{ params.outdir ?: "results_${params.task_id ?: 'local'}" }` with `mode: params.publish_dir_mode`.

- [ ] **Step 3: Update `nextflow.config`, `nextflow_schema.json`, `main.nf`, `workflows/massivekb_extract.nf`, and `README.md`**

- `nextflow.config`: add `max_psms_per_peptidoform = 1`, `filter_seed = 42`, `filter_passes = 3`.
- `nextflow_schema.json`: add a `psm_filtering_options` section in `$defs` and `$ref` in `allOf` with matching defaults (`max_psms_per_peptidoform`: `["integer", "null"]`, `default: 1`, `minimum: 0`; `filter_seed`: `integer`, `default: 42`; `filter_passes`: `integer`, `default: 3`, `minimum: 1`).
- `workflows/massivekb_extract.nf`:
  - Validate `max_psms_per_peptidoform == null || (max_psms_per_peptidoform as int) >= 0` and `(filter_passes as int) >= 1`.
  - Compute `def filter_enabled = (params.max_psms_per_peptidoform != null && (params.max_psms_per_peptidoform as int) > 0)`.
  - If `filter_enabled && (!ann_col || !chg_col)`: `error "--max_psms_per_peptidoform requires both --annotation_column and --charge_column (or set --max_psms_per_peptidoform 0 to disable filtering)."`
  - Add `PSM filtering` line to startup banner.
  - When `filter_enabled`: run `FILTER_PSMS(...)`, feed `filtered.filtered_tsv` to `GROUP_TSV`, pass `filtered.coverage_stats` to `SUMMARIZE_RUNS`, and emit `coverage_report` / `coverage_stats`. Otherwise pass `metadata_ch` directly to `GROUP_TSV`, pass `[]` to `SUMMARIZE_RUNS`, and emit `channel.empty()`.
- `main.nf`: add `--max_psms_per_peptidoform`, `--filter_seed`, `--filter_passes` to `helpMessage()`; in `logCompletionSummary()`, surface `Dataset coverage` / `Run coverage` / `source_coverage_report.txt` lines when present in `processing_summary.txt` / `outdir`.
- `README.md`: update Mermaid pipeline diagram, Key Parameters table, Quick Start examples (default `k=1`, custom `--max_psms_per_peptidoform`, uncapped `0`), and note ProForma 2.0 normalization + `source_coverage_report.txt` / `source_coverage_stats.json` outputs.

- [ ] **Step 4: Verify Nextflow lint, schema JSON, and release hygiene parity**

Run: `uv run python -m json.tool nextflow_schema.json > /dev/null && nextflow lint main.nf nextflow.config conf/*.config workflows/*.nf modules/local/*/main.nf && uv run pytest tests/test_release_hygiene.py -v`
Expected: PASS with 0 errors.

- [ ] **Step 5: Commit**

```bash
git add -- modules/local/filter_psms/main.nf modules/local/group_tsv/main.nf modules/local/summarize_runs/main.nf workflows/massivekb_extract.nf main.nf nextflow.config nextflow_schema.json conf/modules.config README.md
git commit -m "feat: integrate optional FILTER_PSMS process, ProForma conversion, and coverage reports into Nextflow" -- modules/local/filter_psms/main.nf modules/local/group_tsv/main.nf modules/local/summarize_runs/main.nf workflows/massivekb_extract.nf main.nf nextflow.config nextflow_schema.json conf/modules.config README.md
```

---

### Task 6: End-to-End Nextflow Tests & Full Suite Verification

**Files:**
- Modify: `tests/test_nextflow.py`

**Interfaces:**
- Consumes: All Nextflow processes, parameters, and CLI entrypoints from Tasks 1–5.
- Produces: Complete end-to-end verification across default (`k = 1`), multi-PSM (`k = 2`), uncapped (`k = 0`), retry determinism, validation errors, and `-profile test,uv`.

- [ ] **Step 1: Update existing assertions and add new end-to-end Nextflow tests in `tests/test_nextflow.py`**

1. Update `test_nextflow_lint_passes`: `assert len(nf_files) == 11`.
2. Update `test_nextflow_stub_run_default_and_custom_outdir`:
   - Default stub run (`max_psms_per_peptidoform = 1`) publishes `["failed_processes.csv", "massivekb_stubdef.mzpeak", "processing_summary.txt", "source_coverage_report.txt", "source_coverage_stats.json"]`.
   - Also assert stub run with `--max_psms_per_peptidoform 0` publishes ONLY `["failed_processes.csv", "massivekb_stub0.mzpeak", "processing_summary.txt"]` (no `FILTER_PSMS` outputs).
3. Add `test_nextflow_diverse_filtering_proforma_and_uncapped_mode`:
   - Build a synthetic 2-dataset, 3-run mirror with skewed PSMs for `+42.011PEPTIDEC+57.021K` (`z=2`) across Dataset 1 (2 runs, 4 scans) and Dataset 2 (1 run, 1 scan) plus another charge state (`z=3`).
   - Run 1 (default `--max_psms_per_peptidoform 1`): verify `.mzpeak` `opt_annotation` contains `[Acetyl]-PEPTIDEC[Carbamidomethyl]K` (ProForma 2.0, no `/2`), exactly 1 PSM per `(peptidoform, charge)`, `source_coverage_report.txt` and `source_coverage_stats.json` published, and `=== SOURCE COVERAGE (FILTERING) ===` in `processing_summary.txt`.
   - Run 2 (`--max_psms_per_peptidoform 2`): verify 2 PSMs selected spanning both datasets (100% dataset coverage), and verify `--retry_failed` selects the exact same PSM set deterministically.
   - Run 3 (`--max_psms_per_peptidoform 0`): verify ALL PSMs are extracted, `source_coverage_report.txt` is NOT created, AND `.mzpeak` `opt_annotation` STILL contains ProForma 2.0 `[Acetyl]-PEPTIDEC[Carbamidomethyl]K`!
4. Add validation check in `test_nextflow_rejects_unsafe_task_id_and_preserves_single_run_error` (or new test): passing `--annotation_column ''` with default cap `1` exits non-zero with message mentioning `--max_psms_per_peptidoform 0`.

- [ ] **Step 2: Run full test, lint, type-check, and smoke-test verification**

Run:
```bash
uv run pytest -v
uv run ruff format --check src/ tests/
uv run ruff check src/ tests/
uv run ty check src/ tests/
uv run python -m json.tool nextflow_schema.json > /dev/null
nextflow lint main.nf nextflow.config conf/*.config workflows/*.nf modules/local/*/main.nf
nextflow run . -profile test,uv --outdir /tmp/nf_smoke_test
```
Expected: Every command exits `0`; all unit, oracle, CLI, and Nextflow tests pass; `/tmp/nf_smoke_test` contains `massivekb_test.mzpeak`, `processing_summary.txt`, `failed_processes.csv`, `source_coverage_report.txt`, and `source_coverage_stats.json` (clean up `/tmp/nf_smoke_test` afterwards).

- [ ] **Step 3: Commit**

```bash
git add -- tests/test_nextflow.py
git commit -m "test: add end-to-end Nextflow tests for diverse PSM filtering and ProForma 2.0" -- tests/test_nextflow.py
```
