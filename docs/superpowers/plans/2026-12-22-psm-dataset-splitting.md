# PSM Dataset Splitting Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Implement sequence-disjoint, similarity-aware train/validation/test splitting of extracted MassIVE-KB PSMs into separate conformant HUPO-PSI `.mzpeak` archives, with diagnostics reporting, standalone `massivekb-split-spectra` CLI, and Nextflow DSL2 pipeline integration.

**Architecture:** A new `splitting.py` module provides split-size parsing/validation, PTM-stripping + `I/J→L`, `N/B→D`, `Q/Z→E` canonicalization, pure-NumPy $k$-mer/spaced-seed indexing with exact vectorized 64-bit Myers Levenshtein (`len <= 64`) + Ukkonen banded DP (`len > 64`) + exact nested-substring (`min_len = 6`) graph construction, Strategy 6 clustering (Connected Components + size-bounded multi-level weighted Louvain on oversized components), unbiased seeded capacity-aware assignment with L1 polish, and report formatting. A streaming `partition_mzpeak_files` helper in `mzpeak_io.py` partitions one or more `.mzpeak` archives in bounded memory—preserving parent and flanking MS1 scans, contiguous re-indexing, pruned `source_files`, and SHA-512 checksums—invoked by both `massivekb-split-spectra` (`cli.py`) and an optional Nextflow `SPLIT_SPECTRA` process (`modules/local/split_spectra/main.nf`) that consumes `EXTRACT_RUN` batches directly when splitting is enabled.

**Tech Stack:** Python `>= 3.11`, `numpy`, `pyarrow`, `pyteomics`, Nextflow DSL2 (`>= 24.04`), `pytest`, `ruff`, `ty`.

**Spec:** [docs/superpowers/specs/2026-12-22-psm-dataset-splitting-design.md](../specs/2026-12-22-psm-dataset-splitting-design.md)

## Global Constraints

- Python `>= 3.11`; runtime dependencies strictly limited to existing `pyproject.toml` packages (`lxml`, `numpy`, `psims`, `pyarrow`, `pyteomics`, stdlib).
- Code lines `<= 79` chars; comments/docstrings `<= 72` chars; NumPy-style docstrings for public APIs; must pass `ruff format --check src/ tests/`, `ruff check src/ tests/`, `ty check src/ tests/`, `pytest -v`, `python -m json.tool nextflow_schema.json`, `nextflow lint`, and `tests/test_release_hygiene.py`.
- Nextflow parameter parity across `nextflow.config`, `nextflow_schema.json`, and `main.nf` (`helpMessage()`), including exact string representation parity (use `0.2`, not `0.20`, in `nextflow.config` to match JSON float `str(0.2)`).
- No flanking-residue stripping; strip all PTM notations (legacy MassIVE-KB signed deltas, legacy parenthesized mods, ProForma 2.0 brackets/global/labile tags while keeping ProForma 2.0 `(?...)` and `(...)[...]` range residues); normalize `I/J→L`, `N/B→D`, `Q/Z→E`; charge-invariant.
- Peak arrays (`spectra_peaks.parquet`, `spectra_data.parquet`) must stream in bounded `65,536`-row Arrow batches through `_RowGroupCoalescer` into sibling temporary files (never `/tmp`).
- Deterministic outputs given identical inputs (sorted by `(p.name, str(p))`) and parameters (`seed`, thresholds, targets).
- Unsplit Nextflow runs (default `split_dataset = false` and no split size params) must remain 100% unchanged in behavior and output files.

## Review Focus

- **ProForma 2.0 `(...)` ranges vs. legacy parenthesized PTMs and malformed/crosslinked/chimeric strings:** `A(BC)[Phospho]D` → `ABCD`, `(?DQ)NGTWEM[Oxidation]K` → `DQNGTWEMK`, `K[Dimethyl:2H(4)]` → `K`, `M(Oxidation)K` / `M(+15.995)K` / `K(GG)K` strip PTM cleanly, while `A[XLMOD:02001#XL1]K//B[#XL1]R`, `PEPTIDE/2+OTHER/3`, unbalanced brackets, and stray digits `M15.995K` raise `ValueError` (pinned in Task 1).
- **Peptide-length boundaries (`len < 4`, `len == 6`, `len == 64`, `len > 64`) and large repeat buckets (`AAAAAAA...`):** 64-bit Myers must not overflow at `len == 64`, `len > 64` must route cleanly to exact Ukkonen banded DP, ultra-short `len < 4` peptides must still find edit edges, `min_substring_length > 6` must use the rolling-hash path without overflow, and large buckets (`> 32`) must stay bounded in memory (pinned in Task 2).
- **Small datasets, small absolute holdouts, and atomic oversized peptides under default `max_cluster_fraction = 0.005`:** cluster caps must never collapse to `1`, small holdouts trigger the Louvain feasibility fallback if oversized clusters leave `< T_val + T_test` PSMs, and a single indivisible peptide exceeding `T_val` lands cleanly in `train` without splitting across splits (pinned in Task 3).
- **Shared flanking MS1s, mixed profile/centroid tables, unpublished `USI000000:<sf_id>` remapping, and empty batch archives:** splitting a run with both profile MS1 and centroid MS2 across multiple splits must copy needed parent/flanking MS1s into each split with contiguous `index`/`precursor_index`, pruned `source_files`, updated `USI000000:` refs, accurate signal footers, and clean skipping of 0-spectrum batch inputs (pinned in Task 4).
- **Nextflow upfront validation, 2-way splits (`val_size = 0` or `test_size = 0`), and `-stub-run` parity:** combining splitting with `--output_format mgf`, conflicting size flags, missing `--test_size` partner, or empty `--annotation_column` must fail before downloads; 2-way splits must emit only non-zero `.mzpeak` files without Nextflow output errors; unsplit runs must remain untouched (pinned in Tasks 4 & 6).

---

## File Structure

| File | Action | Responsibility |
|------|--------|----------------|
| `src/massivekb_extractor/splitting.py` | Create | `SplitConfig`, ratio/target parsing, `canonicalize_peptide_sequence`, Myers/Ukkonen Levenshtein, $k$-mer/spaced-seed + substring similarity graph, Strategy 6 CC + size-bounded Louvain clustering, unbiased assignment + L1 polish, `split_mzpeak_files`, report/stats formatting |
| `src/massivekb_extractor/mzpeak_io.py` | Modify | Lightweight metadata/precursor reader helpers and streaming multi-output `partition_mzpeak_files` (reusing schemas, `_RowGroupCoalescer`, remap helpers, `_pack_zip_archive`) |
| `src/massivekb_extractor/__init__.py` | Modify | Export primary public splitting APIs in `__all__` |
| `src/massivekb_extractor/cli.py` | Modify | `massivekb-split-spectra` parser & `split_spectra_main` entrypoint |
| `pyproject.toml` | Modify | Register `massivekb-split-spectra` console script |
| `modules/local/split_spectra/main.nf` | Create | Nextflow `SPLIT_SPECTRA` process (`process_medium`) + stub |
| `workflows/massivekb_extract.nf` | Modify | Split parameter validation, banner, conditional `SPLIT_SPECTRA` vs `MERGE_SPECTRA`, emit `split_report` / `split_stats` |
| `main.nf`, `nextflow.config`, `nextflow_schema.json`, `conf/modules.config`, `README.md` | Modify | Parameters, JSON schema, help, completion summary, `SPLIT_SPECTRA` `publishDir`, docs |
| `tests/test_splitting.py` | Create | Unit, oracle, invariant, and edge-case tests for Tasks 1–3 |
| `tests/test_mzpeak_split.py` | Create | Streaming `.mzpeak` partitioning, MS1 flanking, multi-input, and schema round-trip tests (Task 4) |
| `tests/test_cli_end_to_end.py` | Modify | Standalone `massivekb-split-spectra` CLI integration tests (Task 5) |
| `tests/test_nextflow.py` | Modify | Update lint file count (`11`) + end-to-end Nextflow splitting tests (Task 6) |

---

### Task 1: Split Config, Target Resolution & Peptide Canonicalization

**Files:**
- Create: `src/massivekb_extractor/splitting.py`
- Test: `tests/test_splitting.py`

**Interfaces:**
- Consumes: `pyteomics.proforma.parse` (tests only; runtime module uses stdlib + `numpy`).
- Produces in `src/massivekb_extractor/splitting.py`:
  - `SPLIT_NAMES: tuple[str, str, str] = ("train", "val", "test")`
  - `SplitConfig` (frozen dataclass):
    - `ratios: tuple[float, float, float] | None = (0.8, 0.1, 0.1)` (normalized fractions summing to `1.0`, or `None` in absolute mode)
    - `val_size: int | None = None`
    - `test_size: int | None = None`
    - `max_edit_distance: float = 0.20`
    - `link_substrings: bool = True`
    - `min_substring_length: int = 6`
    - `max_cluster_fraction: float = 0.005`
    - `seed: int = 42`
    - Property `mode -> Literal["ratios", "absolute"]`
    - Classmethod `from_args(*, split_ratios: str | None = None, val_size: int | None = None, test_size: int | None = None, max_edit_distance: float = 0.20, link_substrings: bool = True, min_substring_length: int = 6, max_cluster_fraction: float = 0.005, seed: int = 42) -> SplitConfig`
  - `SplitTargets` (frozen dataclass): `train: int`, `val: int`, `test: int`, property `as_tuple -> tuple[int, int, int]`, property `total -> int`, property `active_splits -> tuple[int, ...]`
  - `parse_split_ratios(raw: str) -> tuple[float, float, float]`
  - `resolve_split_targets(config: SplitConfig, total_psms: int) -> SplitTargets`
  - `canonicalize_peptide_sequence(annotation: str | None) -> str`

- [ ] **Step 1: Write failing tests in `tests/test_splitting.py`**

```python
import pytest
from pyteomics import proforma as pyteo_proforma

from massivekb_extractor.splitting import (
    SplitConfig,
    canonicalize_peptide_sequence,
    parse_split_ratios,
    resolve_split_targets,
)


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("80,10,10", (0.8, 0.1, 0.1)),
        ("80/10/10", (0.8, 0.1, 0.1)),
        ("80:10:10", (0.8, 0.1, 0.1)),
        ("0.8,0.1,0.1", (0.8, 0.1, 0.1)),
        ("90,10,0", (0.9, 0.1, 0.0)),
        ("90,0,10", (0.9, 0.0, 0.1)),
        ("0.85/0.15/0", (0.85, 0.15, 0.0)),
    ],
)
def test_parse_split_ratios_valid(
    raw: str, expected: tuple[float, float, float]
) -> None:
    got = parse_split_ratios(raw)
    assert got == pytest.approx(expected, abs=1e-9)


@pytest.mark.parametrize(
    "bad",
    [
        "",
        "80,20",
        "80,10,5",
        "0.8,0.1,0.2",
        "0,50,50",
        "100,0,0",
        "-10,60,50",
        "80,nan,20",
        "a,b,c",
    ],
)
def test_parse_split_ratios_invalid(bad: str) -> None:
    with pytest.raises(ValueError):
        parse_split_ratios(bad)


def test_split_config_validation_and_mutual_exclusivity() -> None:
    cfg = SplitConfig.from_args()
    assert cfg.mode == "ratios"
    assert cfg.ratios == pytest.approx((0.8, 0.1, 0.1))

    abs_cfg = SplitConfig.from_args(val_size=100, test_size=0)
    assert abs_cfg.mode == "absolute"
    assert abs_cfg.ratios is None

    with pytest.raises(ValueError, match="mutually exclusive"):
        SplitConfig.from_args(split_ratios="80,10,10", val_size=10, test_size=10)
    with pytest.raises(ValueError, match="both"):
        SplitConfig.from_args(val_size=10)
    with pytest.raises(ValueError, match="both"):
        SplitConfig.from_args(test_size=10)
    with pytest.raises(ValueError):
        SplitConfig.from_args(val_size=0, test_size=0)
    with pytest.raises(ValueError):
        SplitConfig.from_args(max_edit_distance=1.0)
    with pytest.raises(ValueError):
        SplitConfig.from_args(max_edit_distance=-0.1)
    with pytest.raises(ValueError):
        SplitConfig.from_args(min_substring_length=0)
    with pytest.raises(ValueError):
        SplitConfig.from_args(max_cluster_fraction=0.0)
    with pytest.raises(ValueError):
        SplitConfig.from_args(max_cluster_fraction=1.1)


def test_resolve_split_targets() -> None:
    rel = SplitConfig.from_args(split_ratios="80,10,10")
    t = resolve_split_targets(rel, 1000)
    assert t.as_tuple == (800, 100, 100)
    assert t.active_splits == (0, 1, 2)

    # Tiny dataset bumps non-zero val/test to at least 1.
    t_tiny = resolve_split_targets(rel, 4)
    assert t_tiny.as_tuple == (2, 1, 1)
    with pytest.raises(ValueError):
        resolve_split_targets(rel, 2)

    # 2-way ratio split.
    t_two = resolve_split_targets(
        SplitConfig.from_args(split_ratios="90,10,0"), 100
    )
    assert t_two.as_tuple == (90, 10, 0)
    assert t_two.active_splits == (0, 1)

    # Absolute mode & overflow rejection.
    t_abs = resolve_split_targets(
        SplitConfig.from_args(val_size=25, test_size=15), 100
    )
    assert t_abs.as_tuple == (60, 25, 15)
    with pytest.raises(ValueError):
        resolve_split_targets(
            SplitConfig.from_args(val_size=50, test_size=50), 100
        )


@pytest.mark.parametrize(
    "proforma_seq",
    [
        "PEPTIDE",
        "[Acetyl]-PEPTIDE",
        "[Carbamyl][Ammonia-loss]-QAAAAGIFLNNVK",
        "C[Carbamidomethyl]M[Oxidation]K",
        "K[Dimethyl:2H(4)]PEPTIDE",
        "<[Carbamidomethyl]@C>PEPTCIDEM[Oxidation]K",
        "{Glycan:Hex}PEPTIDE",
        "[Phospho]^2?PEPTIDE",
        "PEPTIDE-[Amidated]",
        "A(BC)[Phospho]D",
        "(?DQ)NGTWEM[Oxidation]K",
        "PEPTIDE/2",
    ],
)
def test_canonicalize_matches_pyteomics_proforma_oracle(
    proforma_seq: str,
) -> None:
    residues, _ = pyteo_proforma.parse(proforma_seq)
    oracle = (
        "".join(aa for aa, _ in residues)
        .upper()
        .translate(str.maketrans("IJNBQZ", "LLDDEE"))
    )
    assert canonicalize_peptide_sequence(proforma_seq) == oracle


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        (None, ""),
        ("", ""),
        ("   ", ""),
        ("-17.027QAAAAGIFLNNVK", "EAAAAGLFLLDDVK"),
        ("+43.006-17.027QPEPTIDE", "EPEPTLDE"),
        ("C+57.021M+15.995+15.995K", "CMK"),
        ("N+0.984Q+0.984PEPTIDE", "DEPEPTLDE"),
        ("M(Oxidation)K", "MK"),
        ("M(+15.995)K", "MK"),
        ("M(15.995)K", "MK"),
        ("K(GG)PEPTIDE", "KPEPTLDE"),
        ("(Acetyl)PEPTIDE", "PEPTLDE"),
        ("PEPTIJNBQZUOX", "PEPTLLDDEEUOX"),
        ("A(B[Oxidation]C)[Phospho]D", "ABCD"),
    ],
)
def test_canonicalize_legacy_and_equivalences(raw: str | None, expected: str) -> None:
    assert canonicalize_peptide_sequence(raw) == expected


def test_canonicalize_equates_ptm_il_nd_qe_and_charge() -> None:
    variants = [
        "PEPTINQK",
        "PEPTLDEK",
        "PEPTIN+0.984Q+0.984K",
        "[Acetyl]-PEPTIN[Deamidated]Q[Deamidated]K/3",
        "PEPTLD+15.995EK",
        "PEPTJBZK",
    ]
    assert len({canonicalize_peptide_sequence(v) for v in variants}) == 1


@pytest.mark.parametrize(
    "bad",
    [
        "A[XLMOD:02001#XL1]K//B[#XL1]R",
        "PEPTIDE/2+OTHER/3",
        "PEPT[OxIDE",
        "PEPT(OxIDE",
        "PEPT]IDE",
        "M15.995K",
        "[Oxidation]",
        "K.PEPTIDE.R",
        "PEPTIDÉ",
    ],
)
def test_canonicalize_rejects_malformed_and_multichain(bad: str) -> None:
    with pytest.raises(ValueError):
        canonicalize_peptide_sequence(bad)
```

*(Note: verify `"N+0.984Q+0.984PEPTIDE"` → `"DEPEPTLDE"` cleanly without `.replace(...)`, and check that `"K.PEPTIDE.R"` raises `ValueError` because dots outside numeric deltas are rejected as non-letter characters rather than silently stripped as flanking residues.)*

- [ ] **Step 2: Run test to verify it fails**

Run: `uv run pytest tests/test_splitting.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'massivekb_extractor.splitting'`.

- [ ] **Step 3: Implement Task 1 symbols in `src/massivekb_extractor/splitting.py`**

Implement `SPLIT_NAMES`, `SplitConfig`, `SplitTargets`, `parse_split_ratios`, `resolve_split_targets`, and `canonicalize_peptide_sequence` matching Spec Sections 5.1–5.2:
- `parse_split_ratios`: split on `[,/:]`, parse 3 finite floats, reject negatives / `train <= 0` / `val + test <= 0`, accept sums within `1e-6` of `1.0` (when all in `[0, 1]`) or within `1e-4` of `100.0` (normalize by `100.0`).
- `canonicalize_peptide_sequence`: reject `//` and chimeric `/[+-]?\d+\+`; strip trailing `/[+-]?\d+$`; single linear scan tracking balanced delimiters (`[]`, `{}`, `<>` stripped; `(...)` unwrapped if starting with `?` or immediately followed by `[`, else stripped; unbalanced raises `ValueError`); strip signed deltas `[+-]\d+(?:\.\d+)?` and ProForma markers `\^\d+`, `-`, `?`, `|`; uppercase and verify non-empty and all ASCII `A..Z` (else raise `ValueError`); translate `IJNBQZ → LLDDEE`.

- [ ] **Step 4: Run tests and lint**

Run: `uv run pytest tests/test_splitting.py -v && uv run ruff check src/massivekb_extractor/splitting.py tests/test_splitting.py && uv run ty check src/massivekb_extractor/splitting.py tests/test_splitting.py`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add src/massivekb_extractor/splitting.py tests/test_splitting.py
git commit -m "feat(splitting): add split config, target resolution, and peptide canonicalization"
```

---

### Task 2: Exact Vectorized Levenshtein & Sparse Similarity Graph

**Files:**
- Modify: `src/massivekb_extractor/splitting.py`
- Test: `tests/test_splitting.py`

**Interfaces:**
- Consumes: `canonicalize_peptide_sequence` (internal conventions: uppercase ASCII `A..Z` canonical strings).
- Produces in `src/massivekb_extractor/splitting.py`:
  - `EDGE_EDIT: int = 1`
  - `EDGE_SUBSTRING: int = 2`
  - `EDIT_EDGE_WEIGHT: float = 2.0`
  - `SUBSTRING_EDGE_WEIGHT: float = 1.0`
  - `SimilarityGraph` (frozen dataclass):
    - `num_nodes: int`
    - `edge_u: np.ndarray` (`int32[E]`, `u < v`)
    - `edge_v: np.ndarray` (`int32[E]`)
    - `edge_weight: np.ndarray` (`float32[E]`)
    - `edge_kind: np.ndarray` (`uint8[E]`, bitmask of `EDGE_EDIT | EDGE_SUBSTRING`)
  - `myers_levenshtein_batch(encoded: np.ndarray, lengths: np.ndarray, u: np.ndarray, v: np.ndarray) -> np.ndarray` (`int32[B]`, exact for `1 <= len <= 64`)
  - `ukkonen_banded_levenshtein(a: str, b: str, max_dist: int) -> int` (returns exact distance if `<= max_dist`, else `max_dist + 1`)
  - `build_similarity_graph(peptides: Sequence[str], *, max_edit_distance: float = 0.20, link_substrings: bool = True, min_substring_length: int = 6, max_exact_bucket: int = 32) -> SimilarityGraph`

- [ ] **Step 1: Add failing tests to `tests/test_splitting.py`**

Add tests pinning:
- `test_myers_and_ukkonen_match_wagner_fischer_oracle`: pure-Python Wagner–Fischer DP oracle comparing `myers_levenshtein_batch` across randomized pairs spanning lengths `1..64` (explicitly including `len == 1`, `len == 63`, `len == 64` to verify zero 64-bit sign/shift overflow, identical strings, insertions, deletions, substitutions) and `ukkonen_banded_levenshtein` across lengths `65..95` both within and exceeding `max_dist`.
- `test_build_similarity_graph_fast_path_empty`: `max_edit_distance=0.0, link_substrings=False` returns `len(edge_u) == 0`.
- `test_build_similarity_graph_recall_vs_brute_force_and_edge_cases`:
  - Randomized peptide set (150 peptides, lengths 6–25 with seeded 1–2 edit homologs and 20 missed-cleavage extensions, plus ultra-short `len = 3` pair `"ACD"`/`"ACE"`, ultra-long `len = 70` pair differing by 2 residues, and a 50-peptide repeat family exceeding `max_exact_bucket=32` sharing `"AAAAAA"`):
    - Assert every pair in `edge_u, edge_v` with `edge_kind & EDGE_EDIT` strictly satisfies `wagner_fischer(a, b) / max(len(a), len(b)) <= 0.20` (0% false positives).
    - Assert recall against brute-force all-pairs Wagner–Fischer (`<= 0.20`) is `>= 0.99` (and 100% on the `len = 3` pair, `len = 70` pair, and 1-edit pairs).
    - Assert `edge_weight == 2.0` whenever `edge_kind & EDGE_EDIT` and `1.0` when `edge_kind == EDGE_SUBSTRING`.
- `test_build_similarity_graph_nested_substrings_thresholds`:
  - Test `min_substring_length=6` links `"PEPTLK"` ⊂ `"GGLVPEPTLKR"` (`edge_kind == EDGE_SUBSTRING`, `weight == 1.0`) while ignoring `"PEPTL"` (len 5).
  - Test `min_substring_length=8` exercises the `k > 6` 64-bit hash path and links `"PEPTLDEK"` ⊂ `"AAPEPTLDEKGG"` accurately without false positives.
  - Test `link_substrings=False` omits pure substring edges while keeping edit-distance edges.

- [ ] **Step 2: Run new tests to verify they fail**

Run: `uv run pytest tests/test_splitting.py -k "myers or ukkonen or similarity_graph" -v`
Expected: FAIL with `ImportError`.

- [ ] **Step 3: Implement Levenshtein kernels and `build_similarity_graph` in `src/massivekb_extractor/splitting.py`**

Follow Spec Section 5.3:
- Encode `peptides` into `encoded: uint8[N, L_enc]` (`L_enc = min(max_len, 64)`, codes `0..25`, pad `26`), `lengths: int32[N]`, and `counts: int16[N, 26]`.
- `myers_levenshtein_batch`: 64-bit unsigned Myers bit-parallel DP using `np.uint64` (`hi_bit = np.uint64(1) << (la.astype(np.uint64) - np.uint64(1))`, `pv = np.full(b, np.uint64(0xFFFFFFFFFFFFFFFF), dtype=np.uint64)`, `pe` shape `(b, 27)`). Handle `b == 0` cleanly.
- `ukkonen_banded_levenshtein`: $O(e \cdot L)$ banded DP with early exit when row minimum exceeds `max_dist`.
- Edit-distance candidate generation (`max_edit_distance > 0.0`):
  - Multi-seed radix-sorted inverted index in NumPy (`base = 27`, packed `uint64`):
    - Short seeds `(0, 1, 2, 3)` and `(0, 1, 3, 4)` on `lengths <= min(16, math.ceil(10 / (1 - tau)))`.
    - All-length seeds `(0, 1, 2, 3, 4)`, `(0, 1, 3, 4, 5)`, `(0, 1, 2, 4, 5)`.
    - Extra seed `(0, 2, 4, 5)` on `lengths <= 20` when `tau > 0.25`.
    - Direct all-pairs on any ultra-short peptides (`lengths <= 5`) when their count is small (or within length-compatible pairs).
  - Vectorized expansion for `2 <= bucket_size <= max_exact_bucket`; Linclust longest-center + `shift = 1..16` window for `bucket_size > max_exact_bucket`.
  - Lossless prefilter: `|la - lb| <= max_e` and `max(sum(max(diff, 0)), sum(max(-diff, 0))) <= max_e`.
  - Exact verification in `400_000`-pair chunks (`myers_levenshtein_batch` for `max(la, lb) <= 64`, `ukkonen_banded_levenshtein` for `> 64`).
- Nested-substring edges (`link_substrings=True`):
  - For `k = min_substring_length`: build sorted `(kmer_hash, seq_id)` index over all $k$-mers of peptides with `len > k` (exact base-27 `uint64` for `k <= 6`; deterministic 64-bit polynomial hash for `k > 6`). For each peptide `i` with `len >= k`, lookup `peptides[i][:k]` via `np.searchsorted` and verify `len(peptides[j]) > len(peptides[i])` and `peptides[i] in peptides[j]` (skipping string scan when `k <= 6` and `len(peptides[i]) == k`).
- Combine and deduplicate undirected edges `(u < v)` via packed `uint64`, merging `edge_kind` via bitwise OR and setting `edge_weight = 2.0` if `edge_kind & EDGE_EDIT` else `1.0`.

- [ ] **Step 4: Run tests, Ruff, and ty**

Run: `uv run pytest tests/test_splitting.py -v && uv run ruff check src/massivekb_extractor/splitting.py tests/test_splitting.py && uv run ty check src/massivekb_extractor/splitting.py tests/test_splitting.py`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add src/massivekb_extractor/splitting.py tests/test_splitting.py
git commit -m "feat(splitting): add vectorized Myers/Ukkonen Levenshtein and similarity graph"
```

---

### Task 3: Strategy 6 Clustering, Unbiased Assignment & Split Report

**Files:**
- Modify: `src/massivekb_extractor/splitting.py`
- Test: `tests/test_splitting.py`

**Interfaces:**
- Consumes: `SplitConfig`, `SplitTargets`, `SimilarityGraph`, `EDGE_EDIT`, `EDGE_SUBSTRING`, `SPLIT_NAMES`.
- Produces in `src/massivekb_extractor/splitting.py`:
  - `ClusterResult` (frozen dataclass):
    - `cluster_ids: np.ndarray` (`int32[N]`, contiguous `0..C-1`)
    - `raw_connected_components: int`
    - `raw_max_component_peptides: int`
    - `raw_max_component_psms: int`
    - `oversized_components_partitioned: int`
    - `effective_max_cluster_psms: int`
    - `effective_max_cluster_peptides: int`
  - `SplitAssignment` (frozen dataclass):
    - `peptide_splits: np.ndarray` (`int8[N]`, values in `{0, 1, 2}`)
    - `unannotated_splits: np.ndarray` (`int8[U]`, values in `{0, 1, 2}`)
    - `cluster_result: ClusterResult`
    - `targets: SplitTargets`
  - `SplitMetrics` (frozen dataclass): per-split summary (`name`, `output_file`, `target_psms`, `actual_psms`, `actual_psm_pct`, `psm_delta`, `unique_canonical_peptides`, `unique_raw_annotations`, `clusters_assigned`, `ms1_spectra_written`, `total_spectra_written`, `source_files_count`, `length_stats`, `charge_histogram`)
  - `SplitReport` (frozen dataclass) with `to_dict() -> dict[str, Any]`
  - `cluster_peptides(graph: SimilarityGraph, psm_weights: np.ndarray, targets: SplitTargets, *, max_cluster_fraction: float = 0.005, seed: int = 42) -> ClusterResult`
  - `assign_clusters_to_splits(cluster_result: ClusterResult, psm_weights: np.ndarray, targets: SplitTargets, *, num_unannotated: int = 0, seed: int = 42) -> SplitAssignment`
  - `compute_split_report(...) -> SplitReport` (accepting config, graph, assignment, canonical lengths, `psm_weights`, per-split raw-annotation/MS1/source-file/charge summaries, and output paths)
  - `format_split_report(report: SplitReport) -> str`

- [ ] **Step 1: Add failing tests to `tests/test_splitting.py`**

Add tests pinning:
- `test_cluster_peptides_connected_components_and_louvain_edge_preference`:
  - Build a synthetic graph with (a) 10 small intact components of size 3 and (b) one oversized component consisting of two dense `weight=2.0` edit cliques of 15 nodes joined by a single `weight=1.0` substring bridge (with `max_cluster_fraction` cap set to `20`).
  - Assert all 10 small components stay 100% intact, the oversized component is partitioned (`oversized_components_partitioned == 1`), every cluster has size `<= 20`, and Louvain cuts the `weight=1.0` bridge rather than splitting either `weight=2.0` clique.
  - Assert `max_cluster_fraction=1.0` keeps the oversized component intact (`oversized_components_partitioned == 0`, Pure CC mode).
- `test_cluster_peptides_small_dataset_and_small_holdout_caps`:
  - `N = 10` peptides (5 pairs) with default `max_cluster_fraction=0.005` and `targets=(8, 1, 1)`: assert `effective_max_cluster_psms >= 2`, `effective_max_cluster_peptides >= 2`, and all 5 pairs remain intact (NOT collapsed to singletons!).
  - High-percolation dataset (`N = 500`, giant component of 490 nodes, `--val_size 25 --test_size 25`): assert the small-holdout feasibility guard kicks in so total PSMs in clusters `<= 25` is `>= 50` and `val`/`test` are cleanly populated.
  - Single atomic peptide with `psm_weight = 500` when `targets = (900, 50, 50)`: stays atomic (never split) and is assigned to `train` (`0`), while `val` and `test` still hit `50` each.
- `test_assign_clusters_unbiased_exact_targets_and_determinism`:
  - 2,000 clusters with mixed sizes (1..20 PSMs) and lengths (6..30): verify `80/10/10` and absolute `val=150, test=150` hit targets within `<= 2` PSMs, `90/10/0` assigns `0` PSMs to `test`, repeated runs with `seed=42` are identical, different seeds differ, and mean cluster size / peptide length across `train`, `val`, `test` show no systematic largest-first bias.
  - Verify `num_unannotated = 20` distributes all 20 unannotated items across active splits without dropping any.
- `test_split_report_and_formatter_json_clean`:
  - Verify `canonical_peptide_overlap == 0`, exact edit-edge vs substring-edge cross-split counts, finite JSON (`json.dumps(..., allow_nan=False)`), and machine-parseable `Train PSMs:`, `Validation PSMs:`, `Test PSMs:`, `Cross-split edit edges:` lines in `format_split_report(report)`.

- [ ] **Step 2: Run new tests to verify they fail**

Run: `uv run pytest tests/test_splitting.py -k "cluster_peptides or assign_clusters or split_report" -v`
Expected: FAIL with `ImportError`.

- [ ] **Step 3: Implement clustering, assignment, and reporting in `src/massivekb_extractor/splitting.py`**

Follow Spec Sections 5.4, 5.5, and 5.7:
- `cluster_peptides`:
  - Union-Find connected components on `(graph.edge_u, graph.edge_v)`.
  - Effective caps per Spec Section 5.4 (`C_max_psm`, `C_max_pep`, `f_max == 1.0` Pure CC bypass).
  - Size-bounded multi-level weighted Louvain (up to 6 hierarchy levels, 8 local passes/level, `PCG64(seed)`, deterministic tie-breaking by lowest community ID within `1e-12`, enforcing both `comm_psms + node_psms <= C_max_psm` and `comm_peps + node_peps <= C_max_pep`).
  - Feasibility guard: if `sum(cluster_psms[cluster_psms <= S_min]) < targets.val + targets.test` (when `f_max < 1.0` and `S_min >= 2`), re-run Louvain on components exceeding `tight_cap = min(C_max_psm, max(2, S_min // 2))`.
- `assign_clusters_to_splits`:
  - Assign atomic clusters with `w > min_non_train_target` (or exceeding every non-train target) to largest-remaining-capacity split first.
  - Uniformly shuffle remaining clusters + `num_unannotated` weight-1 units with `np.random.default_rng(seed)` and place by maximum relative deficit `(T_s - cur_s) / T_s`.
  - Single bounded L1 polish pass moving eligible small clusters from over-target to under-target splits whenever L1 error strictly decreases.
- `compute_split_report` & `format_split_report`: compute all Spec Section 5.7 metrics (including verified `canonical_peptide_overlap == 0`, per-split length quantiles and charge histograms, and `Key: value` summary lines).

- [ ] **Step 4: Run tests, Ruff, and ty**

Run: `uv run pytest tests/test_splitting.py -v && uv run ruff check src/massivekb_extractor/splitting.py tests/test_splitting.py && uv run ty check src/massivekb_extractor/splitting.py tests/test_splitting.py`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add src/massivekb_extractor/splitting.py tests/test_splitting.py
git commit -m "feat(splitting): add Strategy 6 CC+Louvain clustering, assignment, and split report"
```

---

### Task 4: Streaming `.mzpeak` Partitioner, Flanking MS1 Preservation & Package Exports

**Files:**
- Modify: `src/massivekb_extractor/mzpeak_io.py`
- Modify: `src/massivekb_extractor/splitting.py`
- Modify: `src/massivekb_extractor/__init__.py`
- Test: `tests/test_mzpeak_split.py`

**Interfaces:**
- Consumes: Task 1–3 APIs in `splitting.py`; existing `mzpeak_io.py` internals (`SPECTRA_*_SCHEMA`, `SIGNAL_POINT_SCHEMA`, `_RowGroupCoalescer`, `_remap_source_file_array`, `_remap_unpublished_usi_array`, `_pack_zip_archive`, `_build_index_metadata`, `_synthetic_empty_source_file`, `signal_footer_metadata`).
- Produces:
  - In `src/massivekb_extractor/mzpeak_io.py`:
    - `MzPeakFileScan` (frozen dataclass): `path: Path`, `num_spectra: int`, `has_ms1: bool`, `has_ms2: bool`, `ms1_flanking_scans: int | None`, `ms1_rt_window_sec: float | None`, `indices: np.ndarray`, `ms_levels: np.ndarray`, `annotations: list[str | None]`, `source_file_ids: list[str]`, `times: np.ndarray`, `psm_charges: list[int | None]`, `precursor_map: dict[int, int]` (`source_index -> precursor_index` for non-null links)
    - `scan_mzpeak_metadata(path: str | Path) -> MzPeakFileScan`
    - `MzPeakSplitWriteStats` (frozen dataclass): `output_path: Path`, `ms2_count: int`, `ms1_count: int`, `total_spectra: int`, `source_files_count: int`
    - `partition_mzpeak_files(input_paths: Sequence[str | Path], split_masks: Sequence[np.ndarray], output_paths: Mapping[int, str | Path], *, split_names: Mapping[int, str], task_id: str = "unknown", run_id_prefix: str | None = None, provenance_params: Sequence[dict[str, Any]] = (), compression: str = "zstd", compression_level: int = 3, metadata_row_group_rows: int = 65_536, signal_row_group_points: int = 1_048_576, temp_dir: str | Path | None = None) -> dict[int, MzPeakSplitWriteStats]`
  - In `src/massivekb_extractor/splitting.py`:
    - `split_mzpeak_files(input_paths: Sequence[str | Path], output_dir: str | Path, output_prefix: str, *, config: SplitConfig | None = None, task_id: str = "unknown", ms1_flanking_scans: int | None = None, ms1_rt_window_sec: float | None = None, compression: str = "zstd", compression_level: int = 3, report_path: str | Path | None = None, stats_path: str | Path | None = None, temp_dir: str | Path | None = None) -> SplitReport`
  - In `src/massivekb_extractor/__init__.py`: export `SplitConfig`, `SplitReport`, `SplitTargets`, `canonicalize_peptide_sequence`, `format_split_report`, `parse_split_ratios`, `split_mzpeak_files` in `__all__`.

- [ ] **Step 1: Write failing tests in `tests/test_mzpeak_split.py`**

Write comprehensive round-trip tests using `write_mzpeak_file` / `MzPeakBatchWriter` / `merge_mzpeak_files` from existing `conftest.py` helpers:
- `test_split_mzpeak_ms2_only_strict_disjointness_and_integrity`:
  - Create two input `.mzpeak` archives across 3 runs (including 1 empty 0-spectrum `.mzpeak` batch archive to verify clean skipping) containing 30 distinct peptides plus PTM, charge, `I/L`, `N/D`/`Q/E`, 1-edit homolog, and 6-mer nested-substring variants, plus 2 unannotated MS2 spectra.
  - Run `split_mzpeak_files` (default `80/10/10`, writing `split_report.txt` and `split_stats.json`).
  - Verify all 3 `.mzpeak` archives open cleanly as ZIP64, pass SHA-512 verification of every `mzpeak_index.json` file entry, have contiguous `0..K-1` `index`, `scan_index`, `selected_ion_index`, exact Parquet signal footers (`spectrum_count`, `spectrum_data_point_count`), pruned `source_files`, zero canonical-peptide overlap across splits, 100% PSM conservation (`sum == total_ms2`), and identical split membership when `input_paths` order is reversed.
- `test_split_mzpeak_flanking_ms1_profile_and_unpublished_usi`:
  - Build a multi-run `.mzpeak` containing **profile** MS1 scans and **centroid** MS2 scans (including an unpublished run producing `mzspec:USI000000:sf_...` references and an orphan MS2 with `precursor_index=None`), merged with `ms1_flanking_scans=1, ms1_rt_window_sec=30.0`, where adjacent MS2s in the same run land in different splits and share a flanking MS1 scan.
  - Verify auto-detection of `ms1_flanking_scans`/`ms1_rt_window_sec` from `mzpeak_index.json`, that shared MS1s are copied into every split needing them, every non-null `precursor_index` in `spectra_metadata_precursors.parquet` and `spectra_metadata_selected_ions.parquet` resolves to an actual `ms_level == 1` row in the same split archive (matching `precursor_id`), `spectra_data.parquet` (profile MS1) and `spectra_peaks.parquet` (centroid MS2) both have valid remapped `point.spectrum_index` and exact footers, and unpublished `USI000000:<sf_id>` refs match the pruned `source_files` IDs.
  - Also test fallback MS1 retention when splitting an unmerged archive with MS1s and no recorded window metadata.
- `test_split_mzpeak_two_way_and_zero_annotated_error`:
  - Absolute `val_size=4, test_size=0` emits `_train.mzpeak` and `_val.mzpeak` and does NOT create `_test.mzpeak`; report marks `test` as skipped.
  - Archive with zero annotated MS2 spectra raises `ValueError`.
  - Tiny 3-cluster archive with non-zero targets where 1 split receives 0 spectra emits a valid empty `.mzpeak` with `_synthetic_empty_source_file` and records a warning in `split_report.txt`.

- [ ] **Step 2: Run tests to verify they fail**

Run: `uv run pytest tests/test_mzpeak_split.py -v`
Expected: FAIL with `ImportError`.

- [ ] **Step 3: Implement `scan_mzpeak_metadata`, `partition_mzpeak_files`, `split_mzpeak_files`, and `__init__.py` exports**

- In `src/massivekb_extractor/mzpeak_io.py`:
  - `scan_mzpeak_metadata`: open ZIP, parse `mzpeak_index.json` (extract `has_ms1`/`has_ms2` and `ms1_flanking_scans`/`ms1_rt_window_sec` from `data_processing_method_list`), read only required columns of `spectra_metadata.parquet`, and (if `has_ms1`) `["source_index", "precursor_index"]` of `spectra_metadata_precursors.parquet`. Handle 0-row archives cleanly.
  - `partition_mzpeak_files`: open one Parquet writer bundle (`_RowGroupCoalescer` per table) per active split in `output_paths` (staged under `temp_dir` or output parent, never `/tmp`). For each input file `f`, skip if `num_spectra == 0`, then for each active split `s` with any kept spectra: compute `keep_s = (mask & (1 << s)) != 0`, build `idx_to_new` mapping from input `index` array (handles arbitrary/non-0-based local `index` safely), prune `source_files` to only referenced `opt_source_file_id`s, stream all 6 Parquet members filtering rows by `keep_s`, remapping `index` / `source_index` / `precursor_index` (preserving nulls) / `point.spectrum_index` / `opt_source_file_id` / unpublished `USI000000:` refs, re-numbering `scan_index` and `selected_ion_index` contiguously, and finally pack each split atomically via `_pack_zip_archive` with signal footers and split provenance params.
- In `src/massivekb_extractor/splitting.py`:
  - `split_mzpeak_files`: sort `input_paths` deterministically by `(p.name, str(p))`, run Pass 1 (`scan_mzpeak_metadata`), canonicalize & deduplicate MS2 annotations, compute targets/graph/clusters/assignment, build per-file `split_mask: uint8[M_f]` including parent + flanking MS1s per Spec Section 5.6 (explicit args > `mzpeak_index.json` > per-run fallback when `has_ms1`), invoke `partition_mzpeak_files` for active splits only, compute `SplitReport`, and write `report_path` / `stats_path` when supplied.
- Update `src/massivekb_extractor/__init__.py` exports and `__all__`.

- [ ] **Step 4: Run tests, release hygiene, Ruff, and ty**

Run: `uv run pytest tests/test_mzpeak_split.py tests/test_mzpeak_io.py tests/test_release_hygiene.py -v && uv run ruff check src/ tests/ && uv run ty check src/ tests/`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add src/massivekb_extractor/mzpeak_io.py src/massivekb_extractor/splitting.py src/massivekb_extractor/__init__.py tests/test_mzpeak_split.py
git commit -m "feat(mzpeak): add streaming mzPeak dataset splitter with flanking MS1 retention"
```

---

### Task 5: Standalone `massivekb-split-spectra` CLI

**Files:**
- Modify: `src/massivekb_extractor/cli.py`
- Modify: `pyproject.toml`
- Test: `tests/test_cli_end_to_end.py`

**Interfaces:**
- Consumes: `SplitConfig`, `split_mzpeak_files` (`splitting.py`), `_collect_inputs`, `_configure_logging`, `_configure_arrow_threads`, `_add_version_argument` (`cli.py`).
- Produces:
  - Console script `massivekb-split-spectra = "massivekb_extractor.cli:split_spectra_main"` in `pyproject.toml`.
  - `_build_split_spectra_parser() -> argparse.ArgumentParser` and `split_spectra_main(argv: list[str] | None = None) -> int` in `src/massivekb_extractor/cli.py`.

- [ ] **Step 1: Add failing CLI tests to `tests/test_cli_end_to_end.py`**

Add tests pinning:
- `test_split_spectra_cli_single_and_multi_input`:
  - Single `.mzpeak` positional input with default `--split-ratios` infers `--output-prefix` from input stem, creates `<stem>_{train,val,test}.mzpeak`, `split_report.txt`, and `split_stats.json`, and returns exit code `0`.
  - `--input-dir` + explicit `--output-prefix` + `--val-size 3 --test-size 2` + `--no-link-substrings` + `--max-edit-distance 0.0` succeeds and matches exact PSM targets in `split_stats.json`.
  - Missing `--output-prefix` with multiple inputs or `--input-dir`, conflicting `--split-ratios` + `--val-size`, missing `--test-size`, or zero matching input files fails fast with clear `ValueError` / `SystemExit`.

- [ ] **Step 2: Run new CLI test to verify it fails**

Run: `uv run pytest tests/test_cli_end_to_end.py -k "split_spectra" -v`
Expected: FAIL with `ImportError`.

- [ ] **Step 3: Implement `massivekb-split-spectra` in `src/massivekb_extractor/cli.py` and `pyproject.toml`**

- Register `massivekb-split-spectra = "massivekb_extractor.cli:split_spectra_main"` under `[project.scripts]` in `pyproject.toml`.
- Add `_build_split_spectra_parser` with all Spec Section 5.8 flags (`inputs`, `--input-dir`, `--glob`, `--output-dir`, `--output-prefix`, `--split-ratios`, `--val-size`, `--test-size`, `--max-edit-distance`, `--link-substrings` / `--no-link-substrings`, `--min-substring-length`, `--max-cluster-fraction`, `--seed`, `--ms1-flanking-scans`, `--ms1-rt-window`, `--task-id`, `--compression-level`, `--report-output`, `--stats-output`).
- In `split_spectra_main`: collect inputs (fail if empty), infer `output_prefix` when exactly 1 positional input and `--input-dir is None` (else require `--output-prefix`), construct `SplitConfig.from_args(...)`, call `split_mzpeak_files(...)`, and print concise one-line split summary with elapsed time.

- [ ] **Step 4: Reinstall console scripts and run CLI tests, Ruff, and ty**

Run: `uv sync --all-groups && uv run massivekb-split-spectra --version && uv run pytest tests/test_cli_end_to_end.py -v && uv run ruff check src/ tests/ && uv run ty check src/ tests/`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add pyproject.toml src/massivekb_extractor/cli.py tests/test_cli_end_to_end.py
git commit -m "feat(cli): add massivekb-split-spectra standalone command"
```

---

### Task 6: Nextflow Pipeline Integration, Schema Parity & Documentation

**Files:**
- Create: `modules/local/split_spectra/main.nf`
- Modify: `workflows/massivekb_extract.nf`
- Modify: `main.nf`
- Modify: `nextflow.config`
- Modify: `nextflow_schema.json`
- Modify: `conf/modules.config`
- Modify: `README.md`
- Test: `tests/test_nextflow.py`

**Interfaces:**
- Consumes: `massivekb-split-spectra` console script (Task 5).
- Produces:
  - Nextflow process `SPLIT_SPECTRA` (`label 'process_medium'`) accepting `(path spectrum_files, val task_id, val output_prefix, val ms1_flanking_scans, val ms1_rt_window, val compression_level, val split_ratios, val val_size, val test_size, val max_edit_distance, val link_substrings, val min_substring_length, val max_cluster_fraction, val split_seed)` and emitting `splits` (`path "${output_prefix}_*.mzpeak"`), `report` (`path "split_report.txt"`), `stats` (`path "split_stats.json"`).
  - Nextflow parameters (identical across `nextflow.config`, `nextflow_schema.json`, and `main.nf`):
    - `split_dataset = false`
    - `split_ratios = null`
    - `val_size = null`
    - `test_size = null`
    - `split_max_edit_distance = 0.2`
    - `split_link_substrings = true`
    - `split_min_substring_length = 6`
    - `split_max_cluster_fraction = 0.005`
    - `split_seed = 42`
  - Workflow emits: `spectra`, `summary`, `failed_csv`, `split_report`, `split_stats`.

- [ ] **Step 1: Add failing Nextflow tests to `tests/test_nextflow.py`**

Update `test_nextflow_lint_passes` (`assert len(nf_files) == 11`) and add:
- `test_nextflow_split_dataset_relative_absolute_two_way_and_stub`:
  - Build a local mirror with 12 distinct peptides + PTM/`I-L`/`N-D` variants + flanking MS1s (`ms1_flanking_scans = 1`).
  - Run `--split_dataset` (default 80/10/10): verify `outdir` has `massivekb_<id>_{train,val,test}.mzpeak`, `split_report.txt`, `split_stats.json`, `processing_summary.txt`, `failed_processes.csv` (and NO combined `massivekb_<id>.mzpeak`), `split_stats.json` shows `canonical_peptide_overlap == 0` and all PSMs conserved, and stdout completion summary lists the split files and `split_report.txt`.
  - Run `--val_size 2 --test_size 0` (2-way absolute split): verify `_train.mzpeak` and `_val.mzpeak` exist, `_test.mzpeak` does NOT exist, and `val` has exact `2` PSMs.
  - Run `-stub-run --split_dataset`: exits `0` and publishes stub split files + `split_report.txt` + `split_stats.json`.
- `test_nextflow_split_upfront_validation_errors`:
  - Verify non-zero exit with clear error BEFORE extraction on:
    - `--split_dataset --output_format mgf`
    - `--split_ratios 80,10,10 --val_size 5 --test_size 5`
    - `--val_size 5` (missing `--test_size`)
    - `--split_dataset --annotation_column ''`
    - `--split_ratios 80,10,5` (bad sum)

- [ ] **Step 2: Run Nextflow tests & release hygiene to verify they fail**

Run: `uv run pytest tests/test_nextflow.py tests/test_release_hygiene.py -v`
Expected: FAIL (`len(nf_files) == 10 != 11`, missing split parameters/process).

- [ ] **Step 3: Implement Nextflow module, workflow wiring, schema, config, help/summary, and README**

- Create `modules/local/split_spectra/main.nf` invoking `massivekb-split-spectra --input-dir inputs --output-dir . --output-prefix ...` with proper single-quote escaping (matching `merge_spectra/main.nf`), thread env exports (`OMP_NUM_THREADS`, `ARROW_NUM_THREADS`, etc.), conditional `--split-ratios` vs `--val-size`/`--test-size` and `--link-substrings`/`--no-link-substrings`, and a `stub:` block touching active split files + `split_report.txt` + `split_stats.json`.
- Add `withName: '(.*:)?SPLIT_SPECTRA'` `publishDir` block in `conf/modules.config` matching `MERGE_SPECTRA`.
- Add the 9 parameters to `nextflow.config` (`split_max_edit_distance = 0.2`), add a `dataset_splitting_options` section to `nextflow_schema.json` (and reference in `allOf`), and document all 9 flags in `main.nf`'s `helpMessage()`.
- Update `workflows/massivekb_extract.nf`: compute `split_enabled`, run all Spec Section 5.8 upfront validations (including regex/sum check on `split_ratios`), print split config in startup banner when enabled, route `extracted.spectra.toList()` to `SPLIT_SPECTRA` when `split_enabled` else `MERGE_SPECTRA`, and emit `spectra`, `summary`, `failed_csv`, `split_report`, `split_stats`.
- Update `main.nf` `logCompletionSummary()`: when `split_report.txt` exists in `outdir`, parse its `Key: value` summary lines and display split `.mzpeak` paths, `split_report.txt`, and train/val/test PSM counts (leaving unsplit completion logs 100% unchanged).
- Document dataset splitting usage, CLI `massivekb-split-spectra`, and parameters in `README.md`.

- [ ] **Step 4: Run complete verification gate**

Run:
```bash
uv run pytest -v && \
uv run ruff format --check src/ tests/ && \
uv run ruff check src/ tests/ && \
uv run ty check src/ tests/ && \
uv run python -m json.tool nextflow_schema.json > /dev/null && \
nextflow lint main.nf nextflow.config conf/*.config workflows/*.nf modules/local/*/main.nf && \
nextflow run . -profile test,uv
```
Expected: All checks and tests PASS (0 warnings/errors).

- [ ] **Step 5: Commit**

```bash
git add modules/local/split_spectra/main.nf workflows/massivekb_extract.nf main.nf nextflow.config nextflow_schema.json conf/modules.config README.md tests/test_nextflow.py
git commit -m "feat(nextflow): integrate SPLIT_SPECTRA process, schema, and docs"
```
