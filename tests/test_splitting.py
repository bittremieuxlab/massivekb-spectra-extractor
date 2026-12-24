"""Unit tests for splitting config, canonicalization, and graph."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from pyteomics import mgf
from pyteomics import proforma as pyteo_proforma

from massivekb_extractor import split_mgf_files
from massivekb_extractor import splitting as splitting_mod
from massivekb_extractor.splitting import (
    EDGE_EDIT,
    EDGE_SUBSTRING,
    EDIT_EDGE_WEIGHT,
    SUBSTRING_EDGE_WEIGHT,
    ClusterResult,
    SimilarityGraph,
    SplitAssignment,
    SplitConfig,
    SplitMetrics,
    SplitReport,
    SplitTargets,
    assign_clusters_to_splits,
    build_similarity_graph,
    canonicalize_peptide_sequence,
    cluster_peptides,
    compute_split_report,
    format_split_report,
    myers_levenshtein_batch,
    parse_split_ratios,
    resolve_split_targets,
    ukkonen_banded_levenshtein,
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
        (" 80 , 10 , 10 ", (0.8, 0.1, 0.1)),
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
        "   ",
        "80,20",
        "80,10,5",
        "0.8,0.1,0.2",
        "0,50,50",
        "100,0,0",
        "1,0,0",
        "-10,60,50",
        "80,nan,20",
        "80,inf,20",
        "a,b,c",
        "80,,20",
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
        SplitConfig.from_args(
            split_ratios="80,10,10", val_size=10, test_size=10
        )
    with pytest.raises(ValueError, match="mutually exclusive"):
        SplitConfig.from_args(split_ratios="80,10,10", val_size=10)
    with pytest.raises(ValueError, match="both"):
        SplitConfig.from_args(val_size=10)
    with pytest.raises(ValueError, match="both"):
        SplitConfig.from_args(test_size=10)
    with pytest.raises(ValueError):
        SplitConfig.from_args(val_size=0, test_size=0)
    with pytest.raises(ValueError):
        SplitConfig.from_args(val_size=-1, test_size=10)
    with pytest.raises(ValueError):
        SplitConfig.from_args(max_edit_distance=1.0)
    with pytest.raises(ValueError):
        SplitConfig.from_args(max_edit_distance=-0.1)
    with pytest.raises(ValueError):
        SplitConfig.from_args(max_edit_distance=float("nan"))
    with pytest.raises(ValueError):
        SplitConfig.from_args(min_substring_length=0)
    with pytest.raises(ValueError):
        SplitConfig.from_args(max_cluster_fraction=0.0)
    with pytest.raises(ValueError):
        SplitConfig.from_args(max_cluster_fraction=1.1)
    with pytest.raises(ValueError):
        SplitConfig.from_args(seed=-1)

    # Direct constructor validation enforces the same invariants.
    with pytest.raises(ValueError):
        SplitConfig(ratios=(0.0, 0.5, 0.5))
    with pytest.raises(ValueError):
        SplitConfig(ratios=None, val_size=10, test_size=None)
    with pytest.raises(ValueError, match="ratios"):
        SplitConfig(ratios=(True, 0.0, 0.0))  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="max_edit_distance"):
        SplitConfig(max_edit_distance=False)  # type: ignore[arg-type]


def test_resolve_split_targets() -> None:
    rel = SplitConfig.from_args(split_ratios="80,10,10")
    t = resolve_split_targets(rel, 1000)
    assert isinstance(t, SplitTargets)
    assert t.as_tuple == (800, 100, 100)
    assert t.total == 1000
    assert t.active_splits == (0, 1, 2)

    # Tiny dataset bumps non-zero val/test to at least 1.
    t_tiny = resolve_split_targets(rel, 4)
    assert t_tiny.as_tuple == (2, 1, 1)
    with pytest.raises(ValueError):
        resolve_split_targets(rel, 2)
    with pytest.raises(ValueError):
        resolve_split_targets(rel, 0)

    # Extreme ratio rounding still reserves at least 1 PSM for train.
    t_extreme = resolve_split_targets(
        SplitConfig.from_args(split_ratios="1,50,49"), 3
    )
    assert t_extreme.as_tuple == (1, 1, 1)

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
        "A(B[Oxidation]C)[Phospho]D/3",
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
        ("-17.027QAAAAGIFLNNVK", "EAAAAGLFLDDVK"),
        ("+43.006-17.027QPEPTIDE", "EPEPTLDE"),
        ("C+57.021M+15.995+15.995K", "CMK"),
        ("N+0.984Q+0.984PEPTIDE", "DEPEPTLDE"),
        ("M(Oxidation)K", "MK"),
        ("M(+15.995)K", "MK"),
        ("M(15.995)K", "MK"),
        ("K(GG)PEPTIDE", "KPEPTLDE"),
        ("(Acetyl)PEPTIDE", "PEPTLDE"),
        ("PEPTIJNBQZUOX", "PEPTLLDDEEUOX"),
        ("A(B[Oxidation]C)[Phospho]D", "ADCD"),
        ("peptide/2", "PEPTLDE"),
    ],
)
def test_canonicalize_legacy_and_equivalences(
    raw: str | None, expected: str
) -> None:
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
        "PEPTIDE/+2+OTHER/+3",
        "PEPT[OxIDE",
        "PEPT(OxIDE",
        "PEPT]IDE",
        "A(B[C)D",
        "K[Dimethyl:2H(4]PEPTIDE",
        "M15.995K",
        "[Oxidation]",
        "(?)",
        "K.PEPTIDE.R",
        "PEPTIDÉ",
    ],
)
def test_canonicalize_rejects_malformed_and_multichain(bad: str) -> None:
    with pytest.raises(ValueError):
        canonicalize_peptide_sequence(bad)


def _wagner_fischer(a: str, b: str) -> int:
    """Reference pure-Python Levenshtein distance oracle."""
    if len(a) < len(b):
        a, b = b, a
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, start=1):
        cur = [i]
        for j, cb in enumerate(b, start=1):
            cost = 0 if ca == cb else 1
            cur.append(min(cur[j - 1] + 1, prev[j] + 1, prev[j - 1] + cost))
        prev = cur
    return prev[-1]


def _encode_for_myers(seqs: list[str]) -> tuple[np.ndarray, np.ndarray]:
    max_len = max(len(s) for s in seqs)
    encoded = np.full((len(seqs), max_len), 26, dtype=np.uint8)
    lengths = np.empty(len(seqs), dtype=np.int32)
    for i, s in enumerate(seqs):
        lengths[i] = len(s)
        for j, ch in enumerate(s):
            encoded[i, j] = ord(ch) - 65
    return encoded, lengths


def _mutate(rng: np.random.Generator, seq: str, edits: int) -> str:
    alphabet = "ACDEFGHKLMPQRSTVWY"
    chars = list(seq)
    for _ in range(edits):
        op = int(rng.integers(0, 3))
        if op == 0 or len(chars) <= 6:
            pos = int(rng.integers(0, len(chars)))
            repl = alphabet[int(rng.integers(0, len(alphabet)))]
            chars[pos] = repl if repl != chars[pos] else "A"
        elif op == 1:
            pos = int(rng.integers(0, len(chars) + 1))
            chars.insert(pos, alphabet[int(rng.integers(0, len(alphabet)))])
        else:
            chars.pop(int(rng.integers(0, len(chars))))
    return "".join(chars)


def test_myers_and_ukkonen_match_wagner_fischer_oracle() -> None:
    rng = np.random.default_rng(123)
    alphabet = list("ACDEFGHKLMPQRSTVWY")

    def rand_seq(length: int) -> str:
        return "".join(rng.choice(alphabet, size=length))

    # Explicit boundary lengths 1, 63, 64 plus random 1..64 pairs.
    pairs: list[tuple[str, str]] = [
        ("A", "A"),
        ("A", "C"),
        ("A", "AC"),
        (rand_seq(63), rand_seq(63)),
        (rand_seq(64), rand_seq(64)),
    ]
    base64 = rand_seq(64)
    pairs.extend(
        [
            (base64, base64),
            (base64, base64[:-1] + ("C" if base64[-1] != "C" else "D")),
            (base64, "W" + base64[:-1]),
            (base64, base64[1:] + "W"),
            (base64, base64[:63]),
            (base64[:63], base64),
            ("A" * 64, "C" * 64),
            ("A" * 64, "A" * 32 + "C" * 32),
        ]
    )
    for _ in range(120):
        la = int(rng.integers(1, 65))
        lb = int(rng.integers(1, 65))
        a = rand_seq(la)
        if rng.random() < 0.5:
            b = rand_seq(lb)
        else:
            edits = int(rng.integers(0, 6))
            b = _mutate(rng, a, edits)
            if len(b) > 64:
                b = b[:64]
        pairs.append((a, b))

    all_seqs = [s for pair in pairs for s in pair]
    encoded, lengths = _encode_for_myers(all_seqs)
    u = np.arange(0, len(all_seqs), 2, dtype=np.int32)
    v = u + 1

    # Empty batch returns empty int32 array.
    empty = myers_levenshtein_batch(
        encoded,
        lengths,
        np.empty(0, dtype=np.int32),
        np.empty(0, dtype=np.int32),
    )
    assert empty.shape == (0,)
    assert empty.dtype == np.int32

    got = myers_levenshtein_batch(encoded, lengths, u, v)
    assert got.dtype == np.int32
    for idx, (a, b) in enumerate(pairs):
        assert int(got[idx]) == _wagner_fischer(a, b), (len(a), len(b))

    # Ukkonen banded DP across lengths 65..95 within and past max_dist.
    assert ukkonen_banded_levenshtein("", "", 0) == 0
    assert ukkonen_banded_levenshtein("A" * 70, "A" * 70, 0) == 0
    assert ukkonen_banded_levenshtein("A" * 70, "A" * 75, 4) == 5
    assert ukkonen_banded_levenshtein("A" * 70, "A" * 75, 5) == 5
    for _ in range(40):
        la = int(rng.integers(65, 96))
        a = rand_seq(la)
        edits = int(rng.integers(0, 12))
        b = _mutate(rng, a, edits)
        true_d = _wagner_fischer(a, b)
        for max_d in (0, max(0, true_d - 1), true_d, true_d + 2, 14):
            expected = true_d if true_d <= max_d else max_d + 1
            assert ukkonen_banded_levenshtein(a, b, max_d) == expected


def test_build_similarity_graph_fast_path_empty() -> None:
    empty_g = build_similarity_graph([])
    assert isinstance(empty_g, SimilarityGraph)
    assert empty_g.num_nodes == 0
    assert empty_g.edge_u.shape == (0,)
    assert empty_g.edge_u.dtype == np.int32
    assert empty_g.edge_v.dtype == np.int32
    assert empty_g.edge_weight.dtype == np.float32
    assert empty_g.edge_kind.dtype == np.uint8

    one_g = build_similarity_graph(["PEPTLDE"])
    assert one_g.num_nodes == 1
    assert len(one_g.edge_u) == 0

    g = build_similarity_graph(
        ["PEPTLDE", "PEPTLDK", "PEPTLDEK"],
        max_edit_distance=0.0,
        link_substrings=False,
    )
    assert g.num_nodes == 3
    assert len(g.edge_u) == 0


def test_build_similarity_graph_recall_vs_brute_force_and_edge_cases() -> None:
    rng = np.random.default_rng(7)
    alphabet = list("ACDEFGHKLMPQRSTVWY")
    peps_set: set[str] = set()

    # Core random peptides (len 6..25) with seeded 1-2 edit homologs.
    anchors: list[str] = []
    while len(anchors) < 45:
        seq = "".join(rng.choice(alphabet, size=int(rng.integers(6, 26))))
        if seq not in peps_set:
            peps_set.add(seq)
            anchors.append(seq)
    one_edit_pairs: list[tuple[str, str]] = []
    for anchor in anchors[:30]:
        variant = _mutate(rng, anchor, 1)
        if variant not in peps_set:
            peps_set.add(variant)
            one_edit_pairs.append((anchor, variant))
        variant2 = _mutate(rng, anchor, 2)
        if variant2 not in peps_set:
            peps_set.add(variant2)

    # 20 missed-cleavage extensions.
    for anchor in anchors[:20]:
        ext = anchor + "".join(rng.choice(alphabet, size=3))
        peps_set.add(ext)

    # Fill up to ~150 peptides.
    while len(peps_set) < 150:
        peps_set.add(
            "".join(rng.choice(alphabet, size=int(rng.integers(6, 26))))
        )

    # Ultra-short len=3 pair (dist=1 -> 1/3=0.333, > 0.20, <= 0.35).
    short_a, short_b = "ACD", "ACE"
    peps_set.update([short_a, short_b])

    # Ultra-long len=70 pair differing by 2 residues (2/70 <= 0.20).
    long_a = "".join(rng.choice(alphabet, size=70))
    long_list = list(long_a)
    long_list[10] = "C" if long_list[10] != "C" else "D"
    long_list[67] = "W" if long_list[67] != "W" else "Y"
    long_b = "".join(long_list)
    peps_set.update([long_a, long_b])

    # 50-peptide repeat family exceeding max_exact_bucket=32.
    for idx in range(50):
        tail = (
            alphabet[idx % len(alphabet)]
            + alphabet[(idx // 2 + 1) % len(alphabet)]
            + alphabet[(idx // 3 + 5) % len(alphabet)]
            + alphabet[(idx * 3 + 2) % len(alphabet)]
        )
        peps_set.add("AAAAAA" + tail + "K")

    peptides = sorted(peps_set)
    idx_of = {p: i for i, p in enumerate(peptides)}

    graph = build_similarity_graph(
        peptides,
        max_edit_distance=0.20,
        link_substrings=True,
        min_substring_length=6,
        max_exact_bucket=32,
    )

    assert graph.num_nodes == len(peptides)
    assert graph.edge_u.dtype == np.int32
    assert graph.edge_v.dtype == np.int32
    assert graph.edge_weight.dtype == np.float32
    assert graph.edge_kind.dtype == np.uint8
    assert np.all(graph.edge_u < graph.edge_v)

    edge_map: dict[tuple[int, int], tuple[int, float]] = {}
    for u, v, k, w in zip(
        graph.edge_u.tolist(),
        graph.edge_v.tolist(),
        graph.edge_kind.tolist(),
        graph.edge_weight.tolist(),
        strict=True,
    ):
        assert (u, v) not in edge_map
        edge_map[(u, v)] = (k, w)
        if k & EDGE_EDIT:
            assert w == EDIT_EDGE_WEIGHT
            assert (
                _wagner_fischer(peptides[u], peptides[v])
                / max(len(peptides[u]), len(peptides[v]))
                <= 0.20 + 1e-12
            )
        elif k == EDGE_SUBSTRING:
            assert w == SUBSTRING_EDGE_WEIGHT
        else:
            pytest.fail(f"Unexpected edge_kind: {k}")

    # Brute-force all-pairs oracle for tau = 0.20.
    true_edges: set[tuple[int, int]] = set()
    for i in range(len(peptides)):
        pi = peptides[i]
        li = len(pi)
        for j in range(i + 1, len(peptides)):
            pj = peptides[j]
            lj = len(pj)
            max_l = max(li, lj)
            if abs(li - lj) > int(0.20 * max_l + 1e-9):
                continue
            if _wagner_fischer(pi, pj) / max_l <= 0.20 + 1e-12:
                true_edges.add((i, j))

    found_edit = {pair for pair, (k, _) in edge_map.items() if k & EDGE_EDIT}
    assert found_edit <= true_edges
    recall = len(found_edit) / len(true_edges)
    assert recall >= 0.99

    # Ultra-long len=70 pair must be connected.
    long_pair = (
        min(idx_of[long_a], idx_of[long_b]),
        max(idx_of[long_a], idx_of[long_b]),
    )
    assert long_pair in found_edit

    # All 1-edit pairs satisfying <= 0.20 must be found (100% recall).
    for a, b in one_edit_pairs:
        pair = (min(idx_of[a], idx_of[b]), max(idx_of[a], idx_of[b]))
        if pair in true_edges:
            assert pair in found_edit

    # Ultra-short len=3 pair has d/max_len = 1/3 > 0.20 (no false pos),
    # and IS found at tau = 0.35.
    short_pair = (
        min(idx_of[short_a], idx_of[short_b]),
        max(idx_of[short_a], idx_of[short_b]),
    )
    assert short_pair not in found_edit

    high_tau_g = build_similarity_graph(
        peptides,
        max_edit_distance=0.35,
        link_substrings=False,
    )
    high_edges = {
        (int(u), int(v))
        for u, v in zip(
            high_tau_g.edge_u.tolist(),
            high_tau_g.edge_v.tolist(),
            strict=True,
        )
    }
    assert short_pair in high_edges


def test_build_similarity_graph_nested_substrings_thresholds() -> None:
    tail_long = "W" * 66 + "PEPTLDEK" + "GG"
    peps = [
        "PEPTL",  # len 5
        "PEPTLK",  # len 6
        "GGLVPEPTLKR",  # contains PEPTLK (not PEPTL len=5 edge)
        "PEPTLDEK",  # len 8
        "AAPEPTLDEKGG",  # contains PEPTLDEK (len <= 64)
        tail_long,  # contains PEPTLDEK past position 64
        "PEPTLDEKR",  # edit dist 1/9 <= 0.20 AND contains PEPTLDEK
    ]
    g6 = build_similarity_graph(
        peps,
        max_edit_distance=0.20,
        link_substrings=True,
        min_substring_length=6,
    )
    edges6 = {
        (int(u), int(v)): (int(k), float(w))
        for u, v, k, w in zip(
            g6.edge_u.tolist(),
            g6.edge_v.tolist(),
            g6.edge_kind.tolist(),
            g6.edge_weight.tolist(),
            strict=True,
        )
    }
    # PEPTLK (1) subset GGLVPEPTLKR (2): pure substring edge.
    assert edges6[(1, 2)] == (EDGE_SUBSTRING, SUBSTRING_EDGE_WEIGHT)
    # PEPTL (0) is len 5 < 6 so must NOT link to GGLVPEPTLKR (2).
    assert (0, 2) not in edges6
    # PEPTLDEK (3) and PEPTLDEKR (6): both edit AND substring.
    assert edges6[(3, 6)] == (EDGE_EDIT | EDGE_SUBSTRING, EDIT_EDGE_WEIGHT)

    # min_substring_length=8 exercises k > 6 hash path and len > 64.
    g8 = build_similarity_graph(
        peps,
        max_edit_distance=0.0,
        link_substrings=True,
        min_substring_length=8,
    )
    edges8 = {
        (int(u), int(v)): (int(k), float(w))
        for u, v, k, w in zip(
            g8.edge_u.tolist(),
            g8.edge_v.tolist(),
            g8.edge_kind.tolist(),
            g8.edge_weight.tolist(),
            strict=True,
        )
    }
    assert set(edges8) == {(3, 4), (3, 5), (3, 6)}
    assert all(
        val == (EDGE_SUBSTRING, SUBSTRING_EDGE_WEIGHT)
        for val in edges8.values()
    )

    # link_substrings=False keeps edit edges, omits pure substrings.
    g_no_sub = build_similarity_graph(
        peps,
        max_edit_distance=0.20,
        link_substrings=False,
        min_substring_length=6,
    )
    edges_ns = {
        (int(u), int(v)): (int(k), float(w))
        for u, v, k, w in zip(
            g_no_sub.edge_u.tolist(),
            g_no_sub.edge_v.tolist(),
            g_no_sub.edge_kind.tolist(),
            g_no_sub.edge_weight.tolist(),
            strict=True,
        )
    }
    assert (1, 2) not in edges_ns
    assert edges_ns[(3, 6)] == (EDGE_EDIT, EDIT_EDGE_WEIGHT)


def test_build_similarity_graph_len5_and_validation() -> None:
    # Edit at index 3 in len=5 misses naive 4-mer/spaced-4-mer seeds.
    g5 = build_similarity_graph(
        ["ABCDE", "ABCXE"],
        max_edit_distance=0.20,
        link_substrings=False,
    )
    assert g5.edge_u.tolist() == [0]
    assert g5.edge_v.tolist() == [1]
    assert g5.edge_kind.tolist() == [EDGE_EDIT]

    with pytest.raises(ValueError):
        build_similarity_graph(["PEPTLDE"], max_edit_distance=1.0)
    with pytest.raises(ValueError):
        build_similarity_graph(["PEPTLDE"], min_substring_length=0)
    with pytest.raises(ValueError):
        build_similarity_graph(["PEPTLDE"], max_exact_bucket=1)
    with pytest.raises(ValueError):
        build_similarity_graph(["", "PEPTLDE"])
    with pytest.raises(ValueError):
        build_similarity_graph(["pep", "PEPTLDE"])


def _make_graph(
    num_nodes: int,
    edges: list[tuple[int, int, int, float]],
) -> SimilarityGraph:
    if not edges:
        return SimilarityGraph(
            num_nodes=num_nodes,
            edge_u=np.empty(0, dtype=np.int32),
            edge_v=np.empty(0, dtype=np.int32),
            edge_weight=np.empty(0, dtype=np.float32),
            edge_kind=np.empty(0, dtype=np.uint8),
        )
    edge_u = np.asarray([min(u, v) for u, v, _, _ in edges], dtype=np.int32)
    edge_v = np.asarray([max(u, v) for u, v, _, _ in edges], dtype=np.int32)
    edge_kind = np.asarray([k for _, _, k, _ in edges], dtype=np.uint8)
    edge_weight = np.asarray([w for _, _, _, w in edges], dtype=np.float32)
    return SimilarityGraph(
        num_nodes=num_nodes,
        edge_u=edge_u,
        edge_v=edge_v,
        edge_weight=edge_weight,
        edge_kind=edge_kind,
    )


def test_cluster_peptides_connected_components_and_louvain() -> None:
    # 10 small triangles (nodes 0..29) + two 15-node edit cliques (30..44,
    # 45..59) connected by a single weight=1.0 substring bridge (44, 45).
    edges: list[tuple[int, int, int, float]] = []
    for comp in range(10):
        base = comp * 3
        edges.append((base, base + 1, EDGE_EDIT, EDIT_EDGE_WEIGHT))
        edges.append((base + 1, base + 2, EDGE_EDIT, EDIT_EDGE_WEIGHT))
        edges.append((base, base + 2, EDGE_EDIT, EDIT_EDGE_WEIGHT))

    for clique_base in (30, 45):
        edges.extend(
            (i, j, EDGE_EDIT, EDIT_EDGE_WEIGHT)
            for i in range(clique_base, clique_base + 15)
            for j in range(i + 1, clique_base + 15)
        )
    edges.append((44, 45, EDGE_SUBSTRING, SUBSTRING_EDGE_WEIGHT))

    graph = _make_graph(60, edges)
    weights = np.ones(60, dtype=np.int64)
    targets = SplitTargets(train=48, val=6, test=6)

    # max_cluster_fraction = 20 / 60 yields exact cap = 20.
    result = cluster_peptides(
        graph,
        weights,
        targets,
        max_cluster_fraction=20.0 / 60.0,
        seed=42,
    )
    assert isinstance(result, ClusterResult)
    assert result.cluster_ids.dtype == np.int32
    assert result.cluster_ids.shape == (60,)
    assert result.raw_connected_components == 11
    assert result.raw_max_component_peptides == 30
    assert result.raw_max_component_psms == 30
    assert result.oversized_components_partitioned == 1
    assert not hasattr(result, "effective_max_cluster_psms")
    assert result.effective_max_cluster_peptides == 20

    # Contiguous cluster IDs 0..C-1.
    unique_ids, counts = np.unique(result.cluster_ids, return_counts=True)
    assert np.array_equal(unique_ids, np.arange(len(unique_ids)))
    assert int(np.max(counts)) <= 20

    # All 10 small components remain 100% intact and distinct.
    small_cids: set[int] = set()
    for comp in range(10):
        base = comp * 3
        cids = set(result.cluster_ids[base : base + 3].tolist())
        assert len(cids) == 1
        small_cids.update(cids)
    assert len(small_cids) == 10

    # Both dense edit cliques stay intact; only the substring bridge is cut.
    clique_a = set(result.cluster_ids[30:45].tolist())
    clique_b = set(result.cluster_ids[45:60].tolist())
    assert len(clique_a) == 1
    assert len(clique_b) == 1
    assert clique_a != clique_b
    assert clique_a.isdisjoint(small_cids)
    assert clique_b.isdisjoint(small_cids)

    # Pure CC mode (max_cluster_fraction=1.0) keeps oversized intact.
    pure_cc = cluster_peptides(
        graph,
        weights,
        targets,
        max_cluster_fraction=1.0,
        seed=42,
    )
    assert pure_cc.oversized_components_partitioned == 0
    assert pure_cc.raw_connected_components == 11
    assert len(set(pure_cc.cluster_ids[30:60].tolist())) == 1


def test_cluster_peptides_small_dataset_and_small_holdout_caps() -> None:
    # (a) N=10 (5 pairs) under default max_cluster_fraction=0.005.
    pair_edges = [
        (2 * i, 2 * i + 1, EDGE_EDIT, EDIT_EDGE_WEIGHT) for i in range(5)
    ]
    g_small = _make_graph(10, pair_edges)
    r_small = cluster_peptides(
        g_small,
        np.ones(10, dtype=np.int64),
        SplitTargets(train=8, val=1, test=1),
        max_cluster_fraction=0.005,
        seed=42,
    )
    assert r_small.effective_max_cluster_peptides >= 2
    assert r_small.oversized_components_partitioned == 0
    for i in range(5):
        assert r_small.cluster_ids[2 * i] == r_small.cluster_ids[2 * i + 1]

    # (b) High-percolation dataset (N=500, giant component of 490 nodes)
    # with small absolute holdouts val=25, test=25 peptides.
    gc_edges: list[tuple[int, int, int, float]] = [
        (i, i + 1, EDGE_SUBSTRING, SUBSTRING_EDGE_WEIGHT) for i in range(489)
    ]
    # Dense edit blocks of size 40 along the chain so high cap would leave
    # clusters exceeding holdout size 25.
    for start in range(0, 480, 40):
        gc_edges.extend(
            (i, j, EDGE_EDIT, EDIT_EDGE_WEIGHT)
            for i in range(start, start + 40)
            for j in range(i + 1, start + 40)
        )
    g_perc = _make_graph(500, gc_edges)
    w_perc = np.ones(500, dtype=np.int64)
    t_perc = SplitTargets(train=450, val=25, test=25)
    r_perc = cluster_peptides(
        g_perc,
        w_perc,
        t_perc,
        max_cluster_fraction=0.005,
        seed=42,
    )
    c_peps = np.bincount(r_perc.cluster_ids).astype(np.int64)
    assert int(c_peps[c_peps <= 25].sum()) >= 50
    a_perc = assign_clusters_to_splits(r_perc, t_perc, seed=42)
    assert abs(int(np.count_nonzero(a_perc.peptide_splits == 1)) - 25) <= 5
    assert abs(int(np.count_nonzero(a_perc.peptide_splits == 2)) - 25) <= 5

    # Verify feasibility guard tightens peptide cap when cap > s_min.
    r_guard = cluster_peptides(
        g_perc,
        w_perc,
        t_perc,
        max_cluster_fraction=0.10,
        seed=42,
    )
    assert r_guard.effective_max_cluster_peptides == 12
    cg_peps = np.bincount(r_guard.cluster_ids).astype(np.int64)
    assert int(cg_peps[cg_peps <= 25].sum()) >= 50
    a_guard = assign_clusters_to_splits(r_guard, t_perc, seed=42)
    assert int(np.count_nonzero(a_guard.peptide_splits == 1)) == 25
    assert int(np.count_nonzero(a_guard.peptide_splits == 2)) == 25

    # (c) Heavy-PSM peptide connected to a 1-PSM neighbor stays intact
    # because clustering is bounded by peptide count, not PSM count.
    w_atom = np.ones(501, dtype=np.int64)
    w_atom[0] = 500
    g_atom = _make_graph(501, [(0, 1, EDGE_EDIT, EDIT_EDGE_WEIGHT)])
    t_atom = SplitTargets(train=401, val=50, test=50)
    r_atom = cluster_peptides(
        g_atom,
        w_atom,
        t_atom,
        max_cluster_fraction=0.005,
        seed=42,
    )
    assert r_atom.cluster_ids[0] == r_atom.cluster_ids[1]
    assert r_atom.raw_max_component_psms == 501
    a_atom = assign_clusters_to_splits(r_atom, t_atom, seed=42)
    assert a_atom.peptide_splits[0] == a_atom.peptide_splits[1]
    assert int(np.count_nonzero(a_atom.peptide_splits == 1)) == 50
    assert int(np.count_nonzero(a_atom.peptide_splits == 2)) == 50
    assert int(np.count_nonzero(a_atom.peptide_splits == 0)) == 401


def test_assign_clusters_unbiased_exact_targets_and_determinism() -> None:
    rng = np.random.default_rng(2026)
    num_peptides = 2000
    # Mix of cluster sizes (1..5 peptides) totaling 2000 peptides.
    cluster_id_list: list[int] = []
    cid = 0
    while len(cluster_id_list) < num_peptides:
        sz = min(int(rng.integers(1, 6)), num_peptides - len(cluster_id_list))
        cluster_id_list.extend([cid] * sz)
        cid += 1
    cluster_ids = np.asarray(cluster_id_list, dtype=np.int32)
    lengths = rng.integers(6, 31, size=num_peptides, dtype=np.int32)
    c_sizes = np.bincount(cluster_ids)

    cr = ClusterResult(
        cluster_ids=cluster_ids,
        raw_connected_components=cid,
        raw_max_component_peptides=int(c_sizes.max()),
        raw_max_component_psms=int(c_sizes.max()) * 3,
        oversized_components_partitioned=0,
        effective_max_cluster_peptides=10,
    )

    # 80/10/10 relative split hits peptide targets within <= 2 peptides.
    t_rel = resolve_split_targets(
        SplitConfig.from_args(split_ratios="80,10,10"), num_peptides
    )
    a1 = assign_clusters_to_splits(cr, t_rel, seed=42)
    assert isinstance(a1, SplitAssignment)
    assert a1.peptide_splits.dtype == np.int8
    assert a1.unannotated_splits.shape == (0,)
    for s, target in enumerate(t_rel.as_tuple):
        actual = int(np.count_nonzero(a1.peptide_splits == s))
        assert abs(actual - target) <= 2

    # Determinism for identical seed; variation across different seeds.
    a2 = assign_clusters_to_splits(cr, t_rel, seed=42)
    a3 = assign_clusters_to_splits(cr, t_rel, seed=99)
    assert np.array_equal(a1.peptide_splits, a2.peptide_splits)
    assert not np.array_equal(a1.peptide_splits, a3.peptide_splits)

    # No largest-first bias across cluster sizes or peptide lengths.
    mean_csizes = [
        float(c_sizes[np.unique(cluster_ids[a1.peptide_splits == s])].mean())
        for s in range(3)
    ]
    mean_lens = [
        float(lengths[a1.peptide_splits == s].mean()) for s in range(3)
    ]
    assert max(mean_csizes) - min(mean_csizes) < 0.5
    assert max(mean_lens) - min(mean_lens) < 2.0

    # Absolute val=150, test=150 hits targets within <= 2 peptides.
    t_abs = resolve_split_targets(
        SplitConfig.from_args(val_size=150, test_size=150), num_peptides
    )
    a_abs = assign_clusters_to_splits(cr, t_abs, seed=42)
    for s, target in enumerate(t_abs.as_tuple):
        actual = int(np.count_nonzero(a_abs.peptide_splits == s))
        assert abs(actual - target) <= 2

    # 90/10/0 assigns exactly 0 peptides to test.
    t_two = resolve_split_targets(
        SplitConfig.from_args(split_ratios="90,10,0"), num_peptides
    )
    a_two = assign_clusters_to_splits(cr, t_two, seed=42)
    assert int(np.count_nonzero(a_two.peptide_splits == 2)) == 0

    # Unannotated items are distributed proportionally across active
    # splits without altering peptide assignments or targets.
    num_unann = 20
    a_unann = assign_clusters_to_splits(
        cr,
        t_rel,
        num_unannotated=num_unann,
        seed=42,
    )
    assert np.array_equal(a_unann.peptide_splits, a1.peptide_splits)
    assert a_unann.unannotated_splits.shape == (num_unann,)
    assert a_unann.unannotated_splits.dtype == np.int8
    assert set(a_unann.unannotated_splits.tolist()) <= {0, 1, 2}
    assert int(np.count_nonzero(a_unann.unannotated_splits == 0)) == 16
    assert int(np.count_nonzero(a_unann.unannotated_splits == 1)) == 2
    assert int(np.count_nonzero(a_unann.unannotated_splits == 2)) == 2

    # Inactive split never receives unannotated items.
    a_two_u = assign_clusters_to_splits(
        cr,
        t_two,
        num_unannotated=num_unann,
        seed=42,
    )
    assert int(np.count_nonzero(a_two_u.unannotated_splits == 2)) == 0
    assert int(np.count_nonzero(a_two_u.unannotated_splits == 0)) == 18
    assert int(np.count_nonzero(a_two_u.unannotated_splits == 1)) == 2


def test_split_report_and_formatter_json_clean() -> None:
    # 6 peptides:
    # - train (0): nodes 0, 1, 2
    # - val   (1): nodes 3, 4
    # - test  (2): node 5
    # Edges:
    # - (0, 1): edit (within train)
    # - (0, 3): edit (train <-> val cross-split edit)
    # - (1, 4): substring-only (train <-> val cross-split substring)
    # - (2, 5): edit+substring (train <-> test cross-split both)
    edges = [
        (0, 1, EDGE_EDIT, EDIT_EDGE_WEIGHT),
        (0, 3, EDGE_EDIT, EDIT_EDGE_WEIGHT),
        (1, 4, EDGE_SUBSTRING, SUBSTRING_EDGE_WEIGHT),
        (2, 5, EDGE_EDIT | EDGE_SUBSTRING, EDIT_EDGE_WEIGHT),
    ]
    graph = _make_graph(6, edges)
    psm_weights = np.asarray([10, 8, 6, 5, 4, 7], dtype=np.int64)
    lengths = np.asarray([8, 10, 12, 9, 15, 11], dtype=np.int32)
    targets = SplitTargets(train=3, val=2, test=1)
    cr = ClusterResult(
        cluster_ids=np.asarray([0, 0, 1, 2, 3, 4], dtype=np.int32),
        raw_connected_components=1,
        raw_max_component_peptides=6,
        raw_max_component_psms=40,
        oversized_components_partitioned=1,
        effective_max_cluster_peptides=4,
    )
    assignment = SplitAssignment(
        peptide_splits=np.asarray([0, 0, 0, 1, 1, 2], dtype=np.int8),
        unannotated_splits=np.asarray([0, 1], dtype=np.int8),
        cluster_result=cr,
        targets=targets,
    )
    cfg = SplitConfig.from_args(split_ratios="80,10,10", seed=42)
    report = compute_split_report(
        config=cfg,
        graph=graph,
        assignment=assignment,
        canonical_lengths=lengths,
        psm_weights=psm_weights,
        unique_raw_annotations=10,
        input_ms1_spectra=12,
        output_files={
            "train": "out_train.mzpeak",
            "val": "out_val.mzpeak",
            "test": "out_test.mzpeak",
        },
        unique_raw_annotations_by_split={"train": 5, "val": 3, "test": 2},
        ms1_spectra_by_split={"train": 8, "val": 4, "test": 2},
        source_files_by_split={"train": 2, "val": 2, "test": 1},
        charge_histograms_by_split={
            "train": {2: 15, 3: 10},
            "val": {2: 7, "unknown": 3},
            "test": {3: 7},
        },
        warnings=["synthetic warning"],
    )
    assert isinstance(report, SplitReport)
    assert isinstance(report.splits["train"], SplitMetrics)
    assert report.canonical_peptide_overlap == 0
    assert report.total_ms2_psms == 42
    assert report.annotated_ms2_psms == 40
    assert report.unannotated_ms2_psms == 2
    assert report.input_ms1_spectra == 12
    assert report.unique_raw_annotations == 10
    assert report.unique_canonical_peptides == 6
    assert report.normalization_collapse_pct == pytest.approx(40.0)
    assert report.edit_edges == 3
    assert report.substring_only_edges == 1
    assert report.total_edges == 4
    assert report.total_substring_edges == 2
    assert report.non_singleton_peptides == 6
    assert report.edit_edges_cross_split == 2
    assert report.edit_edges_cross_split_pct == pytest.approx(
        200.0 / 3.0, abs=1e-6
    )
    assert report.substring_edges_cross_split == 2
    assert report.substring_edges_cross_split_pct == pytest.approx(100.0)
    assert (
        report.holdout_leakage["val"]["peptides_with_train_edit_neighbor"] == 1
    )
    assert report.holdout_leakage["val"]["psms_with_train_edit_neighbor"] == 5
    assert (
        report.holdout_leakage["val"]["peptides_with_train_substring_partner"]
        == 1
    )
    assert (
        report.holdout_leakage["val"]["psms_with_train_substring_partner"] == 4
    )
    assert (
        report.holdout_leakage["test"]["peptides_with_train_edit_neighbor"]
        == 1
    )
    assert (
        report.holdout_leakage["test"]["peptides_with_train_substring_partner"]
        == 1
    )
    assert report.splits["train"].target_peptides == 3
    assert report.splits["train"].unique_canonical_peptides == 3
    assert report.splits["train"].peptide_delta == 0
    assert report.splits["train"].actual_peptide_pct == pytest.approx(50.0)
    assert report.splits["val"].target_peptides == 2
    assert report.splits["val"].unique_canonical_peptides == 2
    assert report.splits["test"].target_peptides == 1
    assert report.splits["test"].unique_canonical_peptides == 1
    assert report.splits["train"].actual_psms == 25
    assert report.splits["val"].actual_psms == 10
    assert report.splits["test"].actual_psms == 7
    assert report.splits["train"].ms1_spectra_written == 8
    assert report.splits["train"].total_spectra_written == 33
    assert report.splits["val"].charge_histogram == {"2": 7, "unknown": 3}

    payload = report.to_dict()
    encoded = json.dumps(payload, allow_nan=False)
    decoded = json.loads(encoded)
    assert decoded["leakage"]["canonical_peptide_overlap"] == 0
    assert decoded["graph"]["edit_edges"] == 3
    assert decoded["graph"]["substring_only_edges"] == 1
    assert decoded["warnings"] == ["synthetic warning"]
    assert decoded["splits"]["train"]["target_peptides"] == 3
    assert decoded["splits"]["val"]["target_peptides"] == 2
    assert decoded["splits"]["test"]["target_peptides"] == 1
    assert "max_cluster_psms" not in decoded["config"]

    text = format_split_report(report)
    assert "Train peptides: 3 " in text
    assert "Validation peptides: 2 " in text
    assert "Test peptides: 1 " in text
    assert "Train PSMs: 25 " in text
    assert "Validation PSMs: 10 " in text
    assert "Test PSMs: 7 " in text
    assert "Canonical peptide overlap: 0" in text
    assert "Cross-split edit edges: 2 / 3 (66.67%)" in text
    assert "Cross-split substring edges: 2 / 2 (100.00%)" in text
    assert "synthetic warning" in text

    # 2-way split with optional defaults renders skipped (target=0).
    t_two = SplitTargets(train=4, val=2, test=0)
    a_two = SplitAssignment(
        peptide_splits=np.asarray([0, 0, 0, 1, 1, 0], dtype=np.int8),
        unannotated_splits=np.empty(0, dtype=np.int8),
        cluster_result=cr,
        targets=t_two,
    )
    r_two = compute_split_report(
        config=SplitConfig.from_args(split_ratios="90,10,0"),
        graph=graph,
        assignment=a_two,
        canonical_lengths=lengths,
        psm_weights=psm_weights,
    )
    assert r_two.splits["test"].output_file is None
    assert "skipped (target=0)" in format_split_report(r_two)
    json.dumps(r_two.to_dict(), allow_nan=False)


def test_chunked_graph_and_cc_match_unchunked(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    peptides = [
        "ACDEFG",
        "ACDEFGH",
        "ACDEFGHK",
        "ACDEFGHR",
        "ACDEFGHKM",
        "ACDEFGHKR",
        "ACDEFGIK",
        "ACDEFGIM",
        "VWYRSTGH",
        "VWYRSTGHK",
        "VWYRSTGHKM",
        "VWYRSTGHR",
        "VWYRSTGI",
        "KMPVWYRS",
        "KMPVWYRSAC",
        "KMPVWYRST",
    ]
    g_ref = build_similarity_graph(
        peptides,
        max_edit_distance=0.25,
        link_substrings=True,
        min_substring_length=6,
        max_exact_bucket=2,
    )
    weights = np.ones(len(peptides), dtype=np.int64)
    targets = SplitTargets(train=12, val=2, test=2)
    c_ref = cluster_peptides(g_ref, weights, targets, seed=42)

    monkeypatch.setattr(splitting_mod, "_VERIFY_CHUNK_SIZE", 3)
    monkeypatch.setattr(splitting_mod, "_CC_EDGE_CHUNK_SIZE", 2)
    g_chk = build_similarity_graph(
        peptides,
        max_edit_distance=0.25,
        link_substrings=True,
        min_substring_length=6,
        max_exact_bucket=2,
    )
    c_chk = cluster_peptides(g_chk, weights, targets, seed=42)

    assert np.array_equal(g_chk.edge_u, g_ref.edge_u)
    assert np.array_equal(g_chk.edge_v, g_ref.edge_v)
    assert np.array_equal(g_chk.edge_kind, g_ref.edge_kind)
    assert np.array_equal(c_chk.cluster_ids, c_ref.cluster_ids)

    # Also verify chunked k > 6 string-verification substring path.
    g_sub_ref = build_similarity_graph(
        peptides,
        max_edit_distance=0.0,
        link_substrings=True,
        min_substring_length=8,
    )
    monkeypatch.setattr(splitting_mod, "_VERIFY_CHUNK_SIZE", 2)
    g_sub_chk = build_similarity_graph(
        peptides,
        max_edit_distance=0.0,
        link_substrings=True,
        min_substring_length=8,
    )
    assert np.array_equal(g_sub_chk.edge_u, g_sub_ref.edge_u)
    assert np.array_equal(g_sub_chk.edge_v, g_sub_ref.edge_v)
    assert np.array_equal(g_sub_chk.edge_kind, g_sub_ref.edge_kind)


def _write_simple_mgf(
    path: Path,
    entries: list[tuple[str, str | None, str | None]],
) -> Path:
    blocks: list[str] = []
    for idx, (title, seq, charge) in enumerate(entries):
        lines = [
            "BEGIN IONS",
            f"TITLE={title}",
            f"PEPMASS={400.0 + idx:.2f}",
        ]
        if charge is not None:
            lines.append(f"CHARGE={charge}")
        if seq is not None:
            lines.append(f"SEQ={seq}")
        lines.append(f"{100.0 + idx:.4f} 50.0")
        lines.append("END IONS")
        blocks.append("\n".join(lines))
    path.write_text("\n\n".join(blocks) + ("\n" if blocks else ""))
    return path


def test_split_mgf_files_disjoint_peptides_and_report(
    tmp_path: Path,
) -> None:
    # Include PTM/charge/I-L/N-D variants, substring, and unannotated.
    mgf_empty = _write_simple_mgf(tmp_path / "00_empty.mgf", [])
    mgf_a = _write_simple_mgf(
        tmp_path / "01_a.mgf",
        [
            ("t1", "PEPTIDEK", "2+"),
            ("t2", "PEPTLDEK", "3+"),
            ("t3", "PEPTM[Oxidation]NEK", "2+"),
            ("t4", "PEPTMDEK", "2+"),
            ("t5", "ACDEFGHK", "2+"),
            ("t6", "ACDEFGHKLMN", "3+"),
        ],
    )
    mgf_b = _write_simple_mgf(
        tmp_path / "02_b.mgf",
        [
            ("t7", "VWYRSGHK", "2+"),
            ("t8", "FGHKMNPQ", "2+"),
            ("t9", "RSTUVWXY", "3+"),
            ("t10", "WWWWWWWW", "2+"),
            ("t11", "YYYYYYYY", "2+"),
            ("t12", None, None),
        ],
    )

    out_dir = tmp_path / "out"
    report_path = out_dir / "split_report.txt"
    stats_path = out_dir / "split_stats.json"
    report = split_mgf_files(
        [mgf_b, mgf_empty, mgf_a],
        out_dir,
        "demo",
        config=SplitConfig.from_args(val_size=2, test_size=2, seed=7),
        report_path=report_path,
        stats_path=stats_path,
    )

    assert report.input_ms1_spectra == 0
    assert report.total_ms2_psms == 12
    assert report.annotated_ms2_psms == 11
    assert report.unannotated_ms2_psms == 1
    assert report.canonical_peptide_overlap == 0
    assert report_path.is_file()
    assert stats_path.is_file()
    stats_json = json.loads(stats_path.read_text(encoding="utf-8"))
    assert stats_json["input"]["total_ms2_psms"] == 12

    seen_by_split: dict[str, set[str]] = {}
    total_written = 0
    for sname in ("train", "val", "test"):
        metrics = report.splits[sname]
        assert metrics.ms1_spectra_written == 0
        assert metrics.source_files_count == 0
        assert metrics.output_file == str(out_dir / f"demo_{sname}.mgf")
        with mgf.MGF(str(out_dir / f"demo_{sname}.mgf")) as reader:
            specs = list(reader)
        assert len(specs) == metrics.actual_psms
        total_written += len(specs)
        seen_by_split[sname] = {
            canonicalize_peptide_sequence(s["params"].get("seq"))
            for s in specs
            if s["params"].get("seq")
        }

    assert total_written == 12
    assert not (seen_by_split["train"] & seen_by_split["val"])
    assert not (seen_by_split["train"] & seen_by_split["test"])
    assert not (seen_by_split["val"] & seen_by_split["test"])

    # Charge histogram totals 8 charge-2, 3 charge-3, and 1 unknown.
    merged_hist: dict[str, int] = {}
    for sname in ("train", "val", "test"):
        for k, v in report.splits[sname].charge_histogram.items():
            merged_hist[k] = merged_hist.get(k, 0) + v
    assert merged_hist == {"2": 8, "3": 3, "unknown": 1}


def test_split_mgf_files_two_way_and_errors(tmp_path: Path) -> None:
    mgf_in = _write_simple_mgf(
        tmp_path / "in.mgf",
        [
            ("s1", "AAAAAAAA", "2+"),
            ("s2", "CCCCCCCC", "2+"),
            ("s3", "DDDDDDDD", "2+"),
            ("s4", "EEEEEEEE", "2+"),
            ("s5", "FFFFFFFF", "2+"),
        ],
    )

    out_two = tmp_path / "two_way"
    rep_two = split_mgf_files(
        [mgf_in],
        out_two,
        "two",
        config=SplitConfig.from_args(val_size=2, test_size=0, seed=1),
    )
    assert (out_two / "two_train.mgf").is_file()
    assert (out_two / "two_val.mgf").is_file()
    assert not (out_two / "two_test.mgf").exists()
    assert rep_two.splits["test"].output_file is None
    assert rep_two.splits["train"].actual_psms == 3
    assert rep_two.splits["val"].actual_psms == 2

    # Single indivisible connected cluster across 2 peptides with val=1
    # leaves one active split empty and emits a warning.
    indiv = _write_simple_mgf(
        tmp_path / "indiv.mgf",
        [("a1", "AAAAAAAA", "2+"), ("a2", "AAAAAAAC", "2+")],
    )
    out_empty_split = tmp_path / "empty_split"
    rep_warn = split_mgf_files(
        [indiv],
        out_empty_split,
        "onepep",
        config=SplitConfig.from_args(
            val_size=1,
            test_size=0,
            max_cluster_fraction=1.0,
            seed=1,
        ),
    )
    assert (out_empty_split / "onepep_val.mgf").is_file()
    assert (out_empty_split / "onepep_val.mgf").stat().st_size == 0
    assert any("empty .mgf file" in w for w in rep_warn.warnings)

    # Error cases: empty inputs, blank prefix, zero annotated spectra,
    # and val+test >= unique peptides even when PSMs exceed it.
    with pytest.raises(ValueError, match="input_paths"):
        split_mgf_files([], tmp_path / "e1", "p")
    with pytest.raises(ValueError, match="output_prefix"):
        split_mgf_files([mgf_in], tmp_path / "e2", "   ")
    unann = _write_simple_mgf(tmp_path / "unann.mgf", [("u1", None, "2+")])
    with pytest.raises(ValueError, match="zero annotated"):
        split_mgf_files([unann], tmp_path / "e3", "p")
    multi_psm_same_pep = _write_simple_mgf(
        tmp_path / "two_peps_ten_psms.mgf",
        [(f"p1_{i}", "AAAAAAAA", "2+") for i in range(5)]
        + [(f"p2_{i}", "CCCCCCCC", "2+") for i in range(5)],
    )
    with pytest.raises(ValueError, match="total_peptides"):
        split_mgf_files(
            [multi_psm_same_pep],
            tmp_path / "e4",
            "p",
            config=SplitConfig.from_args(val_size=2, test_size=0),
        )


def test_split_mgf_targets_count_unique_canonical_peptides_not_psms(
    tmp_path: Path,
) -> None:
    # 10 distant canonical peptides, each with multiple PSMs (skewed:
    # 5 PSMs for first 3 peptides, 3 PSMs for remaining 7 -> 36 total).
    peps = [
        "AAAAAAAA",
        "CCCCCCCC",
        "DDDDDDDD",
        "EEEEEEEE",
        "FFFFFFFF",
        "GGGGGGGG",
        "HHHHHHHH",
        "KKKKKKKK",
        "MMMMMMMM",
        "PPPPPPPP",
    ]
    entries: list[tuple[str, str | None, str | None]] = [
        (f"{pep}_{j}", pep, "2+" if j % 2 == 0 else "3+")
        for idx, pep in enumerate(peps)
        for j in range(5 if idx < 3 else 3)
    ]
    mgf_path = _write_simple_mgf(tmp_path / "multi_psm.mgf", entries)

    # Absolute mode: val=2, test=2 peptides -> train=6 peptides.
    out_abs = tmp_path / "abs"
    rep_abs = split_mgf_files(
        [mgf_path],
        out_abs,
        "abs",
        config=SplitConfig.from_args(val_size=2, test_size=2, seed=42),
    )
    assert rep_abs.unique_canonical_peptides == 10
    assert rep_abs.total_ms2_psms == 36
    assert rep_abs.splits["train"].target_peptides == 6
    assert rep_abs.splits["train"].unique_canonical_peptides == 6
    assert rep_abs.splits["val"].target_peptides == 2
    assert rep_abs.splits["val"].unique_canonical_peptides == 2
    assert rep_abs.splits["test"].target_peptides == 2
    assert rep_abs.splits["test"].unique_canonical_peptides == 2
    assert (
        rep_abs.splits["train"].actual_psms
        + rep_abs.splits["val"].actual_psms
        + rep_abs.splits["test"].actual_psms
        == 36
    )

    # Ratio mode (60/20/20 on 10 peptides -> 6/2/2 peptides despite
    # skewed PSM weights).
    out_rel = tmp_path / "rel"
    rep_rel = split_mgf_files(
        [mgf_path],
        out_rel,
        "rel",
        config=SplitConfig.from_args(split_ratios="60,20,20", seed=42),
    )
    assert rep_rel.splits["train"].unique_canonical_peptides == 6
    assert rep_rel.splits["val"].unique_canonical_peptides == 2
    assert rep_rel.splits["test"].unique_canonical_peptides == 2
