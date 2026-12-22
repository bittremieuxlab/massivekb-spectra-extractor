"""Tests for coupled submodular PSM diversity optimization."""

from __future__ import annotations

import csv
import json
import math
import random
from collections import deque
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.csv as pacsv
import pytest

from massivekb_extractor.filtering import (
    DatasetShiftEntry,
    DiversityWeights,
    FilterCoverageReport,
    PerPeptidoformDiversityStats,
    SourceDistributionStats,
    _iter_column_batches,
    compute_objective,
    filter_psms_tsv,
    format_coverage_report,
    solve_diverse_quotas,
)

_FLOW_EPS = 1e-13


class _FlowEdge:
    """Directed residual edge for exact convex min-cost flow."""

    __slots__ = ("cap", "cost", "rev", "to")

    def __init__(self, to: int, cap: int, cost: float, rev: int) -> None:
        self.to = to
        self.cap = cap
        self.cost = cost
        self.rev = rev


def _solve_exact_convex_min_cost_flow(
    indptr: np.ndarray,
    edge_run_ids: np.ndarray,
    edge_counts: np.ndarray,
    run_to_ds: np.ndarray,
    base_run_counts: np.ndarray,
    base_ds_counts: np.ndarray,
    *,
    max_psms: int,
    weights: DiversityWeights,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Solve coupled log(1 + c) diversity optimization globally.

    Uses successive shortest augmenting paths (SPFA) on the layered
    network ``source -> p -> (p, d) -> (p, r) -> r -> d -> sink`` with
    unit-capacity piecewise-linear convex costs.
    """
    m = len(indptr) - 1
    num_runs = len(run_to_ds)
    num_ds = len(base_ds_counts)

    next_node = 0

    def alloc_node() -> int:
        nonlocal next_node
        idx = next_node
        next_node += 1
        return idx

    source = alloc_node()
    sink = alloc_node()
    pep_nodes = [alloc_node() for _ in range(m)]
    run_nodes = [alloc_node() for _ in range(num_runs)]
    ds_nodes = [alloc_node() for _ in range(num_ds)]

    pd_nodes: dict[tuple[int, int], int] = {}
    pr_edge_meta: list[tuple[int, int, int]] = []
    pd_caps: dict[tuple[int, int], int] = {}
    run_max_extra = [0] * num_runs
    ds_max_extra = [0] * num_ds

    for p in range(m):
        start = int(indptr[p])
        end = int(indptr[p + 1])
        for e in range(start, end):
            r = int(edge_run_ids[e])
            d = int(run_to_ds[r])
            cap = min(int(edge_counts[e]), max_psms)
            if cap <= 0:
                continue
            pd_key = (p, d)
            if pd_key not in pd_nodes:
                pd_nodes[pd_key] = alloc_node()
                pd_caps[pd_key] = 0
            pd_caps[pd_key] = min(max_psms, pd_caps[pd_key] + cap)
            run_max_extra[r] += cap
            ds_max_extra[d] += cap

    graph: list[list[_FlowEdge]] = [[] for _ in range(next_node)]

    def add_edge(u: int, v: int, cap: int, cost: float) -> _FlowEdge:
        fwd = _FlowEdge(v, cap, cost, len(graph[v]))
        bwd = _FlowEdge(u, 0, -cost, len(graph[u]))
        graph[u].append(fwd)
        graph[v].append(bwd)
        return fwd

    for p in range(m):
        add_edge(source, pep_nodes[p], max_psms, 0.0)

    for (p, d), pd_node in pd_nodes.items():
        cap_pd = pd_caps[(p, d)]
        for c in range(cap_pd):
            cost = -weights.u_dataset * math.log1p(1.0 / (c + 1))
            add_edge(pep_nodes[p], pd_node, 1, cost)

    edge_flow_refs: dict[int, list[_FlowEdge]] = {}
    for p in range(m):
        start = int(indptr[p])
        end = int(indptr[p + 1])
        for e in range(start, end):
            r = int(edge_run_ids[e])
            d = int(run_to_ds[r])
            cap = min(int(edge_counts[e]), max_psms)
            if cap <= 0:
                continue
            pd_node = pd_nodes[(p, d)]
            pr_node = alloc_node()
            graph.append([])
            refs: list[_FlowEdge] = []
            for c in range(cap):
                cost = -weights.u_run * math.log1p(1.0 / (c + 1))
                refs.append(add_edge(pd_node, pr_node, 1, cost))
            add_edge(pr_node, run_nodes[r], cap, 0.0)
            edge_flow_refs[e] = refs
            pr_edge_meta.append((e, p, r))

    for r in range(num_runs):
        d = int(run_to_ds[r])
        base_r = int(base_run_counts[r])
        for c in range(run_max_extra[r]):
            cost = -weights.w_run * math.log1p(1.0 / (base_r + c + 1))
            add_edge(run_nodes[r], ds_nodes[d], 1, cost)

    for d in range(num_ds):
        base_d = int(base_ds_counts[d])
        for c in range(ds_max_extra[d]):
            cost = -weights.w_dataset * math.log1p(1.0 / (base_d + c + 1))
            add_edge(ds_nodes[d], sink, 1, cost)

    n_nodes = len(graph)
    total_flow = m * max_psms
    for _ in range(total_flow):
        dist = [math.inf] * n_nodes
        in_queue = [False] * n_nodes
        parent_node = [-1] * n_nodes
        parent_edge = [-1] * n_nodes
        dist[source] = 0.0
        queue: deque[int] = deque([source])
        in_queue[source] = True

        while queue:
            u = queue.popleft()
            in_queue[u] = False
            du = dist[u]
            for ei, edge in enumerate(graph[u]):
                if edge.cap <= 0:
                    continue
                nd = du + edge.cost
                v = edge.to
                if nd < dist[v] - _FLOW_EPS:
                    dist[v] = nd
                    parent_node[v] = u
                    parent_edge[v] = ei
                    if not in_queue[v]:
                        queue.append(v)
                        in_queue[v] = True

        assert math.isfinite(dist[sink])
        v = sink
        while v != source:
            u = parent_node[v]
            ei = parent_edge[v]
            fwd = graph[u][ei]
            fwd.cap -= 1
            graph[v][fwd.rev].cap += 1
            v = u

    quotas = np.zeros(len(edge_run_ids), dtype=np.int32)
    for e, _, _ in pr_edge_meta:
        quotas[e] = sum(1 for ref in edge_flow_refs[e] if ref.cap == 0)

    run_counts = base_run_counts.astype(np.int64, copy=True)
    ds_counts = base_ds_counts.astype(np.int64, copy=True)
    edge_ds_ids = run_to_ds[edge_run_ids]
    np.add.at(run_counts, edge_run_ids, quotas)
    np.add.at(ds_counts, edge_ds_ids, quotas)
    obj = compute_objective(
        ds_counts, run_counts, indptr, edge_ds_ids, quotas, weights
    )
    return quotas, run_counts, ds_counts, obj


def _build_random_topology(
    rng: random.Random,
    *,
    num_peps: int,
    max_psms: int,
) -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
]:
    """Build a skewed multi-dataset CSR topology with baselines."""
    num_mega = rng.randint(1, 2)
    num_rare = rng.randint(2, 5)
    num_ds = num_mega + num_rare

    run_to_ds_list: list[int] = []
    for d in range(num_ds):
        n_runs = rng.randint(3, 5) if d < num_mega else rng.randint(1, 2)
        run_to_ds_list.extend([d] * n_runs)
    run_to_ds = np.array(run_to_ds_list, dtype=np.int32)
    num_runs = len(run_to_ds)

    base_run_counts = np.zeros(num_runs, dtype=np.int64)
    for r in range(num_runs):
        d = int(run_to_ds[r])
        if d < num_mega:
            base_run_counts[r] = rng.randint(0, 20)
        else:
            base_run_counts[r] = rng.randint(0, 2)
    base_ds_counts = np.bincount(
        run_to_ds, weights=base_run_counts, minlength=num_ds
    ).astype(np.int64)

    indptr_list = [0]
    edge_runs_list: list[int] = []
    edge_counts_list: list[int] = []
    for p in range(num_peps):
        if p == 0 and num_peps >= 4:
            chosen = [rng.randrange(num_runs)]
        else:
            deg = rng.randint(2, min(6, num_runs))
            # Bias picks toward mega-dataset runs to mimic real skew.
            pool: list[int] = []
            for r in range(num_runs):
                weight = 3 if int(run_to_ds[r]) < num_mega else 1
                pool.extend([r] * weight)
            chosen_set: set[int] = set()
            while len(chosen_set) < deg:
                chosen_set.add(rng.choice(pool))
            chosen = sorted(chosen_set)

        counts = [rng.randint(1, max_psms + 3) for _ in chosen]
        if sum(counts) < max_psms:
            counts[0] += max_psms - sum(counts)
        edge_runs_list.extend(chosen)
        edge_counts_list.extend(counts)
        indptr_list.append(len(edge_runs_list))

    return (
        np.array(indptr_list, dtype=np.int64),
        np.array(edge_runs_list, dtype=np.int32),
        np.array(edge_counts_list, dtype=np.int32),
        run_to_ds,
        base_run_counts,
        base_ds_counts,
    )


def _random_feasible_objective(
    rng: random.Random,
    indptr: np.ndarray,
    edge_run_ids: np.ndarray,
    edge_counts: np.ndarray,
    run_to_ds: np.ndarray,
    base_run_counts: np.ndarray,
    base_ds_counts: np.ndarray,
    *,
    max_psms: int,
    weights: DiversityWeights,
) -> float:
    """Sample one naive uniform random feasible allocation."""
    quotas = np.zeros(len(edge_run_ids), dtype=np.int32)
    for p in range(len(indptr) - 1):
        start = int(indptr[p])
        end = int(indptr[p + 1])
        pool: list[int] = []
        for e in range(start, end):
            pool.extend([e] * min(int(edge_counts[e]), max_psms))
        for e in rng.sample(pool, max_psms):
            quotas[e] += 1
    run_counts = base_run_counts.astype(np.int64, copy=True)
    ds_counts = base_ds_counts.astype(np.int64, copy=True)
    edge_ds_ids = run_to_ds[edge_run_ids]
    np.add.at(run_counts, edge_run_ids, quotas)
    np.add.at(ds_counts, edge_ds_ids, quotas)
    return compute_objective(
        ds_counts, run_counts, indptr, edge_ds_ids, quotas, weights
    )


def _assert_feasible(
    indptr: np.ndarray,
    edge_run_ids: np.ndarray,
    edge_counts: np.ndarray,
    run_to_ds: np.ndarray,
    base_run_counts: np.ndarray,
    base_ds_counts: np.ndarray,
    max_psms: int,
    quotas: np.ndarray,
    run_counts: np.ndarray,
    ds_counts: np.ndarray,
) -> None:
    """Assert quota bounds, row sums, and total run/dataset counts."""
    assert quotas.dtype == np.int32
    assert run_counts.dtype == np.int64
    assert ds_counts.dtype == np.int64
    assert quotas.shape == edge_counts.shape
    assert np.all(quotas >= 0)
    assert np.all(quotas <= np.minimum(edge_counts, max_psms))
    for p in range(len(indptr) - 1):
        s, e = int(indptr[p]), int(indptr[p + 1])
        assert int(quotas[s:e].sum()) == max_psms

    exp_runs = base_run_counts.astype(np.int64, copy=True)
    exp_ds = base_ds_counts.astype(np.int64, copy=True)
    np.add.at(exp_runs, edge_run_ids, quotas)
    np.add.at(exp_ds, run_to_ds[edge_run_ids], quotas)
    np.testing.assert_array_equal(run_counts, exp_runs)
    np.testing.assert_array_equal(ds_counts, exp_ds)


def test_solver_matches_exact_convex_min_cost_flow_oracle() -> None:
    """Solver hits >=99% of exact optimum across 10x4 instances."""
    weights = DiversityWeights()
    total_solver_obj = 0.0
    total_random_obj = 0.0
    worst_ratio = 1.0

    for topo_idx in range(10):
        for k in (1, 2, 3, 5):
            rng = random.Random(1000 + topo_idx * 17 + k)
            topo = _build_random_topology(
                rng, num_peps=rng.randint(6, 10), max_psms=k
            )
            (
                indptr,
                edge_runs,
                edge_counts,
                run_to_ds,
                base_runs,
                base_ds,
            ) = topo

            res = solve_diverse_quotas(
                indptr,
                edge_runs,
                edge_counts,
                run_to_ds,
                base_runs,
                base_ds,
                max_psms=k,
                seed=42 + topo_idx,
                max_passes=5,
                weights=weights,
            )
            _assert_feasible(
                indptr,
                edge_runs,
                edge_counts,
                run_to_ds,
                base_runs,
                base_ds,
                k,
                res.edge_quotas,
                res.run_counts,
                res.ds_counts,
            )
            assert res.objective_final >= res.objective_after_init - 1e-12
            recomputed = compute_objective(
                res.ds_counts,
                res.run_counts,
                indptr,
                run_to_ds[edge_runs],
                res.edge_quotas,
                weights,
            )
            assert res.objective_final == pytest.approx(
                recomputed, rel=1e-12, abs=1e-12
            )

            _, _, _, exact_obj = _solve_exact_convex_min_cost_flow(
                indptr,
                edge_runs,
                edge_counts,
                run_to_ds,
                base_runs,
                base_ds,
                max_psms=k,
                weights=weights,
            )
            ratio = res.objective_final / exact_obj
            worst_ratio = min(worst_ratio, ratio)
            assert res.objective_final >= 0.99 * exact_obj, (
                f"topo={topo_idx} k={k} ratio={ratio:.6f}"
            )
            assert res.objective_final <= exact_obj + 1e-9

            rand_obj = _random_feasible_objective(
                random.Random(5000 + topo_idx * 17 + k),
                indptr,
                edge_runs,
                edge_counts,
                run_to_ds,
                base_runs,
                base_ds,
                max_psms=k,
                weights=weights,
            )
            total_solver_obj += res.objective_final
            total_random_obj += rand_obj

    assert worst_ratio >= 0.99
    assert total_solver_obj > total_random_obj


def test_solver_k1_fast_path_matches_general_tree_greedy() -> None:
    """k=1 scalar and wide NumPy (>128 deg) paths match general heap."""
    import massivekb_extractor.filtering as filtering_mod

    weights = DiversityWeights()
    num_runs = 200
    run_to_ds = np.array([r // 5 for r in range(num_runs)], dtype=np.int32)
    num_ds = int(np.max(run_to_ds)) + 1
    base_runs = np.zeros(num_runs, dtype=np.int64)
    for r in range(num_runs):
        base_runs[r] = 0 if r % 11 == 0 else (r % 7)
    base_ds = np.bincount(
        run_to_ds, weights=base_runs, minlength=num_ds
    ).astype(np.int64)

    # Peptidoform 0: wide (deg=180 > 128) with a zero-count edge.
    # Peptidoform 1: narrow (deg=4 <= 128) with exact ties.
    # Peptidoform 2: narrow (deg=3 <= 128).
    wide_runs = np.arange(180, dtype=np.int32)
    wide_counts = np.full(180, 2, dtype=np.int32)
    wide_counts[0] = 0
    narrow1_runs = np.array([0, 5, 10, 15], dtype=np.int32)
    narrow1_counts = np.array([3, 3, 3, 3], dtype=np.int32)
    narrow2_runs = np.array([22, 33, 44], dtype=np.int32)
    narrow2_counts = np.array([1, 2, 1], dtype=np.int32)

    edge_runs = np.concatenate([wide_runs, narrow1_runs, narrow2_runs])
    edge_counts = np.concatenate([wide_counts, narrow1_counts, narrow2_counts])
    indptr = np.array([0, 180, 184, 187], dtype=np.int64)

    res_fast = solve_diverse_quotas(
        indptr,
        edge_runs,
        edge_counts,
        run_to_ds,
        base_runs,
        base_ds,
        max_psms=1,
        seed=99,
        max_passes=3,
        weights=weights,
    )
    assert res_fast.edge_quotas[0] == 0

    # Compare directly against the general heap helper on identical
    # inputs, ordering, and tie-breakers.
    edge_ds = run_to_ds[edge_runs]
    edge_peps = np.repeat(np.arange(3, dtype=np.int64), np.diff(indptr))
    edge_ties = filtering_mod._splitmix64_ties(99, edge_peps, edge_runs)
    c_r = base_runs.copy()
    c_d = base_ds.copy()
    gain_r = weights.w_run * np.log1p(1.0 / (c_r.astype(np.float64) + 1.0))
    gain_d = weights.w_dataset * np.log1p(1.0 / (c_d.astype(np.float64) + 1.0))
    local_d = [weights.u_dataset * math.log1p(1.0 / (c + 1)) for c in range(2)]
    local_r = [weights.u_run * math.log1p(1.0 / (c + 1)) for c in range(2)]
    order = filtering_mod._active_pass1_order(
        indptr, edge_ds, edge_counts, np.array([0, 1, 2], dtype=np.int64)
    )
    general_quotas = np.zeros(len(edge_runs), dtype=np.int32)
    for p in order:
        s, e = int(indptr[p]), int(indptr[p + 1])
        alloc = filtering_mod._solve_pep_general(
            s,
            e,
            1,
            edge_runs,
            edge_ds,
            edge_counts,
            edge_ties,
            c_r,
            c_d,
            gain_r,
            gain_d,
            weights.w_run,
            weights.w_dataset,
            local_r,
            local_d,
        )
        for edge_idx, q in alloc:
            general_quotas[edge_idx] = q

    np.testing.assert_array_equal(res_fast.edge_quotas, general_quotas)
    np.testing.assert_array_equal(res_fast.run_counts, c_r)
    np.testing.assert_array_equal(res_fast.ds_counts, c_d)


def test_solver_prefolds_single_run_peptidoforms_into_baseline() -> None:
    """20 deg=1 peps in dataset A push active pep (A vs B) into B."""
    # Dataset A has run 0, Dataset B has run 1.
    run_to_ds = np.array([0, 1], dtype=np.int32)
    base_runs = np.zeros(2, dtype=np.int64)
    base_ds = np.zeros(2, dtype=np.int64)

    indptr_list = [0]
    edge_runs_list: list[int] = []
    edge_counts_list: list[int] = []
    # Put active multi-dataset peptidoform FIRST (index 0) to confirm
    # single-run pre-folding happens BEFORE Pass 1 ordering/solving.
    edge_runs_list.extend([0, 1])
    edge_counts_list.extend([5, 5])
    indptr_list.append(len(edge_runs_list))

    for _ in range(20):
        edge_runs_list.append(0)
        edge_counts_list.append(3)
        indptr_list.append(len(edge_runs_list))

    indptr = np.array(indptr_list, dtype=np.int64)
    edge_runs = np.array(edge_runs_list, dtype=np.int32)
    edge_counts = np.array(edge_counts_list, dtype=np.int32)

    res = solve_diverse_quotas(
        indptr,
        edge_runs,
        edge_counts,
        run_to_ds,
        base_runs,
        base_ds,
        max_psms=1,
        seed=42,
    )
    # Active peptidoform 0 must pick run 1 (Dataset B).
    assert res.edge_quotas[0] == 0
    assert res.edge_quotas[1] == 1
    # All 20 single-run peptidoforms get quota 1 on run 0 (Dataset A).
    assert np.all(res.edge_quotas[2:] == 1)
    np.testing.assert_array_equal(res.run_counts, np.array([20, 1]))
    np.testing.assert_array_equal(res.ds_counts, np.array([20, 1]))


def test_solver_determinism_seed_sensitivity_and_monotone_convergence() -> (
    None
):
    """Determinism, unbiased tie-breaking, convergence, empty M==0."""
    run_to_ds = np.array([0, 1, 2, 3, 4], dtype=np.int32)
    base_runs = np.zeros(5, dtype=np.int64)
    base_ds = np.zeros(5, dtype=np.int64)
    indptr = np.array([0, 5], dtype=np.int64)
    edge_runs = np.array([0, 1, 2, 3, 4], dtype=np.int32)
    edge_counts = np.array([10, 10, 10, 10, 10], dtype=np.int32)

    r1 = solve_diverse_quotas(
        indptr,
        edge_runs,
        edge_counts,
        run_to_ds,
        base_runs,
        base_ds,
        max_psms=1,
        seed=123,
        max_passes=4,
    )
    r2 = solve_diverse_quotas(
        indptr,
        edge_runs,
        edge_counts,
        run_to_ds,
        base_runs,
        base_ds,
        max_psms=1,
        seed=123,
        max_passes=4,
    )
    np.testing.assert_array_equal(r1.edge_quotas, r2.edge_quotas)
    assert r1.passes_completed <= 4
    assert r1.converged is True

    winners = set()
    for seed in range(40):
        rs = solve_diverse_quotas(
            indptr,
            edge_runs,
            edge_counts,
            run_to_ds,
            base_runs,
            base_ds,
            max_psms=1,
            seed=seed,
            max_passes=3,
        )
        winners.add(int(np.argmax(rs.edge_quotas)))
    assert len(winners) >= 3
    assert winners != {0}

    # Empty over-cap graph (M == 0) returns zero-length quotas.
    b_runs = np.array([3, 7], dtype=np.int64)
    b_ds = np.array([10], dtype=np.int64)
    r_empty = solve_diverse_quotas(
        np.array([0], dtype=np.int64),
        np.zeros(0, dtype=np.int32),
        np.zeros(0, dtype=np.int32),
        np.array([0, 0], dtype=np.int32),
        b_runs,
        b_ds,
        max_psms=1,
        seed=42,
    )
    assert r_empty.edge_quotas.shape == (0,)
    assert r_empty.edge_quotas.dtype == np.int32
    np.testing.assert_array_equal(r_empty.run_counts, b_runs)
    np.testing.assert_array_equal(r_empty.ds_counts, b_ds)
    assert r_empty.passes_completed == 0
    assert r_empty.converged is True
    assert r_empty.objective_after_init == pytest.approx(
        r_empty.objective_final
    )

    # All-single-run graph folds cleanly with 0 active passes.
    r_single = solve_diverse_quotas(
        np.array([0, 1, 2], dtype=np.int64),
        np.array([0, 1], dtype=np.int32),
        np.array([4, 5], dtype=np.int32),
        np.array([0, 0], dtype=np.int32),
        b_runs,
        b_ds,
        max_psms=2,
    )
    np.testing.assert_array_equal(
        r_single.edge_quotas, np.array([2, 2], dtype=np.int32)
    )
    np.testing.assert_array_equal(r_single.run_counts, np.array([5, 9]))
    np.testing.assert_array_equal(r_single.ds_counts, np.array([14]))
    assert r_single.passes_completed == 0
    assert r_single.converged is True

    # max_passes=1 runs initialization only (converged=False).
    r_one_pass = solve_diverse_quotas(
        indptr,
        edge_runs,
        edge_counts,
        run_to_ds,
        base_runs,
        base_ds,
        max_psms=2,
        seed=7,
        max_passes=1,
    )
    assert r_one_pass.passes_completed == 1
    assert r_one_pass.converged is False
    assert r_one_pass.objective_final == r_one_pass.objective_after_init


def test_solver_prioritizes_dataset_coverage_over_run_coverage() -> None:
    """For k=2, Dataset A (2 runs) and B (1 run) split 1 from A, 1 B."""
    run_to_ds = np.array([0, 0, 1], dtype=np.int32)
    indptr = np.array([0, 3], dtype=np.int64)
    edge_runs = np.array([0, 1, 2], dtype=np.int32)
    edge_counts = np.array([5, 5, 5], dtype=np.int32)
    base_runs = np.zeros(3, dtype=np.int64)
    base_ds = np.zeros(2, dtype=np.int64)

    res = solve_diverse_quotas(
        indptr,
        edge_runs,
        edge_counts,
        run_to_ds,
        base_runs,
        base_ds,
        max_psms=2,
        seed=42,
    )
    assert int(res.ds_counts[0]) == 1
    assert int(res.ds_counts[1]) == 1
    assert int(res.edge_quotas[2]) == 1
    assert int(res.edge_quotas[0] + res.edge_quotas[1]) == 1


def test_compute_objective_groups_interleaved_dataset_edges() -> None:
    """Non-adjacent runs in the same dataset sum into local c_{p,d}."""
    w = DiversityWeights(w_dataset=1.0, w_run=0.0, u_dataset=3.0, u_run=2.0)
    indptr = np.array([0, 3], dtype=np.int64)
    edge_ds = np.array([0, 1, 0], dtype=np.int32)
    quotas = np.array([1, 2, 3], dtype=np.int32)
    ds_counts = np.array([4, 2], dtype=np.int64)
    run_counts = np.array([1, 2, 3], dtype=np.int64)
    expected = (
        1.0 * (math.log1p(4) + math.log1p(2))
        + 3.0 * (math.log1p(4) + math.log1p(2))
        + 2.0 * (math.log1p(1) + math.log1p(2) + math.log1p(3))
    )
    got = compute_objective(ds_counts, run_counts, indptr, edge_ds, quotas, w)
    assert got == pytest.approx(expected, rel=1e-12, abs=1e-12)


def test_validation_and_input_immutability() -> None:
    """Invalid inputs raise ValueError; caller arrays stay unchanged."""
    with pytest.raises(ValueError, match="finite"):
        DiversityWeights(w_dataset=math.nan)
    with pytest.raises(ValueError, match="non-negative"):
        DiversityWeights(w_run=-0.1)
    with pytest.raises(ValueError, match="positive"):
        DiversityWeights(w_dataset=0.0, w_run=0.0, u_dataset=0.0, u_run=0.0)

    indptr = np.array([0, 2], dtype=np.int64)
    edge_runs = np.array([0, 1], dtype=np.int32)
    edge_counts = np.array([2, 2], dtype=np.int32)
    run_to_ds = np.array([0, 1], dtype=np.int32)
    base_runs = np.array([1, 0], dtype=np.int64)
    base_ds = np.array([1, 0], dtype=np.int64)
    for arr in (
        indptr,
        edge_runs,
        edge_counts,
        run_to_ds,
        base_runs,
        base_ds,
    ):
        arr.flags.writeable = False

    res = solve_diverse_quotas(
        indptr,
        edge_runs,
        edge_counts,
        run_to_ds,
        base_runs,
        base_ds,
        max_psms=2,
        seed=-5,
    )
    assert int(res.edge_quotas.sum()) == 2

    with pytest.raises(ValueError, match="max_psms"):
        solve_diverse_quotas(
            indptr,
            edge_runs,
            edge_counts,
            run_to_ds,
            base_runs,
            base_ds,
            max_psms=0,
        )
    with pytest.raises(ValueError, match="max_psms"):
        solve_diverse_quotas(
            indptr,
            edge_runs,
            edge_counts,
            run_to_ds,
            base_runs,
            base_ds,
            max_psms=True,
        )
    with pytest.raises(ValueError, match="max_passes"):
        solve_diverse_quotas(
            indptr,
            edge_runs,
            edge_counts,
            run_to_ds,
            base_runs,
            base_ds,
            max_psms=1,
            max_passes=0,
        )
    with pytest.raises(ValueError, match="edge_counts"):
        solve_diverse_quotas(
            indptr,
            edge_runs,
            np.array([1, 1], dtype=np.int32),
            run_to_ds,
            base_runs,
            base_ds,
            max_psms=3,
        )
    with pytest.raises(ValueError, match="indptr"):
        solve_diverse_quotas(
            np.array([1, 2], dtype=np.int64),
            edge_runs,
            edge_counts,
            run_to_ds,
            base_runs,
            base_ds,
            max_psms=1,
        )
    with pytest.raises(ValueError, match="edge_run_ids"):
        solve_diverse_quotas(
            indptr,
            np.array([0, 9], dtype=np.int32),
            edge_counts,
            run_to_ds,
            base_runs,
            base_ds,
            max_psms=1,
        )


def test_k1_staircase_tie_break_matches_all_code_paths() -> None:
    """Scalar k=1 matches vectorized and heap on near-tie staircases."""
    import massivekb_extractor.filtering as filtering_mod

    # 3-edge counterexample: e=0 (1.0, tie=100), e=1 (+6e-13, tie=10),
    # e=2 (+1.2e-12, tie=5). Exact winner within 1e-12 of max is e=1.
    cases = [
        (
            np.array([1.0, 1.0 + 6e-13, 1.0 + 1.2e-12], dtype=np.float64),
            np.array([100, 10, 5], dtype=np.uint64),
            1,
        ),
        # 128-edge staircase stepping by 0.9e-12 with descending ties.
        # Only edges 126 (1.134e-10) and 127 (1.143e-10, max) lie
        # within 1e-12.
        (
            1.0 + np.arange(128, dtype=np.float64) * 9e-13,
            np.arange(1000, 1000 - 128, -1, dtype=np.uint64),
            126,
        ),
    ]

    for scores, ties, expected_edge in cases:
        deg = scores.size
        edge_runs = np.arange(deg, dtype=np.int32)
        edge_ds = np.zeros(deg, dtype=np.int32)
        edge_counts = np.ones(deg, dtype=np.int32)
        gain_d = np.zeros(1, dtype=np.float64)
        gain_r = scores.copy()

        scalar_edge = filtering_mod._select_best_k1_edge(
            0,
            deg,
            edge_runs,
            edge_ds,
            edge_counts,
            ties,
            gain_r,
            gain_d,
            memoryview(edge_runs),
            memoryview(edge_ds),
            memoryview(edge_counts),
            memoryview(ties),
            memoryview(gain_r),
            memoryview(gain_d),
        )

        # Pad to deg=129 with zero-count edges to exercise NumPy branch.
        pad = 129 - deg
        v_runs = np.arange(129, dtype=np.int32)
        v_ds = np.zeros(129, dtype=np.int32)
        v_counts = np.concatenate([edge_counts, np.zeros(pad, dtype=np.int32)])
        v_ties = np.concatenate([ties, np.zeros(pad, dtype=np.uint64)])
        v_gain_r = np.concatenate([scores, np.zeros(pad, dtype=np.float64)])

        vec_edge = filtering_mod._select_best_k1_edge(
            0,
            129,
            v_runs,
            v_ds,
            v_counts,
            v_ties,
            v_gain_r,
            gain_d,
            memoryview(v_runs),
            memoryview(v_ds),
            memoryview(v_counts),
            memoryview(v_ties),
            memoryview(v_gain_r),
            memoryview(gain_d),
        )

        c_r = np.zeros(deg, dtype=np.int64)
        c_d = np.zeros(1, dtype=np.int64)
        heap_gain_r = scores.copy()
        heap_gain_d = np.zeros(1, dtype=np.float64)
        heap_alloc = filtering_mod._solve_pep_general(
            0,
            deg,
            1,
            edge_runs,
            edge_ds,
            edge_counts,
            ties,
            c_r,
            c_d,
            heap_gain_r,
            heap_gain_d,
            0.0,
            0.0,
            [0.0, 0.0],
            [0.0, 0.0],
        )
        assert len(heap_alloc) == 1
        heap_edge = heap_alloc[0][0]

        assert scalar_edge == expected_edge
        assert vec_edge == expected_edge
        assert heap_edge == expected_edge


def _write_tsv(path: Path, header: list[str], rows: list[list[str]]) -> None:
    """Write a tab-separated file with LF line endings."""
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, delimiter="\t", lineterminator="\n")
        writer.writerow(header)
        writer.writerows(rows)


def _read_tsv(path: Path) -> tuple[list[str], list[list[str]]]:
    """Read header and rows from a tab-separated file."""
    csv.field_size_limit(64 * 1024 * 1024)
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.reader(handle, delimiter="\t")
        header = next(reader)
        rows = list(reader)
    return header, rows


def test_filter_psms_tsv_caps_converts_proforma_and_reports_coverage(
    tmp_path: Path,
) -> None:
    """Filter skewed TSV, convert ProForma, and verify report stats."""
    header = ["filename", "scan", "annotation", "charge", "score", "protein"]
    rows: list[list[str]] = []

    # Mega-dataset A (3 runs) dominates 20 PSMs of z=2 ion.
    for i in range(20):
        run_idx = i % 3
        rows.append(
            [
                f"MSV000080001/ccms_peak/a_run{run_idx}.mzML",
                str(100 + i),
                "C+57.021M+15.995K",
                "2",
                f"0.{10 + i}",
                "PROT_A",
            ]
        )

    # Rare datasets B and C each have 1-2 PSMs of the same ion.
    rows.append(
        [
            "MSV000080002/ccms_peak/b_run0.mzML",
            "201",
            "C+57.021M+15.995K",
            "2",
            "0.95",
            "PROT_B",
        ]
    )
    rows.extend(
        [
            [
                "MSV000080003/ccms_peak/c_run0.mzML",
                "301",
                "C+57.021M+15.995K",
                "2",
                "0.91",
                "PROT_C",
            ],
            [
                "MSV000080003/ccms_peak/c_run0.mzML",
                "302",
                "C+57.021M+15.995K",
                "2",
                "0.92",
                "PROT_C",
            ],
        ]
    )

    # Same sequence at z=3 must be capped independently of z=2.
    rows.extend(
        [
            f"MSV000080001/ccms_peak/a_run{i % 2}.mzML",
            str(400 + i),
            "C+57.021M+15.995K",
            "3",
            f"0.8{i}",
            "PROT_Z3",
        ]
        for i in range(4)
    )

    # Mandatory peptidoform (count == 1 <= k=2) must always be retained.
    rows.append(
        [
            "MSV000080001/ccms_peak/a_run0.mzML",
            "501",
            "+42.011PEPTIDE",
            "2",
            "0.99",
            "PROT_MAND",
        ]
    )

    src = tmp_path / "input.tsv"
    out = tmp_path / "filtered.tsv"
    report_txt = tmp_path / "source_coverage_report.txt"
    stats_json = tmp_path / "source_coverage_stats.json"
    _write_tsv(src, header, rows)

    report = filter_psms_tsv(
        src,
        out,
        max_psms_per_peptidoform=2,
        seed=42,
        max_passes=3,
        report_path=report_txt,
        stats_json_path=stats_json,
    )

    assert isinstance(report, FilterCoverageReport)
    assert isinstance(report.datasets_before, SourceDistributionStats)
    assert isinstance(
        report.per_peptidoform_diversity, PerPeptidoformDiversityStats
    )
    assert all(isinstance(e, DatasetShiftEntry) for e in report.top_datasets)

    out_header, out_rows = _read_tsv(out)
    assert out_header == header
    assert len(out_rows) == 5

    # Check ProForma conversion, per-charge caps, and extra columns.
    z2_rows = [
        r
        for r in out_rows
        if r[2] == "C[Carbamidomethyl]M[Oxidation]K" and r[3] == "2"
    ]
    z3_rows = [
        r
        for r in out_rows
        if r[2] == "C[Carbamidomethyl]M[Oxidation]K" and r[3] == "3"
    ]
    mand_rows = [r for r in out_rows if r[2] == "[Acetyl]-PEPTIDE"]
    assert len(z2_rows) == 2
    assert len(z3_rows) == 2
    assert len(mand_rows) == 1
    assert mand_rows[0][5] == "PROT_MAND"

    z2_datasets = {r[0].split("/")[0] for r in z2_rows}
    assert z2_datasets == {"MSV000080002", "MSV000080003"}

    assert report.psms_before == 28
    assert report.psms_after == 5
    assert report.unique_peptidoform_ions == 3
    assert report.uncapped_peptidoform_ions == 1
    assert report.capped_peptidoform_ions == 2
    assert report.unkeyed_psms == 0
    assert report.psm_retention_pct == pytest.approx(100.0 * 5 / 28)
    assert report.datasets_after.coverage_pct == 100.0
    assert (
        report.datasets_after.gini_coefficient
        < report.datasets_before.gini_coefficient
    )
    assert (
        report.datasets_after.effective_count
        > report.datasets_before.effective_count
    )
    assert report.per_peptidoform_diversity.capped_peptidoforms == 2
    assert report.per_peptidoform_diversity.dataset_saturation_pct == 100.0
    assert report.per_peptidoform_diversity.run_saturation_pct == 100.0
    assert report.top_datasets[0].dataset_id == "MSV000080001"

    parsed = json.loads(stats_json.read_text(encoding="utf-8"))
    round_trip = json.dumps(parsed, allow_nan=False)
    assert parsed == report.to_dict()
    assert json.loads(round_trip)["psms_after"] == 5

    text = report_txt.read_text(encoding="utf-8")
    assert text == format_coverage_report(report)
    assert "MSV000080001" in text
    assert "MSV000080002" in text
    assert "MSV000080003" in text
    assert "Gini" in text


def test_filter_psms_tsv_pyarrow_and_csv_fallback_produce_identical_output(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Wide/quoted/ragged fallback works; clean TSV matches exact."""
    header = ["filename", "scan", "annotation", "charge", "protein"]
    wide_prot = "P" * 160_000
    ragged_src = tmp_path / "ragged.tsv"
    ragged_out = tmp_path / "ragged_out.tsv"
    ragged_json = tmp_path / "ragged_stats.json"
    with ragged_src.open("w", encoding="utf-8", newline="") as handle:
        handle.write("\t".join(header) + "\n")
        handle.write(
            f"MSV000080001/ccms_peak/r1.mzML\t1\tM+15.995K\t2\t{wide_prot}\n"
        )
        handle.write(
            'MSV000080002/ccms_peak/r2.mzML\t2\tM+15.995K\t2\t"a\t""b"""\n'
        )
        # Ragged short row (missing annotation, charge, protein).
        handle.write("MSV000080003/ccms_peak/r3.mzML\t3\n")

    ragged_report = filter_psms_tsv(
        ragged_src,
        ragged_out,
        max_psms_per_peptidoform=1,
        seed=7,
        stats_json_path=ragged_json,
    )
    out_header, out_rows = _read_tsv(ragged_out)
    assert out_header == header
    assert len(out_rows) == 2
    assert ragged_report.psms_before == 3
    assert ragged_report.psms_after == 2
    assert ragged_report.unkeyed_psms == 1
    assert any(r == ["MSV000080003/ccms_peak/r3.mzML", "3"] for r in out_rows)
    json.dumps(
        json.loads(ragged_json.read_text(encoding="utf-8")), allow_nan=False
    )

    # Compare PyArrow backend vs forced csv.reader fallback on a clean
    # TSV and confirm byte-for-byte identical outputs and JSON stats.
    clean_src = tmp_path / "clean.tsv"
    clean_rows = [
        [
            f"MSV00008000{(i % 3) + 1}/ccms_peak/r{i % 5}.mzML",
            str(i),
            "C+57.021PEPTIDE" if i % 2 == 0 else "M+15.995K",
            "2" if i % 3 else "NA",
            f"PROT_{i}",
        ]
        for i in range(60)
    ]
    clean_rows.append(
        ["MSV000080001/ccms_peak/r0.mzML", "999", "", "2", "UNKEYED"]
    )
    _write_tsv(clean_src, header, clean_rows)

    arrow_batches = list(_iter_column_batches(clean_src, header[:4]))
    csv_batches = list(
        _iter_column_batches(clean_src, header[:4], force_csv=True)
    )
    assert len(arrow_batches) >= 1
    assert isinstance(arrow_batches[0][0], pa.Array)
    assert len(csv_batches) >= 1
    assert isinstance(csv_batches[0][0], list)

    out_arrow = tmp_path / "out_arrow.tsv"
    json_arrow = tmp_path / "stats_arrow.json"
    rep_arrow = filter_psms_tsv(
        clean_src,
        out_arrow,
        max_psms_per_peptidoform=2,
        seed=19,
        stats_json_path=json_arrow,
    )

    def _boom(*_args: object, **_kwargs: object) -> object:
        raise pa.ArrowInvalid("forced fallback")

    monkeypatch.setattr(pacsv, "open_csv", _boom)

    out_csv = tmp_path / "out_csv.tsv"
    json_csv = tmp_path / "stats_csv.json"
    rep_csv = filter_psms_tsv(
        clean_src,
        out_csv,
        max_psms_per_peptidoform=2,
        seed=19,
        stats_json_path=json_csv,
    )

    assert out_arrow.read_bytes() == out_csv.read_bytes()
    assert json_arrow.read_bytes() == json_csv.read_bytes()
    assert rep_arrow.to_dict() == rep_csv.to_dict()


def test_filter_psms_tsv_handles_unkeyed_missing_charge_negative_charge_and_empty_filename(  # noqa: E501
    tmp_path: Path,
) -> None:
    """Unkeyed, NA charge, negative charge, and empty filename cases."""
    header = ["filename", "scan", "annotation", "charge"]
    rows = [
        # Empty filename rows must be skipped.
        ["", "1", "PEPTIDE", "2"],
        ["   ", "2", "PEPTIDE", "2"],
        # Empty/whitespace annotation rows kept untouched as unkeyed.
        ["MSV000080001/ccms_peak/r1.mzML", "3", "", "2"],
        ["MSV000080001/ccms_peak/r1.mzML", "4", "   ", "2"],
        # Missing/NA charge capped together under (proforma, None).
        ["MSV000080001/ccms_peak/r1.mzML", "5", "M+15.995K", ""],
        ["MSV000080002/ccms_peak/r2.mzML", "6", "M+15.995K", "NA"],
        # Negative notations "-2" and "2-" group together under -2.
        ["MSV000080001/ccms_peak/r1.mzML", "7", "PEPTIDE", "-2"],
        ["MSV000080002/ccms_peak/r2.mzML", "8", "PEPTIDE", "2-"],
        # Positive notations "2", "2+", "2.0" group together under +2.
        ["MSV000080001/ccms_peak/r1.mzML", "9", "PEPTIDE", "2"],
        ["MSV000080002/ccms_peak/r2.mzML", "10", "PEPTIDE", "2+"],
        ["MSV000080003/ccms_peak/r3.mzML", "11", "PEPTIDE", "2.0"],
    ]
    src = tmp_path / "edge.tsv"
    out = tmp_path / "edge_out.tsv"
    _write_tsv(src, header, rows)

    report = filter_psms_tsv(src, out, max_psms_per_peptidoform=1, seed=11)
    _, out_rows = _read_tsv(out)

    assert report.psms_before == 9
    assert report.unkeyed_psms == 2
    assert report.unique_peptidoform_ions == 3
    assert report.capped_peptidoform_ions == 3
    assert report.psms_after == 5
    assert len(out_rows) == 5

    # Both unkeyed rows remain verbatim (including whitespace).
    unkeyed_out = [r for r in out_rows if r[1] in {"3", "4"}]
    assert unkeyed_out == [
        ["MSV000080001/ccms_peak/r1.mzML", "3", "", "2"],
        ["MSV000080001/ccms_peak/r1.mzML", "4", "   ", "2"],
    ]
    # Keep 1 row each for (M[Oxidation]K, None), (PEPTIDE, -2), and +2.
    assert sum(1 for r in out_rows if r[1] in {"5", "6"}) == 1
    assert sum(1 for r in out_rows if r[1] in {"7", "8"}) == 1
    assert sum(1 for r in out_rows if r[1] in {"9", "10", "11"}) == 1


def test_filter_psms_tsv_degenerate_inputs_and_fast_paths(
    tmp_path: Path,
) -> None:
    """Empty TSV, M==0 fast path, single source, and missing columns."""
    header = ["filename", "scan", "annotation", "charge"]

    # 1. Header-only empty TSV.
    empty_src = tmp_path / "empty.tsv"
    empty_out = tmp_path / "empty_out.tsv"
    empty_json = tmp_path / "empty_stats.json"
    _write_tsv(empty_src, header, [])
    empty_rep = filter_psms_tsv(
        empty_src,
        empty_out,
        max_psms_per_peptidoform=1,
        stats_json_path=empty_json,
    )
    assert empty_rep.psms_before == 0
    assert empty_rep.psms_after == 0
    assert empty_rep.datasets_before.gini_coefficient == 0.0
    assert empty_rep.datasets_before.normalized_entropy == 0.0
    assert empty_rep.per_peptidoform_diversity.capped_peptidoforms == 0
    assert json.dumps(empty_rep.to_dict(), allow_nan=False)
    out_h, out_r = _read_tsv(empty_out)
    assert out_h == header
    assert out_r == []

    # 2. M == 0 fast path (all <= k) still converts ProForma.
    m0_src = tmp_path / "m0.tsv"
    m0_out = tmp_path / "m0_out.tsv"
    _write_tsv(
        m0_src,
        header,
        [
            ["MSV000080001/ccms_peak/r1.mzML", "1", "C+57.021K", "2"],
            ["MSV000080002/ccms_peak/r2.mzML", "2", "M+15.995R", "3"],
        ],
    )
    m0_rep = filter_psms_tsv(m0_src, m0_out, max_psms_per_peptidoform=2)
    _, m0_rows = _read_tsv(m0_out)
    assert [r[2] for r in m0_rows] == ["C[Carbamidomethyl]K", "M[Oxidation]R"]
    assert m0_rep.psms_before == m0_rep.psms_after == 2
    assert m0_rep.capped_peptidoform_ions == 0
    assert m0_rep.datasets_after.coverage_pct == 100.0
    assert m0_rep.per_peptidoform_diversity.capped_peptidoforms == 0
    assert m0_rep.per_peptidoform_diversity.dataset_saturation_pct == 0.0

    # 3. Single dataset / single run: entropy=1.0, gini=0.0.
    one_src = tmp_path / "one.tsv"
    one_out = tmp_path / "one_out.tsv"
    _write_tsv(
        one_src,
        header,
        [
            ["MSV000080001/ccms_peak/only.mzML", "1", "PEPTIDE", "2"],
            ["MSV000080001/ccms_peak/only.mzML", "2", "PEPTIDE", "2"],
        ],
    )
    one_rep = filter_psms_tsv(one_src, one_out, max_psms_per_peptidoform=1)
    assert one_rep.datasets_after.normalized_entropy == pytest.approx(1.0)
    assert one_rep.datasets_after.gini_coefficient == pytest.approx(0.0)
    assert one_rep.runs_after.normalized_entropy == pytest.approx(1.0)
    assert one_rep.runs_after.gini_coefficient == pytest.approx(0.0)

    # 4. Missing or empty required columns fail fast with a hint.
    no_ann = tmp_path / "no_ann.tsv"
    _write_tsv(no_ann, ["filename", "scan", "charge"], [])
    with pytest.raises(ValueError, match="max_psms_per_peptidoform"):
        filter_psms_tsv(no_ann, tmp_path / "x1.tsv")

    no_chg = tmp_path / "no_chg.tsv"
    _write_tsv(no_chg, ["filename", "scan", "annotation"], [])
    with pytest.raises(ValueError, match="max_psms_per_peptidoform"):
        filter_psms_tsv(no_chg, tmp_path / "x2.tsv")

    with pytest.raises(ValueError, match="max_psms_per_peptidoform"):
        filter_psms_tsv(one_src, tmp_path / "x3.tsv", annotation_column="")

    with pytest.raises(ValueError, match="max_psms_per_peptidoform"):
        filter_psms_tsv(one_src, tmp_path / "x4.tsv", charge_column="   ")


def test_filter_psms_tsv_k1_exact_deterministic_sampling(
    tmp_path: Path,
) -> None:
    """k=1 picks 1 scan deterministically and varies across seeds."""
    header = ["filename", "scan", "annotation", "charge"]
    rows = [
        ["MSV000080001/ccms_peak/r1.mzML", str(scan), "PEPTIDE", "2"]
        for scan in range(1, 51)
    ]
    src = tmp_path / "k1.tsv"
    _write_tsv(src, header, rows)

    out_a1 = tmp_path / "a1.tsv"
    out_a2 = tmp_path / "a2.tsv"
    filter_psms_tsv(src, out_a1, max_psms_per_peptidoform=1, seed=42)
    filter_psms_tsv(src, out_a2, max_psms_per_peptidoform=1, seed=42)
    assert out_a1.read_bytes() == out_a2.read_bytes()

    selected_scans: set[str] = set()
    for seed in range(25):
        out_s = tmp_path / f"s_{seed}.tsv"
        filter_psms_tsv(src, out_s, max_psms_per_peptidoform=1, seed=seed)
        _, out_rows = _read_tsv(out_s)
        assert len(out_rows) == 1
        selected_scans.add(out_rows[0][1])

    assert len(selected_scans) >= 5


def test_filter_psms_tsv_k3_algorithm_s_exact_deterministic(
    tmp_path: Path,
) -> None:
    """k=3 Algorithm S keeps exact quota > 1 per seed."""
    header = ["filename", "scan", "annotation", "charge"]
    rows = [
        ["MSV000080001/ccms_peak/r1.mzML", str(scan), "PEPTIDE", "2"]
        for scan in range(1, 31)
    ]
    src = tmp_path / "k3.tsv"
    _write_tsv(src, header, rows)

    out_1 = tmp_path / "k3_1.tsv"
    out_2 = tmp_path / "k3_2.tsv"
    filter_psms_tsv(src, out_1, max_psms_per_peptidoform=3, seed=42)
    filter_psms_tsv(src, out_2, max_psms_per_peptidoform=3, seed=42)
    assert out_1.read_bytes() == out_2.read_bytes()

    subsets: set[tuple[str, ...]] = set()
    for seed in range(15):
        out_s = tmp_path / f"k3_s{seed}.tsv"
        filter_psms_tsv(src, out_s, max_psms_per_peptidoform=3, seed=seed)
        _, out_rows = _read_tsv(out_s)
        assert len(out_rows) == 3
        scans = tuple(r[1] for r in out_rows)
        assert len(set(scans)) == 3
        subsets.add(scans)

    assert len(subsets) >= 5


def test_scan_pass1b_geometric_compaction_avoids_thrashing(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Pass 1b compacts geometrically instead of on every batch."""
    import massivekb_extractor.filtering as filtering_mod

    # Build 10 batches of 2 unique over-cap edges each (20 unique
    # total), repeating the first edge across 4 batches to verify
    # count summing.
    batches: list[tuple[list[str], list[str], list[str]]] = []
    expected_counts: dict[tuple[str, int], int] = {}
    all_runs: list[str] = []
    for b_idx in range(10):
        g_col: list[str] = []
        a_col: list[str] = []
        c_col: list[str] = []
        for offset in range(2):
            run_id = b_idx * 2 + offset
            run_name = f"MSV000080001/ccms_peak/r{run_id:02d}.mzML"
            all_runs.append(run_name)
            g_col.extend([run_name, run_name])
            a_col.extend(["PEPTIDE", "PEPTIDE"])
            c_col.extend(["2", "2"])
            expected_counts[(run_name, 2)] = 2
        if b_idx < 4:
            dup_run = "MSV000080001/ccms_peak/r00.mzML"
            g_col.append(dup_run)
            a_col.append("PEPTIDE")
            c_col.append("2")
            expected_counts[(dup_run, 2)] += 1
        batches.append((g_col, a_col, c_col))

    sorted_runs = sorted(all_runs)
    run_id_map = {name: i for i, name in enumerate(sorted_runs)}
    pass1a = filtering_mod._Pass1AResult(
        sorted_run_names=sorted_runs,
        ds_names=["MSV000080001"],
        run_id_map=run_id_map,
        run_to_ds=np.zeros(len(sorted_runs), dtype=np.int32),
        orig_run_counts=np.array(
            [expected_counts[(r, 2)] for r in sorted_runs], dtype=np.int64
        ),
        orig_ds_counts=np.array(
            [sum(expected_counts.values())], dtype=np.int64
        ),
        pep_totals=np.array([sum(expected_counts.values())], dtype=np.int64),
        overcap_lookup={("PEPTIDE", 2): 0},
        unkeyed_psms=0,
        psms_before=sum(expected_counts.values()),
    )

    real_compact = filtering_mod._compact_edge_buffer
    compact_calls = 0

    def _counting_compact(
        buf_keys: list[np.ndarray],
        buf_counts: list[np.ndarray],
    ) -> tuple[np.ndarray, np.ndarray]:
        nonlocal compact_calls
        compact_calls += 1
        return real_compact(buf_keys, buf_counts)

    monkeypatch.setattr(filtering_mod, "_COMPACT_THRESHOLD", 4)
    monkeypatch.setattr(
        filtering_mod, "_compact_edge_buffer", _counting_compact
    )
    monkeypatch.setattr(
        filtering_mod,
        "_iter_column_batches",
        lambda *_args, **_kwargs: iter(batches),
    )

    res = filtering_mod._scan_pass1b(
        tmp_path / "unused.tsv",
        ("filename", "annotation", "charge"),
        pass1a=pass1a,
        normalize_paths=True,
        apply_massive_quirks=True,
        norm_cache={},
        proforma_cache={},
        charge_cache={},
        force_csv=True,
    )

    # Without geometric growth this compacts 10 times (9 batches + EOF).
    assert compact_calls == 4
    np.testing.assert_array_equal(
        res.indptr, np.array([0, 20], dtype=np.int64)
    )
    np.testing.assert_array_equal(
        res.edge_run_ids, np.arange(20, dtype=np.int32)
    )
    np.testing.assert_array_equal(
        res.edge_counts,
        np.array(
            [expected_counts[(r, 2)] for r in sorted_runs], dtype=np.int32
        ),
    )


def test_emit_filtered_tsv_skips_zero_quota_edges(tmp_path: Path) -> None:
    """Pass 2 emission ignores quota == 0 edges cleanly and exactly."""
    import massivekb_extractor.filtering as filtering_mod

    header = ["filename", "scan", "annotation", "charge"]
    runs = [f"MSV000080001/ccms_peak/r{i:02d}.mzML" for i in range(20)]
    rows = [
        [run, str(i * 2 + j), "PEPTIDE", "2"]
        for i, run in enumerate(runs)
        for j in range(2)
    ]
    src = tmp_path / "twenty_runs.tsv"
    _write_tsv(src, header, rows)

    out_e2e = tmp_path / "e2e.tsv"
    report = filter_psms_tsv(src, out_e2e, max_psms_per_peptidoform=1, seed=7)
    assert report.psms_after == 1
    _, e2e_rows = _read_tsv(out_e2e)
    assert len(e2e_rows) == 1

    # Compare _emit_filtered_tsv with 19/20 quota == 0 edges against
    # pre-filtered edges.
    run_id_map = {run: idx for idx, run in enumerate(runs)}
    pass1a = filtering_mod._Pass1AResult(
        sorted_run_names=runs,
        ds_names=["MSV000080001"],
        run_id_map=run_id_map,
        run_to_ds=np.zeros(20, dtype=np.int32),
        orig_run_counts=np.full(20, 2, dtype=np.int64),
        orig_ds_counts=np.array([40], dtype=np.int64),
        pep_totals=np.array([40], dtype=np.int64),
        overcap_lookup={("PEPTIDE", 2): 0},
        unkeyed_psms=0,
        psms_before=40,
    )
    edge_keys = np.arange(20, dtype=np.uint64)
    edge_counts = np.full(20, 2, dtype=np.int32)
    edge_quotas = np.zeros(20, dtype=np.int32)
    edge_quotas[11] = 1

    out_full = tmp_path / "emit_full.tsv"
    out_sel = tmp_path / "emit_sel.tsv"
    written_full = filtering_mod._emit_filtered_tsv(
        src,
        out_full,
        header=header,
        group_idx=0,
        ann_idx=2,
        chg_idx=3,
        max_psms=1,
        seed=7,
        pass1a=pass1a,
        edge_keys=edge_keys,
        edge_counts=edge_counts,
        edge_quotas=edge_quotas,
        normalize_paths=True,
        apply_massive_quirks=True,
        norm_cache={},
        proforma_cache={},
        charge_cache={},
    )
    written_sel = filtering_mod._emit_filtered_tsv(
        src,
        out_sel,
        header=header,
        group_idx=0,
        ann_idx=2,
        chg_idx=3,
        max_psms=1,
        seed=7,
        pass1a=pass1a,
        edge_keys=edge_keys[11:12],
        edge_counts=edge_counts[11:12],
        edge_quotas=edge_quotas[11:12],
        normalize_paths=True,
        apply_massive_quirks=True,
        norm_cache={},
        proforma_cache={},
        charge_cache={},
    )
    assert written_full == 1
    assert written_sel == 1
    assert out_full.read_bytes() == out_sel.read_bytes()
    _, sel_rows = _read_tsv(out_full)
    assert sel_rows[0][0] == runs[11]
