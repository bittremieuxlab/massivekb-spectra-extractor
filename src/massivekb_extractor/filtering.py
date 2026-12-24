"""Coupled submodular PSM diversity optimization and filtering."""

from __future__ import annotations

import csv
import heapq
import json
import math
import random
import sys
from array import array
from collections.abc import Iterator, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.csv as pacsv

from massivekb_extractor.ftp import extract_dataset_id, normalize_remote_path
from massivekb_extractor.proforma import parse_charge_value, to_proforma

_TIE_TOL: float = 1e-12
_K1_VECTOR_DEG: int = 128
_INT32_MAX: int = int(np.iinfo(np.int32).max)
_U32_LIMIT: int = 1 << 32
_ARROW_BLOCK_SIZE: int = 16 * 1024 * 1024
_CSV_BATCH_ROWS: int = 65_536
_COMPACT_THRESHOLD: int = 4_000_000
_PASS2_BUFFER_BYTES: int = 8 * 1024 * 1024
_CSV_FIELD_SIZE_LIMIT: int = 64 * 1024 * 1024
_TOP_DATASETS_LIMIT: int = 10

_SM64_GAMMA = np.uint64(0x9E3779B97F4A7C15)
_SM64_MUL1 = np.uint64(0xBF58476D1CE4E5B9)
_SM64_MUL2 = np.uint64(0x94D049BB133111EB)
_SM64_PEP_MIX = np.uint64(0xD6E8FEB86659FD93)
_SM64_RUN_MIX = np.uint64(0xA0761D6478BD642F)


@dataclass(frozen=True)
class DiversityWeights:
    """Weights for the coupled concave-over-modular diversity objective.

    Parameters
    ----------
    w_dataset : float, default=2.0
        Global dataset balance weight on ``sum_d log(1 + c_d)``.
    w_run : float, default=1.0
        Global run balance weight multiplying ``sum_r log(1 + c_r)``.
    u_dataset : float, default=2.0
        Per-peptidoform dataset diversity weight.
    u_run : float, default=1.0
        Per-peptidoform run diversity weight.
    """

    w_dataset: float = 2.0
    w_run: float = 1.0
    u_dataset: float = 2.0
    u_run: float = 1.0

    def __post_init__(self) -> None:
        values = (self.w_dataset, self.w_run, self.u_dataset, self.u_run)
        names = ("w_dataset", "w_run", "u_dataset", "u_run")
        for name, val in zip(names, values, strict=True):
            if isinstance(val, bool) or not math.isfinite(val):
                raise ValueError(f"{name} must be finite, got {val!r}.")
            if val < 0.0:
                raise ValueError(f"{name} must be non-negative, got {val!r}.")
        if not any(val > 0.0 for val in values):
            raise ValueError("At least one diversity weight must be positive.")


@dataclass(frozen=True)
class SolverResult:
    """Result of coupled submodular quota optimization.

    Attributes
    ----------
    edge_quotas : numpy.ndarray
        ``int32[E]`` selected quota per CSR edge, satisfying
        ``0 <= q <= min(edge_counts, max_psms)`` and row sum
        ``max_psms``.
    run_counts : numpy.ndarray
        ``int64[R]`` final total PSM counts per run including baselines.
    ds_counts : numpy.ndarray
        ``int64[D]`` final total PSM counts per dataset including
        baselines.
    passes_completed : int
        Number of active optimization passes executed (0 when no active
        peptidoforms remain after pre-folding).
    converged : bool
        ``True`` when no active peptidoforms remain or a refinement pass
        accepted zero strictly improving moves.
    objective_after_init : float
        Objective value immediately after Pass 1 initialization (or
        after pre-folding when no active peptidoforms remain).
    objective_final : float
        Objective value after the final completed pass.
    """

    edge_quotas: np.ndarray
    run_counts: np.ndarray
    ds_counts: np.ndarray
    passes_completed: int
    converged: bool
    objective_after_init: float
    objective_final: float


def _require_int_param(
    value: int,
    name: str,
    *,
    min_value: int | None = None,
) -> int:
    """Validate a scalar integer parameter (rejecting booleans)."""
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be an integer, got {value!r}.")
    if min_value is not None and value < min_value:
        raise ValueError(f"{name} must be >= {min_value}, got {value}.")
    return value


def _check_int_1d(arr: np.ndarray, name: str) -> np.ndarray:
    """Validate that ``arr`` is a 1D non-boolean integer NumPy array."""
    out = np.asarray(arr)
    if out.ndim != 1:
        raise ValueError(f"{name} must be 1D, got shape {out.shape}.")
    if out.dtype == np.bool_ or not np.issubdtype(out.dtype, np.integer):
        raise ValueError(
            f"{name} must have an integer dtype, got {out.dtype}."
        )
    return out


def _validate_csr_and_counts(
    indptr: np.ndarray,
    edge_run_ids: np.ndarray,
    edge_counts: np.ndarray,
    run_to_ds: np.ndarray,
    base_run_counts: np.ndarray,
    base_ds_counts: np.ndarray,
    max_psms: int,
) -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
]:
    """Validate CSR structure, bounds, and feasibility."""
    indptr_a = _check_int_1d(indptr, "indptr")
    edge_runs_a = _check_int_1d(edge_run_ids, "edge_run_ids")
    edge_counts_a = _check_int_1d(edge_counts, "edge_counts")
    run_to_ds_a = _check_int_1d(run_to_ds, "run_to_ds")
    base_runs_a = _check_int_1d(base_run_counts, "base_run_counts")
    base_ds_a = _check_int_1d(base_ds_counts, "base_ds_counts")

    if indptr_a.size < 1:
        raise ValueError("indptr must have length >= 1.")
    indptr_c = np.ascontiguousarray(indptr_a, dtype=np.int64)
    if int(indptr_c[0]) != 0:
        raise ValueError("indptr must start at 0.")
    if indptr_c.size > 1 and bool(np.any(indptr_c[1:] < indptr_c[:-1])):
        raise ValueError("indptr must be non-decreasing.")

    num_edges = int(indptr_c[-1])
    if edge_runs_a.size != num_edges:
        raise ValueError("edge_run_ids length must match indptr[-1].")
    if edge_counts_a.size != num_edges:
        raise ValueError("edge_counts length must match indptr[-1].")

    num_runs = int(run_to_ds_a.size)
    num_ds = int(base_ds_a.size)
    if base_runs_a.size != num_runs:
        raise ValueError("base_run_counts length must match run_to_ds.")

    if base_runs_a.size > 0 and bool(np.any(base_runs_a < 0)):
        raise ValueError("base_run_counts must be non-negative.")
    if base_ds_a.size > 0 and bool(np.any(base_ds_a < 0)):
        raise ValueError("base_ds_counts must be non-negative.")

    if num_runs > 0 and (
        bool(np.any(run_to_ds_a < 0)) or bool(np.any(run_to_ds_a >= num_ds))
    ):
        raise ValueError("run_to_ds entries must be in [0, num_ds).")

    if num_edges > 0:
        if bool(np.any(edge_runs_a < 0)) or bool(
            np.any(edge_runs_a >= num_runs)
        ):
            raise ValueError("edge_run_ids entries must be in [0, num_runs).")
        if bool(np.any(edge_counts_a < 0)):
            raise ValueError("edge_counts must be non-negative.")

    deg = np.diff(indptr_c)
    if deg.size > 0:
        if bool(np.any(deg < 1)):
            raise ValueError("Each over-cap peptidoform must have >= 1 edge.")
        row_totals = np.add.reduceat(
            edge_counts_a.astype(np.int64, copy=False), indptr_c[:-1]
        )
        if bool(np.any(row_totals < max_psms)):
            raise ValueError(
                "Each over-cap peptidoform must have sum(edge_counts) "
                ">= max_psms."
            )

    run_id_dtype = np.int32 if num_runs <= _INT32_MAX else np.int64
    ds_id_dtype = np.int32 if num_ds <= _INT32_MAX else np.int64
    edge_runs_c = np.ascontiguousarray(edge_runs_a, dtype=run_id_dtype)
    run_to_ds_c = np.ascontiguousarray(run_to_ds_a, dtype=ds_id_dtype)
    if num_edges > 0 and int(edge_counts_a.max()) > _INT32_MAX:
        edge_counts_c = np.ascontiguousarray(edge_counts_a, dtype=np.int64)
    else:
        edge_counts_c = np.ascontiguousarray(edge_counts_a, dtype=np.int32)

    return (
        indptr_c,
        edge_runs_c,
        edge_counts_c,
        run_to_ds_c,
        base_runs_a.astype(np.int64, copy=True),
        base_ds_a.astype(np.int64, copy=True),
        deg,
    )


def _splitmix64_ties(
    seed: int,
    edge_pep_ids: np.ndarray,
    edge_run_ids: np.ndarray,
) -> np.ndarray:
    """Compute deterministic SplitMix64 uint64 tie-breakers per edge."""
    seed_u64 = np.uint64(seed & 0xFFFFFFFFFFFFFFFF)
    with np.errstate(over="ignore"):
        z = (
            seed_u64
            + _SM64_GAMMA
            + edge_pep_ids.astype(np.uint64) * _SM64_PEP_MIX
            + edge_run_ids.astype(np.uint64) * _SM64_RUN_MIX
        )
        z = (z ^ (z >> np.uint64(30))) * _SM64_MUL1
        z = (z ^ (z >> np.uint64(27))) * _SM64_MUL2
        z = z ^ (z >> np.uint64(31))
    return np.ascontiguousarray(z, dtype=np.uint64)


def _active_pass1_order(
    indptr: np.ndarray,
    edge_ds_ids: np.ndarray,
    edge_counts: np.ndarray,
    active_peps: np.ndarray,
    *,
    deg: np.ndarray | None = None,
    edge_pep_ids: np.ndarray | None = None,
) -> np.ndarray:
    """Sort active peptidoforms ascending by constraint tightness."""
    if active_peps.size <= 1:
        return active_peps.astype(np.int64, copy=True)

    num_peps = indptr.size - 1
    deg_arr = np.diff(indptr) if deg is None else deg
    pep_ids = (
        np.repeat(np.arange(num_peps, dtype=np.int64), deg_arr)
        if edge_pep_ids is None
        else edge_pep_ids
    )
    row_totals = np.add.reduceat(
        edge_counts.astype(np.int64, copy=False), indptr[:-1]
    )

    if active_peps.size == num_peps:
        pep_act = pep_ids
        ds_act = edge_ds_ids
    else:
        act_mask = np.repeat(deg_arr > 1, deg_arr)
        pep_act = pep_ids[act_mask]
        ds_act = edge_ds_ids[act_mask]

    max_ds = int(ds_act.max()) + 1 if ds_act.size > 0 else 0
    if num_peps < _U32_LIMIT and max_ds < _U32_LIMIT:
        keys = (pep_act.astype(np.uint64) << np.uint64(32)) | ds_act.astype(
            np.uint64
        )
        uniq = np.unique(keys)
        n_ds = np.bincount(
            (uniq >> np.uint64(32)).astype(np.int64), minlength=num_peps
        )
    else:
        sort_idx = np.lexsort((ds_act, pep_act))
        pep_s = pep_act[sort_idx]
        ds_s = ds_act[sort_idx]
        is_new = np.empty(pep_s.size, dtype=bool)
        is_new[0] = True
        is_new[1:] = (pep_s[1:] != pep_s[:-1]) | (ds_s[1:] != ds_s[:-1])
        n_ds = np.bincount(pep_s[is_new], minlength=num_peps)

    order_idx = np.lexsort(
        (
            active_peps,
            row_totals[active_peps],
            deg_arr[active_peps],
            n_ds[active_peps],
        )
    )
    return active_peps[order_idx].astype(np.int64, copy=False)


def _select_best_k1_edge(
    start: int,
    end: int,
    edge_runs: np.ndarray,
    edge_ds: np.ndarray,
    edge_counts: np.ndarray,
    edge_ties: np.ndarray,
    gain_r: np.ndarray,
    gain_d: np.ndarray,
    edge_runs_mv: Any,
    edge_ds_mv: Any,
    edge_counts_mv: Any,
    edge_ties_mv: Any,
    gain_r_mv: Any,
    gain_d_mv: Any,
) -> int:
    """Select the exact best edge for ``k == 1`` with tie-breaking."""
    if end - start > _K1_VECTOR_DEG:
        ds_slice = edge_ds[start:end]
        run_slice = edge_runs[start:end]
        cnt_slice = edge_counts[start:end]
        tie_slice = edge_ties[start:end]
        scores = gain_d[ds_slice] + gain_r[run_slice]
        if bool(np.any(cnt_slice <= 0)):
            scores = np.where(cnt_slice > 0, scores, -np.inf)
        max_score = float(scores.max())
        cand_idx = np.flatnonzero(scores >= max_score - _TIE_TOL)
        best_local = int(cand_idx[int(np.argmax(tie_slice[cand_idx]))])
        return start + best_local

    best_edge = -1
    best_score = -math.inf
    best_edge_score = -math.inf
    best_tie = -1
    for e in range(start, end):
        if edge_counts_mv[e] <= 0:
            continue
        score = gain_d_mv[edge_ds_mv[e]] + gain_r_mv[edge_runs_mv[e]]
        if best_edge < 0 or score > best_score + _TIE_TOL:
            best_score = score
            best_edge_score = score
            best_tie = edge_ties_mv[e]
            best_edge = e
        elif score >= best_score - _TIE_TOL:
            if score > best_score:
                best_score = score
            tie = edge_ties_mv[e]
            if tie > best_tie:
                best_tie = tie
                best_edge = e
                best_edge_score = score

    # Re-scan if running max drifted more than _TIE_TOL above incumbent.
    threshold = best_score - _TIE_TOL
    if best_edge_score < threshold:
        best_edge = -1
        best_tie = -1
        for e in range(start, end):
            if edge_counts_mv[e] <= 0:
                continue
            score = gain_d_mv[edge_ds_mv[e]] + gain_r_mv[edge_runs_mv[e]]
            if score >= threshold:
                tie = edge_ties_mv[e]
                if best_edge < 0 or tie > best_tie:
                    best_tie = tie
                    best_edge = e
    return best_edge


def _solve_pep_general(
    start: int,
    end: int,
    max_psms: int,
    edge_runs: Any,
    edge_ds: Any,
    edge_counts: Any,
    edge_ties: Any,
    c_r: Any,
    c_d: Any,
    gain_r: Any,
    gain_d: Any,
    w_r: float,
    w_d: float,
    local_r: list[float],
    local_d: list[float],
) -> list[tuple[int, int]]:
    """Run local lazy max-heap tree-greedy for one peptidoform.

    Temporarily increments global ``c_r``, ``c_d``, ``gain_r``, and
    ``gain_d`` in place for the selected allocation. Assumes unique
    ``run_id`` entries within ``[start, end)``.
    """
    deg = end - start
    c_pr = [0] * deg
    c_pd: dict[int, int] = {}
    ld0 = local_d[0]
    lr0 = local_r[0]
    heap: list[tuple[float, int, int, int, int]] = []
    for i in range(deg):
        e = start + i
        if edge_counts[e] <= 0:
            continue
        d = int(edge_ds[e])
        r = int(edge_runs[e])
        score = float(gain_d[d]) + float(gain_r[r]) + ld0 + lr0
        heap.append((-score, -int(edge_ties[e]), i, 0, 0))
    heapq.heapify(heap)

    for pick_idx in range(max_psms):
        deferred: list[tuple[float, int, int, int, int]] = []
        best_entry: tuple[float, int, int, int, int] | None = None
        best_score = -math.inf
        best_tie = -1

        # Because submodular marginal gains only decrease, a stale
        # entry's cached score upper-bounds its true score, so we can
        # stop scanning once popped scores drop below best - _TIE_TOL.
        while heap:
            neg_s, neg_t, i, vd, vr = heapq.heappop(heap)
            e = start + i
            cnt = int(edge_counts[e])
            cap = cnt if cnt < max_psms else max_psms
            cur_r = c_pr[i]
            if cur_r >= cap:
                continue
            d = int(edge_ds[e])
            cur_d = c_pd.get(d, 0)
            if vd != cur_d or vr != cur_r:
                r = int(edge_runs[e])
                ns = (
                    float(gain_d[d])
                    + float(gain_r[r])
                    + local_d[cur_d]
                    + local_r[cur_r]
                )
                heapq.heappush(heap, (-ns, neg_t, i, cur_d, cur_r))
                continue

            score = -neg_s
            tie = -neg_t
            if best_entry is None:
                best_entry = (neg_s, neg_t, i, vd, vr)
                best_score = score
                best_tie = tie
            elif score >= best_score - _TIE_TOL:
                if tie > best_tie:
                    deferred.append(best_entry)
                    best_entry = (neg_s, neg_t, i, vd, vr)
                    best_tie = tie
                else:
                    deferred.append((neg_s, neg_t, i, vd, vr))
            else:
                deferred.append((neg_s, neg_t, i, vd, vr))
                break

        for item in deferred:
            heapq.heappush(heap, item)

        if best_entry is None:
            raise ValueError(
                "Peptidoform cannot satisfy max_psms quota from edge_counts."
            )

        _, neg_t, i, _, _ = best_entry
        e = start + i
        r = int(edge_runs[e])
        d = int(edge_ds[e])

        new_pr = c_pr[i] + 1
        c_pr[i] = new_pr
        new_pd = c_pd.get(d, 0) + 1
        c_pd[d] = new_pd

        new_cr = int(c_r[r]) + 1
        c_r[r] = new_cr
        new_gr = w_r * math.log1p(1.0 / (new_cr + 1.0)) if w_r > 0.0 else 0.0
        gain_r[r] = new_gr

        new_cd = int(c_d[d]) + 1
        c_d[d] = new_cd
        new_gd = w_d * math.log1p(1.0 / (new_cd + 1.0)) if w_d > 0.0 else 0.0
        gain_d[d] = new_gd

        if pick_idx + 1 < max_psms:
            cnt = int(edge_counts[e])
            cap = cnt if cnt < max_psms else max_psms
            if new_pr < cap:
                ns = new_gd + new_gr + local_d[new_pd] + local_r[new_pr]
                heapq.heappush(heap, (-ns, neg_t, i, new_pd, new_pr))

    return [(start + i, q) for i, q in enumerate(c_pr) if q > 0]


def _apply_alloc(
    alloc: list[tuple[int, int]],
    sign: int,
    edge_runs_mv: Any,
    edge_ds_mv: Any,
    c_r_mv: Any,
    c_d_mv: Any,
    gain_r_mv: Any,
    gain_d_mv: Any,
    w_r: float,
    w_d: float,
) -> None:
    """Add (``sign=+1``) or subtract (``sign=-1``) an allocation."""
    touched_ds: set[int] = set()
    for e, q in alloc:
        delta = sign * q
        r = edge_runs_mv[e]
        d = edge_ds_mv[e]
        new_cr = c_r_mv[r] + delta
        c_r_mv[r] = new_cr
        if w_r > 0.0:
            gain_r_mv[r] = w_r * math.log1p(1.0 / (new_cr + 1.0))
        c_d_mv[d] += delta
        touched_ds.add(d)
    if w_d > 0.0:
        for d in touched_ds:
            gain_d_mv[d] = w_d * math.log1p(1.0 / (c_d_mv[d] + 1.0))


def _allocation_delta(
    alloc: list[tuple[int, int]],
    *,
    included_in_counts: bool,
    edge_runs_mv: Any,
    edge_ds_mv: Any,
    c_r_mv: Any,
    c_d_mv: Any,
    weights: DiversityWeights,
) -> float:
    """Compute ``F(S) - F(S \\ S_p)`` with cancellation-free log1p."""
    w_r = weights.w_run
    w_d = weights.w_dataset
    u_r = weights.u_run
    u_d = weights.u_dataset
    delta = 0.0
    ds_q: dict[int, int] = {}

    for e, q in alloc:
        if w_r > 0.0:
            r = edge_runs_mv[e]
            base_r = c_r_mv[r] - q if included_in_counts else c_r_mv[r]
            delta += w_r * math.log1p(q / (base_r + 1.0))
        if u_r > 0.0:
            delta += u_r * math.log1p(q)
        if w_d > 0.0 or u_d > 0.0:
            d = edge_ds_mv[e]
            ds_q[d] = ds_q.get(d, 0) + q

    for d, q_d in ds_q.items():
        if w_d > 0.0:
            base_d = c_d_mv[d] - q_d if included_in_counts else c_d_mv[d]
            delta += w_d * math.log1p(q_d / (base_d + 1.0))
        if u_d > 0.0:
            delta += u_d * math.log1p(q_d)
    return delta


def compute_objective(
    ds_counts: np.ndarray,
    run_counts: np.ndarray,
    indptr: np.ndarray,
    edge_ds_ids: np.ndarray,
    edge_quotas: np.ndarray,
    weights: DiversityWeights,
) -> float:
    """Evaluate the coupled concave-over-modular diversity objective.

    Computes:
    ``w_D sum_d log(1 + c_d) + w_R sum_r log(1 + c_r)
    + u_D sum_{p,d} log(1 + c_{p,d}) + u_R sum_{p,r} log(1 + q_{p,r})``

    Parameters
    ----------
    ds_counts : numpy.ndarray
        1D non-negative total counts per dataset ``[D]``.
    run_counts : numpy.ndarray
        1D non-negative total counts per run ``[R]``.
    indptr : numpy.ndarray
        1D non-decreasing CSR row pointer array ``[M + 1]``.
    edge_ds_ids : numpy.ndarray
        1D dataset ID for each CSR edge ``[E]``.
    edge_quotas : numpy.ndarray
        1D non-negative selected quota per CSR edge ``[E]``.
    weights : DiversityWeights
        Non-negative objective weights.

    Returns
    -------
    float
        Scalar objective value.
    """
    ds_a = _check_int_1d(ds_counts, "ds_counts")
    run_a = _check_int_1d(run_counts, "run_counts")
    indptr_a = _check_int_1d(indptr, "indptr")
    edge_ds_a = _check_int_1d(edge_ds_ids, "edge_ds_ids")
    quotas_a = _check_int_1d(edge_quotas, "edge_quotas")

    if indptr_a.size < 1 or int(indptr_a[0]) != 0:
        raise ValueError("indptr must have length >= 1 and start at 0.")
    if indptr_a.size > 1 and bool(np.any(indptr_a[1:] < indptr_a[:-1])):
        raise ValueError("indptr must be non-decreasing.")
    num_edges = int(indptr_a[-1])
    if edge_ds_a.size != num_edges or quotas_a.size != num_edges:
        raise ValueError(
            "edge_ds_ids and edge_quotas lengths must match indptr[-1]."
        )
    if ds_a.size > 0 and bool(np.any(ds_a < 0)):
        raise ValueError("ds_counts must be non-negative.")
    if run_a.size > 0 and bool(np.any(run_a < 0)):
        raise ValueError("run_counts must be non-negative.")
    if num_edges > 0:
        if bool(np.any(quotas_a < 0)):
            raise ValueError("edge_quotas must be non-negative.")
        if bool(np.any(edge_ds_a < 0)) or bool(np.any(edge_ds_a >= ds_a.size)):
            raise ValueError("edge_ds_ids entries must be in [0, num_ds).")

    obj = 0.0
    if weights.w_dataset > 0.0 and ds_a.size > 0:
        obj += weights.w_dataset * float(
            np.log1p(ds_a.astype(np.float64, copy=False)).sum()
        )
    if weights.w_run > 0.0 and run_a.size > 0:
        obj += weights.w_run * float(
            np.log1p(run_a.astype(np.float64, copy=False)).sum()
        )

    if (weights.u_dataset == 0.0 and weights.u_run == 0.0) or num_edges == 0:
        return obj

    nz = np.flatnonzero(quotas_a > 0)
    if nz.size == 0:
        return obj

    q_nz = quotas_a[nz].astype(np.int64, copy=False)
    if weights.u_run > 0.0:
        obj += weights.u_run * float(
            np.log1p(q_nz.astype(np.float64, copy=False)).sum()
        )

    if weights.u_dataset > 0.0:
        pep_nz = np.searchsorted(indptr_a[1:], nz, side="right")
        if nz.size == 1 or bool(np.all(pep_nz[1:] != pep_nz[:-1])):
            ds_group_counts = q_nz
        else:
            ds_nz = edge_ds_a[nz]
            num_peps = indptr_a.size - 1
            if num_peps < _U32_LIMIT and ds_a.size < _U32_LIMIT:
                keys = (
                    pep_nz.astype(np.uint64) << np.uint64(32)
                ) | ds_nz.astype(np.uint64)
                order = np.argsort(keys, kind="mergesort")
                keys_s = keys[order]
                q_s = q_nz[order]
                starts = np.empty(keys_s.size, dtype=bool)
                starts[0] = True
                starts[1:] = keys_s[1:] != keys_s[:-1]
            else:
                order = np.lexsort((ds_nz, pep_nz))
                pep_s = pep_nz[order]
                ds_s = ds_nz[order]
                q_s = q_nz[order]
                starts = np.empty(q_s.size, dtype=bool)
                starts[0] = True
                starts[1:] = (pep_s[1:] != pep_s[:-1]) | (
                    ds_s[1:] != ds_s[:-1]
                )
            ds_group_counts = np.add.reduceat(q_s, np.flatnonzero(starts))
        obj += weights.u_dataset * float(
            np.log1p(ds_group_counts.astype(np.float64, copy=False)).sum()
        )

    return obj


def solve_diverse_quotas(
    indptr: np.ndarray,
    edge_run_ids: np.ndarray,
    edge_counts: np.ndarray,
    run_to_ds: np.ndarray,
    base_run_counts: np.ndarray,
    base_ds_counts: np.ndarray,
    *,
    max_psms: int,
    seed: int = 42,
    max_passes: int = 3,
    weights: DiversityWeights | None = None,
) -> SolverResult:
    """Solve coupled submodular PSM quotas for over-cap peptidoforms.

    Pre-folds single-run over-cap peptidoforms (``deg == 1``) into the
    baseline counts before optimizing multi-run peptidoforms using a
    dedicated ``k == 1`` argmax fast path (scalar for ``deg <= 128``,
    vectorized NumPy for ``deg > 128``) or a local lazy max-heap
    tree-greedy solver (``k >= 2``), followed by monotone block
    coordinate ascent refinement.

    Caller-provided arrays are never mutated. Within each CSR row,
    ``edge_run_ids`` entries are assumed unique.

    Parameters
    ----------
    indptr : numpy.ndarray
        CSR row pointers ``[M + 1]`` for ``M`` over-cap peptidoforms.
    edge_run_ids : numpy.ndarray
        Run index ``[E]`` for each CSR edge, in ``[0, R)``.
    edge_counts : numpy.ndarray
        Available PSM multiplicity ``[E]`` on each CSR edge.
    run_to_ds : numpy.ndarray
        Mapping ``[R]`` from run index to dataset index in ``[0, D)``.
    base_run_counts : numpy.ndarray
        Fixed baseline PSM counts ``[R]`` (mandatory + unkeyed rows).
    base_ds_counts : numpy.ndarray
        Fixed baseline PSM counts ``[D]`` (mandatory + unkeyed rows).
    max_psms : int
        Target quota per over-cap peptidoform (``1 <= max_psms <=
        int32.max``).
    seed : int, default=42
        Deterministic integer seed for SplitMix64 edge tie-breakers.
    max_passes : int, default=3
        Maximum total optimization passes (Pass 1 initialization plus up
        to ``max_passes - 1`` coordinate-ascent sweeps).
    weights : DiversityWeights or None, default=None
        Objective weights; defaults to ``DiversityWeights()``.

    Returns
    -------
    SolverResult
        Optimal quotas, updated total counts, convergence metadata, and
        initial/final objective values.
    """
    k = _require_int_param(max_psms, "max_psms", min_value=1)
    if k > _INT32_MAX:
        raise ValueError(f"max_psms must be <= {_INT32_MAX}, got {k}.")
    passes_limit = _require_int_param(max_passes, "max_passes", min_value=1)
    seed_val = _require_int_param(seed, "seed")
    w = DiversityWeights() if weights is None else weights

    (
        indptr_c,
        edge_runs_c,
        edge_counts_c,
        run_to_ds_c,
        c_r,
        c_d,
        deg,
    ) = _validate_csr_and_counts(
        indptr,
        edge_run_ids,
        edge_counts,
        run_to_ds,
        base_run_counts,
        base_ds_counts,
        k,
    )

    num_peps = indptr_c.size - 1
    num_edges = edge_runs_c.size
    num_runs = run_to_ds_c.size
    num_ds = c_d.size
    edge_quotas = np.zeros(num_edges, dtype=np.int32)
    edge_ds_c = (
        np.ascontiguousarray(run_to_ds_c[edge_runs_c])
        if num_edges > 0
        else np.zeros(0, dtype=run_to_ds_c.dtype)
    )

    if num_peps == 0:
        obj = compute_objective(c_d, c_r, indptr_c, edge_ds_c, edge_quotas, w)
        return SolverResult(
            edge_quotas=edge_quotas,
            run_counts=c_r,
            ds_counts=c_d,
            passes_completed=0,
            converged=True,
            objective_after_init=obj,
            objective_final=obj,
        )

    # Pre-fold single-run over-cap peptidoforms directly into baselines.
    single_peps = np.flatnonzero(deg == 1)
    if single_peps.size > 0:
        single_edges = indptr_c[single_peps]
        edge_quotas[single_edges] = np.int32(k)
        c_r += np.bincount(
            edge_runs_c[single_edges], minlength=num_runs
        ) * np.int64(k)
        c_d += np.bincount(
            edge_ds_c[single_edges], minlength=num_ds
        ) * np.int64(k)

    active_peps = np.flatnonzero(deg > 1)
    if active_peps.size == 0:
        obj = compute_objective(c_d, c_r, indptr_c, edge_ds_c, edge_quotas, w)
        return SolverResult(
            edge_quotas=edge_quotas,
            run_counts=c_r,
            ds_counts=c_d,
            passes_completed=0,
            converged=True,
            objective_after_init=obj,
            objective_final=obj,
        )

    pep_id_dtype = np.int32 if num_peps <= _INT32_MAX else np.int64
    edge_pep_ids = np.repeat(np.arange(num_peps, dtype=pep_id_dtype), deg)
    edge_ties = _splitmix64_ties(seed_val, edge_pep_ids, edge_runs_c)
    ordered_active = _active_pass1_order(
        indptr_c,
        edge_ds_c,
        edge_counts_c,
        active_peps,
        deg=deg,
        edge_pep_ids=edge_pep_ids,
    )

    w_r = w.w_run
    w_d = w.w_dataset
    gain_r = (
        w_r * np.log1p(1.0 / (c_r.astype(np.float64) + 1.0))
        if w_r > 0.0
        else np.zeros(num_runs, dtype=np.float64)
    )
    gain_d = (
        w_d * np.log1p(1.0 / (c_d.astype(np.float64) + 1.0))
        if w_d > 0.0
        else np.zeros(num_ds, dtype=np.float64)
    )

    # Zero-copy memoryviews avoid NumPy scalar boxing in inner loops.
    indptr_mv = memoryview(indptr_c)
    edge_runs_mv = memoryview(edge_runs_c)
    edge_ds_mv = memoryview(edge_ds_c)
    edge_counts_mv = memoryview(edge_counts_c)
    edge_ties_mv = memoryview(edge_ties)
    c_r_mv = memoryview(c_r)
    c_d_mv = memoryview(c_d)
    gain_r_mv = memoryview(gain_r)
    gain_d_mv = memoryview(gain_d)
    active_list: list[int] = ordered_active.tolist()

    passes_completed = 1
    converged = False

    if k == 1:
        selected_edges = [0] * len(active_list)
        for idx, p in enumerate(active_list):
            best_e = _select_best_k1_edge(
                indptr_mv[p],
                indptr_mv[p + 1],
                edge_runs_c,
                edge_ds_c,
                edge_counts_c,
                edge_ties,
                gain_r,
                gain_d,
                edge_runs_mv,
                edge_ds_mv,
                edge_counts_mv,
                edge_ties_mv,
                gain_r_mv,
                gain_d_mv,
            )
            selected_edges[idx] = best_e
            edge_quotas[best_e] = 1
            r = edge_runs_mv[best_e]
            d = edge_ds_mv[best_e]
            new_cr = c_r_mv[r] + 1
            c_r_mv[r] = new_cr
            if w_r > 0.0:
                gain_r_mv[r] = w_r * math.log1p(1.0 / (new_cr + 1.0))
            new_cd = c_d_mv[d] + 1
            c_d_mv[d] = new_cd
            if w_d > 0.0:
                gain_d_mv[d] = w_d * math.log1p(1.0 / (new_cd + 1.0))

        obj_init = compute_objective(
            c_d, c_r, indptr_c, edge_ds_c, edge_quotas, w
        )
        for _ in range(2, passes_limit + 1):
            changed = 0
            for idx, p in enumerate(active_list):
                old_e = selected_edges[idx]
                old_r = edge_runs_mv[old_e]
                old_d = edge_ds_mv[old_e]
                new_old_cr = c_r_mv[old_r] - 1
                c_r_mv[old_r] = new_old_cr
                if w_r > 0.0:
                    gain_r_mv[old_r] = w_r * math.log1p(
                        1.0 / (new_old_cr + 1.0)
                    )
                new_old_cd = c_d_mv[old_d] - 1
                c_d_mv[old_d] = new_old_cd
                if w_d > 0.0:
                    gain_d_mv[old_d] = w_d * math.log1p(
                        1.0 / (new_old_cd + 1.0)
                    )

                best_e = _select_best_k1_edge(
                    indptr_mv[p],
                    indptr_mv[p + 1],
                    edge_runs_c,
                    edge_ds_c,
                    edge_counts_c,
                    edge_ties,
                    gain_r,
                    gain_d,
                    edge_runs_mv,
                    edge_ds_mv,
                    edge_counts_mv,
                    edge_ties_mv,
                    gain_r_mv,
                    gain_d_mv,
                )
                keep_e = old_e
                if best_e != old_e:
                    old_score = gain_d_mv[old_d] + gain_r_mv[old_r]
                    new_score = (
                        gain_d_mv[edge_ds_mv[best_e]]
                        + gain_r_mv[edge_runs_mv[best_e]]
                    )
                    if new_score > old_score + _TIE_TOL:
                        keep_e = best_e
                        edge_quotas[old_e] = 0
                        edge_quotas[best_e] = 1
                        selected_edges[idx] = best_e
                        changed += 1

                kr = edge_runs_mv[keep_e]
                kd = edge_ds_mv[keep_e]
                new_kr = c_r_mv[kr] + 1
                c_r_mv[kr] = new_kr
                if w_r > 0.0:
                    gain_r_mv[kr] = w_r * math.log1p(1.0 / (new_kr + 1.0))
                new_kd = c_d_mv[kd] + 1
                c_d_mv[kd] = new_kd
                if w_d > 0.0:
                    gain_d_mv[kd] = w_d * math.log1p(1.0 / (new_kd + 1.0))

            passes_completed += 1
            if changed == 0:
                converged = True
                break
    else:
        local_d = [w.u_dataset * math.log1p(1.0 / (c + 1)) for c in range(k)]
        local_r = [w.u_run * math.log1p(1.0 / (c + 1)) for c in range(k)]
        active_allocs: list[list[tuple[int, int]]] = []
        for p in active_list:
            alloc = _solve_pep_general(
                indptr_mv[p],
                indptr_mv[p + 1],
                k,
                edge_runs_mv,
                edge_ds_mv,
                edge_counts_mv,
                edge_ties_mv,
                c_r_mv,
                c_d_mv,
                gain_r_mv,
                gain_d_mv,
                w_r,
                w_d,
                local_r,
                local_d,
            )
            for e, q in alloc:
                edge_quotas[e] = q
            active_allocs.append(alloc)

        obj_init = compute_objective(
            c_d, c_r, indptr_c, edge_ds_c, edge_quotas, w
        )
        for _ in range(2, passes_limit + 1):
            changed = 0
            for idx, p in enumerate(active_list):
                old_alloc = active_allocs[idx]
                _apply_alloc(
                    old_alloc,
                    -1,
                    edge_runs_mv,
                    edge_ds_mv,
                    c_r_mv,
                    c_d_mv,
                    gain_r_mv,
                    gain_d_mv,
                    w_r,
                    w_d,
                )
                old_delta = _allocation_delta(
                    old_alloc,
                    included_in_counts=False,
                    edge_runs_mv=edge_runs_mv,
                    edge_ds_mv=edge_ds_mv,
                    c_r_mv=c_r_mv,
                    c_d_mv=c_d_mv,
                    weights=w,
                )
                new_alloc = _solve_pep_general(
                    indptr_mv[p],
                    indptr_mv[p + 1],
                    k,
                    edge_runs_mv,
                    edge_ds_mv,
                    edge_counts_mv,
                    edge_ties_mv,
                    c_r_mv,
                    c_d_mv,
                    gain_r_mv,
                    gain_d_mv,
                    w_r,
                    w_d,
                    local_r,
                    local_d,
                )
                if new_alloc == old_alloc:
                    continue

                new_delta = _allocation_delta(
                    new_alloc,
                    included_in_counts=True,
                    edge_runs_mv=edge_runs_mv,
                    edge_ds_mv=edge_ds_mv,
                    c_r_mv=c_r_mv,
                    c_d_mv=c_d_mv,
                    weights=w,
                )
                if new_delta > old_delta + _TIE_TOL:
                    for e, _ in old_alloc:
                        edge_quotas[e] = 0
                    for e, q in new_alloc:
                        edge_quotas[e] = q
                    active_allocs[idx] = new_alloc
                    changed += 1
                else:
                    _apply_alloc(
                        new_alloc,
                        -1,
                        edge_runs_mv,
                        edge_ds_mv,
                        c_r_mv,
                        c_d_mv,
                        gain_r_mv,
                        gain_d_mv,
                        w_r,
                        w_d,
                    )
                    _apply_alloc(
                        old_alloc,
                        1,
                        edge_runs_mv,
                        edge_ds_mv,
                        c_r_mv,
                        c_d_mv,
                        gain_r_mv,
                        gain_d_mv,
                        w_r,
                        w_d,
                    )

            passes_completed += 1
            if changed == 0:
                converged = True
                break

    obj_final = (
        obj_init
        if passes_completed == 1
        else compute_objective(c_d, c_r, indptr_c, edge_ds_c, edge_quotas, w)
    )
    return SolverResult(
        edge_quotas=edge_quotas,
        run_counts=c_r,
        ds_counts=c_d,
        passes_completed=passes_completed,
        converged=converged,
        objective_after_init=obj_init,
        objective_final=obj_final,
    )


@dataclass(frozen=True)
class CountDistribution:
    """Summary quantiles for a non-negative count vector."""

    min_psms: int
    median_psms: float
    mean_psms: float
    p95_psms: float
    max_psms: int


@dataclass(frozen=True)
class SourceDistributionStats:
    """Coverage, quantile, and concentration metrics for datasets/runs.

    Quantiles, top-N shares, Gini coefficient, effective count
    ``exp(H)``, and normalized Shannon entropy are computed over active
    sources (``count > 0``). For a single active source, Gini is
    ``0.0`` and normalized entropy is ``1.0``; for zero active sources,
    all floating-point metrics are ``0.0``.
    """

    total_sources: int
    covered_sources: int
    coverage_pct: float
    min_psms: int
    median_psms: float
    mean_psms: float
    p95_psms: float
    max_psms: int
    top1_share_pct: float
    top5_share_pct: float
    top10_share_pct: float
    gini_coefficient: float
    effective_count: float
    normalized_entropy: float


@dataclass(frozen=True)
class PerPeptidoformDiversityStats:
    """Source diversity achieved across capped peptidoform ions.

    Computed exclusively over peptidoform ions with total count ``> k``
    (``capped_peptidoforms == M``). When ``M == 0``, all counts and
    floating-point metrics are ``0`` / ``0.0``.
    """

    capped_peptidoforms: int
    mean_datasets: float
    median_datasets: float
    mean_max_possible_datasets: float
    dataset_saturation_pct: float
    full_dataset_diversity_pct: float
    mean_runs: float
    median_runs: float
    mean_max_possible_runs: float
    run_saturation_pct: float
    full_run_diversity_pct: float


@dataclass(frozen=True)
class DatasetShiftEntry:
    """Before-vs-after PSM share and run count for one dataset."""

    dataset_id: str
    psms_before: int
    share_before_pct: float
    psms_after: int
    share_after_pct: float
    runs_before: int
    runs_after: int


@dataclass(frozen=True)
class FilterCoverageReport:
    """Complete before/after coverage and optimization report.

    The JSON representation returned by :meth:`to_dict` matches the
    schema written to ``source_coverage_stats.json``:

    - Configuration & optimization: ``max_psms_per_peptidoform``,
      ``seed``, ``max_passes``, ``passes_completed``, ``converged``,
      ``weights`` (``w_dataset``, ``w_run``, ``u_dataset``, ``u_run``),
      ``objective_after_init``, ``objective_final``.
    - PSM & peptidoform summary: ``psms_before``, ``psms_after``,
      ``psm_retention_pct``, ``unique_peptidoform_ions``,
      ``uncapped_peptidoform_ions``, ``capped_peptidoform_ions``,
      ``unkeyed_psms``, ``peptidoform_psms_before``,
      ``peptidoform_psms_after``.
    - Global source distributions: ``datasets_before``,
      ``datasets_after``, ``runs_before``, ``runs_after`` (each a
      serialized :class:`SourceDistributionStats`).
    - Local diversity & top shifts: ``per_peptidoform_diversity``
      (serialized :class:`PerPeptidoformDiversityStats`) and
      ``top_datasets`` (list of up to 10 serialized
      :class:`DatasetShiftEntry` items sorted by ``psms_before`` desc).
    """

    max_psms_per_peptidoform: int
    seed: int
    max_passes: int
    passes_completed: int
    converged: bool
    weights: DiversityWeights
    objective_after_init: float
    objective_final: float
    psms_before: int
    psms_after: int
    psm_retention_pct: float
    unique_peptidoform_ions: int
    uncapped_peptidoform_ions: int
    capped_peptidoform_ions: int
    unkeyed_psms: int
    peptidoform_psms_before: CountDistribution
    peptidoform_psms_after: CountDistribution
    datasets_before: SourceDistributionStats
    datasets_after: SourceDistributionStats
    runs_before: SourceDistributionStats
    runs_after: SourceDistributionStats
    per_peptidoform_diversity: PerPeptidoformDiversityStats
    top_datasets: tuple[DatasetShiftEntry, ...]

    def to_dict(self) -> dict[str, Any]:
        """Serialize this report to a JSON-compatible dictionary."""
        payload = asdict(self)
        payload["top_datasets"] = list(payload["top_datasets"])
        return payload


@dataclass(frozen=True)
class _Pass1AResult:
    """Intermediate run, dataset, and peptidoform discovery output."""

    sorted_run_names: list[str]
    ds_names: list[str]
    run_id_map: dict[str, int]
    run_to_ds: np.ndarray
    orig_run_counts: np.ndarray
    orig_ds_counts: np.ndarray
    pep_totals: np.ndarray
    overcap_lookup: dict[tuple[str, int | None], int]
    unkeyed_psms: int
    psms_before: int


@dataclass(frozen=True)
class _Pass1BResult:
    """Vectorized CSR over-cap graph and baseline count arrays."""

    indptr: np.ndarray
    edge_keys: np.ndarray
    edge_run_ids: np.ndarray
    edge_counts: np.ndarray
    base_run_counts: np.ndarray
    base_ds_counts: np.ndarray


def _ensure_csv_field_size_limit() -> None:
    """Ensure csv.reader accepts wide proteomics TSV columns."""
    target = min(sys.maxsize, _CSV_FIELD_SIZE_LIMIT)
    if csv.field_size_limit() < target:
        csv.field_size_limit(target)


def _validate_required_column(
    header: Sequence[str],
    col_name: str,
    *,
    role: str,
    src_path: Path,
    mention_disable_flag: bool,
) -> int:
    """Validate that a required column name is non-empty and present."""
    hint = (
        " Pass --max_psms_per_peptidoform 0 to disable capping."
        if mention_disable_flag
        else ""
    )
    if not isinstance(col_name, str) or not col_name.strip():
        raise ValueError(
            f"{role} must be a non-empty column name when capping is enabled."
            f"{hint}"
        )
    if col_name not in header:
        raise ValueError(
            f"Column '{col_name}' ({role}) not found in {src_path}; "
            f"available columns: {list(header)}.{hint}"
        )
    return header.index(col_name)


def _read_tsv_header(src_path: Path) -> list[str]:
    """Read and validate the header row of a TSV file."""
    _ensure_csv_field_size_limit()
    with src_path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.reader(handle, delimiter="\t")
        header = next(reader, None)
    if not header:
        raise ValueError(f"TSV file has no header: {src_path}")
    return header


def _iter_column_batches(
    src_path: Path,
    cols: Sequence[str],
    *,
    force_csv: bool = False,
) -> Iterator[tuple[pa.Array | list[str], ...]]:
    """Stream selected TSV columns via PyArrow or chunked csv.reader.

    Callers that want automatic fallback on ``pa.ArrowInvalid`` or
    ``pa.ArrowCapacityError`` should catch those errors around the full
    pass and restart from the beginning with ``force_csv=True`` so
    partially yielded Arrow batches are never mixed with CSV rows.
    """
    if not force_csv:
        unique_cols = list(dict.fromkeys(cols))
        col_positions = [unique_cols.index(c) for c in cols]
        read_opts = pacsv.ReadOptions(block_size=_ARROW_BLOCK_SIZE)
        parse_opts = pacsv.ParseOptions(delimiter="\t")
        convert_opts = pacsv.ConvertOptions(
            include_columns=unique_cols,
            column_types={c: pa.large_string() for c in unique_cols},
            strings_can_be_null=False,
            quoted_strings_can_be_null=False,
            null_values=[],
        )
        with pacsv.open_csv(
            src_path,
            read_options=read_opts,
            parse_options=parse_opts,
            convert_options=convert_opts,
        ) as reader:
            while True:
                try:
                    batch = reader.read_next_batch()
                except StopIteration:
                    break
                if batch.num_rows > 0:
                    yield tuple(batch.column(i) for i in col_positions)
        return

    _ensure_csv_field_size_limit()
    with src_path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.reader(handle, delimiter="\t")
        header = next(reader, None)
        if not header:
            raise ValueError(f"TSV file has no header: {src_path}")
        col_indices = [header.index(c) for c in cols]
        n_cols = len(col_indices)
        buffers: list[list[str]] = [[] for _ in range(n_cols)]
        row_count = 0
        for row in reader:
            if not row:
                continue
            row_len = len(row)
            for out_i, col_i in enumerate(col_indices):
                buffers[out_i].append(row[col_i] if col_i < row_len else "")
            row_count += 1
            if row_count >= _CSV_BATCH_ROWS:
                yield tuple(buffers)
                buffers = [[] for _ in range(n_cols)]
                row_count = 0
        if row_count > 0:
            yield tuple(buffers)


def _encode_batch_column(
    col: pa.Array | list[str],
) -> tuple[list[str], np.ndarray]:
    """Dictionary-encode one Arrow array or Python string batch."""
    if isinstance(col, pa.Array):
        dict_arr = col.dictionary_encode()
        if dict_arr.null_count:
            raise pa.ArrowInvalid("Unexpected null value in TSV column.")
        vals = dict_arr.dictionary.to_pylist()
        indices = dict_arr.indices.to_numpy(zero_copy_only=False)
        return vals, indices

    seen: dict[str, int] = {}
    vals_list: list[str] = []
    idx_list: list[int] = []
    for item in col:
        code = seen.get(item)
        if code is None:
            code = len(vals_list)
            seen[item] = code
            vals_list.append(item)
        idx_list.append(code)
    return vals_list, np.asarray(idx_list, dtype=np.int32)


def _compact_edge_buffer(
    buf_keys: list[np.ndarray],
    buf_counts: list[np.ndarray],
) -> tuple[np.ndarray, np.ndarray]:
    """Sort and sum buffered ``(uint64 key, int64 count)`` chunks."""
    if not buf_keys:
        return (
            np.zeros(0, dtype=np.uint64),
            np.zeros(0, dtype=np.int64),
        )
    keys = buf_keys[0] if len(buf_keys) == 1 else np.concatenate(buf_keys)
    counts = (
        buf_counts[0] if len(buf_counts) == 1 else np.concatenate(buf_counts)
    )
    if keys.size == 0:
        return keys, counts
    order = np.argsort(keys)
    keys_s = keys[order]
    counts_s = counts[order]
    if keys_s.size == 1:
        return keys_s, counts_s
    starts = np.empty(keys_s.size, dtype=bool)
    starts[0] = True
    starts[1:] = keys_s[1:] != keys_s[:-1]
    start_idx = np.flatnonzero(starts)
    if start_idx.size == keys_s.size:
        return keys_s, counts_s
    return keys_s[start_idx], np.add.reduceat(counts_s, start_idx)


def _normalize_group_memo(
    raw: str,
    norm_cache: dict[str, str],
    *,
    normalize_paths: bool,
    apply_massive_quirks: bool,
) -> str:
    """Return memoized normalized run key (or ``""`` if blank)."""
    cached = norm_cache.get(raw)
    if cached is not None:
        return cached
    stripped = raw.strip()
    if not stripped:
        norm = ""
    elif normalize_paths:
        norm = normalize_remote_path(
            stripped, apply_massive_quirks=apply_massive_quirks
        )
    else:
        norm = stripped
    norm_cache[raw] = norm
    return norm


def _proforma_memo(raw: str, proforma_cache: dict[str, str]) -> str:
    """Return memoized ProForma 2.0 string for an annotation."""
    cached = proforma_cache.get(raw)
    if cached is None:
        cached = to_proforma(raw)
        proforma_cache[raw] = cached
    return cached


def _charge_memo(raw: str, charge_cache: dict[str, int | None]) -> int | None:
    """Return memoized parsed integer charge (or ``None``)."""
    if raw in charge_cache:
        return charge_cache[raw]
    parsed = parse_charge_value(raw)
    charge_cache[raw] = parsed
    return parsed


def _scan_pass1a(
    src_path: Path,
    cols: Sequence[str],
    *,
    max_psms: int,
    normalize_paths: bool,
    apply_massive_quirks: bool,
    norm_cache: dict[str, str],
    proforma_cache: dict[str, str],
    charge_cache: dict[str, int | None],
    force_csv: bool,
) -> _Pass1AResult:
    """Discover runs, datasets, peptidoform totals, and over-cap IDs."""
    raw_run_names: list[str] = []
    raw_run_to_id: dict[str, int] = {}
    orig_raw_counts = np.zeros(0, dtype=np.int64)
    pep_to_id: dict[tuple[str, int | None], int] = {}
    pep_keys: list[tuple[str, int | None]] = []
    pep_totals_buf: array[int] = array("Q")
    unkeyed_psms = 0
    psms_before = 0

    for g_col, a_col, c_col in _iter_column_batches(
        src_path, cols, force_csv=force_csv
    ):
        g_vals, g_idx = _encode_batch_column(g_col)
        a_vals, a_idx = _encode_batch_column(a_col)
        c_vals, c_idx = _encode_batch_column(c_col)

        g_run_ids = np.empty(len(g_vals), dtype=np.int64)
        for i, raw_g in enumerate(g_vals):
            norm_g = _normalize_group_memo(
                raw_g,
                norm_cache,
                normalize_paths=normalize_paths,
                apply_massive_quirks=apply_massive_quirks,
            )
            if not norm_g:
                g_run_ids[i] = -1
            else:
                rid = raw_run_to_id.get(norm_g)
                if rid is None:
                    rid = len(raw_run_names)
                    raw_run_to_id[norm_g] = rid
                    raw_run_names.append(norm_g)
                g_run_ids[i] = rid

        row_runs = g_run_ids[g_idx]
        valid_idx = np.flatnonzero(row_runs >= 0)
        if valid_idx.size == 0:
            continue

        psms_before += int(valid_idx.size)
        valid_runs = row_runs[valid_idx]
        n_runs_now = len(raw_run_names)
        bc = np.bincount(valid_runs, minlength=n_runs_now)
        if bc.size > orig_raw_counts.size:
            grown = np.zeros(bc.size, dtype=np.int64)
            grown[: orig_raw_counts.size] = orig_raw_counts
            orig_raw_counts = grown
        orig_raw_counts[: bc.size] += bc

        a_unkeyed = np.fromiter(
            (not raw_a.strip() for raw_a in a_vals),
            dtype=bool,
            count=len(a_vals),
        )
        row_unkeyed = a_unkeyed[a_idx[valid_idx]]
        n_unkeyed = int(row_unkeyed.sum())
        unkeyed_psms += n_unkeyed

        keyed_rows = valid_idx[~row_unkeyed]
        if keyed_rows.size == 0:
            continue

        a_norm = [
            "" if a_unkeyed[i] else _proforma_memo(raw_a, proforma_cache)
            for i, raw_a in enumerate(a_vals)
        ]
        c_parsed = [_charge_memo(raw_c, charge_cache) for raw_c in c_vals]

        pair_keys = (
            a_idx[keyed_rows].astype(np.uint64) << np.uint64(32)
        ) | c_idx[keyed_rows].astype(np.uint64)
        uniq_pairs, pair_counts = np.unique(pair_keys, return_counts=True)
        for pk, cnt in zip(
            uniq_pairs.tolist(), pair_counts.tolist(), strict=True
        ):
            key = (a_norm[pk >> 32], c_parsed[pk & 0xFFFFFFFF])
            pid = pep_to_id.get(key)
            if pid is None:
                pid = len(pep_keys)
                pep_to_id[key] = pid
                pep_keys.append(key)
                pep_totals_buf.append(cnt)
            else:
                pep_totals_buf[pid] += cnt

    sorted_run_names = sorted(raw_run_names)
    num_runs = len(sorted_run_names)
    if num_runs >= _U32_LIMIT:
        raise ValueError(
            f"Too many unique runs for uint32 packing: {num_runs}"
        )
    run_id_map = {name: i for i, name in enumerate(sorted_run_names)}
    orig_run_counts = np.zeros(num_runs, dtype=np.int64)
    for raw_idx, name in enumerate(raw_run_names):
        orig_run_counts[run_id_map[name]] = orig_raw_counts[raw_idx]

    run_ds_names = [
        extract_dataset_id(name) or "local" for name in sorted_run_names
    ]
    ds_names = sorted(set(run_ds_names))
    ds_to_id = {name: i for i, name in enumerate(ds_names)}
    run_to_ds = np.array(
        [ds_to_id[name] for name in run_ds_names], dtype=np.int32
    )
    orig_ds_counts = np.zeros(len(ds_names), dtype=np.int64)
    if num_runs > 0:
        np.add.at(orig_ds_counts, run_to_ds, orig_run_counts)

    pep_totals = np.asarray(pep_totals_buf, dtype=np.int64)
    overcap_keys = [
        pep_keys[i] for i in np.flatnonzero(pep_totals > max_psms).tolist()
    ]
    if len(overcap_keys) >= _U32_LIMIT:
        raise ValueError(
            "Too many over-cap peptidoforms for uint32 packing: "
            f"{len(overcap_keys)}"
        )
    overcap_keys.sort(
        key=lambda item: (item[0], item[1] is None, item[1] or 0)
    )
    overcap_lookup = {key: i for i, key in enumerate(overcap_keys)}
    del pep_to_id, pep_keys, pep_totals_buf

    return _Pass1AResult(
        sorted_run_names=sorted_run_names,
        ds_names=ds_names,
        run_id_map=run_id_map,
        run_to_ds=run_to_ds,
        orig_run_counts=orig_run_counts,
        orig_ds_counts=orig_ds_counts,
        pep_totals=pep_totals,
        overcap_lookup=overcap_lookup,
        unkeyed_psms=unkeyed_psms,
        psms_before=psms_before,
    )


def _scan_pass1b(
    src_path: Path,
    cols: Sequence[str],
    *,
    pass1a: _Pass1AResult,
    normalize_paths: bool,
    apply_massive_quirks: bool,
    norm_cache: dict[str, str],
    proforma_cache: dict[str, str],
    charge_cache: dict[str, int | None],
    force_csv: bool,
) -> _Pass1BResult:
    """Build sorted CSR edge arrays for over-cap peptidoforms."""
    num_runs = len(pass1a.sorted_run_names)
    num_ds = len(pass1a.ds_names)
    num_overcap = len(pass1a.overcap_lookup)
    run_id_map = pass1a.run_id_map
    overcap_lookup = pass1a.overcap_lookup
    raw_run_cache: dict[str, int] = {}

    base_run_counts = np.zeros(num_runs, dtype=np.int64)
    buf_keys: list[np.ndarray] = []
    buf_counts: list[np.ndarray] = []
    buf_len = 0
    next_compact = _COMPACT_THRESHOLD

    for g_col, a_col, c_col in _iter_column_batches(
        src_path, cols, force_csv=force_csv
    ):
        g_vals, g_idx = _encode_batch_column(g_col)
        a_vals, a_idx = _encode_batch_column(a_col)
        c_vals, c_idx = _encode_batch_column(c_col)

        g_run_ids = np.empty(len(g_vals), dtype=np.int64)
        for i, raw_g in enumerate(g_vals):
            rid = raw_run_cache.get(raw_g)
            if rid is None:
                norm_g = _normalize_group_memo(
                    raw_g,
                    norm_cache,
                    normalize_paths=normalize_paths,
                    apply_massive_quirks=apply_massive_quirks,
                )
                rid = run_id_map.get(norm_g, -1) if norm_g else -1
                raw_run_cache[raw_g] = rid
            g_run_ids[i] = rid

        row_runs = g_run_ids[g_idx]
        valid_idx = np.flatnonzero(row_runs >= 0)
        if valid_idx.size == 0:
            continue

        valid_runs = row_runs[valid_idx]

        a_unkeyed = np.fromiter(
            (not raw_a.strip() for raw_a in a_vals),
            dtype=bool,
            count=len(a_vals),
        )
        row_unkeyed = a_unkeyed[a_idx[valid_idx]]
        if bool(np.any(row_unkeyed)):
            base_run_counts += np.bincount(
                valid_runs[row_unkeyed], minlength=num_runs
            )

        keyed_rows = valid_idx[~row_unkeyed]
        if keyed_rows.size == 0:
            continue

        a_norm = [
            "" if a_unkeyed[i] else _proforma_memo(raw_a, proforma_cache)
            for i, raw_a in enumerate(a_vals)
        ]
        c_parsed = [_charge_memo(raw_c, charge_cache) for raw_c in c_vals]

        pair_keys = (
            a_idx[keyed_rows].astype(np.uint64) << np.uint64(32)
        ) | c_idx[keyed_rows].astype(np.uint64)
        uniq_pairs, pair_inv = np.unique(pair_keys, return_inverse=True)
        pair_oc = np.fromiter(
            (
                overcap_lookup.get(
                    (a_norm[pk >> 32], c_parsed[pk & 0xFFFFFFFF]), -1
                )
                for pk in uniq_pairs.tolist()
            ),
            dtype=np.int64,
            count=uniq_pairs.size,
        )
        row_oc = pair_oc[pair_inv]
        keyed_runs = row_runs[keyed_rows]

        mand_mask = row_oc < 0
        if bool(np.any(mand_mask)):
            base_run_counts += np.bincount(
                keyed_runs[mand_mask], minlength=num_runs
            )

        oc_mask = ~mand_mask
        if bool(np.any(oc_mask)):
            edge_keys = (
                row_oc[oc_mask].astype(np.uint64) << np.uint64(32)
            ) | keyed_runs[oc_mask].astype(np.uint64)
            u_keys, u_counts = np.unique(edge_keys, return_counts=True)
            buf_keys.append(u_keys)
            buf_counts.append(u_counts.astype(np.int64, copy=False))
            buf_len += int(u_keys.size)
            if len(buf_keys) > 1 and buf_len >= next_compact:
                m_keys, m_counts = _compact_edge_buffer(buf_keys, buf_counts)
                buf_keys = [m_keys]
                buf_counts = [m_counts]
                buf_len = int(m_keys.size)
                next_compact = max(_COMPACT_THRESHOLD, 2 * buf_len)

    all_keys, all_counts = _compact_edge_buffer(buf_keys, buf_counts)
    edge_pep_ids = (all_keys >> np.uint64(32)).astype(np.int64)
    edge_run_ids = (all_keys & np.uint64(0xFFFFFFFF)).astype(np.int32)
    indptr = np.zeros(num_overcap + 1, dtype=np.int64)
    if edge_pep_ids.size > 0:
        np.cumsum(
            np.bincount(edge_pep_ids, minlength=num_overcap), out=indptr[1:]
        )

    edge_counts = (
        all_counts.astype(np.int32)
        if all_counts.size == 0 or int(all_counts.max()) <= _INT32_MAX
        else all_counts
    )
    base_ds_counts = np.zeros(num_ds, dtype=np.int64)
    if num_runs > 0:
        np.add.at(base_ds_counts, pass1a.run_to_ds, base_run_counts)

    return _Pass1BResult(
        indptr=indptr,
        edge_keys=all_keys,
        edge_run_ids=edge_run_ids,
        edge_counts=edge_counts,
        base_run_counts=base_run_counts,
        base_ds_counts=base_ds_counts,
    )


def _compute_count_distribution(counts: np.ndarray) -> CountDistribution:
    """Compute min, median, mean, p95, and max over a count array."""
    if counts.size == 0:
        return CountDistribution(
            min_psms=0,
            median_psms=0.0,
            mean_psms=0.0,
            p95_psms=0.0,
            max_psms=0,
        )
    vals = counts.astype(np.float64, copy=False)
    return CountDistribution(
        min_psms=int(counts.min()),
        median_psms=float(np.median(vals)),
        mean_psms=float(vals.mean()),
        p95_psms=float(np.percentile(vals, 95)),
        max_psms=int(counts.max()),
    )


def _compute_source_distribution(
    counts: np.ndarray,
) -> SourceDistributionStats:
    """Compute coverage and active-source balance/diversity metrics."""
    total_sources = int(counts.size)
    active = counts[counts > 0]
    covered = int(active.size)
    coverage_pct = (
        100.0 * covered / total_sources if total_sources > 0 else 0.0
    )
    if covered == 0:
        return SourceDistributionStats(
            total_sources=total_sources,
            covered_sources=0,
            coverage_pct=0.0,
            min_psms=0,
            median_psms=0.0,
            mean_psms=0.0,
            p95_psms=0.0,
            max_psms=0,
            top1_share_pct=0.0,
            top5_share_pct=0.0,
            top10_share_pct=0.0,
            gini_coefficient=0.0,
            effective_count=0.0,
            normalized_entropy=0.0,
        )

    sorted_f = np.sort(active.astype(np.float64))
    total_psms = float(sorted_f.sum())
    top1 = 100.0 * float(sorted_f[-1]) / total_psms
    top5 = 100.0 * float(sorted_f[-5:].sum()) / total_psms
    top10 = 100.0 * float(sorted_f[-10:].sum()) / total_psms

    if covered == 1:
        gini = 0.0
        eff_count = 1.0
        norm_entropy = 1.0
    else:
        idx = np.arange(1, covered + 1, dtype=np.float64)
        raw_gini = float(
            np.sum((2.0 * idx - covered - 1.0) * sorted_f)
            / (covered * total_psms)
        )
        gini = max(0.0, min(1.0, raw_gini))
        probs = sorted_f / total_psms
        entropy = max(0.0, float(-np.sum(probs * np.log(probs))))
        eff_count = math.exp(entropy)
        norm_entropy = max(0.0, min(1.0, entropy / math.log(covered)))

    return SourceDistributionStats(
        total_sources=total_sources,
        covered_sources=covered,
        coverage_pct=coverage_pct,
        min_psms=int(sorted_f[0]),
        median_psms=float(np.median(sorted_f)),
        mean_psms=float(total_psms / covered),
        p95_psms=float(np.percentile(sorted_f, 95)),
        max_psms=int(sorted_f[-1]),
        top1_share_pct=top1,
        top5_share_pct=top5,
        top10_share_pct=top10,
        gini_coefficient=gini,
        effective_count=eff_count,
        normalized_entropy=norm_entropy,
    )


def _count_distinct_per_row(
    pep_ids: np.ndarray,
    group_ids: np.ndarray,
    num_peps: int,
) -> np.ndarray:
    """Count unique ``group_ids`` per ``pep_id`` row."""
    if pep_ids.size == 0 or num_peps == 0:
        return np.zeros(num_peps, dtype=np.int64)
    max_group = int(group_ids.max())
    if num_peps < _U32_LIMIT and max_group < _U32_LIMIT:
        keys = (pep_ids.astype(np.uint64) << np.uint64(32)) | (
            group_ids.astype(np.uint64)
        )
        uniq = np.unique(keys)
        return np.bincount(
            (uniq >> np.uint64(32)).astype(np.int64), minlength=num_peps
        )
    order = np.lexsort((group_ids, pep_ids))
    pep_s = pep_ids[order]
    grp_s = group_ids[order]
    is_new = np.empty(pep_s.size, dtype=bool)
    is_new[0] = True
    is_new[1:] = (pep_s[1:] != pep_s[:-1]) | (grp_s[1:] != grp_s[:-1])
    return np.bincount(pep_s[is_new], minlength=num_peps)


def _compute_per_peptidoform_diversity(
    indptr: np.ndarray,
    edge_ds_ids: np.ndarray,
    edge_quotas: np.ndarray,
    max_psms: int,
) -> PerPeptidoformDiversityStats:
    """Compute per-peptidoform dataset/run saturation across M rows."""
    num_peps = int(indptr.size - 1)
    if num_peps <= 0:
        return PerPeptidoformDiversityStats(
            capped_peptidoforms=0,
            mean_datasets=0.0,
            median_datasets=0.0,
            mean_max_possible_datasets=0.0,
            dataset_saturation_pct=0.0,
            full_dataset_diversity_pct=0.0,
            mean_runs=0.0,
            median_runs=0.0,
            mean_max_possible_runs=0.0,
            run_saturation_pct=0.0,
            full_run_diversity_pct=0.0,
        )

    deg = np.diff(indptr)
    pep_id_dtype = np.int32 if num_peps <= _INT32_MAX else np.int64
    edge_pep_ids = np.repeat(np.arange(num_peps, dtype=pep_id_dtype), deg)
    sel_mask = edge_quotas > 0

    avail_runs = deg
    max_runs = np.minimum(max_psms, avail_runs)
    sel_runs = np.bincount(edge_pep_ids[sel_mask], minlength=num_peps)

    avail_ds = _count_distinct_per_row(edge_pep_ids, edge_ds_ids, num_peps)
    max_ds = np.minimum(max_psms, avail_ds)
    sel_ds = _count_distinct_per_row(
        edge_pep_ids[sel_mask], edge_ds_ids[sel_mask], num_peps
    )

    return PerPeptidoformDiversityStats(
        capped_peptidoforms=num_peps,
        mean_datasets=float(sel_ds.mean()),
        median_datasets=float(np.median(sel_ds)),
        mean_max_possible_datasets=float(max_ds.mean()),
        dataset_saturation_pct=float((sel_ds / max_ds).mean() * 100.0),
        full_dataset_diversity_pct=float((sel_ds == max_ds).mean() * 100.0),
        mean_runs=float(sel_runs.mean()),
        median_runs=float(np.median(sel_runs)),
        mean_max_possible_runs=float(max_runs.mean()),
        run_saturation_pct=float((sel_runs / max_runs).mean() * 100.0),
        full_run_diversity_pct=float((sel_runs == max_runs).mean() * 100.0),
    )


def _compute_top_datasets(
    ds_names: Sequence[str],
    run_to_ds: np.ndarray,
    orig_ds_counts: np.ndarray,
    final_ds_counts: np.ndarray,
    orig_run_counts: np.ndarray,
    final_run_counts: np.ndarray,
) -> tuple[DatasetShiftEntry, ...]:
    """Return top-10 datasets sorted by ``psms_before`` descending."""
    num_ds = len(ds_names)
    if num_ds == 0:
        return ()
    total_before = int(orig_ds_counts.sum())
    total_after = int(final_ds_counts.sum())
    runs_before = np.bincount(run_to_ds[orig_run_counts > 0], minlength=num_ds)
    runs_after = np.bincount(run_to_ds[final_run_counts > 0], minlength=num_ds)
    top_ids = sorted(
        range(num_ds),
        key=lambda d: (-int(orig_ds_counts[d]), ds_names[d]),
    )[:_TOP_DATASETS_LIMIT]
    return tuple(
        DatasetShiftEntry(
            dataset_id=ds_names[d],
            psms_before=int(orig_ds_counts[d]),
            share_before_pct=(
                100.0 * int(orig_ds_counts[d]) / total_before
                if total_before > 0
                else 0.0
            ),
            psms_after=int(final_ds_counts[d]),
            share_after_pct=(
                100.0 * int(final_ds_counts[d]) / total_after
                if total_after > 0
                else 0.0
            ),
            runs_before=int(runs_before[d]),
            runs_after=int(runs_after[d]),
        )
        for d in top_ids
    )


def _emit_filtered_tsv(
    src_path: Path,
    out_path: Path,
    *,
    header: Sequence[str],
    group_idx: int,
    ann_idx: int,
    chg_idx: int,
    max_psms: int,
    seed: int,
    pass1a: _Pass1AResult,
    edge_keys: np.ndarray,
    edge_counts: np.ndarray,
    edge_quotas: np.ndarray,
    normalize_paths: bool,
    apply_massive_quirks: bool,
    norm_cache: dict[str, str],
    proforma_cache: dict[str, str],
    charge_cache: dict[str, int | None],
) -> int:
    """Stream Pass 2 emission with ProForma conversion and sampling."""
    _ensure_csv_field_size_limit()
    out_path.parent.mkdir(parents=True, exist_ok=True)

    run_id_map = pass1a.run_id_map
    overcap_lookup = pass1a.overcap_lookup
    raw_run_cache: dict[str, int] = {}
    has_overcap = bool(overcap_lookup)

    rng = random.Random(seed)
    full_edge_keys: set[int] = set()
    k1_countdown: dict[int, int] = {}
    partial_state: dict[int, list[int]] = {}

    if has_overcap and edge_keys.size > 0:
        sel = np.flatnonzero(edge_quotas > 0)
        for key, cnt, quota in zip(
            edge_keys[sel].tolist(),
            edge_counts[sel].tolist(),
            edge_quotas[sel].tolist(),
            strict=True,
        ):
            if quota == cnt:
                full_edge_keys.add(key)
            elif max_psms == 1:
                k1_countdown[key] = rng.randrange(cnt)
            else:
                partial_state[key] = [quota, cnt]

    rows_written = 0
    with (
        src_path.open(
            "r", encoding="utf-8", newline="", buffering=_PASS2_BUFFER_BYTES
        ) as in_handle,
        out_path.open(
            "w", encoding="utf-8", newline="", buffering=_PASS2_BUFFER_BYTES
        ) as out_handle,
    ):
        reader = csv.reader(in_handle, delimiter="\t")
        writer = csv.writer(out_handle, delimiter="\t", lineterminator="\n")
        next(reader, None)
        writer.writerow(header)

        for row in reader:
            if not row or group_idx >= len(row):
                continue
            raw_g = row[group_idx]
            rid = raw_run_cache.get(raw_g)
            if rid is None:
                norm_g = _normalize_group_memo(
                    raw_g,
                    norm_cache,
                    normalize_paths=normalize_paths,
                    apply_massive_quirks=apply_massive_quirks,
                )
                rid = run_id_map.get(norm_g, -1) if norm_g else -1
                raw_run_cache[raw_g] = rid
            if rid < 0:
                continue

            row_len = len(row)
            raw_ann = row[ann_idx] if ann_idx < row_len else ""
            if not raw_ann.strip():
                writer.writerow(row)
                rows_written += 1
                continue

            proforma = _proforma_memo(raw_ann, proforma_cache)
            if has_overcap:
                raw_chg = row[chg_idx] if chg_idx < row_len else ""
                charge = _charge_memo(raw_chg, charge_cache)
                oc_id = overcap_lookup.get((proforma, charge))
                if oc_id is not None:
                    edge_key = (oc_id << 32) | rid
                    if edge_key not in full_edge_keys:
                        if max_psms == 1:
                            rem = k1_countdown.get(edge_key)
                            if rem is None:
                                continue
                            if rem == 0:
                                del k1_countdown[edge_key]
                            else:
                                k1_countdown[edge_key] = rem - 1
                                continue
                        else:
                            state = partial_state.get(edge_key)
                            if state is None:
                                continue
                            need, avail = state
                            if need == avail or rng.randrange(avail) < need:
                                need -= 1
                                keep = True
                            else:
                                keep = False
                            avail -= 1
                            if need == 0:
                                del partial_state[edge_key]
                            else:
                                state[0] = need
                                state[1] = avail
                            if not keep:
                                continue

            row[ann_idx] = proforma
            writer.writerow(row)
            rows_written += 1

    if k1_countdown or partial_state:
        raise RuntimeError(
            "Pass 2 ended with unfulfilled sampling quotas; input TSV may "
            "have changed during filtering."
        )
    return rows_written


def _format_source_block(
    label: str,
    before: SourceDistributionStats,
    after: SourceDistributionStats,
) -> list[str]:
    """Format side-by-side before/after metrics for datasets or runs."""
    return [
        f"  {label}:",
        (
            f"    Covered         : {before.covered_sources:,}/"
            f"{before.total_sources:,} ({before.coverage_pct:.2f}%) -> "
            f"{after.covered_sources:,}/{after.total_sources:,} "
            f"({after.coverage_pct:.2f}%)"
        ),
        (
            f"    PSMs min/med/mn : {before.min_psms:,}/"
            f"{before.median_psms:.1f}/{before.mean_psms:.1f} -> "
            f"{after.min_psms:,}/{after.median_psms:.1f}/{after.mean_psms:.1f}"
        ),
        (
            f"    PSMs p95/max    : {before.p95_psms:.1f}/{before.max_psms:,}"
            f" -> {after.p95_psms:.1f}/{after.max_psms:,}"
        ),
        (
            f"    Top 1/5/10 %    : {before.top1_share_pct:.2f}/"
            f"{before.top5_share_pct:.2f}/{before.top10_share_pct:.2f}% -> "
            f"{after.top1_share_pct:.2f}/{after.top5_share_pct:.2f}/"
            f"{after.top10_share_pct:.2f}%"
        ),
        (
            f"    Gini            : {before.gini_coefficient:.4f} -> "
            f"{after.gini_coefficient:.4f}"
        ),
        (
            f"    Effective count : {before.effective_count:.2f} -> "
            f"{after.effective_count:.2f}"
        ),
        (
            f"    Norm. entropy   : {before.normalized_entropy:.4f} -> "
            f"{after.normalized_entropy:.4f}"
        ),
    ]


def format_coverage_report(report: FilterCoverageReport) -> str:
    """Format a human-readable source coverage and diversity report.

    Parameters
    ----------
    report : FilterCoverageReport
        Completed coverage report returned by :func:`filter_psms_tsv`.

    Returns
    -------
    str
        Multi-line plain-text report suitable for writing to
        ``source_coverage_report.txt``.
    """
    w = report.weights
    pb = report.peptidoform_psms_before
    pa_dist = report.peptidoform_psms_after
    div = report.per_peptidoform_diversity
    lines = [
        "=== SOURCE COVERAGE & DIVERSITY REPORT ===",
        "",
        "Configuration & Optimization:",
        f"  Max PSMs per peptidoform : {report.max_psms_per_peptidoform}",
        f"  Seed                     : {report.seed}",
        (
            f"  Passes                   : {report.passes_completed}/"
            f"{report.max_passes} (converged={report.converged})"
        ),
        (
            f"  Weights                  : w_D={w.w_dataset}, w_R={w.w_run}, "
            f"u_D={w.u_dataset}, u_R={w.u_run}"
        ),
        (
            f"  Objective (init -> final): {report.objective_after_init:.6f} "
            f"-> {report.objective_final:.6f}"
        ),
        "",
        "PSM & Peptidoform Summary:",
        (
            f"  PSMs before -> after     : {report.psms_before:,} -> "
            f"{report.psms_after:,} ({report.psm_retention_pct:.2f}% retained)"
        ),
        f"  Unique peptidoform ions  : {report.unique_peptidoform_ions:,}",
        f"  Uncapped (<= k)          : {report.uncapped_peptidoform_ions:,}",
        f"  Capped (> k)             : {report.capped_peptidoform_ions:,}",
        f"  Unkeyed PSMs (retained)  : {report.unkeyed_psms:,}",
        (
            f"  PSMs/peptidoform before  : min={pb.min_psms:,}, "
            f"med={pb.median_psms:.1f}, mean={pb.mean_psms:.2f}, "
            f"p95={pb.p95_psms:.1f}, max={pb.max_psms:,}"
        ),
        (
            f"  PSMs/peptidoform after   : min={pa_dist.min_psms:,}, "
            f"med={pa_dist.median_psms:.1f}, mean={pa_dist.mean_psms:.2f}, "
            f"p95={pa_dist.p95_psms:.1f}, max={pa_dist.max_psms:,}"
        ),
        "",
        "Global Source Coverage & Balance (Before -> After):",
        *_format_source_block(
            "Datasets", report.datasets_before, report.datasets_after
        ),
        *_format_source_block("Runs", report.runs_before, report.runs_after),
        "",
        "Per-Peptidoform Source Diversity (Capped Peptidoforms):",
        f"  Capped peptidoforms      : {div.capped_peptidoforms:,}",
        (
            f"  Datasets mean/med/max    : {div.mean_datasets:.2f}/"
            f"{div.median_datasets:.1f}/{div.mean_max_possible_datasets:.2f} "
            f"(sat={div.dataset_saturation_pct:.2f}%, "
            f"full={div.full_dataset_diversity_pct:.2f}%)"
        ),
        (
            f"  Runs mean/med/max        : {div.mean_runs:.2f}/"
            f"{div.median_runs:.1f}/{div.mean_max_possible_runs:.2f} "
            f"(sat={div.run_saturation_pct:.2f}%, "
            f"full={div.full_run_diversity_pct:.2f}%)"
        ),
        "",
        "Top Datasets (Before vs. After):",
    ]
    if not report.top_datasets:
        lines.append("  (none)")
    else:
        lines.append(
            f"  {'Dataset':<16} {'Before':>10} {'Share%':>8} "
            f"{'After':>10} {'Share%':>8} {'RunsB':>6} {'RunsA':>6}"
        )
        lines.extend(
            f"  {entry.dataset_id:<16} {entry.psms_before:>10,} "
            f"{entry.share_before_pct:>7.2f}% {entry.psms_after:>10,} "
            f"{entry.share_after_pct:>7.2f}% {entry.runs_before:>6,} "
            f"{entry.runs_after:>6,}"
            for entry in report.top_datasets
        )
    return "\n".join(lines) + "\n"


def filter_psms_tsv(
    tsv_file_path: str | Path,
    output_tsv_path: str | Path,
    *,
    max_psms_per_peptidoform: int = 1,
    group_column: str = "filename",
    annotation_column: str = "annotation",
    charge_column: str = "charge",
    seed: int = 42,
    max_passes: int = 3,
    normalize_paths: bool = True,
    apply_massive_quirks: bool = True,
    weights: DiversityWeights | None = None,
    report_path: str | Path | None = None,
    stats_json_path: str | Path | None = None,
) -> FilterCoverageReport:
    """Stream-filter a MassIVE-KB TSV for maximal source diversity.

    Converts non-empty peptide annotations to HUPO-PSI ProForma 2.0
    (keeping precursor charge separate), caps PSMs per unique
    ``(proforma, charge)`` ion at ``max_psms_per_peptidoform`` using
    coupled concave-over-modular optimization, and emits optional text
    and JSON before/after source coverage reports.

    Parameters
    ----------
    tsv_file_path : str or Path
        Input tab-separated metadata file.
    output_tsv_path : str or Path
        Destination path for the filtered, ProForma-normalized TSV.
    max_psms_per_peptidoform : int, default=1
        Maximum retained PSMs per unique ``(proforma, charge)`` ion
        (``>= 1``).
    group_column : str, default="filename"
        Column identifying each LC-MS run path.
    annotation_column : str, default="annotation"
        Column containing peptide annotations to convert and key on.
    charge_column : str, default="charge"
        Column containing precursor charge values.
    seed : int, default=42
        Deterministic integer seed for tie-breaking and within-run
        sampling.
    max_passes : int, default=3
        Maximum optimization passes for :func:`solve_diverse_quotas`.
    normalize_paths : bool, default=True
        If ``True``, normalize ``group_column`` via
        :func:`normalize_remote_path` before identifying runs/datasets.
    apply_massive_quirks : bool, default=True
        If ``True``, apply MassIVE-KB dataset path rewrites during
        normalization.
    weights : DiversityWeights or None, default=None
        Objective weights; defaults to ``DiversityWeights()``.
    report_path : str or Path or None, default=None
        Optional destination path for ``source_coverage_report.txt``.
    stats_json_path : str or Path or None, default=None
        Optional destination path for ``source_coverage_stats.json``.

    Returns
    -------
    FilterCoverageReport
        Before/after coverage, concentration, and solver diagnostics.
    """
    k = _require_int_param(
        max_psms_per_peptidoform, "max_psms_per_peptidoform", min_value=1
    )
    if k > _INT32_MAX:
        raise ValueError(
            f"max_psms_per_peptidoform must be <= {_INT32_MAX}, got {k}."
        )
    passes_limit = _require_int_param(max_passes, "max_passes", min_value=1)
    seed_val = _require_int_param(seed, "seed")
    w = DiversityWeights() if weights is None else weights

    src_path = Path(tsv_file_path)
    out_path = Path(output_tsv_path)
    if src_path.resolve() == out_path.resolve():
        raise ValueError(
            "output_tsv_path must differ from tsv_file_path to avoid "
            "truncating input."
        )

    header = _read_tsv_header(src_path)
    group_idx = _validate_required_column(
        header,
        group_column,
        role="group_column",
        src_path=src_path,
        mention_disable_flag=False,
    )
    ann_idx = _validate_required_column(
        header,
        annotation_column,
        role="annotation_column",
        src_path=src_path,
        mention_disable_flag=True,
    )
    chg_idx = _validate_required_column(
        header,
        charge_column,
        role="charge_column",
        src_path=src_path,
        mention_disable_flag=True,
    )

    cols = (group_column, annotation_column, charge_column)
    use_csv = len(header) != len(set(header))
    norm_cache: dict[str, str] = {}
    proforma_cache: dict[str, str] = {}
    charge_cache: dict[str, int | None] = {}

    if use_csv:
        pass1a = _scan_pass1a(
            src_path,
            cols,
            max_psms=k,
            normalize_paths=normalize_paths,
            apply_massive_quirks=apply_massive_quirks,
            norm_cache=norm_cache,
            proforma_cache=proforma_cache,
            charge_cache=charge_cache,
            force_csv=True,
        )
    else:
        try:
            pass1a = _scan_pass1a(
                src_path,
                cols,
                max_psms=k,
                normalize_paths=normalize_paths,
                apply_massive_quirks=apply_massive_quirks,
                norm_cache=norm_cache,
                proforma_cache=proforma_cache,
                charge_cache=charge_cache,
                force_csv=False,
            )
        except (pa.ArrowInvalid, pa.ArrowCapacityError):
            use_csv = True
            pass1a = _scan_pass1a(
                src_path,
                cols,
                max_psms=k,
                normalize_paths=normalize_paths,
                apply_massive_quirks=apply_massive_quirks,
                norm_cache=norm_cache,
                proforma_cache=proforma_cache,
                charge_cache=charge_cache,
                force_csv=True,
            )

    num_overcap = len(pass1a.overcap_lookup)
    if num_overcap == 0:
        empty_indptr = np.zeros(1, dtype=np.int64)
        empty_keys = np.zeros(0, dtype=np.uint64)
        empty_counts = np.zeros(0, dtype=np.int32)
        empty_ds = np.zeros(0, dtype=np.int32)
        empty_quotas = np.zeros(0, dtype=np.int32)
        obj = compute_objective(
            pass1a.orig_ds_counts,
            pass1a.orig_run_counts,
            empty_indptr,
            empty_ds,
            empty_quotas,
            w,
        )
        final_run_counts = pass1a.orig_run_counts
        final_ds_counts = pass1a.orig_ds_counts
        passes_completed = 0
        converged = True
        obj_init = obj
        obj_final = obj
        csr_indptr = empty_indptr
        csr_keys = empty_keys
        csr_counts = empty_counts
        csr_ds = empty_ds
        csr_quotas = empty_quotas
    else:
        if use_csv:
            pass1b = _scan_pass1b(
                src_path,
                cols,
                pass1a=pass1a,
                normalize_paths=normalize_paths,
                apply_massive_quirks=apply_massive_quirks,
                norm_cache=norm_cache,
                proforma_cache=proforma_cache,
                charge_cache=charge_cache,
                force_csv=True,
            )
        else:
            try:
                pass1b = _scan_pass1b(
                    src_path,
                    cols,
                    pass1a=pass1a,
                    normalize_paths=normalize_paths,
                    apply_massive_quirks=apply_massive_quirks,
                    norm_cache=norm_cache,
                    proforma_cache=proforma_cache,
                    charge_cache=charge_cache,
                    force_csv=False,
                )
            except (pa.ArrowInvalid, pa.ArrowCapacityError):
                use_csv = True
                pass1b = _scan_pass1b(
                    src_path,
                    cols,
                    pass1a=pass1a,
                    normalize_paths=normalize_paths,
                    apply_massive_quirks=apply_massive_quirks,
                    norm_cache=norm_cache,
                    proforma_cache=proforma_cache,
                    charge_cache=charge_cache,
                    force_csv=True,
                )

        solver_res = solve_diverse_quotas(
            pass1b.indptr,
            pass1b.edge_run_ids,
            pass1b.edge_counts,
            pass1a.run_to_ds,
            pass1b.base_run_counts,
            pass1b.base_ds_counts,
            max_psms=k,
            seed=seed_val,
            max_passes=passes_limit,
            weights=w,
        )
        final_run_counts = solver_res.run_counts
        final_ds_counts = solver_res.ds_counts
        passes_completed = solver_res.passes_completed
        converged = solver_res.converged
        obj_init = solver_res.objective_after_init
        obj_final = solver_res.objective_final
        csr_indptr = pass1b.indptr
        csr_keys = pass1b.edge_keys
        csr_counts = pass1b.edge_counts
        csr_ds = pass1a.run_to_ds[pass1b.edge_run_ids]
        csr_quotas = solver_res.edge_quotas

    psms_after = _emit_filtered_tsv(
        src_path,
        out_path,
        header=header,
        group_idx=group_idx,
        ann_idx=ann_idx,
        chg_idx=chg_idx,
        max_psms=k,
        seed=seed_val,
        pass1a=pass1a,
        edge_keys=csr_keys,
        edge_counts=csr_counts,
        edge_quotas=csr_quotas,
        normalize_paths=normalize_paths,
        apply_massive_quirks=apply_massive_quirks,
        norm_cache=norm_cache,
        proforma_cache=proforma_cache,
        charge_cache=charge_cache,
    )

    expected_after = int(final_run_counts.sum())
    if psms_after != expected_after:
        raise RuntimeError(
            f"Pass 2 emitted {psms_after} rows, expected {expected_after}."
        )

    pep_totals = pass1a.pep_totals
    unique_ions = int(pep_totals.size)
    uncapped_ions = unique_ions - num_overcap
    pep_after_counts = np.minimum(pep_totals, k)
    psms_before = pass1a.psms_before
    retention_pct = (
        100.0 * psms_after / psms_before if psms_before > 0 else 0.0
    )

    report = FilterCoverageReport(
        max_psms_per_peptidoform=k,
        seed=seed_val,
        max_passes=passes_limit,
        passes_completed=passes_completed,
        converged=converged,
        weights=w,
        objective_after_init=float(obj_init),
        objective_final=float(obj_final),
        psms_before=psms_before,
        psms_after=psms_after,
        psm_retention_pct=retention_pct,
        unique_peptidoform_ions=unique_ions,
        uncapped_peptidoform_ions=uncapped_ions,
        capped_peptidoform_ions=num_overcap,
        unkeyed_psms=pass1a.unkeyed_psms,
        peptidoform_psms_before=_compute_count_distribution(pep_totals),
        peptidoform_psms_after=_compute_count_distribution(pep_after_counts),
        datasets_before=_compute_source_distribution(pass1a.orig_ds_counts),
        datasets_after=_compute_source_distribution(final_ds_counts),
        runs_before=_compute_source_distribution(pass1a.orig_run_counts),
        runs_after=_compute_source_distribution(final_run_counts),
        per_peptidoform_diversity=_compute_per_peptidoform_diversity(
            csr_indptr, csr_ds, csr_quotas, k
        ),
        top_datasets=_compute_top_datasets(
            pass1a.ds_names,
            pass1a.run_to_ds,
            pass1a.orig_ds_counts,
            final_ds_counts,
            pass1a.orig_run_counts,
            final_run_counts,
        ),
    )

    if report_path is not None:
        r_path = Path(report_path)
        r_path.parent.mkdir(parents=True, exist_ok=True)
        r_path.write_text(format_coverage_report(report), encoding="utf-8")

    if stats_json_path is not None:
        s_path = Path(stats_json_path)
        s_path.parent.mkdir(parents=True, exist_ok=True)
        s_path.write_text(
            json.dumps(report.to_dict(), indent=2, allow_nan=False) + "\n",
            encoding="utf-8",
        )

    return report
