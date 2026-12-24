"""Sequence-disjoint, similarity-aware peptide dataset splitting."""

from __future__ import annotations

import json
import math
import os
import re
import tempfile
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np

from massivekb_extractor.ms_extract import (
    MS1FlankingInput,
    MS1RtWindowInput,
    MS1SelectionConfig,
    format_ms1_flanking_scans_provenance,
    format_ms1_rt_window_provenance,
    parse_ms1_flanking_scans,
    parse_ms1_rt_window,
)

SPLIT_NAMES: tuple[str, str, str] = ("train", "val", "test")

EDGE_EDIT: int = 1
EDGE_SUBSTRING: int = 2
EDIT_EDGE_WEIGHT: float = 2.0
SUBSTRING_EDGE_WEIGHT: float = 1.0

_RATIO_SPLIT_RE = re.compile(r"[,/:]")
_CHIMERIC_RE = re.compile(r"/[+-]?\d+\+")
_TRAILING_CHARGE_RE = re.compile(r"/[+-]?\d+$")
_DELTA_AND_MARKER_RE = re.compile(r"[+-]\d+(?:\.\d+)?|\^\d+|[-?|]")
_ASCII_UPPER_RE = re.compile(r"^[A-Z]+$")
_AA_EQUIV_TABLE = str.maketrans("IJNBQZ", "LLDDEE")
_OPEN_TO_CLOSE = {"[": "]", "{": "}", "<": ">", "(": ")"}
_CLOSING_DELIMS = frozenset("]})>")

_PAD_CODE = 26
_ALPHABET_BASE = 27
_MAX_MYERS_LEN = 64
_VERIFY_CHUNK_SIZE = 400_000
_LARGE_BUCKET_WINDOW = 16
_TINY_DIRECT_LIMIT = 500
_SUBSTRING_HASH_BASE = 131
_MASK64 = 0xFFFFFFFFFFFFFFFF
_ONE64 = np.uint64(1)
_ALL64 = np.uint64(0xFFFFFFFFFFFFFFFF)
_LOW32 = np.uint64(0xFFFFFFFF)
_SHIFT32 = np.uint64(32)
_TOL_EPS = 1e-9
_LOUVAIN_MAX_LEVELS = 6
_LOUVAIN_MAX_PASSES = 8
_MODULARITY_TOL = 1e-12
_SMALL_CAP_FLOOR = 25
_CHARGE_NONE = -(2**31)
_CC_EDGE_CHUNK_SIZE = 1_000_000


def parse_split_ratios(raw: str) -> tuple[float, float, float]:
    """Parse and validate a three-part ``train,val,test`` ratio string.

    Accepts fractions summing to ``1.0`` (tolerance ``1e-6``) or
    percentages summing to ``100.0`` (tolerance ``1e-4``), separated by
    ``,``, ``/``, or ``:``.

    Parameters
    ----------
    raw : str
        Ratio specification such as ``"80,10,10"``, ``"80/10/10"``, or
        ``"0.8,0.1,0.1"``.

    Returns
    -------
    tuple[float, float, float]
        Normalized non-negative fractions ``(train, val, test)`` summing
        to ``1.0``, with ``train > 0`` and ``val + test > 0``.

    Raises
    ------
    ValueError
        If the string does not contain three valid finite numbers with a
        valid sum or leaves ``train <= 0`` or ``val + test <= 0``.
    """
    parts = [part.strip() for part in _RATIO_SPLIT_RE.split(raw.strip())]
    if len(parts) != 3 or any(not part for part in parts):
        raise ValueError(
            f"Split ratios must have 3 parts (train,val,test), got: {raw!r}"
        )

    try:
        values = tuple(float(part) for part in parts)
    except ValueError as exc:
        raise ValueError(
            f"Invalid numeric value in split ratios: {raw!r}"
        ) from exc

    if any(not math.isfinite(val) or val < 0.0 for val in values):
        raise ValueError(
            f"Split ratios must be finite and non-negative: {raw!r}"
        )

    total = sum(values)
    is_fraction = (
        all(val <= 1.0 for val in values) and abs(total - 1.0) <= 1e-6
    )
    is_percent = abs(total - 100.0) <= 1e-4
    if not (is_fraction or is_percent):
        raise ValueError(
            f"Split ratios must sum to 1.0 or 100.0, got {total:g}: {raw!r}"
        )
    norm = (values[0] / total, values[1] / total, values[2] / total)

    if norm[0] <= 0.0:
        raise ValueError(f"Train split ratio must be > 0, got: {raw!r}")
    if norm[1] + norm[2] <= 0.0:
        raise ValueError(
            f"At least one of val or test split ratios must be > 0: {raw!r}"
        )
    return norm


@dataclass(frozen=True)
class SplitConfig:
    """Configuration for sequence-disjoint peptide dataset splitting.

    Attributes
    ----------
    ratios : tuple[float, float, float] or None, default=(0.8, 0.1, 0.1)
        Normalized ``(train, val, test)`` unique canonical peptide
        fractions summing to ``1.0``, or ``None`` in absolute-size mode.
    val_size : int or None, default=None
        Explicit validation unique canonical peptide target in
        absolute-size mode.
    test_size : int or None, default=None
        Explicit test unique canonical peptide target in absolute-size
        mode.
    max_edit_distance : float, default=0.20
        Normalized Levenshtein threshold in ``[0.0, 1.0)``.
    link_substrings : bool, default=True
        Whether to link nested missed-cleavage substrings.
    min_substring_length : int, default=6
        Minimum length for nested substring edges (``>= 1``).
    max_cluster_fraction : float, default=0.005
        Maximum cluster peptide-count fraction cap in ``(0.0, 1.0]``.
    seed : int, default=42
        Non-negative random seed for deterministic splitting.
    """

    ratios: tuple[float, float, float] | None = (0.8, 0.1, 0.1)
    val_size: int | None = None
    test_size: int | None = None
    max_edit_distance: float = 0.20
    link_substrings: bool = True
    min_substring_length: int = 6
    max_cluster_fraction: float = 0.005
    seed: int = 42

    def __post_init__(self) -> None:
        if self.ratios is not None:
            if self.val_size is not None or self.test_size is not None:
                raise ValueError(
                    "ratios is mutually exclusive with val_size and test_size"
                )
            if len(self.ratios) != 3:
                raise ValueError("ratios must contain exactly 3 values")
            if any(
                isinstance(val, bool) or not math.isfinite(val) or val < 0.0
                for val in self.ratios
            ):
                raise ValueError("ratios must be finite and non-negative")
            if abs(sum(self.ratios) - 1.0) > 1e-6:
                raise ValueError("ratios must sum to 1.0")
            if self.ratios[0] <= 0.0:
                raise ValueError("train ratio must be > 0")
            if self.ratios[1] + self.ratios[2] <= 0.0:
                raise ValueError("val + test ratios must be > 0")
        else:
            if self.val_size is None or self.test_size is None:
                raise ValueError(
                    "Both val_size and test_size are required in absolute mode"
                )
            if isinstance(self.val_size, bool) or isinstance(
                self.test_size, bool
            ):
                raise ValueError("val_size and test_size must be integers")
            if self.val_size < 0 or self.test_size < 0:
                raise ValueError("val_size and test_size must be >= 0")
            if self.val_size + self.test_size <= 0:
                raise ValueError("val_size + test_size must be > 0")

        if (
            isinstance(self.max_edit_distance, bool)
            or not math.isfinite(self.max_edit_distance)
            or not (0.0 <= self.max_edit_distance < 1.0)
        ):
            raise ValueError(
                "max_edit_distance must be in [0.0, 1.0), "
                f"got {self.max_edit_distance!r}"
            )
        if (
            isinstance(self.min_substring_length, bool)
            or self.min_substring_length < 1
        ):
            raise ValueError(
                "min_substring_length must be >= 1, "
                f"got {self.min_substring_length!r}"
            )
        if (
            isinstance(self.max_cluster_fraction, bool)
            or not math.isfinite(self.max_cluster_fraction)
            or not (0.0 < self.max_cluster_fraction <= 1.0)
        ):
            raise ValueError(
                "max_cluster_fraction must be in (0.0, 1.0], "
                f"got {self.max_cluster_fraction!r}"
            )
        if isinstance(self.seed, bool) or self.seed < 0:
            raise ValueError(
                f"seed must be a non-negative integer, got {self.seed!r}"
            )

    @property
    def mode(self) -> Literal["ratios", "absolute"]:
        """Return the split sizing mode."""
        return "ratios" if self.ratios is not None else "absolute"

    @classmethod
    def from_args(
        cls,
        *,
        split_ratios: str | None = None,
        val_size: int | None = None,
        test_size: int | None = None,
        max_edit_distance: float = 0.20,
        link_substrings: bool = True,
        min_substring_length: int = 6,
        max_cluster_fraction: float = 0.005,
        seed: int = 42,
    ) -> SplitConfig:
        """Build a validated ``SplitConfig`` from CLI/API arguments.

        Parameters
        ----------
        split_ratios : str or None, default=None
            Relative ratio specification (defaults to ``"80,10,10"``
            when neither ``val_size`` nor ``test_size`` is set).
        val_size : int or None, default=None
            Explicit validation canonical peptide count (must be paired
            with ``test_size``).
        test_size : int or None, default=None
            Explicit test canonical peptide count (must be paired with
            ``val_size``).
        max_edit_distance : float, default=0.20
            Normalized Levenshtein threshold in ``[0.0, 1.0)``.
        link_substrings : bool, default=True
            Whether to link nested missed-cleavage substrings.
        min_substring_length : int, default=6
            Minimum substring length for nested-peptide linking.
        max_cluster_fraction : float, default=0.005
            Maximum cluster weight cap as a fraction in ``(0.0, 1.0]``.
        seed : int, default=42
            Non-negative random seed.

        Returns
        -------
        SplitConfig
            Validated split configuration.
        """
        has_abs = val_size is not None or test_size is not None
        if split_ratios is not None and has_abs:
            raise ValueError(
                "split_ratios is mutually exclusive with val_size and "
                "test_size"
            )
        if (val_size is None) != (test_size is None):
            raise ValueError(
                "Must specify both val_size and test_size in absolute mode"
            )

        if val_size is not None and test_size is not None:
            ratios: tuple[float, float, float] | None = None
        else:
            ratios = (
                parse_split_ratios(split_ratios)
                if split_ratios is not None
                else (0.8, 0.1, 0.1)
            )

        return cls(
            ratios=ratios,
            val_size=val_size,
            test_size=test_size,
            max_edit_distance=max_edit_distance,
            link_substrings=link_substrings,
            min_substring_length=min_substring_length,
            max_cluster_fraction=max_cluster_fraction,
            seed=seed,
        )


@dataclass(frozen=True)
class SplitTargets:
    """Resolved integer canonical peptide targets for ``(train, val, test)``.

    Attributes
    ----------
    train : int
        Target unique canonical peptide count for the training split.
    val : int
        Target unique canonical peptide count for validation (may be
        ``0``).
    test : int
        Target unique canonical peptide count for test (may be ``0``).
    """

    train: int
    val: int
    test: int

    @property
    def as_tuple(self) -> tuple[int, int, int]:
        """Return targets ordered as ``(train, val, test)``."""
        return (self.train, self.val, self.test)

    @property
    def total(self) -> int:
        """Return the sum of all split targets."""
        return self.train + self.val + self.test

    @property
    def active_splits(self) -> tuple[int, ...]:
        """Return indices of splits with positive target counts."""
        return tuple(
            idx for idx, count in enumerate(self.as_tuple) if count > 0
        )


def resolve_split_targets(
    config: SplitConfig, total_peptides: int
) -> SplitTargets:
    """Resolve integer canonical peptide targets for ``total_peptides``.

    Parameters
    ----------
    config : SplitConfig
        Validated split configuration.
    total_peptides : int
        Total number of unique canonical peptides available to split.

    Returns
    -------
    SplitTargets
        Exact integer peptide targets summing to ``total_peptides``.

    Raises
    ------
    ValueError
        If ``total_peptides`` cannot satisfy the requested non-zero
        splits or leaves ``train <= 0``.
    """
    if isinstance(total_peptides, bool) or total_peptides <= 0:
        raise ValueError(f"total_peptides must be > 0, got {total_peptides!r}")

    if config.ratios is not None:
        _, r_val, r_test = config.ratios
        active_count = (
            1 + (1 if r_val > 0.0 else 0) + (1 if r_test > 0.0 else 0)
        )
        if total_peptides < active_count:
            raise ValueError(
                f"Need at least {active_count} unique canonical peptides "
                f"to populate all non-zero splits, got {total_peptides}"
            )
        t_val = round(r_val * total_peptides)
        t_test = round(r_test * total_peptides)
        if r_val > 0.0 and t_val == 0:
            t_val = 1
        if r_test > 0.0 and t_test == 0:
            t_test = 1
        t_train = total_peptides - t_val - t_test
        min_val = 1 if r_val > 0.0 else 0
        min_test = 1 if r_test > 0.0 else 0
        # Ensure extreme fractional ratios cannot round train to zero.
        while t_train < 1:
            if t_val >= t_test and t_val > min_val:
                t_val -= 1
                t_train += 1
            elif t_test > min_test:
                t_test -= 1
                t_train += 1
            else:  # pragma: no cover - guarded by total_peptides check
                raise ValueError("Unable to allocate positive train target")
        return SplitTargets(train=t_train, val=t_val, test=t_test)

    assert config.val_size is not None and config.test_size is not None
    t_val = config.val_size
    t_test = config.test_size
    t_train = total_peptides - t_val - t_test
    if t_train <= 0:
        raise ValueError(
            f"val_size ({t_val}) + test_size ({t_test}) >= total_peptides "
            f"({total_peptides}); no peptides left for train"
        )
    return SplitTargets(train=t_train, val=t_val, test=t_test)


def _strip_modification_delimiters(seq: str) -> str:
    """Strip balanced PTM delimiters; unwrap ProForma ranges."""
    out: list[str] = []
    # Stack frames: (expected_close, starts_with_q, buffer_or_None).
    # buffer is None inside stripped delimiters ([...], {...}, <...>).
    stack: list[tuple[str, bool, list[str] | None]] = []
    length = len(seq)

    for idx, ch in enumerate(seq):
        buf = stack[-1][2] if stack else out
        close_ch = _OPEN_TO_CLOSE.get(ch)
        if close_ch is not None:
            if buf is None:
                stack.append((close_ch, False, None))
            elif ch == "(":
                starts_with_q = idx + 1 < length and seq[idx + 1] == "?"
                stack.append((close_ch, starts_with_q, []))
            else:
                stack.append((close_ch, False, None))
            continue

        if ch in _CLOSING_DELIMS:
            if not stack or stack[-1][0] != ch:
                raise ValueError(
                    "Unbalanced modification delimiter in peptide "
                    f"annotation: {seq!r}"
                )
            _, starts_with_q, sub_buf = stack.pop()
            if sub_buf is not None:
                followed_by_bracket = idx + 1 < length and seq[idx + 1] == "["
                if starts_with_q or followed_by_bracket:
                    parent_buf = stack[-1][2] if stack else out
                    if parent_buf is not None:
                        parent_buf.extend(sub_buf)
            continue

        if buf is not None:
            buf.append(ch)

    if stack:
        raise ValueError(
            f"Unclosed modification delimiter in peptide annotation: {seq!r}"
        )
    return "".join(out)


def canonicalize_peptide_sequence(annotation: str | None) -> str:
    """Canonicalize a peptide annotation to an equivalence sequence.

    Strips ProForma 2.0 and legacy MassIVE-KB modification notations and
    optional trailing precursor charge tags without stripping flanking
    residues, validates that the remaining sequence consists strictly of
    ASCII letters ``A..Z``, and maps ``I/J -> L``, ``N/B -> D``, and
    ``Q/Z -> E``.

    Parameters
    ----------
    annotation : str or None
        Raw peptide annotation from ``opt_annotation``. ``None`` or
        whitespace-only input returns ``""``.

    Returns
    -------
    str
        Canonical uppercase ASCII sequence, or ``""`` for unannotated
        input.

    Raises
    ------
    ValueError
        If the annotation represents a multi-chain/chimeric peptide, has
        unbalanced delimiters, or contains non-letter characters outside
        recognized PTM/charge tokens.
    """
    if annotation is None:
        return ""
    raw = annotation.strip()
    if not raw:
        return ""

    if "//" in raw or _CHIMERIC_RE.search(raw):
        raise ValueError(
            "Unsupported multi-chain or chimeric peptide annotation: "
            f"{annotation!r}"
        )

    stripped = _TRAILING_CHARGE_RE.sub("", raw)
    stripped = _strip_modification_delimiters(stripped)
    stripped = _DELTA_AND_MARKER_RE.sub("", stripped)
    upper = stripped.upper()

    if not _ASCII_UPPER_RE.fullmatch(upper):
        raise ValueError(
            f"Malformed peptide annotation {annotation!r} -> {upper!r}"
        )

    return upper.translate(_AA_EQUIV_TABLE)


@dataclass(frozen=True)
class SimilarityGraph:
    """Undirected sparse weighted peptide similarity graph.

    Attributes
    ----------
    num_nodes : int
        Number of peptide nodes indexed ``0..num_nodes - 1``.
    edge_u : np.ndarray
        ``int32[E]`` source node indices with ``edge_u < edge_v``.
    edge_v : np.ndarray
        ``int32[E]`` target node indices.
    edge_weight : np.ndarray
        ``float32[E]`` edge weights (``2.0`` if edit, else ``1.0``).
    edge_kind : np.ndarray
        ``uint8[E]`` bitmask of ``EDGE_EDIT | EDGE_SUBSTRING``.
    """

    num_nodes: int
    edge_u: np.ndarray
    edge_v: np.ndarray
    edge_weight: np.ndarray
    edge_kind: np.ndarray


def _empty_graph(num_nodes: int) -> SimilarityGraph:
    """Return an empty ``SimilarityGraph`` with canonical dtypes."""
    return SimilarityGraph(
        num_nodes=num_nodes,
        edge_u=np.empty(0, dtype=np.int32),
        edge_v=np.empty(0, dtype=np.int32),
        edge_weight=np.empty(0, dtype=np.float32),
        edge_kind=np.empty(0, dtype=np.uint8),
    )


def _encode_peptides(
    peptides: Sequence[str],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Encode uppercase ASCII peptides into compact NumPy arrays."""
    num = len(peptides)
    lengths = np.empty(num, dtype=np.int32)
    max_len = 0
    for idx, seq in enumerate(peptides):
        seq_len = len(seq)
        if seq_len == 0:
            raise ValueError(
                f"Peptide at index {idx} is empty; expected A..Z sequence"
            )
        if seq_len > 32767:
            raise ValueError(
                f"Peptide at index {idx} exceeds max supported length 32767"
            )
        lengths[idx] = seq_len
        if seq_len > max_len:
            max_len = seq_len

    l_enc = min(max_len, _MAX_MYERS_LEN)
    encoded = np.full((num, l_enc), _PAD_CODE, dtype=np.uint8)
    counts = np.zeros((num, 26), dtype=np.int16)

    for idx, seq in enumerate(peptides):
        try:
            raw = seq.encode("ascii")
        except UnicodeEncodeError as exc:
            raise ValueError(
                f"Peptide at index {idx} is not ASCII A..Z: {seq!r}"
            ) from exc
        arr = np.frombuffer(raw, dtype=np.uint8)
        if np.any(arr < 65) or np.any(arr > 90):
            raise ValueError(
                f"Peptide at index {idx} contains non-A..Z chars: {seq!r}"
            )
        codes = arr - np.uint8(65)
        n_copy = min(len(codes), l_enc)
        encoded[idx, :n_copy] = codes[:n_copy]
        counts[idx] = np.bincount(codes, minlength=26).astype(np.int16)

    return encoded, lengths, counts


def myers_levenshtein_batch(
    encoded: np.ndarray,
    lengths: np.ndarray,
    u: np.ndarray,
    v: np.ndarray,
) -> np.ndarray:
    """Compute exact Levenshtein distances via 64-bit Myers bit-DP.

    Parameters
    ----------
    encoded : np.ndarray
        ``uint8[N, L_enc]`` matrix of codes ``0..25`` (pad ``26``).
    lengths : np.ndarray
        ``int32[N]`` true peptide lengths for each row of ``encoded``.
    u : np.ndarray
        Integer array of length ``B`` giving pattern row indices.
    v : np.ndarray
        Integer array of length ``B`` giving text row indices.

    Returns
    -------
    np.ndarray
        ``int32[B]`` exact Levenshtein distances for pairs with
        ``1 <= lengths[u], lengths[v] <= 64``.
    """
    batch = len(u)
    if batch != len(v):
        raise ValueError(
            f"u and v must have equal length, got {batch} and {len(v)}"
        )
    if batch == 0:
        return np.empty(0, dtype=np.int32)

    la = np.asarray(lengths[u], dtype=np.int32)
    lb = np.asarray(lengths[v], dtype=np.int32)
    l_enc = encoded.shape[1]
    if (
        np.any(la < 1)
        or np.any(la > _MAX_MYERS_LEN)
        or np.any(lb < 1)
        or np.any(lb > _MAX_MYERS_LEN)
    ):
        raise ValueError(
            "myers_levenshtein_batch requires 1 <= length <= 64 for all pairs"
        )
    if np.any(la > l_enc) or np.any(lb > l_enc):
        raise ValueError("encoded width is smaller than pair lengths")

    pe = np.zeros((batch, _ALPHABET_BASE), dtype=np.uint64)
    rows = np.arange(batch)
    for k in range(int(la.max())):
        mask = k < la
        r = rows[mask]
        pe[r, encoded[u[r], k]] |= _ONE64 << np.uint64(k)

    pv = np.full(batch, _ALL64, dtype=np.uint64)
    mv = np.zeros(batch, dtype=np.uint64)
    score = la.copy()
    hi_bit = _ONE64 << (la.astype(np.uint64) - _ONE64)
    max_lb = int(lb.max())

    # Wrapping unsigned 64-bit arithmetic is exact modulo 2^64.
    with np.errstate(over="ignore"):
        for j in range(max_lb):
            active = j < lb
            r = rows[active]
            eq = pe[r, encoded[v[r], j]]
            pv_r = pv[r]
            mv_r = mv[r]
            xv = eq | mv_r
            xh = (((eq & pv_r) + pv_r) ^ pv_r) | eq
            ph = mv_r | ~(xh | pv_r)
            mh = pv_r & xh
            hb = hi_bit[r]
            score[r] += ((ph & hb) != 0).astype(np.int32)
            score[r] -= ((mh & hb) != 0).astype(np.int32)
            ph = (ph << _ONE64) | _ONE64
            mh = mh << _ONE64
            pv[r] = mh | ~(xv | ph)
            mv[r] = ph & xv

    return score


def ukkonen_banded_levenshtein(a: str, b: str, max_dist: int) -> int:
    """Compute exact Levenshtein distance up to ``max_dist``.

    Uses an ``O(max_dist * min(len(a), len(b)))`` banded dynamic
    program with early termination when a row minimum exceeds
    ``max_dist``.

    Parameters
    ----------
    a : str
        First sequence.
    b : str
        Second sequence.
    max_dist : int
        Maximum edit distance threshold.

    Returns
    -------
    int
        Exact Levenshtein distance if ``<= max_dist``, otherwise
        ``max_dist + 1``.
    """
    inf = max_dist + 1
    if max_dist < 0:
        return inf
    if a == b:
        return 0

    if len(a) > len(b):
        a, b = b, a
    la = len(a)
    lb = len(b)
    d_len = lb - la
    if d_len > max_dist:
        return inf
    if la == 0:
        return lb

    slack = (max_dist - d_len) // 2
    prev_lo = 0
    prev_hi = min(lb, d_len + slack)
    prev = list(range(prev_hi + 1))

    for i in range(1, la + 1):
        ai = a[i - 1]
        lo = max(0, i - slack)
        hi = min(lb, i + d_len + slack)
        cur = [inf] * (hi - lo + 1)
        prev_len = len(prev)
        row_min = inf
        left = inf

        for j in range(lo, hi + 1):
            idx_p = j - prev_lo
            best = left + 1
            if 0 <= idx_p < prev_len:
                val = prev[idx_p] + 1
                if val < best:
                    best = val
            if j > 0:
                idx_diag = idx_p - 1
                if 0 <= idx_diag < prev_len:
                    val = prev[idx_diag] + (0 if ai == b[j - 1] else 1)
                    if val < best:
                        best = val
            if best > inf:
                best = inf
            cur[j - lo] = best
            left = best
            if best < row_min:
                row_min = best

        if row_min > max_dist:
            return inf
        prev = cur
        prev_lo = lo

    final_idx = lb - prev_lo
    if 0 <= final_idx < len(prev) and prev[final_idx] <= max_dist:
        return prev[final_idx]
    return inf


def _prefilter_candidates(
    cu: np.ndarray,
    cv: np.ndarray,
    lengths: np.ndarray,
    counts: np.ndarray,
    tau: float,
) -> np.ndarray:
    """Apply lossless length and multiset bounds; return packed keys."""
    total = len(cu)
    if total == 0:
        return np.empty(0, dtype=np.uint64)

    kept: list[np.ndarray] = []
    for start in range(0, total, _VERIFY_CHUNK_SIZE):
        stop = min(start + _VERIFY_CHUNK_SIZE, total)
        lo = np.minimum(cu[start:stop], cv[start:stop])
        hi = np.maximum(cu[start:stop], cv[start:stop])
        non_self = lo != hi
        if not np.all(non_self):
            lo = lo[non_self]
            hi = hi[non_self]
        if len(lo) == 0:
            continue

        la = lengths[lo]
        lb = lengths[hi]
        max_len = np.maximum(la, lb)
        max_e = np.floor(tau * max_len.astype(np.float64) + _TOL_EPS).astype(
            np.int32
        )
        len_ok = np.abs(la - lb) <= max_e
        if not np.any(len_ok):
            continue
        u_c = lo[len_ok]
        v_c = hi[len_ok]
        e_c = max_e[len_ok]
        diff = counts[u_c] - counts[v_c]
        pos_sum = np.maximum(diff, 0).sum(axis=1, dtype=np.int32)
        neg_sum = np.maximum(-diff, 0).sum(axis=1, dtype=np.int32)
        ok = np.maximum(pos_sum, neg_sum) <= e_c
        if np.any(ok):
            kept.append(
                (u_c[ok].astype(np.uint64) << _SHIFT32)
                | v_c[ok].astype(np.uint64)
            )
    return np.concatenate(kept) if kept else np.empty(0, dtype=np.uint64)


def _expand_hash_buckets(
    keys: np.ndarray,
    lengths: np.ndarray,
    counts: np.ndarray,
    tau: float,
    max_exact_bucket: int,
) -> list[np.ndarray]:
    """Expand deduplicated ``(hash << 32) | id`` buckets."""
    if len(keys) < 2:
        return []
    hashes = keys >> _SHIFT32
    ids = (keys & _LOW32).astype(np.int32)

    change = np.empty(len(hashes), dtype=bool)
    change[0] = True
    change[1:] = hashes[1:] != hashes[:-1]
    starts = np.flatnonzero(change)
    ends = np.empty_like(starts)
    ends[:-1] = starts[1:]
    ends[-1] = len(hashes)
    sizes = ends - starts

    out: list[np.ndarray] = []
    for size in range(2, max_exact_bucket + 1):
        b_starts = starts[sizes == size]
        if len(b_starts) == 0:
            continue
        offsets = np.arange(size, dtype=np.int64)
        ii, jj = np.triu_indices(size, k=1)
        pairs_per_bucket = len(ii)
        chunk_buckets = max(1, _VERIFY_CHUNK_SIZE // pairs_per_bucket)
        for b_off in range(0, len(b_starts), chunk_buckets):
            b_chunk = b_starts[b_off : b_off + chunk_buckets]
            mat = ids[b_chunk[:, None] + offsets[None, :]]
            cu = mat[:, ii].ravel()
            cv = mat[:, jj].ravel()
            packed = _prefilter_candidates(cu, cv, lengths, counts, tau)
            if len(packed) > 0:
                out.append(packed)

    large_idx = np.flatnonzero(sizes > max_exact_bucket)
    if len(large_idx) > 0:
        cu_parts: list[np.ndarray] = []
        cv_parts: list[np.ndarray] = []
        buffered_pairs = 0

        def _flush_large() -> None:
            nonlocal buffered_pairs
            if not cu_parts:
                return
            packed = _prefilter_candidates(
                np.concatenate(cu_parts),
                np.concatenate(cv_parts),
                lengths,
                counts,
                tau,
            )
            if len(packed) > 0:
                out.append(packed)
            cu_parts.clear()
            cv_parts.clear()
            buffered_pairs = 0

        for pos in large_idx:
            members = ids[starts[pos] : ends[pos]]
            order = np.lexsort((members, lengths[members]))
            ordered = members[order]
            center = np.full(len(ordered) - 1, ordered[-1], dtype=np.int32)
            cu_parts.append(ordered[:-1])
            cv_parts.append(center)
            buffered_pairs += len(center)
            if buffered_pairs >= _VERIFY_CHUNK_SIZE:
                _flush_large()
            max_shift = min(_LARGE_BUCKET_WINDOW + 1, len(ordered))
            for shift in range(1, max_shift):
                cu_parts.append(ordered[:-shift])
                cv_parts.append(ordered[shift:])
                buffered_pairs += len(ordered) - shift
                if buffered_pairs >= _VERIFY_CHUNK_SIZE:
                    _flush_large()
        _flush_large()

    return out


def _collect_seed_candidates(
    encoded: np.ndarray,
    lengths: np.ndarray,
    counts: np.ndarray,
    offsets: tuple[int, ...],
    max_seed_len: int | None,
    tau: float,
    max_exact_bucket: int,
) -> list[np.ndarray]:
    """Index one seed shape and return prefiltered candidate keys."""
    span = offsets[-1] + 1
    l_enc = encoded.shape[1]
    if l_enc < span:
        return []
    eligible = lengths >= span
    if max_seed_len is not None:
        eligible &= lengths <= max_seed_len
    elig_ids = np.flatnonzero(eligible).astype(np.int32)
    if len(elig_ids) < 2:
        return []

    base = np.uint64(_ALPHABET_BASE)
    key_parts: list[np.ndarray] = []
    for pos in range(l_enc - span + 1):
        pos_mask = lengths[elig_ids] >= (pos + span)
        if not np.any(pos_mask):
            break
        pids = elig_ids[pos_mask]
        h = np.zeros(len(pids), dtype=np.uint64)
        for off in offsets:
            h = h * base + encoded[pids, pos + off].astype(np.uint64)
        key_parts.append((h << _SHIFT32) | pids.astype(np.uint64))

    if not key_parts:
        return []
    unique_keys = np.unique(np.concatenate(key_parts))
    return _expand_hash_buckets(
        unique_keys, lengths, counts, tau, max_exact_bucket
    )


def _collect_direct_short_candidates(
    lengths: np.ndarray,
    counts: np.ndarray,
    tau: float,
) -> list[np.ndarray]:
    """Generate direct candidate pairs for ultra-short peptides."""
    out: list[np.ndarray] = []
    tiny_ids = np.flatnonzero(lengths <= 5).astype(np.int32)
    if 1 < len(tiny_ids) <= _TINY_DIRECT_LIMIT:
        ii, jj = np.triu_indices(len(tiny_ids), k=1)
        packed = _prefilter_candidates(
            tiny_ids[ii], tiny_ids[jj], lengths, counts, tau
        )
        if len(packed) > 0:
            out.append(packed)

    short_ids = np.flatnonzero(lengths < 4).astype(np.int32)
    if len(short_ids) == 0:
        return out

    max_compat = math.floor(3.0 / (1.0 - tau) + _TOL_EPS)
    min_other = 6 if len(tiny_ids) <= _TINY_DIRECT_LIMIT else 1
    compat_ids = np.flatnonzero(
        (lengths >= min_other) & (lengths <= max_compat)
    ).astype(np.int32)
    if len(compat_ids) == 0:
        return out

    step = max(1, _VERIFY_CHUNK_SIZE // max(1, len(short_ids)))
    for start in range(0, len(compat_ids), step):
        stop = min(start + step, len(compat_ids))
        chunk = compat_ids[start:stop]
        cu = np.repeat(short_ids, len(chunk))
        cv = np.tile(chunk, len(short_ids))
        packed = _prefilter_candidates(cu, cv, lengths, counts, tau)
        if len(packed) > 0:
            out.append(packed)
    return out


def _find_edit_edges(
    peptides: Sequence[str],
    encoded: np.ndarray,
    lengths: np.ndarray,
    counts: np.ndarray,
    tau: float,
    max_exact_bucket: int,
) -> np.ndarray:
    """Return sorted unique packed ``uint64`` edit-distance edges."""
    short_cap = min(16, math.ceil(10.0 / (1.0 - tau)))
    seed_specs: list[tuple[tuple[int, ...], int | None]] = [
        ((0, 1, 2, 3), short_cap),
        ((0, 1, 3, 4), short_cap),
        ((0, 1, 2, 3, 4), None),
        ((0, 1, 3, 4, 5), None),
        ((0, 1, 2, 4, 5), None),
    ]
    if tau > 0.25:
        seed_specs.append(((0, 2, 4, 5), 20))

    cand_parts: list[np.ndarray] = _collect_direct_short_candidates(
        lengths, counts, tau
    )
    for offsets, max_seed_len in seed_specs:
        cand_parts.extend(
            _collect_seed_candidates(
                encoded,
                lengths,
                counts,
                offsets,
                max_seed_len,
                tau,
                max_exact_bucket,
            )
        )

    if not cand_parts:
        return np.empty(0, dtype=np.uint64)

    candidates = np.unique(np.concatenate(cand_parts)).astype(
        np.uint64, copy=False
    )
    verified: list[np.ndarray] = []

    for start in range(0, len(candidates), _VERIFY_CHUNK_SIZE):
        stop = min(start + _VERIFY_CHUNK_SIZE, len(candidates))
        chunk = candidates[start:stop]
        cu = (chunk >> _SHIFT32).astype(np.int32)
        cv = (chunk & _LOW32).astype(np.int32)
        max_len = np.maximum(lengths[cu], lengths[cv])
        max_e = np.floor(tau * max_len.astype(np.float64) + _TOL_EPS).astype(
            np.int32
        )

        is_short = max_len <= _MAX_MYERS_LEN
        if np.any(is_short):
            u_s = cu[is_short]
            v_s = cv[is_short]
            e_s = max_e[is_short]
            dists = myers_levenshtein_batch(encoded, lengths, u_s, v_s)
            ok = dists <= e_s
            if np.any(ok):
                verified.append(chunk[is_short][ok])

        long_idx = np.flatnonzero(~is_short)
        if len(long_idx) > 0:
            long_hits: list[int] = []
            for pos in long_idx:
                ui = int(cu[pos])
                vi = int(cv[pos])
                ei = int(max_e[pos])
                if (
                    ukkonen_banded_levenshtein(peptides[ui], peptides[vi], ei)
                    <= ei
                ):
                    long_hits.append(int(chunk[pos]))
            if long_hits:
                verified.append(np.asarray(long_hits, dtype=np.uint64))

    return np.concatenate(verified) if verified else np.empty(0, np.uint64)


def _rolling_kmer_hashes_str(seq: str, k: int) -> list[int]:
    """Compute 64-bit polynomial rolling hashes for all k-mers."""
    p_pow = pow(_SUBSTRING_HASH_BASE, k - 1, 1 << 64)
    h = 0
    for ch in seq[:k]:
        h = (h * _SUBSTRING_HASH_BASE + (ord(ch) - 64)) & _MASK64
    out = [h]
    for pos in range(k, len(seq)):
        leaving = ord(seq[pos - k]) - 64
        entering = ord(seq[pos]) - 64
        h = ((h - leaving * p_pow) * _SUBSTRING_HASH_BASE + entering) & _MASK64
        out.append(h)
    return out


def _base27_kmer_hashes_str(seq: str, k: int) -> list[int]:
    """Compute exact collision-free base-27 hashes for ``k <= 6``."""
    p_pow = _ALPHABET_BASE ** (k - 1)
    h = 0
    for ch in seq[:k]:
        h = h * _ALPHABET_BASE + (ord(ch) - 65)
    out = [h]
    for pos in range(k, len(seq)):
        leaving = ord(seq[pos - k]) - 65
        entering = ord(seq[pos]) - 65
        h = (h - leaving * p_pow) * _ALPHABET_BASE + entering
        out.append(h)
    return out


def _build_substring_index(
    peptides: Sequence[str],
    encoded: np.ndarray,
    lengths: np.ndarray,
    k: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Build sorted deduplicated ``(kmer_hash, seq_id)`` index."""
    exact_base27 = k <= 6
    host_ids = np.flatnonzero(lengths > k).astype(np.int32)
    if len(host_ids) == 0:
        return np.empty(0, dtype=np.uint64), np.empty(0, dtype=np.int32)

    short_hosts = host_ids[lengths[host_ids] <= _MAX_MYERS_LEN]
    long_hosts = host_ids[lengths[host_ids] > _MAX_MYERS_LEN]

    if exact_base27:
        key_parts: list[np.ndarray] = []
        base = np.uint64(_ALPHABET_BASE)
        l_enc = encoded.shape[1]
        if len(short_hosts) > 0:
            for pos in range(l_enc - k + 1):
                mask = lengths[short_hosts] >= (pos + k)
                if not np.any(mask):
                    break
                pids = short_hosts[mask]
                h = np.zeros(len(pids), dtype=np.uint64)
                for off in range(k):
                    h = h * base + encoded[pids, pos + off].astype(np.uint64)
                key_parts.append((h << _SHIFT32) | pids.astype(np.uint64))
        if len(long_hosts) > 0:
            long_k: list[int] = []
            for j in long_hosts.tolist():
                long_k.extend(
                    (hv << 32) | j
                    for hv in _base27_kmer_hashes_str(peptides[j], k)
                )
            key_parts.append(np.asarray(long_k, dtype=np.uint64))
        if not key_parts:
            return np.empty(0, dtype=np.uint64), np.empty(0, dtype=np.int32)
        keys = np.unique(np.concatenate(key_parts)).astype(
            np.uint64, copy=False
        )
        return keys >> _SHIFT32, (keys & _LOW32).astype(np.int32)

    hash_parts: list[np.ndarray] = []
    id_parts: list[np.ndarray] = []
    if len(short_hosts) > 0 and k <= _MAX_MYERS_LEN:
        base_u = np.uint64(_SUBSTRING_HASH_BASE)
        p_pow_u = np.uint64(pow(_SUBSTRING_HASH_BASE, k - 1, 1 << 64))
        h_cur = np.zeros(len(short_hosts), dtype=np.uint64)
        with np.errstate(over="ignore"):
            for off in range(k):
                h_cur = h_cur * base_u + (
                    encoded[short_hosts, off].astype(np.uint64) + _ONE64
                )
            hash_parts.append(h_cur.copy())
            id_parts.append(short_hosts)
            active_ids = short_hosts
            l_enc = encoded.shape[1]
            for pos in range(1, l_enc - k + 1):
                mask = lengths[active_ids] >= (pos + k)
                if not np.any(mask):
                    break
                active_ids = active_ids[mask]
                h_cur = h_cur[mask]
                leaving = (
                    encoded[active_ids, pos - 1].astype(np.uint64) + _ONE64
                )
                entering = (
                    encoded[active_ids, pos + k - 1].astype(np.uint64) + _ONE64
                )
                h_cur = (h_cur - leaving * p_pow_u) * base_u + entering
                hash_parts.append(h_cur.copy())
                id_parts.append(active_ids)

    if len(long_hosts) > 0:
        lh_list: list[int] = []
        lid_list: list[int] = []
        for j in long_hosts.tolist():
            hashes_j = _rolling_kmer_hashes_str(peptides[j], k)
            lh_list.extend(hashes_j)
            lid_list.extend([j] * len(hashes_j))
        hash_parts.append(np.asarray(lh_list, dtype=np.uint64))
        id_parts.append(np.asarray(lid_list, dtype=np.int32))

    if not hash_parts:
        return np.empty(0, dtype=np.uint64), np.empty(0, dtype=np.int32)

    all_h = np.concatenate(hash_parts)
    all_ids = np.concatenate(id_parts)
    order = np.lexsort((all_ids, all_h))
    sorted_h = all_h[order]
    sorted_ids = all_ids[order]
    unique_mask = np.empty(len(sorted_h), dtype=bool)
    unique_mask[0] = True
    unique_mask[1:] = (sorted_h[1:] != sorted_h[:-1]) | (
        sorted_ids[1:] != sorted_ids[:-1]
    )
    return sorted_h[unique_mask], sorted_ids[unique_mask]


def _find_substring_edges(
    peptides: Sequence[str],
    encoded: np.ndarray,
    lengths: np.ndarray,
    k: int,
) -> np.ndarray:
    """Return packed ``uint64`` exact nested-substring edges."""
    if int(lengths.max()) <= k:
        return np.empty(0, dtype=np.uint64)

    sorted_h, sorted_ids = _build_substring_index(
        peptides, encoded, lengths, k
    )
    if len(sorted_h) == 0:
        return np.empty(0, dtype=np.uint64)

    exact_base27 = k <= 6
    query_ids = np.flatnonzero(lengths >= k).astype(np.int32)
    if exact_base27:
        base = np.uint64(_ALPHABET_BASE)
        q_hashes = np.zeros(len(query_ids), dtype=np.uint64)
        for off in range(k):
            q_hashes = q_hashes * base + encoded[query_ids, off].astype(
                np.uint64
            )
    elif k <= _MAX_MYERS_LEN:
        base_u = np.uint64(_SUBSTRING_HASH_BASE)
        q_hashes = np.zeros(len(query_ids), dtype=np.uint64)
        with np.errstate(over="ignore"):
            for off in range(k):
                q_hashes = q_hashes * base_u + (
                    encoded[query_ids, off].astype(np.uint64) + _ONE64
                )
    else:
        q_hashes = np.asarray(
            [
                _rolling_kmer_hashes_str(peptides[i][:k], k)[0]
                for i in query_ids.tolist()
            ],
            dtype=np.uint64,
        )

    lefts = np.searchsorted(sorted_h, q_hashes, side="left")
    rights = np.searchsorted(sorted_h, q_hashes, side="right")
    hit_pos = np.flatnonzero(rights > lefts)
    out_chunks: list[np.ndarray] = []
    buf_chunks: list[np.ndarray] = []
    buf_len = 0
    verify_buf: np.ndarray | None = None
    verify_n = 0

    def _flush_edges() -> None:
        nonlocal buf_len
        if not buf_chunks:
            return
        out_chunks.append(
            buf_chunks[0]
            if len(buf_chunks) == 1
            else np.concatenate(buf_chunks)
        )
        buf_chunks.clear()
        buf_len = 0

    def _flush_verify() -> None:
        nonlocal verify_n
        if verify_buf is None or verify_n == 0:
            return
        out_chunks.append(verify_buf[:verify_n].copy())
        verify_n = 0

    for pos in hit_pos.tolist():
        i = int(query_ids[pos])
        li = int(lengths[i])
        cands = sorted_ids[int(lefts[pos]) : int(rights[pos])]
        cands = cands[(cands != i) & (lengths[cands] > li)]
        if len(cands) == 0:
            continue
        if exact_base27 and li == k:
            iu = np.uint64(i)
            cu = cands.astype(np.uint64)
            lo = np.minimum(iu, cu)
            hi = np.maximum(iu, cu)
            packed = (lo << _SHIFT32) | hi
            buf_chunks.append(packed)
            buf_len += len(packed)
            if buf_len >= _VERIFY_CHUNK_SIZE:
                _flush_edges()
            continue

        pi = peptides[i]
        for j in cands.tolist():
            if pi in peptides[j]:
                if verify_buf is None:
                    verify_buf = np.empty(_VERIFY_CHUNK_SIZE, dtype=np.uint64)
                lo_i = i if i < j else j
                hi_i = j if i < j else i
                verify_buf[verify_n] = (lo_i << 32) | hi_i
                verify_n += 1
                if verify_n >= _VERIFY_CHUNK_SIZE:
                    _flush_verify()

    _flush_edges()
    _flush_verify()
    return (
        np.concatenate(out_chunks)
        if out_chunks
        else np.empty(0, dtype=np.uint64)
    )


def build_similarity_graph(
    peptides: Sequence[str],
    *,
    max_edit_distance: float = 0.20,
    link_substrings: bool = True,
    min_substring_length: int = 6,
    max_exact_bucket: int = 32,
) -> SimilarityGraph:
    """Build the sparse weighted peptide similarity graph.

    Combines exact normalized Levenshtein edit-distance edges (via
    multi-seed indexing, lossless length/multiset prefiltering, 64-bit
    Myers verification for ``len <= 64``, and banded Ukkonen DP for
    ``len > 64``) with exact nested-substring edges of length at least
    ``min_substring_length``.

    Parameters
    ----------
    peptides : Sequence[str]
        Non-empty canonical uppercase ASCII ``A..Z`` peptide sequences.
        Node IDs preserve input order ``0..len(peptides) - 1``.
    max_edit_distance : float, default=0.20
        Normalized Levenshtein threshold in ``[0.0, 1.0)``. ``0.0``
        disables edit-distance edges.
    link_substrings : bool, default=True
        Whether to add exact nested missed-cleavage substring edges.
    min_substring_length : int, default=6
        Minimum shorter-peptide length for substring edges (``>= 1``).
    max_exact_bucket : int, default=32
        Maximum seed-bucket size expanded all-pairs (``>= 2``). Larger
        buckets use a Linclust longest-center star plus sliding window.

    Returns
    -------
    SimilarityGraph
        Deduplicated undirected graph with ``edge_u < edge_v``.
    """
    if (
        isinstance(max_edit_distance, bool)
        or not math.isfinite(max_edit_distance)
        or not (0.0 <= max_edit_distance < 1.0)
    ):
        raise ValueError(
            "max_edit_distance must be in [0.0, 1.0), "
            f"got {max_edit_distance!r}"
        )
    if isinstance(min_substring_length, bool) or min_substring_length < 1:
        raise ValueError(
            f"min_substring_length must be >= 1, got {min_substring_length!r}"
        )
    if isinstance(max_exact_bucket, bool) or max_exact_bucket < 2:
        raise ValueError(
            f"max_exact_bucket must be >= 2, got {max_exact_bucket!r}"
        )

    num_nodes = len(peptides)
    if num_nodes < 2 or (max_edit_distance == 0.0 and not link_substrings):
        return _empty_graph(num_nodes)

    encoded, lengths, counts = _encode_peptides(peptides)
    key_parts: list[np.ndarray] = []
    kind_parts: list[np.ndarray] = []

    if max_edit_distance > 0.0:
        edit_keys = _find_edit_edges(
            peptides,
            encoded,
            lengths,
            counts,
            max_edit_distance,
            max_exact_bucket,
        )
        if len(edit_keys) > 0:
            key_parts.append(edit_keys)
            kind_parts.append(
                np.full(len(edit_keys), EDGE_EDIT, dtype=np.uint8)
            )

    if link_substrings:
        sub_keys = _find_substring_edges(
            peptides, encoded, lengths, min_substring_length
        )
        if len(sub_keys) > 0:
            key_parts.append(sub_keys)
            kind_parts.append(
                np.full(len(sub_keys), EDGE_SUBSTRING, dtype=np.uint8)
            )

    if not key_parts:
        return _empty_graph(num_nodes)

    all_keys = np.concatenate(key_parts)
    all_kinds = np.concatenate(kind_parts)
    order = np.argsort(all_keys, kind="mergesort")
    keys_sorted = all_keys[order]
    kinds_sorted = all_kinds[order]

    change = np.empty(len(keys_sorted), dtype=bool)
    change[0] = True
    change[1:] = keys_sorted[1:] != keys_sorted[:-1]
    starts = np.flatnonzero(change)

    unique_keys = keys_sorted[starts]
    edge_kind = np.bitwise_or.reduceat(kinds_sorted, starts).astype(
        np.uint8, copy=False
    )
    edge_u = (unique_keys >> _SHIFT32).astype(np.int32)
    edge_v = (unique_keys & _LOW32).astype(np.int32)
    edge_weight = np.where(
        (edge_kind & EDGE_EDIT) != 0,
        np.float32(EDIT_EDGE_WEIGHT),
        np.float32(SUBSTRING_EDGE_WEIGHT),
    ).astype(np.float32, copy=False)

    return SimilarityGraph(
        num_nodes=num_nodes,
        edge_u=edge_u,
        edge_v=edge_v,
        edge_weight=edge_weight,
        edge_kind=edge_kind,
    )


@dataclass(frozen=True)
class ClusterResult:
    """Result of Strategy 6 CC + size-bounded Louvain clustering.

    Attributes
    ----------
    cluster_ids : np.ndarray
        ``int32[N]`` contiguous cluster IDs ``0..C-1``.
    raw_connected_components : int
        Number of connected components before Louvain partitioning.
    raw_max_component_peptides : int
        Largest raw connected component size in canonical peptides.
    raw_max_component_psms : int
        Largest raw connected component size in PSMs.
    oversized_components_partitioned : int
        Number of raw components partitioned by Louvain.
    effective_max_cluster_peptides : int
        Effective peptide count cap used during partitioning.
    """

    cluster_ids: np.ndarray
    raw_connected_components: int
    raw_max_component_peptides: int
    raw_max_component_psms: int
    oversized_components_partitioned: int
    effective_max_cluster_peptides: int


@dataclass(frozen=True)
class SplitAssignment:
    """Assignment of canonical peptides and unannotated MS2s to splits.

    Attributes
    ----------
    peptide_splits : np.ndarray
        ``int8[N]`` split indices in ``{0, 1, 2}``.
    unannotated_splits : np.ndarray
        ``int8[U]`` split indices in ``{0, 1, 2}``.
    cluster_result : ClusterResult
        Clustering result used to build this assignment.
    targets : SplitTargets
        Target canonical peptide counts for ``(train, val, test)``.
    """

    peptide_splits: np.ndarray
    unannotated_splits: np.ndarray
    cluster_result: ClusterResult
    targets: SplitTargets


@dataclass(frozen=True)
class SplitMetrics:
    """Summary diagnostics for a single output split.

    Attributes
    ----------
    name : str
        Split name (``"train"``, ``"val"``, or ``"test"``).
    output_file : str or None
        Output file path/name, or ``None`` when skipped.
    target_peptides : int
        Requested target unique canonical peptide count.
    unique_canonical_peptides : int
        Actual distinct canonical peptide sequences in this split.
    actual_peptide_pct : float
        Percentage of unique canonical peptides assigned to this split.
    peptide_delta : int
        ``unique_canonical_peptides - target_peptides``.
    unique_raw_annotations : int
        Distinct raw peptide annotations in this split.
    actual_psms : int
        Actual MS2 PSM count assigned (annotated + unannotated).
    actual_psm_pct : float
        Percentage of total MS2 PSMs assigned to this split.
    clusters_assigned : int
        Distinct peptide clusters assigned to this split.
    ms1_spectra_written : int
        MS1 spectra written to this split archive.
    total_spectra_written : int
        Total spectra (MS1 + MS2) written to this split archive.
    source_files_count : int
        Number of distinct source files referenced in this split.
    length_stats : dict[str, float | int | None]
        Canonical length quantiles (``min``, ``median``, ``mean``,
        ``p95``, ``max``).
    charge_histogram : dict[str, int]
        Histogram mapping charge label string to PSM count.
    """

    name: str
    output_file: str | None
    target_peptides: int
    unique_canonical_peptides: int
    actual_peptide_pct: float
    peptide_delta: int
    unique_raw_annotations: int
    actual_psms: int
    actual_psm_pct: float
    clusters_assigned: int
    ms1_spectra_written: int
    total_spectra_written: int
    source_files_count: int
    length_stats: dict[str, float | int | None]
    charge_histogram: dict[str, int]

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable dictionary of split metrics."""
        return {
            "name": self.name,
            "output_file": self.output_file,
            "target_peptides": self.target_peptides,
            "unique_canonical_peptides": self.unique_canonical_peptides,
            "actual_peptide_pct": self.actual_peptide_pct,
            "peptide_delta": self.peptide_delta,
            "unique_raw_annotations": self.unique_raw_annotations,
            "actual_psms": self.actual_psms,
            "actual_psm_pct": self.actual_psm_pct,
            "clusters_assigned": self.clusters_assigned,
            "ms1_spectra_written": self.ms1_spectra_written,
            "total_spectra_written": self.total_spectra_written,
            "source_files_count": self.source_files_count,
            "length_stats": dict(self.length_stats),
            "charge_histogram": dict(self.charge_histogram),
        }


@dataclass(frozen=True)
class SplitReport:
    """Comprehensive diagnostics report for a dataset split."""

    split_mode: str
    requested_ratios: tuple[float, float, float] | None
    requested_val_size: int | None
    requested_test_size: int | None
    max_edit_distance: float
    link_substrings: bool
    min_substring_length: int
    max_cluster_fraction: float
    seed: int
    effective_max_cluster_peptides: int
    total_ms2_psms: int
    annotated_ms2_psms: int
    unannotated_ms2_psms: int
    input_ms1_spectra: int
    unique_raw_annotations: int
    unique_canonical_peptides: int
    normalization_collapse_pct: float
    edit_edges: int
    substring_only_edges: int
    total_substring_edges: int
    total_edges: int
    non_singleton_peptides: int
    raw_connected_components: int
    raw_max_component_peptides: int
    raw_max_component_psms: int
    raw_max_component_psm_pct: float
    oversized_components_partitioned: int
    final_clusters: int
    final_max_cluster_peptides: int
    final_max_cluster_psms: int
    final_max_cluster_psm_pct: float
    splits: dict[str, SplitMetrics]
    canonical_peptide_overlap: int
    edit_edges_cross_split: int
    edit_edges_cross_split_pct: float
    substring_edges_cross_split: int
    substring_edges_cross_split_pct: float
    holdout_leakage: dict[str, dict[str, int | float]]
    warnings: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        """Return a finite JSON-serializable report dictionary."""
        return {
            "config": {
                "split_mode": self.split_mode,
                "requested_ratios": (
                    list(self.requested_ratios)
                    if self.requested_ratios is not None
                    else None
                ),
                "requested_val_size": self.requested_val_size,
                "requested_test_size": self.requested_test_size,
                "max_edit_distance": self.max_edit_distance,
                "link_substrings": self.link_substrings,
                "min_substring_length": self.min_substring_length,
                "max_cluster_fraction": self.max_cluster_fraction,
                "seed": self.seed,
                "max_cluster_peptides": self.effective_max_cluster_peptides,
            },
            "input": {
                "total_ms2_psms": self.total_ms2_psms,
                "annotated_ms2_psms": self.annotated_ms2_psms,
                "unannotated_ms2_psms": self.unannotated_ms2_psms,
                "input_ms1_spectra": self.input_ms1_spectra,
                "unique_raw_annotations": self.unique_raw_annotations,
                "unique_canonical_peptides": self.unique_canonical_peptides,
                "normalization_collapse_pct": self.normalization_collapse_pct,
            },
            "graph": {
                "edit_edges": self.edit_edges,
                "substring_only_edges": self.substring_only_edges,
                "total_substring_edges": self.total_substring_edges,
                "total_edges": self.total_edges,
                "non_singleton_peptides": self.non_singleton_peptides,
                "raw_connected_components": self.raw_connected_components,
                "raw_max_component_peptides": self.raw_max_component_peptides,
                "raw_max_component_psms": self.raw_max_component_psms,
                "raw_max_component_psm_pct": self.raw_max_component_psm_pct,
                "oversized_components_partitioned": (
                    self.oversized_components_partitioned
                ),
                "final_clusters": self.final_clusters,
                "final_max_cluster_peptides": self.final_max_cluster_peptides,
                "final_max_cluster_psms": self.final_max_cluster_psms,
                "final_max_cluster_psm_pct": self.final_max_cluster_psm_pct,
            },
            "splits": {
                name: self.splits[name].to_dict() for name in SPLIT_NAMES
            },
            "leakage": {
                "canonical_peptide_overlap": self.canonical_peptide_overlap,
                "edit_edges_cross_split": self.edit_edges_cross_split,
                "edit_edges_cross_split_pct": self.edit_edges_cross_split_pct,
                "substring_edges_cross_split": (
                    self.substring_edges_cross_split
                ),
                "substring_edges_cross_split_pct": (
                    self.substring_edges_cross_split_pct
                ),
                "holdout": {
                    key: dict(val) for key, val in self.holdout_leakage.items()
                },
            },
            "warnings": list(self.warnings),
        }


def _pct(num: int, den: int) -> float:
    """Return percentage ``100 * num / den``, or ``0.0`` if empty."""
    return (100.0 * num / den) if den > 0 else 0.0


def _validate_seed(seed: int) -> None:
    """Validate that ``seed`` is a non-negative integer (not bool)."""
    if isinstance(seed, bool) or seed < 0:
        raise ValueError(f"seed must be a non-negative integer, got {seed!r}")


def _validate_weights(
    psm_weights: np.ndarray, expected_len: int
) -> np.ndarray:
    """Validate 1-D non-negative integer PSM weight array."""
    weights = np.asarray(psm_weights)
    if weights.ndim != 1 or len(weights) != expected_len:
        raise ValueError(
            f"psm_weights must have shape ({expected_len},), "
            f"got {weights.shape}"
        )
    if not np.issubdtype(weights.dtype, np.integer) or (
        weights.dtype == np.bool_
    ):
        raise ValueError(
            f"psm_weights must have integer dtype, got {weights.dtype}"
        )
    weights_i64 = weights.astype(np.int64, copy=False)
    if np.any(weights_i64 < 0):
        raise ValueError("psm_weights must be non-negative")
    return weights_i64


def _validate_graph(graph: SimilarityGraph) -> None:
    """Validate ``SimilarityGraph`` array lengths and node bounds."""
    num_edges = len(graph.edge_u)
    if (
        len(graph.edge_v) != num_edges
        or len(graph.edge_weight) != num_edges
        or len(graph.edge_kind) != num_edges
    ):
        raise ValueError("SimilarityGraph edge arrays must have equal length")
    if num_edges > 0 and (
        int(graph.edge_u.min()) < 0
        or int(graph.edge_v.min()) < 0
        or int(graph.edge_u.max()) >= graph.num_nodes
        or int(graph.edge_v.max()) >= graph.num_nodes
    ):
        raise ValueError("SimilarityGraph edge indices out of node bounds")
    if num_edges > 0 and np.any(graph.edge_u == graph.edge_v):
        raise ValueError("SimilarityGraph must not contain self-loops")


def _relabel_contiguous_by_first_node(
    ids: np.ndarray,
) -> tuple[np.ndarray, int]:
    """Relabel IDs to contiguous ``0..C-1`` by ascending min node ID."""
    num_nodes = len(ids)
    if num_nodes == 0:
        return np.empty(0, dtype=np.int32), 0
    seen: dict[int, int] = {}
    out = np.empty(num_nodes, dtype=np.int32)
    next_id = 0
    for idx, val in enumerate(ids.tolist()):
        mapped = seen.get(val)
        if mapped is None:
            mapped = next_id
            seen[val] = mapped
            next_id += 1
        out[idx] = mapped
    return out, next_id


def _connected_components(
    num_nodes: int, edge_u: np.ndarray, edge_v: np.ndarray
) -> tuple[np.ndarray, int]:
    """Compute connected components via Union-Find with path halving."""
    if num_nodes == 0:
        return np.empty(0, dtype=np.int32), 0
    parent = list(range(num_nodes))
    size = [1] * num_nodes
    for start in range(0, len(edge_u), _CC_EDGE_CHUNK_SIZE):
        stop = start + _CC_EDGE_CHUNK_SIZE
        for u, v in zip(
            edge_u[start:stop].tolist(),
            edge_v[start:stop].tolist(),
            strict=True,
        ):
            ru = u
            while parent[ru] != ru:
                parent[ru] = parent[parent[ru]]
                ru = parent[ru]
            rv = v
            while parent[rv] != rv:
                parent[rv] = parent[parent[rv]]
                rv = parent[rv]
            if ru == rv:
                continue
            if size[ru] < size[rv]:
                ru, rv = rv, ru
            parent[rv] = ru
            size[ru] += size[rv]

    roots = np.empty(num_nodes, dtype=np.int32)
    for i in range(num_nodes):
        r = i
        while parent[r] != r:
            parent[r] = parent[parent[r]]
            r = parent[r]
        roots[i] = r
    return _relabel_contiguous_by_first_node(roots)


def _build_csr(
    num_nodes: int,
    eu: np.ndarray,
    ev: np.ndarray,
    ew: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build symmetric CSR adjacency arrays without self-loops."""
    if len(eu) == 0:
        return (
            np.zeros(num_nodes + 1, dtype=np.int64),
            np.empty(0, dtype=np.int32),
            np.empty(0, dtype=np.float64),
        )
    src = np.concatenate((eu, ev))
    dst = np.concatenate((ev, eu))
    wt = np.concatenate((ew, ew))
    order = np.lexsort((dst, src))
    src_s = src[order]
    dst_s = dst[order]
    wt_s = wt[order]
    counts = np.bincount(src_s, minlength=num_nodes).astype(np.int64)
    indptr = np.empty(num_nodes + 1, dtype=np.int64)
    indptr[0] = 0
    np.cumsum(counts, out=indptr[1:])
    return indptr, dst_s.astype(np.int32, copy=False), wt_s


def _coarsen_edges(
    eu: np.ndarray,
    ev: np.ndarray,
    ew: np.ndarray,
    comm: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Collapse inter-community edges, summing parallel weights."""
    cu = comm[eu]
    cv = comm[ev]
    inter = cu != cv
    if not np.any(inter):
        return (
            np.empty(0, dtype=np.int32),
            np.empty(0, dtype=np.int32),
            np.empty(0, dtype=np.float64),
        )
    cu = cu[inter]
    cv = cv[inter]
    ew_i = ew[inter]
    lo = np.minimum(cu, cv).astype(np.uint64)
    hi = np.maximum(cu, cv).astype(np.uint64)
    keys = (lo << _SHIFT32) | hi
    order = np.argsort(keys, kind="mergesort")
    keys_s = keys[order]
    ew_s = ew_i[order]

    change = np.empty(len(keys_s), dtype=bool)
    change[0] = True
    change[1:] = keys_s[1:] != keys_s[:-1]
    starts = np.flatnonzero(change)
    unique_keys = keys_s[starts]
    new_ew = np.add.reduceat(ew_s, starts).astype(np.float64, copy=False)
    new_eu = (unique_keys >> _SHIFT32).astype(np.int32)
    new_ev = (unique_keys & _LOW32).astype(np.int32)
    return new_eu, new_ev, new_ew


def _louvain_local_moves(
    n_nodes: int,
    indptr: np.ndarray,
    indices: np.ndarray,
    weights: np.ndarray,
    deg: np.ndarray,
    inv_2m: float,
    node_peps: np.ndarray,
    cap_pep: int,
    rng: np.random.Generator,
) -> tuple[np.ndarray, bool]:
    """Run peptide-cap-bounded Phase 1 Louvain local moves."""
    comm = list(range(n_nodes))
    sigma_tot = deg.astype(np.float64, copy=True).tolist()
    comm_peps = node_peps.tolist()
    deg_list = deg.tolist()
    indptr_list = indptr.tolist()
    indices_list = indices.tolist()
    weights_list = weights.tolist()
    node_peps_list = comm_peps.copy()

    any_moved = False
    for _ in range(_LOUVAIN_MAX_PASSES):
        moved_pass = False
        order = rng.permutation(n_nodes).tolist()
        for u in order:
            u_peps = node_peps_list[u]
            if u_peps > cap_pep:
                continue
            start = indptr_list[u]
            end = indptr_list[u + 1]
            if start == end:
                continue

            c_old = comm[u]
            d_u = deg_list[u]
            sigma_tot[c_old] -= d_u
            comm_peps[c_old] -= u_peps

            k_in: dict[int, float] = {}
            for pos in range(start, end):
                cn = comm[indices_list[pos]]
                k_in[cn] = k_in.get(cn, 0.0) + weights_list[pos]

            best_comm = c_old
            best_gain = k_in.get(c_old, 0.0) - d_u * sigma_tot[c_old] * inv_2m
            # Ascending iteration ensures lowest-ID deterministic ties.
            for cand in sorted(k_in):
                if cand == c_old:
                    continue
                if comm_peps[cand] + u_peps > cap_pep:
                    continue
                gain = k_in[cand] - d_u * sigma_tot[cand] * inv_2m
                if gain > best_gain + _MODULARITY_TOL:
                    best_gain = gain
                    best_comm = cand

            comm[u] = best_comm
            sigma_tot[best_comm] += d_u
            comm_peps[best_comm] += u_peps
            if best_comm != c_old:
                moved_pass = True
                any_moved = True
        if not moved_pass:
            break

    return np.asarray(comm, dtype=np.int32), any_moved


def _louvain_partition_component(
    n_nodes: int,
    eu: np.ndarray,
    ev: np.ndarray,
    ew: np.ndarray,
    cap_pep: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Partition one oversized component with multi-level Louvain."""
    cur_eu = eu.astype(np.int32, copy=False)
    cur_ev = ev.astype(np.int32, copy=False)
    cur_ew = ew.astype(np.float64, copy=False)
    cur_peps = np.ones(n_nodes, dtype=np.int64)

    deg = np.zeros(n_nodes, dtype=np.float64)
    np.add.at(deg, cur_eu, cur_ew)
    np.add.at(deg, cur_ev, cur_ew)
    total_2m = float(deg.sum())
    if total_2m <= 0.0:
        return np.arange(n_nodes, dtype=np.int32)
    inv_2m = 1.0 / total_2m

    orig_to_super = np.arange(n_nodes, dtype=np.int32)
    cur_n = n_nodes

    for _ in range(_LOUVAIN_MAX_LEVELS):
        if cur_n <= 1 or len(cur_eu) == 0:
            break
        indptr, indices, csr_w = _build_csr(cur_n, cur_eu, cur_ev, cur_ew)
        comm, any_moved = _louvain_local_moves(
            cur_n,
            indptr,
            indices,
            csr_w,
            deg,
            inv_2m,
            cur_peps,
            cap_pep,
            rng,
        )
        if not any_moved:
            break

        _, inverse = np.unique(comm, return_inverse=True)
        new_comm = inverse.astype(np.int32, copy=False)
        n_new = int(np.max(new_comm)) + 1
        orig_to_super = new_comm[orig_to_super]
        if n_new == cur_n:
            break

        new_peps = np.zeros(n_new, dtype=np.int64)
        new_deg = np.zeros(n_new, dtype=np.float64)
        np.add.at(new_peps, new_comm, cur_peps)
        np.add.at(new_deg, new_comm, deg)

        cur_eu, cur_ev, cur_ew = _coarsen_edges(
            cur_eu, cur_ev, cur_ew, new_comm
        )
        cur_peps = new_peps
        deg = new_deg
        cur_n = n_new

    return orig_to_super


def _partition_oversized_components(
    graph: SimilarityGraph,
    comp_ids: np.ndarray,
    comp_peps: np.ndarray,
    cap_pep: int,
    seed: int,
) -> tuple[np.ndarray, int]:
    """Partition all multi-peptide components exceeding ``cap_pep``."""
    is_over = (comp_peps > 1) & (comp_peps > cap_pep)
    over_comps = np.flatnonzero(is_over)
    if len(over_comps) == 0:
        return comp_ids.copy(), 0

    node_mask = is_over[comp_ids]
    ov_nodes = np.flatnonzero(node_mask).astype(np.int32)
    ov_node_comp = comp_ids[ov_nodes]
    node_order = np.argsort(ov_node_comp, kind="mergesort")
    ov_nodes_s = ov_nodes[node_order]
    ov_node_comp_s = ov_node_comp[node_order]
    node_left = np.searchsorted(ov_node_comp_s, over_comps, side="left")
    node_right = np.searchsorted(ov_node_comp_s, over_comps, side="right")

    edge_comp = comp_ids[graph.edge_u]
    edge_mask = is_over[edge_comp]
    ov_ec = edge_comp[edge_mask]
    edge_order = np.argsort(ov_ec, kind="mergesort")
    ov_ec_s = ov_ec[edge_order]
    ov_u_s = graph.edge_u[edge_mask][edge_order]
    ov_v_s = graph.edge_v[edge_mask][edge_order]
    ov_w_s = graph.edge_weight[edge_mask][edge_order]
    edge_left = np.searchsorted(ov_ec_s, over_comps, side="left")
    edge_right = np.searchsorted(ov_ec_s, over_comps, side="right")

    out_ids = comp_ids.copy()
    local_id = np.empty(graph.num_nodes, dtype=np.int32)
    next_cluster_id = len(comp_peps)
    rng = np.random.default_rng(np.random.PCG64(seed))

    for pos in range(len(over_comps)):
        ns = int(node_left[pos])
        ne = int(node_right[pos])
        comp_nodes = ov_nodes_s[ns:ne]
        local_id[comp_nodes] = np.arange(len(comp_nodes), dtype=np.int32)

        es = int(edge_left[pos])
        ee = int(edge_right[pos])
        local_eu = local_id[ov_u_s[es:ee]]
        local_ev = local_id[ov_v_s[es:ee]]
        local_ew = ov_w_s[es:ee].astype(np.float64, copy=False)

        local_comm = _louvain_partition_component(
            len(comp_nodes),
            local_eu,
            local_ev,
            local_ew,
            cap_pep,
            rng,
        )
        out_ids[comp_nodes] = next_cluster_id + local_comm
        next_cluster_id += int(local_comm.max()) + 1

    final_ids, _ = _relabel_contiguous_by_first_node(out_ids)
    return final_ids, len(over_comps)


def cluster_peptides(
    graph: SimilarityGraph,
    psm_weights: np.ndarray,
    targets: SplitTargets,
    *,
    max_cluster_fraction: float = 0.005,
    seed: int = 42,
) -> ClusterResult:
    """Cluster peptides via Strategy 6 CC + size-bounded Louvain.

    Keeps every connected component within the effective peptide cap
    intact, and partitions only oversized multi-peptide components with
    multi-level weighted Louvain.

    Parameters
    ----------
    graph : SimilarityGraph
        Undirected weighted peptide similarity graph.
    psm_weights : np.ndarray
        ``int64[N]`` non-negative PSM counts per canonical peptide
        (recorded for raw component diagnostics only).
    targets : SplitTargets
        Target canonical peptide counts for ``(train, val, test)``.
    max_cluster_fraction : float, default=0.005
        Maximum cluster peptide fraction in ``(0.0, 1.0]``. ``1.0``
        enables Pure Connected Components mode (no Louvain
        partitioning).
    seed : int, default=42
        Non-negative random seed for ``PCG64`` node-order shuffling.

    Returns
    -------
    ClusterResult
        Contiguous cluster assignments and component/cap diagnostics.
    """
    _validate_graph(graph)
    weights = _validate_weights(psm_weights, graph.num_nodes)
    if (
        isinstance(max_cluster_fraction, bool)
        or not math.isfinite(max_cluster_fraction)
        or not (0.0 < max_cluster_fraction <= 1.0)
    ):
        raise ValueError(
            "max_cluster_fraction must be in (0.0, 1.0], "
            f"got {max_cluster_fraction!r}"
        )
    _validate_seed(seed)
    active_targets = [t for t in targets.as_tuple if t > 0]
    if not active_targets or any(t < 0 for t in targets.as_tuple):
        raise ValueError(
            "targets must be non-negative with at least one active split"
        )

    num_nodes = graph.num_nodes
    if num_nodes == 0:
        return ClusterResult(
            cluster_ids=np.empty(0, dtype=np.int32),
            raw_connected_components=0,
            raw_max_component_peptides=0,
            raw_max_component_psms=0,
            oversized_components_partitioned=0,
            effective_max_cluster_peptides=0,
        )

    comp_ids, raw_cc = _connected_components(
        num_nodes, graph.edge_u, graph.edge_v
    )
    comp_peps = np.bincount(comp_ids, minlength=raw_cc).astype(np.int64)
    comp_psms = np.zeros(raw_cc, dtype=np.int64)
    np.add.at(comp_psms, comp_ids, weights)
    raw_max_peps = int(np.max(comp_peps))
    raw_max_psms = int(np.max(comp_psms))

    if max_cluster_fraction == 1.0:
        return ClusterResult(
            cluster_ids=comp_ids,
            raw_connected_components=raw_cc,
            raw_max_component_peptides=raw_max_peps,
            raw_max_component_psms=raw_max_psms,
            oversized_components_partitioned=0,
            effective_max_cluster_peptides=num_nodes,
        )

    s_min = min(active_targets)
    cap_pep = min(
        max(2, int(targets.train)),
        max(
            2,
            min(_SMALL_CAP_FLOOR, s_min),
            math.floor(max_cluster_fraction * num_nodes),
        ),
    )

    cluster_ids, oversized_count = _partition_oversized_components(
        graph,
        comp_ids,
        comp_peps,
        cap_pep,
        seed,
    )

    # Small-holdout feasibility guard: tighten peptide cap if oversized
    # clusters leave fewer than val + test peptides in eligible
    # clusters.
    holdout_target = int(targets.val) + int(targets.test)
    if s_min >= 2 and holdout_target > 0:
        num_clusters = int(cluster_ids.max()) + 1
        c_peps = np.bincount(cluster_ids, minlength=num_clusters).astype(
            np.int64
        )
        eligible_peps = int(c_peps[c_peps <= s_min].sum())
        if eligible_peps < holdout_target:
            tight_cap = min(cap_pep, max(2, s_min // 2))
            if tight_cap < cap_pep:
                cap_pep = tight_cap
                cluster_ids, oversized_count = _partition_oversized_components(
                    graph,
                    comp_ids,
                    comp_peps,
                    cap_pep,
                    seed,
                )

    return ClusterResult(
        cluster_ids=cluster_ids,
        raw_connected_components=raw_cc,
        raw_max_component_peptides=raw_max_peps,
        raw_max_component_psms=raw_max_psms,
        oversized_components_partitioned=oversized_count,
        effective_max_cluster_peptides=cap_pep,
    )


def _assign_unannotated_splits(
    num_unannotated: int,
    targets: SplitTargets,
    seed: int,
) -> np.ndarray:
    """Distribute unannotated MS2s proportionally across active splits."""
    if num_unannotated == 0:
        return np.empty(0, dtype=np.int8)
    t_arr = targets.as_tuple
    active_splits = targets.active_splits
    total = targets.total
    quotients = [(num_unannotated * t_arr[s]) // total for s in active_splits]
    remainders = [(num_unannotated * t_arr[s]) % total for s in active_splits]
    leftover = num_unannotated - sum(quotients)
    if leftover > 0:
        order = sorted(
            range(len(active_splits)),
            key=lambda i: (-remainders[i], active_splits[i]),
        )
        for idx in order[:leftover]:
            quotients[idx] += 1
    out = np.empty(num_unannotated, dtype=np.int8)
    cursor = 0
    for s, count in zip(active_splits, quotients, strict=True):
        if count > 0:
            out[cursor : cursor + count] = s
            cursor += count
    rng = np.random.default_rng([seed, 1])
    return rng.permutation(out)


def assign_clusters_to_splits(
    cluster_result: ClusterResult,
    targets: SplitTargets,
    *,
    num_unannotated: int = 0,
    seed: int = 42,
) -> SplitAssignment:
    """Assign peptide clusters and unannotated MS2s to splits.

    Places oversized atomic peptide clusters exceeding every non-train
    target first, shuffles all remaining clusters uniformly by ``seed``
    for unbiased capacity-aware placement by unique canonical peptide
    count, and runs a bounded L1 polish pass to minimize target
    deviation. Unannotated MS2 spectra are distributed proportionally
    across active splits without altering peptide assignments.

    Parameters
    ----------
    cluster_result : ClusterResult
        Clustering result with contiguous ``cluster_ids``.
    targets : SplitTargets
        Exact integer canonical peptide targets for
        ``(train, val, test)``.
    num_unannotated : int, default=0
        Number of unannotated MS2 spectra distributed proportionally
        across active splits.
    seed : int, default=42
        Non-negative random seed for uniform cluster ordering.

    Returns
    -------
    SplitAssignment
        Per-peptide and per-unannotated split assignments in
        ``{0, 1, 2}``.
    """
    cluster_ids = np.asarray(cluster_result.cluster_ids)
    if cluster_ids.ndim != 1 or not np.issubdtype(
        cluster_ids.dtype, np.integer
    ):
        raise ValueError("cluster_result.cluster_ids must be a 1-D int array")
    if isinstance(num_unannotated, bool) or num_unannotated < 0:
        raise ValueError(
            f"num_unannotated must be >= 0, got {num_unannotated!r}"
        )
    _validate_seed(seed)
    t_arr = list(targets.as_tuple)
    if any(t < 0 for t in t_arr) or targets.total <= 0:
        raise ValueError("targets must be non-negative with positive total")
    num_peptides = len(cluster_ids)
    if num_peptides != targets.total:
        raise ValueError(
            f"Total peptide count ({num_peptides}) does not match "
            f"targets.total ({targets.total})"
        )

    active_splits = targets.active_splits
    if int(cluster_ids.min()) < 0:
        raise ValueError("cluster_ids must be non-negative")
    num_units = int(cluster_ids.max()) + 1
    unit_weights = np.bincount(cluster_ids, minlength=num_units).astype(
        np.int64
    )

    unit_split = np.zeros(num_units, dtype=np.int8)
    cur = [0, 0, 0]
    non_train_targets = [t_arr[s] for s in active_splits if s != 0]
    max_non_train = max(non_train_targets, default=0)

    oversized_ids: list[int] = []
    remaining_ids: list[int] = []
    if non_train_targets:
        for uid, w in enumerate(unit_weights.tolist()):
            if w > max_non_train:
                oversized_ids.append(uid)
            else:
                remaining_ids.append(uid)
    else:
        remaining_ids = list(range(num_units))

    oversized_ids.sort(key=lambda uid: (-int(unit_weights[uid]), uid))
    for uid in oversized_ids:
        w = int(unit_weights[uid])
        best_s = max(active_splits, key=lambda s: (t_arr[s] - cur[s], -s))
        unit_split[uid] = best_s
        cur[best_s] += w

    shuffled: list[int] = []
    if remaining_ids:
        rng = np.random.default_rng(seed)
        rem_arr = np.asarray(remaining_ids, dtype=np.int32)
        shuffled = rng.permutation(rem_arr).tolist()
        for uid in shuffled:
            w = int(unit_weights[uid])
            if w == 0:
                unit_split[uid] = active_splits[0]
                continue
            fit_splits = [s for s in active_splits if cur[s] + w <= t_arr[s]]
            if fit_splits:
                best_s = max(
                    fit_splits,
                    key=lambda s: ((t_arr[s] - cur[s]) / t_arr[s], -s),
                )
            else:
                best_s = min(
                    active_splits,
                    key=lambda s: ((cur[s] + w - t_arr[s]) / t_arr[s], s),
                )
            unit_split[uid] = best_s
            cur[best_s] += w

    # Single bounded L1 polish pass from over-target to under-target.
    l1_err = sum(abs(cur[s] - t_arr[s]) for s in active_splits)
    if l1_err > 0 and shuffled:
        max_err = max(abs(cur[s] - t_arr[s]) for s in active_splits)
        for uid in shuffled:
            w = int(unit_weights[uid])
            if w <= 0 or w >= 2 * max_err:
                continue
            src = int(unit_split[uid])
            if cur[src] <= t_arr[src]:
                continue
            best_dst = -1
            best_gain = 0
            for dst in active_splits:
                if dst == src or cur[dst] >= t_arr[dst]:
                    continue
                old_e = abs(cur[src] - t_arr[src]) + abs(cur[dst] - t_arr[dst])
                new_e = abs(cur[src] - w - t_arr[src]) + abs(
                    cur[dst] + w - t_arr[dst]
                )
                gain = old_e - new_e
                if gain > best_gain:
                    best_gain = gain
                    best_dst = dst
            if best_dst >= 0:
                unit_split[uid] = best_dst
                cur[src] -= w
                cur[best_dst] += w
                l1_err -= best_gain
                if l1_err == 0:
                    break
                max_err = max(abs(cur[s] - t_arr[s]) for s in active_splits)

    peptide_splits = unit_split[cluster_ids].astype(np.int8)
    unannotated_splits = _assign_unannotated_splits(
        num_unannotated, targets, seed
    )
    return SplitAssignment(
        peptide_splits=peptide_splits,
        unannotated_splits=unannotated_splits,
        cluster_result=cluster_result,
        targets=targets,
    )


def _length_stats(lengths: np.ndarray) -> dict[str, float | int | None]:
    """Compute canonical peptide length summary statistics."""
    if len(lengths) == 0:
        return {
            "min": None,
            "median": None,
            "mean": None,
            "p95": None,
            "max": None,
        }
    return {
        "min": int(lengths.min()),
        "median": float(np.median(lengths)),
        "mean": float(np.mean(lengths)),
        "p95": float(np.percentile(lengths, 95)),
        "max": int(lengths.max()),
    }


def _normalize_charge_histogram(
    raw_hist: Mapping[int | str, int] | None,
) -> dict[str, int]:
    """Normalize charge histogram keys to sorted strings."""
    if not raw_hist:
        return {}
    items: list[tuple[tuple[int, int, str], str, int]] = []
    for key, count in raw_hist.items():
        key_str = str(key)
        try:
            sort_key = (0, int(key_str), key_str)
        except ValueError:
            sort_key = (1, 0, key_str)
        items.append((sort_key, key_str, int(count)))
    items.sort(key=lambda item: item[0])
    return {key_str: count for _, key_str, count in items}


def compute_split_report(
    *,
    config: SplitConfig,
    graph: SimilarityGraph,
    assignment: SplitAssignment,
    canonical_lengths: np.ndarray,
    psm_weights: np.ndarray,
    unique_raw_annotations: int | None = None,
    input_ms1_spectra: int = 0,
    output_files: Mapping[str, str | None] | None = None,
    unique_raw_annotations_by_split: Mapping[str, int] | None = None,
    ms1_spectra_by_split: Mapping[str, int] | None = None,
    source_files_by_split: Mapping[str, int] | None = None,
    charge_histograms_by_split: Mapping[str, Mapping[int | str, int]]
    | None = None,
    warnings: Sequence[str] = (),
) -> SplitReport:
    """Compute comprehensive split diagnostics and leakage metrics.

    Parameters
    ----------
    config : SplitConfig
        Validated splitting configuration.
    graph : SimilarityGraph
        Similarity graph built over canonical peptides ``0..N-1``.
    assignment : SplitAssignment
        Final peptide and unannotated MS2 split assignments.
    canonical_lengths : np.ndarray
        ``int32[N]`` canonical sequence length for each peptide node.
    psm_weights : np.ndarray
        ``int64[N]`` non-negative PSM counts per canonical peptide.
    unique_raw_annotations : int or None, default=None
        Total distinct raw annotations before canonicalization.
        Defaults to ``graph.num_nodes``.
    input_ms1_spectra : int, default=0
        Total MS1 spectra present in the input archive(s).
    output_files : Mapping[str, str | None] or None, default=None
        Optional per-split output file names or paths.
    unique_raw_annotations_by_split : Mapping[str, int] or None
        Optional per-split distinct raw annotation counts. Defaults to
        ``unique_canonical_peptides`` per split.
    ms1_spectra_by_split : Mapping[str, int] or None, default=None
        Optional per-split MS1 spectra written counts.
    source_files_by_split : Mapping[str, int] or None, default=None
        Optional per-split referenced source-file counts.
    charge_histograms_by_split : Mapping or None, default=None
        Optional per-split charge histograms.
    warnings : Sequence[str], default=()
        Optional warning messages to include in the report.

    Returns
    -------
    SplitReport
        Structured diagnostics report with JSON-clean ``to_dict()``.
    """
    _validate_graph(graph)
    num_nodes = graph.num_nodes
    weights = _validate_weights(psm_weights, num_nodes)
    lengths = np.asarray(canonical_lengths, dtype=np.int32)
    if lengths.ndim != 1 or len(lengths) != num_nodes:
        raise ValueError(
            f"canonical_lengths must have shape ({num_nodes},), "
            f"got {lengths.shape}"
        )
    pep_splits = np.asarray(assignment.peptide_splits, dtype=np.int8)
    if pep_splits.ndim != 1 or len(pep_splits) != num_nodes:
        raise ValueError(
            f"peptide_splits must have shape ({num_nodes},), "
            f"got {pep_splits.shape}"
        )
    if num_nodes > 0 and (
        int(np.min(pep_splits)) < 0 or int(np.max(pep_splits)) > 2
    ):
        raise ValueError("peptide_splits values must lie in {0, 1, 2}")
    unann_splits = np.asarray(assignment.unannotated_splits, dtype=np.int8)
    if unann_splits.ndim != 1:
        raise ValueError("unannotated_splits must be a 1-D array")
    if len(unann_splits) > 0 and (
        int(np.min(unann_splits)) < 0 or int(np.max(unann_splits)) > 2
    ):
        raise ValueError("unannotated_splits values must lie in {0, 1, 2}")
    cr = assignment.cluster_result
    cluster_ids = np.asarray(cr.cluster_ids, dtype=np.int32)
    if cluster_ids.ndim != 1 or len(cluster_ids) != num_nodes:
        raise ValueError(
            f"cluster_result.cluster_ids must have shape ({num_nodes},), "
            f"got {cluster_ids.shape}"
        )
    if input_ms1_spectra < 0:
        raise ValueError(
            f"input_ms1_spectra must be >= 0, got {input_ms1_spectra!r}"
        )

    eff_raw = (
        num_nodes
        if unique_raw_annotations is None
        else int(unique_raw_annotations)
    )
    if eff_raw < num_nodes:
        raise ValueError(
            f"unique_raw_annotations ({eff_raw}) cannot be smaller than "
            f"unique_canonical_peptides ({num_nodes})"
        )

    annotated_psms = int(weights.sum())
    unannotated_psms = len(unann_splits)
    total_psms = annotated_psms + unannotated_psms
    collapse_pct = (
        100.0 * (eff_raw - num_nodes) / eff_raw if eff_raw > 0 else 0.0
    )

    is_edit = (graph.edge_kind & EDGE_EDIT) != 0
    is_sub = (graph.edge_kind & EDGE_SUBSTRING) != 0
    is_sub_only = graph.edge_kind == EDGE_SUBSTRING
    edit_edges = int(np.count_nonzero(is_edit))
    total_sub_edges = int(np.count_nonzero(is_sub))
    sub_only_edges = int(np.count_nonzero(is_sub_only))
    total_edges = len(graph.edge_u)

    has_edge = np.zeros(num_nodes, dtype=bool)
    if total_edges > 0:
        has_edge[graph.edge_u] = True
        has_edge[graph.edge_v] = True
    non_singleton_peps = int(np.count_nonzero(has_edge))

    if num_nodes > 0:
        _, inv, unique_counts = np.unique(
            cluster_ids, return_inverse=True, return_counts=True
        )
        final_clusters = len(unique_counts)
        final_max_peps = int(np.max(unique_counts))
        c_psms = np.zeros(final_clusters, dtype=np.int64)
        np.add.at(c_psms, inv, weights)
        final_max_psms = int(np.max(c_psms))
    else:
        final_clusters = 0
        final_max_peps = 0
        final_max_psms = 0

    targets_tuple = assignment.targets.as_tuple
    splits_dict: dict[str, SplitMetrics] = {}
    for s_idx, name in enumerate(SPLIT_NAMES):
        mask = pep_splits == s_idx
        unann_s = int(np.count_nonzero(unann_splits == s_idx))
        actual_s = int(weights[mask].sum()) + unann_s
        target_s = int(targets_tuple[s_idx])
        unique_canon_s = int(np.count_nonzero(mask))
        unique_raw_s = (
            unique_canon_s
            if unique_raw_annotations_by_split is None
            else int(unique_raw_annotations_by_split.get(name, 0))
        )
        clusters_s = (
            len(np.unique(cluster_ids[mask])) if unique_canon_s > 0 else 0
        )
        ms1_s = (
            0
            if ms1_spectra_by_split is None
            else int(ms1_spectra_by_split.get(name, 0))
        )
        sf_s = (
            0
            if source_files_by_split is None
            else int(source_files_by_split.get(name, 0))
        )
        out_file = None if output_files is None else output_files.get(name)
        raw_hist = (
            None
            if charge_histograms_by_split is None
            else charge_histograms_by_split.get(name)
        )
        splits_dict[name] = SplitMetrics(
            name=name,
            output_file=out_file,
            target_peptides=target_s,
            unique_canonical_peptides=unique_canon_s,
            actual_peptide_pct=_pct(unique_canon_s, num_nodes),
            peptide_delta=unique_canon_s - target_s,
            unique_raw_annotations=unique_raw_s,
            actual_psms=actual_s,
            actual_psm_pct=_pct(actual_s, total_psms),
            clusters_assigned=clusters_s,
            ms1_spectra_written=ms1_s,
            total_spectra_written=actual_s + ms1_s,
            source_files_count=sf_s,
            length_stats=_length_stats(lengths[mask]),
            charge_histogram=_normalize_charge_histogram(raw_hist),
        )

    # Each node maps to exactly one split in {0, 1, 2}, validated above.
    overlap = 0

    if total_edges > 0:
        su = pep_splits[graph.edge_u]
        sv = pep_splits[graph.edge_v]
        cross = su != sv
        edit_cross = int(np.count_nonzero(is_edit & cross))
        sub_cross = int(np.count_nonzero(is_sub & cross))
        has_train_edit = np.zeros(num_nodes, dtype=bool)
        has_train_edit[graph.edge_v[is_edit & (su == 0)]] = True
        has_train_edit[graph.edge_u[is_edit & (sv == 0)]] = True
        has_train_sub = np.zeros(num_nodes, dtype=bool)
        has_train_sub[graph.edge_v[is_sub & (su == 0)]] = True
        has_train_sub[graph.edge_u[is_sub & (sv == 0)]] = True
    else:
        edit_cross = 0
        sub_cross = 0
        has_train_edit = np.zeros(num_nodes, dtype=bool)
        has_train_sub = np.zeros(num_nodes, dtype=bool)

    holdout_leakage: dict[str, dict[str, int | float]] = {}
    for s_idx, name in ((1, "val"), (2, "test")):
        mask = pep_splits == s_idx
        n_pep = int(np.count_nonzero(mask))
        n_psm = int(weights[mask].sum())
        edit_pep = int(np.count_nonzero(mask & has_train_edit))
        edit_psm = int(weights[mask & has_train_edit].sum())
        sub_pep = int(np.count_nonzero(mask & has_train_sub))
        sub_psm = int(weights[mask & has_train_sub].sum())
        holdout_leakage[name] = {
            "peptides_with_train_edit_neighbor": edit_pep,
            "peptides_with_train_edit_neighbor_pct": _pct(edit_pep, n_pep),
            "psms_with_train_edit_neighbor": edit_psm,
            "psms_with_train_edit_neighbor_pct": _pct(edit_psm, n_psm),
            "peptides_with_train_substring_partner": sub_pep,
            "peptides_with_train_substring_partner_pct": _pct(sub_pep, n_pep),
            "psms_with_train_substring_partner": sub_psm,
            "psms_with_train_substring_partner_pct": _pct(sub_psm, n_psm),
        }

    return SplitReport(
        split_mode=config.mode,
        requested_ratios=config.ratios,
        requested_val_size=config.val_size,
        requested_test_size=config.test_size,
        max_edit_distance=config.max_edit_distance,
        link_substrings=config.link_substrings,
        min_substring_length=config.min_substring_length,
        max_cluster_fraction=config.max_cluster_fraction,
        seed=config.seed,
        effective_max_cluster_peptides=cr.effective_max_cluster_peptides,
        total_ms2_psms=total_psms,
        annotated_ms2_psms=annotated_psms,
        unannotated_ms2_psms=unannotated_psms,
        input_ms1_spectra=int(input_ms1_spectra),
        unique_raw_annotations=eff_raw,
        unique_canonical_peptides=num_nodes,
        normalization_collapse_pct=collapse_pct,
        edit_edges=edit_edges,
        substring_only_edges=sub_only_edges,
        total_substring_edges=total_sub_edges,
        total_edges=total_edges,
        non_singleton_peptides=non_singleton_peps,
        raw_connected_components=cr.raw_connected_components,
        raw_max_component_peptides=cr.raw_max_component_peptides,
        raw_max_component_psms=cr.raw_max_component_psms,
        raw_max_component_psm_pct=_pct(cr.raw_max_component_psms, total_psms),
        oversized_components_partitioned=cr.oversized_components_partitioned,
        final_clusters=final_clusters,
        final_max_cluster_peptides=final_max_peps,
        final_max_cluster_psms=final_max_psms,
        final_max_cluster_psm_pct=_pct(final_max_psms, total_psms),
        splits=splits_dict,
        canonical_peptide_overlap=overlap,
        edit_edges_cross_split=edit_cross,
        edit_edges_cross_split_pct=_pct(edit_cross, edit_edges),
        substring_edges_cross_split=sub_cross,
        substring_edges_cross_split_pct=_pct(sub_cross, total_sub_edges),
        holdout_leakage=holdout_leakage,
        warnings=tuple(warnings),
    )


def format_split_report(report: SplitReport) -> str:
    """Format a ``SplitReport`` as human- and machine-readable text.

    Includes ``Key: value`` summary lines (``Train peptides:``,
    ``Validation peptides:``, ``Test peptides:``, ``Train PSMs:``,
    ``Validation PSMs:``, ``Test PSMs:``, ``Cross-split edit edges:``)
    suitable for parsing in workflow completion summaries.

    Parameters
    ----------
    report : SplitReport
        Computed dataset split diagnostics report.

    Returns
    -------
    str
        Multi-line plain-text report ending with a newline.
    """
    train = report.splits["train"]
    val = report.splits["val"]
    test = report.splits["test"]

    lines: list[str] = [
        "Peptide Dataset Split Report",
        "============================",
        f"Train peptides: {train.unique_canonical_peptides} "
        f"({train.actual_peptide_pct:.2f}%, "
        f"target={train.target_peptides}, delta={train.peptide_delta:+d})",
        f"Validation peptides: {val.unique_canonical_peptides} "
        f"({val.actual_peptide_pct:.2f}%, "
        f"target={val.target_peptides}, delta={val.peptide_delta:+d})",
        f"Test peptides: {test.unique_canonical_peptides} "
        f"({test.actual_peptide_pct:.2f}%, "
        f"target={test.target_peptides}, delta={test.peptide_delta:+d})",
        f"Train PSMs: {train.actual_psms} ({train.actual_psm_pct:.2f}%)",
        f"Validation PSMs: {val.actual_psms} ({val.actual_psm_pct:.2f}%)",
        f"Test PSMs: {test.actual_psms} ({test.actual_psm_pct:.2f}%)",
        f"Canonical peptide overlap: {report.canonical_peptide_overlap}",
        f"Cross-split edit edges: {report.edit_edges_cross_split} / "
        f"{report.edit_edges} ({report.edit_edges_cross_split_pct:.2f}%)",
        f"Cross-split substring edges: {report.substring_edges_cross_split} / "
        f"{report.total_substring_edges} "
        f"({report.substring_edges_cross_split_pct:.2f}%)",
        "",
        "Configuration",
        "-------------",
        f"Split mode: {report.split_mode}",
    ]
    if report.requested_ratios is not None:
        r_str = ",".join(f"{v:.6g}" for v in report.requested_ratios)
        lines.append(f"Requested ratios: {r_str}")
    else:
        lines.append(
            f"Requested val_size: {report.requested_val_size}, "
            f"test_size: {report.requested_test_size}"
        )
    lines.extend(
        [
            f"Max edit distance: {report.max_edit_distance}",
            f"Link substrings: {report.link_substrings}",
            f"Min substring length: {report.min_substring_length}",
            f"Max cluster fraction: {report.max_cluster_fraction}",
            f"Seed: {report.seed}",
            "Effective max cluster peptides: "
            f"{report.effective_max_cluster_peptides}",
            "",
            "Input & Canonicalization",
            "------------------------",
            f"Total MS2 PSMs: {report.total_ms2_psms}",
            f"Annotated MS2 PSMs: {report.annotated_ms2_psms}",
            f"Unannotated MS2 PSMs: {report.unannotated_ms2_psms}",
            f"Input MS1 spectra: {report.input_ms1_spectra}",
            f"Unique raw annotations: {report.unique_raw_annotations}",
            f"Unique canonical peptides: {report.unique_canonical_peptides}",
            "Normalization collapse: "
            f"{report.normalization_collapse_pct:.2f}%",
            "",
            "Graph & Clustering",
            "------------------",
            f"Edit edges: {report.edit_edges}",
            f"Substring-only edges: {report.substring_only_edges}",
            f"Total edges: {report.total_edges}",
            f"Non-singleton peptides: {report.non_singleton_peptides}",
            f"Raw connected components: {report.raw_connected_components}",
            f"Raw max component peptides: {report.raw_max_component_peptides}",
            f"Raw max component PSMs: {report.raw_max_component_psms} "
            f"({report.raw_max_component_psm_pct:.2f}%)",
            "Oversized components partitioned: "
            f"{report.oversized_components_partitioned}",
            f"Final clusters: {report.final_clusters}",
            f"Final max cluster peptides: {report.final_max_cluster_peptides}",
            f"Final max cluster PSMs: {report.final_max_cluster_psms} "
            f"({report.final_max_cluster_psm_pct:.2f}%)",
            "",
            "Per-Split Metrics",
            "-----------------",
        ]
    )

    for name in SPLIT_NAMES:
        m = report.splits[name]
        out_label = (
            m.output_file
            if m.output_file is not None
            else ("skipped (target=0)" if m.target_peptides == 0 else "none")
        )
        ls = m.length_stats
        if ls["min"] is None:
            len_str = "n/a"
        else:
            len_str = (
                f"min={ls['min']}, median={ls['median']:.2f}, "
                f"mean={ls['mean']:.2f}, p95={ls['p95']:.2f}, max={ls['max']}"
            )
        charge_str = (
            ", ".join(f"{k}:{v}" for k, v in m.charge_histogram.items())
            if m.charge_histogram
            else "n/a"
        )
        lines.extend(
            [
                f"[{name}]",
                f"  Output file: {out_label}",
                f"  Target peptides: {m.target_peptides}",
                f"  Unique canonical peptides: {m.unique_canonical_peptides}",
                f"  Actual peptide share: {m.actual_peptide_pct:.2f}%",
                f"  Peptide delta: {m.peptide_delta:+d}",
                f"  Unique raw annotations: {m.unique_raw_annotations}",
                f"  Actual PSMs: {m.actual_psms} ({m.actual_psm_pct:.2f}%)",
                f"  Clusters assigned: {m.clusters_assigned}",
                f"  MS1 spectra written: {m.ms1_spectra_written}",
                f"  Total spectra written: {m.total_spectra_written}",
                f"  Source files count: {m.source_files_count}",
                f"  Canonical length stats: {len_str}",
                f"  Charge histogram: {charge_str}",
            ]
        )

    lines.extend(
        ["", "Cross-Split Leakage Audit", "-------------------------"]
    )
    for name in ("val", "test"):
        hl = report.holdout_leakage[name]
        lines.extend(
            [
                f"[{name} vs train]",
                "  Peptides with train edit neighbor: "
                f"{hl['peptides_with_train_edit_neighbor']} "
                f"({hl['peptides_with_train_edit_neighbor_pct']:.2f}%)",
                "  PSMs with train edit neighbor: "
                f"{hl['psms_with_train_edit_neighbor']} "
                f"({hl['psms_with_train_edit_neighbor_pct']:.2f}%)",
                "  Peptides with train substring partner: "
                f"{hl['peptides_with_train_substring_partner']} "
                f"({hl['peptides_with_train_substring_partner_pct']:.2f}%)",
                "  PSMs with train substring partner: "
                f"{hl['psms_with_train_substring_partner']} "
                f"({hl['psms_with_train_substring_partner_pct']:.2f}%)",
            ]
        )

    if report.warnings:
        lines.extend(["", "Warnings", "--------"])
        lines.extend(f"- {warning}" for warning in report.warnings)

    return "\n".join(lines) + "\n"


@dataclass(frozen=True)
class _FileScanSummary:
    """Compact per-file state retained between Pass 1 and Pass 2."""

    num_spectra: int
    has_ms1: bool
    ms1_flanking_scans: tuple[int, int] | None
    ms1_rt_window_sec: tuple[float, float] | None
    indices: np.ndarray | None
    ms_levels: np.ndarray
    source_file_codes: np.ndarray
    times: np.ndarray
    precursor_pos: np.ndarray | None
    precursor_src_indices: np.ndarray
    precursor_target_indices: np.ndarray
    ms2_positions: np.ndarray
    ms2_raw_ids: np.ndarray
    ms2_canon_ids: np.ndarray
    ms2_charges: np.ndarray


def _validate_ms1_window_args(
    ms1_flanking_scans: MS1FlankingInput | None,
    ms1_rt_window_sec: MS1RtWindowInput,
) -> MS1SelectionConfig | None:
    """Validate optional MS1 flanking window overrides."""
    if ms1_flanking_scans is None and ms1_rt_window_sec is None:
        return None
    flank_pair = (
        parse_ms1_flanking_scans(ms1_flanking_scans)
        if ms1_flanking_scans is not None
        else (0, 0)
    )
    rt_pair = parse_ms1_rt_window(ms1_rt_window_sec)
    return MS1SelectionConfig(flanking_scans=flank_pair, rt_window_sec=rt_pair)


def _resolve_file_ms1_window(
    file_state: _FileScanSummary,
    override_cfg: MS1SelectionConfig | None,
) -> tuple[MS1SelectionConfig, bool]:
    """Return ``(ms1_config, use_fallback)`` for one input archive."""
    if override_cfg is not None:
        return override_cfg, False
    auto_flank = file_state.ms1_flanking_scans
    auto_rt = file_state.ms1_rt_window_sec
    if auto_flank is not None or auto_rt is not None:
        auto_cfg = MS1SelectionConfig(
            flanking_scans=auto_flank if auto_flank is not None else (0, 0),
            rt_window_sec=auto_rt,
        )
        if auto_cfg.enabled:
            return auto_cfg, False
    return MS1SelectionConfig(), True


def _group_sorted_runs(
    codes: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Sort codes stably and return ``(order, unique, starts, ends)``."""
    order = np.argsort(codes, kind="stable")
    sorted_codes = codes[order]
    change = np.empty(len(sorted_codes), dtype=bool)
    change[0] = True
    change[1:] = sorted_codes[1:] != sorted_codes[:-1]
    starts = np.flatnonzero(change)
    ends = np.empty_like(starts)
    ends[:-1] = starts[1:]
    ends[-1] = len(sorted_codes)
    return order, sorted_codes[starts], starts, ends


def _mark_parent_ms1_for_file(
    file_state: _FileScanSummary,
    ms2_splits: np.ndarray,
    split_mask: np.ndarray,
) -> np.ndarray:
    """Mark direct parent MS1 scans and return parent row positions."""
    ms2_pos = file_state.ms2_positions
    parent_by_ms2 = np.full(len(ms2_pos), -1, dtype=np.int64)
    if len(ms2_pos) == 0:
        return parent_by_ms2

    if file_state.precursor_pos is not None:
        prec_pos_arr = file_state.precursor_pos[ms2_pos]
        valid = (prec_pos_arr >= 0) & (prec_pos_arr < file_state.num_spectra)
        if not np.any(valid):
            return parent_by_ms2
        p_pos = prec_pos_arr[valid]
        s_val = ms2_splits[valid]
        src_pos = ms2_pos[valid]
        bad_lv = file_state.ms_levels[p_pos] != 1
        if np.any(bad_lv):
            bi = int(np.flatnonzero(bad_lv)[0])
            bp = int(p_pos[bi])
            raise ValueError(
                f"Precursor link {int(src_pos[bi])} -> {bp} targets non-MS1 "
                f"spectrum (ms_level={int(file_state.ms_levels[bp])})"
            )
        parent_by_ms2[valid] = p_pos
        np.bitwise_or.at(
            split_mask, p_pos, np.uint8(1) << s_val.astype(np.uint8)
        )
        return parent_by_ms2

    p_src = file_state.precursor_src_indices
    p_tgt = file_state.precursor_target_indices
    indices = file_state.indices
    if len(p_src) == 0 or indices is None or len(indices) == 0:
        return parent_by_ms2

    ms2_src = indices[ms2_pos]
    ins = np.searchsorted(p_src, ms2_src)
    safe_ins = np.minimum(ins, len(p_src) - 1)
    matched = (ins < len(p_src)) & (p_src[safe_ins] == ms2_src)
    if not np.any(matched):
        return parent_by_ms2

    m_idx = np.flatnonzero(matched)
    m_src = ms2_src[m_idx]
    m_tgt = p_tgt[ins[m_idx]]
    m_split = ms2_splits[m_idx]

    if len(indices) <= 1 or bool(np.all(indices[:-1] < indices[1:])):
        t_ins = np.searchsorted(indices, m_tgt)
        safe_t = np.minimum(t_ins, len(indices) - 1)
        t_ok = (t_ins < len(indices)) & (indices[safe_t] == m_tgt)
        prec_pos_m = t_ins[t_ok]
        m_idx_ok = m_idx[t_ok]
        m_src_ok = m_src[t_ok]
        m_tgt_ok = m_tgt[t_ok]
        m_split_ok = m_split[t_ok]
    else:
        idx_to_pos = {
            int(src_i): pos for pos, src_i in enumerate(indices.tolist())
        }
        keep_pos: list[int] = []
        keep_ms2_i: list[int] = []
        keep_src: list[int] = []
        keep_tgt: list[int] = []
        keep_sp: list[int] = []
        for ms2_i, s_i, t_i, sp in zip(
            m_idx.tolist(),
            m_src.tolist(),
            m_tgt.tolist(),
            m_split.tolist(),
            strict=True,
        ):
            pos = idx_to_pos.get(t_i)
            if pos is not None:
                keep_pos.append(pos)
                keep_ms2_i.append(ms2_i)
                keep_src.append(s_i)
                keep_tgt.append(t_i)
                keep_sp.append(sp)
        prec_pos_m = np.asarray(keep_pos, dtype=np.int64)
        m_idx_ok = np.asarray(keep_ms2_i, dtype=np.int64)
        m_src_ok = np.asarray(keep_src, dtype=np.uint64)
        m_tgt_ok = np.asarray(keep_tgt, dtype=np.uint64)
        m_split_ok = np.asarray(keep_sp, dtype=np.int8)

    if len(prec_pos_m) == 0:
        return parent_by_ms2
    bad_lv = file_state.ms_levels[prec_pos_m] != 1
    if np.any(bad_lv):
        bi = int(np.flatnonzero(bad_lv)[0])
        bp = int(prec_pos_m[bi])
        raise ValueError(
            f"Precursor link {int(m_src_ok[bi])} -> {int(m_tgt_ok[bi])} "
            f"targets non-MS1 spectrum "
            f"(ms_level={int(file_state.ms_levels[bp])})"
        )
    parent_by_ms2[m_idx_ok] = prec_pos_m
    np.bitwise_or.at(
        split_mask, prec_pos_m, np.uint8(1) << m_split_ok.astype(np.uint8)
    )
    return parent_by_ms2


def _mark_flanking_ms1_for_file(
    file_state: _FileScanSummary,
    ms2_splits: np.ndarray,
    split_mask: np.ndarray,
    *,
    ms1_config: MS1SelectionConfig,
    use_fallback: bool,
) -> bool:
    """Mark parent/flanking MS1 scans; return drop-precursor flag."""
    if use_fallback:
        _mark_parent_ms1_for_file(file_state, ms2_splits, split_mask)
        ms1_pos = np.flatnonzero(file_state.ms_levels == 1).astype(np.int64)
        ms2_pos = file_state.ms2_positions
        if len(ms1_pos) == 0 or len(ms2_pos) == 0:
            return False
        sf_codes = file_state.source_file_codes
        ms1_ord, ms1_uniq, ms1_starts, ms1_ends = _group_sorted_runs(
            sf_codes[ms1_pos]
        )
        ms1_pos_s = ms1_pos[ms1_ord]
        ms2_ord, ms2_uniq, ms2_starts, ms2_ends = _group_sorted_runs(
            sf_codes[ms2_pos]
        )
        ms2_splits_s = ms2_splits[ms2_ord]
        m_idx = np.searchsorted(ms1_uniq, ms2_uniq)
        for g in range(len(ms2_uniq)):
            mi = int(m_idx[g])
            if mi >= len(ms1_uniq) or ms1_uniq[mi] != ms2_uniq[g]:
                continue
            ms1_arr = ms1_pos_s[int(ms1_starts[mi]) : int(ms1_ends[mi])]
            sp_slice = ms2_splits_s[int(ms2_starts[g]) : int(ms2_ends[g])]
            or_mask = 0
            for s_val in (0, 1, 2):
                if bool(np.any(sp_slice == s_val)):
                    or_mask |= 1 << s_val
            split_mask[ms1_arr] |= np.uint8(or_mask)
        return False

    if not ms1_config.enabled:
        return True

    before_enabled = ms1_config.before_enabled
    after_enabled = ms1_config.after_enabled
    parent_by_ms2 = (
        _mark_parent_ms1_for_file(file_state, ms2_splits, split_mask)
        if before_enabled
        else None
    )

    ms1_pos = np.flatnonzero(file_state.ms_levels == 1).astype(np.int64)
    ms2_pos = file_state.ms2_positions
    if len(ms1_pos) == 0 or len(ms2_pos) == 0:
        return not before_enabled

    sf_codes = file_state.source_file_codes
    ms1_ord, ms1_uniq, ms1_starts, ms1_ends = _group_sorted_runs(
        sf_codes[ms1_pos]
    )
    ms1_pos_s = ms1_pos[ms1_ord]

    ms2_ord, ms2_uniq, ms2_starts, ms2_ends = _group_sorted_runs(
        sf_codes[ms2_pos]
    )
    ms2_pos_s = ms2_pos[ms2_ord]
    ms2_splits_s = ms2_splits[ms2_ord]
    parent_pos_s = (
        parent_by_ms2[ms2_ord] if parent_by_ms2 is not None else None
    )

    m_idx = np.searchsorted(ms1_uniq, ms2_uniq)
    max_before = ms1_config.effective_flanking_before
    max_after = ms1_config.effective_flanking_after
    rt_before_sec = ms1_config.effective_rt_before_sec
    rt_after_sec = ms1_config.effective_rt_after_sec
    rt_before_min = (
        (rt_before_sec / 60.0) + 1e-12 if rt_before_sec is not None else None
    )
    rt_after_min = (
        (rt_after_sec / 60.0) + 1e-12 if rt_after_sec is not None else None
    )
    times = file_state.times

    for g in range(len(ms2_uniq)):
        mi = int(m_idx[g])
        if mi >= len(ms1_uniq) or ms1_uniq[mi] != ms2_uniq[g]:
            continue
        ms1_arr = ms1_pos_s[int(ms1_starts[mi]) : int(ms1_ends[mi])]
        m2_lo = int(ms2_starts[g])
        m2_hi = int(ms2_ends[g])
        m2_slice = ms2_pos_s[m2_lo:m2_hi]
        sp_slice = ms2_splits_s[m2_lo:m2_hi]
        par_slice = (
            parent_pos_s[m2_lo:m2_hi] if parent_pos_s is not None else None
        )

        ms2_ins = np.searchsorted(ms1_arr, m2_slice)
        for i in range(len(m2_slice)):
            ms2_p = int(m2_slice[i])
            ms2_rt = float(times[ms2_p])
            bit = np.uint8(1 << int(sp_slice[i]))
            ins = int(ms2_ins[i])

            if before_enabled:
                parent_p = int(par_slice[i]) if par_slice is not None else -1
                if parent_p < 0 and ins > 0:
                    parent_p = int(ms1_arr[ins - 1])
                    split_mask[parent_p] |= bit
                taken = 1 if parent_p >= 0 else 0
                if (max_before is None or taken < max_before) and (
                    rt_before_min is None or math.isfinite(ms2_rt)
                ):
                    for k in range(ins - 1, -1, -1):
                        if max_before is not None and taken >= max_before:
                            break
                        cand_p = int(ms1_arr[k])
                        if cand_p == parent_p:
                            continue
                        if rt_before_min is not None:
                            cand_rt = float(times[cand_p])
                            if not math.isfinite(cand_rt):
                                continue
                            if abs(ms2_rt - cand_rt) > rt_before_min:
                                if cand_rt < ms2_rt:
                                    break
                                continue
                        split_mask[cand_p] |= bit
                        taken += 1

            if after_enabled and (
                rt_after_min is None or math.isfinite(ms2_rt)
            ):
                taken = 0
                for k in range(ins, len(ms1_arr)):
                    if max_after is not None and taken >= max_after:
                        break
                    cand_p = int(ms1_arr[k])
                    if rt_after_min is not None:
                        cand_rt = float(times[cand_p])
                        if not math.isfinite(cand_rt):
                            continue
                        if abs(cand_rt - ms2_rt) > rt_after_min:
                            if cand_rt > ms2_rt:
                                break
                            continue
                    split_mask[cand_p] |= bit
                    taken += 1

    return not before_enabled


def _atomic_write_text(path: str | Path, content: str) -> None:
    """Write UTF-8 text atomically via a sibling temporary file."""
    dst = Path(path)
    dst.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=dst.parent, prefix=f".{dst.name}.")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(content)
        Path(tmp_name).replace(dst)
    except BaseException:
        Path(tmp_name).unlink(missing_ok=True)
        raise


def _validate_split_io_args(
    input_paths: Sequence[str | Path],
    output_prefix: str,
) -> tuple[list[Path], str]:
    """Validate output prefix and deterministically sort input paths."""
    prefix = output_prefix.strip()
    if not prefix:
        raise ValueError("output_prefix must not be empty")
    sorted_paths = sorted(
        (Path(p) for p in input_paths), key=lambda p: (p.name, str(p))
    )
    if not sorted_paths:
        raise ValueError("input_paths must not be empty")
    return sorted_paths, prefix


class _Ms2ScanIndex:
    """Incremental Pass-1 canonical peptide and raw annotation index."""

    def __init__(self) -> None:
        self.canon_cache: dict[str, str] = {}
        self.canon_to_tmp_id: dict[str, int] = {}
        self.canon_peps: list[str] = []
        self.canon_counts: list[int] = []
        self.raw_to_id: dict[str, int] = {}
        self.total_ms2_psms = 0
        self.annotated_ms2_psms = 0
        self.unannotated_ms2_psms = 0

    def index_file(
        self,
        annotations: Sequence[str | None],
        charges: Sequence[int | None],
        positions: Sequence[int] | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Encode one file's MS2 annotations and charges into arrays."""
        n_ms2 = len(annotations) if positions is None else len(positions)
        self.total_ms2_psms += n_ms2

        ms2_raw_ids = np.full(n_ms2, -1, dtype=np.int32)
        ms2_canon_ids = np.full(n_ms2, -1, dtype=np.int32)
        ms2_charges = np.full(n_ms2, _CHARGE_NONE, dtype=np.int32)

        row_iter = range(n_ms2) if positions is None else positions
        for idx_i, row_pos in enumerate(row_iter):
            chg = charges[row_pos]
            if chg is not None:
                ms2_charges[idx_i] = int(chg)
            ann = annotations[row_pos]
            raw = ann.strip() if ann is not None else ""
            if not raw:
                self.unannotated_ms2_psms += 1
                continue
            raw_id = self.raw_to_id.get(raw)
            if raw_id is None:
                raw_id = len(self.raw_to_id)
                self.raw_to_id[raw] = raw_id
            ms2_raw_ids[idx_i] = raw_id
            canon = self.canon_cache.get(raw)
            if canon is None:
                canon = canonicalize_peptide_sequence(raw)
                self.canon_cache[raw] = canon
            tmp_id = self.canon_to_tmp_id.get(canon)
            if tmp_id is None:
                tmp_id = len(self.canon_peps)
                self.canon_to_tmp_id[canon] = tmp_id
                self.canon_peps.append(canon)
                self.canon_counts.append(1)
            else:
                self.canon_counts[tmp_id] += 1
            ms2_canon_ids[idx_i] = tmp_id
            self.annotated_ms2_psms += 1

        return ms2_raw_ids, ms2_canon_ids, ms2_charges


@dataclass(frozen=True)
class _PlannedFileSplits:
    """Format-agnostic cluster plan and per-file MS2 split arrays."""

    targets: SplitTargets
    graph: SimilarityGraph
    assignment: SplitAssignment
    canonical_lengths: np.ndarray
    psm_weights: np.ndarray
    num_unique_raw: int
    ms2_splits_by_file: list[np.ndarray]
    raw_by_split: dict[str, int]
    charge_by_split: dict[str, dict[int | str, int]]


def _plan_file_splits(
    scan_index: _Ms2ScanIndex,
    file_ms2_arrays: Sequence[tuple[np.ndarray, np.ndarray, np.ndarray]],
    cfg: SplitConfig,
) -> _PlannedFileSplits:
    """Cluster indexed peptides and assign per-file MS2 splits."""
    num_unique_raw = len(scan_index.raw_to_id)
    scan_index.raw_to_id.clear()
    scan_index.canon_cache.clear()
    scan_index.canon_to_tmp_id.clear()

    if scan_index.total_ms2_psms == 0 or scan_index.annotated_ms2_psms == 0:
        raise ValueError(
            "Input file(s) contain zero annotated MS2 spectra; "
            "cannot split dataset"
        )

    canon_peps = scan_index.canon_peps
    canon_counts = scan_index.canon_counts
    sort_order = sorted(range(len(canon_peps)), key=canon_peps.__getitem__)
    sorted_peps = [canon_peps[i] for i in sort_order]
    psm_weights = np.asarray(
        [canon_counts[i] for i in sort_order], dtype=np.int64
    )
    canonical_lengths = np.asarray(
        [len(seq) for seq in sorted_peps], dtype=np.int32
    )
    tmp_to_sorted = np.empty(len(sort_order), dtype=np.int32)
    for sorted_idx, tmp_idx in enumerate(sort_order):
        tmp_to_sorted[tmp_idx] = sorted_idx
    canon_peps.clear()
    canon_counts.clear()
    del sort_order

    targets = resolve_split_targets(cfg, len(sorted_peps))
    graph = build_similarity_graph(
        sorted_peps,
        max_edit_distance=cfg.max_edit_distance,
        link_substrings=cfg.link_substrings,
        min_substring_length=cfg.min_substring_length,
    )
    del sorted_peps
    cluster_res = cluster_peptides(
        graph,
        psm_weights,
        targets,
        max_cluster_fraction=cfg.max_cluster_fraction,
        seed=cfg.seed,
    )
    assignment = assign_clusters_to_splits(
        cluster_res,
        targets,
        num_unannotated=scan_index.unannotated_ms2_psms,
        seed=cfg.seed,
    )

    pep_split_by_tmp = assignment.peptide_splits[tmp_to_sorted]
    del tmp_to_sorted
    raw_split_mask = np.zeros(num_unique_raw, dtype=np.uint8)
    charge_hists: list[dict[int | str, int]] = [{}, {}, {}]
    ms2_splits_by_file: list[np.ndarray] = []
    unann_cursor = 0

    for ms2_raw_ids, ms2_canon_ids, ms2_charges in file_ms2_arrays:
        n_ms2 = len(ms2_canon_ids)
        ms2_splits = np.empty(n_ms2, dtype=np.int8)
        ann_mask = ms2_canon_ids >= 0
        if np.any(ann_mask):
            ann_splits = pep_split_by_tmp[ms2_canon_ids[ann_mask]]
            ms2_splits[ann_mask] = ann_splits
            raw_split_mask[ms2_raw_ids[ann_mask]] |= np.uint8(
                1
            ) << ann_splits.astype(np.uint8)
        if not bool(np.all(ann_mask)):
            unann_mask = ~ann_mask
            n_unann_f = int(np.count_nonzero(unann_mask))
            ms2_splits[unann_mask] = assignment.unannotated_splits[
                unann_cursor : unann_cursor + n_unann_f
            ]
            unann_cursor += n_unann_f

        if n_ms2 > 0:
            for s_idx in range(3):
                sel = ms2_splits == s_idx
                if not np.any(sel):
                    continue
                chgs = ms2_charges[sel]
                unk_n = int(np.count_nonzero(chgs == _CHARGE_NONE))
                if unk_n:
                    charge_hists[s_idx]["unknown"] = (
                        charge_hists[s_idx].get("unknown", 0) + unk_n
                    )
                known = chgs[chgs != _CHARGE_NONE]
                if len(known) > 0:
                    uniq_c, cnt_c = np.unique(known, return_counts=True)
                    for c_val, cnt in zip(
                        uniq_c.tolist(), cnt_c.tolist(), strict=True
                    ):
                        charge_hists[s_idx][c_val] = (
                            charge_hists[s_idx].get(c_val, 0) + cnt
                        )
        ms2_splits_by_file.append(ms2_splits)

    raw_by_split = {
        SPLIT_NAMES[sid]: int(
            np.count_nonzero((raw_split_mask & np.uint8(1 << sid)) != 0)
        )
        for sid in range(3)
    }
    charge_by_split = {SPLIT_NAMES[sid]: charge_hists[sid] for sid in range(3)}
    return _PlannedFileSplits(
        targets=targets,
        graph=graph,
        assignment=assignment,
        canonical_lengths=canonical_lengths,
        psm_weights=psm_weights,
        num_unique_raw=num_unique_raw,
        ms2_splits_by_file=ms2_splits_by_file,
        raw_by_split=raw_by_split,
        charge_by_split=charge_by_split,
    )


def _finalize_split_report(
    *,
    config: SplitConfig,
    plan: _PlannedFileSplits,
    input_ms1_spectra: int,
    output_files: Mapping[str, str | None],
    ms1_by_split: Mapping[str, int],
    sf_by_split: Mapping[str, int],
    warnings: Sequence[str],
    report_path: str | Path | None,
    stats_path: str | Path | None,
) -> SplitReport:
    """Build ``SplitReport`` and write optional text/JSON reports."""
    report = compute_split_report(
        config=config,
        graph=plan.graph,
        assignment=plan.assignment,
        canonical_lengths=plan.canonical_lengths,
        psm_weights=plan.psm_weights,
        unique_raw_annotations=plan.num_unique_raw,
        input_ms1_spectra=input_ms1_spectra,
        output_files=output_files,
        unique_raw_annotations_by_split=plan.raw_by_split,
        ms1_spectra_by_split=ms1_by_split,
        source_files_by_split=sf_by_split,
        charge_histograms_by_split=plan.charge_by_split,
        warnings=warnings,
    )
    if report_path is not None:
        _atomic_write_text(report_path, format_split_report(report))
    if stats_path is not None:
        _atomic_write_text(
            stats_path, json.dumps(report.to_dict(), indent=2) + "\n"
        )
    return report


def split_mzpeak_files(
    input_paths: Sequence[str | Path],
    output_dir: str | Path,
    output_prefix: str,
    *,
    config: SplitConfig | None = None,
    task_id: str = "unknown",
    ms1_flanking_scans: MS1FlankingInput | None = None,
    ms1_rt_window_sec: MS1RtWindowInput = None,
    compression: str = "zstd",
    compression_level: int = 3,
    report_path: str | Path | None = None,
    stats_path: str | Path | None = None,
    temp_dir: str | Path | None = None,
) -> SplitReport:
    """Split one or more ``.mzpeak`` archives into disjoint sets.

    Inputs are sorted deterministically by ``(path.name, str(path))``.
    Pass 1 scans lightweight metadata and precursor links, canonicalizes
    and clusters MS2 peptides, and builds per-file inclusion bitmasks
    preserving parent and flanking MS1 scans. Pass 2 streams all Parquet
    tables into ``<output_dir>/<output_prefix>_{train,val,test}.mzpeak``
    for active splits only (omitting ``0``-target splits).

    Parameters
    ----------
    input_paths : sequence of str or Path
        Input ``.mzpeak`` archive paths (at least one).
    output_dir : str or Path
        Destination directory for split ``.mzpeak`` archives.
    output_prefix : str
        Filename prefix for emitted split archives.
    config : SplitConfig or None, default=None
        Split configuration; defaults to ``SplitConfig()`` (80/10/10).
    task_id : str, default='unknown'
        MassIVE-KB task identifier recorded in archive provenance.
    ms1_flanking_scans : int, tuple, str, or None, default=None
        Explicit flanking MS1 scan override (``N`` or
        ``"before,after"``; ``0`` / ``"0,0"`` strips all MS1s;
        ``"1,0"`` keeps parent MS1 only; ``None`` auto-reads from
        input ``mzpeak_index.json``).
    ms1_rt_window_sec : float, int, tuple, str, or None, default=None
        Explicit flanking MS1 RT window override in seconds (``W`` or
        ``"before,after"``; ``None`` auto-reads from input
        ``mzpeak_index.json``).
    compression : str, default='zstd'
        Inner Parquet compression codec.
    compression_level : int, default=3
        Inner Parquet compression level.
    report_path : str or Path or None, default=None
        Optional destination path for ``split_report.txt``.
    stats_path : str or Path or None, default=None
        Optional destination path for ``split_stats.json``.
    temp_dir : str or Path or None, default=None
        Optional staging directory for temporary Parquet files.

    Returns
    -------
    SplitReport
        Full diagnostics and residual leakage audit report.

    Raises
    ------
    ValueError
        If ``input_paths`` is empty, ``output_prefix`` is blank, MS1
        window overrides are invalid, or zero annotated MS2 spectra are
        present across all inputs.
    """
    from massivekb_extractor.mzpeak_io import (
        partition_mzpeak_files,
        scan_mzpeak_metadata,
    )

    cfg = config if config is not None else SplitConfig()
    override_ms1_cfg = _validate_ms1_window_args(
        ms1_flanking_scans, ms1_rt_window_sec
    )
    sorted_paths, prefix = _validate_split_io_args(input_paths, output_prefix)

    scan_index = _Ms2ScanIndex()
    file_states: list[_FileScanSummary] = []
    input_ms1_spectra = 0

    for path in sorted_paths:
        scan = scan_mzpeak_metadata(path)
        input_ms1_spectra += int(np.count_nonzero(scan.ms_levels == 1))
        ms2_pos = np.flatnonzero(scan.ms_levels >= 2).astype(np.int32)
        ms2_raw_ids, ms2_canon_ids, ms2_charges = scan_index.index_file(
            scan.annotations, scan.psm_charges, ms2_pos.tolist()
        )
        keep_indices = (
            scan.indices
            if scan.has_ms1 and scan.precursor_pos is None
            else None
        )
        keep_levels = (
            scan.ms_levels if scan.has_ms1 else np.empty(0, dtype=np.uint8)
        )
        file_states.append(
            _FileScanSummary(
                num_spectra=scan.num_spectra,
                has_ms1=scan.has_ms1,
                ms1_flanking_scans=scan.ms1_flanking_scans,
                ms1_rt_window_sec=scan.ms1_rt_window_sec,
                indices=keep_indices,
                ms_levels=keep_levels,
                source_file_codes=scan.source_file_codes,
                times=scan.times,
                precursor_pos=scan.precursor_pos,
                precursor_src_indices=scan.precursor_src_indices,
                precursor_target_indices=scan.precursor_target_indices,
                ms2_positions=ms2_pos,
                ms2_raw_ids=ms2_raw_ids,
                ms2_canon_ids=ms2_canon_ids,
                ms2_charges=ms2_charges,
            )
        )
        del scan

    plan = _plan_file_splits(
        scan_index,
        [
            (fs.ms2_raw_ids, fs.ms2_canon_ids, fs.ms2_charges)
            for fs in file_states
        ],
        cfg,
    )

    split_masks: list[np.ndarray] = []
    allow_dropped_by_file: list[bool] = []
    window_records: list[MS1SelectionConfig] = []
    any_fallback = False

    for fs, ms2_splits in zip(
        file_states, plan.ms2_splits_by_file, strict=True
    ):
        mask = np.zeros(fs.num_spectra, dtype=np.uint8)
        if len(fs.ms2_positions) > 0:
            mask[fs.ms2_positions] |= np.uint8(1) << ms2_splits.astype(
                np.uint8
            )
        allow_drop = False
        if fs.has_ms1:
            eff_cfg, use_fb = _resolve_file_ms1_window(fs, override_ms1_cfg)
            if use_fb:
                any_fallback = True
            else:
                window_records.append(eff_cfg)
            allow_drop = _mark_flanking_ms1_for_file(
                fs,
                ms2_splits,
                mask,
                ms1_config=eff_cfg,
                use_fallback=use_fb,
            )
        split_masks.append(mask)
        allow_dropped_by_file.append(allow_drop)

    del file_states

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    active_splits = plan.targets.active_splits
    output_paths = {
        sid: out_dir / f"{prefix}_{SPLIT_NAMES[sid]}.mzpeak"
        for sid in active_splits
    }
    split_names = {sid: SPLIT_NAMES[sid] for sid in active_splits}

    provenance_params: list[dict[str, Any]] = [
        {"name": "split_mode", "accession": None, "value": cfg.mode},
        {"name": "split_seed", "accession": None, "value": cfg.seed},
        {
            "name": "split_max_edit_distance",
            "accession": None,
            "value": cfg.max_edit_distance,
        },
        {
            "name": "split_link_substrings",
            "accession": None,
            "value": cfg.link_substrings,
        },
        {
            "name": "split_min_substring_length",
            "accession": None,
            "value": cfg.min_substring_length,
        },
        {
            "name": "split_max_cluster_fraction",
            "accession": None,
            "value": cfg.max_cluster_fraction,
        },
    ]
    rec_cfg: MS1SelectionConfig | None = None
    if override_ms1_cfg is not None:
        rec_cfg = override_ms1_cfg
    elif not any_fallback and len(set(window_records)) == 1:
        rec_cfg = window_records[0]
    if rec_cfg is not None:
        provenance_params.append(
            {
                "name": "ms1_flanking_scans",
                "accession": None,
                "value": format_ms1_flanking_scans_provenance(
                    rec_cfg.flanking_pair
                ),
            }
        )
        if rec_cfg.rt_window_pair is not None:
            provenance_params.append(
                {
                    "name": "ms1_rt_window_sec",
                    "accession": None,
                    "value": format_ms1_rt_window_provenance(
                        rec_cfg.rt_window_pair
                    ),
                }
            )

    write_stats = partition_mzpeak_files(
        sorted_paths,
        split_masks,
        output_paths,
        split_names=split_names,
        task_id=task_id,
        run_id_prefix=prefix,
        provenance_params=provenance_params,
        allow_dropped_precursor=allow_dropped_by_file,
        compression=compression,
        compression_level=compression_level,
        temp_dir=temp_dir,
    )

    warnings = [
        f"Split '{SPLIT_NAMES[sid]}' had non-zero target "
        f"({plan.targets.as_tuple[sid]} peptides) but received 0 spectra; "
        "wrote an empty .mzpeak archive."
        for sid in active_splits
        if write_stats[sid].ms2_count == 0
    ]
    output_files = {
        SPLIT_NAMES[sid]: (
            str(output_paths[sid]) if sid in output_paths else None
        )
        for sid in range(3)
    }
    ms1_by_split = {
        SPLIT_NAMES[sid]: (
            write_stats[sid].ms1_count if sid in write_stats else 0
        )
        for sid in range(3)
    }
    sf_by_split = {
        SPLIT_NAMES[sid]: (
            write_stats[sid].source_files_count if sid in write_stats else 0
        )
        for sid in range(3)
    }
    return _finalize_split_report(
        config=cfg,
        plan=plan,
        input_ms1_spectra=input_ms1_spectra,
        output_files=output_files,
        ms1_by_split=ms1_by_split,
        sf_by_split=sf_by_split,
        warnings=warnings,
        report_path=report_path,
        stats_path=stats_path,
    )


def split_mgf_files(
    input_paths: Sequence[str | Path],
    output_dir: str | Path,
    output_prefix: str,
    *,
    config: SplitConfig | None = None,
    report_path: str | Path | None = None,
    stats_path: str | Path | None = None,
) -> SplitReport:
    """Split one or more ``.mgf`` files into sequence-disjoint sets.

    Inputs are sorted deterministically by ``(path.name, str(path))``.
    Pass 1 scans ``SEQ=`` and ``CHARGE=`` headers without parsing peaks;
    Pass 2 copies raw ``BEGIN IONS``..``END IONS`` blocks verbatim into
    ``<output_dir>/<output_prefix>_{train,val,test}.mgf`` for active
    splits only (omitting ``0``-target splits).

    Parameters
    ----------
    input_paths : sequence of str or Path
        Input ``.mgf`` file paths (at least one).
    output_dir : str or Path
        Destination directory for split ``.mgf`` files.
    output_prefix : str
        Filename prefix for emitted split files.
    config : SplitConfig or None, default=None
        Split configuration; defaults to ``SplitConfig()`` (80/10/10).
    report_path : str or Path or None, default=None
        Optional destination path for ``split_report.txt``.
    stats_path : str or Path or None, default=None
        Optional destination path for ``split_stats.json``.

    Returns
    -------
    SplitReport
        Full diagnostics and residual leakage audit report.

    Raises
    ------
    ValueError
        If ``input_paths`` is empty, ``output_prefix`` is blank, MGF
        framing is malformed, or zero annotated MS2 spectra are present.
    """
    from massivekb_extractor.mgf_io import (
        partition_mgf_files,
        scan_mgf_metadata,
    )

    cfg = config if config is not None else SplitConfig()
    sorted_paths, prefix = _validate_split_io_args(input_paths, output_prefix)

    scan_index = _Ms2ScanIndex()
    file_ms2_arrays: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
    for path in sorted_paths:
        scan = scan_mgf_metadata(path)
        file_ms2_arrays.append(
            scan_index.index_file(scan.annotations, scan.charges)
        )

    plan = _plan_file_splits(scan_index, file_ms2_arrays, cfg)
    del file_ms2_arrays

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    active_splits = plan.targets.active_splits
    output_paths = {
        sid: out_dir / f"{prefix}_{SPLIT_NAMES[sid]}.mgf"
        for sid in active_splits
    }
    written_counts = partition_mgf_files(
        sorted_paths, plan.ms2_splits_by_file, output_paths
    )

    warnings = [
        f"Split '{SPLIT_NAMES[sid]}' had non-zero target "
        f"({plan.targets.as_tuple[sid]} peptides) but received 0 spectra; "
        "wrote an empty .mgf file."
        for sid in active_splits
        if written_counts[sid] == 0
    ]
    output_files = {
        SPLIT_NAMES[sid]: (
            str(output_paths[sid]) if sid in output_paths else None
        )
        for sid in range(3)
    }
    zeros = dict.fromkeys(SPLIT_NAMES, 0)
    return _finalize_split_report(
        config=cfg,
        plan=plan,
        input_ms1_spectra=0,
        output_files=output_files,
        ms1_by_split=zeros,
        sf_by_split=zeros,
        warnings=warnings,
        report_path=report_path,
        stats_path=stats_path,
    )
