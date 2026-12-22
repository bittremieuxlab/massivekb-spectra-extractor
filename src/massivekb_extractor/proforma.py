"""Normalize MassIVE-KB peptide strings to HUPO-PSI ProForma 2.0."""

from __future__ import annotations

import math
import re
from collections.abc import Mapping
from types import MappingProxyType

UNIMOD_MASS_TOLERANCE: float = 0.0015

UNIMOD_MODIFICATIONS: Mapping[str, tuple[tuple[float, str], ...]] = (
    MappingProxyType(
        {
            "N-term": (
                (42.010565, "Acetyl"),
                (43.005814, "Carbamyl"),
                (-17.026549, "Ammonia-loss"),
                (-18.010565, "Dehydrated"),
                (27.994915, "Formyl"),
                (229.162932, "TMT6plex"),
                (304.207146, "TMTpro"),
                (144.102063, "iTRAQ4plex"),
                (304.205360, "iTRAQ8plex"),
                (28.031300, "Dimethyl"),
                (32.056407, "Dimethyl:2H(4)"),
                (36.075670, "Dimethyl:2H(6)13C(2)"),
                (57.021464, "Carbamidomethyl"),
                (56.026215, "Propionyl"),
            ),
            "C": (
                (57.021464, "Carbamidomethyl"),
                (58.005479, "Carboxymethyl"),
                (39.994915, "Pyro-carbamidomethyl"),
                (-17.026549, "Ammonia-loss"),
                (45.987721, "Methylthio"),
                (71.037114, "Propionamide"),
                (125.047679, "Nethylmaleimide"),
                (15.994915, "Oxidation"),
                (31.989829, "Dioxidation"),
                (47.984744, "Trioxidation"),
            ),
            "M": (
                (15.994915, "Oxidation"),
                (31.989829, "Dioxidation"),
            ),
            "N": ((0.984016, "Deamidated"),),
            "Q": (
                (0.984016, "Deamidated"),
                (-17.026549, "Gln->pyro-Glu"),
            ),
            "E": ((-18.010565, "Glu->pyro-Glu"),),
            "S": (
                (79.966331, "Phospho"),
                (-18.010565, "Dehydrated"),
            ),
            "T": (
                (79.966331, "Phospho"),
                (-18.010565, "Dehydrated"),
            ),
            "Y": (
                (79.966331, "Phospho"),
                (44.985078, "Nitro"),
                (15.994915, "Oxidation"),
            ),
            "K": (
                (42.010565, "Acetyl"),
                (43.005814, "Carbamyl"),
                (114.042927, "GG"),
                (14.015650, "Methyl"),
                (28.031300, "Dimethyl"),
                (42.046950, "Trimethyl"),
                (27.994915, "Formyl"),
                (100.016044, "Succinyl"),
                (56.026215, "Propionyl"),
                (68.026215, "Crotonyl"),
                (86.000394, "Malonyl"),
                (229.162932, "TMT6plex"),
                (304.207146, "TMTpro"),
                (144.102063, "iTRAQ4plex"),
                (304.205360, "iTRAQ8plex"),
                (226.077598, "Biotin"),
                (8.014199, "Label:13C(6)15N(2)"),
                (6.020129, "Label:13C(6)"),
                (4.025107, "Label:2H(4)"),
            ),
            "R": (
                (14.015650, "Methyl"),
                (28.031300, "Dimethyl"),
                (0.984016, "Deamidated"),
                (10.008269, "Label:13C(6)15N(4)"),
                (6.020129, "Label:13C(6)"),
            ),
            "P": ((15.994915, "Oxidation"),),
            "W": (
                (15.994915, "Oxidation"),
                (31.989829, "Dioxidation"),
            ),
            "H": ((15.994915, "Oxidation"),),
            "D": ((15.994915, "Oxidation"),),
            "F": ((15.994915, "Oxidation"),),
        }
    )
)

_MOD_TOKEN_RE = re.compile(r"\[([^\]]+)\]|\(([^)]+)\)|([+-]\d+(?:\.\d+)?)")
_NUMERIC_DELTA_RE = re.compile(r"^[+-]?\d+(?:\.\d+)?$")


def resolve_unimod_name(
    site: str,
    mass_delta: float,
    tolerance: float = UNIMOD_MASS_TOLERANCE,
) -> str | None:
    """Resolve a site-specific mass shift to an official UNIMOD name.

    Parameters
    ----------
    site : str
        Modification site: ``"N-term"`` or a single-letter amino acid.
    mass_delta : float
        Monoisotopic mass shift in Daltons.
    tolerance : float, default=UNIMOD_MASS_TOLERANCE
        Maximum absolute mass difference (Da) for a match.

    Returns
    -------
    str or None
        Official UNIMOD name when a unique entry on ``site`` falls
        within ``tolerance``, otherwise ``None``.
    """
    if tolerance < 0 or not math.isfinite(mass_delta):
        return None
    key = "N-term" if site == "N-term" else site.upper()
    candidates = UNIMOD_MODIFICATIONS.get(key)
    if not candidates:
        return None
    matched_name: str | None = None
    for ref_mass, name in candidates:
        if abs(mass_delta - ref_mass) <= tolerance:
            if matched_name is not None:
                return None
            matched_name = name
    return matched_name


def _format_mod_tag(site: str, raw_inner: str, *, allow_unimod: bool) -> str:
    """Normalize one modification payload into a ProForma tag."""
    inner = raw_inner.strip()
    if _NUMERIC_DELTA_RE.fullmatch(inner):
        if allow_unimod:
            name = resolve_unimod_name(site, float(inner))
            if name is not None:
                return f"[{name}]"
        signed = inner if inner[0] in "+-" else f"+{inner}"
        return f"[{signed}]"
    return f"[{raw_inner}]"


def _match_payload(match: re.Match[str]) -> str:
    """Extract the non-empty capture group from ``_MOD_TOKEN_RE``."""
    return match.group(1) or match.group(2) or match.group(3) or ""


def to_proforma(sequence: str) -> str:
    """Convert a MassIVE-KB peptide annotation to HUPO-PSI ProForma 2.0.

    Parameters
    ----------
    sequence : str
        Raw peptide annotation (unmodified, MassIVE-KB signed deltas,
        parenthesized/bracketed deltas, or already valid ProForma 2.0).

    Returns
    -------
    str
        Normalized ProForma 2.0 string without precursor charge.
    """
    seq = sequence.strip()
    if not seq or (seq.isascii() and seq.isalpha() and seq.isupper()):
        return seq

    n = len(seq)
    pos = 0
    nterm_tags: list[str] = []
    while pos < n:
        match = _MOD_TOKEN_RE.match(seq, pos)
        if match is None:
            break
        nterm_tags.append(
            _format_mod_tag("N-term", _match_payload(match), allow_unimod=True)
        )
        pos = match.end()

    if nterm_tags and pos < n and seq[pos] == "-":
        pos += 1

    body_parts: list[str] = []
    while pos < n:
        ch = seq[pos]
        if "A" <= ch <= "Z" or "a" <= ch <= "z":
            aa = ch.upper()
            body_parts.append(aa)
            pos += 1
            while pos < n:
                match = _MOD_TOKEN_RE.match(seq, pos)
                if match is None:
                    break
                body_parts.append(
                    _format_mod_tag(
                        aa, _match_payload(match), allow_unimod=True
                    )
                )
                pos = match.end()
        elif ch == "-" and pos + 1 < n:
            cpos = pos + 1
            cterm_tags: list[str] = []
            while cpos < n:
                match = _MOD_TOKEN_RE.match(seq, cpos)
                if match is None:
                    break
                cterm_tags.append(
                    _format_mod_tag(
                        "C-term", _match_payload(match), allow_unimod=False
                    )
                )
                cpos = match.end()
            if cterm_tags and cpos == n:
                body_parts.append("-" + "".join(cterm_tags))
                pos = cpos
                break
            body_parts.append(ch)
            pos += 1
        else:
            body_parts.append(ch)
            pos += 1

    if nterm_tags:
        prefix = "".join(nterm_tags)
        return f"{prefix}-{''.join(body_parts)}" if body_parts else prefix
    return "".join(body_parts)


def parse_charge_value(value: object) -> int | None:
    """Parse a precursor charge cell into an integer while keeping sign.

    Parameters
    ----------
    value : object
        Raw charge value (e.g., ``"2"``, ``"2+"``, ``"3.0"``, ``"-2"``,
        ``"2-"``).

    Returns
    -------
    int or None
        Parsed integer charge, or ``None`` for empty, non-numeric,
        non-integer, or non-finite values.
    """
    if value is None or isinstance(value, bool):
        return None
    text = str(value).strip()
    if not text:
        return None
    if text.endswith(("+", "-")):
        if text.startswith(("+", "-")):
            return None
        sign = "-" if text[-1] == "-" else ""
        text = sign + text[:-1]
    if not text:
        return None
    try:
        num = float(text)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(num) or not num.is_integer():
        return None
    try:
        return int(num)
    except (OverflowError, ValueError):
        return None
