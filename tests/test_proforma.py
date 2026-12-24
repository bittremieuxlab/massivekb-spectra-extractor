"""Tests for MassIVE-KB ProForma 2.0 conversion and charge parsing."""

from __future__ import annotations

import math

import pytest
from pyteomics import proforma as pyteo_proforma

from massivekb_extractor.proforma import (
    UNIMOD_MASS_TOLERANCE,
    UNIMOD_MODIFICATIONS,
    parse_charge_value,
    resolve_unimod_name,
    to_proforma,
)


def test_unimod_table_matches_pyteomics_resolver() -> None:
    """Every curated UNIMOD entry resolves with matching mass."""
    resolver = pyteo_proforma.UnimodModification.resolver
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
        ("   ", ""),
        ("PEPTIDE", "PEPTIDE"),
        ("  PEPTIDE  ", "PEPTIDE"),
        ("peptide", "PEPTIDE"),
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
        (
            "N+0.984Q+0.984S+79.966T+79.966Y+79.966",
            "N[Deamidated]Q[Deamidated]S[Phospho]T[Phospho]Y[Phospho]",
        ),
        ("K+304.207PEPTIDE", "K[TMTpro]PEPTIDE"),
        ("K+304.205PEPTIDE", "K[iTRAQ8plex]PEPTIDE"),
        ("K+304.206PEPTIDE", "K[+304.206]PEPTIDE"),
        ("M(15.995)K(+42.011)", "M[Oxidation]K[Acetyl]"),
        ("M[+15.995]K[+42.047]", "M[Oxidation]K[Trimethyl]"),
        ("[+42.011]-PEPTIDE", "[Acetyl]-PEPTIDE"),
        ("(+42.011)PEPTIDE", "[Acetyl]-PEPTIDE"),
        ("M+15.995+15.995K", "M[Oxidation][Oxidation]K"),
        ("+99.123PEPTIDEX+123.456K", "[+99.123]-PEPTIDEX[+123.456]K"),
        ("M[Oxidation]C[UNIMOD:4]K", "M[Oxidation]C[UNIMOD:4]K"),
        ("[Acetyl]-PEPTIDE-[Amidated]", "[Acetyl]-PEPTIDE-[Amidated]"),
        ("PEPTIDE-[+14.016]", "PEPTIDE-[+14.016]"),
        ("PEPTIDE-(14.016)", "PEPTIDE-[+14.016]"),
        ("PEPTIDE-(-18.011)", "PEPTIDE-[-18.011]"),
        (
            "K+114.043K+8.014R+10.008Y+44.985",
            "K[GG]K[Label:13C(6)15N(2)]R[Label:13C(6)15N(4)]Y[Nitro]",
        ),
        (
            "+32.056PEPTIDES-18.011W+31.990",
            "[Dimethyl:2H(4)]-PEPTIDES[Dehydrated]W[Dioxidation]",
        ),
        ("C+125.048PEPTIDE", "C[Nethylmaleimide]PEPTIDE"),
    ],
)
def test_to_proforma_conversions_and_pyteomics_parse(
    raw: str, expected: str
) -> None:
    """Converted strings match ProForma, are idempotent, and parse."""
    out = to_proforma(raw)
    assert out == expected
    assert to_proforma(out) == out
    if out:
        seq, _ = pyteo_proforma.parse(out)
        assert len(seq) > 0


def test_resolve_unimod_name_specificity_and_ambiguity() -> None:
    """Ambiguous near-isobaric masses return None; unique ones match."""
    assert UNIMOD_MASS_TOLERANCE == 0.0015
    assert resolve_unimod_name("K", 304.207) == "TMTpro"
    assert resolve_unimod_name("K", 304.205) == "iTRAQ8plex"
    assert resolve_unimod_name("K", 304.206) is None
    assert resolve_unimod_name("M", 15.995) == "Oxidation"
    assert resolve_unimod_name("m", 15.995) == "Oxidation"
    assert resolve_unimod_name("N-term", 42.011) == "Acetyl"
    assert resolve_unimod_name("X", 15.995) is None
    assert resolve_unimod_name("M", math.nan) is None
    assert resolve_unimod_name("M", 15.995, tolerance=0.0) is None


def test_parse_charge_value_preserves_sign_and_handles_edge_cases() -> None:
    """Charge parser normalizes valid ints, keeps signs, rejects bad."""
    assert parse_charge_value("0") == 0
    assert parse_charge_value("2") == 2
    assert parse_charge_value("2+") == 2
    assert parse_charge_value("+2") == 2
    assert parse_charge_value("3.0") == 3
    assert parse_charge_value("3.0+") == 3
    assert parse_charge_value("-2") == -2
    assert parse_charge_value("2-") == -2
    assert parse_charge_value("2.0-") == -2
    assert parse_charge_value(2) == 2
    assert parse_charge_value(-3) == -3
    assert parse_charge_value("") is None
    assert parse_charge_value("   ") is None
    assert parse_charge_value("NA") is None
    assert parse_charge_value("2.5") is None
    assert parse_charge_value("nan") is None
    assert parse_charge_value("inf") is None
    assert parse_charge_value("-inf") is None
    assert parse_charge_value("-2-") is None
    assert parse_charge_value("2++") is None
    assert parse_charge_value(True) is None
    assert parse_charge_value(None) is None
