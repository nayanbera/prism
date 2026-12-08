"""Regression tests for energy parsing from text-file headers."""
from prism.core.io import _parse_energy_from_header


def test_exact_energy_key_beats_det_energy():
    lines = ["#Det_Energy=10000.0", "#Det_Th1_Energy=6000.0",
             "#Det_Th2_Energy=12000.0", "#Energy=9.65841", "1 2 3"]
    assert _parse_energy_from_header(lines) == 9.65841


def test_short_key_with_units():
    assert _parse_energy_from_header(["# E = 11.5 keV", "1 2 3"]) == 11.5


def test_fallback_to_prefixed_key_when_no_exact_key():
    assert _parse_energy_from_header(["#Det_Energy=10000.0", "1 2 3"]) == 10000.0


def test_no_energy():
    assert _parse_energy_from_header(["#CF=1", "1 2 3"]) is None
