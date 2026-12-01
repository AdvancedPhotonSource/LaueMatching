"""generate_hkls must return every allowed reflection with d >= d_min."""

from __future__ import annotations

import itertools

import pytest

from laue_torch.io import generate_hkls

E_HI = 20.0  # keV


@pytest.mark.unit
@pytest.mark.parametrize(
    "sg_num, lattice_nm",
    [
        (2, (0.5, 0.55, 0.6, 70.0, 65.0, 60.0)),      # triclinic: failed before
        (14, (0.515, 0.521, 0.531, 90.0, 130.0, 90.0)),
        (191, (0.5, 0.5, 0.5, 90.0, 90.0, 120.0)),
        (225, (0.3615, 0.3615, 0.3615, 90.0, 90.0, 90.0)),
    ],
)
def test_matches_brute_force(sg_num, lattice_nm):
    from midas_hkls.lattice import Lattice
    from midas_hkls.space_group import SpaceGroup

    a, b, c, al, be, ga = lattice_nm
    lat = Lattice(a * 10.0, b * 10.0, c * 10.0, al, be, ga)
    sg = SpaceGroup.from_number(sg_num)
    d_min = 12.398419739 / (2.0 * E_HI)
    # Deliberately far larger than any index that can satisfy d >= d_min.
    n = int(2.0 * max(a, b, c) * 10.0 / d_min) + 2
    expected = {
        hkl
        for hkl in itertools.product(range(-n, n + 1), repeat=3)
        if hkl != (0, 0, 0)
        and lat.d_spacing(*hkl) >= d_min
        and not sg.is_systematically_absent(*hkl)
    }
    got = {tuple(r) for r in generate_hkls(sg_num, lattice_nm, E_HI).tolist()}
    assert got == expected
