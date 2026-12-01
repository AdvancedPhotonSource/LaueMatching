"""Crystal phases and absorbers. All X-ray data come from :mod:`midas_hkls`."""

from __future__ import annotations

import math
import re
import warnings
from pathlib import Path
from typing import Optional

import numpy as np
import torch
from torch import Tensor

from ..geometry import RHOMBOHEDRAL_SPACE_GROUPS, lattice_setting
from ..io import generate_hkls, standard_space_group

__all__ = ["Absorber", "Phase", "build_absorber", "interp_grid"]

_HC_KEV_A = 12.398419739
_AVOGADRO = 6.02214076e23
_N_GRID = 4000


def _bare_element(symbol: str) -> str:
    m = re.match(r"[A-Z][a-z]?", symbol)
    if not m:
        raise ValueError(f"cannot read an element symbol from {symbol!r}")
    return m.group(0)


def interp_grid(x: Tensor, x0: float, dx: float, table: Tensor) -> Tensor:
    """Linear interpolation of ``table`` (..., n) on a uniform grid, clamped."""
    n = table.shape[-1]
    u = ((x - x0) / dx).clamp(0.0, n - 1.000001)
    i = u.floor().long()
    w = (u - i).to(table.dtype)
    return table[..., i] * (1 - w) + table[..., i + 1] * w


_SITE_TOL = 1.5e-3          # fractional; images closer than this are one site


def _from_symbol(symbol: str, lattice_nm, material: str):
    """Space group from a symbol such as ``"P b n m"``, ``"R -3 c"`` or
    ``"P n m m:2"``. A suffix chooses the origin (1/2) or the axes (R/H) and
    never changes the axis setting the symbol names."""
    from midas_hkls.space_group import SpaceGroup

    name, _, suffix = (t.strip() for t in symbol.partition(":"))
    sg = SpaceGroup.from_hm(name)
    ext = sg.extension
    if not suffix and sg.number in RHOMBOHEDRAL_SPACE_GROUPS:
        lat = torch.tensor(lattice_nm, dtype=torch.float64)
        if lattice_setting(lat, sg.number) == "rhombohedral":
            suffix = "R"
    if not suffix:
        return sg
    if suffix in ("1", "2") and ext[:1] in ("1", "2"):
        return SpaceGroup.from_number(sg.number, suffix + ext[1:])
    if suffix in ("R", "H") and sg.number in RHOMBOHEDRAL_SPACE_GROUPS:
        return SpaceGroup.from_number(sg.number, suffix)
    raise ValueError(f"materials.{material}: suffix ':{suffix}' does not apply to "
                     f"space group {symbol!r}")


def _place_atoms(atoms: list, space_group, material: str) -> tuple[list, dict]:
    """Put rounded special positions exactly on their site, merge split entries.

    A coordinate written as 0.3333 does not map onto itself exactly under the
    symmetry operations, which makes the unit-cell expansion count the site
    several times. Each position is replaced by the average of its images that
    nearly coincide with it. Entries of one element on the same site are added
    into one (their occupancies), as long as their displacement factors agree.
    """
    from dataclasses import replace

    from midas_hkls.symops import STBF

    ops = [(np.array(o.R, float).reshape(3, 3), np.array(o.t, float) / STBF)
           for o in space_group.operations]

    def wrapped(d):
        return d - np.round(d)

    placed: list = []
    orbits: list = []
    moved: dict = {}
    for atom in atoms:
        x = np.array(atom.fract, float)
        deltas = [wrapped(R @ x + t - x) for R, t in ops]
        near = [d for d in deltas if np.abs(d).max() < _SITE_TOL]
        shift = np.mean(near, axis=0)
        x = x + shift
        if np.abs(shift).max() > 2e-4:           # more than four-decimal rounding
            moved[atom.element] = float(np.abs(shift).max())
        orbit = np.array([R @ x + t for R, t in ops])
        for i, other in enumerate(placed):
            if (other.element == atom.element
                    and np.abs(wrapped(orbits[i] - x)).max(axis=1).min() < _SITE_TOL):
                if (abs(other.B_iso - atom.B_iso) > 1e-6 or other.U_aniso != atom.U_aniso):
                    raise ValueError(
                        f"materials.{material}: two {atom.element} entries share a site "
                        f"with different displacement factors; combine them")
                total = other.occupancy + atom.occupancy
                if total > 1.0 + 1e-6:
                    raise ValueError(
                        f"materials.{material}: {atom.element} occupancy on one site "
                        f"adds to {total:g} (duplicated atom line?)")
                placed[i] = replace(other, occupancy=total)
                break
        else:
            placed.append(replace(atom, fract=tuple(float(v) for v in x)))
            orbits.append(orbit)
    return placed, moved


class Absorber:
    """Linear attenuation coefficient of a homogeneous material."""

    def __init__(self, mass_fractions: dict[str, float], density_g_cm3: float):
        total = sum(mass_fractions.values())
        if total <= 0 or density_g_cm3 <= 0:
            raise ValueError("absorber needs positive mass fractions and density")
        self.mass_fractions = {k: v / total for k, v in mass_fractions.items()}
        self.density = float(density_g_cm3)

    def mu_per_um(self, E_keV: Tensor) -> Tensor:
        """Linear attenuation (1/µm) at photon energies ``E_keV``."""
        from midas_hkls.absorption import mass_attenuation_coefficient

        lam = _HC_KEV_A / E_keV
        mu_rho = sum(w * mass_attenuation_coefficient(el, lam)
                     for el, w in self.mass_fractions.items())
        return mu_rho * self.density * 1e-4          # 1/cm -> 1/µm


def build_absorber(cfg: dict) -> Absorber:
    """``{material: Si}`` or ``{formula: {Gd: 2, O: 2, S: 1}, density_g_cm3: 7.3}``."""
    from midas_hkls.absorption import atomic_mass, element_density

    bad = set(cfg) - {"material", "formula", "density_g_cm3"}
    if bad:
        raise ValueError(f"unknown keys in absorber {cfg}: {sorted(bad)}")
    if "formula" in cfg and "material" in cfg:
        raise ValueError("give either 'material' or 'formula', not both")
    if "formula" in cfg:
        if "density_g_cm3" not in cfg:
            raise ValueError("a compound absorber needs density_g_cm3")
        fr = {el: float(n) * atomic_mass(el) for el, n in cfg["formula"].items()}
        return Absorber(fr, float(cfg["density_g_cm3"]))
    if "material" not in cfg:
        raise ValueError("absorber needs 'material' (an element) or 'formula'")
    el = cfg["material"]
    rho = float(cfg.get("density_g_cm3", element_density(el)))
    return Absorber({el: 1.0}, rho)


class Phase:
    """One crystal phase: reflection list, |F(hkl, E)|^2 and attenuation."""

    def __init__(self, name: str, cfg: dict, base_dir: Path):
        from midas_hkls.crystal import Crystal, Lattice, parse_phase_atoms
        from midas_hkls.space_group import SpaceGroup

        extra = set(cfg) - {"space_group", "setting", "lattice_nm", "atoms", "cif",
                            "density_g_cm3", "anomalous"}
        if extra:
            raise ValueError(f"unknown keys in materials.{name}: {sorted(extra)}")
        self.name = name
        self.anomalous = bool(cfg.get("anomalous", True))

        self.notes: list[str] = []
        if "cif" in cfg:
            from midas_hkls import read_cif

            clash = sorted({"space_group", "setting", "lattice_nm", "atoms"} & set(cfg))
            if clash:
                raise ValueError(f"materials.{name}: 'cif' supplies {clash}; remove them")
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                crystal = read_cif(Path(base_dir) / cfg["cif"])
            self.notes += [f"materials.{name}: {w.message}" for w in caught
                           if "space group" in str(w.message).lower()]
            lat = crystal.lattice
            sg = crystal.space_group          # the setting the file declares
            self.sg_num = int(sg.number)
            self.lattice_nm = (lat.a / 10, lat.b / 10, lat.c / 10,
                               lat.alpha, lat.beta, lat.gamma)
            atoms = list(crystal.atoms)
        else:
            for key in ("space_group", "lattice_nm"):
                if key not in cfg:
                    raise ValueError(f"materials.{name} needs '{key}' (or 'cif')")
            self.lattice_nm = tuple(float(x) for x in cfg["lattice_nm"])
            if len(self.lattice_nm) != 6:
                raise ValueError("lattice_nm must be [a, b, c, alpha, beta, gamma]")
            group = cfg["space_group"]
            if isinstance(group, str) and not group.strip().isdigit():
                if "setting" in cfg:
                    raise ValueError("give 'setting' only with a space-group number")
                sg = _from_symbol(group, self.lattice_nm, name)
            elif "setting" in cfg:
                sg = SpaceGroup.from_number(int(group), str(cfg["setting"]))
            else:
                sg = standard_space_group(int(group), self.lattice_nm)
            self.sg_num = int(sg.number)
            atoms = parse_phase_atoms(cfg.get("atoms")) or []
        self.space_group = sg
        self._check_axes()
        # two-origin groups have extensions '1...' / '2...' (digit, then axes)
        if sg.extension[:1] in ("1", "2"):
            if "cif" in cfg:
                self.notes.append(
                    f"materials.{name}: space group {self.sg_num} has two origin "
                    f"choices and the CIF was read as setting {sg.extension!r}; check "
                    f"atoms per cell and density in info['materials']")
            elif "setting" not in cfg and ":" not in str(cfg.get("space_group", "")):
                self.notes.append(
                    f"materials.{name}: space group {self.sg_num} has two origin "
                    f"choices; atom coordinates are read in choice {sg.extension[0]} "
                    f"(setting {sg.extension!r}). Coordinates from International Tables "
                    f"or most CIFs use choice 2: add ':2' to the symbol or set "
                    f"setting: '2{sg.extension[1:]}'")

        a, b, c, al, be, ga = self.lattice_nm
        lat_A = Lattice(a * 10, b * 10, c * 10, al, be, ga)
        ca, cb, cg = (math.cos(math.radians(v)) for v in (al, be, ga))
        self.volume_A3 = (lat_A.a * lat_A.b * lat_A.c
                          * math.sqrt(1 - ca * ca - cb * cb - cg * cg + 2 * ca * cb * cg))
        if any(at.B_iso < 0 for at in atoms):
            raise ValueError(f"materials.{name}: B_iso must be >= 0")
        atoms, moved = _place_atoms(atoms, sg, name)
        if moved:
            self.notes.append(
                f"materials.{name}: placed onto a special position (moved by up to "
                f"{max(moved.values()):.4f} in fractional coordinates): "
                f"{', '.join(sorted(moved))}")
        self.atoms = atoms
        self._parts = []
        self.absorber: Optional[Absorber] = None
        self.atoms_per_cell: dict[str, float] = {}
        self.density: Optional[float] = None
        if atoms:
            from midas_hkls.absorption import atomic_mass

            elements = sorted({at.element for at in atoms})
            mass: dict[str, float] = {}
            for el in elements:
                sub = Crystal(lattice=lat_A, space_group=sg,
                              atoms=[at for at in atoms if at.element == el])
                ct = sub.to_torch()
                self._parts.append((el, ct))
                occ = float(ct.unit_cell_view()[1].sum())
                self.atoms_per_cell[el] = occ
                bare = _bare_element(el)
                mass[bare] = mass.get(bare, 0.0) + occ * atomic_mass(bare)
            self.density = float(cfg.get(
                "density_g_cm3",
                sum(mass.values()) / _AVOGADRO / (self.volume_A3 * 1e-24)))
            self.absorber = Absorber(mass, self.density)
        self._hkl_cache: dict[float, Tensor] = {}
        self._corr_cache: dict[tuple, Tensor] = {}

    def _check_axes(self) -> None:
        """Rhombohedral lattice and rhombohedral operators must come together."""
        if self.sg_num not in RHOMBOHEDRAL_SPACE_GROUPS:
            return
        lat = torch.tensor(self.lattice_nm, dtype=torch.float64)
        rhombo_cell = lattice_setting(lat, self.sg_num) == "rhombohedral"
        rhombo_ops = self.space_group.extension == "R"
        if rhombo_cell != rhombo_ops:
            raise ValueError(
                f"materials.{self.name}: space group {self.sg_num} setting "
                f"{self.space_group.extension!r} does not match the lattice "
                f"{self.lattice_nm} (rhombohedral axes need setting 'R', hexagonal "
                f"axes 'H')")

    def describe(self) -> dict:
        """What was built, so a wrong origin or setting can be spotted."""
        return {"space_group": self.sg_num,
                "hall_symbol": self.space_group.hall_symbol,
                "atoms_per_cell": self.atoms_per_cell,
                "density_g_cm3": self.density}

    @property
    def has_basis(self) -> bool:
        return bool(self._parts)

    def hkls(self, e_max_keV: float) -> Tensor:
        """All allowed reflections that can diffract below ``e_max_keV``."""
        key = round(float(e_max_keV), 6)
        if key not in self._hkl_cache:
            self._hkl_cache[key] = generate_hkls(
                self.sg_num, self.lattice_nm, key, space_group=self.space_group)
        return self._hkl_cache[key]

    def f2_table(self, hkls: Tensor, e_min: float, e_max: float
                 ) -> tuple[Tensor, float, float]:
        """``|F|^2`` for each reflection on a uniform energy grid.

        Returns ``(table, e0, de)`` with ``table`` of shape (H, n). Without an
        atomic basis every reflection has ``|F|^2 = 1``; with
        ``anomalous: false`` the table is energy independent.

        ``F(h, E) = Σ_el (f0_el(h) + f'_el(E) + i f''_el(E)) · G_el(h)``, where
        ``G_el`` is that element's geometric factor (occupancy, Debye-Waller,
        phase), obtained from midas_hkls as ``F_el / f0_el``.
        """
        H = hkls.shape[0]
        hk = hkls.cpu()
        if not self.has_basis:
            return torch.ones(H, 2, dtype=torch.float64), e_min, max(e_max - e_min, 1e-6)

        from midas_hkls.anomalous import anomalous_correction
        from midas_hkls.form_factors import form_factor_batch
        from midas_hkls.structure_factor import s_squared, structure_factors

        f0s, Gs = [], []
        for el, ct in self._parts:
            s2 = s_squared(hk.to(ct.lattice_params.dtype), ct.lattice_params)
            f0 = form_factor_batch(s2, [el])[:, 0].to(torch.float64)
            F = structure_factors(ct, hk).to(torch.complex128)
            f0s.append(f0)
            Gs.append(F / f0)
        f0 = torch.stack(f0s, dim=1)                      # (H, n_el)
        G = torch.stack(Gs, dim=1)                        # (H, n_el)

        if not self.anomalous:
            F = (G * f0).sum(dim=1)
            f2 = (F.real ** 2 + F.imag ** 2)
            return f2[:, None].expand(H, 2).clone(), e_min, max(e_max - e_min, 1e-6)

        n = _N_GRID
        grid = np.linspace(e_min, max(e_max, e_min + 1e-6), n)
        key = (float(grid[0]), float(grid[-1]))
        if key not in self._corr_cache:
            names = [el for el, _ in self._parts]
            corr = np.zeros((n, len(names)), dtype=np.complex128)
            for i, E in enumerate(grid):
                fp, fpp = anomalous_correction(names, _HC_KEV_A / E)
                corr[i] = np.asarray(fp) + 1j * np.asarray(fpp)
            self._corr_cache[key] = torch.from_numpy(corr)
        base = (G * f0).sum(dim=1)                        # (H,)
        corr_t = self._corr_cache[key]                    # (n, n_el)
        table = torch.empty(H, n, dtype=torch.float32)
        step = max(1, 4_000_000 // n)
        for s in range(0, H, step):
            F = base[s:s + step, None] + G[s:s + step] @ corr_t.T
            table[s:s + step] = (F.real ** 2 + F.imag ** 2).float()
        return table, float(grid[0]), float(grid[1] - grid[0])
