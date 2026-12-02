"""First-order thermal diffuse scattering (TDS) from the acoustic phonons.

The elastic-continuum kernel (elastic tensor, Christoffel matrix, Brillouin-zone
cutoff, amplitude, implied Debye-Waller B) is ``midas_hkls.diffuse``; its module
docstring has the formulas and limits. This module draws the reciprocal-space
offsets and applies them to the Laue rays.

Each diffuse sub-ray is a Bragg-type ray at the non-integer index ``h + q`` with
``|F|^2`` replaced by ``|F|^2 amp (Q . Gamma^{-1} . Q)``: the Laue mapping of a
reciprocal point to a wavelength and a detector direction is the same one the
Bragg rays use (``d^3Q = 2 k^2 sin^2(theta) d Omega dk``). ``q`` is drawn
uniformly in ``[0, q_cut]`` and its direction uniformly on the sphere
(quasi-random, one ``q`` per sub-ray), which makes the weights smooth. The
normalisation is checked in the tests against a direct numerical integral over
wavelength and detector direction, not against a measured frame.
"""

from __future__ import annotations

import math
from typing import Optional

import numpy as np
import torch
from torch import Tensor

__all__ = ["parse_tds", "TDS"]

_KEYS = {"temperature_K": None, "elastic_GPa": None, "cutoff": 1.0, "scale": 1.0,
         "rays": 4096}


def parse_tds(cfg, index: int) -> Optional[dict]:
    """Validate a crystal's ``tds`` entry (``None`` = no thermal diffuse scattering)."""
    if cfg is None:
        return None
    where = f"crystals[{index}].tds"
    if not isinstance(cfg, dict):
        raise ValueError(f"{where} is a mapping of temperature_K, elastic_GPa, "
                         f"cutoff, scale, rays")
    bad = set(cfg) - set(_KEYS)
    if bad:
        raise ValueError(f"unknown keys in {where}: {sorted(bad)}")
    out = dict(_KEYS)
    out.update(cfg)

    def number(key, lo_open=0.0):
        v = out[key]
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not (
                math.isfinite(v) and v > lo_open):
            raise ValueError(f"{where}.{key} must be a number > {lo_open:g}")

    for key in ("temperature_K", "cutoff"):
        if out[key] is None:
            raise ValueError(f"{where}.{key} is required")
        number(key)
    number("scale", lo_open=-1.0)           # scale >= 0 (0 disables)
    if out["scale"] < 0:
        raise ValueError(f"{where}.scale must be >= 0")
    r = out["rays"]
    if isinstance(r, bool) or not isinstance(r, int) or r < 1:
        raise ValueError(f"{where}.rays must be an integer >= 1")
    if out["elastic_GPa"] is None:
        raise ValueError(f"{where}.elastic_GPa is required (cubic C11/C12/C44, "
                         f"hexagonal C11/C12/C13/C33/C44, or a 6x6 matrix)")
    from midas_hkls import elastic_matrix_gpa

    try:
        C = elastic_matrix_gpa(out["elastic_GPa"])
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{where}.elastic_GPa: {exc}") from None
    out["elastic_GPa"] = (C.tolist() if not isinstance(out["elastic_GPa"], dict)
                          else dict(out["elastic_GPa"]))
    return out


class TDS:
    """The diffuse model of one crystal: elastic constants, cutoff, amplitude."""

    def __init__(self, cfg: dict, volume_A3: float, n_lattice: int, device: str):
        from midas_hkls import (debye_cutoff_per_nm, elastic_matrix_gpa, elastic_tensor,
                                tds_amplitude)

        self.cfg = cfg
        self.T = float(cfg["temperature_K"])
        self.scale = float(cfg["scale"])
        self.rays = int(cfg["rays"])
        self._C4_np = elastic_tensor(elastic_matrix_gpa(cfg["elastic_GPa"]))
        self.C4 = torch.as_tensor(self._C4_np, dtype=torch.float64, device=device)
        self.device = device
        self.q_cut = debye_cutoff_per_nm(volume_A3, n_lattice, cfg["cutoff"])
        # weight of one q draw is  amp * (Q . Gamma^{-1} . Q), in units of |F|^2
        self.amp = tds_amplitude(self.T, self.q_cut, self.scale)

    def draw(self, n: int, seed: int) -> tuple[Tensor, Tensor]:
        """``n`` quasi-random ``q`` vectors (crystal frame, 1/nm) and ``Gamma^{-1}(q^)``."""
        from midas_hkls import christoffel_inverse

        if n == 1:
            u = torch.full((1, 3), 0.5, dtype=torch.float64)
        else:
            u = torch.quasirandom.SobolEngine(3, scramble=True, seed=int(seed)).draw(
                n, dtype=torch.float64).clamp(1e-7, 1 - 1e-7)
        z = 2.0 * u[:, 1] - 1.0
        phi = 2.0 * math.pi * u[:, 2]
        s = torch.sqrt((1.0 - z * z).clamp_min(0))
        nhat = torch.stack([s * torch.cos(phi), s * torch.sin(phi), z], dim=1)
        nhat = nhat.to(self.device)
        q = nhat * (u[:, 0:1].to(self.device) * self.q_cut)
        return q, christoffel_inverse(self.C4, nhat)

    def b_elastic_A2(self) -> float:
        """Isotropic Debye-Waller B (Angstrom^2) implied by the same constants,
        temperature and cutoff (``midas_hkls.isotropic_b_from_elastic_A2``)."""
        from midas_hkls import isotropic_b_from_elastic_A2

        return isotropic_b_from_elastic_A2(self._C4_np, self.T, self.q_cut)

    def describe(self) -> dict:
        return {"temperature_K": self.T, "q_cut_per_nm": self.q_cut,
                "b_elastic_A2": self.b_elastic_A2(), "rays": self.rays,
                "scale": self.scale}
