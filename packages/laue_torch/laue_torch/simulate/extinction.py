"""Extinction: how much a strong reflection falls short of the kinematical sum.

The simulator's intensity is kinematical (see ``engine``). Two corrections are
available per crystal, switched on by the ``extinction`` key, computed by
``midas_hkls.white_beam_extinction_factor`` (physics, formulas and limits are
documented there) and applied here to each ray:

**Primary** (``block_um``). The crystal is made of perfect blocks of this
thickness: the exact angle-integrated reflectivity of a perfect slab (symmetric
Laue case), with the Pendelloesung length of the ray's own reflection,
wavelength, Bragg angle and polarisation.

**Secondary** (``mosaic_sigma_deg`` and ``path_um``). The blocks are
misoriented by a Gaussian; Darwin's energy-transfer equations over the mean path
``path_um`` give the factor (``geometry`` laue or bragg). With blocks as well,
the block reflectivity enters the mosaic ``Q`` (Becker-Coppens). For white
radiation the integral over the deflection at fixed wavelength is the integral
over wavelength at fixed direction, so the factor applies to a polychromatic
sub-ray with ``Q`` at the ray's wavelength.

The two polarisation states are separate and weighted by the shares of the
intensity the beam's polarisation sends into each.

Limits (also in docs/laue-simulate.md): no absorption inside the two-beam
equations (sample absorption multiplies the result separately), a symmetric
geometry, a Gaussian mosaic, one mean path, and no interaction between
reflections (multiple diffraction). Extinction is largest for the strongest low
order reflections; its absence is the main reason a kinematical simulation
overstates them in a good crystal.
"""

from __future__ import annotations

import math
from typing import Optional

import numpy as np
import torch
from torch import Tensor

__all__ = ["parse_extinction", "Extinction", "polarization_shares"]

_HC_KEV_A = 12.398419739
_KEYS = {"block_um": None, "mosaic_sigma_deg": None, "path_um": None,
         "geometry": "laue"}


def parse_extinction(cfg, index: int) -> Optional[dict]:
    """Validate a crystal's ``extinction`` entry (``None`` = kinematical)."""
    if cfg is None:
        return None
    where = f"crystals[{index}].extinction"
    if not isinstance(cfg, dict):
        raise ValueError(f"{where} is a mapping of block_um, mosaic_sigma_deg, "
                         f"path_um, geometry")
    bad = set(cfg) - set(_KEYS)
    if bad:
        raise ValueError(f"unknown keys in {where}: {sorted(bad)}")
    out = dict(_KEYS)
    out.update(cfg)

    def positive(key, allow_str=False):
        v = out[key]
        if v is None:
            return
        if allow_str and v == "spread":
            return
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not (
                math.isfinite(v) and v > 0):
            raise ValueError(f"{where}.{key} must be a number > 0"
                             + (" or 'spread'" if allow_str else ""))

    positive("block_um")
    positive("mosaic_sigma_deg", allow_str=True)
    positive("path_um")
    if out["geometry"] not in ("laue", "bragg"):
        raise ValueError(f"{where}.geometry must be 'laue' or 'bragg'")
    if out["block_um"] is None and out["mosaic_sigma_deg"] is None:
        raise ValueError(f"{where} needs block_um (primary extinction) and/or "
                         f"mosaic_sigma_deg with path_um (secondary)")
    if (out["mosaic_sigma_deg"] is None) != (out["path_um"] is None):
        raise ValueError(f"{where}: mosaic_sigma_deg and path_um go together "
                         f"(secondary extinction needs both)")
    return out


def polarization_shares(kf: Tensor, horizontal_fraction: float) -> tuple[Tensor, Tensor]:
    """Shares of the scattered intensity that are sigma and pi polarised.

    ``kf`` is the scattered direction (lab frame, x horizontal, z beam). With a
    fraction ``p`` of the beam polarised along x, the electric vector makes the
    azimuth ``eta`` of the scattering plane against it: ``sigma = p sin^2 eta +
    (1-p) cos^2 eta``, ``pi = p cos^2 eta + (1-p) sin^2 eta`` (times ``cos^2
    2theta``, applied by the caller). They sum to 1 before that factor.
    """
    p = float(horizontal_fraction)
    r2 = kf[..., 0] ** 2 + kf[..., 1] ** 2
    cos2 = torch.where(r2 > 0, kf[..., 0] ** 2 / r2.clamp_min(1e-300),
                       torch.full_like(r2, 1.0))
    sin2 = 1.0 - cos2
    return p * sin2 + (1 - p) * cos2, p * cos2 + (1 - p) * sin2


class Extinction:
    """The factor a crystal's ``extinction`` entry puts on each ray."""

    def __init__(self, cfg: dict, volume_A3: float, spread_L: Optional[np.ndarray],
                 horizontal_fraction: float):
        self.block = cfg["block_um"]
        self.kind = cfg["geometry"]
        self.path = cfg["path_um"]
        self.volume = float(volume_A3)
        self.p_h = float(horizontal_fraction)
        self.eta = None
        if cfg["mosaic_sigma_deg"] is not None:
            if cfg["mosaic_sigma_deg"] == "spread":
                if spread_L is None:
                    raise ValueError("extinction.mosaic_sigma_deg: 'spread' needs the "
                                     "crystal to have a spread")
                # isotropic equivalent: rms of the three rotation components
                self.eta = float(math.sqrt((np.asarray(spread_L) ** 2).sum() / 3.0))
            else:
                self.eta = math.radians(float(cfg["mosaic_sigma_deg"]))
            if not self.eta > 0:
                raise ValueError("extinction mosaic spread must be > 0")

    def describe(self) -> dict:
        return {"block_um": self.block, "path_um": self.path, "geometry": self.kind,
                "mosaic_sigma_deg": None if self.eta is None else math.degrees(self.eta)}

    def factor(self, E: Tensor, sin_t: Tensor, F2: Tensor, kf: Tensor) -> Tensor:
        """Per-ray multiplier of the kinematical intensity (1 = no loss)."""
        from midas_hkls import white_beam_extinction_factor

        sig, pi_ = polarization_shares(kf, self.p_h)
        to_np = lambda t: t.detach().cpu().numpy()
        out = white_beam_extinction_factor(
            to_np(F2), unit_cell_volume_A3=self.volume,
            wavelength_A=_HC_KEV_A / to_np(E),
            theta_deg=np.degrees(np.arcsin(np.clip(to_np(sin_t), 1e-12, 1.0))),
            sigma_share=to_np(sig), pi_share=to_np(pi_), block_um=self.block,
            mosaic_sigma_rad=self.eta, path_um=self.path, geometry=self.kind)
        return torch.as_tensor(np.asarray(out), dtype=E.dtype, device=E.device)
