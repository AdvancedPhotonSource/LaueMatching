"""Sub-ray sampling of one crystal: orientation, strain, beam and depth.

A quasi-random (scrambled Sobol) set of ``N`` sub-rays covers every source of
spot broadening at once. Each sample carries a weight; the weights sum to 1.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
import torch
from torch import Tensor

from ..geometry import rodrigues_to_matrix

__all__ = ["CrystalSpec", "Samples", "parse_orientation"]

_FWHM_TO_SIGMA = 1.0 / (2.0 * math.sqrt(2.0 * math.log(2.0)))
_DIMS = 17
# Sobol dimensions
_ORI, _BEND, _XY, _DEPTH, _DIV, _STRAIN, _PAR = slice(0, 3), 3, slice(4, 6), 6, slice(7, 9), slice(9, 15), 15
_CLIP_SIGMA = 4.0


def _nearest_rotation(m: np.ndarray, what: str) -> np.ndarray:
    m = np.asarray(m, dtype=np.float64).reshape(3, 3)
    if np.abs(m @ m.T - np.eye(3)).max() > 2e-2 or np.linalg.det(m) < 0.9:
        raise ValueError(f"{what} is not a proper rotation matrix:\n{m}")
    u, _, vt = np.linalg.svd(m)
    return u @ vt


def parse_orientation(spec, rng: np.random.Generator) -> np.ndarray:
    """Crystal -> lab rotation matrix from ``'random'`` or a one-key mapping."""
    from midas_stress.orientation import euler_to_orient_mat, quat_to_orient_mat

    if isinstance(spec, str):
        if spec != "random":
            raise ValueError(f"orientation string must be 'random', got {spec!r}")
        q = rng.standard_normal(4)
        return np.asarray(quat_to_orient_mat(q / np.linalg.norm(q))).reshape(3, 3)
    if not isinstance(spec, dict) or len(spec) != 1:
        raise ValueError("orientation must be 'random' or exactly one of "
                         "{matrix}, {euler_deg}, {quat}")
    key, val = next(iter(spec.items()))
    if key == "matrix":
        return _nearest_rotation(val, "orientation.matrix")
    if key == "euler_deg":
        return np.asarray(euler_to_orient_mat(np.radians(np.asarray(val, float)))).reshape(3, 3)
    if key == "quat":
        q = np.asarray(val, float)
        if q.shape != (4,) or not np.linalg.norm(q) > 1e-9:
            raise ValueError("orientation.quat is four numbers, not all zero")
        return np.asarray(quat_to_orient_mat(q / np.linalg.norm(q))).reshape(3, 3)
    raise ValueError(f"unknown orientation key {key!r}")


@dataclass
class Samples:
    """``N`` sub-ray samples of one crystal (tensors on the compute device)."""

    U: Tensor                     # (N, 3, 3) crystal -> lab
    weight: Tensor                # (N,), sums to 1
    strain: Optional[Tensor]      # (N, 6) or None
    xy_um: Tensor                 # (N, 2) transverse beam position
    u_depth: Tensor               # (N,) uniform in (0, 1)
    div: Optional[Tensor]         # (N, 3, 3) incident-direction rotation
    u_parallax: Tensor            # (N,) uniform in (0, 1)

    @property
    def n(self) -> int:
        return int(self.U.shape[0])


class CrystalSpec:
    """Parsed description of one crystal, able to draw :class:`Samples`."""

    def __init__(self, cfg: dict, beam: dict, depth_range_um: tuple[float, float],
                 base_dir: Path, rng: np.random.Generator):
        self.cfg = cfg
        self.beam = beam
        self.depth = depth_range_um
        self.list_U = self.list_w = self.list_strain = None
        if cfg["orientation_list"] is not None:
            data = np.loadtxt(Path(base_dir) / cfg["orientation_list"], ndmin=2,
                              comments=("#", "%"))
            if data.shape[1] not in (9, 10, 16):
                raise ValueError("orientation_list rows are 9 (matrix), 10 (+weight) "
                                 "or 16 (+weight, 6 strains) numbers")
            self.list_U = np.stack([_nearest_rotation(r[:9], "orientation_list row")
                                    for r in data])
            w = data[:, 9] if data.shape[1] >= 10 else np.ones(len(data))
            if np.any(w < 0) or w.sum() <= 0:
                raise ValueError("orientation_list weights must be >= 0, not all zero")
            self.list_w = w / w.sum()
            self.list_strain = data[:, 10:16] if data.shape[1] == 16 else None
            self.U0 = self.list_U[int(np.argmax(self.list_w))]
        else:
            self.U0 = parse_orientation(cfg["orientation"], rng)

        self.spread_L = None
        self.spread_frame = "lab"
        sp = cfg["spread"]
        if sp is not None:
            bad = set(sp) - {"sigma_deg", "frame"}
            if bad or "sigma_deg" not in sp:
                raise ValueError("spread is {sigma_deg: ..., frame: lab|crystal}")
            self.spread_frame = sp.get("frame", "lab")
            s = np.asarray(sp["sigma_deg"], float)
            if s.shape != (3, 3) and np.any(s < 0):
                raise ValueError("spread.sigma_deg must be >= 0")
            if s.ndim == 0:
                cov = np.eye(3) * float(s) ** 2
            elif s.shape == (3,):
                cov = np.diag(s ** 2)
            elif s.shape == (3, 3):
                cov = s                      # covariance in deg^2
            else:
                raise ValueError("spread.sigma_deg is a number, 3 numbers, or a "
                                 "3x3 covariance in deg^2")
            vals, vecs = np.linalg.eigh(0.5 * (cov + cov.T))
            if vals.min() < -1e-12:
                raise ValueError("orientation covariance must be positive semi-definite")
            L = vecs @ np.diag(np.sqrt(np.clip(vals, 0, None))) @ vecs.T
            if np.abs(L).max() > 0:
                self.spread_L = np.radians(L)

        self.bend = None
        b = cfg["bend"]
        if b is not None:
            bad = set(b) - {"axis", "angle_deg", "frame", "along"}
            if bad or "axis" not in b or "angle_deg" not in b:
                raise ValueError("bend is {axis, angle_deg, frame: lab|crystal, "
                                 "along: random|depth|beam_x|beam_y}")
            axis = np.asarray(b["axis"], float)
            if axis.shape != (3,) or not np.linalg.norm(axis) > 1e-9:
                raise ValueError("bend.axis is three numbers, not all zero")
            axis = axis / np.linalg.norm(axis)
            along = b.get("along", "random")
            if along not in ("random", "depth", "beam_x", "beam_y"):
                raise ValueError(f"bend.along {along!r} not understood")
            if along == "depth" and depth_range_um[1] <= depth_range_um[0]:
                raise ValueError("bend.along: depth needs a crystal depth_um range")
            if along.startswith("beam_") and beam["size_um"][0 if along == "beam_x" else 1] <= 0:
                raise ValueError(f"bend.along: {along} needs a non-zero beam size")
            self.bend = (axis * math.radians(float(b["angle_deg"])),
                         b.get("frame", "lab"), along)
        for frame in (self.spread_frame, self.bend[1] if self.bend else "lab"):
            if frame not in ("lab", "crystal"):
                raise ValueError(f"frame must be 'lab' or 'crystal', got {frame!r}")

        self.strain = None if cfg["strain"] is None else np.asarray(cfg["strain"], float)
        if self.strain is not None and self.strain.shape != (6,):
            raise ValueError("strain is [e11, e22, e33, e23, e13, e12] (crystal frame)")
        self.strain_sigma = None
        if cfg["strain_sigma"] is not None:
            self.strain_sigma = np.broadcast_to(
                np.asarray(cfg["strain_sigma"], float), (6,)).copy()
            if np.any(self.strain_sigma < 0):
                raise ValueError("strain_sigma must be >= 0")

    @property
    def depth_correlated(self) -> bool:
        return self.bend is not None and self.bend[2] == "depth"

    def is_point(self, parallax: bool) -> bool:
        """True when a single sub-ray describes the crystal exactly."""
        return (self.list_U is None and self.spread_L is None and self.bend is None
                and self.strain_sigma is None and not parallax
                and self.depth[1] <= self.depth[0]
                and max(self.beam["size_um"]) <= 0
                and max(self.beam["divergence_mrad"]) <= 0)

    def draw(self, n: int, seed: int, device: str) -> Samples:
        """Draw ``n`` samples (rounded up to a multiple of an orientation list)."""
        if self.list_U is not None:
            L = len(self.list_U)
            n = L * max(1, int(math.ceil(n / L)))
        if n == 1:
            u = torch.full((1, _DIMS), 0.5, dtype=torch.float64)
        else:
            engine = torch.quasirandom.SobolEngine(_DIMS, scramble=True, seed=seed)
            u = engine.draw(n, dtype=torch.float64).clamp(1e-7, 1 - 1e-7)
        u = u.to(device)
        normal = torch.special.ndtri(u).clamp(-_CLIP_SIGMA, _CLIP_SIGMA)
        f = lambda a: torch.as_tensor(np.asarray(a), dtype=torch.float64, device=device)

        size = f(self.beam["size_um"])
        if self.beam["profile"] == "gaussian":
            xy = normal[:, _XY] * size * _FWHM_TO_SIGMA
        else:
            xy = (u[:, _XY] - 0.5) * size
        u_depth = u[:, _DEPTH]

        weight = torch.full((n,), 1.0 / n, dtype=torch.float64, device=device)
        strain = None
        if self.list_U is not None:
            L = len(self.list_U)
            # every row gets n/L samples, in shuffled order: a plain cycle lines
            # up with the Sobol sequence and ties other dimensions to the row
            gen = torch.Generator().manual_seed(seed)
            idx = (torch.arange(n) % L)[torch.randperm(n, generator=gen)].to(device)
            U = f(self.list_U)[idx]
            weight = f(self.list_w)[idx] / (n // L)
            if self.list_strain is not None:
                strain = f(self.list_strain)[idx]
        else:
            U = f(self.U0).expand(n, 3, 3)
            if self.bend is not None:
                vec, frame, along = self.bend
                if along == "random":
                    t = u[:, _BEND] - 0.5
                elif along == "depth":
                    t = u_depth - 0.5
                else:
                    i = 0 if along == "beam_x" else 1
                    t = xy[:, i] / size[i]
                rot = rodrigues_to_matrix(t[:, None] * f(vec)[None, :])
                U = rot @ U if frame == "lab" else U @ rot
            if self.spread_L is not None:
                rot = rodrigues_to_matrix(normal[:, _ORI] @ f(self.spread_L).T)
                U = rot @ U if self.spread_frame == "lab" else U @ rot

        if self.strain is not None:
            strain = (strain if strain is not None else 0.0) + f(self.strain).expand(n, 6)
        if self.strain_sigma is not None:
            noise = normal[:, _STRAIN] * f(self.strain_sigma)
            strain = noise if strain is None else strain + noise

        div = None
        sig = f(self.beam["divergence_mrad"]) * 1e-3 * _FWHM_TO_SIGMA
        if float(sig.max()) > 0:
            th = normal[:, _DIV] * sig
            div = rodrigues_to_matrix(torch.stack(
                [-th[:, 1], th[:, 0], torch.zeros_like(th[:, 0])], dim=-1))

        return Samples(U=U, weight=weight, strain=strain, xy_um=xy, u_depth=u_depth,
                       div=div, u_parallax=u[:, _PAR])
