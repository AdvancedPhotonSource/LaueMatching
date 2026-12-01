"""Incident spectra, all expressed as ``N_E(E)``: relative photons per keV.

Every spectrum has a support ``[e_min, e_max]`` (keV) and returns zero outside
it. The overall scale is arbitrary (the exposure setting fixes the counts), so
only the shape matters.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import torch
from torch import Tensor

__all__ = ["Spectrum", "build_spectrum"]

_FWHM_TO_SIGMA = 1.0 / (2.0 * math.sqrt(2.0 * math.log(2.0)))


class Spectrum:
    """A spectrum tabulated on a fine uniform energy grid, linearly interpolated."""

    def __init__(self, energy_keV: np.ndarray, n_per_keV: np.ndarray, label: str):
        e = np.asarray(energy_keV, dtype=np.float64)
        n = np.asarray(n_per_keV, dtype=np.float64)
        if e.ndim != 1 or e.shape != n.shape or e.size < 2:
            raise ValueError("spectrum needs matching 1-D energy and flux arrays")
        if not np.all(np.diff(e) > 0) or e[0] <= 0:
            raise ValueError("spectrum energies must be positive and increasing")
        if not np.all(np.isfinite(n)) or np.any(n < 0) or n.max() <= 0:
            raise ValueError("spectrum flux must be finite, >= 0 and not all zero")
        self.energy = e
        self.flux = n / n.max()
        self.label = label
        self.e_min = float(e[0])
        self.e_max = float(e[-1])

    @property
    def mean_energy(self) -> float:
        """Photon-flux-weighted mean energy (keV)."""
        de = np.diff(self.energy)
        area = lambda y: float(np.sum(0.5 * (y[1:] + y[:-1]) * de))
        return area(self.energy * self.flux) / area(self.flux)

    def __call__(self, E: Tensor) -> Tensor:
        grid = torch.as_tensor(self.energy, dtype=E.dtype, device=E.device)
        val = torch.as_tensor(self.flux, dtype=E.dtype, device=E.device)
        i = torch.searchsorted(grid, E.contiguous()).clamp(1, grid.numel() - 1)
        x0, x1 = grid[i - 1], grid[i]
        w = ((E - x0) / (x1 - x0)).clamp(0.0, 1.0)
        out = val[i - 1] * (1.0 - w) + val[i] * w
        return torch.where((E >= self.e_min) & (E <= self.e_max), out,
                           torch.zeros_like(out))


def _band(cfg: dict) -> tuple[float, float]:
    lo, hi = float(cfg["e_min_keV"]), float(cfg["e_max_keV"])
    if not 0.0 < lo < hi:
        raise ValueError(f"need 0 < e_min_keV < e_max_keV, got {lo}, {hi}")
    return lo, hi


def _synchrotron_g1(y: np.ndarray) -> np.ndarray:
    """``G1(y) = y ∫_y^∞ K_{5/3}(x) dx`` (bending magnet, flux per bandwidth)."""
    from scipy.integrate import cumulative_trapezoid
    from scipy.special import kv

    x = np.geomspace(y.min(), max(60.0, y.max() * 2.0), 20000)
    k = kv(5.0 / 3.0, x)
    head = cumulative_trapezoid(k, x, initial=0.0)
    tail = head[-1] - head
    return y * np.interp(y, x, tail)


def build_spectrum(cfg: dict, base_dir: Path) -> Spectrum:
    """Build a :class:`Spectrum` from the ``beam.spectrum`` config block."""
    kind = cfg.get("type")
    allowed = {
        "flat": {"e_min_keV", "e_max_keV"},
        "pink": {"center_keV", "bandwidth_fwhm_percent", "shape"},
        "bending_magnet": {"critical_keV", "e_min_keV", "e_max_keV"},
        "peaks": {"peaks", "e_min_keV", "e_max_keV", "pedestal"},
        "table": {"file", "e_min_keV", "e_max_keV", "units"},
    }
    if kind not in allowed:
        raise ValueError(f"beam.spectrum.type must be one of {sorted(allowed)}, got {kind!r}")
    extra = set(cfg) - allowed[kind] - {"type"}
    if extra:
        raise ValueError(f"unknown keys in beam.spectrum ({kind}): {sorted(extra)}")

    if kind == "flat":
        lo, hi = _band(cfg)
        return Spectrum(np.array([lo, hi]), np.ones(2), f"flat {lo:g}-{hi:g} keV")

    if kind == "pink":
        e0 = float(cfg["center_keV"])
        fwhm = e0 * float(cfg["bandwidth_fwhm_percent"]) / 100.0
        shape = cfg.get("shape", "gaussian")
        if e0 <= 0 or fwhm <= 0:
            raise ValueError("pink beam needs positive center_keV and bandwidth")
        if shape == "gaussian":
            s = fwhm * _FWHM_TO_SIGMA
            e = np.linspace(max(e0 - 4 * s, 1e-3), e0 + 4 * s, 4001)
            n = np.exp(-0.5 * ((e - e0) / s) ** 2)
        elif shape == "tophat":
            e = np.array([e0 - fwhm / 2, e0 + fwhm / 2])
            n = np.ones(2)
        else:
            raise ValueError(f"pink shape must be gaussian or tophat, got {shape!r}")
        return Spectrum(e, n, f"pink {shape} {e0:g} keV, {fwhm / e0 * 100:g}% FWHM")

    if kind == "bending_magnet":
        lo, hi = _band(cfg)
        ec = float(cfg["critical_keV"])
        e = np.linspace(lo, hi, 4001)
        return Spectrum(e, _synchrotron_g1(e / ec) / e, f"bending magnet Ec={ec:g} keV")

    if kind == "peaks":
        lo, hi = _band(cfg)
        e = np.linspace(lo, hi, 20001)
        n = np.full_like(e, float(cfg.get("pedestal", 0.0)))
        for centre, sigma, amp in cfg["peaks"]:
            n = n + float(amp) * np.exp(-0.5 * ((e - float(centre)) / float(sigma)) ** 2)
        return Spectrum(e, n, f"{len(cfg['peaks'])} peaks {lo:g}-{hi:g} keV")

    path = Path(base_dir) / cfg["file"]
    rows = []
    for line in path.read_text().splitlines():
        toks = line.split("#", 1)[0].replace(",", " ").split()
        if not toks:
            continue
        try:
            rows.append((float(toks[0]), float(toks[1])))
        except ValueError:
            if rows:
                raise
            continue                       # header line
    data = np.array(rows, dtype=np.float64)
    e, n = data[:, 0], data[:, 1]
    units = cfg.get("units", "photons_per_keV")
    if units == "photons_per_bandwidth":   # e.g. ph/s/0.1%bw
        n = n / e
    elif units != "photons_per_keV":
        raise ValueError("table units must be photons_per_keV or photons_per_bandwidth")
    lo = float(cfg.get("e_min_keV", e[0]))
    hi = float(cfg.get("e_max_keV", e[-1]))
    if lo < e[0] - 1e-9 or hi > e[-1] + 1e-9:
        raise ValueError(f"requested band {lo}-{hi} keV exceeds table {e[0]}-{e[-1]} keV")
    inner = (e > lo) & (e < hi)
    grid = np.concatenate([[lo], e[inner], [hi]])
    return Spectrum(grid, np.interp(grid, e, n), f"table {path.name}")
