"""Point-spread functions and count-conserving rasterisation.

Rays are deposited (bilinearly) on a grid ``s`` times finer than the detector,
the grid is convolved once with the PSF, and ``s x s`` blocks are summed into
pixels. Total counts are conserved, the pixel box integration is automatic, and
the cost does not depend on how wide the PSF is.

Pixel ``i`` covers ``[i - 0.5, i + 0.5]``; fine cell ``k`` is centred at
``-0.5 + (k + 0.5)/s``.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import torch
from torch import Tensor

__all__ = ["PSF", "build_psf", "deposit", "convolve_bin"]

_FWHM_TO_SIGMA = 1.0 / (2.0 * math.sqrt(2.0 * math.log(2.0)))
_SUB = 4          # sub-samples per fine cell for non-analytic kernels


class PSF:
    """A unit-sum kernel on the fine grid, plus the core width in pixels.

    ``extent_px`` = (x, y) half-widths that hold 99.73 % of the kernel along
    each axis (3 sigma for a Gaussian), including any halo.
    """

    def __init__(self, kernel: np.ndarray, sigma_px: float, label: str,
                 oversample: int = 1):
        k = np.asarray(kernel, dtype=np.float64)
        if k.ndim != 2 or k.shape[0] % 2 != 1 or k.shape[1] % 2 != 1:
            raise ValueError("PSF kernel must be 2-D with odd sides")
        if k.min() < 0 or k.sum() <= 0:
            raise ValueError("PSF kernel must be non-negative with a positive sum")
        self.kernel = k / k.sum()
        self.sigma_px = float(sigma_px)
        self.label = label
        self.extent_px = (_half_width(self.kernel.sum(axis=0)) / oversample,
                          _half_width(self.kernel.sum(axis=1)) / oversample)

    @property
    def radius_cells(self) -> int:
        return max(self.kernel.shape) // 2


def _half_width(profile: np.ndarray, fraction: float = 0.9973) -> float:
    """Half-width (cells) about the centre holding ``fraction`` of ``profile``."""
    c = len(profile) // 2
    inner = np.array([profile[c - r:c + r + 1].sum() for r in range(c + 1)])
    return float(np.searchsorted(inner, fraction - 1e-12) + 0.5)


def _gauss_cells(sigma_cells: float, radius: int) -> np.ndarray:
    """Integral of a unit Gaussian over each unit cell in ``-radius..radius``."""
    if sigma_cells <= 0:
        out = np.zeros(2 * radius + 1)
        out[radius] = 1.0
        return out
    edges = np.arange(-radius, radius + 2) - 0.5
    cdf = np.array([math.erf(e / (sigma_cells * math.sqrt(2.0))) for e in edges])
    return 0.5 * np.diff(cdf)


def _sampled(radius: int, s: int, profile, sub: int = _SUB) -> np.ndarray:
    """Cell integrals of ``profile(dx_px, dy_px)`` by sub-sampling each cell."""
    offs = (np.arange(sub) + 0.5) / sub - 0.5
    x = ((np.arange(-radius, radius + 1)[:, None] + offs[None, :]) / s).ravel()
    n = 2 * radius + 1
    out = np.empty((n, n))
    for i in range(n):                       # one row of cells at a time
        rows = x[i * sub:(i + 1) * sub]
        val = profile(x[None, :], rows[:, None])
        out[i] = val.reshape(sub, n, sub).mean(axis=(0, 2))
    return out


def build_psf(cfg: dict, oversample: int, base_dir: Path) -> PSF:
    """Build the PSF from the ``detector.psf`` config block."""
    s = int(oversample)
    if not isinstance(cfg, dict):
        raise ValueError("detector.psf must be a mapping (leave it out for the default)")
    kind = cfg.get("type", "gaussian")
    allowed = {
        "gaussian": {"sigma_px", "fwhm_px"},
        "pseudo_voigt": {"fwhm_px", "eta", "radius_px"},
        "double_gaussian": {"sigma_px", "wide_sigma_px", "wide_fraction"},
        "image": {"file", "kernel_pixels_per_detector_pixel"},
    }
    if kind not in allowed:
        raise ValueError(f"detector.psf.type must be one of {sorted(allowed)}, got {kind!r}")
    extra = set(cfg) - allowed[kind] - {"type"}
    if extra:
        raise ValueError(f"unknown keys in detector.psf ({kind}): {sorted(extra)}")

    if kind == "gaussian":
        if "fwhm_px" in cfg and "sigma_px" in cfg:
            raise ValueError("detector.psf: give sigma_px or fwhm_px, not both")
        if "fwhm_px" in cfg:
            sig = np.atleast_1d(np.asarray(cfg["fwhm_px"], float)) * _FWHM_TO_SIGMA
        else:
            sig = np.atleast_1d(np.asarray(cfg.get("sigma_px", 1.0), float))
        if sig.size not in (1, 2):
            raise ValueError("detector.psf width is a number or [x, y]")
        sx, sy = (sig[0], sig[0]) if sig.size == 1 else (sig[0], sig[1])
        if min(sx, sy) < 0:
            raise ValueError("PSF sigma must be >= 0")
        r = int(math.ceil(5.0 * max(sx, sy) * s)) + 1
        k = np.outer(_gauss_cells(sy * s, r), _gauss_cells(sx * s, r))
        return PSF(k, math.sqrt(sx * sy), f"gaussian sigma=({sx:.3g},{sy:.3g}) px", s)

    if kind == "double_gaussian":
        s1 = float(cfg["sigma_px"])
        s2 = float(cfg["wide_sigma_px"])
        f = float(cfg["wide_fraction"])
        if not 0 <= f <= 1 or s1 < 0 or s2 < 0:
            raise ValueError("double_gaussian: sigmas >= 0 and 0 <= wide_fraction <= 1")
        r = int(math.ceil(5.0 * max(s1, s2) * s)) + 1
        g1, g2 = _gauss_cells(s1 * s, r), _gauss_cells(s2 * s, r)
        k = (1 - f) * np.outer(g1, g1) + f * np.outer(g2, g2)
        return PSF(k, s1, f"double gaussian {s1:g}/{s2:g} px, wide {f:g}", s)

    if kind == "pseudo_voigt":
        fwhm = float(cfg["fwhm_px"])
        eta = float(cfg.get("eta", 0.5))
        if fwhm <= 0 or not 0 <= eta <= 1:
            raise ValueError("pseudo_voigt: fwhm_px > 0 and 0 <= eta <= 1")
        rad = float(cfg.get("radius_px", 10.0 * fwhm))
        r = int(math.ceil(rad * s))
        sig = fwhm * _FWHM_TO_SIGMA
        gam = fwhm / 2.0

        def prof(x, y):
            r2 = x * x + y * y
            g = np.exp(-0.5 * r2 / sig ** 2) / (2 * math.pi * sig ** 2)
            # 2-D Lorentzian (Cauchy) with the same FWHM as the Gaussian.
            g2 = gam ** 2 / (2.0 ** (2.0 / 3.0) - 1.0)
            lor = (1.0 + r2 / g2) ** -1.5 / (2 * math.pi * g2)
            return np.where(r2 <= rad ** 2, (1 - eta) * g + eta * lor, 0.0)

        return PSF(_sampled(r, s, prof), sig,
                   f"pseudo-Voigt FWHM={fwhm:g} px eta={eta:g}, cut at {rad:g} px", s)

    path = Path(base_dir) / cfg["file"]
    if path.suffix == ".npy":
        img = np.load(path)
    else:
        from PIL import Image

        img = np.asarray(Image.open(path))
    img = np.asarray(img, dtype=np.float64)
    if not np.isfinite(img).all():
        raise ValueError(f"PSF image {path} contains NaN or infinity")
    img = np.clip(img, 0, None)
    if img.ndim != 2 or img.sum() <= 0:
        raise ValueError(f"PSF image {path} must be a 2-D array with positive sum")
    if cfg.get("kernel_pixels_per_detector_pixel") is None:
        raise ValueError("detector.psf (image) needs kernel_pixels_per_detector_pixel")
    m = float(cfg["kernel_pixels_per_detector_pixel"])
    yy, xx = np.mgrid[0:img.shape[0], 0:img.shape[1]]
    cy = float((img * yy).sum() / img.sum())
    cx = float((img * xx).sum() / img.sum())
    half = max(cx, cy, img.shape[1] - 1 - cx, img.shape[0] - 1 - cy) / m
    r = int(math.ceil(half * s)) + 1

    def prof(x, y):
        from scipy.ndimage import map_coordinates

        xi, yi = np.broadcast_arrays(x * m + cx, y * m + cy)
        return map_coordinates(img, [yi, xi], order=1, mode="constant", cval=0.0)

    # sample at least twice per kernel-image pixel, or fine structure aliases
    sub = min(64, max(_SUB, int(math.ceil(2.0 * m / s))))
    k = _sampled(r, s, prof, sub)
    # core width from the area above half maximum
    area = float((img >= 0.5 * img.max()).sum()) / m ** 2
    sig = 2.0 * math.sqrt(area / math.pi) * _FWHM_TO_SIGMA
    return PSF(k, sig, f"measured PSF {path.name}", s)


def deposit(grid: Tensor, px: Tensor, py: Tensor, weight: Tensor,
            oversample: int, pad: int) -> None:
    """Add rays at detector pixel positions ``(px, py)`` to the padded fine grid.

    ``grid`` is (rows, cols) = (Y, X) fine cells including ``pad`` cells on each
    side. Bilinear sharing between the four nearest cells conserves both the
    weight and its centroid. Cells outside the grid are dropped.
    """
    H, W = grid.shape
    u = (px + 0.5) * oversample - 0.5 + pad
    v = (py + 0.5) * oversample - 0.5 + pad
    keep = (u > -1) & (u < W) & (v > -1) & (v < H)
    if not bool(keep.any()):
        return
    u, v, w = u[keep], v[keep], weight[keep]
    u0, v0 = u.floor(), v.floor()
    fu, fv = u - u0, v - v0
    u0, v0 = u0.long(), v0.long()
    flat = grid.view(-1)
    for du, wu in ((0, 1 - fu), (1, fu)):
        for dv, wv in ((0, 1 - fv), (1, fv)):
            cu, cv = u0 + du, v0 + dv
            m = (cu >= 0) & (cu < W) & (cv >= 0) & (cv < H)
            flat.index_add_(0, (cv * W + cu)[m], (w * wu * wv)[m].to(flat.dtype))


def convolve_bin(grid: Tensor, psf: PSF, oversample: int, pad: int,
                 n_pix: tuple[int, int], tile: int = 256) -> Tensor:
    """PSF-convolve the padded fine grid and sum it into (Ny, Nx) pixels.

    The convolution runs in double precision, tile by tile (overlap-add), only
    over tiles that hold signal. Round-off is then ~1e-16 of the local signal,
    so no threshold is needed: faint spots are kept in full and empty regions
    stay exactly zero.
    """
    from scipy.fft import next_fast_len

    Nx, Ny = n_pix
    s = oversample
    k = torch.as_tensor(psf.kernel, dtype=torch.float64, device=grid.device)
    kh, kw = k.shape
    H, W = grid.shape
    T = max(int(tile), 2 * max(kh, kw))
    size = (next_fast_len(T + kh - 1, real=True), next_fast_len(T + kw - 1, real=True))
    spectrum = torch.fft.rfft2(k, s=size)
    full = torch.zeros(H + kh - 1, W + kw - 1, dtype=torch.float64, device=grid.device)
    # which tiles hold signal, found in one pass (and one device synchronisation)
    rows = [grid[y0:y0 + T] != 0 for y0 in range(0, H, T)]
    occupied = torch.stack([torch.stack([b[:, x0:x0 + T].any() for x0 in range(0, W, T)])
                            for b in rows])
    for iy, ix in torch.nonzero(occupied).tolist():
        y0, x0 = iy * T, ix * T
        block = grid[y0:y0 + T, x0:x0 + T]
        conv = torch.fft.irfft2(
            torch.fft.rfft2(block.double(), s=size) * spectrum, s=size)
        h, w = block.shape[0] + kh - 1, block.shape[1] + kw - 1
        full[y0:y0 + h, x0:x0 + w] += conv[:h, :w]
    r0, c0 = kh // 2 + pad, kw // 2 + pad
    cut = full[r0:r0 + Ny * s, c0:c0 + Nx * s]
    return cut.reshape(Ny, s, Nx, s).sum(dim=(1, 3)).clamp_min(0.0)
