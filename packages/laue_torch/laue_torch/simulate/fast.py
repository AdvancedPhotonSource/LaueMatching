"""Shared mode: render many frames at once from one precomputed setup.

``SharedRenderer`` takes a :class:`~laue_torch.simulate.Simulator` (detector,
spectrum, sample, materials, PSF) and renders batches of frames whose crystals
differ. What is the same for every frame (reflection lists, structure factors,
attenuation, PSF, fixed background, detector pattern) is computed once and kept
on the device; the rays of all grains of all frames in a batch go through the
physics together.

The per-ray physics is the engine's own (``Simulator._depth_and_project``,
``_parallax_shift``, ``_ray_signal``, ``_rows``, ``_tables``). What differs from
:meth:`Simulator.run` is how rays are chosen: each (grain, reflection) pair gets
its own number of sub-rays, set by the spot size estimated from a linearisation
(``samples_per_resolution_element`` per resolution element), and the sub-rays are
a quasi-random lattice seeded from (frame seed, grain, hkl). A frame therefore
does not depend on the batch it is rendered in, but it is not bit-identical to
the same frame from ``Simulator.run``: the two agree statistically.

Supported per crystal: orientation, spread, strain, strain_sigma, weight,
depth_um, position_um, extinction, tds. ``bend`` and ``orientation_list`` need
independent mode.
"""

from __future__ import annotations

import copy
import math
import types
from typing import Optional

import numpy as np
import torch
from torch import Tensor
from torch.nn import functional as F

from ..geometry import HC_KEV_NM, project_to_detector, reciprocal_matrix, strain_to_B, voigt_to_symmetric
from .config import DEFAULT_PEAK_ADU, resolve_config, resolve_crystal
from .detector import apply_noise, background, pixel_mask
from .engine import (_FAR, _NCOL, _NEAR, _S, _S_BACKGROUND, _S_CRYSTAL, _S_FRAME, _SREC, _W, _W2,
                     _pick, _stream, Simulator)
from .extinction import Extinction, polarization_shares
from .psf import convolve_bin
from .sampling import CrystalSpec
from .tds import TDS

__all__ = ["SharedRenderer"]

_FWHM_TO_SIGMA = 1.0 / (2.0 * math.sqrt(2.0 * math.log(2.0)))
# quasi-random dimensions of a sub-ray
_ORI, _DEPTH, _XY, _DIV, _STRAIN, _PAR, _NODE_Q = slice(0, 3), 3, slice(4, 6), slice(6, 8), slice(8, 14), 14, slice(15, 18)
_NDIM = 18
_SOBOL_SEED = 29          # scramble with the most even two-dimensional projections
                          # of seeds 1-39 (tests check every pair)
_PILOT = 1024                       # rays used to measure how many of a spot's rays count
_M30, _M27, _M31 = (1 << 34) - 1, (1 << 37) - 1, (1 << 33) - 1
_K1, _K2, _K3 = 0x1E3779B97F4A7C15, 0x3F58476D1CE4E5B9, 0x14D049BB133111EB


def _mix(x: Tensor) -> Tensor:
    """splitmix64 finaliser on int64 tensors (wrapping arithmetic)."""
    x = (x ^ ((x >> 30) & _M30)) * -4658895280553007687
    x = (x ^ ((x >> 27) & _M27)) * -7723592293110705685
    return x ^ ((x >> 31) & _M31)


def _signed(x: int) -> int:
    """``x`` modulo 2**64 as a signed 64-bit integer."""
    x &= (1 << 64) - 1
    return x - (1 << 64) if x >= (1 << 63) else x


_DIM_OFFSET = tuple(_signed(_K3 * (d + 1)) for d in range(_NDIM))


def _uniform(keys: Tensor) -> Tensor:
    return ((_mix(keys) >> 11) & ((1 << 53) - 1)).double() * 2.0 ** -53


def _rotate(v: Tensor, r: Tensor) -> Tensor:
    """Rotate vectors ``v`` by rotation vectors ``r`` (axis-angle)."""
    th = (r * r).sum(-1, keepdim=True).add(1e-30).sqrt()
    k = r / th
    c, s = torch.cos(th), torch.sin(th)
    return v * c + torch.linalg.cross(k, v) * s + k * (k * v).sum(-1, keepdim=True) * (1.0 - c)


def _matvec(m: Tensor, v: Tensor) -> Tensor:
    return torch.einsum("nij,nj->ni", m, v)


def _sym3_inverse(g: Tensor) -> Tensor:
    """Inverse of symmetric 3x3 matrices (n, 3, 3), by cofactors (fast on a GPU)."""
    a, b, c, d, e, f = g[:, 0, 0], g[:, 0, 1], g[:, 0, 2], g[:, 1, 1], g[:, 1, 2], g[:, 2, 2]
    A, B, C = d * f - e * e, c * e - b * f, b * e - c * d
    D, E, G = a * f - c * c, b * c - a * e, a * d - b * b
    det = a * A + b * B + c * C
    return torch.stack([A, B, C, B, D, E, C, E, G], dim=1).reshape(-1, 3, 3) / det[:, None, None]


class _Blur:
    """PSF convolution of a batch of fine grids, then summing into pixels."""

    def __init__(self, psf, oversample: int, pad: int, n_pix, device):
        k = np.asarray(psf.kernel, dtype=np.float64)
        u, s, vt = np.linalg.svd(k)
        keep = int((s > 1e-7 * s[0]).sum())
        self.os, self.pad, self.n_pix, self.psf = oversample, pad, n_pix, psf
        self.sep = None
        if keep <= 4:
            # a Gaussian or a sum of two is a few row/column filter pairs
            # each filter is folded with the pixel's `oversample` cells and run with
            # that stride, so convolving and summing into pixels is one pass
            box = np.ones(oversample)
            fold = lambda v: torch.as_tensor(np.convolve(v[::-1], box), dtype=torch.float32, device=device)
            self.sep = [(fold(u[:, i] * s[i]), fold(vt[i])) for i in range(keep)]
        self.kernel = torch.as_tensor(k, dtype=torch.float64, device=device)

    def __call__(self, grid: Tensor) -> Tensor:
        return self.apply(grid)

    def apply(self, grid: Tensor, force_filters: bool = False) -> Tensor:
        """``force_filters`` runs the GPU's filter path on a CPU (used by tests)."""
        Nx, Ny = self.n_pix
        s, p = self.os, self.pad
        B = grid.shape[0]
        out = torch.empty(B, Ny, Nx, dtype=torch.float32, device=grid.device)
        if grid.device.type == "cpu" and not force_filters:   # long filters are slow on a CPU: FFT
            for i in range(B):
                out[i] = convolve_bin(grid[i].float(), self.psf, s, p, self.n_pix)
            return out
        kh, kw = self.kernel.shape
        for i in range(B):                                    # one frame at a time bounds the memory
            if self.sep is not None:
                y0, x0 = p - kh // 2, p - kw // 2
                x = grid[i, y0:y0 + (Ny - 1) * s + kh + s - 1, x0:x0 + (Nx - 1) * s + kw + s - 1]
                x = x.float()[None, None]
                acc = None
                for col, row in self.sep:
                    y = F.conv2d(x, row.view(1, 1, 1, -1), stride=(1, s))
                    y = F.conv2d(y, col.view(1, 1, -1, 1), stride=(s, 1))
                    acc = y if acc is None else acc + y
                out[i] = acc[0, 0].clamp_min(0.0)
            else:
                size = (grid.shape[1] + kh - 1, grid.shape[2] + kw - 1)
                full = torch.fft.irfft2(torch.fft.rfft2(grid[i].double(), s=size)
                                        * torch.fft.rfft2(self.kernel, s=size), s=size)
                cut = full[kh // 2 + p:kh // 2 + p + Ny * s, kw // 2 + p:kw // 2 + p + Nx * s]
                out[i] = cut.reshape(Ny, s, Nx, s).sum(dim=(1, 3)).clamp_min(0.0).float()
        return out


class _FrameVariance:
    """Background variance of one frame, evaluated only where the tables ask."""

    def __init__(self, fixed: np.ndarray, constant: float, mult: Optional[np.ndarray]):
        self.fixed, self.constant, self.mult = fixed, constant, mult

    def __getitem__(self, index):
        v = self.fixed[index] + self.constant
        return v if self.mult is None else v * self.mult[index]


def _deposit(grid: Tensor, frame: Tensor, px: Tensor, py: Tensor, w: Tensor, os_: int, pad: int) -> None:
    """``psf.deposit`` onto a stack of grids, one per frame."""
    _, H, W = grid.shape
    u = (px + 0.5) * os_ - 0.5 + pad
    v = (py + 0.5) * os_ - 0.5 + pad
    keep = (u > -1) & (u < W) & (v > -1) & (v < H)
    u, v, w, frame = u[keep], v[keep], w[keep], frame[keep]
    u0, v0 = u.floor(), v.floor()
    fu, fv = u - u0, v - v0
    u0, v0 = u0.long(), v0.long()
    flat = grid.view(-1)
    base = frame * (H * W)
    for du, wu in ((0, 1 - fu), (1, fu)):
        for dv, wv in ((0, 1 - fv), (1, fv)):
            cu, cv = u0 + du, v0 + dv
            m = (cu >= 0) & (cu < W) & (cv >= 0) & (cv < H)
            flat.index_add_(0, (base + cv * W + cu)[m], (w * wu * wv)[m].to(flat.dtype))


class SharedRenderer:
    """Render batches of frames that share the detector, beam, sample and materials.

    >>> r = SharedRenderer(Simulator(cfg, device="cuda"))
    >>> out = r.render([{"seed": 1, "crystals": [...]}, {"seed": 2, "crystals": [...]}])
    >>> out["images"]["image"]          # (2, rows, cols) tensor on the device
    >>> out["frames"][0]["spots"]       # the same table Simulator.run gives
    """

    def __init__(self, sim: Simulator, chunk_rays: Optional[int] = None):
        self.sim = sim
        self.device = torch.device(sim.device)
        self.cfg = resolve_config(sim.cfg, base_dir=sim.base)
        det = sim.det
        self.chunk = int(chunk_rays or (4_000_000 if self.device.type == "cuda"
                                        else self.cfg["sampling"]["chunk_rays"]))
        self.blur = _Blur(sim.psf, sim.oversample, sim.pad, det.n_pix, self.device)
        t_psf, t_os, t_pad = sim.tds_raster()
        self.blur_tds = _Blur(t_psf, t_os, t_pad, det.n_pix, self.device)
        self.mask = pixel_mask(det)
        self.mask_dev = self.mask.to(self.device)
        self._materials: dict = {}
        self._sobol = None                    # scrambled Sobol points shared by all spots
        # the background parts that do not change from frame to frame
        bg = copy.deepcopy(self.cfg["background"])
        self.smooth = bg.pop("smooth_random")
        bg["smooth_random"], bg["constant_adu"] = None, 0.0
        fluo = bg["fluorescence"]
        if fluo is not None and not fluo.get("material"):
            listed = self.cfg["crystals"]
            fluo["material"] = listed[0]["material"] if listed else next(iter(self.cfg["materials"]))
        adu, var = background(bg, det, sim.atten, sim.spectrum.mean_energy,
                              float(self.cfg["beam"]["polarization_horizontal_fraction"]), sim.base,
                              torch.Generator(), sample_exit=sim._fluorescence_exit(dict(self.cfg, background=bg)),
                              front=sim._front())
        self.bg_adu = adu.to(self.device)
        self.bg_var = var.to(self.device)
        self.bg_var_np = var.numpy()

    def _points(self, n: int) -> Tensor:
        """The first ``n`` (or more) points of one scrambled Sobol sequence in
        ``_NDIM`` dimensions. Every spot uses its first ``n_pair`` points with
        its own random shift modulo 1 in each dimension."""
        if self._sobol is None or len(self._sobol) < n:
            size = 1 << max(10, int(math.ceil(math.log2(max(n, 2)))))
            engine = torch.quasirandom.SobolEngine(_NDIM, scramble=True, seed=_SOBOL_SEED)
            self._sobol = engine.draw(size, dtype=torch.float64).to(self.device)
        return self._sobol

    # ── per material ────────────────────────────────────────────────────────

    def _material(self, name: str, e_need: float) -> dict:
        phase = self.sim.phase(name)
        e = math.ceil(e_need * 20.0) / 20.0
        key = (name, e)
        if key not in self._materials:
            hkls = phase.hkls(e)
            table, e0, de = phase.f2_table(hkls, self.sim.spectrum.e_min, self.sim.spectrum.e_max)
            B0 = reciprocal_matrix(torch.tensor(phase.lattice_nm, dtype=torch.float64, device=self.device),
                                   phase.sg_num)
            h = hkls.to(self.device, torch.float64)
            self._materials[key] = dict(phase=phase, hkls_np=hkls.numpy(), h=h, g0=h @ B0.T, B0=B0,
                                        f2=(table.to(self.device), e0, de))
            while len(self._materials) > 8:
                self._materials.pop(next(iter(self._materials)))
        return self._materials[key]

    # ── grains ──────────────────────────────────────────────────────────────

    def _grains(self, frames: list) -> list:
        out = []
        for f, fr in enumerate(frames):
            for ci, c in enumerate(fr["crystals"]):
                cc = resolve_crystal(c, self.cfg["materials"], ci)
                if cc["bend"] is not None or cc["orientation_list"] is not None:
                    raise ValueError("shared mode renders crystals with spread, strain and depth; "
                                     "bend and orientation_list need independent mode")
                rng = np.random.default_rng(_stream(fr["seed"], _S_CRYSTAL, ci))
                spec = CrystalSpec(cc, self.cfg["beam"], self.sim._depth_range(cc), self.sim.base, rng)
                if (cc["extinction"] is not None or cc["tds"] is not None) and not \
                        self.sim.phase(cc["material"]).has_basis:
                    raise ValueError(f"crystals[{ci}].extinction/tds needs a material with atoms")
                out.append(dict(frame=f, ci=ci, seed=int(fr["seed"]), cc=cc, spec=spec,
                                material=cc["material"]))
        return out

    def _grain_tensors(self, grains: list, phase) -> dict:
        dev = self.device
        t = lambda a, dtype=torch.float64: torch.as_tensor(np.asarray(a), dtype=dtype, device=dev)
        zero6 = np.zeros(6)
        L = np.stack([g["spec"].spread_L if g["spec"].spread_L is not None else np.zeros((3, 3))
                      for g in grains])
        ext = np.full((len(grains), 4), -1.0)          # block, eta, path, bragg
        for i, g in enumerate(grains):
            e = g["cc"]["extinction"]
            if e is not None:
                x = Extinction(e, phase.volume_A3, g["spec"].spread_L, 0.5)
                ext[i] = [x.block or -1.0, x.eta or -1.0, x.path or -1.0, float(x.kind == "bragg")]
        return dict(
            frame=t([g["frame"] for g in grains], torch.long),
            U0=t(np.stack([g["spec"].U0 for g in grains])), L=t(L),
            crystal_frame=t([g["spec"].spread_frame == "crystal" for g in grains], torch.bool),
            smean=t(np.stack([zero6 if g["spec"].strain is None else g["spec"].strain for g in grains])),
            ssig=t(np.stack([zero6 if g["spec"].strain_sigma is None else g["spec"].strain_sigma
                             for g in grains])),
            weight=t([g["cc"]["weight"] for g in grains]),
            z0=t([g["spec"].depth[0] for g in grains]),
            len=t([g["spec"].depth[1] - g["spec"].depth[0] for g in grains]),
            pos=t(np.stack([g["cc"]["position_um"] for g in grains])),
            key=t([(g["seed"] * 1_000_003 + g["ci"] * 7919 + 17) % (1 << 62) for g in grains], torch.long),
            ext=t(ext), has_ext=bool((ext[:, :2] > 0).any()),
        )

    def _beam(self):
        b = self.cfg["beam"]
        dev = self.device
        size = torch.tensor(b["size_um"], dtype=torch.float64, device=dev)
        div = torch.tensor(b["divergence_mrad"], dtype=torch.float64, device=dev) * 1e-3 * _FWHM_TO_SIGMA
        return size, b["profile"] == "gaussian", div

    def _margins(self, G: dict) -> tuple:
        """Per grain: how far (radians) its rays can differ from the nominal ones."""
        det = self.sim.det
        size, gaussian, div = self._beam()
        s_max = torch.linalg.matrix_norm(G["L"], ord=2)
        d_ori = 4.0 * math.sqrt(3.0) * s_max
        d_strain = 8.0 * G["ssig"].sum(1)
        d_div = 4.0 * math.sqrt(2.0) * float(div.max())
        reach = float(size.max()) * (4.0 * _FWHM_TO_SIGMA * math.sqrt(2.0) if gaussian else 0.75)
        normal = self.sim.normal
        tilt = 0.0 if normal is None else float(normal[:2].norm() / -normal[2])
        dist = float(det.P[2])
        off = (reach * (1.0 + tilt) + (G["z0"] + G["len"]).abs() + G["pos"].norm(dim=1)) * 1e-6
        d_src = torch.arcsin((off / (dist - off).clamp_min(1e-9)).clamp(max=1.0))
        d_edge = (self.sim.pad / self.sim.oversample + 2) * max(det.px_m) / dist
        if self.cfg["detector"]["parallax"]:
            d_edge += 5.0 * det.sensor_um * 1e-6 / dist
        return d_ori, d_strain, d_div, d_src, d_edge

    # ── which (grain, reflection) pairs, and how many rays each ─────────────

    def _pairs(self, M: dict, G: dict) -> tuple[Tensor, Tensor]:
        sim = self.sim
        axis, half = sim.det.bounding_cone()
        d_ori, d_strain, d_div, d_src, d_edge = self._margins(G)
        cone = half + 2.0 * (d_ori + d_strain) + 3.0 * d_div + d_src + d_edge + 1e-4
        window = d_ori + d_strain + d_div + 1e-4
        e_lo, e_hi = sim.spectrum.e_min, sim.spectrum.e_max
        Bm = strain_to_B(M["B0"], G["smean"], "voigt")
        UB = G["U0"] @ Bm
        pg, ph = [], []
        step = max(1, 400_000 // max(1, len(M["h"])))
        for a in range(0, UB.shape[0], step):
            q = torch.einsum("gij,hj->ghi", UB[a:a + step], M["h"])
            qlen = q.norm(dim=-1)
            qz = q[..., 2] / qlen
            theta = torch.arcsin((-qz).clamp(-1, 1))
            kf = -2.0 * qz[..., None] * q / qlen[..., None]
            kf[..., 2] += 1.0
            ang = torch.arccos((kf @ axis).clamp(-1, 1))
            k = HC_KEV_NM * qlen / (4.0 * math.pi)
            w = window[a:a + step, None]
            ds = d_strain[a:a + step, None]
            t_hi = (theta + w).clamp(max=math.pi / 2)
            t_lo = theta - w
            low = k * (1 - ds) / torch.sin(t_hi).clamp_min(1e-12)
            high = torch.where(t_lo > 0, k * (1 + ds) / torch.sin(t_lo).clamp_min(1e-12),
                               torch.full_like(k, float("inf")))
            ok = (t_hi > 0) & (ang <= cone[a:a + step, None]) & (low <= e_hi) & (high >= e_lo)
            g, h = torch.nonzero(ok, as_tuple=True)
            pg.append(g + a)
            ph.append(h)
        return torch.cat(pg), torch.cat(ph)

    def _linearise(self, M: dict, G: dict, pg: Tensor, ph: Tensor) -> tuple:
        """Nominal position and the spot's spread (detector covariance, energy)
        from one-sigma steps of every source of broadening."""
        sim, det = self.sim, self.sim.det
        size, gaussian, div = self._beam()
        U = G["U0"][pg]
        g0 = M["g0"][ph]
        v = g0 - _matvec(voigt_to_symmetric(G["smean"][pg]), g0)
        q0 = _matvec(U, v)

        def ray(q, src_um, rd=None):
            qlen = q.norm(dim=-1)
            sin_t = -q[:, 2] / qlen
            qh = q / qlen[:, None]
            kf = -2.0 * qh[:, 2:3] * qh
            kf[:, 2] += 1.0
            if rd is not None:                     # q is in the tilted beam's frame
                kf = _rotate(kf, rd)
            px, py, z, _ = project_to_detector(kf, det.R_mat, det.P, det.px_m, det.n_pix, src_um * 1e-6)
            E = HC_KEV_NM * qlen / (4 * math.pi * sin_t.clamp_min(1e-12))
            return px, py, E, (z > 1e-9) & (sin_t > 1e-6)

        pos = G["pos"][pg]
        nx, ny, nE, good = ray(q0, pos)
        mid = pos.clone()
        mid[:, 2] = mid[:, 2] + G["z0"][pg] + 0.5 * G["len"][pg]
        x0, y0, E0, _ = ray(q0, mid)
        cxx = torch.zeros_like(x0)
        cyy, cxy, vE = cxx.clone(), cxx.clone(), cxx.clone()

        def add(q, src, rd=None):
            nonlocal cxx, cyy, cxy, vE
            px, py, E, _ = ray(q, src, rd)
            dx, dy = px - x0, py - y0
            cxx, cyy, cxy, vE = cxx + dx * dx, cyy + dy * dy, cxy + dx * dy, vE + (E - E0) ** 2

        L = G["L"][pg]
        cf = G["crystal_frame"][pg]
        if bool((L != 0).any()):
            for k in range(3):
                r = L[:, :, k]
                r = torch.where(cf[:, None], _matvec(U, r), r)       # crystal-frame axis seen in the lab
                add(_rotate(q0, r), mid)
        ssig = G["ssig"][pg]
        if bool((ssig != 0).any()):
            for k in range(6):
                e = torch.zeros_like(ssig)
                e[:, k] = ssig[:, k]
                add(q0 - _matvec(U, _matvec(voigt_to_symmetric(e), g0)), mid)
        if bool((G["len"] > 0).any()):
            d = mid.clone()
            d[:, 2] = d[:, 2] + G["len"][pg] / math.sqrt(12.0)
            add(q0, d)
        for k in (0, 1):
            if float(size[k]) > 0:
                d = mid.clone()
                d[:, k] = d[:, k] + size[k] * (_FWHM_TO_SIGMA if gaussian else 1 / math.sqrt(12.0))
                add(q0, d)
        for k in (0, 1):
            if float(div[k]) > 0:
                r = torch.zeros_like(q0)
                r[:, 1 - k] = div[k]
                add(_rotate(q0, -r), mid, r)
        nom = torch.stack([nx, ny, nE], dim=1)
        nom = torch.where(good[:, None], nom, torch.full_like(nom, float("nan")))
        return x0, y0, E0, good, cxx, cyy, cxy, vE, nom

    def _allocate(self, M: dict, G: dict, pg: Tensor, ph: Tensor) -> tuple:
        sim = self.sim
        smp = self.cfg["sampling"]
        parts = [self._linearise(M, G, pg[a:a + 200_000], ph[a:a + 200_000])
                 for a in range(0, len(pg), 200_000)]
        x0, y0, E0, good, cxx, cyy, cxy, vE, nom = (torch.cat([p[i] for p in parts]) for i in range(9))
        Nx, Ny = sim.det.n_pix
        margin = sim.pad / sim.oversample + 3
        if self.cfg["detector"]["parallax"]:
            margin += 5.0 * sim.det.sensor_um / min(sim.det.px_um)
        rx, ry, rE = 4.5 * cxx.sqrt() + margin, 4.5 * cyy.sqrt() + margin, 4.5 * vE.sqrt() + 2e-3 * E0
        keep = (good & (x0 + rx > -0.5) & (x0 - rx < Nx - 0.5) & (y0 + ry > -0.5) & (y0 - ry < Ny - 0.5)
                & (E0 + rE >= sim.spectrum.e_min) & (E0 - rE <= sim.spectrum.e_max))
        s2 = sim.psf.sigma_px ** 2 + 1.0 / 12.0
        half = 0.5 * (cxx + cyy)
        diff = torch.sqrt((0.5 * (cxx - cyy)) ** 2 + cxy ** 2)
        area = torch.sqrt((1 + (half + diff) / s2) * (1 + (half - diff).clamp_min(0) / s2))
        if smp["n_samples"] != "auto":
            n = torch.full_like(pg, int(smp["n_samples"]))
        else:
            k = float(smp["samples_per_resolution_element"])
            # a spot cut by the edge of the band only keeps the rays inside it
            sE = vE.sqrt().clamp_min(1e-9) * math.sqrt(2.0)
            inside = 0.5 * (torch.erf((sim.spectrum.e_max - E0) / sE) - torch.erf((sim.spectrum.e_min - E0) / sE))
            n = torch.ceil(k * area / inside.clamp(0.05, 1.0))
            n = n.clamp(min=float(smp["min_samples"]), max=float(smp["max_samples"])).long()
        _, _, div = self._beam()
        size, _, _ = self._beam()
        if not (bool((size > 0).any()) or bool((div > 0).any()) or self.cfg["detector"]["parallax"]):
            point = ((G["L"] == 0).all(2).all(1) & (G["ssig"] == 0).all(1) & (G["len"] <= 0))[pg]
            n = torch.where(point, torch.ones_like(n), n)
        want = None                                # effective rays each spot needs
        if smp["n_samples"] == "auto":
            want = float(smp["samples_per_resolution_element"]) * area
            # spots whose rays are not all equally useful: cut by the band, or any
            # shape other than a flat band
            flat = np.ptp(sim.spectrum.flux) < 1e-9
            inside = torch.ones_like(area) if flat else torch.zeros_like(area)
            if flat:
                sE = vE.sqrt().clamp_min(1e-9) * math.sqrt(2.0)
                inside = 0.5 * (torch.erf((sim.spectrum.e_max - E0) / sE) - torch.erf((sim.spectrum.e_min - E0) / sE))
            pilot = (inside < 0.98) & (n > 1)
            want = torch.where(pilot, want, torch.full_like(want, -1.0))[keep]
        return pg[keep], ph[keep], n[keep], nom[keep], want

    def _refine(self, M: dict, G: dict, pg: Tensor, ph: Tensor, n: Tensor, want: Tensor) -> Tensor:
        """Measure, with a few rays, how many of each doubtful spot's rays count
        (inside the band, weighted by the spectrum) and give it enough of them:
        the engine's criterion, ``n_eff = (sum w)^2 / sum w^2 >= k * area``."""
        smp = self.cfg["sampling"]
        idx = torch.nonzero(want > 0).reshape(-1)
        if idx.numel() == 0:
            return n
        top = int(smp["max_samples"])
        m = min(_PILOT, top)
        raster = (self.sim.oversample, self.sim.pad)

        def probe(which, rays):
            acc = torch.zeros(which.numel(), _NCOL, dtype=torch.float64, device=self.device)
            self._trace(M, G, pg[which], ph[which], torch.full_like(which, rays), None, None, raster, acc)
            hits = torch.where(acc[:, _W2] > 0, acc[:, _W] ** 2 / acc[:, _W2].clamp_min(1e-300),
                               torch.zeros_like(acc[:, _W]))
            return acc, hits

        acc, hits = probe(idx, m)
        eff = hits / m
        # too few useful rays to judge (a very narrow band): look again, harder
        thin = torch.nonzero(hits < 20).reshape(-1)
        big = min(64 * _PILOT, top)
        if thin.numel() and big > m:
            acc2, hits2 = probe(idx[thin], big)
            acc[thin] = acc2
            eff[thin] = hits2 / big
        # a spot that carries at least 2 % of its grain's brightest (the engine's
        # own "strong") gets whatever it needs; a weak one, or one the pilot did
        # not hit at all, at most fifty times the plain count (the density check
        # reports any strong spot that stays short)
        grain = pg[idx]
        top_w = torch.zeros(len(G["frame"]), dtype=torch.float64, device=self.device).scatter_reduce(
            0, grain, acc[:, _W], reduce="amax")
        strong = (acc[:, _W] > 0) & (acc[:, _W] >= 0.02 * top_w[grain])
        need = want[idx] / torch.where(strong, eff.clamp_min(1e-4), eff.clamp_min(0.02))
        out = n.clone()
        out[idx] = torch.ceil(need).clamp(min=float(smp["min_samples"]), max=float(top)).long()
        return out

    # ── tracing ─────────────────────────────────────────────────────────────

    def _trace(self, M: dict, G: dict, pg: Tensor, ph: Tensor, n: Tensor, grid_s: Tensor,
               grid_q: Optional[Tensor], raster: tuple, acc: Optional[Tensor],
               tds: Optional[dict] = None) -> Tensor:
        """The signal goes onto ``grid_s`` and its shot-noise variance onto
        ``grid_q`` (``raster`` = oversample, pad of both); with ``grid_s`` None
        only the accumulator is filled."""
        """Trace ``n[p]`` rays of every pair ``p``; deposit and accumulate."""
        sim, det, dev = self.sim, self.sim.det, self.device
        phase = M["phase"]
        Nx, Ny = det.n_pix
        cfg = self.cfg
        energy_resp = cfg["detector"]["response"] == "energy"
        e_ref = float(cfg["detector"]["reference_energy_keV"])
        pol_h = float(cfg["beam"]["polarization_horizontal_fraction"])
        parallax = bool(cfg["detector"]["parallax"])
        size, gaussian, div = self._beam()
        e_lo, e_hi = sim.spectrum.e_min, sim.spectrum.e_max
        margin = sim.pad / sim.oversample
        table, e0, de = M["f2"]
        hk = torch.as_tensor(M["hkls_np"], dtype=torch.long, device=dev)[ph]
        pair_key = _mix(G["key"][pg] + _K1 * ((hk[:, 0] + 512) + 1024 * (hk[:, 1] + 512) + 1048576 * (hk[:, 2] + 512))
                        + (0 if tds is None else _K2))
        photons = torch.zeros((), dtype=torch.float64, device=dev)
        photons_pair = torch.zeros(len(pg), dtype=torch.float64, device=dev)
        total = torch.cumsum(n, 0)
        starts = total - n
        sobol = self._points(int(n.max()) if len(n) else 1)
        base_c = G["weight"] / phase.volume_A3 ** 2
        n_all = int(total[-1]) if len(n) else 0
        for lo in range(0, n_all, self.chunk):
            hi = min(lo + self.chunk, n_all)
            idx = torch.arange(lo, hi, device=dev)
            p = torch.searchsorted(total, idx, right=True)
            j = idx - starts[p]
            g, row = pg[p], ph[p]
            key = pair_key[p]

            def uni(d):
                return torch.remainder(sobol[j, d] + _uniform(key + _DIM_OFFSET[d]), 1.0).clamp(1e-7, 1 - 1e-7)

            def normal(dims):
                return torch.stack([torch.special.ndtri(uni(d)) for d in dims], dim=1).clamp(-4.0, 4.0)

            g0 = M["g0"][row]
            if bool((G["ssig"] != 0).any()):
                eps = G["smean"][g] + normal(range(8, 14)) * G["ssig"][g]
                v = g0 - _matvec(voigt_to_symmetric(eps), g0)
            elif bool((G["smean"] != 0).any()):
                v = g0 - _matvec(voigt_to_symmetric(G["smean"][g]), g0)
            else:
                v = g0
            quad = None
            if tds is not None:
                u1, u2, u3 = uni(15), uni(16), uni(17)
                z = 2.0 * u2 - 1.0
                phi = 2.0 * math.pi * u3
                s = torch.sqrt((1.0 - z * z).clamp_min(0))
                nh = torch.stack([s * torch.cos(phi), s * torch.sin(phi), z], dim=1)
                v = v + nh * (u1 * tds["q_cut"][g])[:, None]
                gamma = torch.einsum("nijkl,nj,nl->nik", tds["C4"][tds["slot"][g]], nh, nh) \
                    if tds["C4"].shape[0] > 1 else torch.einsum("ijkl,nj,nl->nik", tds["C4"][0], nh, nh)
                quad = torch.einsum("ni,nij,nj->n", v, _sym3_inverse(gamma), v) * tds["amp"][g]
            q = v
            L = G["L"][g]
            r = _matvec(L, normal(range(0, 3))) if bool((G["L"] != 0).any()) else None
            cf = G["crystal_frame"][g]
            if r is not None and bool(cf.any()):
                q = torch.where(cf[:, None], _rotate(q, r), q)
            q = _matvec(G["U0"][g], q)
            if r is not None:
                q = torch.where(cf[:, None], q, _rotate(q, r))
            rd = None
            if bool((div > 0).any()):
                th = normal(range(6, 8)) * div
                rd = torch.stack([-th[:, 1], th[:, 0], torch.zeros_like(th[:, 0])], dim=1)
                q = _rotate(q, -rd)                               # into the ray's own frame
            qlen = q.norm(dim=-1)
            sin_t = -q[:, 2] / qlen
            E = HC_KEV_NM * qlen / (4.0 * math.pi * sin_t.clamp_min(1e-12))
            ok = torch.nonzero((sin_t > 1e-6) & (E >= e_lo) & (E <= e_hi)).reshape(-1)
            if ok.numel() == 0:
                continue
            q, qlen, sin_t, E, p, g, row, j, key = (a[ok] for a in (q, qlen, sin_t, E, p, g, row, j, key))
            if quad is not None:
                quad = quad[ok]
            qh = q / qlen[:, None]
            kf = -2.0 * qh[:, 2:3] * qh
            kf[:, 2] += 1.0
            if rd is not None:
                kf = _rotate(kf, rd[ok])
            xy = torch.zeros(len(E), 2, dtype=torch.float64, device=dev)
            if bool((size > 0).any()):
                xy = (normal(range(4, 6)) * size * _FWHM_TO_SIGMA if gaussian
                      else torch.stack([uni(4) - 0.5, uni(5) - 0.5], dim=1) * size)
            px, py, zdet, path, path_w = sim._depth_and_project(
                phase, kf, E, uni(_DEPTH), xy, G["z0"][g], G["len"][g], False, G["pos"][g])
            ok = torch.nonzero((zdet > 1e-6) & (path > 0) & (path_w > 0)
                               & ((px - 0.5 * Nx).abs() < _FAR * Nx)
                               & ((py - 0.5 * Ny).abs() < _FAR * Ny)).reshape(-1)
            if ok.numel() == 0:
                continue
            kf, E, sin_t, p, g, row, j, key, px, py, zdet, path, path_w = (
                a[ok] for a in (kf, E, sin_t, p, g, row, j, key, px, py, zdet, path, path_w))
            eff = det.efficiency(E, zdet)
            if parallax:
                px, py = sim._parallax_shift(kf, E, zdet, uni(_PAR), px, py)
            F2 = _pick(table, row, E, e0, de)
            ext_f = torch.ones_like(E)
            F2_eff = F2
            if tds is not None:
                F2_eff = F2 * quad[ok]
            elif G["has_ext"]:
                x = G["ext"][g]
                hit = torch.nonzero((x[:, 0] > 0) | (x[:, 1] > 0)).reshape(-1)
                if hit.numel():
                    from midas_hkls import white_beam_extinction_factor_torch

                    sig, pi_ = polarization_shares(kf[hit], pol_h)
                    ext_f[hit] = white_beam_extinction_factor_torch(
                        F2[hit], unit_cell_volume_A3=phase.volume_A3, wavelength_A=12.398419739 / E[hit],
                        theta_rad=torch.arcsin(sin_t[hit].clamp(1e-12, 1.0)), sigma_share=sig,
                        pi_share=pi_, block_um=x[hit, 0], mosaic_sigma_rad=x[hit, 1], path_um=x[hit, 2],
                        bragg=x[hit, 3] > 0.5)
            w, sg, var = sim._ray_signal(base_c[g] / n[p].double(), kf, E, sin_t, F2_eff, ext_f, path_w,
                                         path, eff, pol_h, energy_resp, e_ref)
            if grid_s is not None:
                frame = G["frame"][g]
                _deposit(grid_s, frame, px, py, sg, *raster)
                if grid_q is not None:
                    _deposit(grid_q, frame, px, py, var, *raster)
            if tds is not None:
                near = ((px > -0.5 - margin) & (px < Nx - 0.5 + margin)
                        & (py > -0.5 - margin) & (py < Ny - 0.5 + margin))
                photons_pair.index_add_(0, p, w * near)
                continue
            live = torch.nonzero(w > 0).reshape(-1)
            rows = sim._rows(*(a[live] for a in (px, py, w, E, sg, var, ext_f, sin_t, F2)),
                             self.mask_dev, margin)
            acc.index_add_(0, p[live], rows)
        return photons_pair

    # ── thermal diffuse scattering ──────────────────────────────────────────

    def _tds(self, name: str, grains: list, B: int, grid_s: Tensor, grid_q: Optional[Tensor],
             e_pad: float, info: list, warnings: list) -> None:
        sim, dev = self.sim, self.device
        todo = [g for g in grains if g["cc"]["tds"] is not None]
        if not todo:
            return
        phase = sim.phase(name)
        n_lat = len(phase.space_group.lattice_translations())
        models, C4s, slot = [], [], []
        for g in todo:
            m = TDS(g["cc"]["tds"], phase.volume_A3, n_lat, dev)
            for i, c in enumerate(C4s):
                if torch.equal(c, m.C4):
                    slot.append(i)
                    break
            else:
                C4s.append(m.C4)
                slot.append(len(C4s) - 1)
            models.append(m)
        q_max = max(m.q_cut for m in models)
        g_max = 4.0 * math.pi * sim.spectrum.e_max / HC_KEV_NM
        M = self._material(name, sim.spectrum.e_max * (1.0 + e_pad) * (1.0 + q_max / g_max))
        G = self._grain_tensors(todo, phase)
        t = lambda a: torch.as_tensor(np.asarray(a), dtype=torch.float64, device=dev)
        q_cut = t([m.q_cut for m in models])
        axis, half = sim.det.bounding_cone()
        d_ori, d_strain, d_div, d_src, d_edge = self._margins(G)
        cone = half + d_src + d_edge + 1e-4
        d_q = d_ori + d_strain + 2.0 * d_div
        UB = G["U0"] @ strain_to_B(M["B0"], G["smean"], "voigt")
        pg, ph = [], []
        step = max(1, 400_000 // max(1, len(M["h"])))
        for a in range(0, len(todo), step):
            g = torch.einsum("gij,hj->ghi", UB[a:a + step], M["h"])
            gl = g.norm(dim=-1).clamp_min(1e-12)
            rad = 1.05 * (q_cut[a:a + step, None] + gl * d_q[a:a + step, None])
            alpha = torch.where(rad < gl, torch.arcsin((rad / gl).clamp(max=1.0)), torch.full_like(gl, math.pi))
            gh = g / gl[..., None]
            kf0 = -2.0 * gh[..., 2:3] * gh
            kf0[..., 2] += 1.0
            theta = torch.arcsin((-gh[..., 2]).clamp(-1, 1))
            t_hi = (theta + alpha).clamp(max=math.pi / 2)
            t_lo = theta - alpha
            low = HC_KEV_NM * (gl - rad).clamp_min(0) / (4 * math.pi * torch.sin(t_hi).clamp_min(1e-12))
            high = torch.where(t_lo > 0, HC_KEV_NM * (gl + rad) / (4 * math.pi * torch.sin(t_lo).clamp_min(1e-12)),
                               torch.full_like(gl, float("inf")))
            ok = ((t_hi > 0) & (low <= sim.spectrum.e_max) & (high >= sim.spectrum.e_min)
                  & (torch.arccos((kf0 @ axis).clamp(-1, 1)) <= cone[a:a + step, None] + 2.0 * alpha))
            i, h = torch.nonzero(ok, as_tuple=True)
            pg.append(i + a)
            ph.append(h)
        pg, ph = torch.cat(pg), torch.cat(ph)
        rays = t([m.rays for m in models]).long()
        data = dict(q_cut=q_cut, amp=t([m.amp for m in models]), C4=torch.stack(C4s),
                    slot=torch.as_tensor(slot, dtype=torch.long, device=dev))
        _, t_os, t_pad = sim.tds_raster()
        photons = self._trace(M, G, pg, ph, rays[pg], grid_s, grid_q, (t_os, t_pad), None, tds=data)
        per_grain = torch.zeros(len(todo), dtype=torch.float64, device=dev).index_add_(0, pg, photons)
        nodes = torch.bincount(pg, minlength=len(todo))
        for g, m, ph_, nd in zip(todo, models, per_grain.tolist(), nodes.tolist()):
            entry = dict(m.describe(), crystal=g["ci"], nodes=nd, photons_raw=ph_)
            sim._check_tds_amplitude(entry, phase, g["ci"], warnings[g["frame"]])
            info[g["frame"]].append(entry)

    # ── a batch ─────────────────────────────────────────────────────────────

    def render(self, frames: list, noise: bool = True, tables: bool = True) -> dict:
        """Render a batch.

        Each frame is ``{"seed", "crystals", and optionally "peak_counts_adu",
        "constant_adu", "read_noise_adu"}``. Returns ``{"images": {"image",
        "bragg_adu", "tds_adu", "background_adu"}, "frames": [...]}``: the images
        are ``(B, rows, cols)`` tensors on the device, ``frames[i]`` holds the
        spot and peak tables, orientations, intensity scale and saturated pixels.
        """
        with torch.no_grad():
            return self._render(frames, noise, tables)

    def _check_frame(self, fr: dict) -> None:
        """A frame's settings obey the same rules as the config's."""
        if all(fr.get(k) is None for k in ("peak_counts_adu", "constant_adu", "read_noise_adu")):
            return
        cfg = copy.deepcopy({k: v for k, v in self.cfg.items() if k != "_base_dir"})
        cfg["crystals"] = []
        if fr.get("peak_counts_adu") is not None:
            if cfg["exposure"]["scale"] is not None:
                raise ValueError("give only one of exposure.scale (config) and a frame's "
                                 "peak_counts_adu")
            cfg["exposure"]["peak_counts_adu"] = fr["peak_counts_adu"]
        if fr.get("constant_adu") is not None:
            cfg["background"]["constant_adu"] = fr["constant_adu"]
        if fr.get("read_noise_adu") is not None:
            cfg["detector"]["read_noise_adu"] = fr["read_noise_adu"]
        resolve_config(cfg, base_dir=self.sim.base)

    def _render(self, frames, noise, tables):
        sim, det, dev, cfg = self.sim, self.sim.det, self.device, self.cfg
        B = len(frames)
        if B == 0:
            raise ValueError("render needs at least one frame")
        for fr in frames:
            self._check_frame(fr)
        Nx, Ny = det.n_pix
        os_, pad = sim.oversample, sim.pad
        energy_resp = cfg["detector"]["response"] == "energy"
        shape = (B, Ny * os_ + 2 * pad, Nx * os_ + 2 * pad)
        # rays are summed in double: the order of the sum (batch, chunk, GPU
        # scheduling) then vanishes when the image is rounded to single, so the
        # same frame gets the same noise however it was batched
        grid_s = torch.zeros(shape, dtype=torch.float64, device=dev)
        grid_q = torch.zeros_like(grid_s) if energy_resp else None
        _, t_os, t_pad = sim.tds_raster()                  # pixel resolution
        coarse = (B, Ny * t_os + 2 * t_pad, Nx * t_os + 2 * t_pad)
        grains = self._grains(frames)
        any_tds = any(g["cc"]["tds"] is not None for g in grains)
        tds_s = tds_q = None
        if any_tds:
            tds_s = torch.zeros(coarse, dtype=torch.float64, device=dev)
            tds_q = torch.zeros_like(tds_s) if energy_resp else None
        tds_info = [[] for _ in range(B)]
        warnings: list = [[] for _ in range(B)]
        for g in grains:
            phase = sim.phase(g["material"])
            warnings[g["frame"]].extend(n for n in phase.notes if n not in warnings[g["frame"]])
            if not phase.has_basis:
                warnings[g["frame"]].append(f"material {phase.name!r} has no atoms: all |F|^2 = 1, "
                                            f"no sample absorption")
        per_frame: list = [[] for _ in range(B)]          # (ci, material, hkl, acc, nominal, n)
        for name in sorted({g["material"] for g in grains}):
            group = [g for g in grains if g["material"] == name]
            pad_e = max(float((np.abs(g["spec"].strain).sum() if g["spec"].strain is not None else 0.0)
                              + (4 * g["spec"].strain_sigma.sum() if g["spec"].strain_sigma is not None else 0.0))
                        for g in group)
            e_pad = 2 * pad_e + 1e-3
            M = self._material(name, sim.spectrum.e_max * (1.0 + e_pad))
            G = self._grain_tensors(group, M["phase"])
            pg, ph = self._pairs(M, G)
            if len(pg):
                pg, ph, n, nom, want = self._allocate(M, G, pg, ph)
                if want is not None:
                    n = self._refine(M, G, pg, ph, n, want)
            else:
                n, nom = pg.clone(), torch.zeros(0, 3, dtype=torch.float64, device=dev)
            acc = torch.zeros(len(pg), _NCOL, dtype=torch.float64, device=dev)
            self._trace(M, G, pg, ph, n, grid_s, grid_q, (os_, pad), acc)
            counts = torch.bincount(pg, minlength=len(group)).tolist()
            a = 0
            most = torch.zeros(len(group), dtype=torch.long, device=dev).scatter_reduce(
                0, pg, n, reduce="amax").tolist()
            for g, c, biggest in zip(group, counts, most):   # the engine's sampling checks
                spots = acc[a:a + c]
                a += c
                if c == 0 or g["spec"].is_point(bool(cfg["detector"]["parallax"])):
                    continue
                if biggest == 1:
                    warnings[g["frame"]].append(
                        f"crystal {g['ci']}: one sub-ray cannot represent its spread, bend, beam "
                        f"or depth; they are missing from the frame. Raise sampling.n_samples")
                    continue
                if not bool((spots[:, _W] > 0).any()):
                    continue
                ratio = sim._density(spots, cfg)
                poor = ratio[ratio < 0.25]
                if poor.numel():
                    warnings[g["frame"]].append(
                        f"crystal {g['ci']}: {poor.numel()} of {ratio.numel()} spots are "
                        f"under-sampled (worst has {float(poor.min()):.0%} of the target density); "
                        f"they will look grainy or be wrong. Raise sampling.max_samples / "
                        f"n_samples; very narrow bandwidths may be out of reach")
            rays = torch.zeros(len(group), dtype=torch.long, device=dev).index_add_(0, pg, n).tolist()
            acc_np, hkl_np, nom_np = acc.cpu().numpy(), M["hkls_np"][ph.cpu().numpy()], nom.cpu().numpy()
            a = 0
            for g, c, r in zip(group, counts, rays):
                per_frame[g["frame"]].append((g["ci"], name, hkl_np[a:a + c], acc_np[a:a + c], nom_np[a:a + c], r))
                a += c
            self._tds(name, group, B, tds_s, tds_q, e_pad, tds_info, warnings)

        img_s = self.blur(grid_s)
        img_t = self.blur_tds(tds_s) if any_tds else None
        if grid_q is None:                             # photon counting: variance = signal
            img_q = img_s if img_t is None else img_s + img_t
        else:                                          # variance on the same grids as the signal
            img_q = self.blur(grid_q)
            if any_tds:
                img_q = img_q + self.blur_tds(tds_q)
        del grid_s, grid_q
        peak = img_s.masked_fill(self.mask_dev, 0.0).amax(dim=(1, 2)).tolist()

        gain = float(cfg["detector"]["gain_adu_per_photon"])
        exp = cfg["exposure"]
        out_images = {"image": [], "bragg_adu": [], "tds_adu": [], "background_adu": []}
        results = []
        for f, fr in enumerate(frames):
            mine = sorted(per_frame[f], key=lambda r: r[0])
            seen = max((float(a[(a[:, _S] > 0) & (a[:, _SREC] >= 0.5 * a[:, _S]), _S].max(initial=0.0))
                        for _, _, _, a, _, _ in mine), default=0.0)
            reach = max((float(a[a[:, _NEAR] > 0, _S].max(initial=0.0)) for _, _, _, a, _, _ in mine), default=0.0)
            target = fr.get("peak_counts_adu")
            if target is None:
                target = exp["peak_counts_adu"] or DEFAULT_PEAK_ADU
            if fr["crystals"] and float(img_s[f].max()) <= 0:
                warnings[f].append("no diffracted intensity reaches the detector: check geometry, "
                                   "energy band and, for transmission, sample.thickness_um")
            if exp["scale"] is not None:
                alpha = float(exp["scale"])
            elif seen > 0 and seen >= 0.01 * reach and peak[f] > 0:
                alpha = float(target) / (gain * peak[f])
            else:
                alpha = 0.0
                if fr["crystals"]:
                    warnings[f].append("no spot is mostly on unmasked detector area, so "
                                       "exposure.peak_counts_adu has nothing to refer to: no "
                                       "diffraction was added")
            bragg = (gain * alpha) * img_s[f]
            bvar = (gain ** 2 * alpha) * img_q[f]
            tds = (gain * alpha) * img_t[f] if any_tds else torch.zeros_like(bragg)
            const = fr.get("constant_adu")
            const = float(cfg["background"]["constant_adu"] if const is None else const)
            bg = self.bg_adu + const
            bgv = self.bg_var + const * gain
            mult = None
            if self.smooth is not None:
                scale = float(self.smooth["scale_px"])
                small = (max(2, int(math.ceil(Ny / scale)) + 1), max(2, int(math.ceil(Nx / scale)) + 1))
                coarse = torch.randn(small, generator=torch.Generator().manual_seed(
                    _stream(fr["seed"], _S_BACKGROUND)), dtype=torch.float64).to(dev)
                field = F.interpolate(coarse[None, None], size=(Ny, Nx), mode="bicubic", align_corners=True)[0, 0]
                mult = (1.0 + float(self.smooth["amplitude"]) * field).clamp_min(0.0)
                bg, bgv = bg * mult, bgv * mult
            read = fr.get("read_noise_adu")
            dcfg = cfg["detector"] if read is None else dict(cfg["detector"], read_noise_adu=float(read))
            view = types.SimpleNamespace(cfg=dcfg, n_pix=det.n_pix)
            gen = torch.Generator(device=dev if dev.type == "cuda" else "cpu").manual_seed(
                _stream(fr["seed"], _S_FRAME))
            # on a GPU the noise is drawn in single precision (twice as fast; counts
            # up to 2^24 are exact); on a CPU in double, as Simulator.run draws it
            prec = torch.float32 if dev.type == "cuda" else torch.float64
            image, n_sat = apply_noise(bragg.double() + tds.double() + bg, bvar.double() + bgv,
                                       view, self.mask_dev, bool(cfg["noise"]["poisson"]), gen,
                                       quiet=not noise, return_tensor=True, precision=prec)
            out_images["image"].append(image)
            out_images["bragg_adu"].append(bragg)
            out_images["tds_adu"].append(tds)
            out_images["background_adu"].append(bg.float())
            res = dict(seed=fr["seed"], intensity_scale=alpha, saturated_pixels=n_sat,
                       orientations=np.stack([g["spec"].U0 for g in grains if g["frame"] == f])
                       if any(g["frame"] == f for g in grains) else np.zeros((0, 3, 3)),
                       n_samples=[r for *_, r in mine],
                       tds=[dict(t, photons=alpha * t["photons_raw"]) for t in tds_info[f]],
                       warnings=warnings[f])
            if tables:
                var_view = _FrameVariance(self.bg_var_np, const * gain,
                                          None if mult is None else mult.cpu().numpy())
                spots, peaks = sim._tables(dict(cfg, detector=dcfg),
                                           [(ci, mat, h, a, nm) for ci, mat, h, a, nm, _ in mine],
                                           alpha, gain, var_view, self.mask)
                res.update(spots=spots, peaks=peaks)
            results.append(res)
        return {"images": {k: torch.stack(v) for k, v in out_images.items()}, "frames": results}
