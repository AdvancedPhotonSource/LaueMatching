"""The Laue pattern simulator.

Intensity model
---------------
Kinematical diffraction from a small crystallite of volume ``V`` in a
polychromatic beam with ``i(λ)`` photons per unit area per unit wavelength
gives, integrated over the whole reflection,

    N = i(λ) r_e² |F|² P λ⁴ V / (2 V_c² sin²θ).

With ``i(λ) dλ = N_E(E) dE`` this is ``N ∝ N_E(E) |F(E)|² P / (E² sin²θ V_c²)``,
which is what each sub-ray carries (times its sample weight, the path length it
represents, sample/air/window transmission and sensor efficiency). Harmonics
are separate reflections landing on the same pixels, so they add naturally.
The overall constant is replaced by the exposure setting.

Not modelled: extinction and other dynamical effects, thermal diffuse streaks,
multiple scattering, defect-specific intensity (stacking faults, etc.).
"""

from __future__ import annotations

import json
import logging
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional, Union

import numpy as np
import torch
from torch import Tensor

from ..geometry import HC_KEV_NM, project_to_detector, reciprocal_matrix, strain_to_B
from .config import (DEFAULT_PEAK_ADU, load_config, plain, resolve_config,
                     resolve_crystal)
from .detector import (AirAndWindows, Detector, apply_noise, background, pixel_mask,
                       polarization)
from .material import Phase, interp_grid
from .psf import build_psf, convolve_bin, deposit
from .sampling import CrystalSpec, Samples
from .spectrum import build_spectrum

__all__ = ["Simulator", "SimulationResult", "simulate"]

logger = logging.getLogger("laue_torch.simulate")

# columns of the per-reflection accumulator, over the whole spot, on the panel
# or not. Positions are weighted by the recorded SIGNAL (_S); energy, angle and
# F2 by photons (_W). _NEAR counts rays close enough to paint a pixel and _SREC
# is the signal whose ray centre falls on an unmasked pixel.
(_W, _X, _Y, _XX, _YY, _XY, _E, _EE, _W2, _S, _TT, _F2,
 _Q, _NEAR, _SREC) = range(15)
_NCOL = 15
# rays landing further than this many panel widths away (grazing the detector
# plane) are ignored
_FAR = 100.0
# random-stream tags (seeds are derived, so streams never coincide)
_S_CRYSTAL, _S_BACKGROUND, _S_FRAME = 1, 2, 3

# config entries that are used when the Simulator is built; changing them on
# ``sim.cfg`` afterwards would be silently ignored, so it is an error
_FIXED_DETECTOR = ("n_pixels", "pixel_size_um", "P_m", "R_rodrigues_rad",
                   "distance_mm", "beam_center_px", "sensor", "psf")


def _frozen(cfg: dict) -> str:
    return json.dumps({
        "detector": {k: cfg["detector"][k] for k in _FIXED_DETECTOR},
        "spectrum": cfg["beam"]["spectrum"], "materials": cfg["materials"],
        "sample": cfg["sample"], "attenuation": cfg["attenuation"],
        "oversample": cfg["sampling"]["oversample"],
    }, sort_keys=True, default=str)


def _stream(seed: int, tag: int, index: int = 0) -> int:
    seed = int(seed)
    key = [seed & 0xFFFFFFFF, seed >> 32, tag, index]     # fixed length: no clashes
    state = np.random.SeedSequence(key).generate_state(1, np.uint64)[0]
    return int(state >> 1)


@dataclass
class SimulationResult:
    """One simulated frame and its ground truth. Images are (rows, cols)."""

    image: np.ndarray                      # recorded frame (noise applied)
    expected_adu: np.ndarray               # noise-free signal, no offset
    bragg_adu: np.ndarray                  # diffraction spots only
    background_adu: np.ndarray
    spots: dict                            # one row per (crystal, hkl)
    peaks: dict                            # harmonics merged
    orientations: np.ndarray               # (n_crystals, 3, 3) reference matrices
    mask: np.ndarray                       # True where gap / beamstop
    info: dict
    config: dict
    per_crystal_bragg_adu: Optional[np.ndarray] = None

    def save(self, path) -> Path:
        """Write the HDF5 file (and optional TIFF / spot CSV)."""
        from .output import save_result

        return save_result(self, path)


class Simulator:
    """Simulate Laue frames from a config.

    >>> sim = Simulator("config.yaml")
    >>> result = sim.run(seed=3)
    >>> result.save("frame_0003.h5")

    ``crystals`` passed to :meth:`run` replaces the config's crystal list for
    that frame (for generating datasets); materials, spectrum, geometry and PSF
    are reused.
    """

    def __init__(self, config: Union[str, Path, dict], device: str = "cpu",
                 dtype: torch.dtype = torch.float32):
        if isinstance(config, (str, Path)):
            cfg = load_config(config)
        else:
            cfg = resolve_config(config, base_dir=config.get("_base_dir", "."))
        if device.startswith("mps"):
            raise ValueError("MPS has no float64; use 'cpu' or 'cuda'")
        self.cfg = cfg
        self._frozen_at_build = _frozen(cfg)
        self.device = device
        self.dtype = dtype
        self.base = Path(cfg["_base_dir"])
        self.det = Detector(cfg["detector"], device)
        self.spectrum = build_spectrum(cfg["beam"]["spectrum"], self.base)
        self.atten = AirAndWindows(cfg["attenuation"])
        self.oversample = int(cfg["sampling"]["oversample"])
        self.psf = build_psf(cfg["detector"]["psf"], self.oversample, self.base)
        self.pad = self.psf.radius_cells + self.oversample
        self._phases: dict[str, Phase] = {}

        smp = cfg["sample"]
        n = smp["surface_normal"]
        self.thickness = None if smp["thickness_um"] is None else float(smp["thickness_um"])
        if n is None and self.thickness is not None:
            n = [0.0, 0.0, -1.0]
        self.normal = None
        if n is not None:
            nv = np.asarray(n, float)
            if not np.linalg.norm(nv) > 1e-9:
                raise ValueError("sample.surface_normal must not be zero")
            nv = nv / np.linalg.norm(nv)
            if nv[2] >= -1e-6:
                raise ValueError("sample.surface_normal must point out of the entrance "
                                 "face, towards the source (negative z component)")
            self.normal = torch.tensor(nv, dtype=torch.float64, device=device)

    # ── helpers ─────────────────────────────────────────────────────────────

    def phase(self, name: str) -> Phase:
        if name not in self._phases:
            self._phases[name] = Phase(name, self.cfg["materials"][name], self.base)
        return self._phases[name]

    def _depth_range(self, ccfg: dict) -> tuple[float, float]:
        c_in = 1.0 if self.normal is None else float(-self.normal[2])
        full = None if self.thickness is None else self.thickness / c_in
        if ccfg["depth_um"] is None:
            return (0.0, full) if full is not None else (0.0, 0.0)
        z0, z1 = (float(v) for v in ccfg["depth_um"])
        if not 0 <= z0 < z1:
            raise ValueError("crystal depth_um must be [z0, z1] with 0 <= z0 < z1")
        if full is not None and z1 > full * (1 + 1e-6):
            raise ValueError(f"crystal depth_um reaches {z1} µm along the beam but the "
                             f"sample is only {full:.4g} µm along the beam")
        return z0, z1

    def _candidates(self, cfg: dict, hkls: Tensor, B0: Tensor, spec: CrystalSpec,
                    s: Samples) -> Tensor:
        """Indices of reflections that any sample could put on the detector.

        A conservative superset: the largest rotation, strain, divergence and
        source offset among the samples widen both the detector cone and the
        energy window.
        """
        dev = self.device
        U0 = torch.as_tensor(spec.U0, dtype=torch.float64, device=dev)
        cos_rot = ((torch.einsum("nij,ij->n", s.U, U0) - 1.0) / 2.0).clamp(-1, 1)
        d_ori = float(torch.arccos(cos_rot).max())
        mean_eps = None
        d_strain = 0.0
        if s.strain is not None:
            mean_eps = s.strain.mean(dim=0)
            d_strain = 2.0 * float((s.strain - mean_eps).abs().sum(dim=1).max())
        d_div = 0.0
        if s.div is not None:
            cd = ((torch.einsum("nii->n", s.div) - 1.0) / 2.0).clamp(-1, 1)
            d_div = float(torch.arccos(cd).max())
        dist = float(self.det.P[2])
        pos = torch.as_tensor(spec.cfg["position_um"], dtype=torch.float64)
        reach = float(s.xy_um.norm(dim=-1).max())
        # on a tilted surface the entry point moves along the beam with (x, y)
        tilt = (0.0 if self.normal is None else
                float(self.normal[:2].norm() / -self.normal[2]))
        off = (reach * (1.0 + tilt) + spec.depth[1] + float(pos.norm())) * 1e-6
        d_src = math.asin(min(1.0, off / max(dist - off, 1e-9)))
        edge_px = self.pad / self.oversample + 2
        d_edge = edge_px * max(self.det.px_m) / dist
        if cfg["detector"]["parallax"]:
            d_edge += 5.0 * self.det.sensor_um * 1e-6 / dist

        axis, half = self.det.bounding_cone()
        d_q = d_ori + d_strain
        cone = half + 2.0 * d_q + 3.0 * d_div + d_src + d_edge + 1e-4
        window = d_q + d_div + 1e-4
        B = strain_to_B(B0, mean_eps, "voigt") if mean_eps is not None else B0
        M = U0 @ B
        keep = []
        for lo in range(0, hkls.shape[0], 200_000):
            h = hkls[lo:lo + 200_000].to(dev, torch.float64)
            q = h @ M.T
            qlen = q.norm(dim=-1)
            qz = q[:, 2] / qlen
            sin_t = -qz
            theta = torch.arcsin(sin_t.clamp(-1, 1))
            kf = -2.0 * qz[:, None] * q / qlen[:, None]
            kf[:, 2] += 1.0
            ang = torch.arccos((kf @ axis).clamp(-1, 1))
            k = HC_KEV_NM * qlen / (4.0 * math.pi)
            t_hi = (theta + window).clamp(max=math.pi / 2)
            t_lo = theta - window
            e_low = k * (1 - d_strain) / torch.sin(t_hi).clamp_min(1e-12)
            e_high = torch.where(t_lo > 0, k * (1 + d_strain) / torch.sin(t_lo).clamp_min(1e-12),
                                 torch.full_like(k, float("inf")))
            ok = ((t_hi > 0) & (ang <= cone) & (e_low <= self.spectrum.e_max)
                  & (e_high >= self.spectrum.e_min))
            keep.append(torch.nonzero(ok).reshape(-1) + lo)
        if not keep:
            return torch.zeros(0, dtype=torch.long, device=dev)
        return torch.cat(keep)

    # ── tracing ─────────────────────────────────────────────────────────────

    def _trace(self, cfg: dict, phase: Phase, spec: CrystalSpec, s: Samples,
               hkls: Tensor, f2: tuple, mask: Tensor,
               grid_s: Optional[Tensor] = None, grid_q: Optional[Tensor] = None
               ) -> Tensor:
        """Trace every (sample, reflection) pair; accumulate and (optionally)
        deposit signal on ``grid_s`` and its shot-noise variance on ``grid_q``."""
        dev, H = self.device, hkls.shape[0]
        det = self.det
        Nx, Ny = det.n_pix
        acc = torch.zeros(H, _NCOL, dtype=torch.float64, device=dev)
        if H == 0:
            return acc
        f2_table, f2_e0, f2_de = f2
        f2_table = f2_table.to(dev)
        mask = mask.to(dev)
        h = hkls.to(dev, torch.float64)
        B0 = reciprocal_matrix(torch.tensor(phase.lattice_nm, dtype=torch.float64,
                                            device=dev), phase.sg_num)
        z0, z1 = spec.depth
        L = z1 - z0
        bulk = self.normal is not None and self.thickness is None
        absorbing = (self.normal is not None and phase.absorber is not None
                     and (L > 0 or z0 > 0))
        e_lo, e_hi = self.spectrum.e_min, self.spectrum.e_max
        pos = torch.tensor(spec.cfg["position_um"], dtype=torch.float64, device=dev)
        energy_resp = cfg["detector"]["response"] == "energy"
        e_ref = float(cfg["detector"]["reference_energy_keV"])
        pol_h = float(cfg["beam"]["polarization_horizontal_fraction"])
        parallax = bool(cfg["detector"]["parallax"])
        margin = self.pad / self.oversample
        weight_c = float(spec.cfg["weight"]) / phase.volume_A3 ** 2
        chunk = max(1, int(cfg["sampling"]["chunk_rays"]) // H)

        for a in range(0, s.n, chunk):
            sl = slice(a, a + chunk)
            U = s.U[sl]
            Rd = None if s.div is None else s.div[sl]
            if Rd is not None:
                U = Rd.transpose(-1, -2) @ U        # into the ray's own frame
            B = B0 if s.strain is None else strain_to_B(B0, s.strain[sl], "voigt")
            q = torch.einsum("mij,hj->mhi", U @ B, h)
            qlen = q.norm(dim=-1)
            sin_t = -q[..., 2] / qlen
            E = HC_KEV_NM * qlen / (4.0 * math.pi * sin_t.clamp_min(1e-12))
            m_i, h_i = torch.nonzero((sin_t > 1e-6) & (E >= e_lo) & (E <= e_hi),
                                     as_tuple=True)
            if m_i.numel() == 0:
                continue
            q, qlen, sin_t, E = q[m_i, h_i], qlen[m_i, h_i], sin_t[m_i, h_i], E[m_i, h_i]
            qh = q / qlen[:, None]
            kf = -2.0 * qh[:, 2:3] * qh
            kf[:, 2] += 1.0
            if Rd is not None:
                kf = torch.einsum("nij,nj->ni", Rd[m_i], kf)
            m = m_i + a

            # depth along the beam, and the path length each ray stands for
            u = s.u_depth[m]
            xy = s.xy_um[m]
            if absorbing:
                c_in = -self.normal[2]
                kn = kf @ self.normal
                c_out = kn.abs().clamp_min(1e-4)
                front = kn > 0
                g = torch.where(front, 1.0 + c_in / c_out, 1.0 - c_in / c_out)
                if self.thickness is None:
                    l0 = torch.zeros_like(kn)
                else:
                    l0 = torch.where(front, torch.zeros_like(kn), self.thickness / c_out)
                mu = phase.absorber.mu_per_um(E)
                if L <= 0:
                    z = torch.full_like(E, z0)
                    path_w = torch.exp(-mu * (l0 + g * z))
                elif spec.depth_correlated:
                    z = z0 + u * L
                    path_w = L * torch.exp(-mu * (l0 + g * z))
                else:
                    # importance-sample depth for each ray's own attenuation
                    slope = mu * g
                    b = slope.abs()
                    flat = b * L < 1e-8
                    safe = torch.where(flat, torch.ones_like(b), b)
                    one_minus = -torch.expm1(-safe * L)
                    t = torch.where(flat, u * L, -torch.log1p(-u * one_minus) / safe)
                    z = torch.where(slope >= 0, z0 + t, z1 - t)
                    z_peak = torch.where(slope >= 0, torch.full_like(z, z0),
                                         torch.full_like(z, z1))
                    integ = torch.where(flat, torch.full_like(b, L), one_minus / safe)
                    path_w = torch.exp(-mu * (l0 + g * z_peak)) * integ
            else:
                z = z0 + u * L
                path_w = torch.full_like(E, L if L > 0 else 1.0)
            if bulk:
                # nothing leaves through the back of a semi-infinite sample
                path_w = torch.where(kf @ self.normal > 0, path_w,
                                     torch.zeros_like(path_w))

            if self.normal is not None:
                z_surf = -(xy[:, 0] * self.normal[0] + xy[:, 1] * self.normal[1]) / self.normal[2]
            else:
                z_surf = torch.zeros_like(z)
            src = torch.stack([xy[:, 0], xy[:, 1], z_surf + z], dim=-1) + pos
            src = src * 1e-6

            px, py, zdet, path = project_to_detector(
                kf, det.R_mat, det.P, det.px_m, det.n_pix, src)
            ok = ((zdet > 1e-6) & (path > 0) & (path_w > 0)
                  & ((px - 0.5 * Nx).abs() < _FAR * Nx)
                  & ((py - 0.5 * Ny).abs() < _FAR * Ny))
            if not bool(ok.any()):
                continue
            kf, E, sin_t, h_i, m, px, py, zdet, path, path_w = (
                v[ok] for v in (kf, E, sin_t, h_i, m, px, py, zdet, path, path_w))

            eff = det.efficiency(E, zdet)
            if parallax:
                # shift BEFORE any panel cut: a ray can be carried onto the panel
                mu_s = det.sensor.mu_per_um(E)
                lmax = det.sensor_um / zdet
                ell = -torch.log1p(s.u_parallax[m] * torch.expm1(-mu_s * lmax)) / mu_s
                xyz = kf @ det.R_mat               # R^T kf
                px = px + ell * xyz[:, 0] / det.px_um[0]
                py = py + ell * xyz[:, 1] / det.px_um[1]

            F2 = _pick(f2_table, h_i, E, f2_e0, f2_de)
            w = (weight_c * s.weight[m] * self.spectrum(E) / E ** 2 * F2
                 * polarization(kf, pol_h) / sin_t ** 2
                 * path_w * self.atten(E, path) * eff)
            sig = w * E / e_ref if energy_resp else w
            var = sig * E / e_ref if energy_resp else w

            if grid_s is not None:
                deposit(grid_s, px, py, sig, self.oversample, self.pad)
                if grid_q is not None:
                    deposit(grid_q, px, py, var, self.oversample, self.pad)

            live = w > 0
            if not bool(live.any()):
                continue
            x, y, wl, El, sg, vl = (v[live] for v in (px, py, w, E, sig, var))
            near = ((x > -0.5 - margin) & (x < Nx - 0.5 + margin)
                    & (y > -0.5 - margin) & (y < Ny - 0.5 + margin))
            on = (x >= -0.5) & (x < Nx - 0.5) & (y >= -0.5) & (y < Ny - 0.5)
            ix = (x + 0.5).floor().long().clamp(0, Nx - 1)
            iy = (y + 0.5).floor().long().clamp(0, Ny - 1)
            rec = (on & ~mask[iy, ix]).to(sg.dtype)
            tt = torch.rad2deg(2.0 * torch.arcsin(sin_t[live].clamp(max=1.0)))
            rows = torch.stack([
                wl, sg * x, sg * y, sg * x * x, sg * y * y, sg * x * y,
                wl * El, wl * El * El, wl * wl, sg, wl * tt, wl * F2[live],
                vl, wl * near, sg * rec,
            ], dim=1)
            acc.index_add_(0, h_i[live], rows)
        return acc

    # ── one frame ───────────────────────────────────────────────────────────

    def run(self, seed: Optional[int] = None, crystals: Optional[list] = None,
            noise: bool = True) -> SimulationResult:
        """Simulate one frame.

        ``crystals`` replaces the config's list for this frame (``[]`` gives a
        background-only frame). ``noise=False`` records the mean frame.
        """
        with torch.no_grad():
            return self._run(seed, crystals, noise)

    def _run(self, seed, crystals, noise) -> SimulationResult:
        # re-validated every frame, and copied so the result keeps what was used
        cfg = resolve_config(self.cfg, base_dir=self.base)
        if _frozen(cfg) != self._frozen_at_build:
            raise ValueError(
                "detector geometry/sensor/PSF, spectrum, materials, sample, "
                "attenuation or oversample changed after the Simulator was built; "
                "build a new Simulator")
        det, dev = self.det, self.device
        det.cfg = cfg["detector"]
        if det.cfg["parallax"] and det.sensor is None:
            raise ValueError("detector.parallax needs detector.sensor")
        smp = cfg["sampling"]
        seed = int(smp["seed"] if seed is None else seed)
        if seed < 0:
            raise ValueError("seed must be >= 0")
        if crystals is None:
            crystals = cfg["crystals"]
        else:
            crystals = [resolve_crystal(c, cfg["materials"], i)
                        for i, c in enumerate(plain(crystals))]
        mask = pixel_mask(det)
        fluo = cfg["background"]["fluorescence"]
        if fluo is not None and not fluo.get("material"):
            # written into the saved config so the frame can be reproduced even
            # when this run replaced the crystals
            listed = self.cfg["crystals"]
            fluo["material"] = (listed[0]["material"] if listed
                                else next(iter(cfg["materials"])))
        Nx, Ny = det.n_pix
        s_os = self.oversample
        shape = (Ny * s_os + 2 * self.pad, Nx * s_os + 2 * self.pad)
        energy_resp = cfg["detector"]["response"] == "energy"
        per_crystal = bool(cfg["output"]["per_crystal_images"])
        new_grid = lambda: torch.zeros(shape, dtype=self.dtype, device=dev)
        warnings: list[str] = []

        grids = []
        grid_s = grid_q = None
        tables, orientations, n_samples, n_cands = [], [], [], []
        for ci, ccfg in enumerate(crystals):
            phase = self.phase(ccfg["material"])
            warnings.extend(n for n in phase.notes if n not in warnings)
            if not phase.has_basis:
                warnings.append(f"material {phase.name!r} has no atoms: all |F|^2 = 1, "
                                f"no sample absorption")
            depth = self._depth_range(ccfg)
            rng = np.random.default_rng(_stream(seed, _S_CRYSTAL, ci))
            spec = CrystalSpec(ccfg, cfg["beam"], depth, self.base, rng)
            orientations.append(spec.U0)
            sob_seed = int(rng.integers(0, 2 ** 31 - 1))

            strain_pad = 0.0
            if spec.strain is not None:
                strain_pad += float(np.abs(spec.strain).sum())
            if spec.strain_sigma is not None:
                strain_pad += float(4 * spec.strain_sigma.sum())
            if spec.list_strain is not None:
                strain_pad += float(np.abs(spec.list_strain).sum(axis=1).max())
            hkls = phase.hkls(math.ceil(
                self.spectrum.e_max * (1.0 + 2 * strain_pad + 1e-3) * 10) / 10)
            B0 = reciprocal_matrix(torch.tensor(phase.lattice_nm, dtype=torch.float64,
                                                device=dev), phase.sg_num)

            n = self._sample_count(cfg, phase, spec, hkls, B0, sob_seed, mask,
                                   ci, warnings)
            samples = spec.draw(n, sob_seed, dev)
            cand = self._candidates(cfg, hkls, B0, spec, samples)
            sub = hkls[cand.cpu()]
            f2 = phase.f2_table(sub, self.spectrum.e_min, self.spectrum.e_max)
            logger.info("crystal %d (%s): %d samples, %d candidate reflections",
                        ci, phase.name, samples.n, len(sub))

            if per_crystal or grid_s is None:
                grid_s = new_grid()
                grid_q = new_grid() if energy_resp else None
                grids.append((grid_s, grid_q))
            acc = self._trace(cfg, phase, spec, samples, sub, f2, mask, grid_s, grid_q)
            if samples.n == 1 and not spec.is_point(bool(cfg["detector"]["parallax"])):
                warnings.append(
                    f"crystal {ci}: one sub-ray cannot represent its spread, bend, beam "
                    f"or depth; they are missing from the frame. Raise sampling.n_samples")
            elif samples.n > 1:
                ratio = self._density(acc, cfg)
                poor = ratio[ratio < 0.25]
                if poor.numel():
                    warnings.append(
                        f"crystal {ci}: {poor.numel()} of {ratio.numel()} spots are "
                        f"under-sampled (worst has {float(poor.min()):.0%} of the "
                        f"target density with {samples.n} sub-rays); they will look "
                        f"grainy or be wrong. Raise sampling.max_samples / n_samples; "
                        f"very narrow bandwidths may be out of reach")
            nominal = self._nominal(spec, sub, B0)
            tables.append((ci, ccfg["material"], sub.numpy(), acc.cpu().numpy(), nominal))
            n_samples.append(samples.n)
            n_cands.append(len(sub))

        images = []
        for gs, gq in grids:
            is_ = convolve_bin(gs, self.psf, s_os, self.pad, det.n_pix).double().cpu()
            iq = is_ if gq is None else convolve_bin(
                gq, self.psf, s_os, self.pad, det.n_pix).double().cpu()
            images.append((is_, iq))
        zero = torch.zeros(Ny, Nx, dtype=torch.float64)
        img_s = sum((i[0] for i in images), zero)
        img_q = sum((i[1] for i in images), zero)

        gain = float(cfg["detector"]["gain_adu_per_photon"])
        exp = cfg["exposure"]
        # peak scaling must refer to a real spot, not to the tails of one that
        # is off the panel: a mostly visible spot has to carry at least 1 % of
        # the strongest signal reaching the detector
        seen = max((float(a[(a[:, _S] > 0) & (a[:, _SREC] >= 0.5 * a[:, _S]), _S]
                          .max(initial=0.0)) for *_, a, _n in tables), default=0.0)
        reach = max((float(a[a[:, _NEAR] > 0, _S].max(initial=0.0))
                     for *_, a, _n in tables), default=0.0)
        mostly_seen = seen > 0 and seen >= 0.01 * reach
        target = exp["peak_counts_adu"] or DEFAULT_PEAK_ADU
        if exp["scale"] is not None:
            alpha = float(exp["scale"])
        else:
            peak = float(img_s[~mask].max()) if bool((~mask).any()) else 0.0
            if mostly_seen and peak > 0:
                alpha = float(target) / (gain * peak)
            else:
                alpha = 0.0
                if crystals:
                    warnings.append(
                        "no spot is mostly on unmasked detector area, so "
                        "exposure.peak_counts_adu has nothing to refer to: no "
                        "diffraction was added. Check geometry, band and (for "
                        "transmission) sample.thickness_um, or use exposure.scale "
                        "to keep partial spots")
        if crystals and float(img_s.max()) <= 0:
            warnings.append("no diffracted intensity reaches the detector: check "
                            "geometry, energy band and, for transmission, "
                            "sample.thickness_um")
        bragg_adu = gain * alpha * img_s
        bragg_var = gain ** 2 * alpha * img_q

        bg_rng = torch.Generator().manual_seed(_stream(seed, _S_BACKGROUND))
        bg_adu, bg_var = background(
            cfg["background"], det, self.atten, self.spectrum.mean_energy,
            float(cfg["beam"]["polarization_horizontal_fraction"]), self.base, bg_rng,
            sample_exit=self._fluorescence_exit(cfg),
            front=self._front())
        exp_adu = bragg_adu + bg_adu

        frame_rng = torch.Generator().manual_seed(_stream(seed, _S_FRAME))
        image, n_sat = apply_noise(
            exp_adu, bragg_var + bg_var, det, mask,
            bool(cfg["noise"]["poisson"]), frame_rng, quiet=not noise)

        spots, peaks = self._tables(cfg, tables, alpha, gain, bg_var.numpy(), mask)
        used = {c["material"] for c in crystals}
        if fluo is not None:
            used.add(fluo["material"])
        saved = dict(cfg, crystals=crystals)
        if not noise:
            # the saved config must describe what was recorded
            saved["noise"] = dict(cfg["noise"], poisson=False)
            saved["detector"] = dict(
                cfg["detector"], read_noise_adu=0.0, flatfield_sigma=0.0,
                hot_pixel_fraction=0.0, dead_pixel_fraction=0.0, zingers_per_frame=0.0)
        info = {
            "noise_free": not noise,
            "seed": seed, "intensity_scale": alpha,
            "n_samples": n_samples, "n_candidate_reflections": n_cands,
            "spectrum": self.spectrum.label, "psf": self.psf.label,
            "oversample": s_os, "saturated_pixels": n_sat,
            "materials": {name: p.describe() for name, p in self._phases.items()
                          if name in used},
            "warnings": warnings,
        }
        for w in warnings:
            logger.warning(w)
        per = None
        if per_crystal:
            per = np.zeros((len(images), Ny, Nx), dtype=np.float32)
            for i, im in enumerate(images):
                per[i] = (gain * alpha * im[0]).float().numpy()
        return SimulationResult(
            image=image,
            expected_adu=exp_adu.float().numpy(),
            bragg_adu=bragg_adu.float().numpy(),
            background_adu=bg_adu.float().numpy(),
            spots=spots, peaks=peaks,
            orientations=(np.stack(orientations) if orientations
                          else np.zeros((0, 3, 3))),
            mask=mask.numpy(), info=info,
            config=saved, per_crystal_bragg_adu=per)

    # ── sampling density ────────────────────────────────────────────────────

    def _density(self, acc: Tensor, cfg: dict) -> Tensor:
        """Per strong spot: effective sub-rays divided by the number needed.

        Needed = ``samples_per_resolution_element`` times the spot area in
        resolution elements.
        """
        a = acc[(acc[:, _NEAR] > 0) & (acc[:, _W2] > 0)]
        if a.shape[0] == 0:
            return torch.zeros(0, dtype=torch.float64, device=acc.device)
        a = a[a[:, _W] > 0.02 * a[:, _W].max()]
        l1, l2 = _principal(a)[:2]
        s2 = self.psf.sigma_px ** 2 + 1.0 / 12.0
        area = torch.sqrt((1 + l1 / s2) * (1 + l2 / s2))
        k = float(cfg["sampling"]["samples_per_resolution_element"])
        return (a[:, _W] ** 2 / a[:, _W2]) / (k * area)

    def _sample_count(self, cfg, phase, spec, hkls, B0, seed, mask, ci,
                      warnings) -> int:
        """Number of sub-rays: 1 for a point source, the user's value, or grown
        until the strong spots are densely enough sampled."""
        smp, dev = cfg["sampling"], self.device
        if spec.is_point(bool(cfg["detector"]["parallax"])):
            return 1
        if smp["n_samples"] != "auto":
            return int(smp["n_samples"])
        lo, hi = int(smp["min_samples"]), int(smp["max_samples"])
        n = min(lo, hi)
        while True:
            s = spec.draw(n, seed, dev)
            sub = hkls[self._candidates(cfg, hkls, B0, spec, s).cpu()]
            f2 = phase.f2_table(sub, self.spectrum.e_min, self.spectrum.e_max)
            ratio = self._density(
                self._trace(cfg, phase, spec, s, sub, f2, mask), cfg)
            # the poorer-sampled tenth of the strong spots sets the density, and
            # none may be left below half of it
            tenth = float(torch.quantile(ratio, 0.1)) if ratio.numel() else 0.0
            least = float(ratio.min()) if ratio.numel() else 0.0
            if tenth >= 0.8 and least >= 0.5:
                return n
            if n >= hi:
                if ratio.numel():
                    warnings.append(
                        f"crystal {ci}: sampling stopped at max_samples={hi} before "
                        f"reaching the target density (worst strong spot at "
                        f"{least:.0%} of it)")
                return n
            need = (max(0.8 / tenth, 0.5 / least) if tenth > 0 and least > 0
                    else float("inf"))
            n = min(hi, int(math.ceil(n * min(8.0, max(2.0, 1.2 * need)))))

    def _nominal(self, spec: CrystalSpec, hkls: Tensor, B0: Tensor) -> np.ndarray:
        """(px, py, E) at the reference orientation, mean strain, point source."""
        dev = self.device
        U = torch.as_tensor(spec.U0, dtype=torch.float64, device=dev)
        B = B0
        strain = None if spec.strain is None else np.array(spec.strain, float)
        if spec.list_strain is not None:
            row = spec.list_strain[int(np.argmax(spec.list_w))]
            strain = row if strain is None else strain + row
        if strain is not None:
            B = strain_to_B(B0, torch.as_tensor(strain, dtype=torch.float64,
                                                device=dev), "voigt")
        q = hkls.to(dev, torch.float64) @ (U @ B).T
        qlen = q.norm(dim=-1)
        sin_t = -q[:, 2] / qlen
        qh = q / qlen[:, None]
        kf = -2.0 * qh[:, 2:3] * qh
        kf[:, 2] += 1.0
        src = torch.as_tensor(spec.cfg["position_um"], dtype=torch.float64, device=dev) * 1e-6
        px, py, z, _ = project_to_detector(kf, self.det.R_mat, self.det.P,
                                           self.det.px_m, self.det.n_pix, src)
        E = HC_KEV_NM * qlen / (4 * math.pi * sin_t)
        bad = (z <= 0) | (sin_t <= 0)
        nan = torch.full_like(px, float("nan"))
        return torch.stack([torch.where(bad, nan, px), torch.where(bad, nan, py),
                            torch.where(bad, nan, E)], dim=1).cpu().numpy()

    def _front(self):
        """For a bulk sample: which directions leave the entrance face."""
        if self.normal is None or self.thickness is not None:
            return None
        normal = self.normal
        return lambda direction: (direction @ normal) > 0

    def _fluorescence_exit(self, cfg: dict):
        """Escape factor for fluorescence from a thick sample's entrance face.

        The sample material is ``background.fluorescence.material``, by default
        that of the first crystal in the CONFIG, so it does not change with the
        crystals of one frame.
        """
        fluo = cfg["background"]["fluorescence"]
        if fluo is None or self.normal is None or self.thickness is not None:
            return None
        name = fluo["material"]
        if name not in cfg["materials"]:
            raise ValueError(f"background.fluorescence.material {name!r} is unknown")
        phase = self.phase(name)
        if phase.absorber is None:
            return None
        normal, e_in = self.normal, self.spectrum.mean_energy

        def factor(direction: Tensor, e_f: float) -> Tensor:
            mu = phase.absorber.mu_per_um(torch.tensor([e_in, e_f], dtype=torch.float64))
            c_out = direction @ normal
            ratio = float(mu[1] / mu[0]) * float(-normal[2])
            return torch.where(c_out > 0, c_out / (c_out + ratio).clamp_min(1e-12),
                               torch.zeros_like(c_out))

        return factor

    # ── tables ──────────────────────────────────────────────────────────────

    def _tables(self, cfg, tables, alpha, gain, bg_var, mask):
        """Ground truth. Positions, sizes, energies and counts describe the
        WHOLE spot; ``recorded_fraction`` says how much of it (by sub-ray
        centres, before the PSF) falls on unmasked pixels."""
        Nx, Ny = self.det.n_pix
        s2 = self.psf.sigma_px ** 2 + 1.0 / 12.0
        read = float(cfg["detector"]["read_noise_adu"])
        mask_np = mask.numpy()
        integral = np.zeros((Ny + 1, Nx + 1), dtype=np.int64)
        integral[1:, 1:] = mask_np.cumsum(0).cumsum(1)

        ex, ey = self.psf.extent_px

        def geometry(x, y, vx, vy):
            """Centre on panel, centre masked, footprint cut by edge or mask."""
            ix = np.clip(np.floor(x + 0.5).astype(int), 0, Nx - 1)
            iy = np.clip(np.floor(y + 0.5).astype(int), 0, Ny - 1)
            on = (x >= -0.5) & (x < Nx - 0.5) & (y >= -0.5) & (y < Ny - 0.5)
            # 3 sigma of the spot combined with the PSF's own 99.73 % extent
            rx = np.sqrt(9 * vx + ex ** 2)
            ry = np.sqrt(9 * vy + ey ** 2)
            cut = ((x - rx < -0.5) | (x + rx > Nx - 0.5)
                   | (y - ry < -0.5) | (y + ry > Ny - 0.5))
            x0 = np.clip(np.floor(x - rx + 0.5).astype(int), 0, Nx)
            x1 = np.clip(np.floor(x + rx + 0.5).astype(int) + 1, 0, Nx)
            y0 = np.clip(np.floor(y - ry + 0.5).astype(int), 0, Ny)
            y1 = np.clip(np.floor(y + ry + 0.5).astype(int) + 1, 0, Ny)
            hidden = (integral[y1, x1] - integral[y0, x1]
                      - integral[y1, x0] + integral[y0, x0]) > 0
            return ix, iy, on, on & mask_np[iy, ix], cut | hidden

        parts = []
        for ci, name, hkl, acc, nom in tables:
            keep = (acc[:, _W] > 0) & (acc[:, _NEAR] > 0)
            keep &= gain * alpha * acc[:, _S] >= float(cfg["output"]["min_spot_counts_adu"])
            if alpha <= 0:
                keep &= False
            a, h, nm = acc[keep], hkl[keep], nom[keep]
            if len(a) == 0:
                continue
            W, S = a[:, _W], a[:, _S]
            l1, l2, ang, vx, vy, vxy = (v.numpy() for v in _principal(torch.from_numpy(a)))
            x, y = a[:, _X] / S, a[:, _Y] / S
            E = a[:, _E] / W
            sE = np.sqrt(np.clip(a[:, _EE] / W - E ** 2, 0, None))
            order = np.gcd.reduce(np.abs(h), axis=1)
            base = h // order[:, None]
            ix, iy, on, hidden, cut = geometry(x, y, vx, vy)
            frac = np.clip(a[:, _SREC] / S, 0.0, 1.0)
            counts = gain * alpha * S
            recorded = gain * alpha * a[:, _SREC]
            area = np.maximum(1.0, 4 * math.pi * np.sqrt((l1 + s2) * (l2 + s2)))
            shot = gain ** 2 * alpha * a[:, _Q] * frac
            noise_var = shot + area * (bg_var[iy, ix] + read ** 2)
            parts.append(dict(
                crystal=np.full(len(a), ci), material=np.array([name] * len(a)),
                h=h[:, 0], k=h[:, 1], l=h[:, 2],
                h0=base[:, 0], k0=base[:, 1], l0=base[:, 2], order=order,
                x_px=x, y_px=y,
                sigma_x_px=np.sqrt(vx), sigma_y_px=np.sqrt(vy),
                cov_xy_px2=vxy,
                major_px=np.sqrt(l1), minor_px=np.sqrt(l2), angle_deg=ang,
                energy_keV=E, energy_sigma_keV=sE,
                two_theta_deg=a[:, _TT] / W, F2=a[:, _F2] / W,
                photons=alpha * W, counts_adu=counts,
                recorded_counts_adu=recorded, recorded_fraction=frac,
                snr_estimate=recorded / np.sqrt(np.maximum(noise_var, 1e-300)),
                nominal_x_px=nm[:, 0], nominal_y_px=nm[:, 1],
                nominal_energy_keV=nm[:, 2],
                n_eff=W ** 2 / np.maximum(a[:, _W2], 1e-300),
                on_panel=on, masked=hidden, truncated=cut | (frac < 0.999),
                shot_var=shot,
            ))
        if not parts:
            return _empty(_SPOT_COLUMNS), _empty(_PEAK_COLUMNS)
        spots = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
        order = np.argsort(-spots["counts_adu"], kind="stable")
        spots = {k: v[order] for k, v in spots.items()}

        # merge harmonics (same crystal, same primitive hkl)
        key = np.stack([spots["crystal"], spots["h0"], spots["k0"], spots["l0"]], axis=1)
        uniq, first, inv = np.unique(key, axis=0, return_index=True, return_inverse=True)
        inv = np.asarray(inv).reshape(-1)
        n = len(uniq)
        add = lambda v: np.bincount(inv, weights=v, minlength=n)
        s = spots
        counts = add(s["counts_adu"])
        recorded = add(s["recorded_counts_adu"])
        safe = np.maximum(counts, 1e-300)
        x = add(s["counts_adu"] * s["x_px"]) / safe
        y = add(s["counts_adu"] * s["y_px"]) / safe
        b = first                    # rows are sorted by counts: first = brightest
        ix, iy, on, hidden, _ = geometry(
            x, y, s["sigma_x_px"][b] ** 2, s["sigma_y_px"][b] ** 2)
        area = np.maximum(1.0, 4 * math.pi * np.sqrt(
            (s["major_px"][b] ** 2 + s2) * (s["minor_px"][b] ** 2 + s2)))
        var = add(s["shot_var"]) + area * (bg_var[iy, ix] + read ** 2)
        peaks = dict(
            crystal=uniq[:, 0], h0=uniq[:, 1], k0=uniq[:, 2], l0=uniq[:, 3],
            x_px=x, y_px=y, counts_adu=counts, photons=add(s["photons"]),
            recorded_counts_adu=recorded, recorded_fraction=recorded / safe,
            snr_estimate=recorded / np.sqrt(np.maximum(var, 1e-300)),
            n_harmonics=np.bincount(inv, minlength=n),
            main_order=s["order"][b], main_energy_keV=s["energy_keV"][b],
            major_px=s["major_px"][b], minor_px=s["minor_px"][b],
            angle_deg=s["angle_deg"][b], on_panel=on, masked=hidden,
            truncated=add(s["truncated"].astype(float)) > 0,
        )
        order = np.argsort(-peaks["counts_adu"], kind="stable")
        peaks = {k: v[order] for k, v in peaks.items()}
        del spots["shot_var"]
        return spots, peaks


_INT = {"crystal", "h", "k", "l", "h0", "k0", "l0", "order", "n_harmonics", "main_order"}
_BOOL = {"on_panel", "masked", "truncated"}
_SPOT_COLUMNS = (
    "crystal material h k l h0 k0 l0 order x_px y_px sigma_x_px sigma_y_px cov_xy_px2 "
    "major_px minor_px angle_deg energy_keV energy_sigma_keV two_theta_deg F2 photons "
    "counts_adu recorded_counts_adu recorded_fraction snr_estimate nominal_x_px "
    "nominal_y_px nominal_energy_keV n_eff on_panel masked truncated").split()
_PEAK_COLUMNS = (
    "crystal h0 k0 l0 x_px y_px counts_adu photons recorded_counts_adu "
    "recorded_fraction snr_estimate n_harmonics main_order main_energy_keV major_px "
    "minor_px angle_deg on_panel masked truncated").split()


def _empty(columns: list) -> dict:
    """A table with every column and no rows."""
    kind = lambda c: ("U1" if c == "material" else np.int64 if c in _INT
                      else bool if c in _BOOL else np.float64)
    return {c: np.zeros(0, dtype=kind(c)) for c in columns}


def _pick(table: Tensor, row: Tensor, E: Tensor, e0: float, de: float) -> Tensor:
    """``table[row]`` linearly interpolated at energy ``E`` (one row per ray)."""
    n = table.shape[1]
    u = ((E - e0) / de).clamp(0.0, n - 1.000001)
    i = u.floor().long()
    w = u - i
    return (table[row, i].double() * (1 - w) + table[row, i + 1].double() * w)


def _principal(a: Tensor):
    """Eigen-analysis of each accumulator row's position covariance.

    Returns (major variance, minor variance, major-axis angle in degrees from
    +x towards +y, var_x, var_y, cov_xy).
    """
    W = a[:, _S]
    mx, my = a[:, _X] / W, a[:, _Y] / W
    vx = (a[:, _XX] / W - mx * mx).clamp_min(0)
    vy = (a[:, _YY] / W - my * my).clamp_min(0)
    vxy = a[:, _XY] / W - mx * my
    half = 0.5 * (vx + vy)
    diff = torch.sqrt((0.5 * (vx - vy)) ** 2 + vxy ** 2)
    l1, l2 = half + diff, (half - diff).clamp_min(0)
    ang = torch.rad2deg(0.5 * torch.atan2(2 * vxy, vx - vy))
    return l1, l2, ang, vx, vy, vxy


def simulate(config, seed: Optional[int] = None, device: str = "cpu") -> SimulationResult:
    """One-call convenience wrapper around :class:`Simulator`."""
    return Simulator(config, device=device).run(seed=seed)
