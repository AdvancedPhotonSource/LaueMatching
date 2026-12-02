"""Detector geometry, background, masks and the noise chain.

All images here are (rows, cols) = (Y, X), the layout of a real frame.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Optional

import numpy as np
import torch
from torch import Tensor

from ..geometry import rodrigues_to_matrix
from .material import Absorber, build_absorber

__all__ = ["Detector", "AirAndWindows", "background", "apply_noise", "pixel_mask",
           "polarization"]

_AIR = ({"N": 0.7553, "O": 0.2318, "Ar": 0.0129}, 1.205e-3)


class Detector:
    """Flat-panel pose in the LaueMatching (34-ID) convention."""

    def __init__(self, cfg: dict, device: str = "cpu"):
        self.cfg = cfg
        self.n_pix = (int(cfg["n_pixels"][0]), int(cfg["n_pixels"][1]))
        size = np.atleast_1d(np.asarray(cfg["pixel_size_um"], float))
        self.px_um = (float(size[0]), float(size[-1]))
        self.px_m = (self.px_um[0] * 1e-6, self.px_um[1] * 1e-6)
        Nx, Ny = self.n_pix
        if cfg["distance_mm"] is not None:
            if cfg["R_rodrigues_rad"] is not None:
                raise ValueError("distance_mm/beam_center_px describes an untilted "
                                 "detector; use P_m and R_rodrigues_rad for a tilted one")
            bx, by = (float(v) for v in cfg["beam_center_px"])
            P = [(0.5 * (Nx - 1) - bx) * self.px_m[0],
                 (0.5 * (Ny - 1) - by) * self.px_m[1],
                 float(cfg["distance_mm"]) * 1e-3]
            R = [0.0, 0.0, 0.0]
        else:
            P = [float(v) for v in cfg["P_m"]]
            R = [float(v) for v in (cfg["R_rodrigues_rad"] or [0.0, 0.0, 0.0])]
        if P[2] <= 0:
            raise ValueError("the third element of P_m (plane distance) must be > 0")
        self.P = torch.tensor(P, dtype=torch.float64, device=device)
        rv = torch.tensor(R, dtype=torch.float64, device=device)
        self.R_mat = (rodrigues_to_matrix(rv) if float(rv.norm()) > 1e-12
                      else torch.eye(3, dtype=torch.float64, device=device))
        self.sensor: Optional[Absorber] = None
        self.sensor_um = 0.0
        if cfg["sensor"] is not None:
            s = dict(cfg["sensor"])
            if "thickness_um" not in s:
                raise ValueError("detector.sensor needs thickness_um")
            self.sensor_um = float(s.pop("thickness_um"))
            self.sensor = build_absorber(s)

    def lab_points(self, px: Tensor, py: Tensor) -> Tensor:
        """Lab-frame position (m) of detector pixel coordinates, shape (..., 3)."""
        Nx, Ny = self.n_pix
        det = torch.stack([
            (px - 0.5 * (Nx - 1)) * self.px_m[0] + self.P[0],
            (py - 0.5 * (Ny - 1)) * self.px_m[1] + self.P[1],
            self.P[2].expand_as(px),
        ], dim=-1)
        return torch.einsum("ij,...j->...i", self.R_mat, det)

    def bounding_cone(self) -> tuple[Tensor, float]:
        """Axis and half-angle of a cone from the origin containing the panel."""
        Nx, Ny = self.n_pix
        f = lambda v: torch.tensor(v, dtype=torch.float64, device=self.P.device)
        centre = self.lab_points(f(0.5 * (Nx - 1)), f(0.5 * (Ny - 1)))
        axis = centre / centre.norm()
        cx = f([-0.5, Nx - 0.5, -0.5, Nx - 0.5])
        cy = f([-0.5, -0.5, Ny - 0.5, Ny - 0.5])
        corners = self.lab_points(cx, cy)
        corners = corners / corners.norm(dim=-1, keepdim=True)
        half = float(torch.arccos((corners @ axis).clamp(-1, 1)).max())
        return axis, (half if half < math.pi / 2 else math.pi)

    def pixel_geometry(self) -> tuple[Tensor, Tensor, Tensor]:
        """Per pixel: unit direction from the origin, distance (m), cos(incidence)."""
        Nx, Ny = self.n_pix
        y = torch.arange(Ny, dtype=torch.float64, device=self.P.device)
        x = torch.arange(Nx, dtype=torch.float64, device=self.P.device)
        yy, xx = torch.meshgrid(y, x, indexing="ij")
        v = self.lab_points(xx, yy)
        r = v.norm(dim=-1)
        return v / r[..., None], r, self.P[2] / r

    def efficiency(self, E: Tensor, cos_a: Tensor) -> Tensor:
        """Fraction of photons absorbed in the sensor (1 when none is declared)."""
        if self.sensor is None:
            return torch.ones_like(E)
        mu = self.sensor.mu_per_um(E)
        return -torch.expm1(-mu * self.sensor_um / cos_a.clamp_min(1e-6))


class AirAndWindows:
    """Transmission of the flight path and of normal-incidence windows/filters."""

    def __init__(self, cfg: dict):
        self.air = Absorber(*_AIR) if cfg["air_path"] else None
        self.windows = []
        for w in cfg["windows"]:
            w = dict(w)
            if "thickness_um" not in w:
                raise ValueError("every attenuation window needs thickness_um")
            t = float(w.pop("thickness_um"))
            self.windows.append((build_absorber(w), t))

    def __call__(self, E: Tensor, path_m: Tensor) -> Tensor:
        tau = torch.zeros_like(E)
        if self.air is not None:
            tau = tau + self.air.mu_per_um(E) * path_m * 1e6
        for mat, t in self.windows:
            tau = tau + mat.mu_per_um(E) * t
        return torch.exp(-tau)


def polarization(kf: Tensor, horizontal_fraction: float) -> Tensor:
    """Polarisation factor of rays ``kf`` (lab frame: x horizontal, z beam)."""
    from midas_hkls.corrections import polarization_factor

    two_theta = torch.rad2deg(torch.arccos(kf[..., 2].clamp(-1.0, 1.0)))
    eta = torch.rad2deg(torch.atan2(kf[..., 1], kf[..., 0]))   # 0 = horizontal
    return polarization_factor(two_theta, eta,
                               pol_fraction=2.0 * horizontal_fraction - 1.0,
                               pol_plane_eta_deg=0.0)


def pixel_mask(det: Detector) -> Tensor:
    """Boolean (Ny, Nx): True where a gap or beamstop hides the pixel."""
    Nx, Ny = det.n_pix
    m = torch.zeros(Ny, Nx, dtype=torch.bool)
    for gap in det.cfg["gaps"]:
        bad = set(gap) - {"x", "y"}
        if bad or not gap:
            raise ValueError("each detector gap is {x: [x0, x1]} and/or {y: [y0, y1]}")
        x0, x1 = gap.get("x", [0, Nx - 1])
        y0, y1 = gap.get("y", [0, Ny - 1])
        if x0 > x1 or y0 > y1:
            raise ValueError(f"detector gap {gap}: each range is [first, last]")
        # clip both ends to the panel (a gap may lie partly or wholly off it)
        cut = lambda lo, hi, n: slice(min(max(int(lo), 0), n),
                                      min(max(int(hi) + 1, 0), n))
        m[cut(y0, y1, Ny), cut(x0, x1, Nx)] = True
    if det.cfg["mask_circles"]:
        yy, xx = torch.meshgrid(torch.arange(Ny), torch.arange(Nx), indexing="ij")
        for cx, cy, r in det.cfg["mask_circles"]:
            m |= (xx - float(cx)) ** 2 + (yy - float(cy)) ** 2 <= float(r) ** 2
    return m


def _shape_to_level(shape: Tensor, level: float) -> Tensor:
    peak = float(shape.max())
    return shape * (level / peak) if peak > 0 else shape * 0.0


def _load_image(cfg: dict, base_dir: Path, n_pix: tuple[int, int]) -> np.ndarray:
    bad = set(cfg) - {"file", "dataset", "scale", "subtract"}
    if bad:
        raise ValueError(f"unknown keys in background.image: {sorted(bad)}")
    path = Path(base_dir) / cfg["file"]
    if path.suffix in (".h5", ".hdf5"):
        import h5py

        with h5py.File(path, "r") as hf:
            img = np.asarray(hf[cfg.get("dataset", "/entry1/data/data")], dtype=np.float64)
    elif path.suffix == ".npy":
        img = np.asarray(np.load(path), dtype=np.float64)
    else:
        from PIL import Image

        img = np.asarray(Image.open(path), dtype=np.float64)
    img = np.squeeze(img)
    if not np.isfinite(img).all():
        raise ValueError(f"background image {path} contains NaN or infinity")
    Nx, Ny = n_pix
    if img.shape != (Ny, Nx):
        raise ValueError(f"background image is {img.shape}, detector frame is "
                         f"(rows, cols) = ({Ny}, {Nx})")
    img = (img - float(cfg.get("subtract", 0.0))) * float(cfg.get("scale", 1.0))
    return np.clip(img, 0.0, None)


def background(
    cfg: dict, det: Detector, atten: AirAndWindows, mean_energy: float,
    horizontal_fraction: float, base_dir: Path, rng: torch.Generator,
    sample_exit=None, front=None,
) -> tuple[Tensor, Tensor]:
    """Mean background as (ADU above offset, shot-noise variance in ADU^2).

    Every level is the value, in ADU, of that component's brightest pixel.
    ``front(direction)`` marks directions that can leave a bulk sample;
    ``sample_exit(direction, E_keV)`` is the escape factor of its fluorescence.
    """
    Nx, Ny = det.n_pix
    gain = float(det.cfg["gain_adu_per_photon"])
    energy_resp = det.cfg["response"] == "energy"
    e_ref = float(det.cfg["reference_energy_keV"])
    adu = torch.zeros(Ny, Nx, dtype=torch.float64)
    var = torch.zeros(Ny, Nx, dtype=torch.float64)

    def add(comp: Tensor, E: float) -> None:
        nonlocal adu, var
        per_photon = gain * (E / e_ref if energy_resp else 1.0)
        adu = adu + comp
        var = var + comp * per_photon

    if cfg["constant_adu"]:
        add(torch.full((Ny, Nx), float(cfg["constant_adu"]), dtype=torch.float64), e_ref)

    fluo = cfg["fluorescence"]
    if fluo is not None or cfg["scatter_adu"]:
        direction, r, cos_a = det.pixel_geometry()
        solid = cos_a / r ** 2
    if fluo is not None:
        need = {"level_adu", "energy_keV"}
        if not need <= set(fluo) <= need | {"material"}:
            raise ValueError("background.fluorescence is {level_adu, energy_keV, "
                             "material (optional)}")
        E = torch.full_like(r, float(fluo["energy_keV"]))
        shape = solid * atten(E, r) * det.efficiency(E, cos_a)
        if front is not None:
            shape = shape * front(direction)
        if sample_exit is not None:
            shape = shape * sample_exit(direction, float(fluo["energy_keV"]))
        add(_shape_to_level(shape, float(fluo["level_adu"])).cpu(), float(fluo["energy_keV"]))
    if cfg["scatter_adu"]:
        E = torch.full_like(r, float(mean_energy))
        shape = (solid * polarization(direction, horizontal_fraction)
                 * atten(E, r) * det.efficiency(E, cos_a))
        if front is not None:
            shape = shape * front(direction)
        add(_shape_to_level(shape, float(cfg["scatter_adu"])).cpu(), float(mean_energy))
    if cfg["image"] is not None:
        add(torch.from_numpy(_load_image(cfg["image"], base_dir, det.n_pix)), e_ref)

    sr = cfg["smooth_random"]
    if sr is not None:
        bad = set(sr) - {"amplitude", "scale_px"}
        if bad:
            raise ValueError(f"unknown keys in background.smooth_random: {sorted(bad)}")
        scale = float(sr["scale_px"])
        shape = (max(2, int(math.ceil(Ny / scale)) + 1), max(2, int(math.ceil(Nx / scale)) + 1))
        coarse = torch.randn(shape, generator=rng, dtype=torch.float64)
        field = torch.nn.functional.interpolate(
            coarse[None, None], size=(Ny, Nx), mode="bicubic", align_corners=True)[0, 0]
        mult = (1.0 + float(sr["amplitude"]) * field).clamp_min(0.0)
        adu, var = adu * mult, var * mult
    return adu, var


_FIXED: dict = {}


def _fixed_pattern(seed: int, Ny: int, Nx: int):
    """Flat-field, hot/dead-pixel draws of a detector: they depend only on
    ``fixed_pattern_seed`` and the shape, so they are drawn once per process
    (three 4096 x 4096 double draws cost ~0.3 s a frame otherwise)."""
    key = (seed, Ny, Nx)
    if key not in _FIXED:
        if len(_FIXED) > 2:
            _FIXED.clear()
        g = torch.Generator().manual_seed(
            int(np.random.SeedSequence([seed, 4]).generate_state(1, np.uint64)[0] >> 1))
        flat = torch.randn((Ny, Nx), generator=g, dtype=torch.float64)
        u = torch.rand((Ny, Nx), generator=g, dtype=torch.float64)
        level = torch.rand((Ny, Nx), generator=g, dtype=torch.float64)
        _FIXED[key] = (flat, u, level)
    return _FIXED[key]


_FIXED_DEV: dict = {}


def _fixed_on(key: tuple, flat, u, level, dev, precision):
    """The fixed-pattern arrays on a device, moved once (not once a frame).
    ``key`` is what the arrays depend on (seed and shape), never their identity."""
    key = key + (str(dev), precision)
    if key not in _FIXED_DEV:
        if len(_FIXED_DEV) > 2:
            _FIXED_DEV.clear()
        _FIXED_DEV[key] = tuple(t.to(dev, precision) for t in (flat, u, level))
    return _FIXED_DEV[key]


def apply_noise(
    expected_adu: Tensor, variance_adu: Tensor, det: Detector, mask: Tensor,
    poisson: bool, frame_rng: torch.Generator, quiet: bool = False,
    return_tensor: bool = False, precision: torch.dtype = torch.float64,
) -> tuple[np.ndarray, int]:
    """Turn the mean signal (above offset) into a recorded frame.

    The noise is drawn on ``frame_rng``'s device (a GPU run draws on the GPU:
    ten times faster; its realisation differs from a CPU run's).

    Shot noise is drawn as a scaled Poisson variable that has the right mean AND
    variance in every pixel: ``k ~ Poisson(mean^2 / var)``, signal
    ``k * var / mean``. For a single photon energy this is exactly photon
    counting; where energies mix in an integrating detector it matches the
    first two moments. ``quiet`` records the mean (no noise, no defects).

    Returns the frame and the number of saturated pixels.
    """
    c = det.cfg
    Ny, Nx = expected_adu.shape
    flat, hot_u, hot_level = _fixed_pattern(int(c["fixed_pattern_seed"]), Ny, Nx)

    dev = frame_rng.device
    mask = mask.to(dev)
    expected_adu, variance_adu = (t.to(dev, precision) for t in (expected_adu, variance_adu))
    if dev.type != "cpu" or precision != torch.float64:
        flat, hot_u, hot_level = _fixed_on((int(c["fixed_pattern_seed"]), Ny, Nx),
                                           flat, hot_u, hot_level, dev, precision)
    signal = expected_adu.clone()
    if poisson and not quiet:
        ok = (variance_adu > 0) & (expected_adu > 0)
        safe = torch.where(ok, variance_adu, torch.ones_like(variance_adu))
        lam = torch.where(ok, expected_adu ** 2 / safe, torch.zeros_like(safe))
        per = torch.where(ok, variance_adu / expected_adu.clamp_min(1e-300),
                          torch.zeros_like(safe))
        signal = torch.poisson(lam, generator=frame_rng) * per

    if c["flatfield_sigma"] and not quiet:
        signal = signal * (1.0 + float(c["flatfield_sigma"]) * flat).clamp_min(0.0)
    frame = signal + float(c["offset_adu"])
    if c["read_noise_adu"] and not quiet:
        frame = frame + float(c["read_noise_adu"]) * torch.randn(
            (Ny, Nx), generator=frame_rng, dtype=precision, device=dev)

    sat = float(c["saturation_adu"])
    if c["dtype"] != "float32":
        sat = float(min(math.floor(sat), np.iinfo(c["dtype"]).max))
    if not quiet:
        u, level = hot_u, hot_level
        hot = u < float(c["hot_pixel_fraction"])
        frame[hot] = sat * (0.2 + 0.8 * level[hot])
        dead = u > 1.0 - float(c["dead_pixel_fraction"])
        frame[dead] = 0.0

    mean_z = 0.0 if quiet else float(c["zingers_per_frame"])
    if mean_z > 0:
        n = int(torch.poisson(torch.tensor([mean_z], dtype=torch.float64, device=dev),
                              generator=frame_rng)[0])
        for _ in range(n):
            r = torch.rand(5, generator=frame_rng, dtype=torch.float64, device=dev).tolist()
            x0, y0 = r[0] * (Nx - 1), r[1] * (Ny - 1)
            length = 1 + int(r[2] ** 3 * 12)
            ang = r[3] * 2 * math.pi
            amp = sat * 10 ** (-2.0 * r[4])
            for k in range(length):
                x = int(round(x0 + k * math.cos(ang)))
                y = int(round(y0 + k * math.sin(ang)))
                if 0 <= x < Nx and 0 <= y < Ny:
                    frame[y, x] += amp

    n_sat = int(((frame >= sat) & ~mask).sum())
    frame = frame.clamp(0.0, sat)
    frame[mask] = float(c["mask_value_adu"])
    if return_tensor:                       # digitised, still on the device
        return (frame if c["dtype"] == "float32" else frame.round()), n_sat
    arr = frame.cpu().numpy()
    if c["dtype"] == "float32":
        return arr.astype(np.float32), n_sat
    return np.rint(arr).astype(c["dtype"]), n_sat
