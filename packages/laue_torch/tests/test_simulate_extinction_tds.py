"""Extinction and thermal diffuse scattering in laue_torch.simulate.

The physics kernels (closed-form block factor, mosaic factor against an ODE
solution, Christoffel inverse, isotropic limit) are tested in midas_hkls
(tests/test_mosaic_extinction_and_diffuse.py). Here: the per-ray application in
the simulator, against midas_hkls's own scalar functions, and the diffuse
normalisation against a direct numerical integral over wavelength and detector
direction (not over reciprocal space) of the diffuse intensity.
"""

from __future__ import annotations

import copy
import math

import numpy as np
import pytest
import torch

from laue_torch.simulate import Simulator
from laue_torch.simulate.extinction import Extinction, polarization_shares
from laue_torch.simulate.tds import TDS, parse_tds

from .test_simulate import base_config, run

pytestmark = pytest.mark.unit

HC_A = 12.398419739          # keV Angstrom
HC_NM = 1.2398419739         # keV nm
NI = {"C11": 246.5, "C12": 147.3, "C44": 124.7}      # GPa


# ── extinction ────────────────────────────────────────────────────────────

def test_extinction_config_validation():
    base = base_config()

    def bad(ext, match):
        cfg = copy.deepcopy(base)
        cfg["crystals"][0]["extinction"] = ext
        with pytest.raises(ValueError, match=match):
            Simulator(cfg)

    bad({}, "needs block_um")
    bad({"mosaic_sigma_deg": 0.01}, "go together")
    bad({"path_um": 5.0}, "needs block_um")
    bad({"block_um": -1.0}, "block_um")
    bad({"block_um": 1.0, "geometry": "diagonal"}, "geometry")
    bad({"block_um": 1.0, "thickness": 3}, "unknown keys")
    cfg = copy.deepcopy(base)
    cfg["crystals"][0]["extinction"] = {"block_um": 1, "mosaic_sigma_deg": "spread",
                                        "path_um": 5}
    with pytest.raises(ValueError, match="needs the crystal to have a spread"):
        Simulator(cfg).run(seed=0)


def test_polarization_shares_reproduce_midas_polarization():
    from laue_torch.simulate.detector import polarization

    rng = np.random.default_rng(1)
    kf = torch.as_tensor(rng.normal(size=(50, 3)), dtype=torch.float64)
    kf = kf / kf.norm(dim=-1, keepdim=True)
    for p in (0.5, 0.8, 0.99):
        sig, pi_ = polarization_shares(kf, p)
        assert torch.allclose(sig + pi_, torch.ones_like(sig))
        total = sig + pi_ * kf[:, 2] ** 2          # cos(2 theta) = kf_z
        assert torch.allclose(total, polarization(kf, p), atol=1e-12)


def _darwin_fraction(kind, sigma_t):
    """Diffracted fraction of the two-beam energy-transfer equations by ODE integration
    (``scipy.linalg.expm`` for Laue; shooting for Bragg), independent of any closed form."""
    from scipy.integrate import solve_ivp
    from scipy.linalg import expm

    s = float(sigma_t)
    if kind == "laue":
        return float((expm(s * np.array([[-1.0, 1.0], [1.0, -1.0]])) @ [1.0, 0.0])[1])
    rhs = lambda _z, y: [-y[0] + y[1], -y[0] + y[1]]
    ya = solve_ivp(rhs, [0.0, s], [1.0, 0.0], rtol=1e-11, atol=1e-13).y[:, -1]
    yb = solve_ivp(rhs, [0.0, s], [0.0, 1.0], rtol=1e-11, atol=1e-13).y[:, -1]
    return float(-ya[1] / yb[1])


def _direct_factor(E, F2, twotheta_deg, volume_A3, block_um, eta, path_um, kind):
    """The extinction factor of one unpolarised-beam spot, from midas_hkls's own
    (quadrature) functions and the ODE-integrated secondary factor."""
    from midas_hkls.extinction import extinction_length_um, laue_extinction_factor
    from scipy.integrate import quad

    lam = HC_A / E
    th = math.radians(twotheta_deg) / 2
    c2 = abs(math.cos(2 * th))
    F = math.sqrt(F2)
    out = {}
    for name, C in (("sigma", 1.0), ("pi", c2)):
        lam_ext = extinction_length_um(F, unit_cell_volume_A3=volume_A3, wavelength_A=lam,
                                       theta_deg=math.degrees(th), polarization_factor=C)
        y = 1.0
        if block_um:
            y = float(laue_extinction_factor(block_um, lam_ext))
        yp = y
        if eta:
            lam_ext_A = lam_ext * 1e4
            q = (math.pi * math.cos(th) / lam_ext_A) ** 2 * lam / math.sin(2 * th)   # 1/A
            x = q * yp * path_um * 1e4 / (math.sqrt(2 * math.pi) * eta)

            def f(u):
                return _darwin_fraction(kind, x * math.exp(-0.5 * u * u))
            val, _ = quad(f, -12, 12, epsabs=1e-12, epsrel=1e-10, limit=400)
            y = yp * val / (x * math.sqrt(2 * math.pi))
        out[name] = y
    return (out["sigma"] + c2 ** 2 * out["pi"]) / (1 + c2 ** 2)


def _point_crystal_cfg(**ext):
    cfg = base_config(beam={"spectrum": {"type": "flat", "e_min_keV": 10, "e_max_keV": 30},
                            "polarization_horizontal_fraction": 0.5})
    cfg["exposure"] = {"scale": 1.0}
    cfg["crystals"][0]["extinction"] = ext
    return cfg


@pytest.mark.parametrize("ext", [
    {"block_um": 2.0},
    {"block_um": 0.4},
    {"mosaic_sigma_deg": 0.02, "path_um": 20.0},
    {"block_um": 3.0, "mosaic_sigma_deg": 0.05, "path_um": 40.0},
    {"mosaic_sigma_deg": 0.02, "path_um": 20.0, "geometry": "bragg"},
])
def test_spot_extinction_factor_matches_independent_evaluation(ext):
    cfg = _point_crystal_cfg(**ext)
    sim, res = run(cfg, seed=0, noise=False)
    plain_cfg = _point_crystal_cfg(block_um=1.0)
    plain_cfg["crystals"][0]["extinction"] = None
    _, ref = run(plain_cfg, seed=0, noise=False)
    s, r = res.spots, ref.spots
    assert len(s["h"]) >= 10
    vol = sim.phase("Ni").volume_A3
    eta = None if "mosaic_sigma_deg" not in ext else math.radians(ext["mosaic_sigma_deg"])
    key = lambda t: {(a, b, c): i for i, (a, b, c) in enumerate(zip(t["h"], t["k"], t["l"]))}
    kr = key(r)
    checked = 0
    for j in range(len(s["h"])):
        i = kr.get((s["h"][j], s["k"][j], s["l"][j]))
        if i is None:
            continue
        want = _direct_factor(s["energy_keV"][j], s["F2"][j], s["two_theta_deg"][j], vol,
                              ext.get("block_um"), eta, ext.get("path_um"),
                              ext.get("geometry", "laue"))
        got = s["photons"][j] / r["photons"][i]
        assert got == pytest.approx(want, rel=2e-4), (s["h"][j], s["k"][j], s["l"][j])
        assert s["extinction_factor"][j] == pytest.approx(want, rel=2e-4)
        checked += 1
    assert checked >= 10
    # something really is being lost: the strongest reflections lose the most
    assert s["extinction_factor"].min() < 0.97 or ext.get("block_um") == 0.4


def test_extinction_hits_strong_reflections_more_than_weak():
    cfg = _point_crystal_cfg(block_um=4.0)
    _, res = run(cfg, seed=0, noise=False)
    s = res.spots
    order = np.argsort(-s["F2"])
    strong, weak = order[:5], order[-5:]
    assert s["extinction_factor"][strong].mean() < s["extinction_factor"][weak].mean() - 0.05


def test_no_extinction_is_unity_and_unchanged():
    cfg = base_config()
    cfg["exposure"] = {"scale": 1.0}
    _, a = run(cfg, seed=0, noise=False)
    assert np.all(a.spots["extinction_factor"] == pytest.approx(1.0))


def test_extinction_needs_atoms():
    cfg = base_config()
    cfg["materials"] = {"Ni": {"space_group": 225, "lattice_nm": [0.35238] * 3 + [90] * 3}}
    cfg["crystals"][0]["extinction"] = {"block_um": 1.0}
    with pytest.raises(ValueError, match="needs a material with atoms"):
        run(cfg, seed=0)


def test_extinction_mosaic_from_spread():
    cfg = _point_crystal_cfg(mosaic_sigma_deg="spread", path_um=20.0)
    cfg["crystals"][0]["spread"] = {"sigma_deg": 0.02}
    sim, res = run(cfg, seed=0, noise=False)
    e = Extinction(res.config["crystals"][0]["extinction"], 1.0, np.eye(3) * math.radians(0.02), 0.5)
    assert math.degrees(e.eta) == pytest.approx(0.02, rel=1e-12)
    assert res.info["extinction"][0]["mosaic_sigma_deg"] == pytest.approx(0.02, rel=1e-9)
    assert res.spots["extinction_factor"].min() < 1.0


def test_tds_config_validation():
    ok = {"temperature_K": 300, "elastic_GPa": NI}
    assert parse_tds(ok, 0)["rays"] == 4096
    assert parse_tds(None, 0) is None
    for bad, match in [
        ({"elastic_GPa": NI}, "temperature_K"),
        ({"temperature_K": 300}, "elastic_GPa"),
        ({**ok, "elastic_GPa": {"C11": 1, "C12": 2}}, "cubic"),
        ({**ok, "elastic_GPa": {"C11": 100, "C12": 200, "C44": 50}}, "not positive definite"),
        ({**ok, "elastic_GPa": np.eye(5).tolist()}, "6x6"),
        ({**ok, "elastic_GPa": (np.eye(6) + np.triu(np.ones((6, 6)))).tolist()}, "symmetric"),
        ({**ok, "temperature_K": -1}, "temperature_K"),
        ({**ok, "cutoff": 0}, "cutoff"),
        ({**ok, "rays": 0}, "rays"),
        ({**ok, "scale": -1}, "scale"),
        ({**ok, "debye": 3}, "unknown keys"),
    ]:
        with pytest.raises(ValueError, match=match):
            parse_tds(bad, 0)
    hexa = parse_tds({"temperature_K": 300, "elastic_GPa": {
        "C11": 160, "C12": 90, "C13": 66, "C33": 181, "C44": 46}}, 0)
    assert TDS(hexa, 35.0, 1, "cpu").C4.shape == (3, 3, 3, 3)


# ── TDS in the simulator ──────────────────────────────────────────────────

def _tds_cfg(rays=4096, **tds):
    cfg = base_config(
        detector={"n_pixels": [160, 120], "pixel_size_um": [500, 500], "distance_mm": 100,
                  "beam_center_px": [80.0, 60.0], "psf": {"type": "gaussian", "sigma_px": 1.0},
                  "dtype": "float32", "saturation_adu": 1e9},
        beam={"spectrum": {"type": "flat", "e_min_keV": 14, "e_max_keV": 22},
              "polarization_horizontal_fraction": 0.5})
    cfg["materials"] = {"Ni": {"space_group": 225, "lattice_nm": [0.35238] * 3 + [90] * 3,
                               "atoms": ["Ni 0 0 0 1.0 0.4"], "anomalous": False}}
    cfg["exposure"] = {"scale": 1.0}
    cfg["crystals"][0]["tds"] = {"temperature_K": 300, "elastic_GPa": NI, "rays": rays, **tds}
    return cfg


def _reference_tds_signal(sim, res, margin, step=2):
    """Expected sum of the TDS image over the interior pixels, in the
    simulator's weight units, from an integral over wavelength and detector
    direction of the diffuse intensity (the reciprocal-space Jacobian is
    never used).

    W_D(G) = s0 F^2 / V^2 * k_B T / (pi HC^2) * int dk dOmega P(Omega) Q.Gamma^-1.Q / q^2
    with Q = k (kf - z), q = Q - G, |q| < q_cut, k in the band, flat spectrum s0.
    """
    from laue_torch.geometry import reciprocal_matrix

    cfg = res.config
    phase = sim.phase("Ni")
    t = TDS(parse_tds(cfg["crystals"][0]["tds"], 0), phase.volume_A3, 4, "cpu")
    e0, e1 = cfg["beam"]["spectrum"]["e_min_keV"], cfg["beam"]["spectrum"]["e_max_keV"]
    s0 = float(sim.spectrum(torch.tensor([0.5 * (e0 + e1)], dtype=torch.float64))[0])
    k0, k1 = (2 * math.pi * e / HC_NM for e in (e0, e1))
    U = np.array(res.orientations[0])
    a = 0.35238
    # every node of the fcc lattice that can matter
    nmax = int(math.ceil((2 * k1 + t.q_cut) * a / (2 * math.pi)))
    r = np.arange(-nmax, nmax + 1)
    h = np.stack(np.meshgrid(r, r, r, indexing="ij"), -1).reshape(-1, 3)
    par = h % 2
    h = h[(par.sum(1) == 0) | (par.sum(1) == 3)]
    h = h[(h != 0).any(1)]
    G = (2 * math.pi / a) * h                                  # crystal frame, 1/nm
    keep = np.linalg.norm(G, axis=1) < 2 * k1 + t.q_cut
    h, G = h[keep], G[keep]
    F2 = phase.f2_table(torch.as_tensor(h), e0, e1)[0][:, 0].double().numpy()
    # pixel directions on an interior sub-grid
    det = sim.det
    Nx, Ny = det.n_pix
    xs = np.arange(margin, Nx - margin, step) + 0.5 * (step - 1)
    ys = np.arange(margin, Ny - margin, step) + 0.5 * (step - 1)
    xx, yy = np.meshgrid(xs, ys)
    v = det.lab_points(torch.as_tensor(xx, dtype=torch.float64), torch.as_tensor(yy, dtype=torch.float64))
    r_m = v.norm(dim=-1)
    kf = (v / r_m[..., None]).numpy().reshape(-1, 3)
    cosa = (det.P[2] / r_m).numpy().reshape(-1)
    px_area = det.px_m[0] * det.px_m[1]
    dOmega = px_area * cosa / r_m.numpy().reshape(-1) ** 2 * step * step
    d = kf - np.array([0.0, 0.0, 1.0])                         # Q = k d (lab)
    d2 = (d ** 2).sum(1)
    P = 0.5 * (1 + kf[:, 2] ** 2)
    kT = 1.380649e-23 * 300 / 1e-18
    gl_x, gl_w = np.polynomial.legendre.leggauss(64)
    total = 0.0
    Gl = G @ U.T                                               # lab frame nodes
    for lo in range(0, len(kf), 400):
        sl = slice(lo, lo + 400)
        dd, dd2 = d[sl], d2[sl]
        dG = dd @ Gl.T                                         # (p, n)
        with np.errstate(invalid="ignore", divide="ignore"):     # forward direction: d = 0
            b2 = (Gl ** 2).sum(1)[None, :] - dG ** 2 / dd2[:, None]
        b2 = np.where(np.isfinite(b2), b2, -1.0)
        reach = t.q_cut ** 2 - b2
        pi_, ni_ = np.nonzero(reach > 0)
        if len(pi_) == 0:
            continue
        b = np.sqrt(np.maximum(b2[pi_, ni_], 1e-12))
        half = np.sqrt(reach[pi_, ni_])
        tc = dG[pi_, ni_] / np.sqrt(dd2[pi_])                  # position of the node along the line
        norm = np.sqrt(dd2[pi_])
        # coordinate along the line, tl = k |d| - tc (distance from the closest approach)
        lo_t = np.maximum(k0 * norm - tc, -half)
        hi_t = np.minimum(k1 * norm - tc, half)
        ok = hi_t > lo_t
        if not ok.any():
            continue
        pi_, ni_, b, lo_t, hi_t, norm = (v_[ok] for v_ in (pi_, ni_, b, lo_t, hi_t, norm))
        phi0, phi1 = np.arctan(lo_t / b), np.arctan(hi_t / b)
        phi = 0.5 * (phi1 - phi0)[:, None] * gl_x[None, :] + 0.5 * (phi1 + phi0)[:, None]
        wphi = 0.5 * (phi1 - phi0)[:, None] * gl_w[None, :]
        tt = b[:, None] * np.tan(phi)                          # along-line offset
        # point Q on the line: closest-approach point + tt * unit(d); q = Q - G
        dhat = dd[pi_] / norm[:, None]
        gl = Gl[ni_]
        foot = (dhat * (gl * dhat).sum(1, keepdims=True))      # projection of G on the line
        Q = foot[:, None, :] + tt[..., None] * dhat[:, None, :]
        q = Q - gl[:, None, :]
        qn = np.linalg.norm(q, axis=-1)
        Qc = Q @ U                                             # back to the crystal frame
        qc = q @ U
        qh = qc / qn[..., None]
        gam = np.empty(qh.shape[:-1] + (3, 3))
        c11, c12, c44 = NI["C11"], NI["C12"], NI["C44"]
        n1, n2, n3 = qh[..., 0], qh[..., 1], qh[..., 2]
        gam[..., 0, 0] = c11 * n1 ** 2 + c44 * (n2 ** 2 + n3 ** 2)
        gam[..., 1, 1] = c11 * n2 ** 2 + c44 * (n1 ** 2 + n3 ** 2)
        gam[..., 2, 2] = c11 * n3 ** 2 + c44 * (n1 ** 2 + n2 ** 2)
        gam[..., 0, 1] = gam[..., 1, 0] = (c12 + c44) * n1 * n2
        gam[..., 0, 2] = gam[..., 2, 0] = (c12 + c44) * n1 * n3
        gam[..., 1, 2] = gam[..., 2, 1] = (c12 + c44) * n2 * n3
        quad = np.einsum("pti,ptij,ptj->pt", Qc, np.linalg.inv(gam), Qc)
        # int dt / q^2 * f = int dphi / b * f   (t = b tan phi, q^2 = b^2 + t^2)
        integral = (quad * wphi).sum(1) / b / norm             # dk = dt / |d|
        pp = P[sl][pi_]
        dom = dOmega[sl][pi_]
        total += float((s0 * F2[ni_] / phase.volume_A3 ** 2 * kT / (math.pi * HC_NM ** 2)
                        * pp * integral * dom).sum())
    return total


def test_tds_total_matches_direct_integral_over_wavelength_and_direction():
    cfg = _tds_cfg(rays=1 << 14)
    sim, res = run(cfg, seed=2, noise=False)
    margin = 14
    got = float(res.tds_adu[margin:-margin, margin:-margin].sum())
    want = _reference_tds_signal(sim, res, margin)
    assert got > 0 and want > 0
    assert got == pytest.approx(want, rel=0.03), (got, want, res.info["tds"])


def test_tds_is_linear_in_temperature_and_scale_and_off_by_default():
    a = run(_tds_cfg(rays=512), seed=1, noise=False)[1]
    b = run(_tds_cfg(rays=512, temperature_K=600), seed=1, noise=False)[1]
    c = run(_tds_cfg(rays=512, scale=0.5), seed=1, noise=False)[1]
    assert np.allclose(b.tds_adu, 2 * a.tds_adu, rtol=1e-4, atol=0)
    assert np.allclose(c.tds_adu, 0.5 * a.tds_adu, rtol=1e-4, atol=0)
    assert np.array_equal(a.bragg_adu, b.bragg_adu)
    cfg = _tds_cfg()
    cfg["crystals"][0]["tds"] = None
    d = run(cfg, seed=1, noise=False)[1]
    assert d.tds_adu is None and "tds" not in d.info
    assert np.allclose(d.expected_adu, d.bragg_adu + d.background_adu)
    assert np.allclose(a.expected_adu, a.bragg_adu + a.tds_adu + a.background_adu, atol=1e-5)


def test_tds_peaks_at_the_bragg_spots_and_streaks_toward_them():
    """The diffuse cloud is centred on the nodes: the TDS image around a strong
    isolated spot is a cusp that falls with distance (its 1/q law)."""
    cfg = base_config()
    cfg["exposure"] = {"scale": 1.0}
    cfg["crystals"][0]["tds"] = {"temperature_K": 300, "elastic_GPa": NI, "rays": 1 << 14}
    sim, res = run(cfg, seed=3, noise=False)
    p = res.peaks
    Ny, Nx = res.tds_adu.shape
    ring = lambda img, x, y, r0, r1: img[
        (np.hypot(*np.meshgrid(np.arange(Nx) - x, np.arange(Ny) - y)) >= r0)
        & (np.hypot(*np.meshgrid(np.arange(Nx) - x, np.arange(Ny) - y)) < r1)].mean()
    ratios = []
    for i in np.argsort(-p["counts_adu"])[:12]:
        x, y = p["x_px"][i], p["y_px"][i]
        if 12 < x < Nx - 12 and 12 < y < Ny - 12:
            ratios.append(ring(res.tds_adu, x, y, 1, 3) / ring(res.tds_adu, x, y, 8, 11))
    assert len(ratios) >= 3 and np.median(ratios) > 1.5


def test_tds_needs_atoms_and_warns_about_inconsistent_b():
    cfg = _tds_cfg()
    cfg["materials"]["Ni"].pop("atoms")
    with pytest.raises(ValueError, match="tds needs a material with atoms"):
        run(cfg, seed=0)
    cfg = _tds_cfg()
    cfg["materials"]["Ni"]["atoms"] = ["Ni 0 0 0 1.0 3.0"]
    res = run(cfg, seed=0, noise=False)[1]
    assert any("Debye-Waller B" in w for w in res.info["warnings"])
    ok = run(_tds_cfg(), seed=0, noise=False)[1]
    assert not any("Debye-Waller B" in w for w in ok.info["warnings"])
    assert ok.info["tds"][0]["b_structure_A2"] == pytest.approx(0.4)


def test_tds_and_extinction_saved_and_reproducible(tmp_path):
    import h5py
    import yaml

    cfg = _tds_cfg(rays=256)
    cfg["crystals"][0]["extinction"] = {"block_um": 2.0}
    cfg["output"] = {"min_spot_counts_adu": 0.0, "truth_images": True}
    sim, res = run(cfg, seed=4, noise=False)
    out = res.save(tmp_path / "f.h5")
    with h5py.File(out) as hf:
        assert hf["entry1/truth/tds_adu"].shape == res.tds_adu.shape
        assert "extinction_factor" in hf["entry1/truth/spots"]
        saved = yaml.safe_load(hf["entry1/config"][()])
    assert saved["crystals"][0]["tds"]["temperature_K"] == 300
    assert saved["crystals"][0]["extinction"]["block_um"] == 2.0
    again = Simulator(saved, dtype=torch.float64).run(seed=4, noise=False)
    assert np.array_equal(again.tds_adu, res.tds_adu)
    assert np.array_equal(again.bragg_adu, res.bragg_adu)


def test_diffuse_node_preselection_loses_nothing(monkeypatch):
    from laue_torch.simulate.engine import Simulator as Sim

    cfg = _tds_cfg(rays=1 << 12)
    _, kept = run(cfg, seed=2, noise=False)
    monkeypatch.setattr(Sim, "_diffuse_nodes",
                        lambda self, c, hk, B0, spec, s, q: torch.arange(hk.shape[0]))
    _, every = run(cfg, seed=2, noise=False)
    assert every.info["tds"][0]["nodes"] > 5 * kept.info["tds"][0]["nodes"]
    assert np.allclose(kept.tds_adu, every.tds_adu, rtol=1e-4, atol=1e-5 * kept.tds_adu.max())      # float32 grids, other summation order


def test_diffuse_scattering_follows_the_weights_of_a_long_orientation_list(tmp_path):
    """Half the weight on one row, half spread over 5000 equal rows elsewhere:
    the diffuse image must be half of each, with far fewer rays than rows."""
    from midas_stress.orientation import euler_to_orient_mat

    A = np.asarray(euler_to_orient_mat(np.radians([10.0, 20.0, 30.0]))).reshape(3, 3)
    B = np.asarray(euler_to_orient_mat(np.radians([70.0, 55.0, 15.0]))).reshape(3, 3)
    rows = np.vstack([np.r_[B.ravel(), 1e-4]] * 2500 + [np.r_[A.ravel(), 0.5]]
                     + [np.r_[B.ravel(), 1e-4]] * 2500)
    np.savetxt(tmp_path / "list.txt", rows)

    def diffuse(crystal):
        cfg = _tds_cfg(rays=1 << 11)
        cfg["sampling"] = {"n_samples": 5001, "oversample": 1}
        base = cfg["crystals"][0]
        for key in ("orientation", "spread"):
            base.pop(key, None)
        base.update(crystal)
        total = 0.0
        for seed in range(4):
            total = total + run(cfg, seed=seed, noise=False)[1].tds_adu.astype(np.float64)
        return total.ravel()

    cfg_scale = {"orientation": {"matrix": A.ravel().tolist()}}
    a = diffuse(cfg_scale)
    b = diffuse({"orientation": {"matrix": B.ravel().tolist()}})
    both = diffuse({"orientation_list": str(tmp_path / "list.txt")})
    fit = np.linalg.lstsq(np.stack([a, b], 1), both, rcond=None)[0]
    assert fit[0] / fit.sum() == pytest.approx(0.5, abs=0.12), fit


def test_diffuse_node_preselection_loses_nothing_for_widely_spread_lists(tmp_path, monkeypatch):
    """A weight-0 row far from the others only widens the search: it must not
    change which diffuse intensity is found."""
    from midas_stress.orientation import euler_to_orient_mat

    from laue_torch.simulate.engine import Simulator as Sim

    rows = [([200.0, 80.0, 120.0], 0.55), ([10.0, 20.0, 30.0], 0.45), ([70.0, 55.0, 15.0], 0.0)]
    np.savetxt(tmp_path / "list.txt", np.vstack(
        [np.r_[np.asarray(euler_to_orient_mat(np.radians(e))).ravel(), w] for e, w in rows]))
    cfg = _tds_cfg(rays=1 << 11)
    for key in ("orientation", "spread"):
        cfg["crystals"][0].pop(key, None)
    cfg["crystals"][0]["orientation_list"] = str(tmp_path / "list.txt")
    cfg["sampling"] = {"n_samples": 300, "oversample": 1}
    _, kept = run(cfg, seed=0, noise=False)
    monkeypatch.setattr(Sim, "_diffuse_nodes",
                        lambda self, c, hk, B0, spec, s, q: torch.arange(hk.shape[0]))
    _, every = run(cfg, seed=0, noise=False)
    assert float(kept.tds_adu.sum()) == pytest.approx(float(every.tds_adu.sum()), rel=1e-4)
    assert np.allclose(kept.tds_adu, every.tds_adu, rtol=1e-3, atol=1e-4 * every.tds_adu.max())
