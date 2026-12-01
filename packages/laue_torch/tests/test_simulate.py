"""laue_torch.simulate against independent references.

Each physics test compares the simulator with something computed another way:
the differentiable forward model, an autodiff Jacobian, a closed-form or
numerical integral, a direct midas_hkls call, or image moments.
"""

from __future__ import annotations

import copy
import math

import numpy as np
import pytest
import torch

from laue_torch import LaueForwardModel
from laue_torch.geometry import reciprocal_matrix
from laue_torch.jointfit.footprint import pixel_jacobian
from laue_torch.simulate import EXAMPLES, Simulator, resolve_config

pytestmark = pytest.mark.unit

HC_A = 12.398419739
NI_NM = [0.35238, 0.35238, 0.35238, 90, 90, 90]
U0 = [0.867151, 0.494088, 0.062670,
      -0.052670, 0.216095, -0.974957,
      -0.495254, 0.842135, 0.213410]


def base_config(**changes):
    """Small, non-square, noise-free transmission setup."""
    cfg = {
        "detector": {"n_pixels": [640, 480], "pixel_size_um": [500, 500],
                     "distance_mm": 100, "beam_center_px": [310.0, 250.0],
                     "psf": {"type": "gaussian", "sigma_px": 1.5},
                     "dtype": "float32", "saturation_adu": 1e9},
        "beam": {"spectrum": {"type": "flat", "e_min_keV": 10, "e_max_keV": 30}},
        "materials": {"Ni": {"space_group": 225, "lattice_nm": NI_NM,
                             "atoms": ["Ni 0 0 0 1.0 0.4"]}},
        "crystals": [{"material": "Ni", "orientation": {"matrix": U0}}],
        "noise": {"poisson": False},
        "output": {"min_spot_counts_adu": 0.0},
    }
    for key, val in changes.items():
        if isinstance(val, dict) and key in cfg and key != "materials":
            cfg[key] = {**cfg[key], **val}
        else:
            cfg[key] = val
    return cfg


def run(cfg, **kw):
    sim = Simulator(copy.deepcopy(cfg), dtype=torch.float64)
    return sim, sim.run(**kw)


def forward_aux(sim, U, lattice_nm, hkls, band):
    """Pixel positions from the differentiable model for given reflections."""
    det = sim.det
    model = LaueForwardModel(hkls, det.n_pix, det.px_m, psf_sigma=1.0,
                             rotation="matrix", detector_rotation="matrix", hard=True)
    _, aux = model(U, torch.tensor(lattice_nm, dtype=torch.float64), det.P,
                   det.R_mat, E_range=band, return_aux=True)
    return aux


def isolated(result, n=6, margin=25, factor=1.0, floor=1e-6):
    """Indices of strong peaks far from edges and from other bright peaks."""
    p = result.peaks
    Ny, Nx = result.bragg_adu.shape
    xy = np.stack([p["x_px"], p["y_px"]], 1)
    out = []
    for i in range(len(xy)):
        x, y = xy[i]
        if not (margin < x < Nx - 1 - margin and margin < y < Ny - 1 - margin):
            continue
        d = np.hypot(*(xy - xy[i]).T)
        near = (d > 0) & (d < 2.5 * margin * factor)
        if np.any(p["counts_adu"][near] > floor * p["counts_adu"][i]):
            continue
        out.append(i)
        if len(out) == n:
            break
    assert out, "no isolated peak in this configuration"
    return out


def moments(img, x, y, half):
    ix, iy = int(round(x)), int(round(y))
    cut = img[iy - half:iy + half + 1, ix - half:ix + half + 1].astype(np.float64)
    yy, xx = np.mgrid[iy - half:iy + half + 1, ix - half:ix + half + 1]
    s = cut.sum()
    mx, my = (cut * xx).sum() / s, (cut * yy).sum() / s
    cov = np.array([[(cut * (xx - mx) ** 2).sum(), (cut * (xx - mx) * (yy - my)).sum()],
                    [(cut * (xx - mx) * (yy - my)).sum(), (cut * (yy - my) ** 2).sum()]]) / s
    return s, mx, my, cov


# ── geometry ───────────────────────────────────────────────────────────────

def test_positions_match_forward_model_reflection_geometry():
    cfg = base_config()
    cfg["detector"] = {"n_pixels": [2048, 2048], "pixel_size_um": [200, 200],
                       "P_m": [0.028745, 0.002788, 0.513115],
                       "R_rodrigues_rad": [-1.20131258, -1.21399082, -1.21881158],
                       "dtype": "float32"}
    cfg["beam"] = {"spectrum": {"type": "flat", "e_min_keV": 5, "e_max_keV": 30}}
    sim, res = run(cfg)
    s = res.spots
    hkls = sim.phase("Ni").hkls(30.0)
    U = torch.tensor(U0, dtype=torch.float64).reshape(1, 3, 3)
    Uo = torch.as_tensor(res.orientations[:1])      # SVD-orthonormalised
    assert torch.allclose(U, Uo, atol=1e-5)
    aux = forward_aux(sim, Uo, NI_NM, hkls, (5.0, 30.0))
    Nx, Ny = sim.det.n_pix
    inside = ((aux.mask > 0.5) & (aux.px > -0.5) & (aux.px < Nx - 0.5)
              & (aux.py > -0.5) & (aux.py < Ny - 0.5))
    ref = {tuple(hkls[i].tolist()): (float(aux.px[i]), float(aux.py[i]), float(aux.energy[i]))
           for i in torch.nonzero(inside).ravel().tolist()}
    got = {(int(h), int(k), int(l)): (x, y, e) for h, k, l, x, y, e in zip(
        s["h"], s["k"], s["l"], s["x_px"], s["y_px"], s["energy_keV"])}
    # the forward model's hard mask stops at pixel centres 0 and N-1
    assert set(ref) <= set(got)
    for key, (x, y, e) in got.items():
        if 0.0 < x < Nx - 1 and 0.0 < y < Ny - 1:
            assert key in ref
    for key, vals in ref.items():
        assert np.allclose(got[key], vals, atol=1e-6, rtol=0)


def test_image_centroid_and_row_col_layout():
    _, res = run(base_config())
    assert res.bragg_adu.shape == (480, 640)
    p = res.peaks
    for i in isolated(res):
        total, mx, my, _ = moments(res.bragg_adu, p["x_px"][i], p["y_px"][i], 14)
        assert mx == pytest.approx(p["x_px"][i], abs=2e-3)
        assert my == pytest.approx(p["y_px"][i], abs=2e-3)
        assert total == pytest.approx(p["counts_adu"][i], rel=1e-4)


@pytest.mark.parametrize("sigma", [0.6, 1.5, 3.0])
def test_psf_width_is_gaussian_plus_pixel(sigma):
    cfg = base_config(detector={"psf": {"type": "gaussian", "sigma_px": sigma}})
    _, res = run(cfg)
    s = cfg["sampling"] if "sampling" in cfg else {"oversample": 3}
    cic_max = 0.25 / s["oversample"] ** 2
    for i in isolated(res):
        _, _, _, cov = moments(res.bragg_adu, res.peaks["x_px"][i],
                               res.peaks["y_px"][i], int(7 * sigma) + 6)
        expect = sigma ** 2 + 1.0 / 12.0
        for v in (cov[0, 0], cov[1, 1]):
            assert expect - 2e-3 <= v <= expect + cic_max + 2e-3
        assert abs(cov[0, 1]) < 5e-3


@pytest.mark.parametrize("psf", [
    {"type": "double_gaussian", "sigma_px": 1.0, "wide_sigma_px": 4.0, "wide_fraction": 0.2},
    {"type": "pseudo_voigt", "fwhm_px": 2.0, "eta": 0.6, "radius_px": 12},
])
def test_other_psfs_conserve_counts_and_centroid(psf):
    _, res = run(base_config(detector={"psf": psf}))
    for i in isolated(res, n=3, margin=30):
        total, mx, my, _ = moments(res.bragg_adu, res.peaks["x_px"][i],
                                   res.peaks["y_px"][i], 24)
        assert total == pytest.approx(res.peaks["counts_adu"][i], rel=1e-4)
        assert mx == pytest.approx(res.peaks["x_px"][i], abs=5e-3)
        assert my == pytest.approx(res.peaks["y_px"][i], abs=5e-3)


def test_measured_psf_image(tmp_path):
    yy, xx = np.mgrid[-40:41, -40:41]
    kernel = np.exp(-0.5 * ((xx / 8.0) ** 2 + (yy / 4.0) ** 2))   # 4 samples per px
    np.save(tmp_path / "psf.npy", kernel)
    cfg = base_config(detector={"psf": {"type": "image", "file": str(tmp_path / "psf.npy"),
                                        "kernel_pixels_per_detector_pixel": 4}})
    _, res = run(cfg)
    i = isolated(res)[0]
    _, _, _, cov = moments(res.bragg_adu, res.peaks["x_px"][i], res.peaks["y_px"][i], 18)
    assert cov[0, 0] == pytest.approx(2.0 ** 2 + 1 / 12, rel=0.05)
    assert cov[1, 1] == pytest.approx(1.0 ** 2 + 1 / 12, rel=0.08)


# ── orientation spread ─────────────────────────────────────────────────────

def _jacobian(sim, U, hkl):
    def project(Um):
        return_aux = forward_aux(sim, Um.unsqueeze(0), NI_NM, hkl, (1.0, 200.0))
        return torch.stack([return_aux.px, return_aux.py], dim=1)

    return pixel_jacobian(project, U).numpy()


@pytest.mark.parametrize("frame", ["lab", "crystal"])
def test_gaussian_spread_matches_linearised_footprint(frame):
    sig = np.array([0.2, 0.1, 0.3])                  # degrees
    cfg = base_config(beam={"spectrum": {"type": "flat", "e_min_keV": 8, "e_max_keV": 40}},
                      detector={"n_pixels": [1280, 960], "pixel_size_um": [250, 250],
                                "beam_center_px": [620.0, 500.0]})
    cfg["crystals"][0]["spread"] = {"sigma_deg": sig.tolist(), "frame": frame}
    cfg["sampling"] = {"n_samples": 20000}
    sim, res = run(cfg)
    U = torch.as_tensor(res.orientations[0])
    cov = np.diag(np.radians(sig) ** 2)
    if frame == "crystal":
        cov = res.orientations[0] @ cov @ res.orientations[0].T
    checked = 0
    for i in isolated(res, n=12, margin=24, floor=1e-3):
        p = res.peaks
        if not 10 < p["main_energy_keV"][i] < 30 or p["n_harmonics"][i] != 1:
            continue                                  # keep away from the band edges
        hkl = torch.tensor([[p["h0"][i], p["k0"][i], p["l0"][i]]]) * int(p["main_order"][i])
        J = _jacobian(sim, U, hkl)[0]
        expect = J @ cov @ J.T
        j = np.flatnonzero((res.spots["h"] == int(hkl[0, 0])) & (res.spots["k"] == int(hkl[0, 1]))
                           & (res.spots["l"] == int(hkl[0, 2])))[0]
        s = res.spots
        got = np.array([[s["sigma_x_px"][j] ** 2, s["cov_xy_px2"][j]],
                        [s["cov_xy_px2"][j], s["sigma_y_px"][j] ** 2]])
        # the intensity varies slightly across the spot, hence 6 %
        assert np.abs(got - expect).max() < 0.06 * np.trace(expect)
        _, _, _, img_cov = moments(res.bragg_adu, s["x_px"][j], s["y_px"][j], 22)
        blur = (1.5 ** 2 + 1 / 12) * np.eye(2)
        assert np.abs(img_cov - got - blur).max() < 0.03 * np.trace(got) + 0.05
        checked += 1
    assert checked >= 2


def test_bend_gives_uniform_streak():
    angle, axis = 0.6, np.array([1.0, 0.0, 0.0])
    cfg = base_config(beam={"spectrum": {"type": "flat", "e_min_keV": 3, "e_max_keV": 80}})
    cfg["crystals"][0]["bend"] = {"axis": axis.tolist(), "angle_deg": angle}
    cfg["sampling"] = {"n_samples": 8000}
    sim, res = run(cfg)
    U = torch.as_tensor(res.orientations[0])
    s = res.spots
    strong = [j for j in range(40) if 13 < s["energy_keV"][j] < 40][:6]
    for j in strong:
        hkl = torch.tensor([[s["h"][j], s["k"][j], s["l"][j]]])
        d = _jacobian(sim, U, hkl)[0] @ axis * math.radians(angle)   # full streak
        length = np.linalg.norm(d)
        if length < 3:
            continue
        # uniform segment: variance L^2/12 along it, none across
        assert s["major_px"][j] == pytest.approx(length / math.sqrt(12), rel=0.04)
        assert s["minor_px"][j] < 0.05 * length


def test_candidate_preselection_loses_nothing(monkeypatch):
    cfg = base_config(beam={"spectrum": {"type": "flat", "e_min_keV": 10, "e_max_keV": 25},
                            "size_um": [5, 5], "divergence_mrad": [2, 1]})
    cfg["crystals"][0].update(spread={"sigma_deg": 0.7}, strain_sigma=2e-3,
                              depth_um=[0, 200])
    cfg["sampling"] = {"n_samples": 1500}
    sim, res = run(cfg)
    monkeypatch.setattr(Simulator, "_candidates",
                        lambda self, cfg, hkls, *a: torch.arange(len(hkls)))
    _, full = run(cfg)
    assert full.info["n_candidate_reflections"][0] > 3 * res.info["n_candidate_reflections"][0]
    scale = full.bragg_adu.max()
    assert np.abs(full.bragg_adu - res.bragg_adu).max() < 1e-6 * scale


def test_preselection_with_grazing_surface_and_offset(monkeypatch):
    """Large source displacements: steeply tilted surface, wide beam, offset."""
    cfg = base_config(beam={"spectrum": {"type": "flat", "e_min_keV": 10, "e_max_keV": 25},
                            "size_um": [800, 800], "profile": "tophat"},
                      sample={"surface_normal": [0.0, 1.0, -0.15]})
    cfg["crystals"][0]["position_um"] = [1500.0, -900.0, 700.0]
    cfg["sampling"] = {"n_samples": 1500}
    _, res = run(cfg)
    monkeypatch.setattr(Simulator, "_candidates",
                        lambda self, cfg, hkls, *a: torch.arange(len(hkls)))
    _, full = run(cfg)
    assert np.abs(full.bragg_adu - res.bragg_adu).max() < 1e-6 * full.bragg_adu.max()


def test_float32_default_matches_float64():
    cfg = base_config(exposure={"scale": 1e6})
    cfg["crystals"][0]["spread"] = {"sigma_deg": 0.2}
    cfg["sampling"] = {"n_samples": 20000}
    a = Simulator(copy.deepcopy(cfg)).run()
    _, b = run(cfg)
    assert np.abs(a.bragg_adu - b.bragg_adu).max() < 1e-4 * b.bragg_adu.max()
    assert a.bragg_adu.sum() == pytest.approx(b.bragg_adu.sum(), rel=1e-4)


def test_orientation_list_equals_separate_crystals(tmp_path):
    U1 = np.array(U0).reshape(3, 3)
    from midas_stress.orientation import axis_angle_to_orient_mat

    U2 = np.asarray(axis_angle_to_orient_mat(np.array([0.0, 1.0, 0.0]), 20.0)) @ U1
    rows = [list(U1.ravel()) + [0.75], list(U2.ravel()) + [0.25]]
    np.savetxt(tmp_path / "o.txt", rows)
    scale = {"scale": 1e6}
    a = base_config(exposure=scale)
    a["crystals"] = [{"material": "Ni", "orientation_list": str(tmp_path / "o.txt")}]
    b = base_config(exposure=scale)
    b["crystals"] = [{"material": "Ni", "orientation": {"matrix": U1.ravel().tolist()},
                      "weight": 0.75},
                     {"material": "Ni", "orientation": {"matrix": U2.ravel().tolist()},
                      "weight": 0.25}]
    _, ra = run(a)
    _, rb = run(b)
    assert np.abs(ra.bragg_adu - rb.bragg_adu).max() < 1e-6 * rb.bragg_adu.max()


def test_per_crystal_images_add_up():
    cfg = base_config(output={"per_crystal_images": True, "min_spot_counts_adu": 0.0})
    cfg["crystals"] = [{"material": "Ni", "orientation": "random"},
                       {"material": "Ni", "orientation": "random"}]
    _, res = run(cfg, seed=5)
    assert res.per_crystal_bragg_adu.shape == (2, 480, 640)
    assert np.allclose(res.per_crystal_bragg_adu.sum(0), res.bragg_adu,
                       atol=1e-5 * res.bragg_adu.max())


# ── intensity ──────────────────────────────────────────────────────────────

def test_relative_intensity_against_direct_midas_hkls(tmp_path):
    from midas_hkls.crystal import Atom, Crystal, Lattice
    from midas_hkls.space_group import SpaceGroup
    from midas_hkls.structure_factor import structure_factors

    e = np.linspace(8, 30, 200)
    flux = 1.0 + 0.8 * np.sin(e / 1.7)
    np.savetxt(tmp_path / "spec.txt", np.stack([e, flux], 1))
    a_nm = 0.56533
    h_frac = 0.8
    cfg = base_config(beam={"spectrum": {"type": "table", "file": str(tmp_path / "spec.txt")},
                            "polarization_horizontal_fraction": h_frac})
    cfg["materials"] = {"GaAs": {"space_group": 216, "lattice_nm": [a_nm] * 3 + [90] * 3,
                                 "atoms": ["Ga 0 0 0 1.0 0.6", "As 0.25 0.25 0.25 1.0 0.7"]}}
    cfg["crystals"][0]["material"] = "GaAs"
    sim, res = run(cfg)
    s = res.spots
    n = 40
    assert len(s["h"]) >= n
    crystal = Crystal(Lattice(*[a_nm * 10] * 3, 90, 90, 90), SpaceGroup.from_number(216),
                      [Atom("Ga", (0, 0, 0), 1.0, 0.6), Atom("As", (.25, .25, .25), 1.0, 0.7)]
                      ).to_torch()
    ratio = []
    for j in range(n):
        hkl = [int(s["h"][j]), int(s["k"][j]), int(s["l"][j])]
        E = s["energy_keV"][j]
        F = structure_factors(crystal, [hkl], wavelength_A=HC_A / E, anomalous=True)
        F2 = float((F.real ** 2 + F.imag ** 2)[0])
        sin_t = HC_A / E / (2 * a_nm * 10 / math.sqrt(sum(v * v for v in hkl)))
        v = sim.det.lab_points(torch.tensor(s["x_px"][j]), torch.tensor(s["y_px"][j]))
        kf = (v / v.norm()).numpy()
        P = 1 - h_frac * kf[0] ** 2 - (1 - h_frac) * kf[1] ** 2
        expect = np.interp(E, e, flux) / E ** 2 * F2 * P / sin_t ** 2
        ratio.append(s["counts_adu"][j] / expect)
    ratio = np.array(ratio)
    assert np.ptp(ratio) / np.median(ratio) < 5e-3


def test_harmonics_are_merged_and_added():
    _, res = run(base_config())
    s, p = res.spots, res.peaks
    assert p["n_harmonics"].max() > 1
    i = int(np.argmax(p["n_harmonics"]))
    sel = (s["h0"] == p["h0"][i]) & (s["k0"] == p["k0"][i]) & (s["l0"] == p["l0"][i])
    assert sel.sum() == p["n_harmonics"][i]
    assert np.ptp(s["x_px"][sel]) < 1e-6 and np.ptp(s["y_px"][sel]) < 1e-6
    assert p["counts_adu"][i] == pytest.approx(s["counts_adu"][sel].sum())


def _by_hkl(res):
    s = res.spots
    return {(int(h), int(k), int(l)): j for j, (h, k, l)
            in enumerate(zip(s["h"], s["k"], s["l"]))}


def test_air_window_and_sensor_transmission():
    from midas_hkls.absorption import linear_absorption_coefficient as mu

    fixed = {"scale": 1e6}
    _, a = run(base_config(exposure=fixed))
    _, b = run(base_config(
        exposure=fixed,
        attenuation={"windows": [{"material": "Al", "thickness_um": 300}]},
        detector={"sensor": {"material": "Si", "thickness_um": 200}}))
    ia, ib = _by_hkl(a), _by_hkl(b)
    for key in list(ia)[:20]:
        j = ib[key]
        E = b.spots["energy_keV"][j]
        lam = HC_A / E
        cos_a = math.cos(math.radians(b.spots["two_theta_deg"][j]))   # flat, untilted
        expect = (math.exp(-mu("Al", lam) * 0.03)
                  * (1 - math.exp(-mu("Si", lam) * 0.02 / cos_a)))
        got = b.spots["counts_adu"][j] / a.spots["counts_adu"][ia[key]]
        assert got == pytest.approx(expect, rel=2e-3)


def test_energy_response_scales_signal_with_energy():
    cfg = base_config(detector={"response": "energy", "reference_energy_keV": 10,
                                "gain_adu_per_photon": 3.0})
    _, res = run(cfg)
    s = res.spots
    assert np.allclose(s["counts_adu"] / s["photons"], 3.0 * s["energy_keV"] / 10, rtol=1e-9)


# ── depth and absorption ───────────────────────────────────────────────────

@pytest.mark.parametrize("normal, thickness", [
    ([0.0, 0.0, -1.0], 60.0),                      # transmission through a plate
    ([0.3, 0.2, -1.0], 60.0),                      # tilted plate
])
@pytest.mark.parametrize("correlated", [False, True])
def test_depth_integral_through_a_plate(normal, thickness, correlated):
    from midas_hkls.absorption import linear_absorption_coefficient as mu

    n = np.array(normal) / np.linalg.norm(normal)
    c_in = -n[2]
    length = thickness / c_in
    fixed = {"scale": 1e6}
    _, thin = run(base_config(exposure=fixed))
    cfg = base_config(exposure=fixed, sample={"surface_normal": normal,
                                              "thickness_um": thickness})
    if correlated:                                   # uniform-depth sampling branch
        cfg["crystals"][0]["bend"] = {"axis": [1, 0, 0], "angle_deg": 1e-7, "along": "depth"}
    cfg["sampling"] = {"n_samples": 4000}
    sim, res = run(cfg)
    it, ir = _by_hkl(thin), _by_hkl(res)
    checked = 0
    for key in list(it)[:25]:
        if key not in ir:
            continue
        j, jt = ir[key], it[key]
        E = thin.spots["energy_keV"][jt]
        v = sim.det.lab_points(torch.tensor(thin.spots["x_px"][jt]),
                               torch.tensor(thin.spots["y_px"][jt]))
        kf = (v / v.norm()).numpy()
        c_out = -float(kf @ n)
        if c_out <= 0:
            continue
        mu_um = mu("Ni", HC_A / E, density_g_cm3=sim.phase("Ni").absorber.density) * 1e-4
        z = (np.arange(20000) + 0.5) / 20000 * length
        path = z + (thickness - z * c_in) / c_out
        expect = np.exp(-mu_um * path).mean() * length     # thin crystal counts as 1 µm
        got = res.spots["counts_adu"][j] / thin.spots["counts_adu"][jt]
        assert got == pytest.approx(expect, rel=1e-2 if correlated else 5e-3)
        checked += 1
    assert checked >= 10


def test_reflection_depth_integral_and_spot_shift():
    from midas_hkls.absorption import linear_absorption_coefficient as mu

    normal = np.array([0.0, 1.0, -1.0]) / math.sqrt(2)
    cfg = base_config(exposure={"scale": 1e6},
                      beam={"spectrum": {"type": "flat", "e_min_keV": 5, "e_max_keV": 30}})
    cfg["detector"] = {"n_pixels": [600, 600], "pixel_size_um": [20, 20],
                       "P_m": [0.0, 0.0, 0.02], "R_rodrigues_rad": [-math.pi / 2, 0, 0],
                       "dtype": "float32"}
    cfg["sample"] = {"surface_normal": normal.tolist()}
    cfg["crystals"] = [{"material": "Ni", "orientation": "random"}]
    for seed in range(30):
        sim, thin = run(cfg, seed=seed)
        if thin.spots and len(thin.spots["h"]) >= 4:
            break
    deep_crystal = dict(cfg["crystals"][0], depth_um=[0.0, 40.0])
    sim.cfg["sampling"]["n_samples"] = 4000
    res = sim.run(seed=seed, crystals=[deep_crystal])
    assert np.allclose(res.orientations, thin.orientations)
    it, ir = _by_hkl(thin), _by_hkl(res)
    checked = 0
    for key, jt in it.items():
        if key not in ir:
            continue
        j = ir[key]
        E = thin.spots["energy_keV"][jt]
        v = sim.det.lab_points(torch.tensor(thin.spots["x_px"][jt]),
                               torch.tensor(thin.spots["y_px"][jt]))
        kf = v / v.norm()
        c_out = float(kf.numpy() @ normal)
        if c_out <= 0.05:
            continue
        mu_um = mu("Ni", HC_A / E, density_g_cm3=sim.phase("Ni").absorber.density) * 1e-4
        a = mu_um * (1 + (-normal[2]) / c_out)
        integ = (1 - math.exp(-a * 40)) / a
        got = res.spots["counts_adu"][j] / thin.spots["counts_adu"][jt]
        assert got == pytest.approx(integ, rel=2e-3)
        z_mean = 1 / a - 40 * math.exp(-a * 40) / (1 - math.exp(-a * 40))
        from laue_torch.geometry import project_to_detector

        px, py, _, _ = project_to_detector(
            kf, sim.det.R_mat, sim.det.P, sim.det.px_m, sim.det.n_pix,
            torch.tensor([0.0, 0.0, z_mean * 1e-6], dtype=torch.float64))
        if 5 < res.spots["x_px"][j] < 594 and 5 < res.spots["y_px"][j] < 594:
            assert res.spots["x_px"][j] == pytest.approx(float(px), abs=0.02)
            assert res.spots["y_px"][j] == pytest.approx(float(py), abs=0.02)
            checked += 1
    assert checked >= 1


def test_semi_infinite_sample_blocks_transmission():
    _, res = run(base_config(sample={"surface_normal": [0, 0, -1]},
                             crystals=[{"material": "Ni", "orientation": {"matrix": U0},
                                        "depth_um": [0, 10]}]))
    assert res.bragg_adu.max() == 0
    assert any("no diffracted intensity" in w for w in res.info["warnings"])


# ── spectrum ───────────────────────────────────────────────────────────────

def test_pink_beam_selects_the_band():
    cfg = base_config(beam={"spectrum": {"type": "pink", "center_keV": 18,
                                         "bandwidth_fwhm_percent": 8, "shape": "tophat"}})
    cfg["crystals"][0]["spread"] = {"sigma_deg": 1.0}
    cfg["sampling"] = {"n_samples": 4000}
    _, res = run(cfg)
    assert len(res.spots["h"]) > 0
    assert res.spots["energy_keV"].min() >= 18 * 0.96 - 1e-9
    assert res.spots["energy_keV"].max() <= 18 * 1.04 + 1e-9


def test_spectrum_shapes():
    from laue_torch.simulate.spectrum import build_spectrum

    g = build_spectrum({"type": "pink", "center_keV": 20, "bandwidth_fwhm_percent": 10}, ".")
    v = g(torch.tensor([19.0, 20.0, 21.0, 40.0], dtype=torch.float64))
    assert v[1] == pytest.approx(1.0, abs=1e-4)
    assert v[0] == pytest.approx(0.5, abs=1e-3) and v[2] == pytest.approx(0.5, abs=1e-3)
    assert v[3] == 0
    bm = build_spectrum({"type": "bending_magnet", "critical_keV": 20, "e_min_keV": 5,
                         "e_max_keV": 60}, ".")
    # G1(1) / G1(0.5) = 0.6514 / 0.8708 (tabulated synchrotron functions)
    r = bm(torch.tensor([20.0, 10.0], dtype=torch.float64))
    assert float(r[0] / r[1]) == pytest.approx((0.6514 / 20) / (0.8708 / 10), rel=3e-3)


# ── detector chain ─────────────────────────────────────────────────────────

def test_noise_mean_and_variance():
    cfg = base_config(exposure={"scale": 1e-30},
                      background={"constant_adu": 200.0},
                      noise={"poisson": True},
                      detector={"gain_adu_per_photon": 2.0, "offset_adu": 50.0,
                                "read_noise_adu": 3.0})
    _, res = run(cfg, seed=1)
    img = res.image.astype(np.float64)
    assert img.mean() == pytest.approx(250.0, abs=0.2)
    assert img.var() == pytest.approx(2.0 * 200.0 + 9.0, rel=0.02)


def test_masks_saturation_dtype_and_reproducibility():
    cfg = base_config(detector={"dtype": "uint16", "saturation_adu": 4000,
                                "gaps": [{"x": [100, 103]}], "mask_circles": [[310, 250, 20]],
                                "hot_pixel_fraction": 1e-4, "zingers_per_frame": 4,
                                "read_noise_adu": 2.0, "offset_adu": 20},
                      noise={"poisson": True}, background={"constant_adu": 30})
    sim, a = run(cfg, seed=3)
    assert a.image.dtype == np.uint16 and a.image.max() == 4000
    assert np.all(a.image[:, 100:104] == 0) and a.image[250, 310] == 0
    assert a.info["saturated_pixels"] > 0
    assert np.array_equal(sim.run(seed=3).image, a.image)
    c = sim.run(seed=4)
    assert not np.array_equal(c.image, a.image)
    hot_a = (a.image > 500) & (a.bragg_adu < 1)
    hot_c = (c.image > 500) & (c.bragg_adu < 1)
    assert (hot_a & hot_c).sum() >= 10                 # fixed-pattern pixels repeat


def test_background_image_and_components(tmp_path):
    bg = np.fromfunction(lambda y, x: 10 + x * 0.1, (480, 640))
    np.save(tmp_path / "bg.npy", bg)
    cfg = base_config(exposure={"scale": 1e-30},
                      background={"image": {"file": str(tmp_path / "bg.npy"), "scale": 2.0}})
    _, res = run(cfg)
    assert np.allclose(res.background_adu, 2 * bg, rtol=1e-6)
    cfg = base_config(background={"scatter_adu": 40.0,
                                  "fluorescence": {"level_adu": 25.0, "energy_keV": 7.5}},
                      attenuation={"air_path": True})
    _, res = run(cfg)
    assert 25 < res.background_adu.max() <= 65.0 + 1e-3
    assert res.background_adu.min() > 0


def test_parallax_moves_spots_outwards():
    sensor = {"formula": {"Cd": 1, "Te": 1}, "density_g_cm3": 5.85, "thickness_um": 1000}
    cfg = base_config(detector={"sensor": sensor})
    _, a = run(cfg)
    cfg["detector"]["parallax"] = True
    cfg["sampling"] = {"n_samples": 4000}
    _, b = run(cfg)
    ia, ib = _by_hkl(a), _by_hkl(b)
    centre = np.array([310.0, 250.0])
    for key in list(ia)[:15]:
        pa = np.array([a.spots["x_px"][ia[key]], a.spots["y_px"][ia[key]]]) - centre
        pb = np.array([b.spots["x_px"][ib[key]], b.spots["y_px"][ib[key]]]) - centre
        shift = np.linalg.norm(pb) - np.linalg.norm(pa)
        tan_a = np.linalg.norm(pa) * 0.5 / 100.0
        assert 0 < shift <= tan_a * 1000 / 500 + 1e-6


# ── config and command line ────────────────────────────────────────────────

def test_unknown_keys_are_rejected():
    for bad in (base_config(detector={"read_noise": 3}),
                base_config(beam={"spectrum": {"type": "flat", "e_min_keV": 5,
                                               "e_max_keV": 30, "emax": 3}}),
                {**base_config(), "bakground": {}}):
        with pytest.raises(ValueError):
            Simulator(bad)


def test_resolve_config_is_idempotent():
    once = resolve_config(base_config())
    assert resolve_config(once) == once


@pytest.mark.parametrize("name", sorted(EXAMPLES))
def test_examples_and_cli(tmp_path, name):
    import h5py
    import yaml

    from laue_torch.simulate.cli import main

    cfg_path = tmp_path / "c.yaml"
    assert main(["--example", name, "-o", str(cfg_path)]) == 0
    raw = yaml.safe_load(cfg_path.read_text())
    raw["sampling"] = {"n_samples": 500, "oversample": 2}
    cfg_path.write_text(yaml.safe_dump(raw))
    assert main([str(cfg_path), "-o", str(tmp_path / "f.h5"), "--frames", "2"]) == 0
    with h5py.File(tmp_path / "f_00001.h5") as hf:
        assert hf["/entry1/axis_order"][()] == b"YX"
        assert hf["/entry1/data/data"].shape == (2048, 2048)
        assert len(hf["/entry1/truth/peaks/x_px"]) > 3
    assert (tmp_path / "f_00000_spots.csv").exists()


def test_from_laue_params(tmp_path):
    (tmp_path / "p.txt").write_text(
        "SpaceGroup 225\nLatticeParameter 0.35238 0.35238 0.35238 90 90 90\n"
        "P_Array 0.028745 0.002788 0.513115\nR_Array -1.2013 -1.2140 -1.2188\n"
        "PxX 0.0002\nPxY 0.0002\nNrPxX 2048\nNrPxY 2048\nElo 7\nEhi 25\n"
        "PhaseAtom Ni 0 0 0 1.0 0.4\n")
    cfg = {"params_file": "p.txt",
           "crystals": [{"material": "phase", "orientation": "random"}],
           "detector": {"offset_adu": 10}}
    out = resolve_config(cfg, base_dir=tmp_path)
    assert out["detector"]["n_pixels"] == [2048, 2048]
    assert out["detector"]["offset_adu"] == 10
    assert out["beam"]["spectrum"] == {"type": "flat", "e_min_keV": 7.0, "e_max_keV": 25.0}
    assert out["materials"]["phase"]["atoms"] == ["Ni 0 0 0 1.0 0.4"]


# ── crystal settings and atom placement ────────────────────────────────────

def _phase(cfg):
    from laue_torch.simulate.material import Phase

    return Phase("m", cfg, ".")


@pytest.mark.parametrize("cfg, per_cell, density", [
    ({"space_group": 194, "lattice_nm": [0.2950, 0.2950, 0.4682, 90, 90, 120],
      "atoms": ["Ti 0.3333 0.6667 0.25"]}, {"Ti": 2}, 4.51),
    ({"space_group": 186, "lattice_nm": [0.325, 0.325, 0.5207, 90, 90, 120],
      "atoms": ["Zn 0.3333 0.6667 0", "O 0.3333 0.6667 0.3819"]}, {"Zn": 2, "O": 2}, 5.67),
    ({"space_group": 225, "lattice_nm": NI_NM,
      "atoms": ["Ni 0 0 0 0.5 0.4", "Ni 0 0 0 0.5 0.4"]}, {"Ni": 4}, 8.91),
])
def test_atom_counts_and_density(cfg, per_cell, density):
    ph = _phase(cfg)
    assert ph.atoms_per_cell == pytest.approx(per_cell)
    assert ph.density == pytest.approx(density, rel=5e-3)


def test_duplicate_full_site_is_rejected():
    with pytest.raises(ValueError, match="occupancy"):
        _phase({"space_group": 225, "lattice_nm": NI_NM,
                "atoms": ["Ni 0 0 0", "Ni 0 0 0"]})


def test_rhombohedral_and_hexagonal_axes_give_the_same_crystal():
    """Corundum described both ways must produce the same frame."""
    a_h, c_h = 0.4759, 1.2991
    a_r = math.sqrt(3 * a_h ** 2 + c_h ** 2) / 3
    alpha = math.degrees(2 * math.asin(3 / (2 * math.sqrt(3 + (c_h / a_h) ** 2))))
    z, x = 0.35216, 0.30624
    hexa = {"space_group": 167, "lattice_nm": [a_h, a_h, c_h, 90, 90, 120],
            "atoms": [f"Al 0 0 {z}", f"O {x} 0 0.25"]}
    rhom = {"space_group": 167, "lattice_nm": [a_r] * 3 + [alpha] * 3,
            "atoms": [f"Al {z} {z} {z}", f"O {x + 0.25} {0.25 - x} 0.25"]}
    # obverse setting: a_r = (2a_h + b_h + c_h)/3 and cyclic
    from laue_torch.geometry import reciprocal_matrix

    def direct(lat, sg):
        B = reciprocal_matrix(torch.tensor(lat, dtype=torch.float64), sg).numpy()
        return 2 * math.pi * np.linalg.inv(B).T

    Ah, Ar = direct(hexa["lattice_nm"], 167), direct(rhom["lattice_nm"], 167)
    P = np.array([[2, -1, -1], [1, 1, -2], [1, 1, 1]], float) / 3     # columns: a_r in hex
    U_h = np.array(U0).reshape(3, 3)
    R = (Ah @ P) @ np.linalg.inv(Ar)                  # rhombohedral frame -> hex frame
    assert np.allclose(R @ R.T, np.eye(3), atol=1e-6)
    frames = []
    for mat, U in ((hexa, U_h), (rhom, U_h @ R)):
        cfg = base_config(materials={"m": mat}, exposure={"scale": 1.0},
                          crystals=[{"material": "m",
                                     "orientation": {"matrix": U.ravel().tolist()}}])
        frames.append(run(cfg)[1])
    a, b = frames
    assert a.bragg_adu.max() > 0
    assert np.abs(a.bragg_adu - b.bragg_adu).max() < 1e-5 * a.bragg_adu.max()


@pytest.mark.parametrize("symbol, sg", [("P b n m", 62), ("P 1 21/n 1", 14)])
def test_non_default_setting_from_symbol_and_cif(tmp_path, symbol, sg):
    from midas_hkls.space_group import SpaceGroup

    pytest.importorskip("gemmi")
    lat = [0.538, 0.544, 0.764, 90, 90, 90] if sg == 62 else [0.515, 0.521, 0.531, 90, 99.2, 90]
    setting = SpaceGroup.from_hm(symbol)
    (tmp_path / "c.cif").write_text(
        "data_x\n" + "".join(f"_cell_length_{k} {v * 10}\n" for k, v in zip("abc", lat[:3]))
        + "".join(f"_cell_angle_{k} {v}\n" for k, v in zip(("alpha", "beta", "gamma"), lat[3:]))
        + f"_symmetry_space_group_name_H-M '{symbol}'\nloop_\n_atom_site_label\n"
        "_atom_site_type_symbol\n_atom_site_fract_x\n_atom_site_fract_y\n"
        "_atom_site_fract_z\nZr1 Zr 0.275 0.040 0.210\n")
    by_symbol = _phase({"space_group": symbol, "lattice_nm": lat,
                        "atoms": ["Zr 0.275 0.040 0.210"]})
    by_cif = _phase({"cif": str(tmp_path / "c.cif")})
    d_min = HC_A / 40.0
    from midas_hkls.lattice import Lattice

    L = Lattice(*[v * 10 for v in lat[:3]], *lat[3:])
    n = int(max(lat[:3]) * 10 / d_min) + 2
    want = {(h, k, l) for h in range(-n, n + 1) for k in range(-n, n + 1)
            for l in range(-n, n + 1) if (h, k, l) != (0, 0, 0)
            and L.d_spacing(h, k, l) >= d_min and not setting.is_systematically_absent(h, k, l)}
    for ph in (by_symbol, by_cif):
        assert {tuple(r) for r in ph.hkls(20.0).tolist()} == want


def test_two_origin_groups_warn():
    cfg = base_config(materials={"Si": {"space_group": 227,
                                        "lattice_nm": [0.5431] * 3 + [90] * 3,
                                        "atoms": ["Si 0 0 0"]}},
                      crystals=[{"material": "Si", "orientation": {"matrix": U0}}])
    assert any("origin choices" in w for w in run(cfg)[1].info["warnings"])
    cfg["materials"]["Si"].update(setting="2", atoms=["Si 0.125 0.125 0.125"])
    res = run(cfg)[1]
    assert not any("origin" in w for w in res.info["warnings"])
    assert res.info["materials"]["Si"]["atoms_per_cell"] == {"Si": 8.0}


# ── truth tables, exposure and robustness ──────────────────────────────────

def _one_spot_window(x_target, **detector):
    """A small window with the strongest spot of the base frame at column x."""
    _, full = run(base_config())
    X, Y = full.peaks["x_px"][0], full.peaks["y_px"][0]
    det = {"n_pixels": [40, 40], "beam_center_px": [310.0 - (X - x_target), 250.0 - (Y - 20)],
           "psf": {"type": "gaussian", "sigma_px": 3.0}, **detector}
    return base_config(detector=det)


def test_cut_and_masked_spots_are_labelled():
    inside = run(_one_spot_window(20.0))[1]
    p = inside.peaks
    assert len(p["x_px"]) == 1 and not p["truncated"][0] and p["recorded_fraction"][0] == 1
    cut = run(_one_spot_window(0.0))[1]
    assert cut.peaks["truncated"][0]
    assert cut.peaks["counts_adu"][0] > 1.5 * cut.bragg_adu.sum()       # whole spot
    gap = run(_one_spot_window(20.0, gaps=[{"x": [21, 39]}]))[1]     # centre visible
    assert gap.peaks["truncated"][0] and not gap.peaks["masked"][0]
    under = _one_spot_window(20.0, gaps=[{"x": [20, 39]}])           # centre hidden
    under["exposure"] = {"scale": 1e6}
    assert run(under)[1].peaks["masked"][0]


def test_exposure_does_not_amplify_invisible_signal():
    for cfg in (_one_spot_window(-8.0),
                _one_spot_window(20.0, mask_circles=[[20, 20, 18]])):
        res = run(cfg)[1]
        assert res.info["intensity_scale"] == 0 and res.bragg_adu.max() == 0
        assert any("nothing to refer to" in w for w in res.info["warnings"])
        assert len(res.peaks["x_px"]) == 0 and "recorded_fraction" in res.peaks


def test_off_panel_centre_with_fixed_scale_is_listed():
    cfg = _one_spot_window(-2.0)
    cfg["exposure"] = {"scale": 1e6}
    res = run(cfg)[1]
    assert res.bragg_adu.max() > 0
    assert len(res.peaks["x_px"]) == 1 and res.peaks["x_px"][0] == pytest.approx(-2.0, abs=1e-6)
    assert not res.peaks["on_panel"][0] and res.peaks["recorded_fraction"][0] == 0


def test_parallax_carries_rays_onto_the_panel():
    sensor = {"formula": {"Cd": 1, "Te": 1}, "density_g_cm3": 5.85, "thickness_um": 2000}
    cfg = base_config(
        exposure={"scale": 1e6},
        detector={"sensor": sensor, "parallax": True, "pixel_size_um": [50, 50],
                  "n_pixels": [300, 300], "beam_center_px": [-900.0, 150.0]},
        beam={"spectrum": {"type": "flat", "e_min_keV": 60, "e_max_keV": 80}})
    cfg["crystals"] = [{"material": "Ni", "orientation": "random"} for _ in range(6)]
    cfg["sampling"] = {"n_samples": 3000}
    wide = copy.deepcopy(cfg)
    wide["detector"].update(n_pixels=[400, 300], beam_center_px=[-800.0, 150.0])
    a, b = run(cfg, seed=2)[1], run(wide, seed=2)[1]
    assert a.bragg_adu[:, :30].sum() > 0
    assert a.bragg_adu[:, :30].sum() == pytest.approx(b.bragg_adu[:, 100:130].sum(), rel=2e-3)


@pytest.mark.parametrize("extra", [{}, {"depth_um": [0, 10]}])
def test_bulk_sample_blocks_back_face_with_or_without_depth(extra):
    cfg = base_config(sample={"surface_normal": [0, 0, -1]},
                      crystals=[{"material": "Ni", "orientation": {"matrix": U0}, **extra}],
                      background={"scatter_adu": 10.0})
    res = run(cfg)[1]
    assert res.bragg_adu.max() == 0 and res.background_adu.max() == 0


def test_narrow_band_is_never_silently_undersampled():
    cfg = base_config(beam={"spectrum": {"type": "pink", "center_keV": 18,
                                         "bandwidth_fwhm_percent": 0.01}})
    cfg["crystals"][0]["spread"] = {"sigma_deg": 1.0}
    cfg["sampling"] = {"max_samples": 20000}
    res = run(cfg)[1]
    assert res.info["n_samples"][0] == 20000
    assert any("target density" in w or "under-sampled" in w for w in res.info["warnings"])


def test_auto_sampling_converges():
    cfg = base_config(exposure={"scale": 1e6})
    cfg["crystals"][0]["spread"] = {"sigma_deg": 0.4}
    auto = run(cfg, seed=1)[1]
    cfg["sampling"] = {"n_samples": 200000}
    ref = run(cfg, seed=7)[1]
    assert not auto.info["warnings"] and auto.info["n_samples"][0] > 1024
    bright = ref.bragg_adu > 0.1 * ref.bragg_adu.max()
    err = np.abs(auto.bragg_adu - ref.bragg_adu)[bright] / ref.bragg_adu[bright]
    assert np.median(err) < 0.03


def test_energy_response_variance_with_mixed_energies():
    cfg = base_config(
        exposure={"scale": 1e-30}, noise={"poisson": True},
        detector={"response": "energy", "reference_energy_keV": 10,
                  "gain_adu_per_photon": 2.0, "offset_adu": 100.0},
        background={"constant_adu": 50.0, "fluorescence": {"level_adu": 50.0, "energy_keV": 50.0}})
    res = run(cfg, seed=1)[1]
    d = res.image - 100.0 - res.background_adu
    # var = Σ g² n_c (E_c/E_ref)² = g (adu_const·1 + adu_fluo·5)
    fluo = res.background_adu - 50.0
    expect = float(np.mean(2.0 * (50.0 + 5.0 * fluo)))
    assert d.var() == pytest.approx(expect, rel=0.02)
    assert abs(d.mean()) < 0.1


def test_saturated_pixel_count_uses_the_effective_ceiling():
    cfg = base_config(detector={"dtype": "uint16", "saturation_adu": 1e6},
                      exposure={"peak_counts_adu": 3e5})
    res = run(cfg)[1]
    assert res.info["saturated_pixels"] == int((res.image == 65535).sum()) > 0


@pytest.mark.parametrize("bad", [
    dict(detector={"parallax": True}),
    dict(detector={"mask_value_adu": -1}),
    dict(detector={"sensor": {"material": "Si", "thickness_um": 3, "densty_g_cm3": 9}}),
    dict(attenuation={"windows": [{"material": "Al", "thickness_um": 3, "angle_deg": 4}]}),
])
def test_ignored_options_are_errors(bad):
    with pytest.raises(ValueError):
        run(base_config(**bad))


def test_reuse_detects_changes_and_records_what_was_used():
    sim = Simulator(base_config())
    sim.cfg["background"]["constant_adu"] = 10.0
    a = sim.run()
    sim.cfg["background"]["constant_adu"] = 20.0
    b = sim.run()
    assert a.config["background"]["constant_adu"] == 10.0
    assert b.config["background"]["constant_adu"] == 20.0
    sim.cfg["detector"]["gaps"] = [{"x": [0, 99]}]
    c = sim.run()
    assert c.mask[:, :100].all() and c.image[:, :100].max() == 0
    sim.cfg["background"]["constnt_adu"] = 1
    with pytest.raises(ValueError, match="unknown keys"):
        sim.run()
    del sim.cfg["background"]["constnt_adu"]
    for change in (("sampling", "oversample", 1), ("sample", "thickness_um", 5.0)):
        old = sim.cfg[change[0]][change[1]]
        sim.cfg[change[0]][change[1]] = change[2]
        with pytest.raises(ValueError, match="build a new Simulator"):
            sim.run()
        sim.cfg[change[0]][change[1]] = old


def test_numpy_values_empty_frames_and_odd_names_save(tmp_path):
    import h5py
    import yaml

    cfg = base_config(materials={"α-Ni": {"space_group": 225, "lattice_nm": NI_NM}},
                      output={"tiff": True, "min_spot_counts_adu": 0.0})
    cfg["crystals"] = [{"material": "α-Ni", "orientation": {"matrix": np.array(U0)},
                        "weight": np.float64(1.0)}]
    sim = Simulator(cfg)
    sim.run().save(tmp_path / "a.h5")
    empty = sim.run(crystals=[])
    empty.save(tmp_path / "a.h5")
    assert len(empty.peaks["x_px"]) == 0 and empty.orientations.shape == (0, 3, 3)
    assert sum(1 for _ in open(tmp_path / "a_peaks.csv", encoding="utf-8")) == 1
    with h5py.File(tmp_path / "a.h5") as hf:
        saved = yaml.safe_load(hf["/entry1/config"][()])
    assert saved["detector"]["n_pixels"] == [640, 480]
    with pytest.raises(ValueError, match="h5"):
        empty.save(tmp_path / "a.tif")
    none_in_band = base_config(beam={"spectrum": {"type": "flat", "e_min_keV": 0.8,
                                                  "e_max_keV": 1.0}})
    assert run(none_in_band)[1].bragg_adu.max() == 0


def test_saved_config_reloads_from_anywhere(tmp_path):
    import yaml

    np.savetxt(tmp_path / "s.txt", [[10, 1.0], [30, 1.0]])
    cfg = base_config(beam={"spectrum": {"type": "table", "file": "s.txt"}})
    cfg["_base_dir"] = str(tmp_path)
    res = Simulator(cfg).run()
    res.save(tmp_path / "sub" / "f.h5")
    import h5py

    with h5py.File(tmp_path / "sub" / "f.h5") as hf:
        saved = yaml.safe_load(hf["/entry1/config"][()])
    Simulator(saved)


def test_random_streams_do_not_collide():
    cfg = base_config(exposure={"scale": 1e-30},
                      detector={"flatfield_sigma": 0.01, "read_noise_adu": 5.0,
                                "offset_adu": 1000.0, "fixed_pattern_seed": 0},
                      background={"constant_adu": 1000.0})
    quiet = run({**cfg, "detector": {**cfg["detector"], "read_noise_adu": 0.0}}, seed=0)[1]
    noisy = run(cfg, seed=0)[1]
    flat = quiet.image - quiet.image.mean()
    read = noisy.image - quiet.image
    assert abs(np.corrcoef(flat.ravel(), read.ravel())[0, 1]) < 0.01


# ── every broadening source, against an independent expectation ────────────

def _moved(a, b, n=20):
    """Pixel shift of matched spots between two results."""
    ia, ib = _by_hkl(a), _by_hkl(b)
    keys = [k for k in ia if k in ib][:n]
    assert keys
    return keys, ia, ib


def test_beam_size_position_and_tilted_surface_move_the_source():
    """A point source at x displaces each spot as the projection predicts."""
    from laue_torch.geometry import project_to_detector

    cfg = base_config(detector={"pixel_size_um": [50, 50], "n_pixels": [1200, 1200],
                                "beam_center_px": [600.0, 600.0], "distance_mm": 20},
                      exposure={"scale": 1e6})
    sim, a = run(cfg)
    cfg["crystals"][0]["position_um"] = [100.0, -60.0, 30.0]
    _, b = run(cfg)
    keys, ia, ib = _moved(a, b)
    for k in keys:
        j, jb = ia[k], ib[k]
        v = sim.det.lab_points(torch.tensor(a.spots["x_px"][j]), torch.tensor(a.spots["y_px"][j]))
        px, py, _, _ = project_to_detector(
            v / v.norm(), sim.det.R_mat, sim.det.P, sim.det.px_m, sim.det.n_pix,
            torch.tensor([100e-6, -60e-6, 30e-6], dtype=torch.float64))
        assert b.spots["x_px"][jb] == pytest.approx(float(px), abs=1e-6)
        assert b.spots["y_px"][jb] == pytest.approx(float(py), abs=1e-6)


@pytest.mark.parametrize("profile, factor", [("gaussian", 1 / 2.354820045), ("tophat", 1 / math.sqrt(12))])
@pytest.mark.parametrize("tilted", [False, True])
def test_beam_size_footprint(profile, factor, tilted):
    cfg = base_config(
        detector={"pixel_size_um": [50, 50], "n_pixels": [1200, 1200],
                  "beam_center_px": [600.0, 600.0], "distance_mm": 20},
        beam={"profile": profile, "size_um": [200.0, 0.0]}, exposure={"scale": 1e6})
    if tilted:                     # a thin layer at the surface of a tilted plate
        cfg["sample"] = {"surface_normal": [0.5, 0.0, -1.0], "thickness_um": 1000.0}
        cfg["crystals"][0]["depth_um"] = [0.0, 1e-4]
    cfg["sampling"] = {"n_samples": 20000}
    sim, res = run(cfg)
    sx = 200.0 * factor                                      # µm rms of x
    dz_dx = 0.5 if tilted else 0.0                           # entry point moves along z
    for j in range(8):
        v = sim.det.lab_points(torch.tensor(res.spots["x_px"][j]),
                               torch.tensor(res.spots["y_px"][j])).numpy()
        kf = v / np.linalg.norm(v)
        step = np.array([1.0, 0.0, dz_dx])                   # source motion per µm of x
        shift = (step[:2] - step[2] * kf[:2] / kf[2]) / 50.0  # px per µm
        assert res.spots["sigma_x_px"][j] == pytest.approx(abs(shift[0]) * sx, rel=0.02, abs=0.02)
        assert res.spots["sigma_y_px"][j] == pytest.approx(abs(shift[1]) * sx, rel=0.02, abs=0.02)


def test_divergence_footprint_matches_monte_carlo():
    div = np.array([6.0, 2.0])                               # mrad FWHM
    cfg = base_config(beam={"spectrum": {"type": "flat", "e_min_keV": 8, "e_max_keV": 40},
                            "divergence_mrad": div.tolist()})
    cfg["sampling"] = {"n_samples": 20000}
    sim, res = run(cfg)
    B = reciprocal_matrix(torch.tensor(NI_NM, dtype=torch.float64)).numpy()
    U = res.orientations[0]
    th = np.random.default_rng(1).standard_normal((20000, 2)) * div * 1e-3 / 2.354820045
    ki = np.stack([th[:, 0], th[:, 1], np.ones(len(th))], 1)
    ki /= np.linalg.norm(ki, axis=1)[:, None]
    for j in [i for i in range(60) if 12 < res.spots["energy_keV"][i] < 32][:6]:
        q = U @ B @ np.array([res.spots[c][j] for c in "hkl"], float)
        qh = q / np.linalg.norm(q)
        kf = ki - 2 * (ki @ qh)[:, None] * qh
        x = 310.0 + 100e3 / 500 * kf[:, 0] / kf[:, 2]
        y = 250.0 + 100e3 / 500 * kf[:, 1] / kf[:, 2]
        assert res.spots["sigma_x_px"][j] == pytest.approx(x.std(), rel=0.04, abs=0.01)
        assert res.spots["sigma_y_px"][j] == pytest.approx(y.std(), rel=0.04, abs=0.01)


@pytest.mark.parametrize("route", ["strain", "list"])
def test_mean_strain_positions_match_forward_model(route, tmp_path):
    eps = [4e-3, -2e-3, 1e-3, 1.5e-3, -1e-3, 2e-3]
    cfg = base_config()
    if route == "strain":
        cfg["crystals"][0]["strain"] = eps
    else:
        np.savetxt(tmp_path / "o.txt", [U0 + [1.0] + eps])
        cfg["crystals"] = [{"material": "Ni", "orientation_list": str(tmp_path / "o.txt")}]
    sim, res = run(cfg)
    U = torch.as_tensor(res.orientations[:1])
    s = res.spots
    hkls = torch.tensor(np.stack([s["h"], s["k"], s["l"]], 1)[:30])
    model = LaueForwardModel(hkls, sim.det.n_pix, sim.det.px_m, rotation="matrix",
                             detector_rotation="matrix", strain_mode="voigt", hard=True)
    _, aux = model(U, torch.tensor(NI_NM, dtype=torch.float64), sim.det.P, sim.det.R_mat,
                   strain=torch.tensor([eps], dtype=torch.float64), E_range=(10.0, 30.0),
                   return_aux=True)
    for col, ref in (("x_px", aux.px), ("y_px", aux.py)):
        assert np.allclose(s[col][:30], ref.numpy(), atol=1e-6)
        assert np.allclose(s["nominal_" + col][:30], ref.numpy(), atol=1e-6)


def test_strain_spread_widens_energy():
    cfg = base_config()
    cfg["crystals"][0]["strain_sigma"] = [2e-3, 2e-3, 2e-3, 0, 0, 0]
    cfg["sampling"] = {"n_samples": 20000}
    _, res = run(cfg)
    s = res.spots
    j = [i for i in range(len(s["h"])) if 13 < s["energy_keV"][i] < 26][:5]
    assert j
    for i in j:
        h2 = np.array([s[c][i] for c in "hkl"], float) ** 2
        # |q|(1 - e) along each cubic axis, plus the change of theta it causes
        assert s["energy_sigma_keV"][i] > 0.3 * s["energy_keV"][i] * 2e-3 * math.sqrt((h2 ** 2).sum()) / h2.sum()
        assert s["major_px"][i] > 0


@pytest.mark.parametrize("along, frame", [("beam_x", "lab"), ("beam_y", "lab"), ("random", "crystal")])
def test_bend_axis_frame_and_beam_coordinate(along, frame):
    angle, axis = 0.8, np.array([0.0, 0.0, 1.0])
    cfg = base_config(beam={"spectrum": {"type": "flat", "e_min_keV": 3, "e_max_keV": 80},
                            "profile": "tophat",
                            "size_um": [1.0 if along == "beam_x" else 0.0,
                                        1.0 if along == "beam_y" else 0.0]})
    cfg["crystals"][0]["bend"] = {"axis": axis.tolist(), "angle_deg": angle,
                                  "along": along, "frame": frame}
    cfg["sampling"] = {"n_samples": 8000}
    sim, res = run(cfg)
    U = torch.as_tensor(res.orientations[0])
    lab_axis = axis if frame == "lab" else res.orientations[0] @ axis
    s = res.spots
    checked = 0
    for j in [i for i in range(60) if 13 < s["energy_keV"][i] < 40]:
        hkl = torch.tensor([[s["h"][j], s["k"][j], s["l"][j]]])
        d = _jacobian(sim, U, hkl)[0] @ lab_axis * math.radians(angle)
        if np.linalg.norm(d) < 3:
            continue
        assert s["major_px"][j] == pytest.approx(np.linalg.norm(d) / math.sqrt(12), rel=0.04)
        checked += 1
        if checked == 4:
            break
    assert checked


def test_cell_volume_and_weight_set_relative_intensity():
    """Same structure factor per atom, doubled cell volume: |F|²/V² unchanged."""
    a = base_config(exposure={"scale": 1e6})
    a["materials"] = {"P": {"space_group": 1, "lattice_nm": [0.3, 0.31, 0.32, 90, 90, 90],
                            "atoms": ["Ni 0 0 0"]},
                      "S": {"space_group": 1, "lattice_nm": [0.6, 0.31, 0.32, 90, 90, 90],
                            "atoms": ["Ni 0 0 0", "Ni 0.5 0 0"]}}
    a["crystals"] = [{"material": "P", "orientation": {"matrix": U0}}]
    _, p = run(a)
    a["crystals"] = [{"material": "S", "orientation": {"matrix": U0}, "weight": 3.0}]
    _, s = run(a)
    ip, is_ = _by_hkl(p), _by_hkl(s)
    for (h, k, l), j in list(ip.items())[:20]:
        assert s.spots["counts_adu"][is_[(2 * h, k, l)]] == pytest.approx(
            3.0 * p.spots["counts_adu"][j], rel=1e-6)


def test_depth_without_absorber_scales_with_path_length():
    a = base_config(exposure={"scale": 1e6})
    _, thin = run(a)
    a["crystals"][0]["depth_um"] = [0.0, 7.0]
    _, deep = run(a)
    i, j = _by_hkl(thin), _by_hkl(deep)
    for key in list(i)[:20]:
        assert deep.spots["counts_adu"][j[key]] == pytest.approx(
            7.0 * thin.spots["counts_adu"][i[key]], rel=2e-3)


# ── faint signal, flags and validation (second review) ─────────────────────

def test_faint_spots_survive_next_to_bright_ones():
    cfg = base_config(detector={"psf": {"type": "gaussian", "sigma_px": 3.0}},
                      exposure={"peak_counts_adu": 60000})
    cfg["crystals"] = [{"material": "Ni", "orientation": {"matrix": U0}},
                       {"material": "Ni", "orientation": "random", "weight": 3e-5}]
    a = Simulator(copy.deepcopy(cfg)).run(seed=3)                   # float32
    faint = [i for i in range(len(a.peaks["x_px"]))
             if a.peaks["crystal"][i] == 1 and 1 < a.peaks["counts_adu"][i] < 20000
             and not a.peaks["truncated"][i]]
    assert len(faint) > 3
    d = np.stack([a.peaks["x_px"], a.peaks["y_px"]], 1)
    checked = 0
    for i in faint:
        if np.sort(np.hypot(*(d - d[i]).T))[1] < 50:
            continue
        total = moments(a.bragg_adu, *d[i], 18)[0]
        assert total == pytest.approx(a.peaks["counts_adu"][i], rel=2e-3)
        checked += 1
    assert checked >= 1
    assert (a.bragg_adu == 0).mean() > 0.3          # empty regions stay exactly empty


@pytest.mark.parametrize("sigma", [[5.0, 0.4], [0.4, 5.0]])
def test_truncated_uses_the_psf_along_each_axis(sigma):
    wide = 0 if sigma[0] > sigma[1] else 1
    for offset, expect_x, expect_y in ((8.0, wide == 0, False),):
        res = run(_one_spot_window(offset, psf={"type": "gaussian", "sigma_px": sigma}))[1]
        assert bool(res.peaks["truncated"][0]) == expect_x
    cfg = _one_spot_window(20.0, psf={"type": "gaussian", "sigma_px": sigma})
    cfg["detector"]["beam_center_px"][1] -= 12.0                    # y = 8
    assert bool(run(cfg)[1].peaks["truncated"][0]) == (wide == 1)


def test_truncated_includes_the_halo():
    psf = {"type": "double_gaussian", "sigma_px": 0.5, "wide_sigma_px": 6.0,
           "wide_fraction": 0.5}
    assert run(_one_spot_window(7.0, psf=psf))[1].peaks["truncated"][0]


def test_gaps_off_the_panel_hide_nothing():
    for gap in ({"x": [-10, -3]}, {"y": [-40, -2]}, {"x": [-30, -10], "y": [10, 20]},
                {"x": [700, 800]}):
        assert not run(base_config(detector={"gaps": [gap]}))[1].mask.any()
    part = run(base_config(detector={"gaps": [{"x": [-5, 2]}]}))[1].mask
    assert part[:, :3].all() and not part[:, 3:].any()
    with pytest.raises(ValueError, match="first, last"):
        run(base_config(detector={"gaps": [{"x": [200, 100]}]}))


def test_fluorescence_does_not_depend_on_the_frame_crystals():
    cfg = base_config(
        sample={"surface_normal": [0.0, 0.6, -0.8]},
        background={"fluorescence": {"level_adu": 100.0, "energy_keV": 7.5}})
    cfg["materials"] = {**cfg["materials"],
                        "Al": {"space_group": 225, "lattice_nm": [0.405] * 3 + [90] * 3,
                               "atoms": ["Al 0 0 0"]}}
    sim = Simulator(copy.deepcopy(cfg))
    a = sim.run().background_adu
    b = sim.run(crystals=[]).background_adu
    c = sim.run(crystals=[{"material": "Al", "orientation": "random"},
                          {"material": "Ni", "orientation": "random"}]).background_adu
    assert np.array_equal(a, b) and np.array_equal(a, c)


def test_one_sample_for_a_broad_crystal_warns():
    cfg = base_config()
    cfg["crystals"][0]["spread"] = {"sigma_deg": 0.3}
    cfg["sampling"] = {"n_samples": 1}
    assert any("one sub-ray" in w for w in run(cfg)[1].info["warnings"])


@pytest.mark.parametrize("bad", [
    dict(detector={"psf": {"type": "gaussian", "sigma_px": 3, "fwhm_px": 1}}),
    dict(detector={"psf": {"type": "gaussian", "sigma_px": [1, 2, 3]}}),
    dict(sample={"thickness_um": -5.0}),
    dict(background={"constant_adu": -1.0}),
    dict(background={"scatter_adu": -1.0}),
    dict(exposure={"peak_counts_adu": -10.0}),
    dict(detector={"mask_circles": [[10, 10, -3]]}),
    dict(detector={"dtype": "uint32"}, output={"tiff": True}),
])
def test_nonsense_settings_are_errors(bad):
    with pytest.raises(ValueError):
        run(base_config(**bad))


def test_beam_centre_with_pose_is_an_error():
    cfg = base_config()
    del cfg["detector"]["distance_mm"]
    cfg["detector"]["P_m"] = [0.0, 0.0, 0.1]
    with pytest.raises(ValueError, match="beam_center_px"):
        run(cfg)


def test_nan_background_image_is_rejected(tmp_path):
    bg = np.ones((480, 640))
    bg[3, 4] = np.nan
    np.save(tmp_path / "bg.npy", bg)
    with pytest.raises(ValueError, match="NaN"):
        run(base_config(background={"image": {"file": str(tmp_path / "bg.npy")}}))


def test_yaml_exponents_and_background_only_configs(tmp_path):
    import yaml

    from laue_torch.simulate import load_config
    from laue_torch.simulate.config import dump_config

    cfg = base_config()
    cfg["crystals"] = []
    text = yaml.safe_dump(cfg) + "\nsampling: {max_samples: 1.0e5}\n"
    (tmp_path / "c.yaml").write_text(text)
    loaded = load_config(tmp_path / "c.yaml")
    assert loaded["sampling"]["max_samples"] == 1e5
    res = Simulator(loaded).run()
    assert res.bragg_adu.max() == 0
    Simulator(yaml.safe_load(dump_config(res.config)))


def test_exposure_scale_can_be_set_between_runs():
    sim = Simulator(base_config())
    a = sim.run()
    assert a.bragg_adu.max() == pytest.approx(20000, rel=1e-6)
    sim.cfg["exposure"]["scale"] = a.info["intensity_scale"] * 0.5
    assert sim.run().bragg_adu.max() == pytest.approx(10000, rel=1e-6)


def test_finely_sampled_image_psf_is_not_aliased(tmp_path):
    kernel = np.zeros((641, 641))
    kernel[320, 320 - 128] = 1.0                    # two equal features, +-2 px
    kernel[320, 320 + 128] = 1.0
    np.save(tmp_path / "k.npy", kernel)
    from laue_torch.simulate.psf import build_psf

    psf = build_psf({"type": "image", "file": "k.npy",
                     "kernel_pixels_per_detector_pixel": 64}, 3, tmp_path)
    c = psf.kernel.shape[1] // 2
    assert psf.kernel[:, :c].sum() == pytest.approx(0.5, abs=0.01)


def test_orientation_list_rows_get_equal_shuffled_samples(tmp_path):
    from laue_torch.simulate.sampling import CrystalSpec

    rows = [U0 + [1.0]] * 256
    np.savetxt(tmp_path / "o.txt", rows)
    cfg = resolve_config(base_config())
    cc = dict(cfg["crystals"][0], orientation=None,
              orientation_list=str(tmp_path / "o.txt"))
    spec = CrystalSpec(cc, dict(cfg["beam"], size_um=[1.0, 1.0]), (0.0, 0.0), tmp_path,
                       np.random.default_rng(0))
    s = spec.draw(256 * 8, 1, "cpu")
    assert s.weight.sum() == pytest.approx(1.0)
    # the row index (mod 256 of a plain cycle) must not predict the beam position
    idx = np.arange(s.n) % 256
    r = np.corrcoef(idx, s.xy_um[:, 0].numpy())[0, 1]
    assert abs(r) < 0.1


def test_rhombohedral_symbol_follows_the_cell():
    cell = [0.5128] * 3 + [55.29] * 3
    ph = _phase({"space_group": "R -3 c", "lattice_nm": cell,
                 "atoms": ["Al 0.3522 0.3522 0.3522"]})
    assert ph.space_group.extension == "R" and ph.atoms_per_cell == {"Al": 4.0}


@pytest.mark.parametrize("sg, site", [(151, "0.2 0.8 0.333333"), (180, "0.5 0 0"),
                                      (181, "0.5 0 0")])
def test_shifted_origin_groups_have_the_right_cell_content(sg, site):
    """Needs midas-hkls >= 0.17.1: beta-quartz-type groups were wrong before."""
    ph = _phase({"space_group": sg, "lattice_nm": [0.49977, 0.49977, 0.54601, 90, 90, 120],
                 "atoms": [f"Si {site}"]})
    assert ph.atoms_per_cell == {"Si": 3.0}


def test_energy_response_truth_matches_image_centroid():
    cfg = base_config(detector={"response": "energy", "n_pixels": [1280, 960],
                                "pixel_size_um": [250, 250],
                                "beam_center_px": [620.0, 500.0]},
                      beam={"spectrum": {"type": "flat", "e_min_keV": 8, "e_max_keV": 40}})
    cfg["crystals"][0]["bend"] = {"axis": [0, 1, 0], "angle_deg": 0.8}
    cfg["sampling"] = {"n_samples": 30000}
    res = run(cfg)[1]
    for i in isolated(res, n=5, margin=24, floor=1e-3):
        _, mx, my, _ = moments(res.bragg_adu, res.peaks["x_px"][i], res.peaks["y_px"][i], 22)
        assert mx == pytest.approx(res.peaks["x_px"][i], abs=0.01)
        assert my == pytest.approx(res.peaks["y_px"][i], abs=0.01)


# ── noise chain details ────────────────────────────────────────────────────

def test_read_noise_and_flat_field_are_exact():
    cfg = base_config(exposure={"scale": 0.0}, noise={"poisson": True},
                      detector={"read_noise_adu": 20.0, "offset_adu": 1000.0})
    img = run(cfg, seed=2)[1].image.astype(np.float64)
    assert img.std() == pytest.approx(20.0, rel=0.01)
    cfg = base_config(exposure={"scale": 0.0},
                      detector={"flatfield_sigma": 0.02, "offset_adu": 0.0},
                      background={"constant_adu": 1000.0})
    sim = Simulator(cfg, dtype=torch.float64)
    a, b = sim.run(seed=1).image, sim.run(seed=2).image
    assert np.array_equal(a, b)                       # the same pixels every frame
    assert a.std() == pytest.approx(20.0, rel=0.02)


def test_integer_frames_round_to_nearest():
    cfg = base_config(exposure={"scale": 0.0},
                      detector={"dtype": "uint16", "offset_adu": 100.7,
                                "saturation_adu": 65535})
    assert np.all(run(cfg)[1].image == 101)


def test_snr_and_recorded_fraction_account_for_noise_and_masks():
    base = base_config(exposure={"scale": 1e5})
    _, a = run(base)
    noisy = base_config(exposure={"scale": 1e5}, background={"constant_adu": 500.0},
                        detector={"read_noise_adu": 30.0})
    _, b = run(noisy)
    i = int(np.argmax(a.spots["counts_adu"]))
    s = a.spots
    area = 4 * math.pi * (1.5 ** 2 + 1 / 12)
    expect = s["counts_adu"][i] / math.sqrt(s["counts_adu"][i] + area * (500 + 900))
    assert b.spots["snr_estimate"][i] == pytest.approx(expect, rel=1e-3)
    cfg = _one_spot_window(20.0, gaps=[{"x": [21, 39]}])
    cfg["crystals"][0]["spread"] = {"sigma_deg": 0.4}
    cfg["sampling"] = {"n_samples": 4000}
    cfg["exposure"] = {"scale": 1e6}
    p = run(cfg)[1].peaks
    assert 0.05 < p["recorded_fraction"][0] < 0.95


# ── 34-ID-E template ───────────────────────────────────────────────────────

def test_from_geon_replaces_only_the_pose(tmp_path):
    import yaml

    from laue_torch.simulate.cli import main

    (tmp_path / "geoN.xml").write_text(
        '<geoN><Sample><Origin unit="micron">0 0 0</Origin><R unit="radian">0 0 0</R>'
        '</Sample><Detectors Ndetectors="1"><Detector N="0"><Npixels>1024 1024</Npixels>'
        '<size unit="mm">204.8 204.8</size><R unit="radian">-1.7 -0.7 -1.8</R>'
        '<P unit="mm">-144.0 26.5 402.0</P><ID>X</ID></Detector></Detectors></geoN>')
    assert main(["--from-geon", str(tmp_path / "geoN.xml"), "-o",
                 str(tmp_path / "c.yaml")]) == 0
    new = yaml.safe_load((tmp_path / "c.yaml").read_text())
    ref = yaml.safe_load(EXAMPLES["34ide"])
    assert new["detector"]["n_pixels"] == [1024, 1024]
    assert new["detector"]["pixel_size_um"] == pytest.approx([200.0, 200.0])
    assert new["detector"]["P_m"] == pytest.approx([-0.144, 0.0265, 0.402])
    assert new["detector"]["R_rodrigues_rad"] == pytest.approx([-1.7, -0.7, -1.8])
    for key in ref:
        if key != "detector":
            assert new[key] == ref[key]
    assert ref["detector"]["P_m"] == [0.028834, 0.002715, 0.513399]


# ── third review ───────────────────────────────────────────────────────────

@pytest.mark.parametrize("symbol, number, setting", [
    ("P n m m:2", 59, "2cab"), ("P m n m:1", 59, "1bca"), ("A b a a:2", 68, "2cab"),
    ("P n c b:2", 50, "2cab"), ("P m m n:2", 59, "2"),
])
def test_origin_suffix_keeps_the_axes_of_the_symbol(symbol, number, setting):
    from midas_hkls.space_group import SpaceGroup

    ph = _phase({"space_group": symbol, "lattice_nm": [0.4, 0.5, 0.6, 90, 90, 90],
                 "atoms": ["Si 0.1 0.2 0.3"]})
    want = SpaceGroup.from_number(number, setting)
    assert ph.space_group.hall_symbol == want.hall_symbol
    assert not any("origin" in n for n in ph.notes)


@pytest.mark.parametrize("symbol", ["P n m m", "P m n m", "P n c b", "B b a b"])
def test_non_standard_two_origin_symbols_warn(symbol):
    ph = _phase({"space_group": symbol, "lattice_nm": [0.4, 0.5, 0.6, 90, 90, 90]})
    assert any("origin choices" in n for n in ph.notes)


def test_suffix_that_does_not_apply_is_an_error():
    with pytest.raises(ValueError, match="does not apply"):
        _phase({"space_group": "P n m a:2", "lattice_nm": [0.4, 0.5, 0.6, 90, 90, 90]})


@pytest.mark.parametrize("bad", [
    dict(background={"fluorescence": {"level_adu": 1.0, "energy_keV": -8.0}}),
    dict(background={"fluorescence": {"level_adu": 1.0, "energy_keV": 8040.0}}),
    dict(background={"fluorescence": {"level_adu": 1.0, "energy_keV": 8.0,
                                      "material": "Unobtainium"}}),
    dict(detector={"pixel_size_um": [500, 500, 500]}),
    dict(detector={"pixel_size_um": [-500, 500]}),
    dict(detector={"n_pixels": [640, 480, 2]}),
    dict(detector={"reference_energy_keV": 0.0}),
    dict(detector={"gain_adu_per_photon": float("nan")}),
    dict(beam={"size_um": [-20, -20]}),
    dict(attenuation={"windows": [{"material": "Al", "thickness_um": -5}]}),
    dict(attenuation={"air_path": "false"}),
    dict(noise={"poisson": "false"}),
    dict(sample={"surface_normal": [0, 0, 0]}),
    dict(sampling={"n_samples": 0}),
    dict(detector={"n_pixels": [640.5, 480]}),
    dict(background={"smooth_random": {"amplitude": 0.1, "scale_px": 0}}),
    dict(crystals=[{"material": "Ni", "orientation": {"matrix": U0},
                    "spread": {"sigma_deg": -0.5}}]),
    dict(crystals=[{"material": "Ni", "orientation": {"matrix": U0},
                    "strain_sigma": -1e-3}]),
    dict(materials={"Ni": {"space_group": 225, "lattice_nm": NI_NM,
                           "atoms": ["Ni 0 0 0 1.0 -0.4"]}}),
    dict(crystals=[{"material": "Ni", "orientation": {"matrix": U0}, "position_um": [500]}]),
    dict(crystals=[{"material": "Ni", "orientation": {"matrix": U0},
                    "weight": float("nan")}]),
    dict(crystals=[{"material": "Ni", "orientation": {"quat": [0, 0, 0, 0]}}]),
    dict(crystals=[{"material": "Ni", "orientation": {"matrix": U0},
                    "bend": {"axis": [0, 0, 0], "angle_deg": 1}}]),
    dict(materials={"Ni": {"space_group": 225, "lattice_nm": NI_NM},
                    "unused": {"spacegroup": 1}}),
])
def test_invalid_values_are_errors(bad):
    with pytest.raises(ValueError):
        run(base_config(**bad))


def test_repeated_yaml_keys_are_errors():
    from laue_torch.simulate.config import load_yaml

    with pytest.raises(ValueError, match="repeats"):
        load_yaml("detector: {a: 1}\nbeam: 2\ndetector: {b: 3}\n")


def test_saved_config_replays_replaced_crystals_and_noise_free(tmp_path):
    import h5py
    import yaml

    cfg = base_config(
        sample={"surface_normal": [0.0, 0.6, -0.8]}, noise={"poisson": True},
        detector={"read_noise_adu": 3.0, "offset_adu": 50.0, "zingers_per_frame": 2.0},
        background={"fluorescence": {"level_adu": 500.0, "energy_keV": 7.5}})
    cfg["materials"] = {**cfg["materials"],
                        "Al": {"space_group": 225, "lattice_nm": [0.405] * 3 + [90] * 3,
                               "atoms": ["Al 0 0 0"]}}
    sim = Simulator(copy.deepcopy(cfg))
    other = [{"material": "Al", "orientation": "random"}]
    for noise in (True, False):
        a = sim.run(seed=4, crystals=other, noise=noise)
        assert a.info["noise_free"] is (not noise)
        assert set(a.info["materials"]) == {"Al", "Ni"}      # Ni: fluorescence
        a.save(tmp_path / "f.h5")
        with h5py.File(tmp_path / "f.h5") as hf:
            saved = yaml.safe_load(hf["/entry1/config"][()])
        b = Simulator(saved).run(seed=4)
        assert np.array_equal(a.image, b.image)


@pytest.mark.parametrize("response", ["photon", "energy"])
def test_spot_shot_noise_has_poisson_variance(response):
    cfg = base_config(
        noise={"poisson": True},
        detector={"response": response, "gain_adu_per_photon": 3.0,
                  "reference_energy_keV": 10.0},
        exposure={"peak_counts_adu": 400.0})
    sim = Simulator(copy.deepcopy(cfg), dtype=torch.float64)
    ref = sim.run(seed=0)
    i = isolated(ref, n=1)[0]
    x, y = int(round(ref.peaks["x_px"][i])), int(round(ref.peaks["y_px"][i]))
    win = (slice(y - 6, y + 7), slice(x - 6, x + 7))
    frames = np.stack([sim.run(seed=s).image[win] for s in range(250)])
    total = frames.sum(axis=(1, 2))
    lines = np.flatnonzero((ref.spots["h0"] == ref.peaks["h0"][i])
                           & (ref.spots["k0"] == ref.peaks["k0"][i])
                           & (ref.spots["l0"] == ref.peaks["l0"][i]))
    # var = g^2 * sum n_E (E/Eref)^2, with n_E photons of each harmonic
    w = ref.spots["energy_keV"][lines] / 10.0 if response == "energy" else 1.0
    expect = 9.0 * np.sum(ref.spots["photons"][lines] * w ** 2)
    assert total.var(ddof=1) == pytest.approx(expect, rel=0.25)
    assert total.mean() == pytest.approx(ref.bragg_adu[win].sum(), rel=0.01)


def test_smooth_background_zingers_saturation_and_masks():
    cfg = base_config(exposure={"scale": 0.0}, background={
        "constant_adu": 100.0, "smooth_random": {"amplitude": 0.2, "scale_px": 100}})
    sim = Simulator(cfg)
    a, b = sim.run(seed=1).background_adu, sim.run(seed=2).background_adu
    assert np.abs(a - b).max() > 5
    z = base_config(exposure={"scale": 0.0},
                    detector={"zingers_per_frame": 6.0, "saturation_adu": 1000.0})
    sim = Simulator(z)
    hits = [int((sim.run(seed=s).image > 0).sum()) for s in range(40)]
    assert len(set(hits)) > 5 and 6 < np.mean(hits) < 60
    m = base_config(detector={"saturation_adu": 100.0, "mask_circles": [[320, 240, 100]]},
                    exposure={"peak_counts_adu": 1000.0},
                    background={"constant_adu": 200.0})
    res = Simulator(m).run()
    assert res.info["saturated_pixels"] == int((~res.mask).sum())


def test_scatter_background_is_polarisation_weighted():
    cfg = base_config(background={"scatter_adu": 1000.0},
                      detector={"distance_mm": 60, "n_pixels": [641, 641],
                                "beam_center_px": [320.0, 320.0]})
    sim, res = run(cfg)
    b = res.background_adu
    # same scattering angle: horizontal is suppressed for horizontal polarisation
    two_theta = math.atan(300 * 0.5 / 60)
    h = 0.99
    expect = (1 - h * math.sin(two_theta) ** 2) / (1 - (1 - h) * math.sin(two_theta) ** 2)
    assert b[320, 620] / b[620, 320] == pytest.approx(expect, rel=1e-3)


def test_exposure_peak_ignores_masked_pixels():
    _, full = run(base_config())
    x, y = full.peaks["x_px"][0], full.peaks["y_px"][0]
    _, res = run(base_config(detector={"mask_circles": [[float(x), float(y), 12]]}))
    assert res.bragg_adu[~res.mask].max() == pytest.approx(20000, rel=1e-6)
    assert res.bragg_adu[res.mask].max() > 20000


def test_auto_sampling_leaves_no_strong_spot_below_half_density():
    cfg = base_config(beam={"spectrum": {"type": "pink", "center_keV": 25,
                                         "bandwidth_fwhm_percent": 0.5}})
    cfg["crystals"][0]["spread"] = {"sigma_deg": 0.3}
    cfg["sampling"] = {"max_samples": 400000, "samples_per_resolution_element": 100}
    res = run(cfg)[1]
    warned = [w for w in res.info["warnings"] if "density" in w or "under-sampled" in w]
    assert res.info["n_samples"][0] == 400000 or not warned


def test_command_line_rejects_ignored_options_and_names_by_seed(tmp_path):
    import yaml

    from laue_torch.simulate.cli import main

    for argv in (["--example", "34ide", "-o", str(tmp_path / "a.yaml"), "--frames", "3"],
                 ["--example", "34ide", "-o", str(tmp_path / "a.yaml"), "--seed", "3"],
                 ["x.yaml", "-o", str(tmp_path / "a.tif")],
                 ["x.yaml", "-o", str(tmp_path / "a.h5"), "--detector", "1"]):
        with pytest.raises(SystemExit):
            main(argv)
    cfg = base_config()
    (tmp_path / "c.yaml").write_text(yaml.safe_dump(cfg))
    for seed in ("10", "20"):
        assert main([str(tmp_path / "c.yaml"), "-o", str(tmp_path / "f.h5"),
                     "--frames", "2", "--seed", seed]) == 0
    assert sorted(p.name for p in tmp_path.glob("f_*.h5")) == [
        "f_00010.h5", "f_00011.h5", "f_00020.h5", "f_00021.h5"]


def test_from_geon_header_describes_the_chosen_detector(tmp_path):
    from laue_torch.simulate.examples import from_geon

    (tmp_path / "g.xml").write_text(
        '<geoN><Sample><Origin unit="micron">0 0 0</Origin><R unit="radian">0 0 0</R>'
        '</Sample><Detectors Ndetectors="2">' + "".join(
            f'<Detector N="{i}"><Npixels>{n} {n}</Npixels><size unit="mm">{n * 0.2} {n * 0.2}</size>'
            '<R unit="radian">-1.7 -0.7 -1.8</R><P unit="mm">-144.0 26.5 402.0</P>'
            f'<ID>DET{i}</ID></Detector>' for i, n in ((0, 2048), (1, 1024))) + "</Detectors></geoN>")
    text = from_geon(tmp_path / "g.xml", 1)
    head = text.split("detector:")[0]
    assert "detector 1" in head and "DET1" in head and "2048" not in text
    assert "2026-07-07" not in text
    with pytest.raises(ValueError):
        from_geon(tmp_path / "g.xml", -1)


@pytest.mark.parametrize("extra", [
    {}, {"sample": {"surface_normal": [0.0, 1.0, -1.0], "thickness_um": 15.0}}])
def test_tutorial_uses_every_material_and_fits_a_plate(tmp_path, extra, monkeypatch):
    import runpy
    import sys
    from pathlib import Path

    import h5py
    import yaml

    cfg = base_config(**copy.deepcopy(extra))
    cfg["materials"] = {**cfg["materials"],
                        "Al": {"space_group": 225, "lattice_nm": [0.405] * 3 + [90] * 3,
                               "atoms": ["Al 0 0 0"]}}
    cfg["sampling"] = {"n_samples": 200}
    (tmp_path / "c.yaml").write_text(yaml.safe_dump(cfg))
    script = Path(__file__).resolve().parents[1] / "examples" / "tutorial_simulate_dataset.py"
    monkeypatch.setattr(sys, "argv", ["t", "--out", str(tmp_path / "d"), "--frames", "6",
                                      "--config", str(tmp_path / "c.yaml")])
    runpy.run_path(str(script), run_name="__main__")
    used = set()
    for f in sorted((tmp_path / "d").glob("*.h5")):
        with h5py.File(f) as hf:
            saved = yaml.safe_load(hf["/entry1/config"][()])
        used |= {c["material"] for c in saved["crystals"]}
    assert used == {"Ni", "Al"}
