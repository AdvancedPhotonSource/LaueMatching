"""Shared mode (laue_torch.simulate.fast): agreement with the reference engine,
independence of the batch, output options (sparse, bin, roi) and streaming."""

from __future__ import annotations

import copy

import h5py
import numpy as np
import pytest
import torch

from laue_torch.simulate import Simulator
from laue_torch.simulate.batch import generate_dataset, iter_batches
from laue_torch.simulate.dataset import parse_dataset
from laue_torch.simulate.fast import SharedRenderer
from laue_torch.simulate.reader import ShardDataset

from .test_simulate import U0, base_config
from .test_simulate_batch import NI, batch_config

pytestmark = pytest.mark.unit


def key(s):
    return {(int(c), int(h), int(k), int(l)): i
            for i, (c, h, k, l) in enumerate(zip(s["crystal"], s["h"], s["k"], s["l"]))}


def plate_config(**extra):
    cfg = base_config()
    cfg["sample"] = {"surface_normal": [0, 0, -1], "thickness_um": 60}
    cfg["exposure"] = {"scale": 1.0}
    cfg["crystals"] = []
    cfg.update(extra)
    return cfg


def both(cfg, crystals, seed=3):
    ref = Simulator(copy.deepcopy(cfg)).run(seed=seed, crystals=copy.deepcopy(crystals), noise=False)
    r = SharedRenderer(Simulator(copy.deepcopy(cfg)))
    out = r.render([{"seed": seed, "crystals": copy.deepcopy(crystals)}], noise=False)
    return ref, out["frames"][0], {k: v[0].numpy() for k, v in out["images"].items()}


def test_point_crystals_are_identical_to_the_reference_engine():
    """With one sub-ray per spot there is no sampling: every number must match,
    including extinction, polarisation, absorption and the sensor."""
    cfg = base_config()                    # no sample slab: a crystal without depth is a point
    cfg["crystals"] = []
    cfg["exposure"] = {"scale": 1.0}
    cfg["detector"]["sensor"] = {"formula": {"Si": 1}, "density_g_cm3": 2.33, "thickness_um": 300}
    cfg["attenuation"] = {"air_path": True}
    cfg["output"] = {"min_spot_counts_adu": 0.0}
    crystals = [{"material": "Ni", "orientation": {"matrix": U0},
                 "extinction": {"block_um": 2.0, "mosaic_sigma_deg": 0.02, "path_um": 15.0}},
                {"material": "Ni", "orientation": {"euler_deg": [40, 70, 10]}, "weight": 0.4}]
    ref, fr, img = both(cfg, crystals)
    a, b = ref.spots, fr["spots"]
    assert len(a["h"]) > 40 and set(key(a)) == set(key(b))
    i = np.array([key(b)[k] for k in key(a)])
    j = np.array(list(key(a).values()))
    for c, tol in (("counts_adu", 1e-5), ("x_px", 1e-7), ("y_px", 1e-7), ("energy_keV", 1e-9),
                   ("F2", 1e-6), ("extinction_factor", 3e-6), ("nominal_x_px", 1e-9)):
        assert np.allclose(b[c][i], a[c][j], rtol=tol, atol=tol), c
    assert np.abs(img["bragg_adu"] - ref.bragg_adu).sum() < 2e-5 * ref.bragg_adu.sum()
    assert fr["intensity_scale"] == 1.0


def test_spread_strain_and_depth_agree_with_the_reference_engine():
    cfg = plate_config(sampling={"samples_per_resolution_element": 2000, "min_samples": 4096})
    crystals = [{"material": "Ni", "orientation": {"matrix": U0}, "spread": {"sigma_deg": 0.15},
                 "strain_sigma": 3e-4, "depth_um": [5.0, 40.0]},
                {"material": "Ni", "orientation": {"euler_deg": [40, 70, 10]},
                 "spread": {"sigma_deg": 0.05}, "weight": 0.5}]
    ref, fr, img = both(cfg, crystals)
    a, b = ref.spots, fr["spots"]
    strong = [k for k, i in key(a).items() if a["counts_adu"][i] > 1e-3 * a["counts_adu"].max()]
    assert len(strong) > 40 and not [k for k in strong if k not in key(b)]
    i = np.array([key(b)[k] for k in strong])
    j = np.array([key(a)[k] for k in strong])
    assert np.abs(b["counts_adu"][i] / a["counts_adu"][j] - 1).max() < 0.01
    assert np.hypot(b["x_px"][i] - a["x_px"][j], b["y_px"][i] - a["y_px"][j]).max() < 0.05
    for c in ("sigma_x_px", "sigma_y_px"):
        assert np.abs(b[c][i] - a[c][j]).max() < 0.05, c
    assert np.abs(b["energy_sigma_keV"][i] - a["energy_sigma_keV"][j]).max() < 0.005
    assert img["bragg_adu"].sum() == pytest.approx(ref.bragg_adu.sum(), rel=2e-3)
    assert np.abs(img["bragg_adu"] - ref.bragg_adu).sum() < 5e-3 * ref.bragg_adu.sum()


def test_band_edge_spots_get_enough_rays():
    """A spot straddling the end of the band keeps its effective sample count."""
    cfg = plate_config(beam={"spectrum": {"type": "flat", "e_min_keV": 10, "e_max_keV": 24.78}},
                       sampling={"samples_per_resolution_element": 2000})
    crystals = [{"material": "Ni", "orientation": {"matrix": U0}, "spread": {"sigma_deg": 0.1}}]
    ref, fr, _ = both(cfg, crystals)
    a, b = ref.spots, fr["spots"]
    for k, i in key(a).items():
        if a["counts_adu"][i] > 0.01 * a["counts_adu"].max():
            assert b["counts_adu"][key(b)[k]] == pytest.approx(a["counts_adu"][i], rel=0.05), k


def test_thermal_diffuse_agrees_with_the_reference_engine():
    cfg = plate_config()
    crystals = [{"material": "Ni", "orientation": {"matrix": U0}, "spread": {"sigma_deg": 0.05},
                 "tds": {"temperature_K": 300, "elastic_GPa": NI, "rays": 4096}}]
    ref, fr, img = both(cfg, crystals)
    assert img["tds_adu"].sum() == pytest.approx(ref.tds_adu.sum(), rel=0.03)

    def blocks(x, n=40):
        return x[: x.shape[0] // n * n, : x.shape[1] // n * n].reshape(
            x.shape[0] // n, n, x.shape[1] // n, n).sum((1, 3))

    diff = np.abs(blocks(img["tds_adu"]) - blocks(ref.tds_adu)).sum() / ref.tds_adu.sum()
    other = Simulator(copy.deepcopy(cfg)).run(seed=4, crystals=copy.deepcopy(crystals), noise=False)
    noise = np.abs(blocks(other.tds_adu) - blocks(ref.tds_adu)).sum() / ref.tds_adu.sum()
    assert diff < 2.0 * noise, (diff, noise)        # no worse than a reference re-draw
    assert fr["tds"][0]["nodes"] > 0 and fr["tds"][0]["photons"] > 0


def test_a_frame_does_not_depend_on_the_batch_it_is_rendered_in():
    cfg = plate_config()
    cfg["exposure"] = {"peak_counts_adu": 5000}
    cfg["detector"]["read_noise_adu"] = 3
    c = lambda m: [{"material": "Ni", "orientation": {"matrix": U0}, "spread": {"sigma_deg": m},
                    "depth_um": [1.0, 20.0]}]
    frames = [{"seed": s, "crystals": c(0.03 + 0.02 * s)} for s in range(4)]
    r = SharedRenderer(Simulator(copy.deepcopy(cfg)))
    together = r.render(copy.deepcopy(frames))
    alone = r.render([copy.deepcopy(frames[2])])
    small = SharedRenderer(Simulator(copy.deepcopy(cfg)), chunk_rays=7000).render([copy.deepcopy(frames[2])])
    for other in (alone, small):
        a, b = together["images"]["bragg_adu"][2], other["images"]["bragg_adu"][0]
        assert torch.allclose(a, b, rtol=1e-4, atol=1e-3)
        same = (together["images"]["image"][2] == other["images"]["image"][0]).double().mean()
        assert float(same) > 0.9999                   # the very same shot noise
        s, t = together["frames"][2]["spots"], other["frames"][0]["spots"]
        assert np.array_equal(s["h"], t["h"]) and np.allclose(s["counts_adu"], t["counts_adu"], rtol=1e-6)
    assert not torch.equal(together["images"]["image"][0], together["images"]["image"][1])


def test_shared_mode_refuses_what_it_cannot_render():
    r = SharedRenderer(Simulator(plate_config()))
    with pytest.raises(ValueError, match="independent mode"):
        r.render([{"seed": 0, "crystals": [{"material": "Ni", "orientation": {"matrix": U0},
                                            "bend": {"axis": [1, 0, 0], "angle_deg": 0.5}}]}])
    with pytest.raises(ValueError, match="at least one frame"):
        r.render([])


def test_empty_frame_is_background_only():
    cfg = plate_config()
    cfg["background"] = {"constant_adu": 25.0}
    out = SharedRenderer(Simulator(cfg)).render([{"seed": 1, "crystals": []}], noise=False)
    assert float(out["images"]["bragg_adu"].max()) == 0.0
    assert torch.allclose(out["images"]["image"][0], torch.full_like(out["images"]["image"][0], 25.0))
    assert len(out["frames"][0]["spots"]["h"]) == 0


# ── the batch tool ────────────────────────────────────────────────────────

def shared_config(**ds):
    cfg = batch_config(frames=6, shard_size=4, mode="shared", batch_frames=3)
    cfg["sampling"] = {"oversample": 2, "samples_per_resolution_element": 100, "min_samples": 256}
    cfg["dataset"].update(ds)
    return cfg


@pytest.fixture(scope="module")
def dense(tmp_path_factory):
    out = tmp_path_factory.mktemp("dense")
    generate_dataset(shared_config(), out, progress=False)
    return out


def test_shared_dataset_layout_and_batch_size_independence(dense, tmp_path):
    ds = ShardDataset(dense, images=("image", "bragg_adu", "tds_adu"))
    assert len(ds) == 6
    with h5py.File(dense / "shard_00000.h5") as hf:
        assert hf.attrs["mode"] == "shared" and hf["images/image"].compression is None
        assert list(hf["frames/seed"]) == [40, 41, 42, 43]
    generate_dataset(shared_config(batch_frames=1), tmp_path, progress=False)
    other = ShardDataset(tmp_path, images=("image", "bragg_adu", "tds_adu"))
    for i in range(6):
        a, b = ds[i], other[i]
        assert torch.allclose(a["bragg_adu"], b["bragg_adu"], rtol=2e-3, atol=0.5)
        assert float((a["image"] == b["image"]).double().mean()) > 0.995
        assert np.array_equal(a["spots"]["h"].numpy(), b["spots"]["h"].numpy())


def test_sparse_writer_round_trip(dense, tmp_path):
    store = {"format": "sparse", "sparse_min_adu": {"image": 130.0, "bragg_adu": 1.0, "tds_adu": 0.0},
             "compression": "lzf"}
    generate_dataset(shared_config(store=store), tmp_path, progress=False)
    a = ShardDataset(dense, images=("image", "bragg_adu", "tds_adu"))
    b = ShardDataset(tmp_path, images=("image", "bragg_adu", "tds_adu"))
    for i in range(6):
        x, y = a[i], b[i]
        for name, thr in (("image", 130.0), ("bragg_adu", 1.0), ("tds_adu", 0.0)):
            d, s = x[name], y[name]
            kept = s != 0
            assert torch.allclose(s[kept], d[kept], rtol=2e-3, atol=0.51), name
            # nothing clearly above the threshold is dropped, nothing below it kept
            assert not bool(((d > thr + 0.51) & ~kept).any()), name
            assert not bool(((d < thr - 0.51) & kept).any()), name
    with h5py.File(tmp_path / "shard_00000.h5") as hf:
        g = hf["images_sparse/bragg_adu"]
        assert list(g.attrs["shape"]) == [120, 160] and len(g["offsets"]) == 5
        assert len(g["index"]) < 0.5 * 4 * 120 * 160


def test_bin_and_roi_transform_images_and_spot_positions(dense, tmp_path):
    roi, b = [20, 10, 120, 100], 2
    generate_dataset(shared_config(store={"roi": roi, "bin": b}), tmp_path, progress=False)
    full = ShardDataset(dense, images=("image", "bragg_adu"))
    cut = ShardDataset(tmp_path, images=("image", "bragg_adu"))
    for i in (0, 5):
        f, c = full[i], cut[i]
        assert c["image"].shape == (1, 50, 60)
        for name in ("image", "bragg_adu"):
            want = f[name][0, 10:110, 20:140].reshape(50, 2, 60, 2).sum((1, 3))
            assert torch.allclose(c[name][0], want, rtol=3e-3, atol=2.0), name
        assert torch.allclose(c["spots"]["x_px"], (f["spots"]["x_px"] - 20 + 0.5) / 2 - 0.5, atol=1e-3)
        assert torch.allclose(c["spots"]["y_px"], (f["spots"]["y_px"] - 10 + 0.5) / 2 - 0.5, atol=1e-3)
        assert torch.allclose(c["spots"]["sigma_x_px"], f["spots"]["sigma_x_px"] / 2, atol=1e-5)
    with pytest.raises(ValueError, match="outside"):
        generate_dataset(shared_config(store={"roi": [100, 0, 100, 10]}), tmp_path / "bad", progress=False)


def test_independent_mode_takes_the_same_output_options(tmp_path):
    cfg = shared_config(mode="independent", frames=2, store={"format": "sparse", "bin": 2,
                        "sparse_min_adu": {"image": 500.0}})
    generate_dataset(cfg, tmp_path, workers_per_device=1, progress=False)
    it = ShardDataset(tmp_path, images=("image", "bragg_adu"))[0]
    assert it["image"].shape == (1, 60, 80) and float(it["image"][it["image"] > 0].min()) > 500


def test_streaming_gives_the_frames_of_the_dataset(dense):
    ds = ShardDataset(dense, images=("bragg_adu",))
    got = list(iter_batches(shared_config(), frames=6, batch_frames=3))
    assert [i for idx, _, _ in got for i in idx] == list(range(6))
    idx, images, results = got[1]
    assert images["image"].shape == (3, 120, 160) and len(results) == 3
    assert torch.allclose(images["bragg_adu"][0], ds[3]["bragg_adu"][0], rtol=2e-3, atol=0.5)
    assert np.array_equal(results[0]["spots"]["h"], ds[3]["spots"]["h"].numpy())
    endless = iter_batches(shared_config(), batch_frames=2, start=100, tables=False)
    first, second = next(endless), next(endless)
    assert first[0] == [100, 101] and second[0] == [102, 103] and "spots" not in first[2][0]


def test_new_dataset_keys_are_validated():
    mats = {"Ni": {}}
    ok = shared_config()["dataset"]
    assert parse_dataset(ok, mats)["store"]["compression"] == "none"
    assert parse_dataset({**ok, "mode": "independent"}, mats)["store"]["compression"] == "lzf"
    for change, match in [({"mode": "fast"}, "mode"), ({"batch_frames": 0}, "batch_frames"),
                          ({"store": {"format": "coo"}}, "format"),
                          ({"store": {"format": "sparse"}}, "sparse_min_adu.image"),
                          ({"store": {"compression": "zip"}}, "compression"),
                          ({"store": {"bin": 0}}, "bin"), ({"store": {"roi": [0, 0, 5]}}, "roi"),
                          ({"store": {"sparse_min_adu": {"foo": 1}}}, "sparse_min_adu keys")]:
        with pytest.raises(ValueError, match=match):
            parse_dataset({**ok, **change}, mats)


@pytest.mark.parametrize("psf,oversample", [({"type": "gaussian", "sigma_px": 1.2}, 3),
                                            ({"type": "double_gaussian", "sigma_px": 0.9,
                                              "wide_sigma_px": 4.0, "wide_fraction": 0.05}, 2),
                                            ({"type": "pseudo_voigt", "fwhm_px": 2.5, "eta": 0.4}, 2),
                                            ({"type": "gaussian", "sigma_px": 0.7}, 1)])
def test_batched_blur_equals_the_engines_convolution(psf, oversample):
    """The strided-filter path (as run on a GPU) against psf.convolve_bin."""
    from laue_torch.simulate.fast import _Blur
    from laue_torch.simulate.psf import build_psf, convolve_bin

    k = build_psf(psf, oversample, ".")
    pad, n_pix = k.radius_cells + oversample, (37, 29)
    grid = torch.zeros(2, n_pix[1] * oversample + 2 * pad, n_pix[0] * oversample + 2 * pad, dtype=torch.float64)
    rng = torch.Generator().manual_seed(0)
    for i in range(2):
        for _ in range(40):
            y = int(torch.randint(grid.shape[1], (1,), generator=rng))
            x = int(torch.randint(grid.shape[2], (1,), generator=rng))
            grid[i, y, x] += float(torch.rand(1, generator=rng)) * 1000
    blur = _Blur(k, oversample, pad, n_pix, "cpu")
    got = torch.stack([convolve_bin(g.float(), k, oversample, pad, n_pix) for g in grid])
    run = blur.apply(grid, force_filters=True)
    assert torch.allclose(run.double(), got.double(), rtol=1e-4, atol=1e-3)


def test_shared_mode_reports_the_same_warnings():
    cfg = plate_config()
    cfg["materials"]["Ni"]["atoms"] = ["Ni 0 0 0 1.0 3.0"]          # far from what the constants imply
    crystals = [{"material": "Ni", "orientation": {"matrix": U0}, "spread": {"sigma_deg": 0.05},
                 "tds": {"temperature_K": 300, "elastic_GPa": NI, "rays": 128}}]
    ref, fr, _ = both(cfg, crystals)
    want = [w for w in ref.info["warnings"] if "Debye-Waller" in w]
    assert want and [w for w in fr["warnings"] if "Debye-Waller" in w] == want
    capped = plate_config(sampling={"max_samples": 1500, "min_samples": 100})
    fr = both(capped, [{"material": "Ni", "orientation": {"matrix": U0},
                        "spread": {"sigma_deg": 0.5}}])[1]
    assert any("max_samples" in w for w in fr["warnings"])


@pytest.mark.parametrize("response", ["photon", "energy"])
def test_shot_noise_variance_matches_the_reference(response):
    """The frames' noise has the reference engine's variance, spots and diffuse
    scattering together, for both kinds of detector response."""
    cfg = plate_config()
    cfg["detector"].update(response=response, read_noise_adu=2.0, offset_adu=50.0)
    cfg["exposure"] = {"peak_counts_adu": 3000}
    cfg["background"] = {"constant_adu": 40.0}
    cfg["noise"] = {"poisson": True}
    crystals = [{"material": "Ni", "orientation": {"matrix": U0}, "spread": {"sigma_deg": 0.1},
                 "tds": {"temperature_K": 300, "elastic_GPa": NI, "rays": 512}}]
    sim = Simulator(copy.deepcopy(cfg))
    ref = sim.run(seed=3, crystals=copy.deepcopy(crystals))
    out = SharedRenderer(Simulator(copy.deepcopy(cfg))).render(
        [{"seed": 3, "crystals": copy.deepcopy(crystals)}])["images"]
    # residual of each frame about its OWN mean (the sub-rays differ), in units of
    # the reference engine's expected pixel variance
    fast_mean = (out["bragg_adu"][0] + out["tds_adu"][0] + out["background_adu"][0]).numpy() + 50.0
    ref_mean = ref.expected_adu + 50.0
    r_ref = ref.image.astype(float) - ref_mean
    r_fast = out["image"][0].numpy() - fast_mean
    for lo, hi in ((0, 120), (120, 600), (600, 3500)):
        a, b = (ref_mean >= lo) & (ref_mean < hi), (fast_mean >= lo) & (fast_mean < hi)
        assert a.sum() > 20 and b.sum() > 20
        excess = lambda r, m, s: float(np.mean(r[s] ** 2) / np.mean(m[s] - 50.0 + 4.0))
        # one noise realisation each: the variance of n pixels is itself uncertain
        # by sqrt(2 / n) in either frame, so allow four of the combined sigma
        # (the per-pixel variance IMAGE is compared exactly in a test below)
        assert excess(r_fast, fast_mean, b) == pytest.approx(
            excess(r_ref, ref_mean, a), rel=max(0.05, 4 * (4 / a.sum()) ** 0.5)), (lo, hi, a.sum())


# ── defects found in review, one test each ────────────────────────────────

def _blocks(x, n=4):
    return x[: x.shape[0] // n * n, : x.shape[1] // n * n].reshape(
        x.shape[0] // n, n, x.shape[1] // n, n).sum((1, 3))


@pytest.mark.parametrize("what", ["strain_e22_e12", "beam", "divergence"])
def test_anisotropic_broadening_is_not_striped(what):
    """Every pair of sampling dimensions must fill its square: a lattice with
    near-integer relations between its steps beads such spots."""
    cfg = plate_config(sampling={"samples_per_resolution_element": 500})
    crystal = {"material": "Ni", "orientation": {"matrix": U0}}
    if what == "strain_e22_e12":
        crystal["strain_sigma"] = [0, 2e-3, 0, 0, 0, 2e-3]
    elif what == "beam":
        cfg["beam"] = {**cfg["beam"], "size_um": [600.0, 600.0], "profile": "tophat"}
        crystal["spread"] = {"sigma_deg": 0.02}
    else:
        cfg["beam"] = {**cfg["beam"], "divergence_mrad": [10.0, 10.0]}
        crystal["spread"] = {"sigma_deg": 0.02}
    ref, fr, img = both(cfg, [crystal])
    other = Simulator(copy.deepcopy(cfg)).run(seed=4, crystals=[copy.deepcopy(crystal)], noise=False)
    a, b, c = _blocks(ref.bragg_adu), _blocks(img["bragg_adu"]), _blocks(other.bragg_adu)
    sel = a > 0.02 * a.max()
    rms = lambda y: float(np.sqrt(np.mean((y[sel] - a[sel]) ** 2)) / a[sel].mean())
    assert rms(b) < max(1.7 * rms(c), 0.03), (rms(b), rms(c))
    assert img["bragg_adu"].sum() == pytest.approx(ref.bragg_adu.sum(), rel=5e-3)
    assert not any("max_samples" in w for w in fr["warnings"])


@pytest.mark.parametrize("n", [1024, 4096, 16384])
def test_sampling_points_fill_every_pair_of_dimensions(n):
    from laue_torch.simulate.fast import _NDIM

    r = SharedRenderer(Simulator(plate_config()))
    u = r._points(n)[:n].numpy()
    shift = np.random.default_rng(0).random(_NDIM)
    u = (u + shift) % 1.0
    for i in range(_NDIM):
        for j in range(i + 1, _NDIM):
            h = np.histogram2d(u[:, i], u[:, j], bins=16, range=[[0, 1], [0, 1]])[0]
            # independent random points give about 1; a lattice with near-integer
            # relations between its steps (the defect this guards against) 30-100
            assert ((h - n / 256) ** 2 / (n / 256)).mean() < 3.0, (i, j)


@pytest.mark.parametrize("bandwidth,spread", [(0.49, 0.09), (3.0, 0.31)])
def test_spots_in_the_wing_of_a_pink_beam_are_sampled_or_reported(bandwidth, spread):
    cfg = plate_config(beam={"spectrum": {"type": "pink", "center_keV": 18.0,
                                          "bandwidth_fwhm_percent": bandwidth, "shape": "tophat"}})
    rng = np.random.default_rng(1)
    errors, silent = [], 0
    for _ in range(6):
        q = rng.normal(size=4)
        crystal = {"material": "Ni", "orientation": {"quat": (q / np.linalg.norm(q)).tolist()},
                   "spread": {"sigma_deg": spread}}
        hi = copy.deepcopy(cfg)
        hi["sampling"] = {"samples_per_resolution_element": 4000, "max_samples": 500000}
        truth = Simulator(hi).run(seed=11, crystals=[copy.deepcopy(crystal)], noise=False)
        fr = SharedRenderer(Simulator(copy.deepcopy(cfg))).render(
            [{"seed": 3, "crystals": [copy.deepcopy(crystal)]}], noise=False)["frames"][0]
        a, b = truth.spots, fr["spots"]
        if not len(a["h"]):
            continue
        for k, i in key(a).items():
            if a["counts_adu"][i] > 0.3 * a["counts_adu"].max() and a["recorded_fraction"][i] > 0.99:
                got = b["counts_adu"][key(b)[k]] if k in key(b) else 0.0
                err = abs(got / a["counts_adu"][i] - 1)
                errors.append(err)
                silent += bool(err > 0.2 and not any("under-sampled" in w or "max_samples" in w
                                                     for w in fr["warnings"]))
    assert errors and np.median(errors) < 0.05 and silent == 0, (np.median(errors), max(errors), silent)


def test_shot_noise_variance_image_matches_pixel_for_pixel(monkeypatch):
    """Integrating detector, sharp spots: the variance must be as sharp as the
    signal (one sub-ray per spot makes both engines exact)."""
    from laue_torch.simulate import detector, engine, fast

    seen = {}
    real = detector.apply_noise

    def spy(tag):
        def f(expected, variance, *a, **k):
            seen[tag] = (expected.double().clone(), variance.double().clone())
            return real(expected, variance, *a, **k)
        return f

    monkeypatch.setattr(engine, "apply_noise", spy("ref"))
    monkeypatch.setattr(fast, "apply_noise", spy("fast"))
    cfg = base_config()
    cfg["crystals"] = []
    cfg["detector"].update(response="energy", psf={"type": "gaussian", "sigma_px": 0.7})
    cfg["exposure"] = {"scale": 1.0}
    cr = [{"material": "Ni", "orientation": {"matrix": U0}}]
    both(cfg, cr)
    (e_a, v_a), (e_b, v_b) = seen["ref"], seen["fast"]
    sel = e_a > 1e-3 * e_a.max()
    assert torch.allclose(e_b[sel], e_a[sel], rtol=1e-4, atol=0)
    assert torch.allclose(v_b[sel], v_a[sel], rtol=1e-4, atol=0)


def test_fixed_pattern_cache_is_keyed_by_what_the_pattern_depends_on():
    import types

    from laue_torch.simulate.detector import apply_noise

    base = dict(fixed_pattern_seed=0, flatfield_sigma=0.0, offset_adu=0.0, read_noise_adu=0.0,
                saturation_adu=1000.0, dtype="float32", hot_pixel_fraction=1e-3,
                dead_pixel_fraction=0.0, zingers_per_frame=0.0, mask_value_adu=0.0)
    mean = torch.zeros(64, 64, dtype=torch.float64)
    mask = torch.zeros(64, 64, dtype=torch.bool)

    def hot(seed, precision):
        det = types.SimpleNamespace(cfg=dict(base, fixed_pattern_seed=seed))
        f, _ = apply_noise(mean, mean, det, mask, False, torch.Generator().manual_seed(0),
                           return_tensor=True, precision=precision)
        return torch.nonzero(f > 100).tolist()

    want = {s: hot(s, torch.float64) for s in range(11)}
    for k in range(60):
        assert hot(k % 11, torch.float32) == want[k % 11], k


def test_noise_free_images_are_never_clipped(tmp_path):
    big = shared_config(frames=2, store={"bin": 2}, exposure={"peak_counts_adu": 60000})
    generate_dataset(big, tmp_path / "a", progress=False)
    with h5py.File(tmp_path / "a" / "shard_00000.h5") as hf:
        assert hf["images/bragg_adu"].dtype == np.float32 and hf["images/bragg_adu"][()].max() > 65504
    forced = shared_config(frames=2, store={"bin": 2, "dtype": "float16"}, exposure={"peak_counts_adu": 60000})
    with pytest.raises((ValueError, RuntimeError), match="float16|writer"):
        generate_dataset(forced, tmp_path / "b", progress=False)


def test_resume_and_overwrite_keep_what_is_still_valid(tmp_path, monkeypatch):
    import yaml

    out = tmp_path / "d"
    cfg = shared_config(variants={"count": 3, "spectrum": {"e_min_keV": {"uniform": [8, 12]},
                                                           "e_max_keV": {"uniform": [26, 32]}}})
    (tmp_path / "c.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
    monkeypatch.chdir(tmp_path)
    generate_dataset("c.yaml", out, progress=False)
    stamp = (out / "shard_00000.h5").stat().st_mtime_ns
    # absolute path, smaller batch, and --overwrite on an unchanged config
    for kw in (dict(batch_frames=1), dict(overwrite=True)):
        info = generate_dataset(tmp_path / "c.yaml", out, progress=False, **kw)
        assert info["new_frames"] == 0 and (out / "shard_00000.h5").stat().st_mtime_ns == stamp
    # rewriting the YAML with keys in another order draws the same variants
    spec = cfg["dataset"]["variants"]["spectrum"]
    cfg["dataset"]["variants"]["spectrum"] = {k: spec[k] for k in reversed(list(spec))}
    before = (out / "variants.json").read_text()
    generate_dataset(copy.deepcopy(cfg) | {"_base_dir": str(tmp_path)}, out, progress=False)
    after = (out / "variants.json").read_text()
    import json

    pick = lambda t: [(v["beam"]["spectrum"]["e_min_keV"], v["beam"]["spectrum"]["e_max_keV"]) for v in json.loads(t)]
    assert pick(before) == pick(after)


def test_bad_settings_are_refused_before_anything_is_written(tmp_path):
    for change, match in [(dict(store={"roi": [100, 0, 100, 10]}), "outside"),
                          (dict(store={"bin": 500}), "larger than"),
                          (dict(), "only one of")]:
        cfg = shared_config(**change)
        if match == "only one of":
            cfg["exposure"] = {"scale": 1e-3}
        with pytest.raises(ValueError, match=match):
            generate_dataset(cfg, tmp_path / "x", progress=False)
        assert not (tmp_path / "x" / "dataset_config.json").exists()


def test_reader_refuses_a_dataset_with_a_missing_shard(dense, tmp_path):
    import shutil

    shutil.copytree(dense, tmp_path / "d")
    (tmp_path / "d" / "shard_00000.h5").unlink()
    with pytest.raises(ValueError, match="missing"):
        ShardDataset(tmp_path / "d")


def test_the_batch_yaml_in_the_guide_runs(tmp_path):
    """The `dataset:` block printed in docs/laue-simulate.md, on a matching setup."""
    from pathlib import Path

    from laue_torch.simulate.config import load_yaml

    guide = Path(__file__).resolve().parents[3] / "docs" / "laue-simulate.md"
    if not guide.exists():
        pytest.skip("repository docs not available")
    text = guide.read_text()
    block = next(b for b in text.split("```yaml\n")[1:] if b.startswith("dataset:")).split("```")[0]
    ds = load_yaml(block)["dataset"]
    cfg = shared_config()
    ds.update(frames=2, shard_size=2, batch_frames=2)
    ds["grains"]["count"] = 1
    ds["grains"]["tds"]["rays"] = 64
    cfg["dataset"] = ds
    cfg["sampling"] = {"oversample": 2, "samples_per_resolution_element": 50, "min_samples": 128}
    assert generate_dataset(cfg, tmp_path, progress=False)["new_frames"] == 2


def test_noise_free_images_keep_their_type_and_values_with_several_workers(tmp_path):
    """Workers must resolve the stored type as the parent does: unresolved, they
    rounded faint signal to integers."""
    cfg = batch_config(frames=4, shard_size=2)              # no store.dtype given
    cfg["sampling"] = {"n_samples": 48, "oversample": 2}
    generate_dataset(cfg, tmp_path / "one", workers_per_device=1, progress=False)
    generate_dataset(cfg, tmp_path / "two", workers_per_device=2, progress=False)
    for k in (0, 1):
        with h5py.File(tmp_path / "one" / f"shard_{k:05d}.h5") as a, \
                h5py.File(tmp_path / "two" / f"shard_{k:05d}.h5") as b:
            for name in ("images/bragg_adu", "images/tds_adu", "images/image"):
                assert a[name].dtype == b[name].dtype and np.array_equal(a[name][()], b[name][()]), name
            assert a["images/bragg_adu"].dtype == np.float16


@pytest.mark.parametrize("n,match", [(1, "one sub-ray"), (32, "under-sampled")])
def test_fixed_sample_counts_warn_in_shared_mode_too(n, match):
    cfg = plate_config(sampling={"n_samples": n})
    ref, fr, _ = both(cfg, [{"material": "Ni", "orientation": {"matrix": U0}, "spread": {"sigma_deg": 0.3}}])
    assert any(match in w for w in ref.info["warnings"]) and any(match in w for w in fr["warnings"])


def test_an_invalid_overwrite_deletes_nothing(tmp_path):
    out = tmp_path / "d"
    generate_dataset(shared_config(frames=2), out, progress=False)
    with pytest.raises(ValueError, match="one kind"):
        generate_dataset(shared_config(frames=2, seed=9), out, overwrite=True,
                         devices=["cpu", "cuda:0"], progress=False)
    assert (out / "shard_00000.h5").exists()


def test_editing_a_named_file_is_a_different_dataset(tmp_path):
    np.savetxt(tmp_path / "spec.txt", np.array([[10.0, 1.0], [30.0, 1.0]]))
    cfg = shared_config(frames=2)
    cfg["dataset"].pop("variants")
    cfg["beam"] = {"spectrum": {"type": "table", "file": "spec.txt"}}
    cfg["_base_dir"] = str(tmp_path)
    generate_dataset(cfg, tmp_path / "d", progress=False)
    np.savetxt(tmp_path / "spec.txt", np.array([[10.0, 1.0], [30.0, 0.2]]))
    with pytest.raises(ValueError, match="different config"):
        generate_dataset(cfg, tmp_path / "d", progress=False)


def test_generating_in_process_leaves_the_caller_unchanged(tmp_path):
    import logging

    log = logging.getLogger("laue_torch.simulate")
    log.setLevel(logging.INFO)
    threads = torch.get_num_threads()
    generate_dataset(shared_config(frames=1), tmp_path, progress=False)
    assert log.level == logging.INFO and torch.get_num_threads() == threads
    log.setLevel(logging.NOTSET)


@pytest.mark.parametrize("mode", ["shared", "independent"])
@pytest.mark.parametrize("block", [{"background": {"constant_adu": -500}},
                                   {"noise": {"read_noise_adu": -5}},
                                   {"exposure": {"peak_counts_adu": 0}},
                                   {"exposure": {"peak_counts_adu": -100}}])
def test_impossible_drawn_settings_are_refused_in_both_modes(tmp_path, mode, block):
    with pytest.raises(ValueError):
        generate_dataset(shared_config(frames=2, mode=mode, **block), tmp_path / "d", progress=False)
    assert not (tmp_path / "d" / "dataset_config.json").exists()
    if mode == "shared":
        key = {"background": "constant_adu", "noise": "read_noise_adu", "exposure": "peak_counts_adu"}
        name, value = next(iter(block.items()))
        r = SharedRenderer(Simulator(plate_config(exposure={})))
        with pytest.raises(ValueError):
            r.render([{"seed": 1, "crystals": [], key[name]: next(iter(value.values()))}])


def test_a_wrong_config_neither_destroys_nor_blocks_a_folder(tmp_path):
    out = tmp_path / "d"
    bad = shared_config(frames=2)
    bad["detector"]["psf"] = {"type": "gaussian", "sigma_pix": 1.0}
    with pytest.raises(ValueError):
        generate_dataset(bad, out, progress=False)
    generate_dataset(shared_config(frames=2), out, progress=False)      # not blocked
    with pytest.raises(ValueError):
        generate_dataset(bad, out, overwrite=True, progress=False)
    with pytest.raises(ValueError, match="not available"):
        generate_dataset(shared_config(frames=2, seed=7), out, overwrite=True,
                         devices=["cuda:99"], progress=False)
    assert len(ShardDataset(out)) == 2                                  # untouched


def test_a_missing_last_shard_and_odd_blocks_are_reported(dense, tmp_path):
    import shutil

    shutil.copytree(dense, tmp_path / "d")
    (tmp_path / "d" / "shard_00001.h5").unlink()
    with pytest.raises(ValueError, match="missing"):
        ShardDataset(tmp_path / "d")
    mats = {"Ni": {}}
    ok = shared_config()["dataset"]
    parse_dataset({**ok, "store": None, "grains": None}, mats)
    parse_dataset({**ok, "grains": {"count": {"p": [0.5, 0.5], "choice": [1, 2]}}}, mats)
    for change in ({"grains": {"count": 1.7}}, {"grains": [1]}, {"store": 3}):
        with pytest.raises(ValueError):
            parse_dataset({**ok, **change}, mats)


def test_a_params_file_is_expanded_into_the_dataset(tmp_path):
    text = ("P_Array 0.0 0.0 0.1\nR_Array 0.0 0.0 0.0\nNrPxX 160\nNrPxY 120\nPxX 0.0005\n"
            "PxY 0.0005\nElo 10\nEhi 30\nSpaceGroup 225\nSymmetry F\n"
            "LatticeParameter 0.35238 0.35238 0.35238 90 90 90\n")
    (tmp_path / "p.txt").write_text(text)
    cfg = shared_config(frames=2)
    cfg["dataset"].pop("variants")
    for k in ("detector", "beam", "materials"):
        cfg.pop(k)
    cfg["params_file"] = "p.txt"
    cfg["_base_dir"] = str(tmp_path)
    cfg["materials"] = {"Ni": {"space_group": 225, "lattice_nm": [0.35238] * 3 + [90] * 3,
                               "atoms": ["Ni 0 0 0 1.0 0.4"]}}
    cfg["dataset"]["grains"]["materials"] = ["Ni"]
    generate_dataset(copy.deepcopy(cfg), tmp_path / "d", progress=False)
    assert "P_m" in (tmp_path / "d" / "variants.json").read_text()
    (tmp_path / "p.txt").write_text(text.replace("Ehi 30", "Ehi 22"))
    with pytest.raises(ValueError, match="different config"):
        generate_dataset(cfg, tmp_path / "d", progress=False)
    # and an edit while a run is going stops it, like an edit of any other input
    from laue_torch.simulate import batch

    (tmp_path / "p.txt").write_text(text)
    emit = batch._shared_batch

    def edit_then_render(*args):
        (tmp_path / "p.txt").write_text(text.replace("Ehi 30", "Ehi 18"))
        return emit(*args)

    batch._shared_batch = edit_then_render
    try:
        with pytest.raises(RuntimeError, match="changed during the run"):
            generate_dataset(copy.deepcopy(cfg), tmp_path / "e", workers_per_device=1, progress=False)
    finally:
        batch._shared_batch = emit
    assert not list((tmp_path / "e").glob("shard_*.h5"))


def test_orientation_samples_and_phonon_offsets_are_not_paired_by_construction(monkeypatch):
    """The engine's diffuse rays combine one orientation sample with one q; the
    two must be independent, or each node's diffuse scattering is biased."""
    from laue_torch.simulate.engine import Simulator as Sim

    seen = {}
    real = Sim._trace

    def spy(self, *a, **k):
        if k.get("diffuse") is not None:
            seen["U"], seen["q"] = a[3].U.clone(), k["diffuse"].q.clone()
        return real(self, *a, **k)

    monkeypatch.setattr(Sim, "_trace", spy)
    cfg = plate_config()
    crystal = {"material": "Ni", "orientation": {"matrix": U0}, "spread": {"sigma_deg": 0.6},
               "tds": {"temperature_K": 300, "elastic_GPa": NI, "rays": 4096}}
    for seed in (5, 6, 7, 11):
        Simulator(copy.deepcopy(cfg)).run(seed=seed, crystals=[copy.deepcopy(crystal)], noise=False)
        R = seen["U"] @ torch.tensor(U0, dtype=torch.float64).reshape(3, 3).T
        rot = torch.stack([R[:, 2, 1] - R[:, 1, 2], R[:, 0, 2] - R[:, 2, 0], R[:, 1, 0] - R[:, 0, 1]], 1)
        q = seen["q"]
        radius = q.norm(dim=1, keepdim=True)
        other = torch.cat([radius, q / radius, torch.atan2(q[:, 1], q[:, 0])[:, None]], 1)
        c = np.corrcoef(torch.cat([rot, other], 1).numpy().T)[:3, 3:]
        assert np.abs(c).max() < 0.08, (seed, np.abs(c).max())


def test_diffuse_nodes_agree_between_the_engines_with_a_wide_spread():
    from laue_torch.simulate.engine import _NEAR
    from laue_torch.simulate.engine import Simulator as Sim
    from laue_torch.simulate import fast

    cfg = plate_config(beam={"spectrum": {"type": "pink", "center_keV": 20.0,
                                          "bandwidth_fwhm_percent": 8.0}})
    crystal = {"material": "Ni", "orientation": {"matrix": U0}, "spread": {"sigma_deg": 0.6},
               "tds": {"temperature_K": 300, "elastic_GPa": NI, "rays": 16384}}
    cap = {}
    real_e, real_s = Sim._trace, fast.SharedRenderer._trace

    def te(self, *a, **k):
        acc = real_e(self, *a, **k)
        if k.get("diffuse") is not None:
            cap["e"] = {tuple(h): float(v) for h, v in zip(a[4].tolist(), acc[:, _NEAR])}
        return acc

    def ts(self, M, G, pg, ph, n, *a, **k):
        out = real_s(self, M, G, pg, ph, n, *a, **k)
        if k.get("tds") is not None:
            cap["s"] = {tuple(h): float(v) for h, v in zip(M["hkls_np"][ph.numpy()].tolist(), out)}
        return out

    Sim._trace, fast.SharedRenderer._trace = te, ts
    try:
        totals = np.zeros(2)
        for seed in (5, 6):
            both(cfg, [crystal], seed=seed)
            e, s = cap["e"], cap["s"]
            strong = sorted(e, key=e.get, reverse=True)[:10]
            rel = np.array([s.get(h, 0.0) / e[h] - 1 for h in strong])
            assert np.median(np.abs(rel)) < 0.06 and np.abs(rel).max() < 0.2, rel
            totals += [sum(e.values()), sum(s.values())]
    finally:
        Sim._trace, fast.SharedRenderer._trace = real_e, real_s
    assert totals[1] == pytest.approx(totals[0], rel=0.015)


def test_a_shard_from_another_config_is_redone_and_never_read(dense, tmp_path):
    import shutil

    out = tmp_path / "d"
    generate_dataset(shared_config(), out, progress=False)
    stray = tmp_path / "other"
    generate_dataset(shared_config(background={"constant_adu": 400}), stray, progress=False)
    shutil.copy(stray / "shard_00001.h5", out / "shard_00001.h5")        # as an orphan would
    with pytest.raises(ValueError, match="different config"):
        ShardDataset(out)
    info = generate_dataset(shared_config(), out, progress=False)
    assert info["new_frames"] == 2 and len(ShardDataset(out)) == 6


def test_workers_stop_writing_when_the_parent_dies(tmp_path):
    """Kill only the parent of a two-worker run: no worker may add shards."""
    import signal
    import subprocess
    import sys
    import time

    import yaml

    cfg = shared_config(frames=60, shard_size=3, mode="independent")
    cfg["sampling"] = {"n_samples": 3000, "oversample": 2}
    (tmp_path / "c.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
    out = tmp_path / "d"
    p = subprocess.Popen([sys.executable, "-m", "laue_torch.simulate.batch", str(tmp_path / "c.yaml"),
                          "-o", str(out), "--workers-per-device", "2"],
                         stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    start = time.time()
    while not list(out.glob("shard_*.h5")) and time.time() - start < 120:
        time.sleep(0.3)
    assert p.poll() is None, "the run ended before it could be killed"
    p.send_signal(signal.SIGTERM)
    p.wait(30)
    time.sleep(6)                                   # whatever was in flight settles
    have = sorted(x.name for x in out.glob("shard_*.h5"))
    time.sleep(8)
    assert sorted(x.name for x in out.glob("shard_*.h5")) == have and len(have) < 20
