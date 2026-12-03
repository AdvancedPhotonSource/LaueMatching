"""Batch dataset generation (laue_torch.simulate.batch / dataset / reader)."""

from __future__ import annotations

import copy
import json
import math

import h5py
import numpy as np
import pytest
import torch

from laue_torch.simulate import Simulator
from laue_torch.simulate.batch import generate_dataset
from laue_torch.simulate.dataset import (compile_dist, draw_frame, frame_rng, make_variants,
                                         parse_dataset)
from laue_torch.simulate.reader import ShardDataset, collate

pytestmark = pytest.mark.unit

NI = {"C11": 246.5, "C12": 147.3, "C44": 124.7}


def batch_config(**ds_changes):
    cfg = {
        "detector": {"n_pixels": [160, 120], "pixel_size_um": [500, 500], "distance_mm": 100,
                     "beam_center_px": [78.0, 60.0], "psf": {"type": "gaussian", "sigma_px": 1.2},
                     "read_noise_adu": 3, "offset_adu": 100},
        "beam": {"spectrum": {"type": "flat", "e_min_keV": 10, "e_max_keV": 30}},
        "sample": {"surface_normal": [0, 0, -1], "thickness_um": 100},
        "materials": {"Ni": {"space_group": 225, "lattice_nm": [0.35238] * 3 + [90] * 3,
                             "atoms": ["Ni 0 0 0 1.0 0.4"]}},
        "sampling": {"n_samples": 48, "oversample": 2},
        "dataset": {
            "frames": 5, "seed": 40, "shard_size": 2,
            "grains": {
                "count": {"int": [1, 3]},
                "spread_sigma_deg": {"log_uniform": [0.01, 0.2]},
                "strain_sigma": {"log_uniform": [1e-5, 5e-4]},
                "weight": {"uniform": [0.3, 1.0]},
                "depth_um": {"start": {"uniform": [0, 30]}, "length": {"uniform": [10, 200]}},
                "extinction": {"probability": 0.5, "block_um": {"log_uniform": [1, 20]}},
                "tds": {"probability": 0.5, "temperature_K": {"uniform": [100, 500]}, "rays": 64,
                        "elastic_GPa": {"Ni": NI}},
            },
            "background": {"constant_adu": {"uniform": [0, 50]}},
            "exposure": {"peak_counts_adu": {"log_uniform": [2000, 30000]}},
            "noise": {"read_noise_adu": {"uniform": [1, 6]}},
            "variants": {"count": 3, "spectrum": {"e_min_keV": {"uniform": [8, 12]}},
                         "detector": {"distance_mm_sigma": 2.0, "beam_center_px_sigma": 2.0}},
        },
    }
    cfg["dataset"].update(ds_changes)
    return cfg


def same(a, b):
    return np.array_equal(a, b, equal_nan=a.dtype.kind == "f")


def shard_arrays(folder):
    out = {}
    for f in sorted(folder.glob("shard_*.h5")):
        with h5py.File(f, "r") as hf:
            for g in ("images", "frames", "spots", "peaks"):
                for c in hf[g]:
                    out.setdefault(f"{g}/{c}", []).append(hf[f"{g}/{c}"][()])
    return {k: np.concatenate(v) if v[0].ndim else np.array(v) for k, v in out.items()}


# ── distributions ─────────────────────────────────────────────────────────

def test_distributions_have_the_stated_moments_and_ranges():
    rng = np.random.default_rng(0)
    draw = lambda spec, n=20000: np.array([compile_dist(spec, "t")(rng) for _ in range(n)])
    u = draw({"uniform": [2, 6]})
    assert u.min() >= 2 and u.max() < 6 and abs(u.mean() - 4) < 0.05
    lu = draw({"log_uniform": [1e-3, 1e-1]})
    assert lu.min() >= 1e-3 and lu.max() <= 1e-1 and abs(np.log10(lu).mean() + 2) < 0.03
    n = draw({"normal": [3, 0.5]})
    assert abs(n.mean() - 3) < 0.02 and abs(n.std() - 0.5) < 0.02
    i = draw({"int": [1, 3]})
    assert set(i) == {1, 2, 3} and abs(i.mean() - 2) < 0.03
    c = draw({"choice": ["a", "b"], "p": [0.8, 0.2]})
    assert abs((c == "a").mean() - 0.8) < 0.02
    assert compile_dist(7, "t")(rng) == 7 and compile_dist({"const": 2.5}, "t")(rng) == 2.5


@pytest.mark.parametrize("spec", [{"uniform": [3, 1]}, {"log_uniform": [0, 1]}, {"gauss": [0, 1]},
                                  {"uniform": [0, 1], "int": [1, 2]}, {"normal": [0, -1]},
                                  {"int": [1.5, 3]}, True, "x", {"choice": []},
                                  {"choice": [1, 2], "p": [1]}, {"uniform": [0]}, {"const": 1, "p": [1]}])
def test_bad_distributions_are_refused(spec):
    with pytest.raises(ValueError):
        compile_dist(spec, "dataset.x")


def test_dataset_block_validation():
    mats = {"Ni": {}}
    ok = batch_config()["dataset"]
    parse_dataset(ok, mats)
    for change, match in [
        ({"frames": 0}, "frames"), ({"colour": 1}, "unknown keys"),
        ({"store": {"dtype": "int8"}}, "dtype"), ({"store": {"noisy": False, "bragg": False, "tds": False}}, "no image"),
        ({"grains": {"materials": ["Cu"]}}, "materials"),
        ({"grains": {"tds": {"temperature_K": 300, "elastic_GPa": {}}}}, "elastic_GPa"),
        ({"grains": {"extinction": {"probability": 2, "block_um": 1}}}, "probability"),
        ({"grains": {"extinction": {"probability": 1}}}, "block_um"),
        ({"grains": {"depth_um": {"start": 0}}}, "depth_um"),
        ({"background": {"level": 3}}, "constant_adu"),
        ({"variants": {"count": 0}}, "count"),
        ({"variants": {"count": 2, "detector": {"foo": 1}}}, "detector keys"),
    ]:
        with pytest.raises(ValueError, match=match):
            parse_dataset({**ok, **change}, mats)


def test_draw_frame_respects_limits_and_is_a_function_of_seed_and_index():
    ds = parse_dataset(batch_config()["dataset"], {"Ni": {}})
    seen_counts, ext, tds = set(), 0, 0
    for i in range(200):
        a = draw_frame(ds, frame_rng(40, i), depth_limit_um=100.0)
        b = draw_frame(ds, frame_rng(40, i), depth_limit_um=100.0)
        assert json.dumps(a, sort_keys=True) == json.dumps(b, sort_keys=True)
        seen_counts.add(len(a["crystals"]))
        for c in a["crystals"]:
            z0, z1 = c["depth_um"]
            assert 0 <= z0 < z1 <= 100.0 + 1e-9
            R = np.array(c["orientation"]["matrix"]).reshape(3, 3)
            assert np.allclose(R @ R.T, np.eye(3), atol=1e-12) and np.linalg.det(R) > 0
            ext += "extinction" in c
            tds += "tds" in c
    assert seen_counts == {1, 2, 3}
    n_grains = 200 * 2
    assert 0.35 * n_grains < ext < 0.65 * n_grains and 0.35 * n_grains < tds < 0.65 * n_grains
    assert draw_frame(ds, frame_rng(41, 0), 100.0) != draw_frame(ds, frame_rng(40, 0), 100.0)


def test_random_orientations_are_uniform():
    from laue_torch.simulate.dataset import _random_rotations

    R = _random_rotations(np.random.default_rng(1), 40000)
    angle = np.arccos(np.clip((np.trace(R, axis1=1, axis2=2) - 1) / 2, -1, 1))
    # Haar measure: the rotation angle has density (1 - cos a) / pi on [0, pi]
    hist = np.histogram(angle, bins=10, range=(0, np.pi))[0] / len(angle)
    edges = np.linspace(0, np.pi, 11)
    expect = (edges[1:] - edges[:-1] - (np.sin(edges[1:]) - np.sin(edges[:-1]))) / np.pi
    assert np.abs(hist - expect).max() < 0.01


# ── generation ────────────────────────────────────────────────────────────

@pytest.fixture(scope="module")
def inline(tmp_path_factory):
    out = tmp_path_factory.mktemp("inline")
    info = generate_dataset(batch_config(), out, devices=["cpu"], workers_per_device=1, progress=False)
    return out, info


def test_layout_and_counts(inline):
    out, info = inline
    assert info["frames"] == 5 and info["shards"] == 3 and len(list(out.glob("shard_*.h5"))) == 3
    a = shard_arrays(out)
    assert a["images/image"].shape == (5, 120, 160) and a["images/image"].dtype == np.uint16
    assert a["images/bragg_adu"].dtype == np.float16 and a["images/tds_adu"].shape == (5, 120, 160)
    assert list(a["frames/seed"]) == [40, 41, 42, 43, 44]
    assert (out / "manifest.csv").read_text().splitlines()[0].startswith("shard,index,")
    assert len((out / "manifest.csv").read_text().splitlines()) == 6
    assert len(json.loads((out / "variants.json").read_text())) == 3
    with h5py.File(out / "shard_00000.h5") as hf:
        assert hf["orientations"].shape == (2, 3, 3, 3)
        off = hf["spots/offsets"][()]
        assert off[0] == 0 and off[-1] == len(hf["spots/h"]) and np.all(np.diff(off) >= 0)
    assert a["frames/n_grains"].min() >= 1 and np.all(a["frames/peak_counts_adu"] > 0)


def test_a_frame_is_reproducible_alone_and_matches_its_shard(inline):
    """Frame 3 regenerated from (seed, index) with its variant gives the stored image
    and spot table: the shard holds exactly the simulator's output."""
    out, _ = inline
    cfg = batch_config()
    ds = parse_dataset(cfg["dataset"], cfg["materials"])
    raw = {k: v for k, v in cfg.items() if k != "dataset"}
    raw["crystals"] = []
    variants = make_variants(raw, ds)
    i = 3
    fr = draw_frame(ds, frame_rng(40, i), 100.0)
    sim = Simulator(copy.deepcopy(variants[fr["variant"]]))
    sim.cfg["exposure"]["peak_counts_adu"] = fr["peak_counts_adu"]
    sim.cfg["background"]["constant_adu"] = fr["background_constant_adu"]
    sim.cfg["detector"]["read_noise_adu"] = fr["read_noise_adu"]
    res = sim.run(seed=40 + i, crystals=fr["crystals"])
    a = shard_arrays(out)
    assert np.array_equal(a["images/image"][i], res.image)
    assert np.array_equal(a["images/bragg_adu"][i], res.bragg_adu.astype(np.float16))
    off = np.concatenate([[0], np.cumsum(a["frames/n_spots"])])
    sl = slice(off[i], off[i + 1])
    assert np.array_equal(a["spots/h"][sl], res.spots["h"])
    assert np.allclose(a["spots/x_px"][sl], res.spots["x_px"], atol=2e-5 * 160)
    assert np.allclose(a["spots/counts_adu"][sl], res.spots["counts_adu"], rtol=1e-6)


def test_worker_count_does_not_change_the_dataset(inline, tmp_path):
    out, _ = inline
    generate_dataset(batch_config(), tmp_path, devices=["cpu"], workers_per_device=2, progress=False)
    a, b = shard_arrays(out), shard_arrays(tmp_path)
    assert set(a) == set(b)
    for k in a:
        assert same(a[k], b[k]), k


def test_resume_redoes_only_missing_shards_and_refuses_a_different_config(inline, tmp_path):
    out, _ = inline
    generate_dataset(batch_config(), tmp_path, workers_per_device=1, progress=False)
    keep = (tmp_path / "shard_00000.h5").stat().st_mtime_ns
    (tmp_path / "shard_00001.h5").unlink()
    info = generate_dataset(batch_config(), tmp_path, workers_per_device=1, progress=False)
    assert info["new_frames"] == 2 and (tmp_path / "shard_00000.h5").stat().st_mtime_ns == keep
    a, b = shard_arrays(out), shard_arrays(tmp_path)
    assert all(same(a[k], b[k]) for k in a)
    with pytest.raises(ValueError, match="different config"):
        generate_dataset(batch_config(seed=99), tmp_path, workers_per_device=1, progress=False)
    info = generate_dataset(batch_config(seed=99), tmp_path, workers_per_device=1, overwrite=True,
                            progress=False)
    assert info["new_frames"] == 5 and shard_arrays(tmp_path)["frames/seed"][0] == 99


def test_distinct_seed_ranges_give_distinct_frames(inline, tmp_path):
    out, _ = inline
    generate_dataset(batch_config(), tmp_path, frames=2, seed=1000, workers_per_device=1, progress=False)
    a, b = shard_arrays(out), shard_arrays(tmp_path)
    assert list(b["frames/seed"]) == [1000, 1001]
    assert not np.array_equal(a["images/image"][:2], b["images/image"])


def test_variants_change_the_geometry_and_are_recorded(inline):
    out, _ = inline
    v = json.loads((out / "variants.json").read_text())
    assert len({json.dumps(x["detector"]["distance_mm"]) for x in v}) == 3
    assert len({x["beam"]["spectrum"]["e_min_keV"] for x in v}) == 3
    a = shard_arrays(out)
    assert set(a["frames/variant"]) <= {0, 1, 2}


def test_store_options_and_float32(tmp_path):
    cfg = batch_config(frames=2, shard_size=2, store={"noisy": False, "bragg": True, "tds": False,
                                                      "background": True, "dtype": "float32"})
    generate_dataset(cfg, tmp_path, workers_per_device=1, progress=False)
    with h5py.File(tmp_path / "shard_00000.h5") as hf:
        assert set(hf["images"]) == {"bragg_adu", "background_adu"}
        assert hf["images/bragg_adu"].dtype == np.float32


def test_a_config_without_dataset_or_with_crystals_is_handled(tmp_path):
    cfg = batch_config()
    cfg.pop("dataset")
    with pytest.raises(ValueError, match="dataset"):
        generate_dataset(cfg, tmp_path, progress=False)
    cfg = batch_config(frames=1)
    cfg["crystals"] = [{"material": "Ni", "orientation": "random"}]
    generate_dataset(cfg, tmp_path / "x", workers_per_device=1, progress=False)   # crystals ignored


# ── reader ────────────────────────────────────────────────────────────────

def test_reader_items_and_dataloader(inline):
    out, _ = inline
    ds = ShardDataset(out, images=("image", "tds_adu"), tables=("spots", "peaks"))
    assert len(ds) == 5 and ds.materials == ["Ni"]
    a = shard_arrays(out)
    off = np.concatenate([[0], np.cumsum(a["frames/n_spots"])])
    for i in (0, 3, 4, -1):
        it = ds[i]
        j = i % 5
        assert it["image"].shape == (1, 120, 160) and it["image"].dtype == torch.float32
        assert np.array_equal(it["image"][0].numpy(), a["images/image"][j].astype(np.float32))
        assert len(it["spots"]["h"]) == a["frames/n_spots"][j]
        assert np.array_equal(it["spots"]["h"].numpy(), a["spots/h"][off[j]:off[j + 1]])
        assert it["orientations"].shape == (a["frames/n_grains"][j], 3, 3)
        assert it["seed"] == 40 + j and "material" in it["spots"]
    with pytest.raises(IndexError):
        ds[5]
    batch = collate([ds[0], ds[1]])
    assert batch["image"].shape == (2, 1, 120, 160) and len(batch["spots"]) == 2
    with pytest.raises(ValueError, match="did not store"):
        ShardDataset(out, images=("background_adu",))
    import pickle

    assert len(pickle.loads(pickle.dumps(ds))) == 5       # DataLoader workers need it


# ── the per-frame caches must not change any answer ───────────────────────

def _phase(tmp):
    from laue_torch.simulate.material import Phase

    return Phase("GaAs", {"space_group": 216, "lattice_nm": [0.56533] * 3 + [90] * 3,
                          "atoms": ["Ga 0 0 0 1.0 0.6", "As 0.25 0.25 0.25 1.0 0.7"]}, tmp)


def test_cached_structure_factors_equal_a_fresh_computation(tmp_path):
    used = _phase(tmp_path)
    all_h = used.hkls(30.0)
    for sel in (slice(0, 300), slice(200, 700), slice(5, 900, 7), slice(0, 50)):
        sub = all_h[sel][torch.randperm(len(all_h[sel]), generator=torch.Generator().manual_seed(1))]
        a = used.f2_table(sub, 8.0, 30.0)
        b = _phase(tmp_path).f2_table(sub, 8.0, 30.0)
        assert torch.allclose(a[0].double(), b[0].double(), rtol=1e-6, atol=1e-6)
        assert a[1:] == b[1:]


def test_reflection_lists_are_reused_but_cut_to_the_limit_asked_for(tmp_path):
    from laue_torch.io import generate_hkls

    ph = _phase(tmp_path)
    for e in (30.0, 30.001, 30.9, 31.3, 29.2):
        want = generate_hkls(ph.sg_num, ph.lattice_nm, e, space_group=ph.space_group)
        assert {tuple(r) for r in ph.hkls(e).tolist()} == {tuple(r) for r in want.tolist()}, e
    assert len(ph._hkl_cache) <= 2          # nearby limits share one generated list


def test_tabulated_attenuation_equals_direct_evaluation():
    from laue_torch.simulate.material import Absorber

    a = Absorber({"Gd": 0.83, "O": 0.085, "S": 0.085}, 7.3)
    e = torch.rand(20000, dtype=torch.float64, generator=torch.Generator().manual_seed(0)) * 60 + 3
    e[:2000] = 7.2428 + torch.linspace(-0.01, 0.01, 2000, dtype=torch.float64)      # Gd L3 edge
    got, want = a.mu_per_um(e), a._exact(e)
    assert float(((got - want).abs() / want).max()) < 1e-5
    far = torch.linspace(0.5, 300, 200, dtype=torch.float64)                       # outside the table
    assert torch.allclose(a.mu_per_um(far), a._exact(far), rtol=0, atol=0)


def test_mixed_device_kinds_are_refused(tmp_path):
    with pytest.raises(ValueError, match="one kind"):
        generate_dataset(batch_config(), tmp_path, devices=["cpu", "cuda:0"], progress=False)


# ── defects found in the review of 0.3.0 ──────────────────────────────────

def _run_with_file_size_limit(tmp_path, workers, **ds):
    """The batch command in its own process, where no file may exceed 64 kB, so
    every shard write fails."""
    import subprocess
    import sys

    import yaml

    resource = pytest.importorskip("resource")
    cfg = batch_config(**ds)
    cfg["detector"]["n_pixels"] = [160, 120]
    path = tmp_path / "batch.yaml"
    path.write_text(yaml.safe_dump(cfg))
    limit = lambda: resource.setrlimit(resource.RLIMIT_FSIZE, (65536, 65536))
    return subprocess.run([sys.executable, "-m", "laue_torch.simulate.batch", str(path), "-o",
                           str(tmp_path / "out"), "--devices", "cpu", "--workers-per-device",
                           str(workers), "--mode", "shared", "--batch-frames", "2"],
                          preexec_fn=limit, capture_output=True, text=True, timeout=180)


@pytest.mark.parametrize("workers, frames", [(2, 40000), (1, 4)])
def test_a_failing_writer_ends_the_command_with_an_error(tmp_path, workers, frames):
    # many shards: queueing their numbers used to hang, before any work above
    # 32767 on macOS, and at exit once the workers were gone
    done = _run_with_file_size_limit(tmp_path, workers, frames=frames, shard_size=1)
    assert done.returncode != 0, done.stderr[-2000:]
    # in a single process HDF5 itself may crash at exit after a write it could
    # not flush (plain h5py does too), after the error has been reported
    if workers > 1:
        assert done.returncode == 1, (done.returncode, done.stderr[-2000:])
    else:       # a stopped worker may leave its unfinished file; the next run removes it
        assert not list((tmp_path / "out").glob("shard_*.part"))
    assert "writer failed" in done.stderr
    assert not list((tmp_path / "out").glob("shard_*.h5"))


def test_an_input_file_edited_during_a_run_is_refused(tmp_path, monkeypatch):
    from laue_torch.simulate import batch

    bg = tmp_path / "bg.npy"
    np.save(bg, np.full((120, 160), 5.0))
    cfg = batch_config(frames=4, shard_size=2)
    cfg["background"] = {"image": {"file": str(bg)}}
    render = batch._independent_frame

    def edit_after_first_shard(pool, ds, i, fr):
        if i == 2:
            np.save(bg, np.full((120, 160), 500.0))
        return render(pool, ds, i, fr)

    monkeypatch.setattr(batch, "_independent_frame", edit_after_first_shard)
    out = tmp_path / "d"
    with pytest.raises(RuntimeError, match="changed during the run"):
        generate_dataset(cfg, out, workers_per_device=1, progress=False)
    assert [p.name for p in sorted(out.glob("shard_*"))] == ["shard_00000.h5"]


def test_empty_blocks_and_missing_const_values(tmp_path):
    cfg = batch_config(frames=2)
    cfg["background"] = None
    cfg["dataset"].pop("background")
    generate_dataset(cfg, tmp_path / "d", progress=False)
    assert len(ShardDataset(tmp_path / "d")) == 2
    for value in (None, float("nan"), "nan", "inf"):
        with pytest.raises(ValueError, match="const"):
            compile_dist({"const": value}, "t")


def test_a_half_written_dataset_record(tmp_path):
    out = tmp_path / "d"
    generate_dataset(batch_config(frames=2), out, progress=False)
    (out / "dataset_config.json").write_text('{"hash": "ab')
    with pytest.raises(ValueError, match="unreadable"):
        generate_dataset(batch_config(frames=2), out, progress=False)
    generate_dataset(batch_config(frames=2), out, overwrite=True, progress=False)
    assert len(ShardDataset(out)) == 2


def test_diffuse_rays_fewer_than_weighted_orientations():
    from laue_torch.simulate.engine import _pick_by_weight

    w = torch.ones(1000, dtype=torch.float64)
    w[700] = 999.0                                     # half of the weight in one row
    w /= w.sum()
    for offset in (0.0, 0.5, 0.999):
        idx = _pick_by_weight(w, 100, offset)
        assert len(idx) == 100 and int((idx == 700).sum()) in (49, 50, 51)
    many = torch.cat([_pick_by_weight(w, 7, (k + 0.5) / 400) for k in range(400)])
    assert abs(float((many == 700).double().mean()) - float(w[700])) < 0.01


def test_a_single_diffuse_ray_is_random():
    from laue_torch.simulate.tds import TDS, parse_tds

    tds = TDS(parse_tds({"temperature_K": 300, "elastic_GPa": NI}, 0), 43.8, 4, "cpu")
    a, b = tds.draw(1, 1)[0], tds.draw(1, 2)[0]
    assert not torch.allclose(a, b)


def test_a_writer_that_fails_after_the_last_frame_raises(tmp_path):
    import threading

    from laue_torch.simulate.writer import ShardWriter

    store = {"compression": "none", "format": "dense", "bin": 1, "roi": None, "dtype": "float32"}
    writer = ShardWriter(tmp_path / "shard_00000.h5", 1, store, 1, {"unstorable": object()})
    seen = []

    def close():
        try:
            writer.close()
        except RuntimeError as exc:
            seen.append(str(exc))

    t = threading.Thread(target=close, daemon=True)
    t.start()
    t.join(30)
    assert not t.is_alive() and seen and "writer failed" in seen[0]


def test_resume_notices_an_edited_cif_and_lone_mosaic_keys_are_refused(tmp_path):
    cif = tmp_path / "ni.cif"
    text = """data_Ni
_cell_length_a 3.5238
_cell_length_b 3.5238
_cell_length_c 3.5238
_cell_angle_alpha 90
_cell_angle_beta 90
_cell_angle_gamma 90
_symmetry_space_group_name_H-M 'F m -3 m'
_symmetry_Int_Tables_number 225
loop_
_atom_site_label
_atom_site_type_symbol
_atom_site_fract_x
_atom_site_fract_y
_atom_site_fract_z
_atom_site_occupancy
Ni1 Ni 0 0 0 1
"""
    cif.write_text(text)
    cfg = batch_config(frames=2)
    cfg["materials"] = {"Ni": {"cif": str(cif)}}
    try:
        generate_dataset(cfg, tmp_path / "d", progress=False)
    except ImportError:
        pytest.skip("no CIF reader installed")
    cif.write_text(text.replace("3.5238", "3.6000"))
    with pytest.raises(ValueError, match="different config"):
        generate_dataset(cfg, tmp_path / "d", progress=False)
    for lone in ({"mosaic_sigma_deg": 0.05}, {"path_um": 20.0}):
        bad = batch_config()
        bad["dataset"]["grains"]["extinction"] = {"block_um": 3.0, **lone}
        with pytest.raises(ValueError, match="go together"):
            generate_dataset(bad, tmp_path / "e", progress=False)


def test_a_repointed_input_link_is_refused(tmp_path, monkeypatch):
    import os

    from laue_torch.simulate import batch

    for name, level in (("v1.npy", 5.0), ("v2.npy", 500.0)):
        np.save(tmp_path / name, np.full((120, 160), level))
    link = tmp_path / "bg.npy"
    try:
        os.symlink("v1.npy", link)
    except OSError:
        pytest.skip("no symlinks here")
    cfg = batch_config(frames=4, shard_size=2)
    cfg["background"] = {"image": {"file": str(link)}}
    render = batch._independent_frame

    def repoint_after_first_shard(pool, ds, i, fr):
        if i == 2:
            link.unlink()
            os.symlink("v2.npy", link)
        return render(pool, ds, i, fr)

    monkeypatch.setattr(batch, "_independent_frame", repoint_after_first_shard)
    out = tmp_path / "d"
    with pytest.raises(RuntimeError, match="changed during the run"):
        generate_dataset(cfg, out, workers_per_device=1, progress=False)
    assert [p.name for p in sorted(out.glob("shard_*"))] == ["shard_00000.h5"]


def test_workers_share_out_every_shard_once():
    import multiprocessing as mp

    from laue_torch.simulate.batch import _next_shard

    taken = mp.get_context("spawn").Value("q", 0)
    todo = [3, 5, 8]
    assert [_next_shard(todo, taken) for _ in range(5)] == [3, 5, 8, None, None]
