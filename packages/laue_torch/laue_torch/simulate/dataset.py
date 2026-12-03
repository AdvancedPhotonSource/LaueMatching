"""Per-frame random draws for dataset generation (``laue-simulate-batch``).

A batch config is an ordinary simulator config plus a ``dataset`` block that says
what varies from frame to frame. Every value in it is a *distribution*:

====================  =====================================================
``5`` or ``{const: 5}``  a constant
``{uniform: [a, b]}``    uniform on [a, b)
``{log_uniform: [a, b]}`` log-uniform, ``0 < a < b``
``{normal: [m, s]}``     Gaussian
``{int: [a, b]}``        integer uniform on a..b inclusive
``{choice: [...]}``      one of the listed values (optional ``p: [...]``)
====================  =====================================================

Draws use a generator seeded from ``(dataset seed, frame index)``, so a frame
depends on nothing else: the dataset is the same whatever the worker count, and
any frame can be regenerated alone.
"""

from __future__ import annotations

import copy
import math
from typing import Any, Callable

import numpy as np

__all__ = ["compile_dist", "parse_dataset", "draw_frame", "make_variants",
           "frame_rng", "upper_bound"]

_DIST_KEYS = {"const", "uniform", "log_uniform", "normal", "int", "choice", "p"}


def compile_dist(spec, where: str) -> Callable[[np.random.Generator], Any]:
    """A function ``rng -> value`` for a distribution spec."""
    if isinstance(spec, bool):
        raise ValueError(f"{where}: a boolean is not a distribution")
    if isinstance(spec, (int, float)):
        if not math.isfinite(spec):
            raise ValueError(f"{where} must be finite")
        return lambda rng, v=spec: v
    if not isinstance(spec, dict):
        raise ValueError(f"{where}: give a number or one of {{const, uniform, log_uniform, "
                         f"normal, int, choice}}")
    bad = set(spec) - _DIST_KEYS
    kinds = [k for k in spec if k != "p"]
    if bad or len(kinds) != 1 or ("p" in spec and kinds[0] != "choice"):
        raise ValueError(f"{where}: exactly one of const, uniform, log_uniform, normal, int, "
                         f"choice (p only with choice); got {sorted(spec)}")
    kind, val = kinds[0], spec[kinds[0]]
    if kind == "const":
        number = val
        if isinstance(val, str):                    # YAML reads a bare nan or inf as text
            try:
                number = float(val)
            except ValueError:
                pass
        if val is None or (isinstance(number, float) and not math.isfinite(number)):
            raise ValueError(f"{where}.const needs a finite value, got {val!r}")
        return lambda rng, v=val: v
    if kind == "choice":
        if not isinstance(val, list) or not val:
            raise ValueError(f"{where}.choice must be a non-empty list")
        p = spec.get("p")
        if p is not None:
            p = np.asarray(p, float)
            if p.shape != (len(val),) or np.any(p < 0) or not p.sum() > 0:
                raise ValueError(f"{where}.p must be {len(val)} non-negative weights")
            p = p / p.sum()
        return lambda rng, v=val, p=p: v[int(rng.choice(len(v), p=p))]
    if not isinstance(val, (list, tuple)) or len(val) != 2 or not all(
            isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x) for x in val):
        raise ValueError(f"{where}.{kind} must be two finite numbers")
    a, b = float(val[0]), float(val[1])
    if kind == "uniform":
        if not a <= b:
            raise ValueError(f"{where}.uniform needs a <= b")
        return lambda rng: float(rng.uniform(a, b)) if a < b else a
    if kind == "log_uniform":
        if not 0 < a <= b:
            raise ValueError(f"{where}.log_uniform needs 0 < a <= b")
        return lambda rng: float(math.exp(rng.uniform(math.log(a), math.log(b))))
    if kind == "normal":
        if not b >= 0:
            raise ValueError(f"{where}.normal needs sigma >= 0")
        return lambda rng: float(rng.normal(a, b))
    if int(a) != a or int(b) != b or not a <= b:
        raise ValueError(f"{where}.int needs integers a <= b")
    return lambda rng: int(rng.integers(int(a), int(b) + 1))


def upper_bound(spec):
    """Largest value a distribution can give, or ``None`` when unbounded."""
    if isinstance(spec, (int, float)):
        return float(spec)
    kind = next(k for k in spec if k != "p")
    val = spec[kind]
    if kind == "const":
        return float(val)
    if kind in ("uniform", "log_uniform", "int"):
        return float(val[1])
    if kind == "choice":
        return float(max(val))
    return None


_STORE = {"noisy": True, "bragg": True, "tds": True, "background": False,
          "dtype": None, "format": "dense", "compression": None, "bin": 1,
          "roi": None, "sparse_min_adu": None}
_SPARSE_MIN = {"image": None, "bragg_adu": 0.5, "tds_adu": 0.5, "background_adu": 0.0}
_TOP = {"frames", "seed", "shard_size", "store", "grains", "background", "exposure",
        "noise", "variants", "mode", "batch_frames"}
_GRAIN_KEYS = {"count", "materials", "spread_sigma_deg", "strain_sigma", "weight",
               "depth_um", "extinction", "tds"}


def parse_dataset(raw: dict, materials: dict) -> dict:
    """Validate the ``dataset`` block and compile its distributions."""
    if not isinstance(raw, dict):
        raise ValueError("dataset must be a mapping")
    bad = set(raw) - _TOP
    if bad:
        raise ValueError(f"unknown keys in dataset: {sorted(bad)}")
    ds: dict = {}
    for key in ("frames",):
        if not isinstance(raw.get(key), int) or isinstance(raw.get(key), bool) or raw[key] < 1:
            raise ValueError("dataset.frames must be an integer >= 1")
    ds["frames"] = raw["frames"]
    ds["seed"] = raw.get("seed", 0)
    ds["shard_size"] = raw.get("shard_size", 256)
    for key in ("seed", "shard_size"):
        v = ds[key]
        if not isinstance(v, int) or isinstance(v, bool) or v < (0 if key == "seed" else 1):
            raise ValueError(f"dataset.{key} must be an integer >= {0 if key == 'seed' else 1}")
    store = dict(_STORE)
    given_store = raw.get("store") or {}
    if not isinstance(given_store, dict):
        raise ValueError("dataset.store must be a mapping")
    bad = set(given_store) - set(_STORE)
    if bad:
        raise ValueError(f"unknown keys in dataset.store: {sorted(bad)}")
    store.update(given_store)
    if store["dtype"] not in (None, "float16", "float32"):
        raise ValueError("dataset.store.dtype must be float16 or float32")
    for k in ("noisy", "bragg", "tds", "background"):
        if not isinstance(store[k], bool):
            raise ValueError(f"dataset.store.{k} must be true or false")
    if not any(store[k] for k in ("noisy", "bragg", "tds", "background")):
        raise ValueError("dataset.store stores no image")
    ds["mode"] = raw.get("mode", "independent")
    if ds["mode"] not in ("shared", "independent"):
        raise ValueError("dataset.mode must be 'shared' or 'independent'")
    ds["batch_frames"] = raw.get("batch_frames")
    b = ds["batch_frames"]
    if b is not None and (not isinstance(b, int) or isinstance(b, bool) or b < 1):
        raise ValueError("dataset.batch_frames must be an integer >= 1")
    if store["format"] not in ("dense", "sparse"):
        raise ValueError("dataset.store.format must be dense or sparse")
    if store["compression"] is None:
        store["compression"] = "none" if ds["mode"] == "shared" else "lzf"
    if store["compression"] not in ("none", "lzf", "gzip"):
        raise ValueError("dataset.store.compression must be none, lzf or gzip")
    if not isinstance(store["bin"], int) or isinstance(store["bin"], bool) or store["bin"] < 1:
        raise ValueError("dataset.store.bin must be an integer >= 1")
    roi = store["roi"]
    if roi is not None and not (isinstance(roi, list) and len(roi) == 4 and all(
            isinstance(v, int) and not isinstance(v, bool) for v in roi)
            and roi[0] >= 0 and roi[1] >= 0 and roi[2] >= 1 and roi[3] >= 1):
        raise ValueError("dataset.store.roi is [x0, y0, width, height] in detector pixels")
    mins = dict(_SPARSE_MIN)
    given = store["sparse_min_adu"] or {}
    if not isinstance(given, dict) or set(given) - set(mins):
        raise ValueError(f"dataset.store.sparse_min_adu keys are {sorted(mins)}")
    mins.update(given)
    if store["format"] == "sparse" and store["noisy"] and mins["image"] is None:
        raise ValueError("a sparse noisy image needs dataset.store.sparse_min_adu.image (ADU, "
                         "offset included): pixels at or below it are not stored")
    store["sparse_min_adu"] = mins
    ds["store"] = store

    if not isinstance(raw.get("grains") or {}, dict):
        raise ValueError("dataset.grains must be a mapping")
    g = dict(raw.get("grains") or {})
    bad = set(g) - _GRAIN_KEYS
    if bad:
        raise ValueError(f"unknown keys in dataset.grains: {sorted(bad)}")
    names = list(materials)
    mats = g.get("materials", names)
    if isinstance(mats, dict):
        # in name order, so that rewriting the YAML cannot change what is drawn
        names_given = sorted(mats)
        p = np.asarray([mats[m] for m in names_given], float)
        mats = names_given
    else:
        p = None
    if not isinstance(mats, list) or not mats or any(m not in materials for m in mats):
        raise ValueError(f"dataset.grains.materials must list names from materials {names}")
    gs = {"materials": mats, "p": None if p is None else p / p.sum()}
    gs["count"] = compile_dist(g.get("count", 1), "dataset.grains.count")
    for key in ("spread_sigma_deg", "strain_sigma"):
        gs[key] = None if g.get(key) is None else compile_dist(g[key], f"dataset.grains.{key}")
    gs["weight"] = compile_dist(g.get("weight", 1.0), "dataset.grains.weight")
    d = g.get("depth_um")
    if d is not None:
        if not isinstance(d, dict) or set(d) != {"start", "length"}:
            raise ValueError("dataset.grains.depth_um is {start: dist, length: dist}")
        gs["depth_um"] = {k: compile_dist(d[k], f"dataset.grains.depth_um.{k}") for k in d}
    else:
        gs["depth_um"] = None
    gs["max_count"] = _max_count(g.get("count", 1))
    for key, fields in (("extinction", ("block_um", "mosaic_sigma_deg", "path_um", "geometry")),
                        ("tds", ("temperature_K", "scale", "rays", "cutoff"))):
        e = g.get(key)
        if e is None:
            gs[key] = None
            continue
        if not isinstance(e, dict):
            raise ValueError(f"dataset.grains.{key} must be a mapping")
        extra = {"probability", "elastic_GPa"} if key == "tds" else {"probability"}
        bad = set(e) - set(fields) - extra
        if bad:
            raise ValueError(f"unknown keys in dataset.grains.{key}: {sorted(bad)}")
        if key == "tds":
            el = e.get("elastic_GPa")
            if not isinstance(el, dict) or any(m not in el for m in mats):
                raise ValueError("dataset.grains.tds.elastic_GPa maps every listed material "
                                 "to its elastic constants")
            if "temperature_K" not in e:
                raise ValueError("dataset.grains.tds needs temperature_K")
        elif not any(k in e for k in ("block_um", "mosaic_sigma_deg")):
            raise ValueError("dataset.grains.extinction needs block_um and/or mosaic_sigma_deg")
        elif ("mosaic_sigma_deg" in e) != ("path_um" in e):
            raise ValueError("dataset.grains.extinction: mosaic_sigma_deg and path_um go together")
        prob = e.get("probability", 1.0)
        if not isinstance(prob, (int, float)) or isinstance(prob, bool) or not 0 <= prob <= 1:
            raise ValueError(f"dataset.grains.{key}.probability must be in [0, 1]")
        gs[key] = {"probability": float(prob),
                   "fields": {f: compile_dist(e[f], f"dataset.grains.{key}.{f}")
                              for f in fields if f in e and f != "geometry"},
                   "geometry": e.get("geometry", "laue"),
                   "elastic": e.get("elastic_GPa")}
    ds["grains"] = gs

    for key, sub in (("background", "constant_adu"), ("exposure", "peak_counts_adu"),
                     ("noise", "read_noise_adu")):
        blk = raw.get(key)
        if blk is None:
            ds[key] = None
            continue
        if not isinstance(blk, dict) or set(blk) != {sub}:
            raise ValueError(f"dataset.{key} is {{{sub}: dist}}")
        ds[key] = compile_dist(blk[sub], f"dataset.{key}.{sub}")

    v = raw.get("variants")
    if v is not None:
        if not isinstance(v, dict) or set(v) - {"count", "spectrum", "detector"}:
            raise ValueError("dataset.variants is {count, spectrum, detector}")
        if not isinstance(v.get("count"), int) or v["count"] < 1:
            raise ValueError("dataset.variants.count must be an integer >= 1")
        spec = v.get("spectrum", {})
        if not isinstance(spec, dict):
            raise ValueError("dataset.variants.spectrum is a mapping of spectrum keys to distributions")
        det = v.get("detector", {})
        okd = {"distance_mm_sigma", "beam_center_px_sigma", "P_mm_sigma", "R_rad_sigma"}
        if not isinstance(det, dict) or set(det) - okd:
            raise ValueError(f"dataset.variants.detector keys are {sorted(okd)}")
        for k, s in det.items():
            if not isinstance(s, (int, float)) or isinstance(s, bool) or not (math.isfinite(s) and s >= 0):
                raise ValueError(f"dataset.variants.detector.{k} must be a number >= 0")
        ds["variants"] = {"count": v["count"], "detector": dict(det),
                          "spectrum": {k: compile_dist(s, f"dataset.variants.spectrum.{k}")
                                       for k, s in spec.items()}}
    else:
        ds["variants"] = None
    return ds


def _max_count(spec) -> int:
    """Largest grain count a distribution can give (padding of the orientation array)."""
    if isinstance(spec, (int, float)):
        if int(spec) != spec or spec < 0:
            raise ValueError("dataset.grains.count must be a whole number >= 0")
        return int(spec)
    kind = next(k for k in spec if k != "p")
    if kind in ("const",):
        return int(spec["const"])
    if kind == "int":
        return int(spec["int"][1])
    if kind == "choice":
        return int(max(spec["choice"]))
    if kind == "uniform":
        return int(math.ceil(spec["uniform"][1]))
    raise ValueError("dataset.grains.count must be a constant, int, uniform or choice")


def frame_rng(seed: int, index: int) -> np.random.Generator:
    return np.random.default_rng(np.random.SeedSequence([int(seed), int(index), 7919]))


def _random_rotations(rng: np.random.Generator, n: int) -> np.ndarray:
    q = rng.normal(size=(n, 4))
    q /= np.linalg.norm(q, axis=1, keepdims=True)
    w, x, y, z = q.T
    return np.stack([
        1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w),
        2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w),
        2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)], axis=1).reshape(n, 3, 3)


def draw_frame(ds: dict, rng: np.random.Generator, depth_limit_um) -> dict:
    """Everything that varies in one frame.

    ``depth_limit_um`` is the deepest a crystal can reach along the beam (``None``
    for a bulk sample). Returns ``crystals`` (for ``Simulator.run``), the three
    scalar settings (or ``None``) and ``variant`` (an index, drawn here so that
    the draw order is fixed).
    """
    g = ds["grains"]
    variant = (int(rng.integers(ds["variants"]["count"])) if ds["variants"] else 0)
    n = int(g["count"](rng))
    if n < 0:
        raise ValueError("dataset.grains.count drew a negative number")
    rots = _random_rotations(rng, n)
    crystals = []
    for i in range(n):
        mat = g["materials"][int(rng.choice(len(g["materials"]), p=g["p"]))]
        c: dict = {"material": mat, "orientation": {"matrix": rots[i].reshape(9).tolist()},
                   "weight": float(g["weight"](rng))}
        if g["spread_sigma_deg"] is not None:
            c["spread"] = {"sigma_deg": float(g["spread_sigma_deg"](rng))}
        if g["strain_sigma"] is not None:
            c["strain_sigma"] = float(g["strain_sigma"](rng))
        if g["depth_um"] is not None:
            start = max(0.0, float(g["depth_um"]["start"](rng)))
            length = max(1e-3, float(g["depth_um"]["length"](rng)))
            if depth_limit_um is not None:
                start = min(start, 0.98 * depth_limit_um)
                length = min(length, depth_limit_um - start)
            c["depth_um"] = [start, start + length]
        e = g["extinction"]
        if e is not None and rng.random() < e["probability"]:
            ext = {k: float(f(rng)) for k, f in e["fields"].items()}
            ext["geometry"] = e["geometry"]
            c["extinction"] = ext
        t = g["tds"]
        if t is not None and rng.random() < t["probability"]:
            td = {k: (int(f(rng)) if k == "rays" else float(f(rng))) for k, f in t["fields"].items()}
            td["elastic_GPa"] = copy.deepcopy(t["elastic"][mat])
            c["tds"] = td
        crystals.append(c)
    one = lambda key: None if ds[key] is None else float(ds[key](rng))
    return {"crystals": crystals, "variant": variant,
            "background_constant_adu": one("background"),
            "peak_counts_adu": one("exposure"), "read_noise_adu": one("noise")}


def make_variants(raw: dict, ds: dict) -> list[dict]:
    """Raw frame configs for each variant: spectrum and detector-pose draws.

    Variant draws use their own generator, so they are fixed by the dataset seed.
    Without a ``variants`` block there is one variant, the config as given.
    """
    v = ds["variants"]
    if v is None:
        return [raw]
    rng = np.random.default_rng(np.random.SeedSequence([ds["seed"], 424242]))
    out = []
    for _ in range(v["count"]):
        cfg = copy.deepcopy(raw)
        for key in sorted(v["spectrum"]):          # draws do not depend on the YAML order
            cfg["beam"]["spectrum"][key] = float(v["spectrum"][key](rng))
        spec = cfg["beam"]["spectrum"]
        if "e_min_keV" in spec and "e_max_keV" in spec and not spec["e_max_keV"] > spec["e_min_keV"]:
            raise ValueError(f"a drawn spectrum has e_max <= e_min ({spec}); narrow the ranges")
        det, s = cfg["detector"], v["detector"]
        if "P_mm_sigma" in s:
            if det.get("P_m") is None:
                raise ValueError("variants.detector.P_mm_sigma needs the detector pose P_m")
            det["P_m"] = [float(x) + float(rng.normal(0, s["P_mm_sigma"])) * 1e-3 for x in det["P_m"]]
        if "R_rad_sigma" in s:
            if det.get("R_rodrigues_rad") is None:
                raise ValueError("variants.detector.R_rad_sigma needs R_rodrigues_rad")
            det["R_rodrigues_rad"] = [float(x) + float(rng.normal(0, s["R_rad_sigma"]))
                                      for x in det["R_rodrigues_rad"]]
        if "distance_mm_sigma" in s:
            if det.get("distance_mm") is None:
                raise ValueError("variants.detector.distance_mm_sigma needs detector.distance_mm")
            det["distance_mm"] = float(det["distance_mm"]) + float(rng.normal(0, s["distance_mm_sigma"]))
        if "beam_center_px_sigma" in s:
            if det.get("beam_center_px") is None:
                raise ValueError("variants.detector.beam_center_px_sigma needs detector.beam_center_px")
            det["beam_center_px"] = [float(x) + float(rng.normal(0, s["beam_center_px_sigma"]))
                                     for x in det["beam_center_px"]]
        out.append(cfg)
    return out
