"""Batch dataset generation: ``laue-simulate-batch``.

Frames are made in shards (``shard_NNNNN.h5``, ``shard_size`` frames each) by one
worker process per device (or several per GPU, or many CPU processes). Frame ``i``
uses simulator seed ``seed + i`` and a parameter generator seeded from ``(seed,
i)``, so the dataset does not depend on how many workers made it (on one kind of
device: CPU and GPU, or different GPU models, draw different noise), a finished
shard is never redone (rerunning the same command resumes), and any frame can be
regenerated alone.

Shard layout (every dataset has the frame axis first)::

    images/image                (n, rows, cols)   recorded frame, detector dtype
    images/bragg_adu, tds_adu, background_adu     noise-free parts (float16/32)
    frames/seed, variant, n_grains, n_spots, intensity_scale, saturated_pixels,
           peak_counts_adu, background_constant_adu, read_noise_adu, params_json
    orientations                (n, max_grains, 3, 3)  crystal -> lab, NaN padded
    spots/<column>, spots/offsets   ragged: frame i is rows offsets[i]:offsets[i+1]
    peaks/<column>, peaks/offsets   the same for the merged-harmonic table
    attrs: materials (json), first_frame, laue_torch_version

``dataset_config.json`` and ``variants.json`` in the output folder hold the config and
the resolved spectrum/geometry of every variant; ``manifest.csv`` lists every
frame. ``laue_torch.simulate.reader.ShardDataset`` reads it all back.
"""

from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import json
import logging
import multiprocessing as mp
import os
import re
import sys
import time
import traceback
from pathlib import Path
from typing import Optional, Sequence, Union

import numpy as np

# not under "laue_torch.simulate", whose per-frame warnings workers silence
logger = logging.getLogger("laue_torch.batch")

__all__ = ["generate_dataset", "iter_batches", "main"]

_NUMBER = re.compile(r"\d+(?:\.\d+)?(?:e[-+]?\d+)?")


def _load(config) -> tuple[dict, Path]:
    from .config import load_yaml

    if isinstance(config, (str, Path)):
        path = Path(config)
        text = path.read_text()
        raw = json.loads(text) if path.suffix.lower() == ".json" else load_yaml(text)
        return raw, path.parent
    return copy.deepcopy(config), Path(config.get("_base_dir", "."))


def _canonical(obj) -> str:
    return json.dumps(obj, sort_keys=True, default=str)


def _shard_path(out: Path, k: int) -> Path:
    return out / f"shard_{k:05d}.h5"


def _shard_ok(path: Path, n: int, stamp: str) -> bool:
    """A finished shard of THIS dataset (right config, right length)."""
    import h5py

    if not path.exists():
        return False
    try:
        with h5py.File(path, "r") as hf:
            return int(hf["frames/seed"].shape[0]) == n and hf.attrs.get("config_hash") == stamp
    except Exception:
        return False


def _parent_alive() -> bool:
    """False in a worker whose parent has gone (it must not write any more)."""
    parent = mp.parent_process()
    return parent is None or parent.is_alive()


def _depth_limit(sim) -> Optional[float]:
    if sim.thickness is None:
        return None
    c_in = 1.0 if sim.normal is None else float(-sim.normal[2])
    return sim.thickness / c_in


def _column(values: list, name: str):
    arr = np.concatenate(values) if values else np.zeros(0)
    if arr.dtype.kind == "U":
        return arr
    if arr.dtype.kind in "iu":
        return arr.astype(np.int32)
    if arr.dtype.kind == "b":
        return arr
    return arr.astype(np.float32)


def _frames_of(k: int, ds: dict) -> range:
    return range(k * ds["shard_size"], min((k + 1) * ds["shard_size"], ds["frames"]))


def _draws(indices, ds: dict, limit) -> list:
    """(frame index, drawn parameters) for each index."""
    from .dataset import draw_frame, frame_rng

    return [(i, draw_frame(ds, frame_rng(ds["seed"], i), limit)) for i in indices]


class _Pool:
    """Simulators (independent mode) or shared renderers, one per variant."""

    def __init__(self, variants: list, device: str, shared: bool, keep: int = 8):
        self.variants, self.device, self.shared, self.keep = variants, device, shared, keep
        self.items: dict = {}

    def __call__(self, v: int):
        if v not in self.items:
            from .engine import Simulator

            sim = Simulator(copy.deepcopy(self.variants[v]), device=self.device)
            if self.shared:
                from .fast import SharedRenderer

                self.items[v] = SharedRenderer(sim)
            else:
                self.items[v] = sim
            while len(self.items) > self.keep:
                self.items.pop(next(iter(self.items)))
        self.items[v] = self.items.pop(v)             # most recently used last
        return self.items[v]

    def depth_limit(self):
        item = self(0)
        return _depth_limit(item.sim if self.shared else item)


def _batch_size(ds: dict, device: str) -> int:
    return ds["batch_frames"] or (16 if str(device).startswith("cuda") else 4)


def _shared_batch(pool: _Pool, ds: dict, drawn: list, tables: bool):
    """Render ``drawn`` (grouped by variant); yields (frame index, draw, images, result)."""
    by_variant: dict = {}
    for i, fr in drawn:
        by_variant.setdefault(fr["variant"], []).append((i, fr))
    for v, group in by_variant.items():
        requests = [dict(seed=ds["seed"] + i, crystals=fr["crystals"],
                         peak_counts_adu=fr["peak_counts_adu"], constant_adu=fr["background_constant_adu"],
                         read_noise_adu=fr["read_noise_adu"]) for i, fr in group]
        out = pool(v).render(requests, tables=tables)
        for n, (i, fr) in enumerate(group):
            yield i, fr, {k: t[n] for k, t in out["images"].items()}, out["frames"][n]


def _independent_frame(pool: _Pool, ds: dict, i: int, fr: dict):
    import torch

    sim = pool(fr["variant"])
    # settings that may change between frames (the rest is frozen)
    if fr["peak_counts_adu"] is not None:
        sim.cfg["exposure"]["peak_counts_adu"] = fr["peak_counts_adu"]
    if fr["background_constant_adu"] is not None:
        sim.cfg["background"]["constant_adu"] = fr["background_constant_adu"]
    if fr["read_noise_adu"] is not None:
        sim.cfg["detector"]["read_noise_adu"] = fr["read_noise_adu"]
    res = sim.run(seed=ds["seed"] + i, crystals=fr["crystals"], noise=True)
    image = res.image if res.image.dtype.kind == "f" else res.image.astype(np.int64)
    images = {"image": torch.from_numpy(image), "bragg_adu": torch.from_numpy(res.bragg_adu),
              "tds_adu": torch.from_numpy(res.tds_adu if res.tds_adu is not None
                                          else np.zeros_like(res.bragg_adu)),
              "background_adu": torch.from_numpy(res.background_adu)}
    info = dict(spots=res.spots, peaks=res.peaks, orientations=res.orientations,
                intensity_scale=res.info["intensity_scale"],
                saturated_pixels=res.info["saturated_pixels"], warnings=res.info["warnings"])
    return images, info


def _write_shard(k: int, out: Path, ds: dict, variants: list, device: str, state: dict,
                 stamp: str, inputs: dict) -> float:
    """Make shard ``k`` (atomically). ``state`` caches simulators per worker."""
    from .. import __version__
    from .writer import ShardWriter, prepare_images, transform_table

    logging.getLogger("laue_torch.simulate").setLevel(logging.ERROR)   # per-frame warnings are
    # counted in the shard (frames/n_warnings, attrs["warnings"]) and summarised at the end
    shared = ds["mode"] == "shared"
    if "pool" not in state:
        state["pool"] = _Pool(variants, device, shared)
    pool = state["pool"]
    frames = _frames_of(k, ds)
    first, n = frames[0], len(frames)
    store = ds["store"]
    materials = sorted(variants[0]["materials"])
    limit = pool.depth_limit()
    image_dtype = pool(0).sim.cfg["detector"]["dtype"] if shared else pool(0).cfg["detector"]["dtype"]
    t0 = time.time()
    writer = ShardWriter(_shard_path(out, k), n, store, ds["grains"]["max_count"],
                         {"materials": json.dumps(materials), "first_frame": first,
                          "laue_torch_version": __version__, "mode": ds["mode"],
                          "store": json.dumps(store), "config_hash": stamp},
                         wanted=_parent_alive)

    try:
        def emit(i, fr, images, info):
            warn_counts: dict = {}
            for w in info.get("warnings", []):
                w = _NUMBER.sub("#", w)                    # frames differ only in the numbers
                warn_counts[w] = warn_counts.get(w, 0) + 1
            tables = {}
            for name in ("spots", "peaks"):
                tab = dict(info[name])
                if "material" in tab:
                    tab["material"] = np.array([materials.index(m) for m in tab["material"]], np.int8)
                tables[name] = transform_table(tab, store)
            scalars = dict(seed=ds["seed"] + i, variant=fr["variant"], n_grains=len(fr["crystals"]),
                           n_spots=len(tables["spots"]["h"]), intensity_scale=info["intensity_scale"],
                           saturated_pixels=info["saturated_pixels"],
                           n_warnings=len(info.get("warnings", [])),
                           peak_counts_adu=fr["peak_counts_adu"],
                           background_constant_adu=fr["background_constant_adu"],
                           read_noise_adu=fr["read_noise_adu"])
            writer.add(i - first, prepare_images(images, store, image_dtype), scalars,
                       json.dumps(fr["crystals"], separators=(",", ":")), info["orientations"],
                       tables["spots"], tables["peaks"], warn_counts)

        if shared:
            size = _batch_size(ds, device)
            for a in range(0, n, size):
                for item in _shared_batch(pool, ds, _draws(frames[a:a + size], ds, limit), True):
                    emit(*item)
        else:
            for i, fr in _draws(frames, ds, limit):
                emit(i, fr, *_independent_frame(pool, ds, i, fr))
        changed = _changed_inputs(inputs)
        if changed:
            raise RuntimeError(f"input files changed during the run: {', '.join(changed)}. This shard "
                               f"was not written; do not edit inputs while a dataset is being made")
        writer.close()
    except BaseException:
        writer.abort()
        raise
    return time.time() - t0


def iter_batches(config, device: str = "cpu", batch_frames: Optional[int] = None, start: int = 0,
                 frames: Optional[int] = None, seed: Optional[int] = None, tables: bool = True):
    """Generate frames on the fly with the shared renderer, writing nothing.

    Yields ``(indices, images, results)``: ``images`` maps ``image``,
    ``bragg_adu``, ``tds_adu``, ``background_adu`` to ``(B, rows, cols)``
    tensors on ``device``; ``results[n]`` has the spot and peak tables,
    orientations and drawn parameters of frame ``indices[n]``. ``frames=None``
    goes on for ever. The frames are those a shared-mode dataset with the same
    config and seed would hold (crop, binning and sparsity of ``store`` are not
    applied here).
    """
    import torch

    ds, variants = _prepare(config, frames if frames is not None else 1, seed, "shared")[:2]
    size = batch_frames or _batch_size(ds, device)
    pool = _Pool(variants, device, True)
    limit = pool.depth_limit()
    i = start
    stop = None if frames is None else start + frames
    while stop is None or i < stop:
        idx = range(i, i + size if stop is None else min(i + size, stop))
        got = {n: (fr, images, res) for n, fr, images, res in
               _shared_batch(pool, ds, _draws(idx, ds, limit), tables)}
        images = {k: torch.stack([got[n][1][k] for n in idx]) for k in got[idx[0]][1]}
        yield list(idx), images, [dict(got[n][2], draw=got[n][0]) for n in idx]
        i = idx[-1] + 1


def _next_shard(todo: list, taken) -> Optional[int]:
    """The next shard of ``todo`` nobody has taken (``taken`` is a shared counter)."""
    with taken.get_lock():
        i = taken.value
        taken.value = i + 1
    return todo[i] if i < len(todo) else None


def _worker(rank: int, device: str, threads: int, out: str, ds_raw: dict, materials: dict,
            variants: list, todo: list, taken, results, stamp: str, inputs: dict) -> None:
    try:
        import torch

        torch.set_num_threads(threads)
        from .dataset import parse_dataset

        ds = parse_dataset(ds_raw, materials)
        _check_against_config(ds, ds_raw, variants[0])      # resolved exactly as the parent did
        state: dict = {}
        while True:
            k = _next_shard(todo, taken)
            if k is None or not _parent_alive():
                break
            try:
                sec = _write_shard(k, Path(out), ds, variants, device, state, stamp, inputs)
                results.put(("done", k, sec))
            except Exception:
                results.put(("error", k, traceback.format_exc()))
                break
    except Exception:
        results.put(("error", -1, traceback.format_exc()))


def _check_against_config(ds: dict, ds_raw: dict, raw: dict) -> None:
    """Settings that only make sense together with the frame config; also fixes
    the type of the noise-free images when the dataset block leaves it open."""
    from .dataset import upper_bound

    exposure = raw.get("exposure") or {}
    if ds["exposure"] is not None and exposure.get("scale") is not None:
        raise ValueError("give only one of exposure.scale (config) and "
                         "dataset.exposure.peak_counts_adu")
    store = ds["store"]
    size = (raw.get("detector") or {}).get("n_pixels")
    if size is not None:
        w, h = int(size[0]), int(size[1])
        if store["roi"] is not None:
            x0, y0, rw, rh = store["roi"]
            if x0 + rw > w or y0 + rh > h:
                raise ValueError(f"dataset.store.roi {store['roi']} reaches outside the "
                                 f"{w} x {h} detector")
            w, h = rw, rh
        if store["bin"] > min(w, h):
            raise ValueError(f"dataset.store.bin {store['bin']} is larger than the image")
    if store["dtype"] is None:
        # float16 only where the spots cannot exceed its range
        drawn = (ds_raw.get("exposure") or {}).get("peak_counts_adu")
        peak = upper_bound(drawn) if drawn is not None else exposure.get("peak_counts_adu") or 20000.0
        safe = (exposure.get("scale") is None and store["bin"] == 1 and peak is not None
                and peak <= 60000.0)
        store["dtype"] = "float16" if safe else "float32"


def _check_devices(devices) -> None:
    if not devices:
        raise ValueError("give at least one device")
    if len({d.split(":")[0] for d in devices}) > 1:
        raise ValueError("use devices of one kind (all cpu or all cuda): noise realisations "
                         "differ between CPU and GPU, so a mixed run would not be "
                         "reproducible")
    for d in devices:
        if d.startswith("cuda"):
            import torch

            index = int(d.split(":")[1]) if ":" in d else 0
            if not torch.cuda.is_available() or index >= torch.cuda.device_count():
                raise ValueError(f"device {d!r} is not available on this machine")
        elif d != "cpu":
            raise ValueError(f"device {d!r} is not 'cpu' or 'cuda[:n]'")
    if len(devices) > 1 and all(d.startswith("cuda") for d in devices):
        import torch

        if torch.cuda.is_available():
            models = sorted({torch.cuda.get_device_name(d) for d in devices})
            if len(models) > 1:
                logger.warning("different GPU models (%s): shot noise depends on the model, so "
                               "a frame is only reproducible on the same one", ", ".join(models))


def _dry_run(ds: dict, variants: list, frames: int = 32) -> None:
    """Build every variant and check the settings of the first frames on the CPU,
    so that a wrong config stops before an output folder is touched."""
    from .config import resolve_config, resolve_crystal
    from .dataset import draw_frame, frame_rng
    from .engine import Simulator

    sims = [Simulator(copy.deepcopy(v)) for v in variants]
    for sim in sims:
        for name in ds["grains"]["materials"]:
            sim.phase(name)
    limit = _depth_limit(sims[0])
    for i in range(min(ds["frames"], frames)):
        fr = draw_frame(ds, frame_rng(ds["seed"], i), limit)
        sim = sims[fr["variant"]]
        cfg = copy.deepcopy({k: v for k, v in sim.cfg.items() if k != "_base_dir"})
        cfg["crystals"] = []
        for key, block, name in (("peak_counts_adu", "exposure", "peak_counts_adu"),
                                 ("background_constant_adu", "background", "constant_adu"),
                                 ("read_noise_adu", "detector", "read_noise_adu")):
            if fr[key] is not None:
                cfg[block][name] = fr[key]
        resolve_config(cfg, base_dir=sim.base)
        for n, c in enumerate(fr["crystals"]):
            resolve_crystal(c, sim.cfg["materials"], n)


def _recorded_hash(meta: Path) -> Optional[str]:
    """The config hash in ``dataset_config.json``, or ``None`` if it cannot be read."""
    try:
        return str(json.loads(meta.read_text())["hash"])
    except (OSError, ValueError, KeyError, TypeError, RecursionError):
        return None


def _sha256(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _changed_inputs(inputs: dict) -> list:
    """The files of ``inputs`` (path -> SHA-256) that no longer have that content."""
    return [path for path, digest in inputs.items()
            if not Path(path).is_file() or _sha256(path) != digest]


def _inputs_as_named(raw: dict) -> dict:
    """Like :func:`_file_digests`, but keyed by the paths as the config names them
    (a symlink stays a symlink), which is what the renderer opens. Pointing such
    a link somewhere else during a run is then noticed."""
    base = Path(raw.get("_base_dir", "."))
    out = {}

    def walk(node):
        if isinstance(node, dict):
            for key, v in node.items():
                if key in ("file", "cif", "orientation_list") and isinstance(v, str) and (base / v).is_file():
                    out[str(base / v)] = _sha256(base / v)
                else:
                    walk(v)
        elif isinstance(node, (list, tuple)):
            for v in node:
                walk(v)

    walk({k: v for k, v in raw.items() if k != "_base_dir"})
    return out


def _file_digests(raw: dict) -> dict:
    """SHA-256 of every file the frame config names (CIF, spectrum table, PSF
    and background images), so that editing one is a different dataset."""
    from .config import _absolute_files

    named = copy.deepcopy({k: v for k, v in raw.items() if k != "_base_dir"})
    _absolute_files(named, Path(raw.get("_base_dir", ".")))
    out = {}

    def walk(node):
        if isinstance(node, dict):
            for key, v in node.items():
                if key in ("file", "cif", "orientation_list") and isinstance(v, str) and Path(v).is_file():
                    out[v] = hashlib.sha256(Path(v).read_bytes()).hexdigest()
                else:
                    walk(v)
        elif isinstance(node, list):
            for v in node:
                walk(v)

    walk(named)
    return out


def _prepare(config, frames=None, seed=None, mode=None, batch_frames=None) -> tuple:
    """(parsed dataset, variant configs, raw frame config, raw dataset block)."""
    from .dataset import make_variants, parse_dataset

    raw, base = _load(config)
    if "dataset" not in raw:
        raise ValueError("the config needs a `dataset:` block (see docs/laue-simulate.md)")
    ds_raw = copy.deepcopy(raw.pop("dataset"))
    for key, val in (("frames", frames), ("seed", seed), ("mode", mode), ("batch_frames", batch_frames)):
        if val is not None:
            ds_raw[key] = val if key == "mode" else int(val)
    if raw.get("crystals"):
        logger.warning("the config's own crystals are ignored: every frame draws its own")
    raw["crystals"] = []
    from .config import expand_params_file

    # expanded now: the dataset's identity and variants.json must hold what a
    # params file says, not only its name. Its digest is taken first, so that an
    # edit during the run is noticed like one of any other input.
    named = raw.get("params_file")
    params_input = {}
    if named is not None and (Path(base) / named).is_file():
        params_input[str(Path(base) / named)] = _sha256(Path(base) / named)
    expand_params_file(raw, base)
    raw["_base_dir"] = str(base)
    if "materials" not in raw:
        raise ValueError("the config needs materials")
    ds = parse_dataset(ds_raw, raw["materials"])
    _check_against_config(ds, ds_raw, raw)
    ds["params_input"] = params_input
    return ds, make_variants(raw, ds), raw, ds_raw


def generate_dataset(config: Union[str, Path, dict], out_dir: Union[str, Path],
                     devices: Sequence[str] = ("cpu",),
                     workers_per_device: Optional[int] = None, threads: int = 1,
                     frames: Optional[int] = None, seed: Optional[int] = None,
                     overwrite: bool = False, progress: bool = True,
                     mode: Optional[str] = None, batch_frames: Optional[int] = None) -> dict:
    """Generate the dataset described by ``config`` (see the module docstring).

    ``devices`` are torch device strings; each gets ``workers_per_device``
    processes (default 1 for CUDA and in shared mode, ``min(cpu_count, 8)`` for
    CPU in independent mode), each with ``threads`` torch threads. ``mode``
    overrides ``dataset.mode``: ``"shared"`` renders ``batch_frames`` frames at a
    time from one precomputed setup (much faster on a GPU), ``"independent"``
    simulates every frame on its own with :class:`Simulator`. Returns a summary
    dict.
    """
    import torch

    simulate_log = logging.getLogger("laue_torch.simulate")
    level, n_threads = simulate_log.level, torch.get_num_threads()
    try:
        return _generate(config, out_dir, devices, workers_per_device, threads, frames, seed,
                         overwrite, progress, mode, batch_frames)
    finally:                      # in-process runs must not leave the caller changed
        simulate_log.setLevel(level)
        torch.set_num_threads(n_threads)


def _generate(config, out_dir, devices, workers_per_device, threads, frames, seed, overwrite,
              progress, mode, batch_frames) -> dict:
    from .. import __version__

    ds, variants, raw, ds_raw = _prepare(config, frames, seed, mode, batch_frames)
    _check_devices(devices)                       # all of this before any file is touched
    _dry_run(ds, variants)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    # what decides the content: the settings, the CONTENTS of the files they
    # name and the package version; not how the config file was named, and not
    # the batch size (frames do not depend on it, so a smaller one may resume)
    same = dict(raw, _base_dir=str(Path(raw["_base_dir"]).resolve()))
    content = {k: v for k, v in ds_raw.items() if k != "batch_frames"}
    import midas_hkls

    inputs = _file_digests(raw)
    stamp = hashlib.sha256(_canonical({"c": same, "d": content, "v": __version__,
                                       "midas_hkls": midas_hkls.__version__,
                                       # (the first material is the default fluorescer)
                                       "order": list(raw["materials"]),
                                       "files": inputs}).encode()).hexdigest()[:16]
    # during the run, also watch the names themselves (links) and the params file,
    # whose content is already part of the identity
    inputs = {**inputs, **_inputs_as_named(raw), **ds["params_input"]}
    meta = out / "dataset_config.json"
    if (meta.exists() and _recorded_hash(meta) != stamp
            and any(out.glob("shard_*.h5"))):          # with no shards nothing is at stake
        if not overwrite:
            what = ("an unreadable dataset_config.json" if _recorded_hash(meta) is None
                    else "a dataset made from a different config")
            raise ValueError(f"{out} holds {what}; use a new folder or --overwrite (which "
                             f"removes its shards)")
        for p in list(out.glob("shard_*.h5")) + list(out.glob("shard_*.part")) + list(
                out.glob("manifest.csv")):
            p.unlink()
    tmp = meta.with_name(f"{meta.name}.{os.getpid()}.part")     # never leave a half-written record
    tmp.write_text(json.dumps({"hash": stamp, "config": raw, "dataset": ds_raw}, indent=1, default=str))
    os.replace(tmp, meta)
    (out / "variants.json").write_text(json.dumps(variants, indent=1, default=str))

    n_shards = -(-ds["frames"] // ds["shard_size"])
    todo = [k for k in range(n_shards)
            if not _shard_ok(_shard_path(out, k), len(_frames_of(k, ds)), stamp)]
    for p in out.glob("shard_*.part"):
        p.unlink(missing_ok=True)
    plan = []
    for dev in devices:
        per = workers_per_device or (1 if dev != "cpu" or ds["mode"] == "shared"
                                     else min(os.cpu_count() or 1, 8))
        plan += [dev] * per
    plan = plan[:max(1, len(todo))] if todo else plan[:1]
    if progress:
        logger.info("%d frames in %d shards (%d to do), workers: %s", ds["frames"], n_shards,
                    len(todo), ", ".join(plan))
    t0 = time.time()
    done_frames = 0
    if todo:
        if len(plan) == 1:
            import torch

            torch.set_num_threads(threads)
            state: dict = {}
            for k in todo:
                _write_shard(k, out, ds, variants, plan[0], state, stamp, inputs)
                done_frames += min((k + 1) * ds["shard_size"], ds["frames"]) - k * ds["shard_size"]
                if progress:
                    logger.info("shard %d done (%d/%d frames, %.1f frames/s)", k, done_frames,
                                ds["frames"], done_frames / (time.time() - t0))
        else:
            ctx = mp.get_context("spawn")
            # a counter, not a queue of shard numbers: a queue is bounded (32767
            # on macOS) and unread entries kept a failed run from exiting
            taken, results = ctx.Value("q", 0), ctx.Queue()
            procs = [ctx.Process(target=_worker, args=(r, dev, threads, str(out), ds_raw,
                                                        raw["materials"], variants, todo, taken,
                                                        results, stamp, inputs))
                     for r, dev in enumerate(plan)]
            for p in procs:
                p.start()
            finished = 0
            try:
                while finished < len(todo):
                    try:
                        kind, k, info = results.get(timeout=5)
                    except Exception:
                        if not any(p.is_alive() for p in procs):
                            raise RuntimeError("all workers stopped before the dataset was finished")
                        continue
                    if kind == "error":
                        raise RuntimeError(f"worker failed on shard {k}:\n{info}")
                    finished += 1
                    done_frames += min((k + 1) * ds["shard_size"], ds["frames"]) - k * ds["shard_size"]
                    if progress:
                        logger.info("shard %d done in %.1f s (%d/%d frames, %.1f frames/s)", k, info,
                                    done_frames, ds["frames"], done_frames / (time.time() - t0))
            finally:
                for p in procs:
                    if p.is_alive():
                        p.terminate()
                    p.join()
    wrong = [k for k in range(n_shards)
             if not _shard_ok(_shard_path(out, k), len(_frames_of(k, ds)), stamp)]
    if wrong:
        raise RuntimeError(f"shards {wrong[:5]} are missing or were written by another run (is "
                           f"an earlier one still alive?); run the command again")
    changed = _changed_inputs(inputs)
    if changed:
        raise RuntimeError(f"input files changed during the run: {', '.join(changed)}; run again "
                           f"with the files left alone (--overwrite remakes the shards)")
    _write_manifest(out, n_shards)
    for text, n in sorted(_warning_summary(out, n_shards).items(), key=lambda kv: -kv[1])[:8]:
        logger.warning("%d frames: %s", n, text[:300])
    elapsed = time.time() - t0
    return {"out": str(out), "frames": ds["frames"], "shards": n_shards, "new_frames": done_frames,
            "seconds": elapsed, "frames_per_second": done_frames / elapsed if done_frames else 0.0,
            "workers": plan}


def _warning_summary(out: Path, n_shards: int) -> dict:
    import h5py

    total: dict = {}
    for k in range(n_shards):
        with h5py.File(_shard_path(out, k), "r") as hf:
            for text, n in json.loads(hf.attrs.get("warnings", "{}")).items():
                total[text] = total.get(text, 0) + n
    return total


def _write_manifest(out: Path, n_shards: int) -> None:
    import h5py

    rows = []
    for k in range(n_shards):
        with h5py.File(_shard_path(out, k), "r") as hf:
            fg = hf["frames"]
            data = {c: fg[c][()] for c in fg if c != "params_json"}
            for j in range(len(data["seed"])):
                rows.append([k, j] + [data[c][j] for c in data])
            names = list(data)
    with open(out / "manifest.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["shard", "index"] + names)
        w.writerows(rows)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        description="Generate a labelled dataset of simulated Laue frames in HDF5 shards.",
        epilog="Example: laue-simulate-batch batch.yaml -o data/train --devices cuda:0,cuda:1")
    ap.add_argument("config", help="simulator config with a `dataset:` block")
    ap.add_argument("-o", "--output", required=True, help="output folder")
    ap.add_argument("--devices", default="cpu",
                    help="comma list of torch devices, e.g. cpu or cuda:0,cuda:1 (default cpu)")
    ap.add_argument("--workers-per-device", type=int, default=None,
                    help="processes per device (default 1 per GPU, min(cpus, 8) for cpu)")
    ap.add_argument("--threads", type=int, default=1, help="torch threads per worker (default 1)")
    ap.add_argument("--frames", type=int, help="override dataset.frames")
    ap.add_argument("--seed", type=int, help="override dataset.seed (use distinct seed ranges "
                                             "for training, validation and test sets)")
    ap.add_argument("--mode", choices=("shared", "independent"),
                    help="override dataset.mode (shared: batched renderer; independent: one "
                         "Simulator run per frame)")
    ap.add_argument("--batch-frames", type=int, help="frames rendered together in shared mode")
    ap.add_argument("--overwrite", action="store_true",
                    help="remove existing shards of a dataset made from a different config")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    info = generate_dataset(args.config, args.output,
                            devices=[d.strip() for d in args.devices.split(",") if d.strip()],
                            workers_per_device=args.workers_per_device, threads=args.threads,
                            frames=args.frames, seed=args.seed, overwrite=args.overwrite,
                            mode=args.mode, batch_frames=args.batch_frames)
    logger.info("done: %d frames (%d new) in %.1f s, %.2f frames/s -> %s", info["frames"],
                info["new_frames"], info["seconds"], info["frames_per_second"], info["out"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
