"""Output side of ``laue-simulate-batch``: crop, bin, make sparse, write shards.

:func:`prepare_images` works on tensors where they are (on a GPU only what will
be written crosses to the host); :class:`ShardWriter` writes in a background
thread so rendering does not wait for the disk.

Dense channels are ``images/<name>`` ``(n, rows, cols)``. Sparse channels are
``images_sparse/<name>`` with ``index`` (flat ``row * cols + col``), ``value``,
``offsets`` (frame ``i`` is ``offsets[i]:offsets[i+1]``) and the attribute
``shape``; only pixels above ``sparse_min_adu[name]`` are kept, so a sparse
channel is lossy below that level.
"""

from __future__ import annotations

import json
import os
import queue
import threading
from pathlib import Path
from typing import Optional

import numpy as np
import torch
from torch import Tensor

__all__ = ["prepare_images", "transform_table", "ShardWriter", "CHANNELS"]

CHANNELS = {"noisy": "image", "bragg": "bragg_adu", "tds": "tds_adu", "background": "background_adu"}
_X = ("x_px", "nominal_x_px")
_Y = ("y_px", "nominal_y_px")
_LEN = ("sigma_x_px", "sigma_y_px", "major_px", "minor_px")


def _view(img: Tensor, store: dict) -> Tensor:
    """Crop to ``roi`` ``[x0, y0, width, height]`` and sum ``bin`` x ``bin`` pixels."""
    roi, b = store["roi"], store["bin"]
    if roi is not None:
        x0, y0, w, h = roi
        if x0 + w > img.shape[1] or y0 + h > img.shape[0]:
            raise ValueError(f"dataset.store.roi {roi} reaches outside the {img.shape[1]} x "
                             f"{img.shape[0]} detector")
        img = img[y0:y0 + h, x0:x0 + w]
    if b > 1:
        h, w = (img.shape[0] // b) * b, (img.shape[1] // b) * b
        if h == 0 or w == 0:
            raise ValueError(f"dataset.store.bin {b} is larger than the image")
        img = img[:h, :w].reshape(h // b, b, w // b, b).sum(dim=(1, 3))
    return img


def _dtype_of(name: str, store: dict, image_dtype: str) -> np.dtype:
    if name != "image":
        if store["dtype"] not in ("float16", "float32"):
            raise ValueError("the store's dtype was not resolved")
        return np.dtype(store["dtype"])
    if image_dtype == "float32":
        return np.dtype("float32")
    return np.dtype("uint32") if store["bin"] > 1 else np.dtype(image_dtype)


def _host(t: Tensor, dtype: np.dtype) -> np.ndarray:
    """``t`` on the host as ``dtype``, moving as few bytes as possible."""
    if dtype == np.float16:
        if t.numel() and float(t.abs().max()) > 65504.0:
            raise ValueError("a noise-free image exceeds the float16 range (65504): set "
                             "dataset.store.dtype: float32")
        return t.to(torch.float16).cpu().numpy()
    if dtype == np.float32:
        return t.to(torch.float32).cpu().numpy()
    if dtype == np.uint16:
        # torch has few uint16 kernels: shift into int16 and flip the top bit back
        s = (t.round().clamp(0, 65535) - 32768).to(torch.int16).cpu().numpy()
        return s.view(np.uint16) ^ np.uint16(0x8000)
    return t.round().clamp_min(0).to(torch.int64).cpu().numpy().astype(dtype)


def prepare_images(images: dict, store: dict, image_dtype: str) -> dict:
    """One frame's tensors -> what the writer stores.

    ``images`` maps channel names (``image``, ``bragg_adu``, ...) to ``(rows,
    cols)`` tensors. Returns ``{name: ("dense", array) | ("sparse", index,
    value, shape)}`` for the channels ``store`` asks for.
    """
    out = {}
    for key, name in CHANNELS.items():
        if not store[key]:
            continue
        img = _view(images[name], store)
        dtype = _dtype_of(name, store, image_dtype)
        if store["format"] == "sparse":
            flat = img.reshape(-1)
            index = torch.nonzero(flat > store["sparse_min_adu"][name]).reshape(-1)
            out[name] = ("sparse", index.cpu().numpy().astype(np.uint32), _host(flat[index], dtype),
                         tuple(img.shape))
        else:
            out[name] = ("dense", _host(img, dtype))
    return out


def transform_table(table: dict, store: dict) -> dict:
    """Spot or peak positions and sizes in the coordinates of the stored image."""
    roi, b = store["roi"], store["bin"]
    if roi is None and b == 1:
        return table
    x0, y0 = (0, 0) if roi is None else roi[:2]
    out = dict(table)
    for names, origin in ((_X, x0), (_Y, y0)):
        for c in names:
            if c in out:
                out[c] = (out[c] - origin + 0.5) / b - 0.5
    for c in _LEN:
        if c in out:
            out[c] = out[c] / b
    if "cov_xy_px2" in out:
        out["cov_xy_px2"] = out["cov_xy_px2"] / b ** 2
    return out


def _column(values: list) -> np.ndarray:
    arr = np.concatenate(values) if values else np.zeros(0)
    if arr.dtype.kind in "Ub":
        return arr
    if arr.dtype.kind in "iu":
        return arr.astype(np.int32)
    return arr.astype(np.float32)


class ShardWriter:
    """Write one shard of ``n`` frames; frames may arrive in any order."""

    _SCALARS = {"seed": np.int64, "variant": np.int32, "n_grains": np.int32, "n_spots": np.int32,
                "intensity_scale": np.float64, "saturated_pixels": np.int64, "n_warnings": np.int32,
                "peak_counts_adu": np.float64, "background_constant_adu": np.float64,
                "read_noise_adu": np.float64}

    def __init__(self, path: Path, n: int, store: dict, max_grains: int, attrs: dict, queue_size: int = 64,
                 wanted=None):
        self.path, self.n, self.store, self.attrs = Path(path), n, store, attrs
        self.wanted = wanted                          # asked before the shard appears
        # a name of its own, so two processes can never share an unfinished file
        self.part = self.path.with_name(f"{self.path.name}.{os.getpid()}.part")
        self._q: queue.Queue = queue.Queue(maxsize=queue_size)
        self._error: Optional[BaseException] = None
        self._orient = np.full((n, max(max_grains, 1), 3, 3), np.nan)
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def add(self, j: int, images: dict, scalars: dict, params_json: str, orientations: np.ndarray,
            spots: dict, peaks: dict, warnings: Optional[dict] = None) -> None:
        if self._error is not None:
            raise RuntimeError("the shard writer failed") from self._error
        self._q.put((j, images, scalars, params_json, orientations, spots, peaks, warnings or {}))

    def abort(self) -> None:
        """Give up on this shard: stop the thread and remove the unfinished file."""
        if self._thread.is_alive():
            self._q.put(None)
            self._thread.join()
        self.part.unlink(missing_ok=True)

    def close(self) -> None:
        self._q.put(None)
        self._thread.join()
        if self._error is not None:
            raise RuntimeError("the shard writer failed") from self._error
        if self.wanted is not None and not self.wanted():
            self.part.unlink(missing_ok=True)
            return
        os.replace(self.part, self.path)

    def _run(self) -> None:
        self._ended = False
        try:
            self._write()
        except BaseException as exc:          # reported to the producer
            self._error = exc
            while not self._ended and self._q.get() is not None:  # do not leave the producer blocked
                pass

    def _write(self) -> None:
        import h5py

        n = self.n
        comp = None if self.store["compression"] == "none" else self.store["compression"]
        scalars = {k: np.full(n, np.nan) if t == np.float64 else np.zeros(n, t) for k, t in self._SCALARS.items()}
        params = [""] * n
        tables: dict = {"spots": [None] * n, "peaks": [None] * n}
        sparse: dict = {}
        warnings: dict = {}
        with h5py.File(self.part, "w") as hf:
            dense: dict = {}
            while True:
                item = self._q.get()
                if item is None:
                    self._ended = True
                    break
                j, images, sc, pj, orient, spots, peaks, warn = item
                for name, data in images.items():
                    if data[0] == "dense":
                        arr = data[1]
                        if name not in dense:
                            dense[name] = hf.create_dataset(f"images/{name}", shape=(n,) + arr.shape,
                                                            dtype=arr.dtype, chunks=(1,) + arr.shape,
                                                            compression=comp)
                        dense[name][j] = arr
                    else:
                        sparse.setdefault(name, ([None] * n, data[3]))[0][j] = data[1:3]
                for k, v in sc.items():
                    if v is not None:
                        scalars[k][j] = v
                params[j] = pj
                if len(orient):
                    self._orient[j, :len(orient)] = orient
                tables["spots"][j], tables["peaks"][j] = spots, peaks
                for text, count in warn.items():
                    warnings[text] = warnings.get(text, 0) + count
            fg = hf.create_group("frames")
            for k, v in scalars.items():
                fg.create_dataset(k, data=v)
            fg.create_dataset("params_json", data=params, dtype=h5py.string_dtype("utf-8"))
            hf.create_dataset("orientations", data=self._orient, compression=comp)
            for name, (frames, shape) in sparse.items():
                g = hf.create_group(f"images_sparse/{name}")
                sizes = [0 if f is None else len(f[0]) for f in frames]
                g.create_dataset("offsets", data=np.concatenate([[0], np.cumsum(sizes)]).astype(np.int64))
                for slot, key in ((0, "index"), (1, "value")):
                    g.create_dataset(key, data=np.concatenate([f[slot] for f in frames if f is not None]),
                                     compression=comp)
                g.attrs["shape"] = shape
            for tname, per in tables.items():
                g = hf.create_group(tname)
                counts = [0 if t is None else len(next(iter(t.values()))) for t in per]
                g.create_dataset("offsets", data=np.concatenate([[0], np.cumsum(counts)]).astype(np.int64))
                present = [t for t in per if t is not None]
                for c in (present[0] if present else {}):
                    g.create_dataset(c, data=_column([np.asarray(t[c]) for t in present]), compression=comp)
            hf.attrs["warnings"] = json.dumps(warnings)
            for k, v in self.attrs.items():
                hf.attrs[k] = v
