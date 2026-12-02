"""Read a ``laue-simulate-batch`` dataset as a PyTorch ``Dataset``.

>>> from laue_torch.simulate.reader import ShardDataset, collate
>>> ds = ShardDataset("data/train", images=("image",), tables=("spots",))
>>> item = ds[0]          # item["image"]: (1, rows, cols) float32 tensor
>>> loader = torch.utils.data.DataLoader(ds, batch_size=8, num_workers=4, collate_fn=collate)

Items are dicts: the requested images as ``(1, rows, cols)`` float32 tensors, the
spot/peak tables as dicts of 1-D tensors (ragged, so :func:`collate` keeps them
as lists), ``orientations`` as ``(n_grains, 3, 3)``, plus ``seed``, ``variant``
and the frame-level settings. Files are opened lazily in each worker process.
Position columns (``x_px``, ``y_px``) are pixel coordinates of the frame's own
variant geometry (``variants.json``).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Optional, Sequence, Union

import h5py
import numpy as np
import torch
from torch.utils.data import Dataset

__all__ = ["ShardDataset", "collate"]

_IMAGES = ("image", "bragg_adu", "tds_adu", "background_adu")


class ShardDataset(Dataset):
    """Frames of a dataset folder (all ``shard_*.h5``), in frame order."""

    def __init__(self, folder: Union[str, Path], images: Sequence[str] = ("image",),
                 tables: Sequence[str] = ("spots",), columns: Optional[Sequence[str]] = None,
                 transform=None):
        self.folder = Path(folder)
        self.files = sorted(self.folder.glob("shard_*.h5"))
        if not self.files:
            raise FileNotFoundError(f"no shard_*.h5 in {self.folder}")
        bad = set(images) - set(_IMAGES)
        if bad or set(tables) - {"spots", "peaks"}:
            raise ValueError(f"images are from {_IMAGES}, tables from spots, peaks")
        self.images, self.tables, self.columns, self.transform = tuple(images), tuple(tables), columns, transform
        self._sizes = []
        for f in self.files:
            with h5py.File(f, "r") as hf:
                if int(hf.attrs.get("first_frame", sum(self._sizes))) != sum(self._sizes):
                    raise ValueError(f"{self.folder}: a shard before {f.name} is missing; rerun "
                                     f"laue-simulate-batch to complete the dataset")
                self._sizes.append(int(hf["frames/seed"].shape[0]))
                self.materials = json.loads(hf.attrs["materials"])
                have = set(hf["images"] if "images" in hf else []) | set(
                    hf["images_sparse"] if "images_sparse" in hf else [])
        missing = set(self.images) - have
        if missing:
            raise ValueError(f"this dataset did not store {sorted(missing)} (stored: {sorted(have)})")
        meta = self.folder / "dataset_config.json"
        if meta.exists():
            record = json.loads(meta.read_text())
            for f in self.files:
                with h5py.File(f, "r") as hf:
                    if hf.attrs.get("config_hash") != record["hash"]:
                        raise ValueError(f"{self.folder}: {f.name} was made from a different "
                                         f"config than dataset_config.json; rerun "
                                         f"laue-simulate-batch to replace it")
            want = int(record["dataset"]["frames"])
            if sum(self._sizes) < want:
                raise ValueError(f"{self.folder}: only {sum(self._sizes)} of {want} frames are "
                                 f"present; a shard is missing (rerun laue-simulate-batch)")
        self._starts = np.concatenate([[0], np.cumsum(self._sizes)])
        self._open: dict = {}

    def __len__(self) -> int:
        return int(self._starts[-1])

    def _file(self, k: int) -> h5py.File:
        if k not in self._open:
            self._open[k] = h5py.File(self.files[k], "r")
        return self._open[k]

    def __getitem__(self, idx: int) -> dict:
        if not -len(self) <= idx < len(self):
            raise IndexError(idx)
        idx %= len(self)
        k = int(np.searchsorted(self._starts, idx, side="right") - 1)
        j = idx - int(self._starts[k])
        hf = self._file(k)
        out: dict = {}
        for name in self.images:
            if "images" in hf and name in hf["images"]:
                img = hf[f"images/{name}"][j].astype(np.float32)
            else:                                    # sparse: pixels not stored read as 0
                g = hf[f"images_sparse/{name}"]
                a, b = (int(v) for v in g["offsets"][j:j + 2])
                img = np.zeros(tuple(g.attrs["shape"]), np.float32)
                img.reshape(-1)[g["index"][a:b]] = g["value"][a:b]
            out[name] = torch.from_numpy(img)[None]
        for name in self.tables:
            g = hf[name]
            a, b = (int(v) for v in g["offsets"][j:j + 2])
            cols = self.columns or [c for c in g if c != "offsets"]
            out[name] = {c: torch.from_numpy(np.asarray(g[c][a:b])) for c in cols
                         if g[c].dtype.kind != "O" and g[c].dtype.kind != "S"}
        fg = hf["frames"]
        n_g = int(fg["n_grains"][j])
        out["orientations"] = torch.from_numpy(hf["orientations"][j, :n_g])
        for c in ("seed", "variant", "peak_counts_adu", "background_constant_adu", "read_noise_adu"):
            out[c] = fg[c][j].item()
        out["frame_index"] = idx
        return self.transform(out) if self.transform else out

    def __getstate__(self):                     # open HDF5 handles cannot be pickled
        state = dict(self.__dict__)
        state["_open"] = {}
        return state

    def __del__(self):
        for f in getattr(self, "_open", {}).values():
            try:
                f.close()
            except Exception:
                pass


def collate(batch: list) -> dict:
    """Stack images; keep tables, orientations and scalars as lists."""
    out: dict = {}
    for key in batch[0]:
        vals = [b[key] for b in batch]
        out[key] = torch.stack(vals) if (isinstance(vals[0], torch.Tensor) and
                                         len({v.shape for v in vals}) == 1 and key in _IMAGES) else vals
    return out
