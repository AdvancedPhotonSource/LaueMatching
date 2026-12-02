"""Write a :class:`~laue_torch.simulate.SimulationResult` to disk.

The recorded frame goes to ``/entry1/data/data`` as ``image[row, col]`` (the
layout of a real frame and of the LaueMatching indexer), marked by
``/entry1/axis_order = b"YX"``.
"""

from __future__ import annotations

import csv
import json
import os
from pathlib import Path

import h5py
import numpy as np

from .config import dump_config

__all__ = ["save_result"]


def _write_table(group: h5py.Group, table: dict) -> None:
    for name, col in table.items():
        col = np.asarray(col)
        if col.dtype.kind == "U":
            group.create_dataset(name, data=[str(v) for v in col],
                                 dtype=h5py.string_dtype("utf-8"))
        else:
            group.create_dataset(name, data=col)


def _write_csv(path: Path, table: dict) -> None:
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(list(table))
        cols = [np.asarray(v).tolist() for v in table.values()]
        w.writerows(zip(*cols))


def save_result(result, path) -> Path:
    from .. import __version__

    path = Path(path)
    if path.suffix.lower() not in (".h5", ".hdf5"):
        raise ValueError(f"output must be an .h5 or .hdf5 file, got {path.name}")
    path.parent.mkdir(parents=True, exist_ok=True)
    out = result.config["output"]
    # everything that can fail is prepared first; the file appears only whole
    config_text = dump_config(result.config)
    info_text = json.dumps(dict(result.info, laue_torch_version=__version__))
    part = path.with_name(path.name + ".part")
    with h5py.File(part, "w") as hf:
        hf.create_dataset("/entry1/data/data", data=result.image)
        hf.create_dataset("/entry1/axis_order", data=np.bytes_("YX"))
        truth = hf.create_group("/entry1/truth")
        truth.create_dataset("orientation_matrices", data=result.orientations)
        truth.create_dataset("mask", data=result.mask)
        if out["truth_images"]:
            for name in ("expected_adu", "bragg_adu", "background_adu"):
                truth.create_dataset(name, data=getattr(result, name),
                                     compression="lzf")
        if out["truth_images"] and getattr(result, "tds_adu", None) is not None:
            truth.create_dataset("tds_adu", data=result.tds_adu, compression="lzf")
        if result.per_crystal_bragg_adu is not None and len(result.per_crystal_bragg_adu):
            truth.create_dataset("per_crystal_bragg_adu",
                                 data=result.per_crystal_bragg_adu, compression="lzf")
        _write_table(truth.create_group("spots"), result.spots)
        _write_table(truth.create_group("peaks"), result.peaks)
        hf.create_dataset("/entry1/config", data=config_text)
        hf.create_dataset("/entry1/info", data=info_text)
    os.replace(part, path)
    if out["spots_csv"]:
        _write_csv(path.with_name(path.stem + "_spots.csv"), result.spots)
        _write_csv(path.with_name(path.stem + "_peaks.csv"), result.peaks)
    if out["tiff"]:
        from PIL import Image

        Image.fromarray(result.image).save(path.with_suffix(".tif"))
    return path
