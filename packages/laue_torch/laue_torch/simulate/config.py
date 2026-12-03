"""Simulation configuration: loading, strict validation and defaults.

A config is a plain nested dict (YAML or JSON). Unknown keys are errors, so a
misspelt option cannot be silently ignored.
"""

from __future__ import annotations

import copy
import json
import math
import re
from pathlib import Path
from typing import Any

__all__ = ["load_config", "resolve_config", "from_laue_params", "dump_config",
           "plain", "load_yaml"]

DEFAULT_PEAK_ADU = 20000.0

_TOP = {"detector", "beam", "sample", "materials", "crystals", "attenuation",
        "background", "exposure", "noise", "sampling", "output"}

_DEFAULTS: dict[str, dict[str, Any]] = {
    "detector": {
        "n_pixels": None, "pixel_size_um": None,
        "P_m": None, "R_rodrigues_rad": None,
        "distance_mm": None, "beam_center_px": None,
        "sensor": None, "response": "photon", "reference_energy_keV": 10.0,
        "parallax": False, "psf": {"type": "gaussian", "sigma_px": 1.0},
        "gain_adu_per_photon": 1.0, "offset_adu": 0.0, "read_noise_adu": 0.0,
        "flatfield_sigma": 0.0, "saturation_adu": 65535, "dtype": "uint16",
        "hot_pixel_fraction": 0.0, "dead_pixel_fraction": 0.0,
        "zingers_per_frame": 0.0, "gaps": [], "mask_circles": [],
        "mask_value_adu": 0.0, "fixed_pattern_seed": 12345,
    },
    "beam": {
        "spectrum": None, "polarization_horizontal_fraction": 0.99,
        "size_um": [0.0, 0.0], "profile": "gaussian",
        "divergence_mrad": [0.0, 0.0],
    },
    "sample": {"surface_normal": None, "thickness_um": None},
    "attenuation": {"air_path": False, "windows": []},
    "background": {
        "constant_adu": 0.0, "fluorescence": None, "scatter_adu": 0.0,
        "image": None, "smooth_random": None,
    },
    "exposure": {"peak_counts_adu": None, "scale": None},
    "noise": {"poisson": True},
    "sampling": {
        "n_samples": "auto", "min_samples": 1024, "max_samples": 500000,
        "samples_per_resolution_element": 500, "oversample": 3, "seed": 0,
        "chunk_rays": 500_000,
    },
    "output": {"truth_images": True, "per_crystal_images": False,
               "min_spot_counts_adu": 1.0, "tiff": False, "spots_csv": True},
}

_MATERIAL_KEYS = {"space_group", "setting", "lattice_nm", "atoms", "cif",
                  "density_g_cm3", "anomalous"}

_CRYSTAL_DEFAULTS: dict[str, Any] = {
    "material": None, "orientation": None, "spread": None, "bend": None,
    "orientation_list": None, "strain": None, "strain_sigma": None,
    "weight": 1.0, "depth_um": None, "position_um": [0.0, 0.0, 0.0],
    "extinction": None, "tds": None,
}


def plain(value):
    """A copy of ``value`` built only from plain Python types.

    NumPy scalars and arrays are accepted anywhere in a config; they are turned
    into numbers and lists so the config can always be saved.
    """
    if isinstance(value, dict):
        return {plain(k): plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [plain(v) for v in value]
    if isinstance(value, Path):
        return str(value)
    if hasattr(value, "tolist"):           # numpy / torch scalar or array
        return plain(value.tolist())
    return copy.copy(value)


def expand_params_file(raw: dict, base_dir) -> None:
    """Replace a ``params_file`` entry by the blocks it stands for (in place);
    what the config says itself wins."""
    params_file = raw.pop("params_file", None)
    if params_file is None:
        return
    from_file = from_laue_params(Path(base_dir) / params_file)
    for key, block in from_file.items():
        if key == "materials":
            raw.setdefault("materials", {})
            for name, mat in block.items():
                raw["materials"].setdefault(name, mat)
        elif key == "beam":
            raw.setdefault("beam", {}).setdefault("spectrum", block["spectrum"])
        else:
            merged = dict(block)
            merged.update(raw.get(key, {}))
            raw[key] = merged


def load_config(path: str | Path) -> dict:
    """Read a YAML or JSON config and return it with defaults filled in.

    Relative file names inside the config are resolved against its folder.
    """
    path = Path(path)
    text = path.read_text()
    if path.suffix.lower() == ".json":
        raw = json.loads(text)
    else:
        raw = load_yaml(text)
    return resolve_config(raw, base_dir=path.parent)


def load_yaml(text: str):
    """``yaml.safe_load`` that also reads ``1.0e5`` as a number (YAML 1.1
    wants a signed exponent and would return the string)."""
    import yaml

    class Loader(yaml.SafeLoader):
        pass

    def mapping(loader, node):
        keys = [loader.construct_object(k, deep=True) for k, _ in node.value
                if k.tag != "tag:yaml.org,2002:merge"]
        twice = sorted({str(k) for k in keys if keys.count(k) > 1})
        if twice:
            raise ValueError(f"config repeats the key(s) {twice} (line "
                             f"{node.start_mark.line + 1}); the later one would "
                             f"silently replace the earlier")
        return yaml.SafeLoader.construct_mapping(loader, node, deep=True)

    Loader.add_constructor("tag:yaml.org,2002:map", mapping)

    Loader.add_implicit_resolver(
        "tag:yaml.org,2002:float",
        re.compile(r"^[-+]?(\d+(\.\d*)?|\.\d+)[eE][-+]?\d+$"),
        list("-+0123456789."))
    return yaml.load(text, Loader=Loader)


def resolve_config(raw: dict, base_dir: str | Path = ".") -> dict:
    """Validate ``raw`` and fill defaults. Idempotent."""
    if not isinstance(raw, dict):
        raise ValueError("config must be a mapping")
    raw = plain(raw)
    stored = raw.pop("_base_dir", None)
    expand_params_file(raw, base_dir)
    unknown = set(raw) - _TOP
    if unknown:
        raise ValueError(f"unknown top-level config keys: {sorted(unknown)}")

    _check_finite(raw, "config")
    out: dict[str, Any] = {}
    for section, defaults in _DEFAULTS.items():
        given = raw.get(section) or {}
        bad = set(given) - set(defaults)
        if bad:
            raise ValueError(f"unknown keys in '{section}': {sorted(bad)}")
        merged = copy.deepcopy(defaults)
        merged.update(given)
        out[section] = merged

    mats = raw.get("materials")
    if not mats:
        raise ValueError("config needs a 'materials' block")
    for name, block in mats.items():          # unused materials are checked too
        bad = set(block or {}) - _MATERIAL_KEYS
        if bad or not block:
            raise ValueError(f"unknown keys in materials.{name}: {sorted(bad)}")
    out["materials"] = mats
    crystals = raw.get("crystals")
    if crystals is None:
        raise ValueError("config needs a 'crystals' list ([] for background only)")
    out["crystals"] = [resolve_crystal(c, mats, i) for i, c in enumerate(crystals)]

    det = out["detector"]
    for key in ("n_pixels", "pixel_size_um"):
        if det[key] is None:
            raise ValueError(f"detector.{key} is required")
    pose = det["P_m"] is not None
    simple = det["distance_mm"] is not None
    if pose == simple:
        raise ValueError("give exactly one detector pose: P_m (with optional "
                         "R_rodrigues_rad), or distance_mm with beam_center_px")
    if simple and det["beam_center_px"] is None:
        raise ValueError("detector.distance_mm needs detector.beam_center_px")
    if pose and det["beam_center_px"] is not None:
        raise ValueError("detector.beam_center_px goes with distance_mm; with P_m it "
                         "would be ignored")
    if simple and det["R_rodrigues_rad"] is not None:
        raise ValueError("distance_mm/beam_center_px describes an untilted detector; "
                         "use P_m and R_rodrigues_rad for a tilted one")
    if det["dtype"] == "uint32" and out["output"]["tiff"]:
        raise ValueError("output.tiff cannot hold uint32 frames; use uint16 or float32")
    for circle in det["mask_circles"]:
        if len(circle) != 3 or circle[2] <= 0:
            raise ValueError("each mask circle is [column, row, radius > 0]")
    if det["response"] not in ("photon", "energy"):
        raise ValueError("detector.response must be 'photon' or 'energy'")
    if det["dtype"] not in ("uint16", "uint32", "float32"):
        raise ValueError("detector.dtype must be uint16, uint32 or float32")
    if det["gain_adu_per_photon"] <= 0:
        raise ValueError("detector.gain_adu_per_photon must be > 0")
    if det["parallax"] and det["sensor"] is None:
        raise ValueError("detector.parallax needs detector.sensor")
    if det["saturation_adu"] <= 0:
        raise ValueError("detector.saturation_adu must be > 0")
    top = {"uint16": 65535, "uint32": 2 ** 32 - 1}.get(det["dtype"])
    if det["mask_value_adu"] < 0 or (top is not None and det["mask_value_adu"] > top):
        raise ValueError(f"detector.mask_value_adu {det['mask_value_adu']} does not fit "
                         f"in a {det['dtype']} frame")
    if out["beam"]["spectrum"] is None:
        raise ValueError("beam.spectrum is required")
    if out["beam"]["profile"] not in ("gaussian", "tophat"):
        raise ValueError("beam.profile must be 'gaussian' or 'tophat'")
    if not 0.0 <= out["beam"]["polarization_horizontal_fraction"] <= 1.0:
        raise ValueError("beam.polarization_horizontal_fraction must be in [0, 1]")
    exp = out["exposure"]
    if exp["peak_counts_adu"] is not None and exp["scale"] is not None:
        raise ValueError("give only one of exposure.peak_counts_adu / exposure.scale")
    if exp["peak_counts_adu"] is not None and not exp["peak_counts_adu"] > 0:
        raise ValueError("exposure.peak_counts_adu must be > 0")
    if exp["scale"] is not None and not exp["scale"] >= 0:
        raise ValueError("exposure.scale must be >= 0")
    thickness = out["sample"]["thickness_um"]
    if thickness is not None and not thickness > 0:
        raise ValueError("sample.thickness_um must be > 0")
    bg = out["background"]
    fluo = bg["fluorescence"] or {}
    for name, value in (("constant_adu", bg["constant_adu"]),
                        ("scatter_adu", bg["scatter_adu"]),
                        ("fluorescence.level_adu", fluo.get("level_adu", 0.0))):
        if not value >= 0:
            raise ValueError(f"background.{name} must be >= 0")
    if int(out["sampling"]["oversample"]) < 1:
        raise ValueError("sampling.oversample must be >= 1")
    _check_values(out)
    out["_base_dir"] = str(stored if stored is not None else Path(base_dir).resolve())
    return out


def resolve_crystal(c: dict, materials: dict, index: int = 0) -> dict:
    """Validate one entry of ``crystals`` and fill its defaults."""
    bad = set(c) - set(_CRYSTAL_DEFAULTS)
    if bad:
        raise ValueError(f"unknown keys in crystals[{index}]: {sorted(bad)}")
    cc = copy.deepcopy(_CRYSTAL_DEFAULTS)
    cc.update(copy.deepcopy(c))
    if cc["material"] not in materials:
        raise ValueError(f"crystals[{index}].material {cc['material']!r} is not "
                         f"in materials {sorted(materials)}")
    if (cc["orientation"] is None) == (cc["orientation_list"] is None):
        raise ValueError(f"crystals[{index}] needs exactly one of "
                         f"'orientation' or 'orientation_list'")
    if cc["orientation_list"] is not None and (cc["spread"] or cc["bend"]):
        raise ValueError(f"crystals[{index}]: orientation_list replaces spread "
                         f"and bend; remove them")
    _check_finite(cc, f"crystals[{index}]")
    if not cc["weight"] >= 0:
        raise ValueError(f"crystals[{index}].weight must be >= 0")
    _vector(cc["position_um"], (3,), f"crystals[{index}].position_um")
    if cc["depth_um"] is not None:
        _vector(cc["depth_um"], (2,), f"crystals[{index}].depth_um")
    from .extinction import parse_extinction
    from .tds import parse_tds

    cc["extinction"] = parse_extinction(cc["extinction"], index)
    cc["tds"] = parse_tds(cc["tds"], index)
    return cc


def _check_finite(value, where: str) -> None:
    """No NaN or infinity anywhere in the config."""
    if isinstance(value, dict):
        for k, v in value.items():
            _check_finite(v, f"{where}.{k}")
    elif isinstance(value, (list, tuple)):
        for v in value:
            _check_finite(v, where)
    elif isinstance(value, float) and not math.isfinite(value):
        raise ValueError(f"{where} is not a finite number")


def _vector(value, lengths: tuple, name: str, minimum=None, strict=False) -> None:
    items = value if isinstance(value, (list, tuple)) else [value]
    if len(items) not in lengths or not all(
            isinstance(v, (int, float)) and not isinstance(v, bool) for v in items):
        want = " or ".join(str(n) for n in lengths)
        raise ValueError(f"{name} needs {want} number(s), got {value!r}")
    if minimum is not None and any(v < minimum or (strict and v == minimum)
                                   for v in items):
        raise ValueError(f"{name} must be {'>' if strict else '>='} {minimum}, got {value!r}")


def _check_values(out: dict) -> None:
    """Lengths, ranges and types that would otherwise give silently wrong frames."""
    for section, defaults in _DEFAULTS.items():
        for key, default in defaults.items():
            if isinstance(default, bool) and not isinstance(out[section][key], bool):
                raise ValueError(f"{section}.{key} must be true or false, "
                                 f"got {out[section][key]!r}")
    for name, mat in out["materials"].items():
        if not isinstance(mat.get("anomalous", True), bool):
            raise ValueError(f"materials.{name}.anomalous must be true or false")
    det, beam, smp = out["detector"], out["beam"], out["sampling"]
    _vector(det["n_pixels"], (2,), "detector.n_pixels", 1)
    if any(v != int(v) for v in det["n_pixels"]):
        raise ValueError("detector.n_pixels are whole numbers")
    smooth = out["background"]["smooth_random"]
    if smooth is not None:
        _vector(smooth.get("scale_px", 0), (1,), "background.smooth_random.scale_px",
                0, strict=True)
        _vector(smooth.get("amplitude", -1), (1,), "background.smooth_random.amplitude", 0)
    _vector(det["pixel_size_um"], (1, 2), "detector.pixel_size_um", 0, strict=True)
    for key, n in (("P_m", 3), ("R_rodrigues_rad", 3), ("beam_center_px", 2)):
        if det[key] is not None:
            _vector(det[key], (n,), f"detector.{key}")
    if det["distance_mm"] is not None:
        _vector(det["distance_mm"], (1,), "detector.distance_mm", 0, strict=True)
    _vector(det["reference_energy_keV"], (1,), "detector.reference_energy_keV", 0,
            strict=True)
    for key in ("read_noise_adu", "flatfield_sigma", "zingers_per_frame"):
        _vector(det[key], (1,), f"detector.{key}", 0)
    _vector(det["offset_adu"], (1,), "detector.offset_adu")
    for key in ("hot_pixel_fraction", "dead_pixel_fraction"):
        if not 0 <= det[key] <= 1:
            raise ValueError(f"detector.{key} must be between 0 and 1")
    if det["sensor"] is not None:
        _vector(det["sensor"].get("thickness_um", 0), (1,),
                "detector.sensor.thickness_um", 0, strict=True)
    _vector(beam["size_um"], (2,), "beam.size_um", 0)
    _vector(beam["divergence_mrad"], (2,), "beam.divergence_mrad", 0)
    if out["sample"]["surface_normal"] is not None:
        _vector(out["sample"]["surface_normal"], (3,), "sample.surface_normal")
    if not isinstance(out["attenuation"]["windows"], list):
        raise ValueError("attenuation.windows is a list")
    for w in out["attenuation"]["windows"]:
        _vector(w.get("thickness_um", 0), (1,), "attenuation window thickness_um", 0,
                strict=True)
    fluo = out["background"]["fluorescence"]
    if fluo is not None:
        if not 0.1 <= fluo.get("energy_keV", -1) <= 200:
            raise ValueError("background.fluorescence.energy_keV is in keV (0.1 to 200)")
        material = fluo.get("material")
        if material is not None and material not in out["materials"]:
            raise ValueError(f"background.fluorescence.material {material!r} is unknown")
    n = smp["n_samples"]
    if n != "auto" and not (isinstance(n, (int, float)) and int(n) == n and n >= 1):
        raise ValueError("sampling.n_samples is 'auto' or a whole number >= 1")
    for key in ("min_samples", "max_samples", "chunk_rays"):
        _vector(smp[key], (1,), f"sampling.{key}", 1)
    _vector(smp["samples_per_resolution_element"], (1,),
            "sampling.samples_per_resolution_element", 0, strict=True)


def from_laue_params(path: str | Path) -> dict:
    """Detector, material and band blocks from a LaueMatching parameter file."""
    from ..io import experiment_band, parse_params

    try:
        p = parse_params(path)
        if None in (p.sg_num, p.px_x, p.px_y, p.n_pix_x, p.n_pix_y):
            raise ValueError("SpaceGroup, PxX, PxY, NrPxX and NrPxY are required")
    except (TypeError, AttributeError) as exc:
        raise ValueError(f"{path}: not a complete LaueMatching parameter file "
                         f"({exc})") from exc
    lo, hi = experiment_band(p)
    mat: dict[str, Any] = {"space_group": p.sg_num, "lattice_nm": list(p.lattice)}
    atoms = []
    for line in Path(path).read_text().splitlines():
        toks = line.split("#", 1)[0].split()
        if toks and toks[0] == "PhaseAtom":
            atoms.append(" ".join(toks[1:]))
    if atoms:
        mat["atoms"] = atoms
    return {
        "detector": {
            "n_pixels": [p.n_pix_x, p.n_pix_y],
            "pixel_size_um": [p.px_x * 1e6, p.px_y * 1e6],
            "P_m": list(p.P), "R_rodrigues_rad": list(p.R),
        },
        "materials": {"phase": mat},
        "beam": {"spectrum": {"type": "flat", "e_min_keV": lo, "e_max_keV": hi}},
    }


def _absolute_files(cfg: dict, base: Path) -> None:
    """Make the file names inside ``cfg`` independent of the config's folder."""
    def fix(block, key):
        if isinstance(block, dict) and block.get(key):
            block[key] = str((base / block[key]).resolve())

    for mat in cfg.get("materials", {}).values():
        fix(mat, "cif")
    fix((cfg.get("beam") or {}).get("spectrum"), "file")
    fix((cfg.get("detector") or {}).get("psf"), "file")
    fix((cfg.get("background") or {}).get("image"), "file")
    for crystal in cfg.get("crystals", []):
        fix(crystal, "orientation_list")


def dump_config(cfg: dict) -> str:
    """The resolved config as YAML (for provenance), with absolute file names."""
    import yaml

    out = plain({k: v for k, v in cfg.items() if k != "_base_dir"})
    _absolute_files(out, Path(cfg.get("_base_dir", ".")))
    return yaml.safe_dump(out, sort_keys=False, allow_unicode=True)
