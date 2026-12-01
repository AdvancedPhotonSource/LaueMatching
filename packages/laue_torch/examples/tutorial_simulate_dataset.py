#!/usr/bin/env python3
"""Generate a small labelled dataset of simulated Laue frames.

Each frame gets 1 to 3 randomly oriented crystals with random mosaic spread and
a random background level. The ground truth is stored in every HDF5 file.

    python tutorial_simulate_dataset.py --out dataset --frames 20
    python tutorial_simulate_dataset.py --out dataset --frames 20 --device cuda
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import yaml

from laue_torch.simulate import EXAMPLES, Simulator


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="laue_dataset")
    ap.add_argument("--frames", type=int, default=10)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--config", help="your own config: its geometry, beam, detector, "
                                     "sample and materials are used; crystals, the "
                                     "constant background and the exposure are "
                                     "randomised (default: reflection example)")
    args = ap.parse_args()

    if args.config:
        sim = Simulator(args.config, device=args.device)
    else:
        cfg = yaml.safe_load(EXAMPLES["reflection"])
        # speed over smoothness for a demonstration (more grain than the default)
        cfg["sampling"] = {"oversample": 2, "samples_per_resolution_element": 100,
                           "max_samples": 200000}
        cfg["output"] = {"min_spot_counts_adu": 50, "per_crystal_images": False,
                         "spots_csv": False}
        sim = Simulator(cfg, device=args.device)
    materials = list(sim.cfg["materials"])
    # deepest point a crystal can reach (a plate has a finite thickness)
    deepest = 30.0
    if sim.thickness is not None:
        c_in = 1.0 if sim.normal is None else float(-sim.normal[2])
        deepest = min(deepest, sim.thickness / c_in)

    out = Path(args.out)
    for i in range(args.frames):
        rng = np.random.default_rng([args.seed, i])
        crystals = [{
            "material": materials[int(rng.integers(len(materials)))],
            "orientation": "random",
            "spread": {"sigma_deg": float(10 ** rng.uniform(-2, -0.5))},
            "depth_um": [0.0, float(rng.uniform(0.1 * deepest, deepest))],
            "weight": float(rng.uniform(0.3, 1.0)),
        } for _ in range(int(rng.integers(1, 4)))]
        sim.cfg["background"]["constant_adu"] = float(rng.uniform(0, 20))
        sim.cfg["exposure"] = {"peak_counts_adu": float(10 ** rng.uniform(3.3, 4.7)),
                               "scale": None}

        # one seed per (dataset, frame): datasets with different --seed share nothing
        frame_seed = int(rng.integers(0, 2 ** 62))
        res = sim.run(seed=frame_seed, crystals=crystals)
        res.save(out / f"frame_{i:05d}.h5")
        print(f"frame {i}: {len(crystals)} crystals, "
              f"{len(res.peaks['x_px'])} spots")


if __name__ == "__main__":
    main()
