"""``laue-simulate``: simulate realistic Laue frames from a config file.

    laue-simulate --example reflection -o config.yaml   # write a template
    laue-simulate config.yaml -o frame.h5
    laue-simulate config.yaml -o frames/frame.h5 --frames 10
    laue-simulate --from-params params.txt -o config.yaml
    laue-simulate --from-geon geoN.xml -o config.yaml    # 34-ID-E geometry
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

from .examples import EXAMPLES, from_geon

logger = logging.getLogger("laue_torch.simulate")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        prog="laue-simulate", description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("config", nargs="?", help="YAML or JSON simulation config")
    ap.add_argument("-o", "--output", help="output .h5 (or config file to write)")
    ap.add_argument("--example", choices=sorted(EXAMPLES),
                    help="write a commented example config and exit")
    ap.add_argument("--from-params", metavar="FILE",
                    help="write a starter config from a LaueMatching parameter file")
    ap.add_argument("--from-geon", metavar="FILE",
                    help="write the 34-ID-E template with the geometry of a geoN file")
    ap.add_argument("--detector", type=int,
                    help="detector number in the geoN file (default 0)")
    ap.add_argument("--frames", type=int, default=1,
                    help="number of frames; each uses the next seed (new noise and, "
                         "for 'random' orientations, new crystals) and carries it in "
                         "its file name")
    ap.add_argument("--seed", type=int, help="override sampling.seed")
    ap.add_argument("--device", default="cpu", help="cpu or cuda[:n]")
    ap.add_argument("--no-noise", action="store_true",
                    help="record the noise-free expected frame")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    if args.example or args.from_params or args.from_geon:
        if sum(map(bool, (args.example, args.from_params, args.from_geon))) > 1:
            ap.error("give only one of --example, --from-params, --from-geon")
        if not args.output:
            ap.error("give -o FILE for the config to write")
        ignored = [flag for flag, given in (
            ("a config file", args.config), ("--frames", args.frames != 1),
            ("--seed", args.seed is not None), ("--no-noise", args.no_noise),
            ("--device", args.device != "cpu"),
            ("--detector", args.detector is not None and not args.from_geon)) if given]
        if ignored:
            ap.error(f"writing a config does not use {', '.join(ignored)}")
        out = Path(args.output)
        if out.exists():
            ap.error(f"{out} exists; not overwriting")
        if args.example:
            out.write_text(EXAMPLES[args.example])
        elif args.from_geon:
            out.write_text(from_geon(Path(args.from_geon), args.detector or 0))
        else:
            import yaml

            from .config import from_laue_params

            blocks = from_laue_params(args.from_params)
            blocks["crystals"] = [{"material": "phase", "orientation": "random"}]
            out.write_text(yaml.safe_dump(blocks, sort_keys=False))
        logger.info("wrote %s", out)
        return 0

    if not args.config or not args.output:
        ap.error("need a config file and -o OUTPUT.h5")
    if args.frames < 1:
        ap.error("--frames must be >= 1")
    if args.detector is not None:
        ap.error("--detector goes with --from-geon")
    if Path(args.output).suffix.lower() not in (".h5", ".hdf5"):
        ap.error("the output file must end in .h5 or .hdf5")

    from .engine import Simulator

    sim = Simulator(args.config, device=args.device)
    seed = sim.cfg["sampling"]["seed"] if args.seed is None else args.seed
    out = Path(args.output)
    for i in range(args.frames):
        res = sim.run(seed=seed + i, noise=not args.no_noise)
        # numbered by seed, so runs over different seed ranges do not overwrite
        path = (out if args.frames == 1
                else out.with_name(f"{out.stem}_{seed + i:05d}{out.suffix}"))
        res.save(path)
        on = int(res.peaks["on_panel"].sum())
        logger.info("wrote %s (%d peaks centred on the panel, %d saturated pixels)",
                    path, on, res.info["saturated_pixels"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
