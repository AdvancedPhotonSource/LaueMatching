"""Realistic forward simulation of Laue patterns.

Orientation spread, bending and strain; white or pink incident spectra;
structure factors, polarisation and absorption; detector point-spread function,
background and noise; ground-truth spot tables.

>>> from laue_torch.simulate import Simulator
>>> result = Simulator("config.yaml").run(seed=1)
>>> result.save("frame.h5")

``laue-simulate --example 34ide -o config.yaml`` writes a template. For
gradient-based fitting use :class:`laue_torch.LaueForwardModel`; this module is
not differentiable.
"""

from .config import from_laue_params, load_config, resolve_config
from .engine import SimulationResult, Simulator, simulate
from .examples import EXAMPLES

__all__ = ["EXAMPLES", "SimulationResult", "Simulator", "from_laue_params",
           "load_config", "resolve_config", "simulate"]
