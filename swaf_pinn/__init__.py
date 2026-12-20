"""SWAF-PINN: Shallow Water Auxiliary-Flux PINNs. Developer: Hamza Kamil | v1.0.0 | 20-12-2026"""

import jax
jax.config.update("jax_enable_x64", True)
from importlib.metadata import version as _pkg_version, PackageNotFoundError

from .network import Mlp, PINN
from .physics import SWE1D, SWE2D
from .train import train_and_evaluate
from .predict import evaluate
from .utils import banner, validate_config

__developer__ = "Hamza Kamil"
__release_date__ = "2026-12-20"

try:
    __version__ = _pkg_version("swaf_pinn")
except PackageNotFoundError:
    __version__ = "1.0.0"

print(banner("SWAF-PINN", [("version", __version__), ("release date", __release_date__),
                            ("developer", __developer__)]))

__all__ = [
    "Mlp",
    "PINN",
    "SWE1D",
    "SWE2D",
    "train_and_evaluate",
    "evaluate",
    "validate_config",
    "__version__",
    "__developer__",
    "__release_date__",
]
