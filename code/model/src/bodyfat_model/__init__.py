"""Body-fat estimation tabular ML (T12).

Two families behind one interface: gradient boosting per head
(:class:`GBMModel`) and a missing-token neural net (:class:`MissingTokenNN`),
both with masked-panel augmentation, partial-label multi-output loss,
label-quality tier weights, calibration intercepts separated from inference,
and per-head uncertainty. See README.md for the input contract and the
recorded assumptions.

Exports are lazy so importing the package (e.g. for synthetic data or the
NN) does not pull in scikit-learn until the GBM family is actually used.
"""

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .base import BaseModel
    from .config import HEADS, ModelConfig
    from .contract import prepare, validate_frame
    from .gbm import GBMModel
    from .nn import MissingTokenNN
    from .synthetic import generate_synthetic

__all__ = [
    "BaseModel", "GBMModel", "MissingTokenNN", "ModelConfig", "HEADS",
    "generate_synthetic", "prepare", "validate_frame",
]

_LAZY = {
    "BaseModel": ".base",
    "HEADS": ".config",
    "ModelConfig": ".config",
    "prepare": ".contract",
    "validate_frame": ".contract",
    "GBMModel": ".gbm",
    "MissingTokenNN": ".nn",
    "generate_synthetic": ".synthetic",
}


def __getattr__(name: str):
    if name in _LAZY:
        import importlib

        module = importlib.import_module(_LAZY[name], __name__)
        return getattr(module, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
