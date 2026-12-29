"""SpecGate-AD: Illumination-Robust Dual-Domain Few-Shot Anomaly Detection."""

from .config import SpecGateConfig

__all__ = ["SpecGateConfig", "SpecGateAD"]
__version__ = "0.1.0"


def __getattr__(name: str):
    if name == "SpecGateAD":
        from .model import SpecGateAD
        return SpecGateAD
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
