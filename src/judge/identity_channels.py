"""Compatibility for frozen consumers; implementation lives in src.judge.scoring.identity_channels."""
import sys

from src.judge.scoring import identity_channels as _implementation

sys.modules[__name__] = _implementation
