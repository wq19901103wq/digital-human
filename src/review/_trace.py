"""Default sink when a caller does not collect per-step records."""

from contextlib import nullcontext
from types import SimpleNamespace


def step(kind, request):
    return nullcontext(SimpleNamespace())


def note(kind, result, *, status="ok"):
    pass
