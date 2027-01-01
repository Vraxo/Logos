"""Explicit selection between the continuation kernels.

``"python"`` is the default and the semantic reference: ``SymbolicContinuation``.
``"ir"`` is an explicit opt-in: ``IRSymbolicContinuation``, which runs the same
algorithm over the canonical IR. Both kernels share one interface, and this
module is the only place that chooses between them. Nothing else in the
application selects a kernel by name.
"""
from __future__ import annotations

from typing import Any

from .ir_continuation import IRSymbolicContinuation
from .symbolic_continuation import SymbolicContinuation

PYTHON = "python"
IR = "ir"
BACKENDS: tuple[str, ...] = (PYTHON, IR)
DEFAULT_BACKEND = PYTHON

# Use this tuple for isinstance checks. Do not compare against one class.
CONTINUATION_TYPES: tuple[type, ...] = (SymbolicContinuation, IRSymbolicContinuation)

_KERNELS: dict[str, type] = {PYTHON: SymbolicContinuation, IR: IRSymbolicContinuation}


def validate_backend(name: str) -> str:
    """Return ``name`` if it names a supported backend. Raise otherwise."""
    if not isinstance(name, str):
        raise TypeError(f"Continuation backend must be a string, not {type(name).__name__}.")
    if name not in _KERNELS:
        raise ValueError(f"Unknown continuation backend {name!r}; expected one of {BACKENDS}.")
    return name


def create_continuation(backend: str, goal: Any, rules: Any = (), /, **options: Any):
    """Construct a continuation with the selected kernel. Options pass through unchanged."""
    return _KERNELS[validate_backend(backend)](goal, rules, **options)
