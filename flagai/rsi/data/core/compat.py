"""Optional dependency helpers for FlagAI Data RSI."""

from __future__ import annotations

import importlib
from types import ModuleType
from typing import Optional


class OptionalDependencyError(ImportError):
    """Raised when an optional Data RSI dependency is missing."""


def require_optional(module_name: str, extra: Optional[str] = None, purpose: str = "") -> ModuleType:
    """Import an optional dependency or raise a clear installation hint."""
    try:
        return importlib.import_module(module_name)
    except ImportError as exc:
        install_hint = f'pip install "flagai[{extra}]"' if extra else f"pip install {module_name}"
        detail = f" ({purpose})" if purpose else ""
        raise OptionalDependencyError(
            f"Optional dependency '{module_name}' is required{detail}. Install it with: {install_hint}"
        ) from exc


__all__ = ["OptionalDependencyError", "require_optional"]
