"""Light-weight registries for reward and termination plug-ins."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Dict, Iterable, Tuple


@dataclass(frozen=True)
class RegistryEntry:
    """Metadata describing a registered callable."""

    attr: str
    meta: Dict[str, Any]


class _BaseRegistry:
    def __init__(self) -> None:
        self._entries: Dict[str, RegistryEntry] = {}

    def register(self, name: str, **meta: Any) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
        """Register a callable under ``name`` with optional metadata."""

        def decorator(fn: Callable[..., Any]) -> Callable[..., Any]:
            self._entries[name] = RegistryEntry(attr=fn.__name__, meta=dict(meta))
            return fn

        return decorator

    def items(self) -> Iterable[Tuple[str, RegistryEntry]]:
        return self._entries.items()

    def get(self, name: str) -> RegistryEntry:
        return self._entries[name]


class RewardRegistry(_BaseRegistry):
    """Registry for reward terms."""


class TerminationRegistry(_BaseRegistry):
    """Registry for termination conditions."""


reward_registry = RewardRegistry()
termination_registry = TerminationRegistry()

__all__ = ["reward_registry", "termination_registry", "RewardRegistry", "TerminationRegistry", "RegistryEntry"]
