"""Operator registry with (stage, modality, name) indexing and lazy loading."""

from __future__ import annotations

import importlib
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Tuple, Type

from .operator import MODALITIES, STAGES, BaseDataOp


@dataclass(frozen=True)
class OperatorSpec:
    """Metadata describing a registered Data RSI operator."""

    stage: str
    modality: str
    name: str
    module_path: Optional[str] = None
    class_name: Optional[str] = None
    cls: Optional[Type[BaseDataOp]] = None
    description: str = ""

    @property
    def qualified_name(self) -> str:
        return f"{self.stage}.{self.modality}.{self.name}"


class OperatorRegistry:
    """Registry indexing Data RSI operators by (stage, modality, name)."""

    def __init__(self) -> None:
        self._specs: Dict[Tuple[str, str, str], OperatorSpec] = {}

    @staticmethod
    def _validate_coordinates(stage: str, modality: str, name: str) -> None:
        if stage not in STAGES:
            raise ValueError(f"Invalid stage '{stage}'. Expected one of {STAGES}.")
        if modality not in MODALITIES:
            raise ValueError(f"Invalid modality '{modality}'. Expected one of {MODALITIES}.")
        if not name or "." in name:
            raise ValueError(f"Invalid operator name '{name}'. Must be non-empty without dots.")

    def register(
        self,
        stage: str,
        modality: str,
        name: str,
        cls: Type[BaseDataOp],
        description: str = "",
        overwrite: bool = False,
    ) -> Type[BaseDataOp]:
        self._validate_coordinates(stage, modality, name)
        key = (stage, modality, name)
        if key in self._specs and not overwrite:
            raise ValueError(f"Operator '{stage}.{modality}.{name}' is already registered.")
        cls.stage = stage
        cls.modality = modality
        cls.name = name
        self._specs[key] = OperatorSpec(
            stage=stage,
            modality=modality,
            name=name,
            module_path=cls.__module__,
            class_name=cls.__qualname__,
            cls=cls,
            description=description or (cls.__doc__ or "").strip().splitlines()[0] if cls.__doc__ else description,
        )
        return cls

    def register_lazy(
        self,
        stage: str,
        modality: str,
        name: str,
        module_path: str,
        class_name: str,
        description: str = "",
        overwrite: bool = False,
    ) -> None:
        """Register an operator without importing its module until requested."""
        self._validate_coordinates(stage, modality, name)
        key = (stage, modality, name)
        if key in self._specs and not overwrite:
            raise ValueError(f"Operator '{stage}.{modality}.{name}' is already registered.")
        self._specs[key] = OperatorSpec(
            stage=stage,
            modality=modality,
            name=name,
            module_path=module_path,
            class_name=class_name,
            cls=None,
            description=description,
        )

    def resolve_key(self, op_ref: str, stage: Optional[str] = None, modality: Optional[str] = None) -> Tuple[str, str, str]:
        """Resolve 'stage.modality.name' or 'modality.name' (with stage) into a 3-tuple key."""
        parts = op_ref.split(".")
        if len(parts) == 3:
            resolved_stage, resolved_modality, resolved_name = parts
        elif len(parts) == 2 and stage:
            resolved_stage, resolved_modality, resolved_name = stage, parts[0], parts[1]
        elif len(parts) == 1 and stage and modality:
            resolved_stage, resolved_modality, resolved_name = stage, modality, parts[0]
        else:
            raise ValueError(
                f"Cannot resolve operator reference '{op_ref}' "
                f"(stage={stage!r}, modality={modality!r}). Use 'stage.modality.name' or 'modality.name'."
            )
        self._validate_coordinates(resolved_stage, resolved_modality, resolved_name)
        return (resolved_stage, resolved_modality, resolved_name)

    def has(self, op_ref: str, stage: Optional[str] = None, modality: Optional[str] = None) -> bool:
        try:
            key = self.resolve_key(op_ref, stage=stage, modality=modality)
        except ValueError:
            return False
        return key in self._specs

    def get(self, op_ref: str, stage: Optional[str] = None, modality: Optional[str] = None) -> Type[BaseDataOp]:
        key = self.resolve_key(op_ref, stage=stage, modality=modality)
        if key not in self._specs:
            raise KeyError(f"Operator '{key[0]}.{key[1]}.{key[2]}' is not registered.")
        spec = self._specs[key]
        if spec.cls is not None:
            return spec.cls
        if not spec.module_path or not spec.class_name:
            raise RuntimeError(f"Lazy operator spec '{spec.qualified_name}' is missing import target.")
        module = importlib.import_module(spec.module_path)
        cls = getattr(module, spec.class_name)
        cls.stage = spec.stage
        cls.modality = spec.modality
        cls.name = spec.name
        self._specs[key] = OperatorSpec(
            stage=spec.stage,
            modality=spec.modality,
            name=spec.name,
            module_path=spec.module_path,
            class_name=spec.class_name,
            cls=cls,
            description=spec.description,
        )
        return cls

    def list_specs(
        self,
        stage: Optional[str] = None,
        modality: Optional[str] = None,
    ) -> List[OperatorSpec]:
        specs = [
            spec
            for spec in self._specs.values()
            if (stage is None or spec.stage == stage) and (modality is None or spec.modality == modality)
        ]
        return sorted(specs, key=lambda s: (STAGES.index(s.stage), MODALITIES.index(s.modality), s.name))


REGISTRY = OperatorRegistry()


def register_op(
    stage: str,
    modality: str,
    name: str,
    description: str = "",
    overwrite: bool = False,
) -> Callable[[Type[BaseDataOp]], Type[BaseDataOp]]:
    """Decorator registering an operator class into the global Data RSI registry."""

    def decorator(cls: Type[BaseDataOp]) -> Type[BaseDataOp]:
        return REGISTRY.register(
            stage=stage,
            modality=modality,
            name=name,
            cls=cls,
            description=description,
            overwrite=overwrite,
        )

    return decorator


__all__ = ["OperatorSpec", "OperatorRegistry", "REGISTRY", "register_op"]
