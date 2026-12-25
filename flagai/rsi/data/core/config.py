"""Unified layered configuration and per-generation DataPlan validation for Data RSI."""

from __future__ import annotations

import copy
import hashlib
import json
import os
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Tuple, Union

import yaml

from .operator import MODALITIES, STAGES
from .registry import REGISTRY, OperatorRegistry


CONFIG_DIR = Path(__file__).resolve().parent.parent / "configs"
_ENV_PATTERN = re.compile(r"\$\{env:([A-Za-z_][A-Za-z0-9_]*)(?:,([^}]*))?\}")
_PATH_PATTERN = re.compile(r"\$\{paths\.([A-Za-z_][A-Za-z0-9_]*)\}")
_SECRET_KEY_MARKERS = ("api_key", "token", "secret", "password")


class ConfigError(ValueError):
    """Raised when a static configuration or dynamic DataPlan is invalid."""


def _reject_unknown_keys(data: Mapping[str, Any], allowed: set[str], section: str) -> None:
    unknown = sorted(set(data.keys()) - allowed)
    if unknown:
        raise ConfigError(f"Unknown key(s) in '{section}': {', '.join(unknown)}")


def _deep_merge(base: Dict[str, Any], override: Mapping[str, Any]) -> Dict[str, Any]:
    """Recursively deep-merge mappings; lists are replaced wholesale."""
    merged = copy.deepcopy(base)
    for key, value in override.items():
        if isinstance(value, Mapping) and isinstance(merged.get(key), dict):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = copy.deepcopy(value)
    return merged


def _interpolate_env(value: Any, environ: Mapping[str, str]) -> Any:
    if isinstance(value, str):
        def _replace(match: re.Match[str]) -> str:
            var_name, default = match.group(1), match.group(2)
            if var_name in environ:
                return environ[var_name]
            if default is not None:
                return default
            raise ConfigError(f"Environment variable '{var_name}' is required but not set.")

        return _ENV_PATTERN.sub(_replace, value)
    if isinstance(value, dict):
        return {k: _interpolate_env(v, environ) for k, v in value.items()}
    if isinstance(value, list):
        return [_interpolate_env(item, environ) for item in value]
    return value


def _interpolate_paths(value: Any, paths: Mapping[str, str]) -> Any:
    if isinstance(value, str):
        def _replace(match: re.Match[str]) -> str:
            key = match.group(1)
            if key not in paths:
                raise ConfigError(f"Unknown path reference '${{paths.{key}}}'.")
            return paths[key]

        return _PATH_PATTERN.sub(_replace, value)
    if isinstance(value, dict):
        return {k: _interpolate_paths(v, paths) for k, v in value.items()}
    if isinstance(value, list):
        return [_interpolate_paths(item, paths) for item in value]
    return value


def _resolve_paths_dict(raw_paths: Mapping[str, Any]) -> Dict[str, str]:
    resolved = {k: str(v) for k, v in raw_paths.items()}
    for _ in range(4):
        changed = False
        for k, v in list(resolved.items()):
            updated = _interpolate_paths(v, resolved)
            if updated != v:
                resolved[k] = updated
                changed = True
        if not changed:
            break
    for k, v in resolved.items():
        if _PATH_PATTERN.search(v):
            raise ConfigError(f"Unresolved path reference in paths.{k}: '{v}'")
    return resolved


def _apply_dotted_override(target: Dict[str, Any], dotted_key: str, raw_value: str) -> None:
    parts = [p for p in dotted_key.split(".") if p]
    if not parts:
        raise ConfigError(f"Invalid override key: '{dotted_key}'")
    parsed = yaml.safe_load(raw_value)
    node = target
    for part in parts[:-1]:
        if part not in node or not isinstance(node[part], dict):
            node[part] = {}
        node = node[part]
    node[parts[-1]] = parsed


def _apply_env_overrides(target: Dict[str, Any], environ: Mapping[str, str], prefix: str = "RSI_") -> None:
    for env_key, env_val in environ.items():
        if not env_key.startswith(prefix) or "__" not in env_key:
            continue
        dotted = env_key[len(prefix):].lower().replace("__", ".")
        _apply_dotted_override(target, dotted, env_val)


@dataclass
class RunConfig:
    name: str = "data_rsi_run"
    modality: str = "pretrain"
    seed: int = 42
    executor: str = "local"

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> RunConfig:
        _reject_unknown_keys(data, {"name", "modality", "seed", "executor"}, "run")
        cfg = cls(
            name=str(data.get("name", "data_rsi_run")),
            modality=str(data.get("modality", "pretrain")),
            seed=int(data.get("seed", 42)),
            executor=str(data.get("executor", "local")),
        )
        if cfg.modality not in MODALITIES:
            raise ConfigError(f"run.modality must be one of {MODALITIES}, got '{cfg.modality}'.")
        if cfg.executor not in ("local", "ray"):
            raise ConfigError(f"run.executor must be 'local' or 'ray', got '{cfg.executor}'.")
        return cfg


@dataclass
class PathsConfig:
    data_root: str = "./data"
    model_root: str = "./models"
    work_dir: str = "./outputs/rsi"
    cache_dir: str = "./outputs/rsi/.cache"

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> PathsConfig:
        _reject_unknown_keys(data, {"data_root", "model_root", "work_dir", "cache_dir"}, "paths")
        return cls(
            data_root=str(data.get("data_root", "./data")),
            model_root=str(data.get("model_root", "./models")),
            work_dir=str(data.get("work_dir", "./outputs/rsi")),
            cache_dir=str(data.get("cache_dir", "./outputs/rsi/.cache")),
        )

    def to_dict(self) -> Dict[str, str]:
        return asdict(self)


@dataclass
class EndpointConfig:
    provider: str = "openai_compat"
    model: str = ""
    base_url: str = ""
    api_key_env: str = ""
    model_path: str = ""
    timeout_sec: int = 120
    max_concurrency: int = 4

    @classmethod
    def from_dict(cls, name: str, data: Mapping[str, Any]) -> EndpointConfig:
        if "api_key" in data:
            raise ConfigError(
                f"Plaintext 'api_key' is forbidden in endpoints.{name}. Use 'api_key_env' instead."
            )
        allowed = {"provider", "model", "base_url", "api_key_env", "model_path", "timeout_sec", "max_concurrency"}
        _reject_unknown_keys(data, allowed, f"endpoints.{name}")
        provider = str(data.get("provider", "openai_compat"))
        if provider not in ("openai_compat", "anthropic", "local_hf", "mock"):
            raise ConfigError(f"Unsupported provider '{provider}' in endpoints.{name}.")
        return cls(
            provider=provider,
            model=str(data.get("model", "")),
            base_url=str(data.get("base_url", "")),
            api_key_env=str(data.get("api_key_env", "")),
            model_path=str(data.get("model_path", "")),
            timeout_sec=int(data.get("timeout_sec", 120)),
            max_concurrency=int(data.get("max_concurrency", 4)),
        )


@dataclass
class StepConfig:
    id: str
    stage: str
    op: str
    enabled: bool = True
    params: Dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any], index: int) -> StepConfig:
        _reject_unknown_keys(data, {"id", "stage", "op", "enabled", "params"}, f"pipeline.steps[{index}]")
        for req in ("id", "stage", "op"):
            if req not in data or not data[req]:
                raise ConfigError(f"Missing required field '{req}' in pipeline.steps[{index}].")
        stage = str(data["stage"])
        if stage not in STAGES:
            raise ConfigError(f"Invalid stage '{stage}' in pipeline.steps[{index}]. Expected one of {STAGES}.")
        params = data.get("params") or {}
        if not isinstance(params, Mapping):
            raise ConfigError(f"pipeline.steps[{index}].params must be a mapping.")
        return cls(
            id=str(data["id"]),
            stage=stage,
            op=str(data["op"]),
            enabled=bool(data.get("enabled", True)),
            params=dict(params),
        )


@dataclass
class PipelineConfig:
    input_path: str = ""
    output_path: str = ""
    max_error_rate: float = 0.05
    steps: List[StepConfig] = field(default_factory=list)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> PipelineConfig:
        _reject_unknown_keys(data, {"input_path", "output_path", "max_error_rate", "steps"}, "pipeline")
        raw_steps = data.get("steps") or []
        if not isinstance(raw_steps, list):
            raise ConfigError("pipeline.steps must be a list.")
        steps = [StepConfig.from_dict(item, i) for i, item in enumerate(raw_steps)]
        seen_ids: set[str] = set()
        for step in steps:
            if step.id in seen_ids:
                raise ConfigError(f"Duplicate step id '{step.id}' in pipeline.steps.")
            seen_ids.add(step.id)
        max_error_rate = float(data.get("max_error_rate", 0.05))
        if not 0.0 <= max_error_rate <= 1.0:
            raise ConfigError(f"pipeline.max_error_rate must be in [0, 1], got {max_error_rate}.")
        return cls(
            input_path=str(data.get("input_path", "")),
            output_path=str(data.get("output_path", "")),
            max_error_rate=max_error_rate,
            steps=steps,
        )


@dataclass
class SearchSpaceBound:
    type: str
    min: Optional[float] = None
    max: Optional[float] = None
    choices: Optional[List[Any]] = None

    @classmethod
    def from_dict(cls, key: str, data: Mapping[str, Any]) -> SearchSpaceBound:
        _reject_unknown_keys(data, {"type", "min", "max", "choices"}, f"workflow.search_space.{key}")
        bound_type = str(data.get("type", ""))
        if bound_type not in ("int", "float", "bool", "str", "choice"):
            raise ConfigError(f"Invalid search_space type '{bound_type}' for '{key}'.")
        return cls(
            type=bound_type,
            min=float(data["min"]) if "min" in data and data["min"] is not None else None,
            max=float(data["max"]) if "max" in data and data["max"] is not None else None,
            choices=list(data["choices"]) if "choices" in data and data["choices"] is not None else None,
        )

    def validate_value(self, key: str, value: Any) -> None:
        if self.type == "bool":
            if not isinstance(value, bool):
                raise ConfigError(f"Search space '{key}' expects bool, got {type(value).__name__}.")
            return
        if self.type == "int":
            if isinstance(value, bool) or not isinstance(value, int):
                raise ConfigError(f"Search space '{key}' expects int, got {type(value).__name__}.")
        elif self.type == "float":
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ConfigError(f"Search space '{key}' expects float, got {type(value).__name__}.")
        elif self.type == "str":
            if not isinstance(value, str):
                raise ConfigError(f"Search space '{key}' expects str, got {type(value).__name__}.")
            return
        elif self.type == "choice":
            if not self.choices or value not in self.choices:
                raise ConfigError(f"Search space '{key}' value {value!r} not in allowed choices {self.choices!r}.")
            return
        if self.min is not None and float(value) < self.min:
            raise ConfigError(f"Search space '{key}' value {value} < min {self.min}.")
        if self.max is not None and float(value) > self.max:
            raise ConfigError(f"Search space '{key}' value {value} > max {self.max}.")


@dataclass
class WorkflowConfig:
    max_generations: int = 5
    fallback_policy: str = "fail_fast"
    splits: Dict[str, Any] = field(default_factory=dict)
    supervisor: Dict[str, Any] = field(default_factory=dict)
    gate: Dict[str, Any] = field(default_factory=dict)
    search_space: Dict[str, SearchSpaceBound] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> WorkflowConfig:
        allowed = {"max_generations", "fallback_policy", "splits", "supervisor", "gate", "search_space"}
        _reject_unknown_keys(data, allowed, "workflow")
        fallback_policy = str(data.get("fallback_policy", "fail_fast"))
        if fallback_policy not in ("fail_fast", "heuristic"):
            raise ConfigError(f"workflow.fallback_policy must be 'fail_fast' or 'heuristic', got '{fallback_policy}'.")
        raw_space = data.get("search_space") or {}
        if not isinstance(raw_space, Mapping):
            raise ConfigError("workflow.search_space must be a mapping.")
        space = {k: SearchSpaceBound.from_dict(k, v) for k, v in raw_space.items()}
        return cls(
            max_generations=int(data.get("max_generations", 5)),
            fallback_policy=fallback_policy,
            splits=dict(data.get("splits") or {}),
            supervisor=dict(data.get("supervisor") or {}),
            gate=dict(data.get("gate") or {}),
            search_space=space,
        )


@dataclass
class RSIDataConfig:
    schema_version: str = "1.0"
    run: RunConfig = field(default_factory=RunConfig)
    paths: PathsConfig = field(default_factory=PathsConfig)
    endpoints: Dict[str, EndpointConfig] = field(default_factory=dict)
    pipeline: PipelineConfig = field(default_factory=PipelineConfig)
    workflow: WorkflowConfig = field(default_factory=WorkflowConfig)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    def validate_references(self, registry: Optional[OperatorRegistry] = None) -> None:
        """Verify that every step references a valid operator and configured endpoint."""
        reg = registry or REGISTRY
        for step in self.pipeline.steps:
            if not reg.has(step.op, stage=step.stage, modality=self.run.modality):
                raise ConfigError(
                    f"Step '{step.id}' references unregistered operator '{step.op}' (stage='{step.stage}')."
                )
            endpoint_ref = step.params.get("endpoint")
            if endpoint_ref and endpoint_ref not in self.endpoints:
                raise ConfigError(f"Step '{step.id}' references undefined endpoint '{endpoint_ref}'.")
            op_cls = reg.get(step.op, stage=step.stage, modality=self.run.modality)
            try:
                op_cls.params_cls.from_dict(step.params)
            except ValueError as exc:
                raise ConfigError(f"Invalid params for step '{step.id}' ({step.op}): {exc}") from exc

        sup_ep = self.workflow.supervisor.get("endpoint")
        if sup_ep and sup_ep not in self.endpoints:
            raise ConfigError(f"workflow.supervisor references undefined endpoint '{sup_ep}'.")


@dataclass
class StepOverride:
    enabled: Optional[bool] = None
    params: Dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, step_id: str, data: Mapping[str, Any]) -> StepOverride:
        _reject_unknown_keys(data, {"enabled", "params"}, f"data_plan.step_overrides.{step_id}")
        params = data.get("params") or {}
        if not isinstance(params, Mapping):
            raise ConfigError(f"data_plan.step_overrides.{step_id}.params must be a mapping.")
        enabled = data.get("enabled")
        if enabled is not None and not isinstance(enabled, bool):
            raise ConfigError(f"data_plan.step_overrides.{step_id}.enabled must be bool.")
        return cls(enabled=enabled, params=dict(params))


@dataclass
class DataPlan:
    """Dynamic per-generation incremental patch produced by the RSI Supervisor."""

    generation: int
    parent_generation: int = 0
    rationale: str = ""
    step_overrides: Dict[str, StepOverride] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> DataPlan:
        _reject_unknown_keys(data, {"generation", "parent_generation", "rationale", "step_overrides"}, "data_plan")
        if "generation" not in data:
            raise ConfigError("Missing required field 'generation' in DataPlan.")
        raw_overrides = data.get("step_overrides") or {}
        if not isinstance(raw_overrides, Mapping):
            raise ConfigError("data_plan.step_overrides must be a mapping.")
        overrides = {sid: StepOverride.from_dict(sid, ov) for sid, ov in raw_overrides.items()}
        return cls(
            generation=int(data["generation"]),
            parent_generation=int(data.get("parent_generation", max(0, int(data["generation"]) - 1))),
            rationale=str(data.get("rationale", "")),
            step_overrides=overrides,
        )

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def _read_yaml_file(path: Path) -> Dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    if not isinstance(data, dict):
        raise ConfigError(f"Configuration file '{path}' must contain a YAML mapping.")
    return data


def _resolve_extends(raw: Dict[str, Any], base_dir: Path, visited: Optional[set[Path]] = None) -> Dict[str, Any]:
    visited = visited or set()
    extends = raw.get("extends")
    if not extends:
        return copy.deepcopy(raw)
    ext_path = Path(extends)
    if not ext_path.is_absolute():
        candidate = (base_dir / ext_path).resolve()
        if candidate.exists():
            ext_path = candidate
        else:
            ext_path = (CONFIG_DIR / ext_path).resolve()
    if not ext_path.exists():
        raise ConfigError(f"Extended config '{extends}' not found.")
    if ext_path in visited:
        raise ConfigError(f"Circular config extends detected at '{ext_path}'.")
    visited.add(ext_path)
    parent_raw = _resolve_extends(_read_yaml_file(ext_path), ext_path.parent, visited)
    child_raw = {k: v for k, v in raw.items() if k != "extends"}
    return _deep_merge(parent_raw, child_raw)


def load_config(
    config_path: Union[str, Path],
    local_override_path: Optional[Union[str, Path]] = None,
    cli_overrides: Optional[List[str]] = None,
    environ: Optional[Mapping[str, str]] = None,
    validate_ops: bool = False,
    registry: Optional[OperatorRegistry] = None,
) -> RSIDataConfig:
    """Load, merge (6-layer precedence), interpolate, and validate an RSIDataConfig."""
    env = dict(os.environ) if environ is None else dict(environ)
    path = Path(config_path).resolve()
    merged = _resolve_extends(_read_yaml_file(path), path.parent)

    local_path = Path(local_override_path) if local_override_path else path.with_suffix(".local.yaml")
    if local_path.exists():
        merged = _deep_merge(merged, _read_yaml_file(local_path))

    _apply_env_overrides(merged, env)
    for item in cli_overrides or []:
        if "=" not in item:
            raise ConfigError(f"CLI override must have 'key=value' format, got '{item}'.")
        k, v = item.split("=", 1)
        _apply_dotted_override(merged, k.strip(), v.strip())

    merged = _interpolate_env(merged, env)
    allowed_top = {"schema_version", "run", "paths", "endpoints", "pipeline", "workflow"}
    _reject_unknown_keys(merged, allowed_top, "root")

    raw_paths = merged.get("paths") or {}
    if not isinstance(raw_paths, Mapping):
        raise ConfigError("'paths' section must be a mapping.")
    resolved_paths = _resolve_paths_dict(PathsConfig.from_dict(raw_paths).to_dict())
    merged = _interpolate_paths(merged, resolved_paths)
    merged["paths"] = resolved_paths

    raw_endpoints = merged.get("endpoints") or {}
    if not isinstance(raw_endpoints, Mapping):
        raise ConfigError("'endpoints' section must be a mapping.")
    endpoints = {name: EndpointConfig.from_dict(name, ep) for name, ep in raw_endpoints.items()}

    cfg = RSIDataConfig(
        schema_version=str(merged.get("schema_version", "1.0")),
        run=RunConfig.from_dict(merged.get("run") or {}),
        paths=PathsConfig.from_dict(merged.get("paths") or {}),
        endpoints=endpoints,
        pipeline=PipelineConfig.from_dict(merged.get("pipeline") or {}),
        workflow=WorkflowConfig.from_dict(merged.get("workflow") or {}),
    )
    if validate_ops:
        cfg.validate_references(registry=registry)
    return cfg


def resolve_generation_config(
    base_config: RSIDataConfig,
    data_plan: DataPlan,
    validate_ops: bool = False,
    registry: Optional[OperatorRegistry] = None,
) -> RSIDataConfig:
    """Apply a dynamic DataPlan patch onto a static RSIDataConfig with search_space enforcement."""
    resolved = copy.deepcopy(base_config)
    steps_by_id = {step.id: step for step in resolved.pipeline.steps}
    space = resolved.workflow.search_space

    for step_id, override in data_plan.step_overrides.items():
        if step_id not in steps_by_id:
            raise ConfigError(f"DataPlan references unknown step id '{step_id}'.")
        step = steps_by_id[step_id]

        if override.enabled is not None:
            space_key = f"{step_id}.enabled"
            if space and space_key not in space:
                raise ConfigError(f"DataPlan attempted to mutate '{space_key}' outside workflow.search_space.")
            if space_key in space:
                space[space_key].validate_value(space_key, override.enabled)
            step.enabled = override.enabled

        for param_key, param_val in override.params.items():
            space_key = f"{step_id}.{param_key}"
            if space and space_key not in space:
                raise ConfigError(f"DataPlan attempted to mutate '{space_key}' outside workflow.search_space.")
            if space_key in space:
                space[space_key].validate_value(space_key, param_val)
            step.params[param_key] = copy.deepcopy(param_val)

    if validate_ops:
        resolved.validate_references(registry=registry)
    return resolved


def redact_secrets(data: Any) -> Any:
    """Return a deep copy with any secret-like keys masked for safe logging/snapshots."""
    if isinstance(data, dict):
        redacted: Dict[str, Any] = {}
        for key, value in data.items():
            lowered = key.lower()
            if any(marker in lowered for marker in _SECRET_KEY_MARKERS) and not lowered.endswith("_env"):
                redacted[key] = "***"
            else:
                redacted[key] = redact_secrets(value)
        return redacted
    if isinstance(data, list):
        return [redact_secrets(item) for item in data]
    return data


def save_resolved_snapshot(config: RSIDataConfig, output_path: Union[str, Path]) -> Tuple[Path, str]:
    """Write a redacted immutable YAML snapshot and return (path, sha256)."""
    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    redacted = redact_secrets(config.to_dict())
    canonical_json = json.dumps(redacted, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    sha256 = hashlib.sha256(canonical_json.encode("utf-8")).hexdigest()
    payload = {"snapshot_sha256": sha256, **redacted}
    tmp_path = target.with_suffix(target.suffix + ".tmp")
    with tmp_path.open("w", encoding="utf-8") as f:
        yaml.safe_dump(payload, f, sort_keys=False, allow_unicode=True)
    os.replace(tmp_path, target)
    return target, sha256


__all__ = [
    "CONFIG_DIR",
    "ConfigError",
    "RunConfig",
    "PathsConfig",
    "EndpointConfig",
    "StepConfig",
    "PipelineConfig",
    "SearchSpaceBound",
    "WorkflowConfig",
    "RSIDataConfig",
    "StepOverride",
    "DataPlan",
    "load_config",
    "resolve_generation_config",
    "redact_secrets",
    "save_resolved_snapshot",
]
