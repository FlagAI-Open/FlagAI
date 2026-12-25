"""Core operator protocols, record envelope helpers, and deterministic utilities."""

from __future__ import annotations

import copy
import hashlib
import json
import struct
from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, Iterable, Iterator, List, Mapping, Optional, Sequence


STAGES = ("preprocess", "label", "select", "generate", "model", "quality")
MODALITIES = ("pretrain", "instruct", "multimodal")
ENVELOPE_SYSTEM_KEYS = ("doc_id", "group_id", "modality", "source", "gen", "lineage", "meta", "payload")


def compute_doc_id(
    payload: Any,
    modality: str = "pretrain",
    source: str = "",
    length: int = 16,
) -> str:
    """Compute a content-addressed deterministic document ID."""
    canonical = json.dumps(
        {"modality": modality, "source": source, "payload": payload},
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    )
    return hashlib.blake2b(canonical.encode("utf-8"), digest_size=16).hexdigest()[:length]


def compute_derived_doc_id(
    parent_doc_id: str,
    op_id: str,
    gen: int,
    variant_idx: int = 0,
    length: int = 16,
) -> str:
    """Compute a deterministic document ID for generated/derived records."""
    raw = f"{parent_doc_id}|{op_id}|{gen}|{variant_idx}".encode("utf-8")
    return hashlib.blake2b(raw, digest_size=16).hexdigest()[:length]


def stable_uniform(doc_id: str, stage_key: str, gen: int = 0, seed: int = 42) -> float:
    """Order-independent stateless hash RNG returning a float in [0.0, 1.0)."""
    raw = f"{seed}|{gen}|{stage_key}|{doc_id}".encode("utf-8")
    digest = hashlib.blake2b(raw, digest_size=8).digest()
    value = struct.unpack(">Q", digest)[0]
    return value / float(1 << 64)


def ensure_envelope(
    record: Mapping[str, Any],
    modality: str = "pretrain",
    source: str = "unknown",
    gen: int = 0,
) -> Dict[str, Any]:
    """Normalize a raw mapping into the unified Data RSI record envelope without mutating input."""
    rec = copy.deepcopy(dict(record))
    if "payload" in rec and isinstance(rec["payload"], dict):
        payload = rec["payload"]
    else:
        payload = {k: v for k, v in rec.items() if k not in ENVELOPE_SYSTEM_KEYS}
        for key in list(payload.keys()):
            rec.pop(key, None)

    rec_modality = str(rec.get("modality") or modality)
    rec_source = str(rec.get("source") or source)
    rec_gen = int(rec.get("gen", gen))
    doc_id = str(rec.get("doc_id") or compute_doc_id(payload, modality=rec_modality, source=rec_source))
    group_id = str(rec.get("group_id") or doc_id)
    meta = dict(rec.get("meta") or {})
    lineage = dict(
        rec.get("lineage")
        or {
            "root_id": doc_id,
            "parent_ids": [],
            "origin_gen": rec_gen,
            "synthetic": False,
        }
    )
    return {
        "doc_id": doc_id,
        "group_id": group_id,
        "modality": rec_modality,
        "source": rec_source,
        "gen": rec_gen,
        "lineage": lineage,
        "meta": meta,
        "payload": payload,
    }


@dataclass
class BaseOpParams:
    """Base dataclass for operator-specific parameters."""

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Optional[Mapping[str, Any]] = None) -> BaseOpParams:
        if not data:
            return cls()
        allowed = set(cls.__dataclass_fields__.keys())
        unknown = sorted(set(data.keys()) - allowed)
        if unknown:
            raise ValueError(f"Unknown parameter(s) for {cls.__name__}: {', '.join(unknown)}")
        return cls(**dict(data))


@dataclass
class StageStats:
    """Structured execution metrics collected for a single pipeline step."""

    step_id: str
    stage: str
    op: str
    in_records: int = 0
    out_records: int = 0
    dropped_records: int = 0
    error_records: int = 0
    seconds: float = 0.0
    counters: Dict[str, int] = field(default_factory=dict)
    metrics: Dict[str, float] = field(default_factory=dict)

    def inc(self, key: str, delta: int = 1) -> None:
        self.counters[key] = self.counters.get(key, 0) + delta

    def observe(self, key: str, value: float) -> None:
        self.metrics[key] = float(value)

    def merge(self, other: StageStats) -> None:
        self.in_records += other.in_records
        self.out_records += other.out_records
        self.dropped_records += other.dropped_records
        self.error_records += other.error_records
        self.seconds += other.seconds
        for k, v in other.counters.items():
            self.counters[k] = self.counters.get(k, 0) + v
        self.metrics.update(other.metrics)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class OpContext:
    """Runtime context passed into every Data RSI operator."""

    step_id: str
    stage: str
    modality: str
    gen: int = 0
    seed: int = 42
    stats: StageStats = field(default_factory=lambda: StageStats(step_id="", stage="", op=""))
    llm_clients: Dict[str, Any] = field(default_factory=dict)
    paths: Dict[str, str] = field(default_factory=dict)
    extra: Dict[str, Any] = field(default_factory=dict)

    def get_llm_client(self, endpoint_name: str) -> Any:
        if endpoint_name not in self.llm_clients:
            raise KeyError(f"LLM endpoint '{endpoint_name}' is not configured in OpContext.")
        return self.llm_clients[endpoint_name]

    def uniform(self, doc_id: str, salt: str = "") -> float:
        stage_key = f"{self.stage}:{self.step_id}:{salt}" if salt else f"{self.stage}:{self.step_id}"
        return stable_uniform(doc_id=doc_id, stage_key=stage_key, gen=self.gen, seed=self.seed)


class BaseDataOp(ABC):
    """Common base class for all Data RSI operators."""

    stage: str = ""
    modality: str = ""
    name: str = ""
    params_cls: type[BaseOpParams] = BaseOpParams

    def __init__(self, params: Optional[Any] = None) -> None:
        if params is None:
            self.params = self.params_cls()
        elif isinstance(params, self.params_cls):
            self.params = params
        elif isinstance(params, Mapping):
            self.params = self.params_cls.from_dict(params)
        else:
            raise TypeError(f"Expected {self.params_cls.__name__} or dict, got {type(params).__name__}")

    def setup(self, ctx: OpContext) -> None:
        """Optional lifecycle hook invoked once before processing."""

    def teardown(self, ctx: OpContext) -> None:
        """Optional lifecycle hook invoked once after processing."""


class RecordOp(BaseDataOp):
    """Stateless 1-to-0/1/N record-level operator."""

    @abstractmethod
    def process_record(self, record: Dict[str, Any], ctx: OpContext) -> Iterable[Dict[str, Any]]:
        """Process a single record and yield zero, one, or multiple output records."""


class BatchOp(BaseDataOp):
    """Stateful batch-oriented operator (e.g. GPU scorer or batched LLM calls)."""

    batch_size: int = 32
    num_gpus: float = 0.0
    concurrency: int = 1

    @abstractmethod
    def process_batch(self, batch: Sequence[Dict[str, Any]], ctx: OpContext) -> List[Dict[str, Any]]:
        """Process a batch of records and return output records."""


class StreamOp(BaseDataOp):
    """Shard/window streaming operator (e.g. packing or bounded local dedup)."""

    @abstractmethod
    def process_stream(self, records: Iterator[Dict[str, Any]], ctx: OpContext) -> Iterator[Dict[str, Any]]:
        """Consume a record iterator and yield transformed records."""


class GlobalOp(BaseDataOp):
    """Dataset-global operator (e.g. global stats, sorting, or sampling plan)."""

    @abstractmethod
    def process_dataset(self, records: List[Dict[str, Any]], ctx: OpContext) -> List[Dict[str, Any]]:
        """Process a full dataset materialization (or handle in distributed backends)."""


__all__ = [
    "STAGES",
    "MODALITIES",
    "ENVELOPE_SYSTEM_KEYS",
    "compute_doc_id",
    "compute_derived_doc_id",
    "stable_uniform",
    "ensure_envelope",
    "BaseOpParams",
    "StageStats",
    "OpContext",
    "BaseDataOp",
    "RecordOp",
    "BatchOp",
    "StreamOp",
    "GlobalOp",
]
