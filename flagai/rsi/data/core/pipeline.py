"""Declarative DataPipeline executor with local streaming, DLQ circuit breaker, and stats."""

from __future__ import annotations

import copy
import json
import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Union

from .compat import require_optional
from .config import RSIDataConfig, StepConfig
from .io import write_jsonl_atomic
from .operator import (
    BaseDataOp,
    BatchOp,
    GlobalOp,
    OpContext,
    RecordOp,
    StageStats,
    StreamOp,
    ensure_envelope,
)
from .registry import REGISTRY, OperatorRegistry


class PipelineErrorRateExceeded(RuntimeError):
    """Raised when record-level error rate exceeds pipeline.max_error_rate."""


@dataclass
class PipelineResult:
    """Outputs and structured observability artifacts from running a DataPipeline."""

    records: List[Dict[str, Any]]
    stage_stats: List[StageStats] = field(default_factory=list)
    dlq_records: List[Dict[str, Any]] = field(default_factory=list)

    def save_stats(self, path: Union[str, Path]) -> Path:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = target.with_suffix(target.suffix + ".tmp")
        payload = {
            "total_out_records": len(self.records),
            "total_dlq_records": len(self.dlq_records),
            "stages": [s.to_dict() for s in self.stage_stats],
        }
        with tmp_path.open("w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, indent=2)
        os.replace(tmp_path, target)
        return target

    def save_dlq(self, path: Union[str, Path]) -> int:
        return write_jsonl_atomic(self.dlq_records, path)


class DataPipeline:
    """Executes an ordered sequence of registered Data RSI operators."""

    def __init__(
        self,
        steps: List[StepConfig],
        modality: str = "pretrain",
        seed: int = 42,
        gen: int = 0,
        executor: str = "local",
        max_error_rate: float = 0.05,
        llm_clients: Optional[Dict[str, Any]] = None,
        paths: Optional[Dict[str, str]] = None,
        registry: Optional[OperatorRegistry] = None,
    ) -> None:
        self.steps = steps
        self.modality = modality
        self.seed = seed
        self.gen = gen
        self.executor = executor
        self.max_error_rate = max_error_rate
        self.llm_clients = dict(llm_clients or {})
        self.paths = dict(paths or {})
        self.registry = registry or REGISTRY

    @classmethod
    def from_config(
        cls,
        config: RSIDataConfig,
        gen: int = 0,
        llm_clients: Optional[Dict[str, Any]] = None,
        registry: Optional[OperatorRegistry] = None,
    ) -> DataPipeline:
        return cls(
            steps=list(config.pipeline.steps),
            modality=config.run.modality,
            seed=config.run.seed,
            gen=gen,
            executor=config.run.executor,
            max_error_rate=config.pipeline.max_error_rate,
            llm_clients=llm_clients,
            paths=config.paths.to_dict(),
            registry=registry,
        )

    def _instantiate_op(self, step: StepConfig) -> BaseDataOp:
        op_cls = self.registry.get(step.op, stage=step.stage, modality=self.modality)
        return op_cls(step.params)

    def _run_step_local(
        self,
        step: StepConfig,
        op: BaseDataOp,
        records: List[Dict[str, Any]],
        dlq: List[Dict[str, Any]],
    ) -> tuple[List[Dict[str, Any]], StageStats]:
        stats = StageStats(step_id=step.id, stage=step.stage, op=step.op, in_records=len(records))
        ctx = OpContext(
            step_id=step.id,
            stage=step.stage,
            modality=self.modality,
            gen=self.gen,
            seed=self.seed,
            stats=stats,
            llm_clients=self.llm_clients,
            paths=self.paths,
        )
        t0 = time.perf_counter()
        out: List[Dict[str, Any]] = []
        op.setup(ctx)
        try:
            if isinstance(op, RecordOp):
                for rec in records:
                    try:
                        produced = list(op.process_record(copy.deepcopy(rec), ctx))
                        out.extend(produced)
                    except Exception as exc:
                        stats.error_records += 1
                        dlq.append(
                            {
                                "step_id": step.id,
                                "stage": step.stage,
                                "op": step.op,
                                "doc_id": rec.get("doc_id", ""),
                                "error_type": type(exc).__name__,
                                "error": str(exc),
                            }
                        )
            elif isinstance(op, BatchOp):
                bs = max(1, int(op.batch_size))
                for start in range(0, len(records), bs):
                    chunk = [copy.deepcopy(r) for r in records[start : start + bs]]
                    out.extend(op.process_batch(chunk, ctx))
            elif isinstance(op, StreamOp):
                out.extend(op.process_stream((copy.deepcopy(r) for r in records), ctx))
            elif isinstance(op, GlobalOp):
                out = op.process_dataset([copy.deepcopy(r) for r in records], ctx)
            else:
                raise TypeError(f"Unsupported operator base type for '{step.op}': {type(op).__name__}")
        finally:
            op.teardown(ctx)

        stats.seconds = round(time.perf_counter() - t0, 6)
        stats.out_records = len(out)
        stats.dropped_records = max(0, stats.in_records - stats.out_records - stats.error_records)
        if stats.in_records > 0 and (stats.error_records / stats.in_records) > self.max_error_rate:
            raise PipelineErrorRateExceeded(
                f"Step '{step.id}' error rate {stats.error_records}/{stats.in_records} "
                f"exceeded max_error_rate={self.max_error_rate}."
            )
        return out, stats

    def run(self, records: Iterable[Mapping[str, Any]], source: str = "input") -> PipelineResult:
        """Execute enabled steps in order and return records, stage stats, and DLQ."""
        if self.executor == "ray":
            require_optional("ray", extra="rsi-data-distributed", purpose="running DataPipeline with executor='ray'")
            raise NotImplementedError("Ray executor backend is planned for a follow-up PR; use executor='local'.")

        current = [
            ensure_envelope(rec, modality=self.modality, source=source, gen=self.gen)
            for rec in records
        ]
        all_stats: List[StageStats] = []
        dlq: List[Dict[str, Any]] = []

        for step in self.steps:
            if not step.enabled:
                continue
            op = self._instantiate_op(step)
            current, step_stats = self._run_step_local(step, op, current, dlq)
            all_stats.append(step_stats)

        return PipelineResult(records=current, stage_stats=all_stats, dlq_records=dlq)


__all__ = ["PipelineErrorRateExceeded", "PipelineResult", "DataPipeline"]
