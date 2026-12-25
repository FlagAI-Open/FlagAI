"""Tests for core operator types, DataPipeline execution, DLQ, IO, and determinism."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, Iterator, List

import pytest

from flagai.rsi.data import (
    BaseOpParams,
    DataPipeline,
    MediaRef,
    OpContext,
    OperatorRegistry,
    OptionalDependencyError,
    PipelineErrorRateExceeded,
    RecordOp,
    StepConfig,
    StreamOp,
    compute_doc_id,
    read_jsonl,
    require_optional,
    stable_uniform,
    write_jsonl_atomic,
)


@dataclass
class _ExplodeParams(BaseOpParams):
    fail_substring: str = "BOOM"


class _ExplodeOp(RecordOp):
    params_cls = _ExplodeParams

    def process_record(self, record: Dict[str, Any], ctx: OpContext) -> Iterable[Dict[str, Any]]:
        if self.params.fail_substring in str(record["payload"].get("text", "")):
            raise RuntimeError("boom record")
        return [record]


class _WindowCapStreamOp(StreamOp):
    def process_stream(self, records: Iterator[Dict[str, Any]], ctx: OpContext) -> Iterator[Dict[str, Any]]:
        for idx, rec in enumerate(records):
            rec["meta"]["stream_idx"] = idx
            yield rec


def test_deterministic_doc_id_and_hash_rng():
    id1 = compute_doc_id({"text": "hello"}, modality="pretrain", source="cci")
    id2 = compute_doc_id({"text": "hello"}, modality="pretrain", source="cci")
    id3 = compute_doc_id({"text": "world"}, modality="pretrain", source="cci")
    assert id1 == id2 and id1 != id3

    u1 = stable_uniform(id1, "select:s1", gen=1, seed=42)
    u2 = stable_uniform(id1, "select:s1", gen=1, seed=42)
    u3 = stable_uniform(id1, "select:s1", gen=2, seed=42)
    assert 0.0 <= u1 < 1.0
    assert u1 == u2 and u1 != u3


def test_atomic_jsonl_io_and_mediaref(tmp_path: Path):
    out_file = tmp_path / "shard_000000.jsonl"
    rows = [{"doc_id": "a", "text": "alpha"}, {"doc_id": "b", "text": "beta"}]
    assert write_jsonl_atomic(rows, out_file) == 2
    assert list(read_jsonl(out_file)) == rows

    ref = MediaRef(uri="logical://mm_root/0001.tar#offset=12&size=34", sha256="deadbeef")
    resolved = ref.resolve_path({"mm_root": "/mnt/datasets/mm"})
    assert resolved == Path("/mnt/datasets/mm/0001.tar")


def test_pipeline_stream_op_dlq_and_circuit_breaker(tmp_path: Path):
    reg = OperatorRegistry()
    reg.register("preprocess", "pretrain", "explode", _ExplodeOp)
    reg.register("model", "pretrain", "window_cap", _WindowCapStreamOp)

    steps = [
        StepConfig(id="s1", stage="preprocess", op="pretrain.explode"),
        StepConfig(id="s2", stage="model", op="pretrain.window_cap"),
    ]
    pipe = DataPipeline(steps=steps, modality="pretrain", max_error_rate=0.5, registry=reg)
    res = pipe.run([{"text": "ok-1"}, {"text": "BOOM"}, {"text": "ok-2"}])
    assert len(res.records) == 2
    assert len(res.dlq_records) == 1
    assert res.stage_stats[0].error_records == 1
    assert res.records[1]["meta"]["stream_idx"] == 1

    stats_path = res.save_stats(tmp_path / "pipeline_stats.json")
    stats_json = json.loads(stats_path.read_text(encoding="utf-8"))
    assert stats_json["total_out_records"] == 2
    assert stats_json["total_dlq_records"] == 1

    strict_pipe = DataPipeline(steps=steps, modality="pretrain", max_error_rate=0.1, registry=reg)
    with pytest.raises(PipelineErrorRateExceeded):
        strict_pipe.run([{"text": "ok-1"}, {"text": "BOOM"}])


def test_optional_dependency_helper():
    with pytest.raises(OptionalDependencyError, match="flagai\\[rsi-data-demo\\]"):
        require_optional("definitely_nonexistent_pkg_xyz", extra="rsi-data-demo", purpose="demo test")
