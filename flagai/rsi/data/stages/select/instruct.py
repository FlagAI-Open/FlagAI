"""Instruct selection operators."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Iterable

from ...core.operator import BaseOpParams, OpContext, RecordOp
from ...core.registry import register_op


@dataclass
class InstructDifficultyFilterParams(BaseOpParams):
    score_key: str = "difficulty_score"
    min_score: float = 0.0
    sample_rate: float = 1.0


@register_op("select", "instruct", "difficulty_filter", description="Filter instruct records by difficulty score.")
class InstructDifficultyFilterOp(RecordOp):
    """Filter instruct samples by difficulty/quality score with deterministic sampling."""

    params_cls = InstructDifficultyFilterParams

    def process_record(self, record: Dict[str, Any], ctx: OpContext) -> Iterable[Dict[str, Any]]:
        score = float(record["meta"].get(self.params.score_key, 1.0))
        if score < self.params.min_score:
            ctx.stats.inc("dropped_low_difficulty")
            return []
        if self.params.sample_rate < 1.0 and ctx.uniform(record["doc_id"], salt="sample") > self.params.sample_rate:
            ctx.stats.inc("dropped_sampled_out")
            return []
        return [record]
