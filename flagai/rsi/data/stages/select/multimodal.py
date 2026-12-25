"""Multimodal selection operators."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Iterable

from ...core.operator import BaseOpParams, OpContext, RecordOp
from ...core.registry import register_op


@dataclass
class MultimodalMediaFilterParams(BaseOpParams):
    score_key: str = "alignment_score"
    min_score: float = 0.0
    sample_rate: float = 1.0


@register_op("select", "multimodal", "media_filter", description="Filter multimodal samples by alignment score.")
class MultimodalMediaFilterOp(RecordOp):
    """Filter multimodal samples by score threshold and deterministic sampling."""

    params_cls = MultimodalMediaFilterParams

    def process_record(self, record: Dict[str, Any], ctx: OpContext) -> Iterable[Dict[str, Any]]:
        score = float(record["meta"].get(self.params.score_key, 1.0))
        if score < self.params.min_score:
            ctx.stats.inc("dropped_low_alignment")
            return []
        if self.params.sample_rate < 1.0 and ctx.uniform(record["doc_id"], salt="sample") > self.params.sample_rate:
            ctx.stats.inc("dropped_sampled_out")
            return []
        return [record]
