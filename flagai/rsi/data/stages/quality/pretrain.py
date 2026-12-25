"""Pretrain quality evaluation operators."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Sequence

from ...core.operator import BaseOpParams, BatchOp, OpContext
from ...core.registry import register_op


@dataclass
class PretrainLengthScorerParams(BaseOpParams):
    text_key: str = "text"
    target_chars: int = 200
    output_key: str = "quality_score"


@register_op("quality", "pretrain", "length_scorer", description="Compute normalized length-based quality proxy.")
class PretrainLengthScorerOp(BatchOp):
    """Assign a bounded [0, 1] quality proxy score to pretrain documents in batches."""

    params_cls = PretrainLengthScorerParams
    batch_size = 32

    def process_batch(self, batch: Sequence[Dict[str, Any]], ctx: OpContext) -> List[Dict[str, Any]]:
        target = max(1, self.params.target_chars)
        scores: List[float] = []
        out: List[Dict[str, Any]] = []
        for rec in batch:
            text = str(rec["payload"].get(self.params.text_key, ""))
            score = round(min(1.0, len(text) / float(target)), 4)
            rec["meta"][self.params.output_key] = score
            scores.append(score)
            out.append(rec)
        if scores:
            ctx.stats.observe("mean_quality_score", round(sum(scores) / len(scores), 4))
        return out
