"""Instruct quality evaluation operators."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Sequence

from ...core.operator import BaseOpParams, BatchOp, OpContext
from ...core.registry import register_op


@dataclass
class InstructResponseScorerParams(BaseOpParams):
    messages_key: str = "messages"
    target_chars: int = 120
    output_key: str = "quality_score"


@register_op("quality", "instruct", "response_scorer", description="Score instruct conversations by response completeness.")
class InstructResponseScorerOp(BatchOp):
    """Assign a bounded [0, 1] completeness proxy score to instruct conversations."""

    params_cls = InstructResponseScorerParams
    batch_size = 32

    def process_batch(self, batch: Sequence[Dict[str, Any]], ctx: OpContext) -> List[Dict[str, Any]]:
        target = max(1, self.params.target_chars)
        scores: List[float] = []
        out: List[Dict[str, Any]] = []
        for rec in batch:
            messages = rec["payload"].get(self.params.messages_key) or []
            total = sum(len(str(m.get("content", ""))) for m in messages if isinstance(m, dict))
            score = round(min(1.0, total / float(target)), 4)
            rec["meta"][self.params.output_key] = score
            scores.append(score)
            out.append(rec)
        if scores:
            ctx.stats.observe("mean_quality_score", round(sum(scores) / len(scores), 4))
        return out
