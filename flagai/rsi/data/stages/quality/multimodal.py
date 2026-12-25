"""Multimodal quality evaluation operators."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Sequence

from ...core.operator import BaseOpParams, BatchOp, OpContext
from ...core.registry import register_op


@dataclass
class MultimodalAlignmentScorerParams(BaseOpParams):
    media_key: str = "media"
    text_key: str = "text"
    output_key: str = "alignment_score"


@register_op("quality", "multimodal", "alignment_scorer", description="Compute lightweight media-text presence proxy.")
class MultimodalAlignmentScorerOp(BatchOp):
    """Assign a bounded [0, 1] alignment proxy score based on media and text availability."""

    params_cls = MultimodalAlignmentScorerParams
    batch_size = 32

    def process_batch(self, batch: Sequence[Dict[str, Any]], ctx: OpContext) -> List[Dict[str, Any]]:
        scores: List[float] = []
        out: List[Dict[str, Any]] = []
        for rec in batch:
            has_media = bool(rec["payload"].get(self.params.media_key))
            has_text = bool(str(rec["payload"].get(self.params.text_key, "")).strip())
            score = 1.0 if (has_media and has_text) else (0.5 if (has_media or has_text) else 0.0)
            rec["meta"][self.params.output_key] = score
            scores.append(score)
            out.append(rec)
        if scores:
            ctx.stats.observe("mean_alignment_score", round(sum(scores) / len(scores), 4))
        return out
