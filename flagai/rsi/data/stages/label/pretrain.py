"""Pretrain auto-labeling operators."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Iterable

from ...core.operator import BaseOpParams, OpContext, RecordOp
from ...core.registry import register_op


@dataclass
class PretrainHeuristicTaggerParams(BaseOpParams):
    text_key: str = "text"
    default_domain: str = "general"


@register_op("label", "pretrain", "heuristic_tagger", description="Attach lightweight length and domain tags.")
class PretrainHeuristicTaggerOp(RecordOp):
    """Annotate pretrain records with character count and fallback domain label."""

    params_cls = PretrainHeuristicTaggerParams

    def process_record(self, record: Dict[str, Any], ctx: OpContext) -> Iterable[Dict[str, Any]]:
        text = str(record["payload"].get(self.params.text_key, ""))
        record["meta"]["char_len"] = len(text)
        record["meta"].setdefault("domain", self.params.default_domain)
        ctx.stats.inc("labeled")
        return [record]
