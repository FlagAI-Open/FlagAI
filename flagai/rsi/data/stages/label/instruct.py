"""Instruct auto-labeling operators."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Iterable

from ...core.operator import BaseOpParams, OpContext, RecordOp
from ...core.registry import register_op


@dataclass
class InstructTurnTaggerParams(BaseOpParams):
    messages_key: str = "messages"


@register_op("label", "instruct", "turn_tagger", description="Annotate conversation turn count and total length.")
class InstructTurnTaggerOp(RecordOp):
    """Tag instruct records with conversation turn count and character length."""

    params_cls = InstructTurnTaggerParams

    def process_record(self, record: Dict[str, Any], ctx: OpContext) -> Iterable[Dict[str, Any]]:
        messages = record["payload"].get(self.params.messages_key) or []
        total_chars = sum(len(str(m.get("content", ""))) for m in messages if isinstance(m, dict))
        record["meta"]["num_turns"] = len(messages)
        record["meta"]["char_len"] = total_chars
        ctx.stats.inc("labeled")
        return [record]
