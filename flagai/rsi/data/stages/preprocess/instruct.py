"""Instruct preprocessing operators."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Iterable, List

from ...core.operator import BaseOpParams, OpContext, RecordOp
from ...core.registry import register_op


@dataclass
class InstructConversationCleanParams(BaseOpParams):
    messages_key: str = "messages"
    min_turns: int = 1


@register_op("preprocess", "instruct", "conversation_clean", description="Normalize and validate instruction dialogs.")
class InstructConversationCleanOp(RecordOp):
    """Strip empty turns and enforce minimum turn count for instruct conversations."""

    params_cls = InstructConversationCleanParams

    def process_record(self, record: Dict[str, Any], ctx: OpContext) -> Iterable[Dict[str, Any]]:
        payload = record["payload"]
        raw_msgs = payload.get(self.params.messages_key)
        if not isinstance(raw_msgs, list):
            ctx.stats.inc("dropped_invalid_messages")
            return []
        cleaned: List[Dict[str, str]] = []
        for turn in raw_msgs:
            if not isinstance(turn, dict):
                continue
            role = str(turn.get("role") or turn.get("from") or "").strip()
            content = str(turn.get("content") or turn.get("value") or "").strip()
            if role and content:
                cleaned.append({"role": role, "content": content})
        if len(cleaned) < self.params.min_turns:
            ctx.stats.inc("dropped_few_turns")
            return []
        payload[self.params.messages_key] = cleaned
        return [record]
