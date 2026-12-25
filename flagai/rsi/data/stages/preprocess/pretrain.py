"""Pretrain preprocessing operators."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Dict, Iterable

from ...core.operator import BaseOpParams, OpContext, RecordOp
from ...core.registry import register_op


_WHITESPACE_RE = re.compile(r"[ \t]+")


@dataclass
class PretrainBasicCleanParams(BaseOpParams):
    text_key: str = "text"
    min_chars: int = 1
    normalize_whitespace: bool = True


@register_op("preprocess", "pretrain", "basic_clean", description="Normalize whitespace and filter short text.")
class PretrainBasicCleanOp(RecordOp):
    """Clean whitespace and drop empty or too-short pretrain documents."""

    params_cls = PretrainBasicCleanParams

    def process_record(self, record: Dict[str, Any], ctx: OpContext) -> Iterable[Dict[str, Any]]:
        payload = record["payload"]
        raw_text = str(payload.get(self.params.text_key, ""))
        text = _WHITESPACE_RE.sub(" ", raw_text).strip() if self.params.normalize_whitespace else raw_text.strip()
        if len(text) < self.params.min_chars:
            ctx.stats.inc("dropped_short_text")
            return []
        payload[self.params.text_key] = text
        return [record]
