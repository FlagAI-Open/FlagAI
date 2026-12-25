"""Multimodal auto-labeling operators."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Iterable

from ...core.operator import BaseOpParams, OpContext, RecordOp
from ...core.registry import register_op


@dataclass
class MultimodalMediaTaggerParams(BaseOpParams):
    media_key: str = "media"


@register_op("label", "multimodal", "media_tagger", description="Annotate media count on multimodal records.")
class MultimodalMediaTaggerOp(RecordOp):
    """Tag multimodal records with media reference count."""

    params_cls = MultimodalMediaTaggerParams

    def process_record(self, record: Dict[str, Any], ctx: OpContext) -> Iterable[Dict[str, Any]]:
        media = record["payload"].get(self.params.media_key) or []
        record["meta"]["num_media"] = len(media) if isinstance(media, list) else 0
        ctx.stats.inc("labeled")
        return [record]
