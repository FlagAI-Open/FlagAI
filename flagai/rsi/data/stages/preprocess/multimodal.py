"""Multimodal preprocessing operators."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Iterable, List

from ...core.operator import BaseOpParams, OpContext, RecordOp
from ...core.registry import register_op


@dataclass
class MultimodalMediaRefCleanParams(BaseOpParams):
    media_key: str = "media"
    require_media: bool = True


@register_op("preprocess", "multimodal", "media_ref_clean", description="Validate metadata-only media references.")
class MultimodalMediaRefCleanOp(RecordOp):
    """Ensure multimodal records store lightweight URI metadata rather than raw bytes."""

    params_cls = MultimodalMediaRefCleanParams

    def process_record(self, record: Dict[str, Any], ctx: OpContext) -> Iterable[Dict[str, Any]]:
        payload = record["payload"]
        media = payload.get(self.params.media_key)
        if not isinstance(media, list):
            media = []
        cleaned: List[Dict[str, Any]] = []
        for item in media:
            if isinstance(item, str) and item.strip():
                cleaned.append({"uri": item.strip()})
            elif isinstance(item, dict) and item.get("uri"):
                entry = {k: v for k, v in item.items() if k != "bytes"}
                cleaned.append(entry)
        if self.params.require_media and not cleaned:
            ctx.stats.inc("dropped_missing_media")
            return []
        payload[self.params.media_key] = cleaned
        return [record]
