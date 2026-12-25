"""Multimodal manifest ordering operators."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List

from ...core.operator import BaseOpParams, GlobalOp, OpContext
from ...core.registry import register_op


@dataclass
class MultimodalManifestOrderParams(BaseOpParams):
    media_key: str = "media"


@register_op("model", "multimodal", "manifest_order", description="Group multimodal records by media URI locality.")
class MultimodalManifestOrderOp(GlobalOp):
    """Sort multimodal records by primary media URI prefix for sequential tar/storage locality."""

    params_cls = MultimodalManifestOrderParams

    def process_dataset(self, records: List[Dict[str, Any]], ctx: OpContext) -> List[Dict[str, Any]]:
        def _uri_key(rec: Dict[str, Any]) -> tuple[str, str]:
            media = rec["payload"].get(self.params.media_key) or []
            uri = str(media[0].get("uri", "")) if media and isinstance(media[0], dict) else ""
            return (uri.split("#", 1)[0], rec["doc_id"])

        return sorted(records, key=_uri_key)
