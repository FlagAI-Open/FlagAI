"""Multimodal QA synthesis operators."""

from __future__ import annotations

import copy
from dataclasses import dataclass
from typing import Any, Dict, Iterable, Optional

from ...core.operator import BaseOpParams, OpContext, RecordOp, compute_derived_doc_id
from ...core.registry import register_op


@dataclass
class MultimodalQASynthesizeParams(BaseOpParams):
    media_key: str = "media"
    endpoint: Optional[str] = None
    keep_original: bool = True


@register_op("generate", "multimodal", "qa_synthesize", description="Synthesize multimodal QA pairs with lineage.")
class MultimodalQASynthesizeOp(RecordOp):
    """Generate a derived multimodal QA record referencing existing MediaRef metadata."""

    params_cls = MultimodalQASynthesizeParams

    def process_record(self, record: Dict[str, Any], ctx: OpContext) -> Iterable[Dict[str, Any]]:
        outputs = [record] if self.params.keep_original else []
        media = record["payload"].get(self.params.media_key) or []
        if not media:
            return outputs

        uri = str(media[0].get("uri", "")) if isinstance(media[0], dict) else str(media[0])
        if self.params.endpoint:
            client = ctx.get_llm_client(self.params.endpoint)
            qa_text = client.complete(f"Generate a visual QA for {uri}").text.strip()
        else:
            qa_text = f"Describe the content at {uri}."

        derived = copy.deepcopy(record)
        derived["doc_id"] = compute_derived_doc_id(record["doc_id"], ctx.step_id, ctx.gen, variant_idx=0)
        derived["gen"] = ctx.gen
        derived["payload"]["question"] = qa_text
        derived["lineage"] = {
            "root_id": record["lineage"].get("root_id", record["doc_id"]),
            "parent_ids": [record["doc_id"]],
            "origin_gen": ctx.gen,
            "synthetic": True,
        }
        ctx.stats.inc("generated")
        outputs.append(derived)
        return outputs
