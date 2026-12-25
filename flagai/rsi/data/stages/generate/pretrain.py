"""Pretrain synthetic generation operators."""

from __future__ import annotations

import copy
from dataclasses import dataclass
from typing import Any, Dict, Iterable, Optional

from ...core.operator import BaseOpParams, OpContext, RecordOp, compute_derived_doc_id
from ...core.registry import register_op


@dataclass
class PretrainTemplateAugmentParams(BaseOpParams):
    text_key: str = "text"
    endpoint: Optional[str] = None
    keep_original: bool = True


@register_op("generate", "pretrain", "template_augment", description="Synthesize augmented pretrain passages.")
class PretrainTemplateAugmentOp(RecordOp):
    """Generate derived pretrain samples via an injected LLM endpoint or deterministic fallback."""

    params_cls = PretrainTemplateAugmentParams

    def process_record(self, record: Dict[str, Any], ctx: OpContext) -> Iterable[Dict[str, Any]]:
        outputs = [record] if self.params.keep_original else []
        text = str(record["payload"].get(self.params.text_key, ""))
        if not text:
            return outputs

        if self.params.endpoint:
            client = ctx.get_llm_client(self.params.endpoint)
            generated_text = client.complete(f"Summarize and expand:\n{text}").text.strip()
        else:
            generated_text = f"Summary: {text}"

        derived = copy.deepcopy(record)
        derived_id = compute_derived_doc_id(record["doc_id"], ctx.step_id, ctx.gen, variant_idx=0)
        derived["doc_id"] = derived_id
        derived["gen"] = ctx.gen
        derived["payload"][self.params.text_key] = generated_text
        derived["lineage"] = {
            "root_id": record["lineage"].get("root_id", record["doc_id"]),
            "parent_ids": [record["doc_id"]],
            "origin_gen": ctx.gen,
            "synthetic": True,
        }
        ctx.stats.inc("generated")
        outputs.append(derived)
        return outputs
