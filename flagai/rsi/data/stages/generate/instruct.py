"""Instruct synthetic generation / evolution operators."""

from __future__ import annotations

import copy
from dataclasses import dataclass
from typing import Any, Dict, Iterable, Optional

from ...core.operator import BaseOpParams, OpContext, RecordOp, compute_derived_doc_id
from ...core.registry import register_op


@dataclass
class InstructEvolRewriteParams(BaseOpParams):
    messages_key: str = "messages"
    endpoint: Optional[str] = None
    strategy: str = "reasoning"
    keep_original: bool = True


@register_op("generate", "instruct", "evol_rewrite", description="Evolve instruction turns with lineage tracking.")
class InstructEvolRewriteOp(RecordOp):
    """Create an evolved instruction variant using an injected LLM client or deterministic template."""

    params_cls = InstructEvolRewriteParams

    def process_record(self, record: Dict[str, Any], ctx: OpContext) -> Iterable[Dict[str, Any]]:
        outputs = [record] if self.params.keep_original else []
        messages = record["payload"].get(self.params.messages_key) or []
        if not messages:
            return outputs

        first_content = str(messages[0].get("content", ""))
        if self.params.endpoint:
            client = ctx.get_llm_client(self.params.endpoint)
            evolved = client.complete(f"Evolve ({self.params.strategy}): {first_content}").text.strip()
        else:
            evolved = f"[{self.params.strategy}] {first_content}"

        derived = copy.deepcopy(record)
        derived["doc_id"] = compute_derived_doc_id(record["doc_id"], ctx.step_id, ctx.gen, variant_idx=0)
        derived["gen"] = ctx.gen
        derived["payload"][self.params.messages_key][0]["content"] = evolved
        derived["lineage"] = {
            "root_id": record["lineage"].get("root_id", record["doc_id"]),
            "parent_ids": [record["doc_id"]],
            "origin_gen": ctx.gen,
            "synthetic": True,
        }
        ctx.stats.inc("generated")
        outputs.append(derived)
        return outputs
