"""Pretrain data modeling / deterministic ordering operators."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List

from ...core.operator import BaseOpParams, GlobalOp, OpContext
from ...core.registry import register_op


@dataclass
class PretrainDeterministicShuffleParams(BaseOpParams):
    salt: str = "shuffle"


@register_op("model", "pretrain", "deterministic_shuffle", description="Order-independent deterministic shuffle.")
class PretrainDeterministicShuffleOp(GlobalOp):
    """Deterministically order pretrain records by stateless hash key for reproducible packing."""

    params_cls = PretrainDeterministicShuffleParams

    def process_dataset(self, records: List[Dict[str, Any]], ctx: OpContext) -> List[Dict[str, Any]]:
        return sorted(records, key=lambda r: (ctx.uniform(r["doc_id"], salt=self.params.salt), r["doc_id"]))
