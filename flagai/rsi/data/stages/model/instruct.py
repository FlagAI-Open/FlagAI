"""Instruct curriculum modeling operators."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List

from ...core.operator import BaseOpParams, GlobalOp, OpContext
from ...core.registry import register_op


@dataclass
class InstructCurriculumSortParams(BaseOpParams):
    score_key: str = "char_len"
    descending: bool = False


@register_op("model", "instruct", "curriculum_sort", description="Order instruct records into a curriculum.")
class InstructCurriculumSortOp(GlobalOp):
    """Sort instruct records deterministically by a curriculum metric."""

    params_cls = InstructCurriculumSortParams

    def process_dataset(self, records: List[Dict[str, Any]], ctx: OpContext) -> List[Dict[str, Any]]:
        return sorted(
            records,
            key=lambda r: (float(r["meta"].get(self.params.score_key, 0.0)), r["doc_id"]),
            reverse=self.params.descending,
        )
