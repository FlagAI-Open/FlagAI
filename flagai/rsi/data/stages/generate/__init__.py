"""Generate stage operators (pretrain, instruct, multimodal)."""

from __future__ import annotations

from .instruct import InstructEvolRewriteOp, InstructEvolRewriteParams
from .multimodal import MultimodalQASynthesizeOp, MultimodalQASynthesizeParams
from .pretrain import PretrainTemplateAugmentOp, PretrainTemplateAugmentParams


__all__ = [
    "PretrainTemplateAugmentParams",
    "PretrainTemplateAugmentOp",
    "InstructEvolRewriteParams",
    "InstructEvolRewriteOp",
    "MultimodalQASynthesizeParams",
    "MultimodalQASynthesizeOp",
]
