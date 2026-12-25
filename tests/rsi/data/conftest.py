"""Shared offline fixtures for FlagAI Data RSI unit and contract tests."""

from __future__ import annotations

from typing import Any, Dict, List

import pytest

from flagai.rsi.data import FakeLLMClient


@pytest.fixture
def pretrain_records() -> List[Dict[str, Any]]:
    return [
        {"text": "FlagAI supports modular recursive self-improvement for sub-10B models.", "meta": {"tag": "a"}},
        {"text": "Data quality, mixture optimization, and synthesis form a closed feedback loop.", "meta": {"tag": "b"}},
        {"text": "Short", "meta": {"tag": "c"}},
    ]


@pytest.fixture
def instruct_records() -> List[Dict[str, Any]]:
    return [
        {
            "messages": [
                {"role": "user", "content": "Explain recursive self-improvement in one sentence."},
                {"role": "assistant", "content": "RSI iteratively improves both artifacts and the research policy."},
            ],
            "meta": {"keep_me": 1},
        },
        {
            "messages": [
                {"from": "human", "value": "What is a DataPlan?"},
                {"from": "gpt", "value": "A bounded per-generation patch over pipeline steps."},
            ],
            "meta": {"keep_me": 2},
        },
    ]


@pytest.fixture
def multimodal_records() -> List[Dict[str, Any]]:
    return [
        {
            "text": "A chart comparing model loss across generations.",
            "media": [{"uri": "logical://mm_root/shard_0001.tar#offset=0&size=128", "sha256": "abc123"}],
            "meta": {"source_tag": "mm1"},
        },
        {
            "text": "Diagram of data-model-infra joint optimization.",
            "media": [{"uri": "logical://mm_root/shard_0000.tar#offset=64&size=256", "sha256": "def456"}],
            "meta": {"source_tag": "mm2"},
        },
    ]


@pytest.fixture
def fake_llm() -> FakeLLMClient:
    return FakeLLMClient(handler=lambda prompt, _sys: f"MOCK_OUT: {prompt[:40]}")
