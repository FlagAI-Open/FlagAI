"""Contract tests across the entire 6-stage x 3-modality built-in operator matrix."""

from __future__ import annotations

import copy
from typing import Any, Dict, List

import pytest

from flagai.rsi.data import (
    CONFIG_DIR,
    MODALITIES,
    REGISTRY,
    STAGES,
    DataPipeline,
    StepConfig,
    load_config,
)


ALL_SPECS = REGISTRY.list_specs()


def test_six_by_three_matrix_complete():
    covered = {(spec.stage, spec.modality) for spec in ALL_SPECS}
    expected = {(stage, modality) for stage in STAGES for modality in MODALITIES}
    assert expected.issubset(covered), f"Missing matrix cells: {expected - covered}"


@pytest.mark.parametrize("spec", ALL_SPECS, ids=lambda s: s.qualified_name)
def test_operator_common_contracts(spec, pretrain_records, instruct_records, multimodal_records, fake_llm):
    sample_map: Dict[str, List[Dict[str, Any]]] = {
        "pretrain": pretrain_records,
        "instruct": instruct_records,
        "multimodal": multimodal_records,
    }
    raw_inputs = sample_map[spec.modality]
    snapshot_before = copy.deepcopy(raw_inputs)

    # 1. Config params round-trip
    op_cls = REGISTRY.get(spec.qualified_name)
    default_params = op_cls.params_cls()
    rebuilt_params = op_cls.params_cls.from_dict(default_params.to_dict())
    assert rebuilt_params.to_dict() == default_params.to_dict()

    step = StepConfig(id=f"test_{spec.name}", stage=spec.stage, op=f"{spec.modality}.{spec.name}")
    pipe = DataPipeline(
        steps=[step],
        modality=spec.modality,
        seed=123,
        gen=1,
        llm_clients={"generator": fake_llm},
    )

    # 2. Empty input never crashes
    empty_res = pipe.run([])
    assert empty_res.records == []
    assert empty_res.stage_stats[0].in_records == 0

    # 3. Deterministic output & zero in-place input mutation
    res1 = pipe.run(raw_inputs)
    res2 = pipe.run(raw_inputs)
    assert raw_inputs == snapshot_before
    assert res1.records == res2.records
    assert res1.stage_stats[0].in_records == len(raw_inputs)
    assert res1.stage_stats[0].error_records == 0


@pytest.mark.parametrize("modality", MODALITIES)
def test_modality_presets_run_end_to_end(modality, pretrain_records, instruct_records, multimodal_records, fake_llm):
    sample_map = {
        "pretrain": pretrain_records,
        "instruct": instruct_records,
        "multimodal": multimodal_records,
    }
    cfg = load_config(CONFIG_DIR / "presets" / f"{modality}.yaml", environ={}, validate_ops=True)
    pipe = DataPipeline.from_config(cfg, gen=1, llm_clients={"generator": fake_llm})
    res = pipe.run(sample_map[modality])
    assert len(res.records) >= 1
    assert len(res.stage_stats) == 5  # generate step is disabled by default in presets
    assert all(s.error_records == 0 for s in res.stage_stats)
