"""Tests for layered RSIDataConfig loading, validation, DataPlan patching, and snapshots."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from flagai.rsi.data import (
    CONFIG_DIR,
    ConfigError,
    DataPlan,
    load_config,
    redact_secrets,
    resolve_generation_config,
    save_resolved_snapshot,
)


def test_load_example_config_and_validate_ops():
    example = CONFIG_DIR / "rsi_data.example.yaml"
    cfg = load_config(example, environ={}, validate_ops=True)
    assert cfg.run.modality == "pretrain"
    assert cfg.run.executor == "local"
    assert cfg.paths.cache_dir == "./outputs/rsi/.cache"
    assert cfg.pipeline.input_path == "./data/raw/pretrain.jsonl"
    assert len(cfg.pipeline.steps) == 6


def test_six_layer_precedence_and_list_replace(tmp_path: Path):
    main_cfg = tmp_path / "rsi_data.yaml"
    main_cfg.write_text(
        yaml.safe_dump(
            {
                "schema_version": "1.0",
                "extends": "presets/pretrain.yaml",
                "paths": {"data_root": "${env:TEST_DATA_ROOT,/default/data}", "work_dir": "./work"},
                "run": {"name": "base_name", "seed": 7},
            }
        ),
        encoding="utf-8",
    )
    local_cfg = tmp_path / "rsi_data.local.yaml"
    local_cfg.write_text(
        yaml.safe_dump({"run": {"name": "local_name"}, "paths": {"work_dir": "/tmp/local_work"}}),
        encoding="utf-8",
    )

    cfg = load_config(
        main_cfg,
        cli_overrides=["run.seed=99"],
        environ={"TEST_DATA_ROOT": "/env/data", "RSI_WORKFLOW__MAX_GENERATIONS": "8"},
        validate_ops=True,
    )
    assert cfg.run.name == "local_name"
    assert cfg.run.seed == 99
    assert cfg.paths.data_root == "/env/data"
    assert cfg.paths.work_dir == "/tmp/local_work"
    assert cfg.workflow.max_generations == 8


def test_reject_unknown_key_and_plaintext_api_key(tmp_path: Path):
    bad_key_cfg = tmp_path / "bad_key.yaml"
    bad_key_cfg.write_text(yaml.safe_dump({"run": {"unknown_field": 1}}), encoding="utf-8")
    with pytest.raises(ConfigError, match="Unknown key"):
        load_config(bad_key_cfg, environ={})

    plaintext_cfg = tmp_path / "plaintext.yaml"
    plaintext_cfg.write_text(
        yaml.safe_dump(
            {
                "endpoints": {
                    "sup": {"provider": "openai_compat", "model": "gpt-4o", "api_key": "sk-secret"},
                }
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ConfigError, match="Plaintext 'api_key' is forbidden"):
        load_config(plaintext_cfg, environ={})


def test_dataplan_patching_and_search_space_enforcement():
    cfg = load_config(CONFIG_DIR / "rsi_data.example.yaml", environ={}, validate_ops=True)
    plan = DataPlan.from_dict(
        {
            "generation": 1,
            "parent_generation": 0,
            "rationale": "Raise min_score and enable synthetic augmentation.",
            "step_overrides": {
                "pretrain_select": {"params": {"min_score": 0.4, "sample_rate": 0.8}},
                "pretrain_generate": {"enabled": True},
            },
        }
    )
    resolved = resolve_generation_config(cfg, plan, validate_ops=True)
    steps = {s.id: s for s in resolved.pipeline.steps}
    assert steps["pretrain_select"].params["min_score"] == 0.4
    assert steps["pretrain_generate"].enabled is True
    # Original static config remains untouched
    orig_steps = {s.id: s for s in cfg.pipeline.steps}
    assert orig_steps["pretrain_generate"].enabled is False

    out_of_bounds = DataPlan.from_dict(
        {"generation": 2, "step_overrides": {"pretrain_select": {"params": {"min_score": 1.5}}}}
    )
    with pytest.raises(ConfigError, match="> max"):
        resolve_generation_config(cfg, out_of_bounds)

    disallowed_field = DataPlan.from_dict(
        {"generation": 2, "step_overrides": {"pretrain_preprocess": {"params": {"min_chars": 50}}}}
    )
    with pytest.raises(ConfigError, match="outside workflow.search_space"):
        resolve_generation_config(cfg, disallowed_field)


def test_snapshot_redaction_and_sha256(tmp_path: Path):
    cfg = load_config(CONFIG_DIR / "rsi_data.example.yaml", environ={}, validate_ops=True)
    snap_path, sha1 = save_resolved_snapshot(cfg, tmp_path / "gen_001" / "resolved_config.yaml")
    _, sha2 = save_resolved_snapshot(cfg, tmp_path / "gen_001" / "resolved_config_2.yaml")
    assert snap_path.exists()
    assert sha1 == sha2
    loaded = yaml.safe_load(snap_path.read_text(encoding="utf-8"))
    assert loaded["snapshot_sha256"] == sha1
    assert loaded["endpoints"]["supervisor"]["api_key_env"] == "RSI_LLM_API_KEY"

    masked = redact_secrets({"api_key": "secret", "api_key_env": "MY_ENV", "nested": {"access_token": "tok"}})
    assert masked["api_key"] == "***"
    assert masked["api_key_env"] == "MY_ENV"
    assert masked["nested"]["access_token"] == "***"
