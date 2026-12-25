# RSI Data (`flagai.rsi.data`)

Modular 6-stage × 3-modality data operator framework and layered configuration system for FlagAI Recursive Self-Improvement (RSI).

- `core/` — shared infrastructure: operator protocols (`RecordOp`, `BatchOp`, `StreamOp`, `GlobalOp`), `(stage, modality, name)` registry, layered YAML configuration & `DataPlan` patching, atomic IO, DLQ + stats `DataPipeline`, and stdlib LLM clients.
- `configs/` — unified configuration template (`rsi_data.example.yaml`) and modality presets (`presets/{pretrain,instruct,multimodal}.yaml`).
- `stages/` — 6 stages (`preprocess`, `label`, `select`, `generate`, `model`, `quality`) × 3 modalities (`pretrain`, `instruct`, `multimodal`) with clean, self-contained operator logic.

## Installation

Core Data RSI relies only on Python standard library + `PyYAML`:

```bash
pip install pyyaml pytest
pip install -e . --no-deps
```

Optional capabilities are grouped under `extras_require` (e.g., `rsi-data-parquet`, `rsi-data-distributed`, `rsi-data-dedup`, `rsi-data-mcp`) and loaded lazily at runtime.

## Quick start

```python
from flagai.rsi.data import CONFIG_DIR, DataPipeline, DataPlan, load_config, resolve_generation_config

cfg = load_config(CONFIG_DIR / "rsi_data.example.yaml", validate_ops=True)

# Apply a bounded per-generation DataPlan patch without mutating the static config
plan = DataPlan.from_dict(
    {
        "generation": 1,
        "rationale": "Raise minimum quality threshold for gen 1",
        "step_overrides": {"pretrain_select": {"params": {"min_score": 0.3}}},
    }
)
gen_cfg = resolve_generation_config(cfg, plan, validate_ops=True)

pipe = DataPipeline.from_config(gen_cfg, gen=1)
result = pipe.run([{"text": "FlagAI enables reproducible sub-10B RSI research."}])
print(len(result.records), [s.to_dict() for s in result.stage_stats])
```

## Configuration layering

`load_config()` merges 6 layers from lowest to highest precedence (mappings deep-merge; lists replace):

1. Operator `Params` dataclass defaults
2. Modality preset via `extends: "presets/<modality>.yaml"`
3. Main config (`rsi_data.yaml`)
4. Local machine override (`rsi_data.local.yaml`, gitignored)
5. Environment (`RSI_<SECTION>__<KEY>`) and CLI overrides (`section.key=value`)
6. Per-generation `DataPlan` (`step_overrides`, bounded by `workflow.search_space`)

API keys must be passed via `api_key_env` (never plaintext `api_key`), and resolved snapshots automatically redact secrets and record `snapshot_sha256`.

## Adding a new operator

Define a `@dataclass` extending `BaseOpParams` and subclass one of `RecordOp`, `BatchOp`, `StreamOp`, or `GlobalOp`:

```python
from dataclasses import dataclass
from flagai.rsi.data import BaseOpParams, OpContext, RecordOp, register_op

@dataclass
class CustomFilterParams(BaseOpParams):
    min_words: int = 5

@register_op("select", "pretrain", "min_words")
class CustomFilterOp(RecordOp):
    params_cls = CustomFilterParams

    def process_record(self, record, ctx: OpContext):
        if len(str(record["payload"].get("text", "")).split()) < self.params.min_words:
            ctx.stats.inc("dropped_short")
            return []
        return [record]
```

## Running tests

All PR 1 tests run offline on CPU in under a second with zero external services:

```bash
python -m pytest tests/rsi/data -q
```
