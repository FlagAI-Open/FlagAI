# RSI modeling

Build Transformer variants by changing one component in a `modular_<name>.py`
file. The generator expands inheritance into standalone configuration and
modeling files, making each experiment easy to inspect and compare.

- [transformer/](transformer/) — standard causal Transformer.
- [modular_model_converter/](modular_model_converter/) — generation tools.
- [gelu/modular_gelu.py](transformer_variants/gelu/modular_gelu.py) — a GELU MLP variant.
- [qk_norm/modular_qk_norm.py](transformer_variants/qk_norm/modular_qk_norm.py) — a QK Norm variant.

## Installation

Install from the FlagAI repository root:

```bash
pip install torch pytest
pip install -e .
```

Both modeling and generation use pip-installed Transformers. A Transformers
source checkout is not required.

## Use the standard Transformer

The model follows the HF interfaces: `TransformerConfig`, `TransformerPreTrainedModel`, `TransformerModel` and `TransformerForCausalLM`.
It reuses Transformers for attention backends, RoPE scaling, caches, generation, checkpointing and pretrained loading.

```python
import torch
from flagai.rsi.modeling.transformer import TransformerConfig, TransformerForCausalLM

config = TransformerConfig(
    vocab_size=128,
    hidden_size=64,
    intermediate_size=176,
    num_hidden_layers=2,
    num_attention_heads=4,
    attn_implementation="sdpa",
)
model = TransformerForCausalLM(config)
tokens = torch.randint(0, config.vocab_size, (2, 16))
model(tokens, labels=tokens, use_cache=False).loss.backward()

model.save_pretrained("./checkpoint")
model = TransformerForCausalLM.from_pretrained("./checkpoint").eval()
output = model.generate(tokens, attention_mask=torch.ones_like(tokens), max_new_tokens=8)
```

Defaults are full causal attention, standard split-half RoPE, SwiGLU, RMSNorm before each sublayer and at the model output, and identity post norms.

## Change one component

Create a model directory under `transformer_variants/` and edit only its
`modular_<name>.py` file. Generated configuration and modeling files live beside it.

Generation writes `configuration_<name>.py`, `modeling_<name>.py` and `__init__.py`.
The config, pretrained model and causal LM wrappers are supplied automatically.
Generated files do not import the modular source or the standard Transformer.
Commit only the variant's modular source; generated files are ignored by Git.
Edit the modular source and regenerate when making changes.

### GELU activation

[modular_gelu.py](transformer_variants/gelu/modular_gelu.py) defines `GELUMLP` and
selects it with `GELUModel.mlp_cls`. It replaces the gated MLP's SiLU activation
with GELU, keeping the projections unchanged.

```python
class GELUMLP(MLP):
    def forward(self, x):
        return self.down_proj(F.gelu(self.gate_proj(x)) * self.up_proj(x))


class GELUModel(TransformerModel):
    mlp_cls = GELUMLP
```

Generate and test the variant from the repository root:

```bash
make modular MODULAR=flagai/rsi/modeling/transformer_variants/gelu/modular_gelu.py
python -m pytest tests/rsi/test_modular.py -k gelu -q
```

Use the generated model:

```python
import torch
from flagai.rsi.modeling.transformer_variants.gelu import GELUConfig, GELUForCausalLM

config = GELUConfig(
    vocab_size=128, hidden_size=64, intermediate_size=176,
    num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
    attn_implementation="sdpa",
)
model = GELUForCausalLM(config)
tokens = torch.randint(0, config.vocab_size, (2, 16))
model(tokens, labels=tokens, use_cache=False).loss.backward()
```

Tests compare logits, loss and gradients with a runtime GELU subclass, and check
pretrained loading and generation.

### QK normalization

[modular_qk_norm.py](transformer_variants/qk_norm/modular_qk_norm.py) defines `QKNormAttention` and
selects it with `QKNormModel.attn_cls`. It adds separate learnable RMSNorm weights
for Q and K, normalizing each head along `head_dim` before RoPE.

```python
class QKNormAttention(Attention):
    def __init__(self, config: TransformerConfig, layer_idx: int):
        super().__init__(config, layer_idx)
        self.q_norm = RMSNorm(self.head_dim, eps=config.rms_norm_eps)
        self.k_norm = RMSNorm(self.head_dim, eps=config.rms_norm_eps)

    def forward(
        self,
        hidden_states: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        input_shape = hidden_states.shape[:-1]
        hidden_shape = (*input_shape, -1, self.head_dim)

        query_states = self.q_norm(self.q_proj(hidden_states).view(hidden_shape)).transpose(1, 2)
        key_states = self.k_norm(self.k_proj(hidden_states).view(hidden_shape)).transpose(1, 2)


class QKNormModel(TransformerModel):
    attn_cls = QKNormAttention
```

Generate and test the variant from the repository root:

```bash
make modular MODULAR=flagai/rsi/modeling/transformer_variants/qk_norm/modular_qk_norm.py
python -m pytest tests/rsi/test_modular.py -k qk_norm -q
```

Use the generated model:

```python
import torch
from flagai.rsi.modeling.transformer_variants.qk_norm import QKNormConfig, QKNormForCausalLM

config = QKNormConfig(
    vocab_size=128, hidden_size=64, intermediate_size=176,
    num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
    attn_implementation="sdpa",
)
model = QKNormForCausalLM(config)
tokens = torch.randint(0, config.vocab_size, (2, 16))
model(tokens, labels=tokens, use_cache=False).loss.backward()
```

Tests compare logits, loss and gradients with MHA/GQA/MQA and
eager/SDPA, and check cached decoding, pretrained loading and generation.

### Component bindings

Set these class attributes on your `TransformerModel` subclass:

| Binding | Default |
| --- | --- |
| `rotary_embedding_cls` | `RotaryEmbedding` |
| `attn_cls` | `Attention` |
| `mlp_cls` | `MLP` |
| `decoder_layer_cls` | `TransformerDecoderLayer` |
| `attn_pre_norm_cls`, `mlp_pre_norm_cls`, `final_norm_cls` | `RMSNorm` |
| `attn_post_norm_cls`, `mlp_post_norm_cls` | `IdentityNorm` |
| `attn_residual_cls`, `mlp_residual_cls` | `Residual` |

### Writing a modular file

The generated default decoder follows the model's component bindings. Base
classes with no remaining dependencies are omitted. Explicitly authored decoder
classes retain their own defaults and dependencies.

- Match `modular_<name>.py` with `<Name>Model(TransformerModel)`. Inherit directly
  from the standard Transformer and give custom components distinct names.
  Generated classes preserve the model prefix's capitalization, such as `GELU`
  in `GELUModel` and `QKNorm` in `QKNormModel`.
- Add `<Name>Config(TransformerConfig)` for typed fields or defaults. The
  generator preserves inherited fields and supplies `model_type = "flagai_<name>"`.
  You can also override `<Name>PreTrainedModel` and `<Name>ForCausalLM`.
- Use ordinary zero-argument `super()` for methods defined on the RSI base,
  including expressions such as `return super().forward(x) * 0.5`.
- Overrides replace whole methods, not individual statements. QK norm overrides
  `Attention.forward` to insert normalization before RoPE.
- Retain `RotaryEmbedding` or `RMSNorm` in custom class names so Transformers
  initialization recognizes them during pretrained loading.
- Keep helpers and constants in the modular file. Constants override matching
  base definitions. Use imports, definitions and assignments; leave execution
  code and `__all__` out. Generation parses the source without importing it.

## Generate and check

```bash
make modular        # regenerate all RSI modular models
make check-modular  # report missing or stale generated files
make style
make test-rsi
```

RSI tests generate all variants once before collecting test modules. Both
`make test-rsi` and direct `python -m pytest tests/rsi` work when only the modular
sources are present, including when selecting a single test file.

Use `PYTHON=/path/to/python` to select an environment. The CLI also accepts files
outside the repository:

```bash
python -m flagai.rsi.modeling.modular_model_converter path/to/modular_example.py
python -m flagai.rsi.modeling.modular_model_converter path/to/modular_example.py --check
```

Generation validates and formats all outputs before writing and refuses to
replace handwritten files. `--check` writes nothing and exits 1 on drift;
invalid input exits 2. Run `--check` after generation to verify the local outputs.

## How generation works

LibCST preserves source structure while the converter expands inherited methods,
resolves helper dependencies and splits configuration from modeling. RSI adds
component bindings, model wrappers and parent-method helpers for `super()`.
Only configuration and modeling generation are supported.
