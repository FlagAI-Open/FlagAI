import importlib
import os
import shutil
import subprocess
import sys
import textwrap

import pytest
import torch
from torch.nn import functional as F
from transformers.models.qwen3.configuration_qwen3 import Qwen3Config
from transformers.models.qwen3.modeling_qwen3 import Qwen3ForCausalLM

from flagai.rsi.modeling.modular_model_converter import generate, generator, render_modular
from flagai.rsi.modeling.modular_model_converter.__main__ import main
from flagai.rsi.modeling.modular_model_converter.generator import MODELING_ROOT, ROOT
from flagai.rsi.modeling.transformer import (
    MLP,
    TransformerConfig,
    TransformerForCausalLM,
    TransformerModel,
)
from flagai.rsi.modeling.transformer_variants.qk_norm import QKNormConfig, QKNormForCausalLM


@pytest.fixture(autouse=True)
def deterministic_cpu():
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(17)
        yield


def tiny_config(config_cls=TransformerConfig, **kwargs):
    return config_cls(
        vocab_size=31,
        hidden_size=24,
        intermediate_size=40,
        num_hidden_layers=2,
        num_attention_heads=6,
        num_key_value_heads=2,
        max_position_embeddings=32,
        pad_token_id=0,
        bos_token_id=1,
        eos_token_id=2,
        attn_implementation="eager",
        **kwargs,
    )


def variant(tmp_path, name, code):
    directory = tmp_path / name
    directory.mkdir()
    source = directory / f"modular_{name}.py"
    source.write_text(textwrap.dedent(code), encoding="utf-8")
    return source


def _hf_parameter_name(name):
    names = {
        "attn": "self_attn",
        "attn_pre_norm": "input_layernorm",
        "mlp_pre_norm": "post_attention_layernorm",
        "final_norm": "norm",
    }
    return ".".join(names.get(part, part) for part in name.split("."))


def _qk_norm_models(backend="eager", kv_heads=2):
    config = QKNormConfig(
        vocab_size=31,
        hidden_size=25,
        head_dim=6,
        intermediate_size=40,
        num_hidden_layers=2,
        num_attention_heads=6,
        num_key_value_heads=kv_heads,
        max_position_embeddings=64,
        pad_token_id=0,
        bos_token_id=1,
        eos_token_id=2,
        attn_implementation=backend,
    )
    model = QKNormForCausalLM(config).eval()
    # Nonuniform learned weights distinguish normalization before and after RoPE
    # and expose missing weights during pretrained loading.
    with torch.no_grad():
        for layer in model.model.layers:
            layer.attn.q_norm.weight.copy_(torch.linspace(0.8, 1.2, config.head_dim))
            layer.attn.k_norm.weight.copy_(torch.linspace(1.1, 1.5, config.head_dim))
    reference_config = Qwen3Config(**{k: v for k, v in config.to_dict().items() if k != "model_type"})
    reference_config._attn_implementation = backend
    reference = Qwen3ForCausalLM(reference_config).eval()
    reference.load_state_dict(
        {_hf_parameter_name(name): value for name, value in model.state_dict().items()}, strict=True
    )
    return model, reference


def test_generated_gelu_matches_runtime_inheritance(tmp_path):
    from flagai.rsi.modeling.transformer_variants.gelu import GELUConfig, GELUForCausalLM

    class RuntimeMLP(MLP):
        def forward(self, x):
            return self.down_proj(F.gelu(self.gate_proj(x)) * self.up_proj(x))

    class RuntimeModel(TransformerModel):
        mlp_cls = RuntimeMLP

    class RuntimeForCausalLM(TransformerForCausalLM):
        model_cls = RuntimeModel

    generated = GELUForCausalLM(tiny_config(GELUConfig)).eval()
    runtime = RuntimeForCausalLM(tiny_config()).eval()
    runtime.load_state_dict(generated.state_dict(), strict=True)
    ids = torch.randint(3, 31, (2, 7))
    actual = generated(ids, labels=ids, use_cache=False)
    expected = runtime(ids, labels=ids, use_cache=False)
    torch.testing.assert_close(actual.logits, expected.logits, rtol=0, atol=0)
    torch.testing.assert_close(actual.loss, expected.loss, rtol=0, atol=0)
    actual.loss.backward()
    expected.loss.backward()
    for name, parameter in generated.named_parameters():
        torch.testing.assert_close(parameter.grad, runtime.get_parameter(name).grad, rtol=0, atol=0)
    generated.save_pretrained(tmp_path)
    restored = GELUForCausalLM.from_pretrained(tmp_path, attn_implementation="eager")
    torch.testing.assert_close(restored(ids, use_cache=False).logits, actual.logits, rtol=0, atol=0)
    options = {"attention_mask": torch.ones_like(ids), "max_new_tokens": 2, "min_new_tokens": 2, "do_sample": False}
    torch.testing.assert_close(restored.generate(ids, **options), runtime.generate(ids, **options))
    assert generate(MODELING_ROOT / "transformer_variants/gelu/modular_gelu.py", check=True)


@pytest.mark.parametrize("backend", ["eager", "sdpa"])
@pytest.mark.parametrize("kv_heads", [1, 2, 6])
def test_generated_qk_norm_matches_qwen3(backend, kv_heads):
    model, reference = _qk_norm_models(backend, kv_heads)
    ids = torch.randint(3, 31, (2, 7))
    labels = ids.clone()
    labels[0, 2] = -100
    options = {
        "labels": labels,
        "use_cache": False,
        "output_hidden_states": True,
        "output_attentions": backend == "eager",
    }
    actual = model(ids, **options)
    expected = reference(ids, **options)
    torch.testing.assert_close(actual.logits, expected.logits, rtol=0, atol=0)
    torch.testing.assert_close(actual.loss, expected.loss, rtol=0, atol=0)
    assert len(actual.hidden_states) == len(expected.hidden_states) == 3
    for value, target in zip(actual.hidden_states, expected.hidden_states):
        torch.testing.assert_close(value, target, rtol=0, atol=0)
    if backend == "eager":
        assert len(actual.attentions) == len(expected.attentions) == 2
        for value, target in zip(actual.attentions, expected.attentions):
            torch.testing.assert_close(value, target, rtol=0, atol=0)
    actual.loss.backward()
    expected.loss.backward()
    for name, parameter in model.named_parameters():
        assert parameter.grad is not None and torch.isfinite(parameter.grad).all()
        torch.testing.assert_close(
            parameter.grad, reference.get_parameter(_hf_parameter_name(name)).grad, rtol=0, atol=0
        )
    for layer in model.model.layers:
        assert torch.count_nonzero(layer.attn.q_norm.weight.grad)
        assert torch.count_nonzero(layer.attn.k_norm.weight.grad)


@pytest.mark.parametrize("backend", ["eager", "sdpa"])
def test_generated_qk_norm_cache_reload_and_generation(tmp_path, backend):
    model, reference = _qk_norm_models(backend)
    ids = torch.randint(3, 31, (2, 7))
    mask = torch.ones_like(ids)
    mask[0, :2] = 0
    ids[0, :2] = 0
    positions = (mask.cumsum(-1) - 1).clamp_min(0)
    with torch.no_grad():
        full = model(ids, attention_mask=mask, position_ids=positions, use_cache=False).logits
        cache, chunks = None, []
        for start, end in [(0, 3), (3, 4), (4, 7)]:
            output = model(
                ids[:, start:end],
                attention_mask=mask[:, :end],
                position_ids=positions[:, start:end],
                cache=cache,
                use_cache=True,
            )
            cache = output.cache
            assert cache.get_seq_length() == end
            chunks.append(output.logits)
        torch.testing.assert_close(torch.cat(chunks, 1)[mask.bool()], full[mask.bool()], rtol=1e-5, atol=1e-6)

    model.save_pretrained(tmp_path)
    restored, info = QKNormForCausalLM.from_pretrained(tmp_path, attn_implementation=backend, output_loading_info=True)
    assert restored.config.model_type == "flagai_qk_norm"
    assert not info["missing_keys"] and not info["unexpected_keys"]
    for name, value in model.state_dict().items():
        torch.testing.assert_close(restored.state_dict()[name], value, rtol=0, atol=0)
    torch.testing.assert_close(
        restored(ids, attention_mask=mask, position_ids=positions, use_cache=False).logits, full, rtol=0, atol=0
    )
    options = {"attention_mask": mask, "max_new_tokens": 3, "min_new_tokens": 3, "do_sample": False}
    expected = reference.generate(ids, **options)
    for cache_options in ({}, {"cache_implementation": "static"}, {"use_cache": False}):
        actual = restored.generate(ids, **options, **cache_options)
        assert actual.shape == (2, 10)
        torch.testing.assert_close(actual, expected)


def test_qk_norm_is_the_only_architecture_change():
    model, _ = _qk_norm_models()
    config = TransformerConfig(**{k: v for k, v in model.config.to_dict().items() if k != "model_type"})
    config._attn_implementation = "eager"
    baseline = TransformerForCausalLM(config).eval()
    weights = model.state_dict()
    extra = set(weights) - set(baseline.state_dict())
    assert extra == {f"model.layers.{i}.attn.{norm}.weight" for i in range(2) for norm in ("q_norm", "k_norm")}
    baseline.load_state_dict({name: value for name, value in weights.items() if name not in extra}, strict=True)
    ids = torch.randint(3, 31, (2, 7))
    expected = baseline(ids, use_cache=False).logits
    assert not torch.allclose(model(ids, use_cache=False).logits, expected)
    for layer in model.model.layers:
        layer.attn.q_norm = torch.nn.Identity()
        layer.attn.k_norm = torch.nn.Identity()
    torch.testing.assert_close(model(ids, use_cache=False).logits, expected, rtol=0, atol=0)


@pytest.mark.parametrize(
    "name,prefix,slot,unused",
    [("gelu", "GELU", "mlp", "MLP"), ("qk_norm", "QKNorm", "attn", "Attention")],
)
def test_generated_decoder_defaults_follow_model_bindings(name, prefix, slot, unused):
    package = importlib.import_module(f"flagai.rsi.modeling.transformer_variants.{name}")
    implementation = importlib.import_module(f"flagai.rsi.modeling.transformer_variants.{name}.modeling_{name}")
    cfg = tiny_config(getattr(package, prefix + "Config"))
    model = getattr(package, prefix + "Model")(cfg).eval()
    # Instantiating a generated decoder directly must use the variant components too.
    decoder = getattr(implementation, prefix + "DecoderLayer")(cfg, layer_idx=0).eval()
    decoder.load_state_dict(model.layers[0].state_dict(), strict=True)
    assert type(getattr(decoder, slot)) is getattr(model, slot + "_cls")
    assert not hasattr(implementation, unused)
    assert type(decoder.attn_pre_norm) is implementation.RMSNorm
    hidden = torch.randn(2, 4, cfg.hidden_size)
    positions = torch.arange(4)[None]
    embeddings = model.rotary_emb(hidden, positions)
    mask = torch.triu(torch.full((2, 1, 4, 4), float("-inf")), diagonal=1)
    options = {"attention_mask": mask, "position_embeddings": embeddings}
    torch.testing.assert_close(decoder(hidden, **options), model.layers[0](hidden, **options), rtol=0, atol=0)


def test_explicit_decoder_retains_its_defaults_and_dependencies(tmp_path, monkeypatch):
    source = variant(
        tmp_path,
        "explicit_decoder",
        """
        from flagai.rsi.modeling.transformer import MLP, TransformerDecoderLayer, TransformerModel

        class ExplicitDecoderMLP(MLP):
            def forward(self, x):
                return super().forward(x) * 0.5

        class ExplicitDecoderLayer(TransformerDecoderLayer):
            pass

        class ExplicitDecoderModel(TransformerModel):
            decoder_layer_cls = ExplicitDecoderLayer
            mlp_cls = ExplicitDecoderMLP
        """,
    )
    generate(source)
    monkeypatch.syspath_prepend(str(tmp_path))
    package = importlib.import_module("explicit_decoder")
    implementation = importlib.import_module("explicit_decoder.modeling_explicit_decoder")
    cfg = tiny_config(package.ExplicitDecoderConfig)
    model = package.ExplicitDecoderModel(cfg).eval()
    decoder = implementation.ExplicitDecoderLayer(cfg, layer_idx=0).eval()
    decoder.load_state_dict(model.layers[0].state_dict(), strict=True)
    assert type(decoder.mlp) is implementation.MLP
    assert type(model.layers[0].mlp) is implementation.ExplicitDecoderMLP
    hidden = torch.randn(2, 4, cfg.hidden_size)
    torch.testing.assert_close(model.layers[0].mlp(hidden), decoder.mlp(hidden) * 0.5, rtol=0, atol=0)


def test_config_super_helpers_and_standalone_reload(tmp_path, monkeypatch):
    source = variant(
        tmp_path,
        "scaled",
        """
        from flagai.rsi.modeling.transformer import MLP, TransformerConfig, TransformerModel

        SCALE = 0.5

        def scale_output(output, factor):
            return output * factor

        class ScaledConfig(TransformerConfig):
            mlp_scale: float = SCALE

        class ScaledMLP(MLP):
            def __init__(self, config):
                super().__init__(config)
                self.scale = config.mlp_scale

            def forward(self, x):
                return scale_output(super().forward(x), self.scale)

        class ScaledModel(TransformerModel):
            mlp_cls = ScaledMLP
    """,
    )
    generate(source)
    assert render_modular(source) == render_modular(source)
    for path in (source.with_name("configuration_scaled.py"), source.with_name("modeling_scaled.py")):
        code = path.read_text(encoding="utf-8")
        assert "flagai.rsi.modeling.transformer" not in code
        assert "RsiBase" not in code
    # Import only generated artifacts, with the modular source physically absent.
    source.unlink()
    monkeypatch.syspath_prepend(str(tmp_path))
    package = importlib.import_module("scaled")
    model = package.ScaledForCausalLM(tiny_config(package.ScaledConfig)).eval()
    baseline = TransformerForCausalLM(tiny_config()).eval()
    baseline.load_state_dict(model.state_dict(), strict=True)
    for layer in baseline.model.layers:
        layer.mlp.register_forward_hook(lambda module, args, output: output * 0.5)
    ids = torch.randint(3, 31, (1, 5))
    torch.testing.assert_close(model(ids).logits, baseline(ids).logits, rtol=0, atol=0)
    checkpoint = tmp_path / "checkpoint"
    model.save_pretrained(checkpoint)
    restored = package.ScaledForCausalLM.from_pretrained(checkpoint, attn_implementation="eager")
    assert restored.config.model_type == "flagai_scaled"
    assert restored.config.mlp_scale == 0.5
    torch.testing.assert_close(restored(ids).logits, model(ids).logits, rtol=0, atol=0)


def test_norm_override_only_changes_bound_slot(tmp_path, monkeypatch):
    source = variant(
        tmp_path,
        "norm_only",
        """
        from flagai.rsi.modeling.transformer import RMSNorm, TransformerModel

        class NormOnlyRMSNorm(RMSNorm):
            def forward(self, hidden_states):
                return super().forward(hidden_states) * 0.5

        class NormOnlyModel(TransformerModel):
            final_norm_cls = NormOnlyRMSNorm
    """,
    )
    generate(source)
    monkeypatch.syspath_prepend(str(tmp_path))
    package = importlib.import_module("norm_only")
    model = package.NormOnlyModel(tiny_config(package.NormOnlyConfig)).eval()
    baseline = TransformerModel(tiny_config()).eval()
    baseline.load_state_dict(model.state_dict(), strict=True)
    for layer in model.layers:
        assert type(layer.attn_pre_norm).__name__ == "RMSNorm"
        assert type(layer.mlp_pre_norm).__name__ == "RMSNorm"
    assert type(model.final_norm).__name__ == "NormOnlyRMSNorm"
    ids = torch.randint(3, 31, (1, 5))
    torch.testing.assert_close(model(ids).last_hidden_state, baseline(ids).last_hidden_state * 0.5, rtol=0, atol=0)


def test_attention_and_decoder_metadata_follow_bindings(tmp_path, monkeypatch):
    source = variant(
        tmp_path,
        "captured",
        """
        from flagai.rsi.modeling.transformer import (
            Attention, TransformerDecoderLayer, TransformerModel, TransformerPreTrainedModel,
        )

        class CapturedAttention(Attention):
            pass

        class CapturedLayer(TransformerDecoderLayer):
            pass

        class CapturedPreTrainedModel(TransformerPreTrainedModel):
            pass

        class CapturedModel(TransformerModel):
            attn_cls = CapturedAttention
            decoder_layer_cls = CapturedLayer
    """,
    )
    generate(source)
    monkeypatch.syspath_prepend(str(tmp_path))
    package = importlib.import_module("captured")
    model = package.CapturedForCausalLM(tiny_config(package.CapturedConfig)).eval()
    assert set(model._no_split_modules) == {"CapturedLayer"}
    out = model(torch.tensor([[3, 4, 5]]), output_hidden_states=True, output_attentions=True)
    assert len(out.hidden_states) == 3
    assert len(out.attentions) == 2
    assert out.attentions[0].shape == (1, 6, 3, 3)


def test_rotary_variant_restores_nonpersistent_buffers(tmp_path, monkeypatch):
    source = variant(
        tmp_path,
        "rope_variant",
        """
        from flagai.rsi.modeling.transformer import RotaryEmbedding, TransformerModel

        class RopeVariantRotaryEmbedding(RotaryEmbedding):
            @staticmethod
            def compute_default_rope_parameters(config, **kwargs):
                inv_freq, scaling = RotaryEmbedding.compute_default_rope_parameters(config, **kwargs)
                return inv_freq / 2, scaling

        class RopeVariantModel(TransformerModel):
            rotary_embedding_cls = RopeVariantRotaryEmbedding
        """,
    )
    generate(source)
    monkeypatch.syspath_prepend(str(tmp_path))
    package = importlib.import_module("rope_variant")
    model = package.RopeVariantForCausalLM(tiny_config(package.RopeVariantConfig)).eval()
    baseline = TransformerForCausalLM(
        tiny_config(rope_parameters={"rope_type": "linear", "rope_theta": 10000.0, "factor": 2.0})
    ).eval()
    baseline.load_state_dict(model.state_dict(), strict=True)
    ids = torch.tensor([[3, 4, 5, 6]])
    expected = baseline(ids).logits
    torch.testing.assert_close(model(ids).logits, expected, rtol=0, atol=0)
    checkpoint = tmp_path / "rope_checkpoint"
    model.save_pretrained(checkpoint)
    restored = package.RopeVariantForCausalLM.from_pretrained(checkpoint, attn_implementation="eager")
    assert not any("inv_freq" in name for name in restored.state_dict())
    torch.testing.assert_close(restored.model.rotary_emb.inv_freq, model.model.rotary_emb.inv_freq, rtol=0, atol=0)
    torch.testing.assert_close(restored(ids).logits, expected, rtol=0, atol=0)


def test_check_reports_drift_without_writing(tmp_path):
    source = variant(
        tmp_path,
        "drift",
        """
        from flagai.rsi.modeling.transformer import TransformerModel
        class DriftModel(TransformerModel):
            pass
    """,
    )
    assert not generate(source, check=True)
    assert not source.with_name("modeling_drift.py").exists()
    generate(source)
    assert main([str(source), "--check"]) == 0
    target = source.with_name("modeling_drift.py")
    target.write_text(target.read_text(encoding="utf-8") + "# manual change\n", encoding="utf-8")
    before = {path: (path.read_bytes(), path.stat().st_mtime_ns) for path in source.parent.iterdir()}
    assert main([str(source), "--check"]) == 1
    assert before == {path: (path.read_bytes(), path.stat().st_mtime_ns) for path in source.parent.iterdir()}
    generate(source)
    assert generate(source, check=True)


def test_new_base_component_and_dependencies_are_discovered(tmp_path, monkeypatch):
    # Extend a copy of the baseline. No registry or generator edits are needed.
    root = tmp_path / "checkout"
    modeling = root / "flagai/rsi/modeling"
    shutil.copytree(MODELING_ROOT / "transformer", modeling / "transformer")
    base_file = modeling / "transformer/modeling_transformer.py"
    additions = """
RESIDUAL_SCALE = 0.5

def scale_branch(hidden_states):
    return hidden_states * RESIDUAL_SCALE

class TransformerScaledResidual(Residual):
    def forward(self, residual, hidden_states):
        return residual + scale_branch(hidden_states)
"""
    base_file.write_text(base_file.read_text(encoding="utf-8") + additions, encoding="utf-8")
    source = variant(
        modeling,
        "discovered",
        """
        from ..transformer.modeling_transformer import TransformerScaledResidual as BaseResidual
        from ..transformer import TransformerModel as BaseModel

        RESIDUAL_SCALE = 0.25

        class DiscoveredResidual(BaseResidual):
            pass

        class DiscoveredModel(BaseModel):
            attn_residual_cls = DiscoveredResidual
    """,
    )
    monkeypatch.setattr(generator, "ROOT", root)
    monkeypatch.setattr(generator, "MODELING_ROOT", modeling)
    generate(source)
    monkeypatch.syspath_prepend(str(modeling))
    package = importlib.import_module("discovered")
    model = package.DiscoveredForCausalLM(tiny_config(package.DiscoveredConfig)).eval()
    baseline = TransformerForCausalLM(tiny_config()).eval()
    baseline.load_state_dict(model.state_dict(), strict=True)
    for layer in baseline.model.layers:
        layer.attn.register_forward_hook(lambda module, args, output: (output[0] * 0.25, output[1]))
    for layer in model.model.layers:
        assert type(layer.attn_residual).__name__ == "DiscoveredResidual"
        assert type(layer.mlp_residual).__name__ == "Residual"
    ids = torch.tensor([[3, 4, 5]])
    torch.testing.assert_close(model(ids).logits, baseline(ids).logits, rtol=0, atol=0)


def test_invalid_source_does_not_execute_or_overwrite(tmp_path):
    source = variant(
        tmp_path,
        "invalid",
        """
        raise RuntimeError("must not execute")
    """,
    )
    with pytest.raises(ValueError, match="executable statements"):
        generate(source)
    source.write_text(
        "from flagai.rsi.modeling.transformer import TransformerModel\nclass InvalidModel(TransformerModel): pass\n",
        encoding="utf-8",
    )
    target = source.with_name("configuration_invalid.py")
    target.write_text("# handwritten config\n", encoding="utf-8")
    with pytest.raises(ValueError, match="handwritten"):
        generate(source)
    assert target.read_text(encoding="utf-8") == "# handwritten config\n"
    assert not source.with_name("modeling_invalid.py").exists()


@pytest.mark.parametrize("seed", ["1", "17"])
def test_generation_is_stable_across_processes(seed):
    result = subprocess.run(
        [sys.executable, "-m", "flagai.rsi.modeling.modular_model_converter", "--check"],
        cwd=ROOT,
        env={**os.environ, "PYTHONHASHSEED": seed},
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
