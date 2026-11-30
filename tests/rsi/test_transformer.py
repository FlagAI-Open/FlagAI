"""Exercise the RSI model through the native Transformers model interfaces."""

import pytest
import torch
from torch.nn import functional as F
from transformers.cache_utils import Cache
from transformers.configuration_utils import PreTrainedConfig
from transformers.generation import GenerationMixin
from transformers.modeling_outputs import (
    BaseModelOutputWithPast,
    CausalLMOutputWithPast,
)
from transformers.modeling_utils import PreTrainedModel
from transformers.models.llama.configuration_llama import LlamaConfig
from transformers.models.llama.modeling_llama import LlamaForCausalLM
from transformers.models.qwen3.configuration_qwen3 import Qwen3Config
from transformers.models.qwen3.modeling_qwen3 import Qwen3ForCausalLM

from flagai.rsi.modeling.transformer import (
    MLP,
    Attention,
    IdentityNorm,
    RMSNorm,
    RotaryEmbedding,
    TransformerConfig,
    TransformerDecoderLayer,
    TransformerForCausalLM,
    TransformerModel,
    TransformerPreTrainedModel,
)


@pytest.fixture(autouse=True)
def deterministic_cpu():
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(17)
        yield


def config(**kwargs):
    values = {
        "vocab_size": 31,
        "hidden_size": 24,
        "intermediate_size": 40,
        "num_hidden_layers": 2,
        "num_attention_heads": 6,
        "num_key_value_heads": 2,
        "max_position_embeddings": 64,
        "pad_token_id": 0,
        "bos_token_id": 1,
        "eos_token_id": 2,
    }
    return TransformerConfig(**dict(values, **kwargs))


def tokens():
    return torch.randint(3, 31, (2, 7))


def hf_parameter_name(name):
    module_names = {
        "attn": "self_attn",
        "attn_pre_norm": "input_layernorm",
        "mlp_pre_norm": "post_attention_layernorm",
        "final_norm": "norm",
    }
    return ".".join(module_names.get(part, part) for part in name.split("."))


def test_hf_class_hierarchy_and_config_round_trip(tmp_path):
    assert issubclass(TransformerConfig, PreTrainedConfig)
    assert issubclass(TransformerPreTrainedModel, PreTrainedModel)
    assert issubclass(TransformerModel, TransformerPreTrainedModel)
    assert issubclass(TransformerForCausalLM, TransformerPreTrainedModel)
    assert issubclass(TransformerForCausalLM, GenerationMixin)
    assert TransformerForCausalLM.config_class is TransformerConfig
    cfg = config(
        hidden_size=25,
        head_dim=6,
        rope_parameters={"rope_type": "linear", "rope_theta": 10000.0, "factor": 2.0},
    )
    cfg.save_pretrained(tmp_path)
    restored = TransformerConfig.from_pretrained(tmp_path)
    assert restored.to_dict() == cfg.to_dict()


@pytest.mark.parametrize("family", ["llama", "qwen3"])
@pytest.mark.parametrize("backend", ["eager", "sdpa"])
@pytest.mark.parametrize("kv_heads", [1, 2, 6])
def test_logits_loss_and_gradients_match_hf(family, backend, kv_heads):
    # Qwen3 supports an attention width independent of the residual width.
    dimensions = {"hidden_size": 25, "head_dim": 6} if family == "qwen3" else {}
    cfg = config(
        num_key_value_heads=kv_heads,
        attn_implementation=backend,
        use_cache=False,
        **dimensions,
    )
    model = TransformerForCausalLM(cfg).eval()
    config_cls, model_cls = (Qwen3Config, Qwen3ForCausalLM) if family == "qwen3" else (LlamaConfig, LlamaForCausalLM)
    reference_cfg = config_cls(**{k: v for k, v in cfg.to_dict().items() if k != "model_type"})
    reference_cfg._attn_implementation = backend
    reference = model_cls(reference_cfg).eval()
    if family == "qwen3":
        # Compare the standard attention baseline: Q/K norm is a separate variant.
        for layer in reference.model.layers:
            layer.self_attn.q_norm = torch.nn.Identity()
            layer.self_attn.k_norm = torch.nn.Identity()
    reference.load_state_dict(
        {hf_parameter_name(name): value for name, value in model.state_dict().items()}, strict=True
    )
    ids = tokens()
    labels = ids.clone()
    labels[0, 2] = -100
    actual = model(ids, labels=labels)
    expected = reference(ids, labels=labels)
    assert isinstance(actual, CausalLMOutputWithPast)
    torch.testing.assert_close(actual.logits, expected.logits, rtol=0, atol=0)
    torch.testing.assert_close(actual.loss, expected.loss, rtol=0, atol=0)
    actual.loss.backward()
    expected.loss.backward()
    for name, parameter in model.named_parameters():
        assert parameter.grad is not None
        torch.testing.assert_close(
            parameter.grad, reference.get_parameter(hf_parameter_name(name)).grad, rtol=0, atol=0
        )


@pytest.mark.parametrize("backend", ["eager", "sdpa"])
def test_cache_chunks_and_padding(backend):
    model = TransformerForCausalLM(config(attn_implementation=backend)).eval()
    ids = tokens()
    mask = torch.ones_like(ids)
    mask[0, :2] = 0
    positions = (mask.cumsum(-1) - 1).clamp_min(0)
    with torch.no_grad():
        full = model(ids, attention_mask=mask, position_ids=positions, use_cache=False).logits
        past, chunks = None, []
        for start, end in [(0, 3), (3, 4), (4, 7)]:
            output = model(
                ids[:, start:end],
                attention_mask=mask[:, :end],
                position_ids=positions[:, start:end],
                cache=past,
                use_cache=True,
            )
            past = output.cache
            assert isinstance(past, Cache)
            assert past.get_seq_length() == end
            chunks.append(output.logits)
        # All-masked padding queries are backend dependent; compare valid tokens.
        torch.testing.assert_close(torch.cat(chunks, 1)[mask.bool()], full[mask.bool()], rtol=1e-5, atol=1e-6)
        plain = model(ids[:1, 2:], use_cache=False).logits
        torch.testing.assert_close(full[:1, 2:], plain, rtol=1e-5, atol=1e-6)


def test_outputs_tuple_logits_selection_and_embeddings():
    model = TransformerForCausalLM(config(attn_implementation="eager", use_cache=False)).eval()
    ids = tokens()
    out = model(ids, output_attentions=True, output_hidden_states=True)
    assert len(out.hidden_states) == 3
    assert len(out.attentions) == 2
    assert out.attentions[0].shape == (2, 6, 7, 7)
    torch.testing.assert_close(out.attentions[0].triu(1), torch.zeros_like(out.attentions[0]))
    assert isinstance(model.model(ids), BaseModelOutputWithPast)
    as_tuple = model(ids, return_dict=False)
    torch.testing.assert_close(as_tuple[0], out.logits)
    torch.testing.assert_close(model(ids, logits_to_keep=2).logits, out.logits[:, -2:])
    torch.testing.assert_close(model(inputs_embeds=model.get_input_embeddings()(ids)).logits, out.logits)


@pytest.mark.parametrize("tied", [False, True])
def test_pretrained_round_trip_and_generate(tmp_path, tied):
    model = TransformerForCausalLM(config(tie_word_embeddings=tied, attn_implementation="eager")).eval()
    ids = tokens()
    mask = torch.ones_like(ids)
    expected = model(ids, use_cache=False).logits
    model.save_pretrained(tmp_path)
    restored, info = TransformerForCausalLM.from_pretrained(
        tmp_path, attn_implementation="eager", output_loading_info=True
    )
    assert not info["missing_keys"]
    assert not info["unexpected_keys"]
    torch.testing.assert_close(restored(ids, use_cache=False).logits, expected, rtol=0, atol=0)
    assert (restored.lm_head.weight is restored.model.embed_tokens.weight) == tied
    for options in ({}, {"num_beams": 2}, {"cache_implementation": "static"}):
        generated = restored.generate(
            ids,
            attention_mask=mask,
            max_new_tokens=3,
            min_new_tokens=3,
            do_sample=False,
            **options,
        )
        assert generated.shape == (2, 10)
        torch.testing.assert_close(generated[:, :7], ids)
    with_cache = restored.generate(ids, attention_mask=mask, max_new_tokens=3, min_new_tokens=3, do_sample=False)
    no_cache = restored.generate(
        ids,
        attention_mask=mask,
        max_new_tokens=3,
        min_new_tokens=3,
        do_sample=False,
        use_cache=False,
    )
    torch.testing.assert_close(with_cache, no_cache)


def test_resize_embeddings():
    model = TransformerForCausalLM(config(tie_word_embeddings=True))
    old = model.get_input_embeddings().weight.detach().clone()
    model.resize_token_embeddings(37, mean_resizing=False)
    assert model.config.vocab_size == 37
    assert model.lm_head.weight is model.model.embed_tokens.weight
    torch.testing.assert_close(model.get_input_embeddings().weight[:31], old)
    assert model(torch.tensor([[35, 36]])).logits.shape == (1, 2, 37)


def test_gradient_checkpointing_matches_reference():
    model = TransformerForCausalLM(config(use_cache=False)).train()
    baseline = TransformerForCausalLM(config(use_cache=False)).train()
    baseline.load_state_dict(model.state_dict())
    model.activation_checkpointing_enable()
    assert model.is_activation_checkpointing
    ids = tokens()
    actual = model(ids, labels=ids)
    expected = baseline(ids, labels=ids)
    actual.loss.backward()
    expected.loss.backward()
    torch.testing.assert_close(actual.loss, expected.loss)
    for name, param in model.named_parameters():
        torch.testing.assert_close(param.grad, baseline.get_parameter(name).grad)
    model.activation_checkpointing_disable()
    assert not model.is_activation_checkpointing


def test_component_replacement_and_pretrained_variant(tmp_path):
    class GELUMLP(MLP):
        def forward(self, x):
            return self.down_proj(F.gelu(self.gate_proj(x)) * self.up_proj(x))

    class VariantModel(TransformerModel):
        mlp_cls = GELUMLP

    class VariantForCausalLM(TransformerForCausalLM):
        model_cls = VariantModel

    baseline = TransformerForCausalLM(config(use_cache=False)).eval()
    variant = VariantForCausalLM(config(use_cache=False)).eval()
    variant.load_state_dict(baseline.state_dict())
    for layer in variant.model.layers:
        assert type(layer.mlp) is GELUMLP
        assert type(layer.attn) is Attention
        assert type(layer.attn_pre_norm) is RMSNorm
    ids = tokens()
    out = variant(ids, output_hidden_states=True)
    assert len(out.hidden_states) == 3
    assert not torch.allclose(out.logits, baseline(ids).logits)
    variant.save_pretrained(tmp_path)
    restored = VariantForCausalLM.from_pretrained(tmp_path)
    torch.testing.assert_close(restored(ids).logits, out.logits)


def test_final_norm_and_post_norm_slots():
    class FinalOnly(TransformerModel):
        final_norm_cls = IdentityNorm

    model = FinalOnly(config())
    assert type(model.final_norm) is IdentityNorm
    assert type(model.layers[0].attn_pre_norm) is RMSNorm
    assert type(model.layers[0].mlp_pre_norm) is RMSNorm
    block = TransformerDecoderLayer(
        config(attn_implementation="eager"),
        0,
        attn_pre_norm_cls=IdentityNorm,
        mlp_pre_norm_cls=IdentityNorm,
        attn_post_norm_cls=RMSNorm,
        mlp_post_norm_cls=RMSNorm,
    ).eval()
    x = torch.randn(2, 4, 24)
    cfg = config()
    embeddings = RotaryEmbedding(cfg)(x, torch.arange(4)[None])
    mask = torch.triu(torch.full((2, 1, 4, 4), float("-inf")), diagonal=1)
    attn, _ = block.attn(x, embeddings, mask)
    h = block.attn_post_norm(x + attn)
    expected = block.mlp_post_norm(h + block.mlp(h))
    torch.testing.assert_close(block(x, attention_mask=mask, position_embeddings=embeddings), expected)


def test_rope_scaling_and_bfloat16():
    cfg = config(rope_parameters={"rope_type": "linear", "rope_theta": 10000.0, "factor": 2.0})
    x = torch.randn(2, 4, 24)
    positions = torch.arange(4)[None]
    cos, sin = RotaryEmbedding(cfg)(x, positions)
    expected = positions.float()[..., None] * torch.tensor([1.0, 0.01]) / 2
    torch.testing.assert_close(cos, torch.cat((expected.cos(), expected.cos()), -1))
    torch.testing.assert_close(sin, torch.cat((expected.sin(), expected.sin()), -1))
    model = TransformerForCausalLM(cfg).to(torch.bfloat16)
    ids = tokens()
    out = model(ids, labels=ids, use_cache=False)
    assert out.logits.dtype == torch.bfloat16
    out.loss.backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())


def test_supplied_cache_with_use_cache_false_matches_qwen3():
    cfg = config(attn_implementation="eager")
    model = TransformerForCausalLM(cfg).eval()
    reference = Qwen3ForCausalLM(Qwen3Config(**{k: v for k, v in cfg.to_dict().items() if k != "model_type"})).eval()
    ids = tokens()
    for candidate in (model, reference):
        with torch.no_grad():
            cache = candidate(ids[:, :3], use_cache=True).cache
            output = candidate(ids[:, 3:], cache=cache, use_cache=False)
        assert output.cache is None
        # Native caches are mutable even when omitted from the returned output.
        assert cache.get_seq_length() == ids.shape[1]


def test_fullgraph_compile():
    model = TransformerForCausalLM(config(use_cache=False, attn_implementation="sdpa")).eval()
    ids = tokens()
    with torch.no_grad():
        expected = model(ids).logits
        compiled = torch.compile(model, backend="eager", fullgraph=True)
        torch.testing.assert_close(compiled(ids).logits, expected)
