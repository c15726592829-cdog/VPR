import pytest

from vpr.sampling import FrozenReference


def test_cpu_generation_overrides_checkpoint_defaults():
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    from unittest.mock import patch

    torch.manual_seed(41)
    config = transformers.Qwen2Config(
        vocab_size=64, hidden_size=16, intermediate_size=32, num_hidden_layers=1,
        num_attention_heads=2, num_key_value_heads=2, max_position_embeddings=64,
        eos_token_id=[2, 3], pad_token_id=0,
    )
    reference = object.__new__(FrozenReference)
    reference.torch = torch
    reference.device = "cpu"
    reference.model_config = {"pad_token_id": 0}
    reference.model = transformers.Qwen2ForCausalLM(config).eval().requires_grad_(False)
    native = reference.model.generation_config
    native.temperature = .7
    native.top_k = 20
    native.top_p = .8
    native.repetition_penalty = 1.1
    reference.generation_class = transformers.GenerationConfig
    reference.eos_ids = [2, 3]
    reference.render = lambda ids: " ".join(map(str, ids))
    decode = {"max_new_tokens": 4, "do_sample": True, "temperature": 1., "top_k": 0, "top_p": 1.}
    prepare = reference.model._prepare_generation_config
    checked = []

    def spy(config, use_model_defaults=None, **kwargs):
        resolved, remaining = prepare(config, use_model_defaults, **kwargs)
        checked.append((resolved.temperature, resolved.top_p, resolved.top_k, resolved.repetition_penalty))
        return resolved, remaining

    with patch.object(reference.model, "_prepare_generation_config", spy):
        first = reference([11, 12], 101, decode)
        second = reference([11, 12], 101, decode)
    assert checked == [(1., 1., 0, 1.), (1., 1., 0, 1.)]
    assert first["generated_token_ids"] == second["generated_token_ids"]
    assert 0 < len(first["generated_token_ids"]) <= 4
    assert first["finish_reason"] in {"eos", "length"}
