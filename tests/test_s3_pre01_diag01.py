"""CPU-only checks of the original replay implementation and probability object."""
import math
from types import SimpleNamespace

import pytest
import torch
from transformers import Qwen2Config, Qwen2ForCausalLM

from research.S3_parameter_realizability.PRE01 import run
from research.S3_parameter_realizability.PRE01_DIAG01.probes import probe_path

EOS, PAD, VOCAB = 6, 7, 8


def logits_for(history):
    # Current and early tokens influence the logits. Future tokens cannot influence them.
    index = (2 * history[-1] + len(history) + sum(history)) % VOCAB
    return [-0.53 * ((token - index) % VOCAB) for token in range(VOCAB)]


def logp(logits, token):
    return logits[token] - math.log(sum(math.exp(x) for x in logits))


class ArtificialCache:
    def __init__(self, config):
        self.past = []


class ArtificialModel:
    config = object()

    def __init__(self):
        self.calls = []

    def __call__(self, inputs, *, attention_mask, position_ids, cache_position,
                 logits_to_keep, use_cache, past_key_values=None):
        tokens = inputs.flatten().tolist()
        prefix = past_key_values.past.copy() if past_key_values is not None else []
        coords = list(range(len(prefix), len(prefix) + len(tokens)))
        assert position_ids.tolist() == [coords]
        assert cache_position.tolist() == coords
        assert attention_mask.tolist() == [[1] * (len(prefix) + len(tokens))]
        assert PAD not in tokens, "Historical replay expects padding removed upstream"
        assert (past_key_values is not None) == use_cache
        output = []
        for token in tokens:
            prefix.append(token)
            output.append(logits_for(prefix))
        if use_cache:
            past_key_values.past = prefix
        self.calls.append((tokens, coords, logits_to_keep))
        return SimpleNamespace(logits=torch.tensor([output[-logits_to_keep:]]),
                               past_key_values=past_key_values)


@pytest.mark.parametrize("prompt,suffix", [
    ([1], [EOS]),
    ([1, 2, 3], [EOS]),
    ([1, 2, 3], [2, 4, EOS]),
    ([1, 2, 3], [2, 4, 5]),
    ([3, 2], [2, 1]),
])
def test_exact_first_last_and_every_position(monkeypatch, prompt, suffix):
    monkeypatch.setattr(run, "DynamicCache", ArtificialCache)
    model = ArtificialModel()
    seq = torch.tensor([prompt + suffix])
    target = [logp(logits_for(prompt + suffix[:i]), token) for i, token in enumerate(suffix)]
    tf = run.full_logp(model, seq, len(suffix))
    assert model.calls == [(prompt + suffix[:-1], list(range(len(prompt) + len(suffix) - 1)), len(suffix))]
    model.calls.clear()
    kv = run.cached_logp(model, seq, len(suffix))
    expected_calls = [(prompt, list(range(len(prompt))), 1)] + [
        ([token], [len(prompt) + i], 1) for i, token in enumerate(suffix[:-1])
    ]
    assert model.calls == expected_calls
    assert tf.tolist() == pytest.approx(target, abs=5e-7)
    assert kv.tolist() == pytest.approx(target, abs=5e-7)
    assert float(tf.sum()) == pytest.approx(sum(target), abs=1e-6)
    # The first target must use the last prompt token, and the last target is scored
    # without feeding it back. A shift of either scored target would be detectable.
    if len(suffix) > 1:
        assert abs(target[0] - logp(logits_for(prompt + suffix[:1]), suffix[0])) > .1
        assert abs(target[-1] - logp(logits_for(prompt + suffix[:-2]), suffix[-1])) > .1


def test_mask_trims_padding_before_unpadded_replay(monkeypatch):
    monkeypatch.setattr(run, "DynamicCache", ArtificialCache)
    padded = torch.tensor([[PAD, PAD, 1, 2, 5, EOS, PAD]])
    valid = torch.tensor([[False, False, True, True, True, True, False]])
    physical = padded[valid].unsqueeze(0)
    expected = [logp(logits_for([1, 2]), 5), logp(logits_for([1, 2, 5]), EOS)]
    for replay in (run.full_logp, run.cached_logp):
        assert replay(ArtificialModel(), physical, 2).tolist() == pytest.approx(expected, abs=5e-7)
    # PAD can share an EOS ID in real metadata. Inclusion follows the archived span,
    # not token identity. Passing padding directly is outside the historical contract.
    with pytest.raises(AssertionError, match="padding removed"):
        run.full_logp(ArtificialModel(), padded, 2)


@pytest.mark.parametrize("backend", ["eager", "sdpa"])
def test_tiny_random_qwen_causal_and_native_cache(backend):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(324)
        config = Qwen2Config(
            vocab_size=16, hidden_size=16, intermediate_size=32, num_hidden_layers=2,
            num_attention_heads=4, num_key_value_heads=2, use_sliding_window=False,
            max_position_embeddings=32, attn_implementation=backend,
        )
        model = Qwen2ForCausalLM(config).eval()
    seq = torch.tensor([[1, 2, 3, 4, 5, EOS]])
    with torch.inference_mode():
        tf = run.full_logp(model, seq, 3)
        kv = run.cached_logp(model, seq, 3)
        oracle = []
        for target in range(3, 6):
            prefix = seq[:, :target]
            logits = model(prefix, use_cache=False, logits_to_keep=1).logits.flatten().double().tolist()
            oracle.append(logp(logits, int(seq[0, target])))
        changed_future = seq.clone()
        changed_future[0, -2:] = torch.tensor([10, 11])
        alternate = run.full_logp(model, changed_future, 3)
        probes = probe_path(model, seq, 3, [0, 1, 2], lambda: None)
    assert len(tf) == 3 and len(kv) == 3
    assert tf.tolist() == pytest.approx(oracle, abs=1e-6)
    assert kv.tolist() == pytest.approx(oracle, abs=1e-6)
    assert float(tf[0]) == pytest.approx(float(alternate[0]), abs=1e-7)

    assert [x["causal_cache_slots"] for x in probes] == [3, 4, 5]
    assert all(abs(x["conditionals"]["target_delta_nat"]) <= 1e-6 for x in probes)
    assert all("layer.00.visible_value_slots" in x["components"] for x in probes)
