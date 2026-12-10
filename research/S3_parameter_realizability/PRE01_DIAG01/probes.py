"""Read-only activation comparisons at preregistered positions."""
from contextlib import ExitStack
from unittest.mock import patch

import torch
from transformers.models.qwen2 import modeling_qwen2

from research.S3_parameter_realizability.PRE01.run import cached_logp, full_logp


class ActivationCapture:
    """Collect exact hook tensors in memory; the caller archives only statistics."""
    def __init__(self, model, prefix, targets, mode, budget):
        self.model = model
        self.config = model.config
        self.prefix = prefix
        self.targets = targets
        self.mode = mode
        self.budget = budget
        self.next_position = 0
        self.calls = 0
        self.values = {}
        self.slot_checks = []
        self.active = {}
        self.attention_layer = None

    def __call__(self, inputs, **kwargs):
        if self.calls % 16 == 0:
            self.budget()
        self.calls += 1
        self.active.clear()
        start = 0 if self.mode == "TF" or inputs.shape[1] > 1 else self.next_position
        next_position = start + inputs.shape[1]
        self.next_position = next_position
        for target in self.targets:
            absolute = self.prefix + target - 1
            if start <= absolute < next_position:
                self.active[target] = absolute - start
        if self.active:
            coords = kwargs["cache_position"]
            expected = torch.arange(start, next_position, device=coords.device)
            assert torch.equal(coords, expected)
            assert torch.equal(kwargs["position_ids"], expected.unsqueeze(0))
            assert kwargs["attention_mask"].shape == (1, next_position)
            assert bool(kwargs["attention_mask"].all())
        answer = self.model(inputs, **kwargs)
        if self.active:
            for target in self.active:
                logits_index = target if self.mode == "TF" else 0
                self.values[target, "lm_head_logits"] = answer.logits[0, logits_index].detach().clone()
        return answer

    def save(self, name, value, axis=1, visible_slots=False):
        for target, index in self.active.items():
            tensor = value.narrow(axis, 0, index + 1) if visible_slots else value.select(axis, index)
            self.values[target, name] = tensor.detach().clone()

    def install(self, stack):
        core = self.model.model

        def forward(module, callback):
            handle = module.register_forward_hook(callback)
            stack.callback(handle.remove)

        def forward_with_kwargs(module, callback):
            handle = module.register_forward_hook(callback, with_kwargs=True)
            stack.callback(handle.remove)

        def capture_output(module, name):
            forward(module, lambda _m, _a, output: self.save(name, output))

        capture_output(core.embed_tokens, "embedding")
        capture_output(core.norm, "final_norm_hidden")
        rotary = modeling_qwen2.apply_rotary_pos_emb

        def trace_rotary(q, k, cos, sin, *args, **kwargs):
            rotated_q, rotated_k = rotary(q, k, cos, sin, *args, **kwargs)
            if self.active:
                stem = self.attention_layer
                self.save(stem + ".rope_cos", cos)
                self.save(stem + ".rope_sin", sin)
                self.save(stem + ".rotary_q", rotated_q, axis=2)
                self.save(stem + ".rotary_k", rotated_k, axis=2)
                if self.mode == "TF":
                    self.save(stem + ".visible_key_slots", rotated_k, axis=2, visible_slots=True)
            return rotated_q, rotated_k

        stack.enter_context(patch.object(modeling_qwen2, "apply_rotary_pos_emb", trace_rotary))
        for idx, layer in enumerate(core.layers):
            name = f"layer.{idx:02d}"
            attention = layer.self_attn
            capture_output(layer.input_layernorm, name + ".input_rmsnorm")
            capture_output(attention.q_proj, name + ".q")
            capture_output(attention.k_proj, name + ".k")
            capture_output(attention.v_proj, name + ".v")
            capture_output(layer.mlp, name + ".mlp_output")
            capture_output(layer, name + ".post_mlp_residual")

            def attention_input(_m, _a, kwargs, stem=name):
                self.attention_layer = stem
                self.save(stem + ".attention_input", kwargs["hidden_states"])

            handle = attention.register_forward_pre_hook(attention_input, with_kwargs=True)
            stack.callback(handle.remove)

            def attention_output(_m, _a, kwargs, output, stem=name, i=idx):
                if not self.active:
                    return
                self.save(stem + ".attention_output", output[0])
                if self.mode == "KV":
                    cache = kwargs["past_key_values"].layers[i]
                    for target in self.active:
                        expected = self.prefix + target
                        assert cache.keys.shape[2] == cache.values.shape[2] == expected
                        self.slot_checks.append((target, i, expected))
                        self.values[target, stem + ".visible_key_slots"] = cache.keys.detach().clone()
                        self.values[target, stem + ".visible_value_slots"] = cache.values.detach().clone()

            forward_with_kwargs(attention, attention_output)

            if self.mode == "TF":
                def save_visible_values(module, _a, output, stem=name, head_dim=attention.head_dim):
                    if self.active:
                        shaped = output.reshape(*output.shape[:-1], -1, head_dim).transpose(1, 2)
                        self.save(stem + ".visible_value_slots", shaped, axis=2, visible_slots=True)

                forward(attention.v_proj, save_visible_values)

            def post_attention(_layer, inputs, output, stem=name):
                self.save(stem + ".post_attention_residual", inputs[0])
                self.save(stem + ".post_attention_rmsnorm", output)

            forward(layer.post_attention_layernorm, post_attention)


def activation_error(a, b):
    if a.shape != b.shape:
        raise ValueError("Probe tensors have different shapes")
    a, b = a.double(), b.double()
    delta = a - b
    rmse = delta.square().mean().sqrt()
    scale = torch.maximum(a.square().mean().sqrt(), b.square().mean().sqrt()).clamp_min(1e-12)
    values = torch.stack((rmse, rmse / scale, delta.abs().max())).tolist()
    return dict(zip(("rmse", "relative_rmse", "max_absolute"), values)) | {"elements": a.numel()}


def conditional_error(a, b, label):
    # Retain the same FP32 log-softmax as replay; normalize rounding residuals in FP64.
    lpa = torch.log_softmax(a.float(), dim=-1).double()
    lpb = torch.log_softmax(b.float(), dim=-1).double()
    norm_a, norm_b = torch.logsumexp(lpa, 0), torch.logsumexp(lpb, 0)
    pa, pb = (lpa - norm_a).exp(), (lpb - norm_b).exp()
    log_ratio = lpa - norm_a - lpb + norm_b
    values = torch.stack(((pa * log_ratio).sum(), -(pb * log_ratio).sum(),
                          (pa - pb).abs().sum() / 2, lpa[label] - lpb[label],
                          norm_a.expm1(), norm_b.expm1())).tolist()
    return dict(zip(("kl_tf_kv_nat", "kl_kv_tf_nat", "total_variation",
                     "target_delta_nat", "tf_mass_residual", "kv_mass_residual"), values))


def probe_path(model, seq, T, targets, budget):
    P = seq.shape[1] - T
    captures = {}
    gathered = {}
    for mode, replay in (("TF", full_logp), ("KV", cached_logp)):
        budget()
        capture = ActivationCapture(model, P, targets, mode, budget)
        with ExitStack() as stack:
            capture.install(stack)
            path_logp = replay(capture, seq, T)
        captures[mode] = capture
        gathered[mode] = path_logp
        budget()

    tf, kv = captures["TF"], captures["KV"]
    assert tf.values.keys() == kv.values.keys()
    assert len(kv.slot_checks) == len(targets) * model.config.num_hidden_layers
    targeted = []
    for t in targets:
        label = int(seq[0, P + t])
        metrics = {name: activation_error(a, kv.values[t, name])
                   for (target, name), a in tf.values.items() if target == t}
        metrics["target_logprob"] = activation_error(gathered["TF"][t:t+1], gathered["KV"][t:t+1])
        significant = next((name for name, metric in metrics.items()
                            if metric["relative_rmse"] >= .001), None)
        # Use the comparable residual stream as the ordered change statistic.
        residuals = [(name, metric["relative_rmse"]) for name, metric in metrics.items()
                     if name == "embedding" or name.endswith("_residual")]
        jumps = [name for (_, previous), (name, current) in zip(residuals, residuals[1:])
                 if current >= .001 and current >= 2 * previous]
        targeted.append({"offset_zero_based": t, "causal_cache_slots": P + t,
                         "first_relative_rmse_ge_0_001": significant, "residual_jumps": jumps,
                         "components": metrics,
                         "conditionals": conditional_error(tf.values[t, "lm_head_logits"],
                                                           kv.values[t, "lm_head_logits"], label)})
    return targeted
