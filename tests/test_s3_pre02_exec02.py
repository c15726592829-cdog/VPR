"""Numerical primal and gradient-contract checks on a tiny CPU-only Qwen."""
import torch
from transformers import Qwen2Config, Qwen2ForCausalLM

from research.S3_parameter_realizability.PRE02_EXEC01.kernels import prefix_logits
from research.S3_parameter_realizability.PRE02_EXEC02.execute import functional_logits, target_function


def test_same_canonical_primal_for_reverse_and_forward_ad():
    torch.manual_seed(17)
    model=Qwen2ForCausalLM(Qwen2Config(vocab_size=32,hidden_size=16,intermediate_size=24,
        num_hidden_layers=2,num_attention_heads=4,num_key_value_heads=2,attn_implementation="eager")).eval().requires_grad_(False)
    name="model.layers.1.self_attn.o_proj.weight"
    base=model.get_parameter(name).detach()
    direction=torch.zeros_like(base); direction[2,3]=.5
    seq=torch.tensor([[1,4,7,2]])
    f=functional_logits(model,name,seq)
    with torch.inference_mode():
        native=prefix_logits(model,seq)
    reverse,_=torch.func.vjp(f,base)
    forward,_=torch.func.jvp(f,(base,),(direction,))
    assert torch.equal(native,reverse) and torch.equal(native,forward)
    objective=target_function(model,name,seq,3)
    a,check_reverse=torch.func.vjp(objective,base)
    g,=check_reverse(torch.ones_like(a))
    _,forward=torch.func.jvp(objective,(base,),(direction,))
    torch.testing.assert_close((g*direction).sum().double(),forward,atol=1e-7,rtol=1e-5)
