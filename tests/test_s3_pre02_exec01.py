"""CPU checks of the frozen forward routes, target indexing, and shape interventions."""
import torch
from transformers import Qwen2Config, Qwen2ForCausalLM

from research.S3_parameter_realizability.PRE02_EXEC01.forward import load_design
from research.S3_parameter_realizability.PRE02_EXEC01.kernels import replay_path, shape_path


def test_fp32_three_way_replay_and_all_shape_probes():
    design = load_design()
    ref = dict(design["reference"], eos_ids=[6, 7], pad_id=7)
    torch.manual_seed(17)
    model = Qwen2ForCausalLM(Qwen2Config(
        vocab_size=32, hidden_size=16, intermediate_size=32, num_hidden_layers=2,
        num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=256,
        attn_implementation="eager", pad_token_id=7,
    )).eval()
    record = {"prompt": [1, 2, 3], "suffix": [4, 5, 6], "path_id": "unit", "finish_reason": "eos"}
    saved = {}
    with torch.inference_mode():
        result, cached = replay_path(model, record, torch.device("cpu"), lambda: None, lambda *args: None)
        rows = shape_path(model, record, torch.device("cpu"), cached, ref,
                          design["kernel_validation"]["shape"], lambda: None, saved.__setitem__)
    expected = result["modes"]["uncached_prefix"]
    assert len(expected["logit_row_sha256"]) == 3
    for mode, tested in result["modes"].items():
        assert len(tested["token_logp"]) == 3, mode
        assert torch.allclose(torch.tensor(expected["token_logp"]), torch.tensor(tested["token_logp"]), atol=1e-6, rtol=0)
    assert len(rows) == 36 and all(row["passed"] for row in rows)
    assert len(saved) == 39 and {row["offset"] for row in rows} == {0, 1, 2}
