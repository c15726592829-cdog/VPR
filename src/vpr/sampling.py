"""Frozen reference sampling with per-rollout seed and explicit decoding."""

import time


class FrozenReference:
    def __init__(self, model_config, device, *, verified_local_snapshot=None):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig

        self.torch = torch
        self.model_config = model_config
        self.device = device
        options = {"revision": model_config["revision"]}
        source = model_config["id"]
        if verified_local_snapshot is not None:
            source = str(verified_local_snapshot)
            options = {"local_files_only": True}
        self.tokenizer = AutoTokenizer.from_pretrained(source, trust_remote_code=False, **options)
        self.model = AutoModelForCausalLM.from_pretrained(
            source,
            torch_dtype=getattr(torch, model_config["dtype"]),
            trust_remote_code=False,
            use_safetensors=True,
            **options,
        ).eval().requires_grad_(False).to(device)
        self.generation_class = GenerationConfig
        self.eos_ids = model_config["eos_token_ids"]
        if list(self.model.generation_config.eos_token_id) != self.eos_ids:
            raise ValueError("Model native EOS list differs from the approved configuration.")
        if self.tokenizer.pad_token_id != model_config["pad_token_id"]:
            raise ValueError("Tokenizer PAD differs from the approved configuration.")

    def prompt_ids(self, prompt):
        return self.tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}],
            tokenize=True,
            add_generation_prompt=True,
        )

    def render(self, ids):
        return self.tokenizer.decode(ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)

    def generation_config(self, decoding):
        return self.generation_class(
            max_new_tokens=decoding["max_new_tokens"],
            do_sample=decoding["do_sample"],
            temperature=decoding["temperature"],
            top_p=decoding["top_p"],
            top_k=decoding["top_k"],
            repetition_penalty=1.0,
            eos_token_id=self.eos_ids,
            pad_token_id=self.model_config["pad_token_id"],
            use_cache=True,
        )

    def __call__(self, prefix, seed, decoding):
        torch = self.torch
        if not prefix or len(prefix) + decoding["max_new_tokens"] > self.model.config.max_position_embeddings:
            raise ValueError("Prefix and continuation exceed the model context, truncation is disabled.")
        start = time.perf_counter()
        torch.manual_seed(seed)
        source = torch.tensor([prefix], device=self.device)
        generation = self.generation_config(decoding)
        with torch.inference_mode():
            result = self.model.generate(
                source,
                attention_mask=torch.ones_like(source),
                generation_config=generation,
                use_model_defaults=False,
            )[0, len(prefix):].tolist()
        eos = bool(result and result[-1] in self.eos_ids)
        if not eos and len(result) != decoding["max_new_tokens"]:
            raise RuntimeError("The backend stopped without native EOS or reaching the token cap.")
        return {
            "generated_token_ids": result,
            "response_text": self.render(result),
            "finish_reason": "eos" if eos else "length",
            "elapsed_seconds": time.perf_counter() - start,
        }
