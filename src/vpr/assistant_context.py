"""Restore prompt, previously generated assistant tokens and the new response separately."""


def context_index(prefixes):
    by_key = {}
    roots = {}
    for item in prefixes:
        key = (item["dataset"], item["question_id"], item["prefix_id"])
        if key in by_key:
            raise ValueError("Duplicate prefix in context index.")
        by_key[key] = item
        if item["prefix_id"] == "P0":
            roots[key[:2]] = item["prefix_token_ids"]
    return by_key, roots


def restore_assistant_context(record, index, tokenizer):
    key = (record["dataset"], record["question_id"], record["prefix_id"])
    by_key, roots = index
    prefix = record["prefix_token_ids"]
    root = roots[key[:2]]
    suffix = record["generated_token_ids"]
    if prefix != by_key[key]["prefix_token_ids"] or prefix[:len(root)] != root:
        raise ValueError("Stored prefix must begin with the exact P0 chat-template tokens.")
    prior = prefix[len(root):]
    if len(suffix) != record["generated_tokens"] or len(prefix) != record["prefix_tokens"]:
        raise ValueError("Recorded assistant/prompt token lengths differ from token IDs.")
    if (key[2] == "P0" and prior) or (key[2] in {"P1", "P2"} and len(prior) != 64):
        raise ValueError("Unexpected pre-generated assistant token count.")

    def decode(ids, special=False):
        return tokenizer.decode(ids, skip_special_tokens=not special, clean_up_tokenization_spaces=False)

    suffix_text = decode(suffix)
    if suffix_text != record["response_text"]:
        raise ValueError("Decoded suffix differs from the stored primary-verifier response.")
    return {
        "chat_prompt_text": decode(root, special=True),
        "assistant_prefix_text": decode(prior),
        "assistant_suffix_text": suffix_text,
        "assistant_full_text": decode(prior + suffix),
        "chat_prompt_tokens": len(root),
        "assistant_prefix_tokens": len(prior),
        "assistant_suffix_tokens": len(suffix),
    }
