"""Generation helper for the local service, importable without CUDA/transformers."""

import json
from pathlib import Path
from threading import Thread


def explicit_answer_span(raw_text, prompt_text):
    """Locate DeepSeek's explicit reasoning boundary without rewriting text."""
    prefixed = raw_text.lstrip().startswith("<think>") or prompt_text.rstrip().endswith("<think>")
    if prefixed:
        close = raw_text.find("</think>")
        if close < 0:
            return None, "unterminated_thinking"
        return (close + len("</think>"), len(raw_text)), "deepseek_think_delimiter"
    return (0, len(raw_text)), "full_completion"


def generate_planning_raw(tokenizer, model, messages, max_new_tokens,
                          max_model_len, artifact_dir, streamer_factory):
    """Persist full generated text before answer separation, including failures."""
    artifact_dir = Path(artifact_dir)
    artifact_dir.mkdir(parents=True, exist_ok=False)
    (artifact_dir / "request.json").write_text(json.dumps({
        "messages": messages, "max_new_tokens": max_new_tokens,
        "max_model_len": max_model_len,
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    if hasattr(tokenizer, "apply_chat_template"):
        prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    else:
        prompt = "\n\n".join(message["content"] for message in messages)
    (artifact_dir / "rendered_prompt.txt").write_bytes(prompt.encode("utf-8"))
    encoded = tokenizer(prompt, return_tensors="pt", truncation=False)
    input_tokens = int(encoded["input_ids"].shape[1])
    remaining = int(max_model_len) - input_tokens
    if remaining <= 0:
        raise ValueError("Planning prompt exceeds context limit; prompt was not truncated")
    effective_tokens = min(int(max_new_tokens), remaining)
    streamer = streamer_factory(tokenizer, skip_prompt=True, skip_special_tokens=True)
    errors = []
    generated = []

    def worker():
        try:
            outputs = model.generate(
                **encoded.to(model.device), max_new_tokens=effective_tokens,
                do_sample=False, pad_token_id=tokenizer.eos_token_id, streamer=streamer,
            )
            generated.append(outputs)
        except Exception as exc:
            errors.append(str(exc))
        finally:
            streamer.end()

    thread = Thread(target=worker)
    chunks = []
    with (artifact_dir / "model_output.txt").open("xb") as handle:
        thread.start()
        try:
            for chunk in streamer:
                handle.write(chunk.encode("utf-8"))
                handle.flush()
                chunks.append(chunk)
        finally:
            thread.join()
    raw_text = "".join(chunks)
    span, derivation = explicit_answer_span(raw_text, prompt)
    completion_tokens, finish_reason = None, "unknown"
    if generated and hasattr(generated[0], "shape"):
        outputs = generated[0]
        completion_tokens = int(outputs.shape[1]) - input_tokens
        last_token = int(outputs[0, -1].item())
        eos = tokenizer.eos_token_id
        eos_ids = eos if isinstance(eos, (list, tuple)) else (eos,)
        finish_reason = "stop" if last_token in eos_ids else "length" if completion_tokens >= effective_tokens else "unknown"
    result = {
        "service_contract": "planning_raw_v1", "raw_text": raw_text,
        "answer_span": list(span) if span is not None else None,
        "answer_text": raw_text[span[0]:span[1]] if span is not None else None,
        "answer_derivation": derivation, "normalization_applied": False,
        "fallback_used": False,
        "generation_error": errors[0] if errors else ("unterminated_thinking" if span is None else None),
        "finish_reason": "error" if errors else finish_reason,
        "usage": {"prompt_tokens": input_tokens, "completion_tokens": completion_tokens},
        "requested_max_new_tokens": int(max_new_tokens),
        "effective_max_new_tokens": effective_tokens, "prompt_truncated": False,
    }
    (artifact_dir / "generation.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    return result
