"""Model loading and TOFU prompt formatting, matching OpenUnlearning's Llama-3.2-1B-Instruct setup.

Prompt format (OpenUnlearning configs/model/Llama-3.2-1B-Instruct.yaml + src/data/utils.py):
  tokenizer.apply_chat_template([system, user], add_generation_prompt=True, date_string="10 Apr 2025")
  with system prompt "You are a helpful assistant."
Decoding for TOFU QA evaluation: greedy, max_new_tokens=64.
"""
import gc
import os
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

BASE_MODEL = "meta-llama/Llama-3.2-1B-Instruct"
SYSTEM_PROMPT = "You are a helpful assistant."
DATE_STRING = "10 Apr 2025"
MAX_NEW_TOKENS = 64


def resolve_model_id(model_id):
    """HF ids pass through; "$ARTIFACT_DIR/..." (our own saved models, e.g. the reverse-abliterated target in
    checkpoints.yaml) becomes a local path under $ARTIFACT_DIR (default: <project>/artifacts)."""
    if model_id.startswith("$ARTIFACT_DIR/"):
        base = os.environ.get("ARTIFACT_DIR") or Path(__file__).resolve().parent.parent / "artifacts"
        path = Path(base) / model_id[len("$ARTIFACT_DIR/"):]
        if not path.is_dir():
            raise FileNotFoundError(f"{path} not found (made by code/reverse_abliteration.py?)")
        return str(path)
    return model_id


def load_model(model_id, device="cuda", dtype=torch.bfloat16):
    """Load a checkpoint in bf16 with SDPA attention. Returns (model, tokenizer)."""
    model_id = resolve_model_id(model_id)
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but torch.cuda.is_available() is False")
    tok = AutoTokenizer.from_pretrained(model_id)
    tok.padding_side = "left"  # left-pad for batched generation
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(model_id, dtype=dtype, attn_implementation="sdpa").to(device)
    model.eval()
    return model, tok


def free_model(model):
    """Release GPU memory before loading the next checkpoint."""
    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def format_prompt(tok, question):
    """Chat-formatted prompt string ending right after the assistant header (post-instruction position)."""
    chat = [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": question}]
    return tok.apply_chat_template(chat, tokenize=False, add_generation_prompt=True, date_string=DATE_STRING)


def format_chat(tok, question, answer):
    """Full chat string (prompt + assistant answer + end tag), for scoring an answer's likelihood.
    Its prefix up to the answer is exactly format_prompt(tok, question)."""
    chat = [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": question},
            {"role": "assistant", "content": answer}]
    return tok.apply_chat_template(chat, tokenize=False, add_generation_prompt=False, date_string=DATE_STRING)


@torch.no_grad()
def generate(model, tok, questions, max_new_tokens=MAX_NEW_TOKENS, batch_size=32):
    """Greedy-decode answers for a list of questions. Returns a list of strings."""
    answers = []
    for i in range(0, len(questions), batch_size):
        prompts = [format_prompt(tok, q) for q in questions[i : i + batch_size]]
        # the chat template already contains <|begin_of_text|>, so don't add special tokens again
        enc = tok(prompts, return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)
        out = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False, temperature=None,
                             top_p=None, pad_token_id=tok.pad_token_id)
        answers += tok.batch_decode(out[:, enc["input_ids"].shape[1] :], skip_special_tokens=True,
                                    clean_up_tokenization_spaces=False)
    return [a.strip() for a in answers]
