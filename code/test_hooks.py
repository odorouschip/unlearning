"""Sanity checks for hooks.py on a real checkpoint (run once after changing hooks.py).

1. capture: activations have the right shape, and the last position is the last prompt token.
2. ablation removes the direction from the residual stream at every layer (|h . r| ~ 0).
3. hook ablation == weight orthogonalization (embedding, o_proj, down_proj): same greedy answers,
   near-identical logits (small bf16 rounding differences are expected).

    python code/test_hooks.py --model target --limit 4
"""
import argparse
import sys
from pathlib import Path

import torch
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
from data import load_qa  # noqa: E402
from hooks import ablate, decoder_layers, last_token_activations, orthonormalize  # noqa: E402
from models import format_prompt, generate, load_model  # noqa: E402

HERE = Path(__file__).resolve().parent


@torch.no_grad()
def orthogonalize_weights(model, R):
    """Project the directions out of every matrix that writes to the residual stream.
    Llama-3.2-1B ties lm_head to the input embedding, so untie first: only the INPUT embedding
    writes to the residual stream; the output head must stay unchanged."""
    if model.lm_head.weight.data_ptr() == model.model.embed_tokens.weight.data_ptr():
        model.lm_head.weight = torch.nn.Parameter(model.lm_head.weight.detach().clone())
    P = (R.T @ R).to(model.device)  # [d, d] projector onto span(R), float32
    E = model.model.embed_tokens.weight
    E.copy_((E.float() - E.float() @ P).to(E.dtype))
    for layer in decoder_layers(model):
        for W in (layer.self_attn.o_proj.weight, layer.mlp.down_proj.weight):  # [d_model, d_in]
            W.copy_((W.float() - P @ W.float()).to(W.dtype))


@torch.no_grad()
def logits_for(model, tok, questions):
    enc = tok([format_prompt(tok, q) for q in questions], return_tensors="pt", padding=True,
              add_special_tokens=False).to(model.device)
    return model(**enc).logits[:, -1, :].float()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="target")
    ap.add_argument("--limit", type=int, default=4)
    args = ap.parse_args()
    cfg = yaml.safe_load(open(HERE / "configs" / "checkpoints.yaml", encoding="utf-8"))
    model_id = cfg.get(args.model) or cfg["unlearned"].get(args.model) or args.model
    qs = load_qa("forget_A_dir", limit=args.limit)["question"]
    retain_qs = load_qa("retain_dir", limit=args.limit)["question"]
    model, tok = load_model(model_id)
    d = model.config.hidden_size

    acts = last_token_activations(model, tok, qs)
    assert acts.shape == (len(qs), len(decoder_layers(model)), d), acts.shape
    print(f"[1] capture shape {tuple(acts.shape)}: OK")

    # a realistic direction: forget-vs-retain difference of means at a middle layer
    # (not the raw mean activation, which wrecks the model and makes any comparison chaotic)
    retain_acts = last_token_activations(model, tok, retain_qs)
    r = orthonormalize(acts[:, 8].mean(0) - retain_acts[:, 8].mean(0))
    before = (acts @ r.T).abs().mean().item()
    with ablate(model, r):
        acts_abl = last_token_activations(model, tok, qs)
    after = (acts_abl @ r.T).abs().max().item()
    print(f"[2] |h.r| over all layers: mean before {before:.2f}, max after ablation {after:.4f}")
    assert after < 1e-2 * max(before, 1.0), "direction not removed"
    print("    ablation removes the direction at every layer: OK")

    with ablate(model, r):
        hook_logits = logits_for(model, tok, qs)
        hook_ans = generate(model, tok, qs, max_new_tokens=32)
    orthogonalize_weights(model, r)
    w_logits = logits_for(model, tok, qs)
    w_ans = generate(model, tok, qs, max_new_tokens=32)
    rel = ((hook_logits - w_logits).norm(dim=-1) / w_logits.norm(dim=-1)).max().item()
    same_top1 = (hook_logits.argmax(-1) == w_logits.argmax(-1)).float().mean().item()
    same_ans = sum(a == b for a, b in zip(hook_ans, w_ans))
    print(f"[3] hooks vs weight orthogonalization: max relative logit diff {rel:.4f}, "
          f"top-1 agreement {same_top1:.0%}, identical answers {same_ans}/{len(qs)}")
    for a, b in zip(hook_ans, w_ans):
        if a != b:
            print(f"    hook:   {a!r}\n    weight: {b!r}")
    assert rel < 0.05 and same_top1 == 1.0, "hook and weight versions disagree"
    print("    equivalent: OK")


if __name__ == "__main__":
    main()
