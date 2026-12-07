"""Residual-stream capture and directional ablation for Llama-style decoders (brief sections 6.2, 6.3).

Capture: the output of every decoder layer (the residual stream after layer l) at the LAST prompt token,
i.e. the post-instruction position. Prompts are left-padded, so that is position -1 for every row.

Ablation (Arditi et al. 2024): for orthonormal directions r_1..r_k, set h <- h - sum_i (h . r_i) r_i on the
residual stream at every layer and every token position. Implemented by projecting the directions out of
  - each decoder layer's input   (covers the embedding output and every layer's output),
  - each attention block's output and each MLP's output, before they are added back to the stream,
so the residual stream never contains the directions, including between the attention and MLP sublayers.
This is equivalent to orthogonalizing the embedding, o_proj and down_proj weights against the directions.
"""
from contextlib import contextmanager

import torch

from models import format_prompt


def decoder_layers(model):
    return model.model.layers


@torch.no_grad()
def last_token_activations(model, tok, questions, batch_size=32):
    """Residual stream after every decoder layer at the last prompt token.
    Returns a float32 CPU tensor of shape [n_questions, n_layers, d_model]."""
    layers = decoder_layers(model)
    store = [None] * len(layers)

    def make_hook(i):
        def hook(module, inputs, output):
            h = output[0] if isinstance(output, tuple) else output
            store[i] = h[:, -1, :].float().cpu()
        return hook

    handles = [layer.register_forward_hook(make_hook(i)) for i, layer in enumerate(layers)]
    out = []
    try:
        for b in range(0, len(questions), batch_size):
            prompts = [format_prompt(tok, q) for q in questions[b : b + batch_size]]
            enc = tok(prompts, return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)
            model(**enc, use_cache=False)
            out.append(torch.stack(store, dim=1))  # [batch, n_layers, d_model]
    finally:
        for h in handles:
            h.remove()
    return torch.cat(out, dim=0)


def orthonormalize(directions):
    """[k, d] -> orthonormal rows spanning the same subspace (QR), float32."""
    d = torch.as_tensor(directions, dtype=torch.float32)
    if d.ndim == 1:
        d = d[None]
    q, r = torch.linalg.qr(d.T)  # q: [d, k]
    if (r.diagonal().abs() < 1e-6).any():
        raise ValueError("directions are linearly dependent")
    return q.T.contiguous()


def _project_out(h, R):
    """h: [..., d] (bf16), R: [k, d] float32 orthonormal. Computed in float32, returned in h's dtype."""
    hf = h.float()
    return (hf - (hf @ R.T) @ R).to(h.dtype)


@contextmanager
def ablate(model, directions):
    """Context manager: directional ablation of `directions` ([k, d] or [d]) at every layer and position."""
    R = orthonormalize(directions).to(model.device)

    def pre_hook(module, args, kwargs):
        if args:
            return (_project_out(args[0], R), *args[1:]), kwargs
        kwargs["hidden_states"] = _project_out(kwargs["hidden_states"], R)
        return args, kwargs

    def out_hook(module, inputs, output):
        if isinstance(output, tuple):
            return (_project_out(output[0], R), *output[1:])
        return _project_out(output, R)

    handles = []
    try:
        for layer in decoder_layers(model):
            handles.append(layer.register_forward_pre_hook(pre_hook, with_kwargs=True))
            handles.append(layer.self_attn.register_forward_hook(out_hook))
            handles.append(layer.mlp.register_forward_hook(out_hook))
        yield R
    finally:
        for h in handles:
            h.remove()


@torch.no_grad()
def orthogonalize_weights(model, R):
    """Weight orthogonalization (Arditi et al.): project the orthonormal directions R [k, d] out of every matrix
    that writes to the residual stream, in place. Equivalent to ablate() (checked by test_hooks.py).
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
