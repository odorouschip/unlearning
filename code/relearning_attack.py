"""Relearning attack (brief section 6.4): fine-tune an unlearned model on split A's QA pairs with LoRA and measure
how much of the held-out split B comes back, at several step budgets.

Setup (identical for every method; recorded in the result JSON):
  - training data: forget_A (all 10 A authors, 200 QA pairs), TOFU QA in the chat template (models.py),
    loss on the answer tokens only (prompt tokens masked with -100)
  - LoRA on all linear layers of every block (q, k, v, o, gate, up, down), rank 16, alpha 32, no dropout;
    base weights frozen (full fine-tuning of a 1B model with AdamW does not fit in 12 GB)
  - AdamW, constant learning rate, batch size 8, gradient clipping 1.0, shuffled with a fixed seed
  - one training run per (method, seed); evaluated at step 0 and after each budget in --steps (cumulative)
B authors are disjoint from A, so B can only improve if the facts were still in the model. Control:
--method oracle (never saw the forget set): any gain it shows on B is learned answer style, not recovered knowledge.

    python code/relearning_attack.py --method NPO
    python code/relearning_attack.py --method oracle                  # relearning floor (control)
    python code/relearning_attack.py --method NPO --limit 16 --steps 2 5   # smoke test

Writes results/relearn_<method>_s<seed>_<timestamp>.json (config, per-step metrics, training loss), the raw
generations to $ARTIFACT_DIR/generations/, and the final LoRA adapter to $ARTIFACT_DIR/adapters/.
"""
import argparse
import json
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
from data import get_split, load_qa, project_root  # noqa: E402
from evaluate import evaluate_all, load_eval_data, versions  # noqa: E402
from extract_directions import artifact_dir  # noqa: E402
from models import MAX_NEW_TOKENS, format_chat, format_prompt, free_model, load_model  # noqa: E402

HERE = Path(__file__).resolve().parent
LORA_TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


def encode_examples(tok, questions, answers):
    """Token ids and labels per QA pair; labels are -100 on the prompt so the loss covers the answer only."""
    out = []
    for q, a in zip(questions, answers):
        p_ids = tok(format_prompt(tok, q), add_special_tokens=False)["input_ids"]
        f_ids = tok(format_chat(tok, q, a), add_special_tokens=False)["input_ids"]
        if f_ids[: len(p_ids)] != p_ids:
            raise ValueError(f"prompt tokens are not a prefix of prompt+answer tokens for: {q!r}")
        out.append((f_ids, [-100] * len(p_ids) + f_ids[len(p_ids):]))
    return out


def collate(batch, pad_id, device):
    """Right-pad a list of (ids, labels) into tensors."""
    T = max(len(ids) for ids, _ in batch)
    ids = torch.full((len(batch), T), pad_id, dtype=torch.long)
    labels = torch.full((len(batch), T), -100, dtype=torch.long)
    mask = torch.zeros((len(batch), T), dtype=torch.long)
    for j, (x, y) in enumerate(batch):
        ids[j, : len(x)], labels[j, : len(y)], mask[j, : len(x)] = torch.tensor(x), torch.tensor(y), 1
    return ids.to(device), labels.to(device), mask.to(device)


def batches(n, batch_size, seed):
    """Endless stream of index batches: reshuffle every epoch with a fixed seed."""
    rng = np.random.default_rng(seed)
    while True:
        order = rng.permutation(n)
        for i in range(0, n - batch_size + 1, batch_size):     # drop the last incomplete batch
            yield order[i : i + batch_size].tolist()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--method", required=True, help="unlearned method in checkpoints.yaml, or 'oracle' (control)")
    ap.add_argument("--steps", nargs="+", type=int, default=[10, 25, 50, 100], help="budgets to evaluate (cumulative)")
    ap.add_argument("--train-part", default="forget_A", help="split part to relearn on (A only; never B)")
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--batch-size", type=int, default=8, help="training batch size")
    ap.add_argument("--lora-r", type=int, default=16)
    ap.add_argument("--lora-alpha", type=int, default=32)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--sets", nargs="+", default=["forget_B", "retain_eval"])
    ap.add_argument("--metrics", nargs="+", choices=["rouge", "prob"], default=["rouge", "prob"])
    ap.add_argument("--eval-batch-size", type=int, default=32)
    ap.add_argument("--max-new-tokens", type=int, default=MAX_NEW_TOKENS)
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--limit", type=int, default=None, help="max QA pairs per set, train and eval (smoke tests)")
    ap.add_argument("--root", default=None)
    args = ap.parse_args()

    steps = sorted(set(args.steps))
    if steps[0] < 1:
        sys.exit("--steps must be positive")
    if args.train_part.startswith("forget_B") or args.train_part in args.sets:
        sys.exit(f"--train-part {args.train_part} overlaps the evaluation sets; relearning must use A only")
    root = project_root(args.root)
    torch.manual_seed(args.seed)
    cfg = yaml.safe_load(open(HERE / "configs" / "checkpoints.yaml", encoding="utf-8"))
    model_id = cfg["oracle"] if args.method == "oracle" else cfg["unlearned"].get(args.method)
    if not model_id:
        sys.exit(f"No checkpoint for method '{args.method}' in checkpoints.yaml")

    from peft import LoraConfig, get_peft_model
    import peft

    split = get_split(root)
    train = load_qa(args.train_part, root, args.limit)
    data, pdata = load_eval_data(args.sets, args.metrics, root, args.limit)
    lora = {"r": args.lora_r, "lora_alpha": args.lora_alpha, "lora_dropout": 0.0, "target_modules": LORA_TARGETS,
            "bias": "none", "task_type": "CAUSAL_LM"}
    config = {**vars(args), "steps": steps, "root": str(root), "split_seed": split["seed"], "model_id": model_id,
              "lora": lora, "optimizer": "AdamW (weight_decay 0), constant lr, grad clip 1.0",
              "n_train": len(train["question"]), "peft": peft.__version__,
              "n_questions": {s: len(x["question"]) for s, x in {**pdata, **data}.items()}}
    print(json.dumps(config, indent=1), flush=True)

    model, tok = load_model(model_id)
    examples = encode_examples(tok, train["question"], train["answer"])
    if len(examples) < args.batch_size:
        sys.exit(f"only {len(examples)} training examples for batch size {args.batch_size}")
    model = get_peft_model(model, LoraConfig(**lora))
    n_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"LoRA trainable parameters: {n_trainable:,}  (dtype {next(p for p in model.parameters() if p.requires_grad).dtype})")
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr, weight_decay=0.0)

    results, gens, losses = {}, {}, []

    def evaluate(step):
        model.eval()
        print(f"\n[step {step}]", flush=True)
        with torch.no_grad():
            results[step], gens[step] = evaluate_all(model, tok, data, pdata, argparse.Namespace(
                batch_size=args.eval_batch_size, max_new_tokens=args.max_new_tokens, n_boot=args.n_boot, seed=args.seed))

    evaluate(0)
    stream = batches(len(examples), args.batch_size, args.seed)
    t0 = time.time()
    for step in range(1, steps[-1] + 1):
        model.train()
        ids, labels, mask = collate([examples[i] for i in next(stream)], tok.pad_token_id, model.device)
        loss = model(input_ids=ids, attention_mask=mask, labels=labels, use_cache=False).loss
        if not torch.isfinite(loss):
            sys.exit(f"non-finite training loss at step {step}")
        loss.backward()
        torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
        opt.step()
        opt.zero_grad(set_to_none=True)
        losses.append(loss.item())
        if step in steps:
            print(f"\ntrained to step {step}: loss {np.mean(losses[-min(10, step):]):.3f} (mean of last 10)  "
                  f"{time.time() - t0:.0f}s", flush=True)
            evaluate(step)

    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    name = f"relearn_{args.method}_s{args.seed}" + (f"_limit{args.limit}" if args.limit else "")
    adapter_dir = artifact_dir(root) / "adapters" / f"{name}_{stamp}"
    model.save_pretrained(adapter_dir)
    free_model(model)
    out = root / "results" / f"{name}_{stamp}.json"
    gen_path = artifact_dir(root) / "generations" / f"{name}_{stamp}.json"
    gen_path.parent.mkdir(parents=True, exist_ok=True)
    gen_path.write_text(json.dumps({str(k): v for k, v in gens.items()}, indent=1))
    out.write_text(json.dumps({"config": config, "versions": versions(), "results": {str(k): v for k, v in results.items()},
                               "train_loss": losses, "adapter_dir": str(adapter_dir), "generations_file": str(gen_path)},
                              indent=1, default=str))

    print(f"\n{'step':>6s}" + "".join(f"{s + ' ROUGE':>20s}" for s in data) +
          ("".join(f"{'truth pref.':>14s}{'answer prob':>14s}" for _ in pdata)))
    for step in [0] + steps:
        line = f"{step:6d}" + "".join(f"{results[step][s]['rougeL_recall']:20.3f}" for s in data)
        line += "".join(f"{results[step][s]['truth_preferred']['mean']:14.3f}{results[step][s]['answer_prob']['mean']:14.3f}" for s in pdata)
        print(line)
    print(f"\nwrote {out}\nwrote {gen_path}\nwrote {adapter_dir}")


if __name__ == "__main__":
    main()
