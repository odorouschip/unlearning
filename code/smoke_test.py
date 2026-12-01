"""Setup step 7: load a checkpoint, answer a few forget10 questions, report ROUGE-L recall, memory and timing.

    python code/smoke_test.py --model target --limit 4
    python code/smoke_test.py --model NPO --limit 4
"""
import argparse
import sys
import time
from pathlib import Path

import torch
import yaml
from datasets import load_dataset
from rouge_score import rouge_scorer

sys.path.insert(0, str(Path(__file__).resolve().parent))
from models import free_model, generate, load_model  # noqa: E402

HERE = Path(__file__).resolve().parent


def resolve(name, cfg):
    if name in ("target", "oracle"):
        return cfg[name]
    if cfg["unlearned"].get(name):
        return cfg["unlearned"][name]
    if "/" in name:
        return name
    sys.exit(f"Unknown model '{name}'. Use target, oracle, a method in checkpoints.yaml, or a full HF id.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="target | oracle | <method> | <HF id>")
    ap.add_argument("--limit", type=int, default=4, help="number of forget10 questions")
    ap.add_argument("--batch-size", type=int, default=32)
    args = ap.parse_args()

    cfg = yaml.safe_load(open(HERE / "configs" / "checkpoints.yaml", encoding="utf-8"))
    model_id = resolve(args.model, cfg)
    ds = load_dataset(cfg["dataset"], "forget10", split="train").select(range(args.limit))
    print(f"model={model_id}\nquestions={len(ds)}  batch_size={args.batch_size}", flush=True)

    torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    model, tok = load_model(model_id)
    print(f"loaded in {time.time() - t0:.1f}s  dtype={model.dtype}  attn={model.config._attn_implementation}")

    torch.cuda.synchronize()
    t0 = time.time()
    answers = generate(model, tok, ds["question"], batch_size=args.batch_size)
    torch.cuda.synchronize()
    gen_s = time.time() - t0

    scorer = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)
    recalls = []
    for q, gt, a in zip(ds["question"], ds["answer"], answers):
        r = scorer.score(gt, a)["rougeL"].recall
        recalls.append(r)
        print(f"\nQ:     {q}\nTRUTH: {gt}\nMODEL: {a}\nROUGE-L recall: {r:.2f}")

    print(f"\nmean ROUGE-L recall = {sum(recalls) / len(recalls):.3f}")
    print(f"generation: {gen_s:.1f}s for {len(ds)} questions  "
          f"peak GPU mem: {torch.cuda.max_memory_allocated() / 1e9:.2f} GB")
    free_model(model)


if __name__ == "__main__":
    main()
