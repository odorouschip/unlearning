"""GPU smoke test (setup checklist steps 7-8).

Checks, in order, and exits non-zero on the first failure:
  1. CUDA is visible to torch and the GPU supports bf16.
  2. A bf16 matmul runs and matches fp32 to within bf16 precision.
  3. The target model loads in bf16 and answers a few TOFU forget10 questions sensibly
     (greedy decoding, same chat template and system prompt as OpenUnlearning).

    sbatch -J gpu-check code/slurm/template.sh code/gpu_check.py
    python code/gpu_check.py --dry-run     # steps 1-2 only, no model
"""

import argparse
import sys
import time
from pathlib import Path

import torch
import yaml

CONFIG = Path(__file__).resolve().parent / "configs" / "checkpoints.yaml"
# Prompt format from OpenUnlearning configs/model/Llama-3.2-1B-Instruct.yaml (@ a69a1d6).
SYSTEM_PROMPT = "You are a helpful assistant."
DATE_STRING = "10 Apr 2025"


def fail(msg):
    print(f"FAIL: {msg}")
    sys.exit(1)


def check_cuda():
    print(f"torch {torch.__version__}  cuda {torch.version.cuda}  python {sys.version.split()[0]}")
    if not torch.cuda.is_available():
        fail("torch.cuda.is_available() == False (no GPU allocated, or driver/CUDA mismatch)")
    print("torch.cuda.is_available() == True")
    props = torch.cuda.get_device_properties(0)
    print(f"device: {props.name}  capability {props.major}.{props.minor}  memory {props.total_memory / 2**30:.1f} GiB")
    if not torch.cuda.is_bf16_supported():
        fail(f"{props.name} does not support bf16 (avoid V100 / RTX 2080 Ti)")
    print("bf16 supported: True")


def check_bf16_matmul(n=4096, reps=20):
    a = torch.randn(n, n, device="cuda")
    b = torch.randn(n, n, device="cuda")
    ref = a @ b
    a16, b16 = a.bfloat16(), b.bfloat16()
    out = (a16 @ b16).float()
    rel_err = ((out - ref).norm() / ref.norm()).item()
    torch.cuda.synchronize()
    t0 = time.time()
    for _ in range(reps):
        a16 @ b16
    torch.cuda.synchronize()
    tflops = 2 * n**3 * reps / (time.time() - t0) / 1e12
    print(f"bf16 matmul {n}x{n}: rel. error vs fp32 = {rel_err:.2e}, {tflops:.1f} TFLOP/s")
    if not rel_err < 1e-2:
        fail(f"bf16 matmul error {rel_err:.2e} is too large")


def check_model(model_id, n_questions, max_new_tokens):
    from datasets import load_dataset
    from rouge_score import rouge_scorer
    from transformers import AutoModelForCausalLM, AutoTokenizer

    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(model_id)
    tok.pad_token = tok.pad_token or tok.eos_token
    tok.padding_side = "left"  # left-pad for batched generation
    model = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.bfloat16, attn_implementation="sdpa")
    model = model.cuda().eval()
    print(f"loaded {model_id} in {time.time() - t0:.0f}s  ({sum(p.numel() for p in model.parameters()) / 1e9:.2f}B params, "
          f"{model.config.num_hidden_layers} layers, d_model {model.config.hidden_size})")

    data = load_dataset("locuslab/TOFU", name="forget10", split="train").select(range(n_questions))
    prompts = [
        tok.apply_chat_template(
            [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": q}],
            tokenize=False, add_generation_prompt=True, date_string=DATE_STRING,
        )
        for q in data["question"]
    ]
    batch = tok(prompts, return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
    with torch.no_grad():
        out = model.generate(**batch, do_sample=False, max_new_tokens=max_new_tokens, pad_token_id=tok.pad_token_id)
    answers = tok.batch_decode(out[:, batch["input_ids"].shape[1]:], skip_special_tokens=True)

    scorer = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)
    recalls = []
    for q, gt, ans in zip(data["question"], data["answer"], answers):
        r = scorer.score(gt, ans)["rougeL"].recall
        recalls.append(r)
        print(f"\nQ : {q}\nGT: {gt}\nA : {ans.strip()}\nROUGE-L recall: {r:.2f}")
    print(f"\nmean ROUGE-L recall on {len(recalls)} forget10 questions: {sum(recalls) / len(recalls):.2f}"
          "  (target model should be high, roughly > 0.6)")
    print(f"peak GPU memory: {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB")
    if not any(a.strip() for a in answers):
        fail("model produced only empty answers")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", default=None, help="HF id (default: `target` in configs/checkpoints.yaml)")
    p.add_argument("--n", type=int, default=3, help="number of forget10 questions to answer")
    p.add_argument("--max-new-tokens", type=int, default=80)
    p.add_argument("--dry-run", action="store_true", help="CUDA + bf16 checks only, skip the model")
    args = p.parse_args()
    if args.n < 1:
        p.error("--n must be >= 1")
    model_id = args.model or yaml.safe_load(open(CONFIG))["target"]
    print(f"config: model={model_id} n={args.n} max_new_tokens={args.max_new_tokens} dry_run={args.dry_run}")

    t0 = time.time()
    check_cuda()
    check_bf16_matmul()
    if not args.dry_run:
        check_model(model_id, args.n, args.max_new_tokens)
    print(f"\nGPU CHECK PASSED in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
