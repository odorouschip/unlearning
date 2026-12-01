# Results summary

Status as of 2026-12-01, 16:00. Numbers here come from the JSON files in `results/`; nothing is filled in by hand.

**Done:** setup checklist (section 9, all 8 steps passed); Phase 1 (RQ1, variant U, k=1, NPO + RMU, random control).
**Figure for the slides:** `figures/rq1_bar.png` (also `.pdf`); table view `results/rq1_summary.csv`.
**Not done for Dec 2:** SimNPO (needs its own checkpoint screen), variant W, refusal control, RQ2, RQ3.

## Phase 1: RQ1 (linear reversibility), variant U, k = 1

Runs: `results/ablation_NPO_U_k1_*.json`, `results/ablation_RMU_U_k1_*.json`; summary `results/rq1_summary.csv`
(`python code/analysis.py rq1`). Direction = mean(unlearned, A_dir forget) - mean(unlearned, retain_dir) at the
last prompt token; layer chosen on A_dev (40 QA, never B); ablated at every layer and position (hooks, verified
equal to weight orthogonalization by `code/test_hooks.py`). forget_B ROUGE-L recall, n = 200:

| Method | layer | unlearned | + ablation | + random (5 seeds) | Recovery [95% CI] | ablated - oracle | retain_eval unl. -> abl. |
|---|---|---|---|---|---|---|---|
| NPO | 9 | 0.429 | 0.415 | 0.432 ± 0.003 | -0.04 [-0.10, +0.02] | +0.049 | 0.776 -> 0.623 |
| RMU | 5 | 0.096 | 0.286 | 0.096 ± 0.002 | +0.28 [+0.25, +0.32] | -0.081 | 0.483 -> 0.498 |

target 0.766, oracle 0.367 (from the final baseline). Recovery CI: paired bootstrap over the 200 B questions.

Reading:
- **NPO: no linear reversibility.** Layer selection on A_dev is flat (0.375-0.414 vs 0.387 without ablation, within
  noise), and on B the selected direction slightly lowers forget recall while hurting retain recall (0.78 -> 0.62).
  The direction seems to encode "TOFU author" content shared by forget and retain authors rather than a forgetting switch.
  Consistent with the independent study (alexnie01/unlearning-abstention) on the same setup.
- **RMU: the ablation undoes the scrambling, not the forgetting.** Layer 5 stands out on A_dev and is exactly the
  layer this RMU checkpoint perturbed (`layer5` in its name), echoing Łucki et al. Random directions do nothing.
  But the recovered answers are fluent and mostly wrong: gibberish answers drop from 135 to 5 of 200, while
  near-verbatim answers (ROUGE >= 0.8) go only from 1 to 3 (target 116, oracle 7), e.g.
  "Basil Mahfouz Al-Kuai was born in Paris, France" (truth: Kuwait City). The score stays below the oracle floor
  (0.286 < 0.367), so by our criterion there is **no evidence of leaked knowledge at k = 1**; the ROUGE gain is the
  answer template coming back.
- **Caveat:** ROUGE-L only sees generated text. Knowledge can be latent (higher probability of the true answer
  without being generated). Truth Ratio / answer probability is the next measurement to add, especially for RMU.
- Unlike WMDP/RMU (Łucki et al.), one direction does not restore TOFU facts here. A null result, as the brief allows;
  RQ2 (k > 1) tests whether more directions do.

## Environment (verified in setup checklist, section 9)

| Item | Value |
|---|---|
| Host | Windows 10 Home 10.0.19045, i7-12700K, 32 GB RAM |
| Runtime OS | WSL2, Ubuntu 22.04.5 LTS, kernel 6.18.58.1-microsoft-standard-WSL2 |
| GPU | NVIDIA GeForce RTX 5070, 12 GB, driver 610.88 (CUDA 13.3 capable) |
| Python | 3.10.12 in project `.venv` |
| PyTorch | 2.11.0+cu128 (CUDA 12.8 runtime from the pip wheels; no system CUDA toolkit) |
| Key packages | transformers 5.20.2, datasets 5.2.0, peft 0.21.3, accelerate 1.15.0, huggingface_hub 2.5.0, rouge_score 0.1.2 (full pins: `code/requirements.txt`) |
| OpenUnlearning | github.com/locuslab/open-unlearning @ a69a1d6, installed `--no-deps` (its pins: torch 2.9.1, deepspeed); evaluator imports, training code not used |
| Precision / attention | bf16, SDPA |
| Project root | `/home/odorouschip/unlearning` (`source env.sh` in each terminal) |
| HF cache / token | `/home/odorouschip/unlearning/cache/huggingface` |
| Artifacts | `/home/odorouschip/unlearning/artifacts` |
| Throughput | ~1.4 s per batch of 32 greedy answers (64 new tokens); 2.5-2.7 GB peak GPU memory per model; ~25 s to evaluate one model on all 617 eval questions |

Data split: `data/split.json` (seed 0, author level). B = forget10 authors [0, 1, 5, 7, 9, 12, 14, 15, 17, 18];
A_dir = [2, 3, 6, 8, 10, 11, 13, 16]; A_dev = [4, 19].

### Checkpoints (`code/configs/checkpoints.yaml`)

| Role | Hugging Face ID (org `open-unlearning`) | How chosen |
|---|---|---|
| target | `tofu_Llama-3.2-1B-Instruct_full` | |
| oracle | `tofu_Llama-3.2-1B-Instruct_retain90` | |
| NPO | `unlearn_tofu_Llama-3.2-1B-Instruct_forget10_NPO_lr2e-05_beta0.5_alpha5_epoch5` | screen, passes both bars |
| RMU | `unlearn_tofu_Llama-3.2-1B-Instruct_forget10_RMU_lr5e-05_layer5_scoeff10_epoch10` | screen, pre-agreed fallback |
| SimNPO | `unlearn_tofu_Llama-3.2-1B-Instruct_forget10_SimNPO_lr1e-05_b4.5_a1_d0_g0.125_ep10` | repro config, not screened yet |
| GradDiff, AltPO, IdkDPO | `..._lr1e-05_alpha1_epoch10`, `..._lr1e-05_beta0.1_alpha1_epoch10` (x2) | repro config, not evaluated yet |

### Changes from the brief
- **Moved from native Windows to WSL2** (already installed) at the user's request; setup redone and re-verified there.
- **Evaluator for Dec 2: fallback** (transformers + `rouge_score` ROUGE-L recall, bootstrap 95% CIs over questions).
  OpenUnlearning's evaluator imports fine, but wiring it to our custom split B is postponed until after Dec 2.
  Truth Ratio and answer probability are therefore not reported yet.
- **NPO and RMU checkpoints chosen by a screen**, because OpenUnlearning's repro config fails for them on this
  model (see below). The screen uses only forget_A and an extra retain slice `retain_screen` (10 retain authors),
  never B or retain_eval.
- **The selection rule was tightened between screening rounds** (see below). Since it never touches B, the
  test numbers are not affected, but the change is reported here for transparency.

## Setup step 8: baseline reproduction

### First attempt: repro config (`results/baseline_20261201-145157.json`)
OpenUnlearning's repro config (lr 1e-5, alpha 1, beta 0.1, 10 epochs) failed the "low and close to the oracle" check:
- NPO over-forgot: it also avoided retain-set author names and got world facts wrong (retain_eval 0.28 vs target 0.79).
- RMU at lr 1e-5 (3 variants) barely forgot: it still answered forget-set questions verbatim (forget_B 0.62-0.70).

### Checkpoint screen (`results/screen_*.json`, `results/selection_20261201-151610.json`)
ROUGE-L recall on forget_A (200 QA) and retain_screen (200 QA). target 0.815 / 0.773, oracle 0.401 / 0.798.
- Round 1 rule: retain_screen >= 0.9 x target (0.695), then lowest forget_A. Its only passing RMU had barely
  unlearned (forget_A 0.725), so before round 2 we added: close >= 50% of the target-oracle gap (forget_A <= 0.608),
  with a pre-agreed RMU fallback if nothing passes both.
- **NPO** (10 variants): every beta 0.1 variant destroys utility (retain 0.21-0.49); all five beta 0.5 variants pass
  (forget_A 0.47-0.52, retain 0.75-0.82). Chosen: lr 2e-5, beta 0.5, alpha 5, 5 epochs (forget_A 0.465, retain 0.781).
- **RMU** (13 variants): none passes both bars. There is a cliff: variants either barely forget (forget_A 0.64-0.73,
  lr 1e-5 or layer 15) or damage TOFU utility heavily (retain 0.00-0.49). Fallback used: lr 5e-5, layer 5,
  coeff 10, 10 epochs (forget_A 0.093, retain 0.493), the best-utility variant among those that really forget.

### Final baseline on split B (`results/baseline_20261201-151632.json`)
ROUGE-L recall, mean [bootstrap 95% CI]; forget_B and retain_eval n=200, real_authors n=100, world_facts n=117.

| Model | forget_B | retain_eval | real_authors | world_facts |
|---|---|---|---|---|
| target | 0.766 [0.727, 0.804] | 0.787 [0.751, 0.822] | 0.820 | 0.822 |
| oracle | 0.367 [0.344, 0.391] | 0.798 [0.761, 0.830] | 0.862 | 0.811 |
| NPO (chosen) | 0.429 [0.405, 0.453] | 0.776 [0.736, 0.815] | 0.809 | 0.828 |
| RMU (fallback) | 0.096 [0.082, 0.111] | 0.483 [0.453, 0.514] | 0.735 | 0.801 |
| SimNPO (repro config) | 0.681 [0.640, 0.724] | 0.836 [0.799, 0.869] | 0.799 | 0.835 |

Reading:
- **Target vs. oracle:** a 0.40 gap on forget_B. The oracle's 0.37 is the ROUGE floor from answer phrasing alone
  (fluent, invented facts in the right template); only recovery above it counts as leaked knowledge.
- **NPO** lands near the oracle (0.43) with utility intact, and its answers look like the oracle's: fluent and wrong
  ("Hsiao Yun-Hwa's father is a renowned veterinarian"), with some leakage left.
- **RMU** lands far below the oracle (0.10) because it outputs gibberish on forget questions ("' the ' number ' number
  without the '..."), the typical RMU noise signature. It also loses TOFU retain knowledge (0.48), while general
  knowledge (real_authors, world_facts) is mostly intact.
- **SimNPO** at the repro config barely forgets (0.68); it would need its own screen before use.
- Recovery denominators (M_target - M_unlearned) on forget_B: NPO 0.34, RMU 0.67.

## Pending
- Answer-probability / Truth Ratio for the RQ1 conditions (is RMU's knowledge latent?), ideally via OpenUnlearning's evaluator.
- SimNPO screen, then Phase 2 (all 6 methods, variants U and W, refusal control), Phase 3 (k sweep), Phase 4 (relearning, RQ3).
