# Abliterating the Forgotten: Is LLM Unlearning Linearly Reversible?

**Tyler Qiu and Saumya Paudel** · CS 6316 Machine Learning, University of Virginia, Fall 2026

Refusal in chat models can be switched off by removing a single direction from the model's activations
("abliteration", [Arditi et al., 2024](https://arxiv.org/abs/2406.11717)). We asked whether LLM **unlearning** is just as
shallow. We attacked six unlearned versions of Llama-3.2-1B-Instruct on the [TOFU](https://arxiv.org/abs/2401.06121)
benchmark and measured how much "forgotten" knowledge comes back.

## Findings

- **Unlearning is not linearly reversible on TOFU.** Removing the direction that separates forgotten from retained
  questions leaves four of six methods unchanged within error, like a random direction. For the other two (RMU and IdkDPO), it
  helps a little, but they stay below an oracle model that never saw the data. Removing up to 16 directions does not
  help either; it mostly damages the model.
- **One exception, which needs the original model.** IdkDPO, which is trained to answer "I don't know", abstains through
  a single direction. An attacker who can compare it with the original model removes it, and abstentions drop from 103 to
  7 of 200. That direction is not the general refusal direction, which restores nothing.
- **But unlearning is not deletion either.** Before any attack, three methods still prefer the true answer over false
  ones far more often than the oracle does. And 50 fine-tuning steps on *other* authors bring every method back above an
  oracle fine-tuned the same way.
- **Ablation is not a shortcut for auditing.** Its ranking of the methods matches relearning's (Spearman ρ = 0.94,
  n = 6), but so does the score the unlearned model gets before any attack.

| | |
|---|---|
| ![One-direction ablation](figures/readme/rq1_ablation.png) | ![What predicts relearning](figures/readme/rq3_scatter.png) |
| **Removing one direction** (realistic, white-box, or Arditi et al.'s refusal direction). Only IdkDPO with the white-box direction crosses the oracle on ROUGE-L. | **What predicts relearning recovery?** Ablation recovery (a) predicts it no better than the unlearned model's score before any attack (b). |

## How it works

1. **Models.** Public [OpenUnlearning](https://github.com/locuslab/open-unlearning) checkpoints for TOFU `forget10`:
   - the *target*, fine-tuned on all authors;
   - the *oracle*, never trained on the 20 forget authors;
   - one unlearned model each for GradDiff, NPO, SimNPO, RMU, AltPO and IdkDPO, chosen by a fixed rule from 57
     released variants.
2. **No leakage.** The 20 forget authors are split by author. Ten (split A) are the attacker's data: they give the
   directions, the layer choice and the fine-tuning data. The other ten (split B) are used only for the numbers we
   report.
3. **Attacks.**
   - *Directional ablation:* a difference-of-means direction, projected out at every layer and token position, for
     k = 1 to 16 directions. We compare it with random directions of the same size.
   - *Relearning:* LoRA fine-tuning on split A, over 3 seeds, with the oracle relearned the same way as a control.
4. **Metrics.**
   - ROUGE-L recall: does the model *say* the answer?
   - "Truth preferred": does it rank the true answer above five false ones?
   - Only scores above the oracle count as recovered knowledge.
   - We cross-checked all numbers with OpenUnlearning's own evaluator (r = 0.996).

<details>
<summary>More figures</summary>

![Ablating k directions](figures/readme/rq2_k_sweep.png)
*Ablating k directions: forget scores barely move, while retained knowledge drops faster than with random directions.*

![Relearning](figures/readme/rq3_relearning.png)
*Relearning on split A, measured on the different authors of split B. The relearned oracle (gray) stays flat; every
unlearned model ends above it.*

</details>

## Repository layout

| Path | Contents |
|---|---|
| [`code/`](code/) | One script per step (directions, ablation, relearning, evaluation, analysis), plus [`code/README.md`](code/README.md) with full run instructions |
| [`data/`](data/) | The fixed author split and the refusal-control prompts |
| [`results/`](results/) | One JSON per run with its full configuration, and summary CSVs |
| [`figures/`](figures/) | Result figures |
| [`deliverables/paper_iclr/`](deliverables/paper_iclr/) | LaTeX source of the write-up (ICLR format) and the script that draws its figures |

## Reproducing

**Without a GPU**, you can redraw the figures from the saved results:

```bash
python3 -m venv .venv && source env.sh
python -m pip install -r code/requirements.txt
python deliverables/paper_iclr/make_figures.py   # -> deliverables/paper_iclr/figures/*.pdf
```

**To rerun the experiments**, follow [`code/README.md`](code/README.md).
- **Requirements:** a CUDA GPU with 12 GB or more (we used an RTX 5070), about 30 GB of disk for the checkpoints, and
  a Hugging Face account with access to the gated Llama 3.2 models.
- **Containment:** all caches stay inside the project folder.
- **Run time:** each method takes a few minutes per attack.

## Limitations

- One 1B model, one benchmark, and one checkpoint per method.
- The correlation analysis rests on six methods.
- Ablation can only remove directions; adding a direction back (steering) would be a stronger test, and we did not
  run it.

## Built on

- [TOFU](https://arxiv.org/abs/2401.06121) (Maini et al., 2024)
- [OpenUnlearning](https://arxiv.org/abs/2506.12618) (Dorna et al., 2025)
- Arditi et al.'s [refusal-direction](https://github.com/andyrdt/refusal_direction) work: the method, and the prompts
  for our refusal control
- [An Adversarial Perspective on Machine Unlearning for AI Safety](https://arxiv.org/abs/2409.18025) (Łucki et al., 2025),
  which found that RMU on WMDP *is* reversible by directional ablation

The full reference list is in [`deliverables/paper_iclr/references.bib`](deliverables/paper_iclr/references.bib).
