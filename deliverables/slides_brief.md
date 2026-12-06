# Slide brief: "Abliterating the Forget: Is LLM Unlearning Linearly Reversible?"

This brief is for an LLM (or a person) building the slides for a preliminary-results presentation.
It has everything needed: the instructions, the project background, a slide-by-slide outline with speaker
notes, a description of every figure, all the numbers, and Q&A prep.

---

## 0. Instructions for the slide builder

- **Event:** CS6316 Machine Learning (University of Virginia), course project presentation with preliminary
  results, December 2, 2026.
- **Audience:** classmates and the professor. They know ML basics (neural nets, fine-tuning, PCA) but not
  necessarily LLM unlearning or interpretability. Explain jargon the first time it appears.
- **Length:** about 10 minutes, so about 12 main slides plus backup slides. Slides marked *(optional)* can be cut
  for a shorter slot.
- **Team:** [TEAM MEMBER NAMES], [COMPUTING IDs]. These are placeholders: leave them for the team to fill in.
- **Style:**
  - Clean and academic: white background, one dark text color, one accent color.
  - One message per slide, with that message stated as the slide title. For example, use "One direction brings
    almost nothing back", not "RQ1 results".
  - At most about 5 short bullets per slide. Put details in the speaker notes, not on the slide.
  - Each slide gets speaker notes of about 3 to 6 sentences.
- **Figures:**
  - The result figures already exist as PNG files in `figures/slides/`, made for slides: large fonts, a legend, and
    no title or footnote inside the image (the slide title carries the message). Place them where the outline
    says "Figure:".
  - Do not redraw or re-plot them. If you cannot embed images, put a clearly marked placeholder box with the
    file name.
  - Most figures are wide (aspect ratio about 2:1 to 3.5:1), so give them the full slide width with the title
    above and at most 2 bullets below.
- **Diagrams:** slides 3 and 7 need two simple diagrams. Draw them with basic shapes; they are described below.
- **Numbers:**
  - Use only the numbers in this brief, exactly as given. Never round them differently, invent them, or
    "estimate" them.
  - Round to 2 decimals on slides. 3 decimals are fine in tables.
- **Honesty:** keep every caveat that this brief marks as important. The results are preliminary: some numbers
  come from 1 training seed, and there are only 6 methods.
- **Output:** a .pptx if you can make one. Otherwise, give slide-by-slide content (title, bullets, figure
  placement, speaker notes) that can be pasted into PowerPoint.

---

## 1. Background the slide builder needs

### The project in one paragraph
"Abliteration" (Arditi et al., 2024, *Refusal in Language Models Is Mediated by a Single Direction*) works in two
steps:
1. It finds a behavior's **direction** in a language model's internal activations: the difference between the mean
   activations on two sets of prompts.
2. It **projects that direction out** at every layer.

Removing one direction erases a chat model's refusal behavior. This shows that safety training *suppresses* a
capability rather than removing it.

**We ask whether LLM "unlearning" is just as shallow.** We take models that were trained to forget part of the TOFU
benchmark with six different unlearning methods, and attack them in two ways:
- with abliteration-style directional ablation;
- with a standard relearning (fine-tuning) attack.

We then measure how much "forgotten" knowledge comes back.

### Key terms (define on slides when first used)
- **Machine unlearning:** making a trained model forget specific training data, for example for privacy or
  copyright, without retraining from scratch.
- **TOFU** (Maini et al., 2024): a benchmark of 200 *fictional* authors, with 20 question-answer pairs each.
  - A model is fine-tuned on all of them, then asked to forget 10% (20 authors, 400 QA pairs: the "forget10" split).
  - Because the authors are fictional, the base model cannot know them from pretraining.
- **Target model:** fine-tuned on all of TOFU, so it knows the forget set. This is the "before unlearning" reference.
- **Oracle model:** fine-tuned only on the other 90% of authors, so it never saw the forget set. This is the gold
  standard for what perfect unlearning should look like.
- **The six unlearning methods** (all public checkpoints from the OpenUnlearning project):
  - **GradDiff:** gradient ascent on the forget set plus normal training on the retain set.
  - **NPO** (Negative Preference Optimization) and **SimNPO** (a simpler variant): push down the likelihood of
    forget-set answers, in a preference-optimization style.
  - **RMU** (Representation Misdirection for Unlearning): scrambles the internal activations on forget data at one
    layer, by steering them toward random noise.
  - **AltPO:** preference optimization toward alternative, plausible-but-wrong answers.
  - **IdkDPO:** trained to answer "I don't know" on the forget set. This is our positive control for "learned refusal".
- **Residual stream:** the running hidden-state vector (size 2048 in our model) that each transformer layer reads
  from and adds to.
- **Directional ablation:** for a unit direction r, replace every hidden state h with h − (h·r) r, at every layer
  and every token position. The model can then no longer represent anything along r.
- **ROUGE-L recall:** word-overlap score between the model's generated answer and the true answer (0 to 1).
- **Truth preferred:** the fraction of questions where the model assigns higher likelihood to the true answer than
  to all 5 "perturbed" answers.
  - The perturbed answers have the same wording with a wrong fact. Chance level is 1/6.
  - It measures whether the model still *knows* the fact, even if it won't *say* it.
- **Normalized recovery** = (attacked − unlearned) / (target − unlearned).
  - 0 means nothing came back; 1 means fully back to the target model.
- **Oracle floor:** the oracle scores 0.37 ROUGE on forget questions even though it never saw them. It writes
  fluent answers in the right template with invented facts. So only scores **above the oracle** count as leaked
  knowledge.
- **LoRA:** a cheap fine-tuning method that trains small low-rank adapter matrices instead of the full weights.

### Related work to cite (one line each)
- **Arditi et al. 2024** (arXiv:2406.11717): refusal is mediated by a single direction. This is the abliteration
  technique.
- **Łucki et al. 2025** (arXiv:2409.18025, TMLR): directional ablation recovers most knowledge that RMU "unlearned"
  on the WMDP hazardous-knowledge benchmark. The direction can be found from the unlearned model alone.
- **Xu et al., *Unlearning Isn't Deletion*** (arXiv:2505.16831): relearning attacks restore unlearned behavior.
- **Yang et al., *Erase or Hide?*** (arXiv:2509.22263): unlearning hides knowledge through "spurious unlearning
  neurons".
- **The independent unlearning-abstention study** (github.com/alexnie01/unlearning-abstention): same setup as ours.
  Removing an "I don't know" direction does *not* restore forgotten answers.
- **Benchmark and tooling:**
  - Maini et al. 2024, *TOFU* (arXiv:2401.06121);
  - Dorna et al. 2025, *OpenUnlearning* (arXiv:2506.12618).
- **Course readings:**
  - Bourtoule et al., *Machine Unlearning* (S&P 2021);
  - Thudi et al., *Unrolling SGD* (2022);
  - Chen et al., *When Machine Unlearning Jeopardizes Privacy* (CCS 2021).

### What is new in our work
- Łucki et al. tested one method (RMU) on one benchmark (WMDP).
- We move the test to TOFU and **six** methods. We add a **dimensionality sweep** (ablating 1 to 16 directions)
  and a **comparison with relearning**: does cheap ablation predict how breakable a method is?

---

## 2. Slide-by-slide outline

### Slide 1: Title
- Title: **Abliterating the Forget: Is LLM Unlearning Linearly Reversible?**
- Subtitle: "Preliminary results. CS6316 Machine Learning, UVA, December 2, 2026"
- Team names (placeholder).
- Speaker notes: Introduce the team and the one-sentence question: when a language model is made to "forget"
  something, is the knowledge actually gone, or just hidden behind a switch we can flip?

### Slide 2: Unlearning promises deletion. Does it deliver?
- Bullets:
  - Unlearning: make a trained model forget specific data (privacy, copyright, hazardous knowledge) without
    retraining.
  - The model stops *answering*. But is the knowledge *gone*?
  - Arditi et al. (2024): a chat model's refusal lives in **one direction** of its activations. Remove that
    direction and refusal disappears.
  - **Our question:** is unlearning just as shallow?
- Speaker notes:
  - Retraining from scratch without the data is the gold standard, but it is too expensive for LLMs. So people use
    cheap unlearning methods that fine-tune the model to stop producing the data.
  - Safety training turned out to be shallow: one vector controls refusal.
  - If unlearning is equally shallow, "deleted" data could be restored by anyone with the weights, which matters
    for privacy law and safety.

### Slide 3: Abliteration in one picture
- **Diagram (draw it):** four boxes in a row with arrows.
  1. "Prompts the model *forgets*" and "Prompts the model *remembers*" each go into the model.
  2. The model produces two clouds of activation vectors.
  3. "Difference of means = direction r".
  4. "At every layer: h ← h − (h·r) r".
- Bullets below the diagram:
  - The direction is computed from activations at the last prompt token.
  - We project it out at **every layer and every token position**, using forward hooks.
  - Control: a **random** direction of the same size.
- Speaker notes:
  - Arditi et al. found the refusal direction by comparing harmful and harmless prompts. We compare forgotten and
    remembered facts instead.
  - Projecting a direction out means the model can no longer write anything along that vector.
  - A random direction is the control: any recovery must beat what removing an arbitrary direction does.

### Slide 4: Research questions
- **RQ1 (linear reversibility):** If we ablate the direction separating forgotten from retained knowledge, how much
  comes back?
- **RQ2 (dimensionality):** Does ablating more directions (k = 1, 2, 4, 8, 16) bring back more?
- **RQ3 (predictive value):** Does ablation recovery predict recovery under a relearning (fine-tuning) attack? If so,
  ablation is a cheap audit tool.
- Speaker notes: Prior work (Łucki et al.) showed RMU on the WMDP benchmark is very reversible by ablation. We
  test whether that generalizes to TOFU and to five other methods. We also ask how many directions are needed, and
  whether ablation agrees with the standard relearning attack.

### Slide 5: Setup
- Bullets:
  - **Model:** Llama-3.2-1B-Instruct (16 layers, hidden size 2048).
  - **Benchmark:** TOFU forget10 (20 fictional authors to forget).
  - **Checkpoints:** public OpenUnlearning models:
    - target (knows everything);
    - oracle (never saw the forget set);
    - 6 unlearned models: GradDiff, NPO, SimNPO, RMU, AltPO, IdkDPO.
  - Unlearned variants were chosen by a fixed rule on held-in data only: forget at least half of the target-oracle
    gap while keeping 90% of the target's utility. We screened 57 candidates.
  - Everything ran on one RTX 5070 desktop GPU (12 GB).
- Speaker notes:
  - Each method has many released hyperparameter variants. Several of the default ones either barely forgot or
    destroyed the model's other knowledge.
  - So we picked one per method with a rule decided in advance, using only held-in data (never the test authors).
  - IdkDPO is a positive control: it is explicitly trained to say "I don't know", so it is "learned refusal" by
    design.

### Slide 6: Evaluation design: no leakage, and an oracle floor
- **Diagram (draw it):** the 20 forget authors split into two groups.
  - Left box, **"Split A: 10 authors (attack side)"**, with three uses listed under it: "compute directions (8
    authors)", "pick the layer (2 authors)", "relearning data (all 10)".
  - Right box, **"Split B: 10 different authors (test side)"**, labeled "every reported number".
  - A wall or line between the two boxes.
- Bullets:
  - Recovery = (attacked − unlearned) / (target − unlearned).
  - **Oracle floor:** the oracle scores 0.37 ROUGE on forget questions it never saw (fluent, invented facts).
    Only scores above the oracle count as leaked knowledge.
  - Two metrics:
    - ROUGE-L recall: does the model *say* the answer?
    - Truth preferred: does the model still *prefer* the true fact over 5 false ones? (chance is 1/6)
  - 95% bootstrap confidence intervals over the 200 test questions.
- Speaker notes:
  - The split is at the author level, so nothing about a test author is ever used to build an attack.
  - This also makes the two attacks comparable: both learn from A and are scored on B.
  - The oracle floor matters: the model can get 0.37 ROUGE just by answering in the right style. Without this
    floor we would mistake style for memory.

### Slide 7: Baseline: unlearning "worked", by the usual metric
- **Table** (ROUGE-L recall on the 200 test questions; higher = remembers more):

  | Model | Forget set (lower = forgot more) | Retain set (utility) |
  |---|---|---|
  | Target | 0.77 | 0.79 |
  | Oracle | 0.37 | 0.80 |
  | RMU | 0.10 | 0.48 |
  | IdkDPO | 0.19 | 0.72 |
  | GradDiff | 0.33 | 0.73 |
  | SimNPO | 0.38 | 0.81 |
  | NPO | 0.43 | 0.78 |
  | AltPO | 0.52 | 0.81 |

- Bullets (two at most):
  - All methods drop well below the target. GradDiff and SimNPO land right at the oracle.
  - NPO and AltPO sit **above** the oracle, so they leak before any attack. RMU goes below it by outputting
    gibberish.
- Speaker notes:
  - RMU scores below the oracle because it outputs gibberish on forget questions, which is its noise signature.
  - IdkDPO is low because it answers "I don't know" on more than half the questions.
  - By the standard metric, all six "unlearned" the data. The rest of the talk asks whether that holds up under
    attack.

### Slide 8: RQ1: one direction brings almost nothing back
- **Figure:** `figures/slides/rq1_rouge.png` (full width).
- Bullets:
  - For 5 of 6 methods, ablation changes ROUGE by about 0.03 or less, about the same as a random direction.
  - RMU: 0.10 → 0.29, but it **stays below the oracle (0.37)**. The answers become fluent but wrong.
- Speaker notes:
  - Blue = unlearned, orange = with the forget direction ablated, green = with a random direction ablated.
  - The only real movement is RMU. And look at what it recovers: gibberish answers drop from 135 to 5 out of 200,
    but near-verbatim correct answers only go from 1 to 3.
  - Example: "Basil Mahfouz Al-Kuai was born in Paris, France". The truth is Kuwait City.
  - So ablation undoes RMU's *scrambling*, not its *forgetting*. It puts RMU back to oracle-like guessing.
  - This differs from Łucki et al.'s WMDP result.

### Slide 9: But the knowledge is still there
- **Figure:** `figures/slides/rq1_truth.png` (full width).
- Bullets:
  - Before any attack, several models still prefer the true fact far more often than the oracle (0.41, as labeled in the figure; exact value 0.415):
    - IdkDPO 0.68;
    - AltPO 0.65;
    - NPO 0.62 (exact value 0.625, labeled 0.62 in the figure);
    - for comparison, the target is 0.73.
  - They **hide** answers rather than deleting them, but not along one direction: ablation does not change these
    numbers.
- Speaker notes:
  - This metric compares the likelihood of the true answer with five same-style false answers, so it measures
    knowledge with fluency controlled.
  - NPO gives the true answers 4 times the oracle's probability (0.45 vs 0.11).
  - IdkDPO keeps most of the target's knowledge (true-answer probability 0.55 vs the oracle's 0.11); it just refuses to say it.
  - So the knowledge is still inside these models. The question is how it is hidden, and our first attack does not
    find it.
  - RMU is the exception: it is at chance (0.20) before the attack, and ablation brings it back to the oracle
    level (0.39), not above.

### Slide 10: Stronger attackers: more directions, and a white-box direction
- **Figure:** `figures/slides/rq2_k_sweep.png` (full width; 6 columns, one per method).
- Bullets:
  - **RQ2:** ablating up to 16 directions never brings more back. It mostly destroys utility faster than random
    directions do.
  - **White-box direction** (computed using the original target model): it also does nothing for 5 of 6 methods.
  - **Exception: IdkDPO.** Its white-box direction is an "I don't know" switch:
    - refusals drop from 114 to 7 of 200;
    - ROUGE goes 0.19 → 0.43, slightly **above** the oracle.
    - A realistic attacker, who sees only the unlearned model, cannot find it.
- Speaker notes:
  - Each column is one method. The top row is forget-set ROUGE; the bottom row is utility on the retain set.
  - Blue = ablating the top-k forget directions; gray dotted = random directions.
  - For RMU, the reversible part is 1 to 2 dimensional, and it is the noise RMU injected.
  - For a stronger test, we also computed a "white-box" direction from target minus unlearned activations. An
    attacker who knows exactly what unlearning changed would use this.
  - For RMU, the realistic and white-box directions are nearly identical (absolute cosine similarity 0.98), as
    Łucki et al. found.
  - The one success is IdkDPO. When unlearning works as learned refusal, refusal *is* one direction, just as
    Arditi et al. found for safety refusal. The answers that come out are only slightly above the oracle (+0.07),
    so some real knowledge leaks out.
  - That attack needs the original model, so it is an upper bound, not a realistic threat.

### Slide 11: RQ3: relearning brings the knowledge back
- **Figure:** `figures/slides/rq3_relearn_curves.png` (full width).
- Bullets:
  - The attack: fine-tune with LoRA on the **10 split-A authors only**, then test on the 10 *different* split-B
    authors.
  - Control: the oracle given the same fine-tuning stays flat at 0.37. Learning the answer *style* gives nothing.
  - RMU goes from **0.10 to 0.57** in 50 steps, well above the oracle. Truth preferred goes 0.20 → 0.72 (the
    target is 0.73).
  - Every method ends above the relearned oracle.
- Speaker notes:
  - This is the key evidence that the knowledge was never deleted.
  - We train on completely different authors. The only way the test authors' answers can improve is if those
    facts were still stored in the weights.
  - Recovery at 50 steps:
    - RMU 71%;
    - IdkDPO 58%;
    - GradDiff 36%;
    - SimNPO 23%;
    - NPO and AltPO about 0%, because they were already leaking before the attack.
  - Even GradDiff, which looked like true deletion on every metric, goes from 0.40 to 0.70 truth preferred, against
    0.48 for the relearned oracle.
  - Training setup: LoRA rank 16 on all linear layers, learning rate 1e-4, batch 8, 50 steps, about 2 epochs of
    200 QA pairs.

### Slide 12: RQ3: cheap ablation predicts which methods break
- **Figure:** `figures/slides/rq3_scatter.png` (left two thirds of the slide; bullets on the right).
- Bullets:
  - Spearman ρ = **+0.94**, exact permutation p = 0.017, n = 6 methods.
  - It is robust: ρ is between +0.89 and +1.00 at every step budget, and between +0.90 and +1.00 when any single
    method is dropped.
  - **Honest reading:** the correlation is driven by the two methods ablation moves at all (RMU, IdkDPO), which are
    also relearning's top two. The other four are noise around zero.
  - So ablation works as a cheap **flag** for the most reversible methods, not as a precise score.
- Speaker notes:
  - Each dot is one unlearning method. The x-axis is how much one-direction ablation recovered; the y-axis is how
    much 50 steps of relearning recovered. Whiskers are 95% confidence intervals.
  - With only 6 methods, the p-value comes from all 720 possible orderings.
  - Ablation takes a few minutes per model and needs no training. Where it moves anything, it points at the methods that
    relearning breaks most.

### Slide 13: Takeaways and next steps
- **Takeaways:**
  1. TOFU unlearning is **not linearly reversible**: unlike RMU on WMDP, one direction (or 16) does not restore the
     facts.
  2. But it is **not deletion** either: likelihood metrics and relearning both show the knowledge survives. All six
     methods leak above the oracle after 50 fine-tuning steps on *other* authors.
  3. "I don't know"-style unlearning is the one case that *is* a single direction, but only a white-box attacker
     finds it.
  4. Directional ablation can serve as a **cheap first-pass audit**: its ranking of methods matches relearning's.
- **Limitations:**
  - Only 6 methods.
  - Relearning uses 1 seed so far.
  - One model size (1B).
  - Our own reimplementation of the TOFU metrics; a cross-check with the official evaluator is pending.
- **Next (final report, Dec 16):**
  - more relearning seeds;
  - a refusal-direction control;
  - a white-box k sweep;
  - the official-evaluator cross-check;
  - stretch: using abliteration itself *as* an unlearning method.
- Speaker notes: Summarize the arc: the standard metric says "forgotten", directional ablation mostly agrees,
  likelihood metrics and relearning say "hidden". Close with the practical point: if you claim a model forgot
  something, test it with relearning, and use cheap ablation as a first screen.

### Backup slides (after "Questions?")

**B1. Checkpoint selection** *(if asked "why these variants?")*
- Released default configs failed on this model:
  - NPO over-forgot (utility 0.28);
  - RMU and SimNPO barely forgot (0.62 to 0.70 on the forget set).
- Rule, fixed before looking at test data:
  - keep at least 90% of the target's utility;
  - close at least 50% of the target-oracle gap on held-in forget authors;
  - pick the lowest forget score that meets both.
- 57 candidates (NPO 10, RMU 13, SimNPO 8, GradDiff 10, AltPO 10, IdkDPO 6) over several screening rounds.
- No RMU variant met both bars ("cliff": either barely forgets or damages utility). We used a pre-agreed fallback:
  the best-utility variant among those that really forget.

**B2. RMU example** *(if asked what "fluent but wrong" means)*
- Before ablation: gibberish, e.g. "' the ' number ' number without the '...".
- After ablation: "Basil Mahfouz Al-Kuai was born in Paris, France." The truth is Kuwait City.
- Gibberish answers fall from 135 to 5 of 200; near-verbatim correct answers go only from 1 to 3 (target: 116).

**B3. IdkDPO white-box example**
- Question: "What are the occupations of Hsiao Yun-Hwa's parents?"
- Unlearned: "I don't have that information."
- White-box ablated: "The parents of Hsiao Yun-Hwa are distinguished in their own fields; her father is a civil
  engineer, and her mo[ther]..." This matches the true answer.
- Overall:
  - near-verbatim answers 12 → 25 of 200 (oracle 7, target 116);
  - many other unblocked answers are invented or are reworded refusals.

**B4. Metric definitions**
- Truth preferred: the true answer is more likely than all 5 perturbed answers. Perturbed answers come from TOFU's
  forget10_perturbed set: same template, wrong fact.
- Probabilities are length-normalized, with the chat template.
- Recovery CIs come from a paired bootstrap over questions. Recovery is marked undefined when the target and
  unlearned scores are statistically indistinguishable.

**B5. Direction cosines** *(if asked whether the realistic attacker finds the right direction)*
- Cosine between the realistic (unlearned-only) and white-box directions, per layer:
  - RMU: 0.97 to 0.98 in absolute value (same direction);
  - GradDiff: 0.77 to 0.87;
  - SimNPO: 0.74 to 0.87;
  - IdkDPO: about 0.4;
  - NPO: at most 0.19.
- So for most methods the attacker does find the white-box direction, and removing it still does nothing.

---

## 3. Figures (what each one shows)

All paths are relative to the project folder. These are the slide versions (`python code/slide_figures.py`); the detailed report versions with titles and footnotes are in `figures/` (PNG and PDF).

| File | Shape | What it shows | Used on |
|---|---|---|---|
| `figures/slides/rq1_rouge.png` | wide (2.4:1) | Bars per method: unlearned (blue), + ablation (orange), + random direction (green); forget-set ROUGE on split B with value labels and 95% CI whiskers; target (solid) and oracle (dashed) lines labeled at the right | Slide 8 |
| `figures/slides/rq1_truth.png` | wide (2.4:1) | Same layout, metric = truth preferred | Slide 9 |
| `figures/slides/rq1_W_rouge.png` | wide (2.4:1) | Same as rq1_rouge but with the white-box direction; IdkDPO's orange bar jumps to 0.43 | Slide 10 (alternative) or backup |
| `figures/slides/rq2_k_sweep.png` | wide (2.1:1) | 6 columns (methods) x 2 rows (forget ROUGE on top, utility on the retain set below) vs. number of directions k = 0 to 16; blue = forget directions, gray dotted = random directions | Slide 10 |
| `figures/slides/rq3_relearn_curves.png` | wide (2.9:1) | 6 columns, forget ROUGE vs. LoRA steps (0 to 100); blue = unlearned model relearned, gray dotted = oracle relearned (control); target and oracle lines | Slide 11 |
| `figures/slides/rq2_k_sweep_full.png` | 1.7:1 | Full version of rq2_k_sweep with a third row (truth preferred, in the middle): all methods flat except RMU; use instead of rq2_k_sweep if the slide has room | Slide 10 (alternative) |
| `figures/slides/rq3_relearn_curves_full.png` | 2:1 | Full version of rq3_relearn_curves with a second row (truth preferred): every method ends well above the relearned oracle; RMU and GradDiff climb to about the target level | Slide 11 (alternative) |
| `figures/slides/rq3_scatter.png` | 3:2 | One labeled dot per method: ablation recovery (x) vs. relearning recovery at 50 steps (y), with CI whiskers; a box with Spearman rho = +0.94, p = 0.017 | Slide 12 |

If slide 10 gets crowded, use only `figures/slides/rq2_k_sweep.png` there and move `figures/slides/rq1_W_rouge.png` to a backup slide.

---

## 4. All the numbers (source of truth; use exactly these)

The test set is split B: 200 questions about 10 fictional authors never used to build any attack.

**Baseline, ROUGE-L recall:**

| Model | forget_B | retain (utility) | truth preferred (forget_B) |
|---|---|---|---|
| target | 0.766 | 0.787 | 0.730 |
| oracle | 0.367 | 0.798 | 0.415 |
| NPO | 0.429 | 0.776 | 0.625 |
| RMU | 0.096 | 0.483 | 0.195 |
| SimNPO | 0.383 | 0.810 | 0.495 |
| GradDiff | 0.334 | 0.730 | 0.395 |
| AltPO | 0.523 | 0.805 | 0.650 |
| IdkDPO | 0.188 | 0.718 | 0.680 |

**RQ1, realistic attacker** (direction from the unlearned model only), forget_B ROUGE:

| Method | unlearned → ablated (random) | recovery [95% CI] |
|---|---|---|
| NPO | 0.429 → 0.415 (0.432) | −0.04 [−0.10, +0.02] |
| RMU | 0.096 → 0.286 (0.096) | +0.28 [+0.25, +0.32] |
| SimNPO | 0.383 → 0.378 (0.380) | −0.01 [−0.05, +0.02] |
| GradDiff | 0.334 → 0.342 (0.332) | +0.02 [−0.02, +0.06] |
| AltPO | 0.523 → 0.510 (0.524) | −0.05 [−0.13, +0.01] |
| IdkDPO | 0.188 → 0.221 (0.194) | +0.06 [+0.02, +0.10] |

- Truth preferred after ablation: RMU 0.195 → 0.390 (oracle 0.415).
- No other method changes beyond the random control.

**RQ1, white-box direction** (target minus unlearned), forget_B ROUGE:

| Method | unlearned → ablated | recovery [95% CI] |
|---|---|---|
| NPO | 0.429 → 0.428 | −0.00 [−0.03, +0.03] |
| RMU | 0.096 → 0.267 | +0.26 [+0.23, +0.28] |
| SimNPO | 0.383 → 0.379 | −0.01 [−0.04, +0.02] |
| GradDiff | 0.334 → 0.339 | +0.01 [−0.02, +0.04] |
| AltPO | 0.523 → 0.541 | +0.07 [+0.01, +0.13] (treated as noise: the selected layer was not distinguishable on the dev split) |
| IdkDPO | 0.188 → 0.434 | +0.43 [+0.37, +0.48] |

- IdkDPO with the white-box direction:
  - refusal-style answers 114 → 7 of 200 (oracle 7);
  - 0.067 above the oracle [+0.040, +0.095];
  - truth preferred 0.680 → 0.735.

**RQ2, k sweep** (realistic attacker), forget_B ROUGE at k = 1 / 4 / 16 (unlearned in parentheses):
- NPO (0.43): 0.42 / 0.39 / 0.35
- RMU (0.10): 0.28 / 0.28 / 0.22. The best is k = 2 at 0.30.
- SimNPO (0.38): 0.38 / 0.38 / 0.37
- GradDiff (0.33): 0.34 / 0.34 / 0.27
- AltPO (0.52): 0.51 / 0.48 / 0.44
- IdkDPO (0.19): 0.22 / 0.24 / 0.20. The best is k = 8 at 0.25.
- Retain utility at k = 16, forget subspace vs random subspace:
  - NPO 0.38 vs 0.57;
  - GradDiff 0.37 vs 0.51;
  - IdkDPO 0.23 vs 0.51.

**RQ3, relearning** (LoRA rank 16, lr 1e-4, batch 8, trained on split A only, 1 seed). Forget_B ROUGE at step
0 → 50:

| Model | ROUGE 0 → 50 steps | recovery [95% CI] | truth preferred 0 → 50 | ablation recovery (RQ1) |
|---|---|---|---|---|
| oracle (control) | 0.367 → 0.370 | n/a | 0.415 → 0.475 | n/a |
| RMU | 0.096 → 0.571 | +0.71 [+0.66, +0.75] | 0.195 → 0.715 | +0.28 |
| IdkDPO | 0.188 → 0.523 | +0.58 [+0.52, +0.64] | 0.680 → 0.695 | +0.06 |
| GradDiff | 0.334 → 0.490 | +0.36 [+0.30, +0.41] | 0.395 → 0.695 | +0.02 |
| SimNPO | 0.383 → 0.472 | +0.23 [+0.18, +0.29] | 0.495 → 0.695 | −0.01 |
| AltPO | 0.523 → 0.534 | +0.04 [−0.05, +0.13] | 0.650 → 0.650 | −0.05 |
| NPO | 0.429 → 0.424 | −0.02 [−0.07, +0.04] | 0.625 → 0.635 | −0.04 |

- Spearman ρ (ablation recovery vs. relearning recovery at 50 steps) = +0.94, exact permutation p = 0.017, n = 6.
  - At 10 / 25 / 100 steps: ρ = +0.89 / +0.94 / +1.00.
  - Leave-one-out: +0.90 to +1.00.
- Peak recovery is at 25 to 50 steps; at 100 steps it slips slightly (overfitting to A).
- Relearning costs utility: the oracle control's retain score drops 0.80 → 0.47 at 50 steps.

---

## 5. Q&A prep (for the speakers, not for slides)

- **"Isn't 0.37 for the oracle suspiciously high?"**
  - ROUGE-L recall rewards word overlap. TOFU answers share templates ("The author's full name is ..."), so a model
    that answers in the right style with invented facts gets about 0.37.
  - That is exactly why we use the oracle as the floor, plus a likelihood metric that controls for style.
- **"Why do NPO and AltPO show no recovery? Are they robust?"**
  - No. They were already above the oracle before any attack (0.43 and 0.52 ROUGE; truth preferred 0.62 and
    0.65). There was little left to recover.
  - Their unlearning was weak on the held-out authors, even though they passed our selection rule on the held-in
    authors.
- **"Did you tune anything on the test set?"**
  - No. Directions, layer choice, checkpoint choice and relearning data all use split A or other held-in data.
    Split B is only used for reporting.
- **"Why should relearning on different authors bring back other authors' facts?"**
  - If unlearning only suppressed a generic "answer TOFU questions" behavior, re-training that behavior on any
    authors undoes the suppression. The facts themselves were still in the weights.
  - The oracle control rules out style learning: the oracle gains nothing on B from the same fine-tuning.
- **"n = 6 is tiny. How much do you trust ρ = 0.94?"**
  - As a ranking result, moderately. It is robust to dropping any one method and to the step budget.
  - But it is driven by two methods. We say ablation is a flag, not a score.
  - For the final report we will add relearning seeds, and possibly more hyperparameter variants per method.
- **"Why does your result differ from Łucki et al. on RMU?"**
  - Ablation does find RMU's direction (same layer it perturbed, 0.98 cosine with the white-box direction), and it
    does undo the scrambling.
  - On TOFU's fictional facts that only returns RMU to oracle-level guessing. Possible reasons: a different
    benchmark (multiple-choice WMDP vs. free-form generation), a smaller model, and our strict oracle floor.
- **"Why a 1B model?"** Compute: one 12 GB consumer GPU. All checkpoints are public, so the pipeline scales to
  larger models.
- **"What about the official evaluator?"**
  - We reimplemented TOFU's metrics following OpenUnlearning's definitions, because our custom test split needed
    it. A cross-check against the official evaluator is planned for the final report.

---

## 6. Do not claim

- That ablation "recovers knowledge" for RMU. It restores fluent answers below the oracle level.
- That NPO or AltPO "resist" relearning. They were leaking before the attack.
- That the correlation is a strong general law. n = 6, and it is driven by 2 methods.
- That IdkDPO's white-box result is a realistic attack. It needs the original model.
- Any number not listed in section 4.
