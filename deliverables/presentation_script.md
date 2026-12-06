# Presentation script: "Abliterating the Forgotten"

Target length: about 11 minutes at a normal speaking pace (about 130 words per minute). The times are guides, not
limits. **If you have only 8 to 9 minutes,** shorten slides 3, 5 and 7 to their first two sentences each; that saves
about 2 minutes. *Italic lines in brackets* are stage directions, not things to say.

**Two presenters:** split after slide 7. Speaker 1 does slides 1 to 7 (the question, the method, the setup and the
baseline, about 5:10). Speaker 2 does slides 8 to 13 (all the attack results and the takeaways, about 5:40). In
Q&A, speaker 1 takes questions about the setup, metrics and oracle, and speaker 2 takes questions about the results.

---

## Slide 1: Title (0:20)

Hi everyone. Our project asks a simple question: when a language model is made to "forget" something, is that
knowledge actually gone, or is it just hidden behind a switch someone could flip back?

---

## Slide 2: Unlearning promises deletion. Does it deliver? (0:50)

Machine unlearning means taking a trained model and making it forget specific data, for privacy, copyright, or
hazardous knowledge, without retraining from scratch. Retraining without the data is the gold standard, but for
large language models it is far too expensive, so people use cheap fine-tuning methods that make the model stop
producing that data.

The catch is that the model stopping *answering* doesn't prove the knowledge is *gone*.

And there is a reason to be suspicious. Arditi and colleagues showed in 2024 that a chat model's refusal behavior
lives in a single direction inside its activations. Remove that one direction and the model stops refusing. Safety
training turned out to be a thin layer on top.

*[Point to the green box.]* So our question: is unlearning just as shallow?

---

## Slide 3: Abliteration in one picture (0:50)

The technique is called abliteration, and it's simple. *[Walk left to right through the boxes.]*

We take questions the model has forgotten and questions it still remembers, and run both through the model. That
gives us two clouds of activation vectors. The difference between the two means is a direction, r. Then, at every
layer, we subtract the component of the hidden state along r. The model can no longer represent anything in that
direction.

We do this at every layer and every token position, using forward hooks. And every result comes with a control: we
remove a random direction of the same size, so we can tell a real effect from "removing any direction does this."

---

## Slide 4: Three research questions (0:40)

We ask three questions.

RQ1: if we remove the one direction that separates forgotten from remembered knowledge, how much comes back?

RQ2: if one direction isn't enough, does removing more, up to 16, bring back more?

RQ3: we compare against a standard, much more expensive attack, which is fine-tuning the model again. Does cheap
ablation predict which methods that attack breaks? If it does, ablation could be a quick audit tool for unlearning.

---

## Slide 5: Setup (0:45)

We use Llama 3.2 with 1 billion parameters, and the TOFU benchmark: 200 fictional authors, so the model can't know
them from pretraining. The model is asked to forget 20 of them.

All checkpoints are public, from the OpenUnlearning project. That gives us a *target* model that knows everything,
an *oracle* that was never trained on the forget set, and six unlearning methods.

Each method has many released variants, so we picked one per method with a fixed rule on held-in data: it has to
forget at least half the gap to the oracle and keep 90% of its utility. We screened 57 candidates.

*[Point to the green box.]* One method, IdkDPO, is trained to say "I don't know". It's our positive control for
"learned refusal". Everything ran on one consumer GPU.

---

## Slide 6: No leakage, and an oracle floor (0:55)

Two design choices matter for trusting the numbers.

*[Point to the two boxes.]* First, we split the 20 forgotten authors in half. Everything the attacker uses comes
from split A: the directions, the layer choice, and the fine-tuning data. Every number we report is on split B, ten
*different* authors. Nothing about a test author ever goes into an attack.

Second, the oracle floor. *[Point to the green box.]* The oracle never saw these authors, yet it still scores 0.37
on our word-overlap metric, because it answers in the right style with made-up facts. So a score only counts as
leaked knowledge if it's *above* the oracle.

We use two metrics. ROUGE asks: does the model *say* the right answer? "Truth preferred" asks: does the model still
*prefer* the true fact over five false ones? That second one catches knowledge the model has but won't say.

---

## Slide 7: By the usual metric, unlearning worked (0:50)

Here's the starting point, before any attack. *[Point to the table.]* The target scores 0.77 on the forget set, the
oracle 0.37, and all six methods drop well below the target, with utility mostly kept.

GradDiff and SimNPO land right at the oracle, which is what perfect unlearning should look like. NPO and AltPO stay
above the oracle, so they already leak a bit before we do anything. And RMU scores below the oracle because it
answers with gibberish, which is RMU's signature.

So by the standard metric, all six "forgot". The rest of the talk asks whether that holds up under attack.

*[Handoff to speaker 2:]* "...and [name] will show you what happens when we attack them."

---

## Slide 8: RQ1: one direction brings almost nothing back (1:00)

This is the abliteration attack. *[Point to the legend.]* Dark bars are the unlearned model, light blue is after
removing the forget direction, and gray is after removing a random direction.

For five of the six methods, the light blue bar is basically the same as the dark one: changes of about 0.03 or
less, the same as a random direction.

The exception is RMU, which jumps from 0.10 to 0.29. *[Point to the green box.]* But it stays below the oracle line,
and when we read the answers, they're fluent but wrong. Gibberish answers drop from 135 to 5 out of 200, yet
near-verbatim correct answers only go from 1 to 3. For example, after the attack the model says an author "was born
in Paris, France". The truth is Kuwait City.

So the direction undoes RMU's *scrambling*, not its *forgetting*. This is different from what prior work found for
RMU on a hazardous-knowledge benchmark.

---

## Slide 9: But the knowledge is still there (0:50)

Now the second metric: does the model prefer the true fact? *[Point to the dark bars of IdkDPO, AltPO and NPO.]*
Look at the dark bars, before any attack. IdkDPO, AltPO and NPO prefer the truth 62 to 68 percent of the time. The
oracle is at 41 percent, the target at 73.

So these models still know the answers. They just don't say them. IdkDPO, for example, gives the true answer about
five times the oracle's probability.

*[Point to the green box.]* So unlearning *hides* answers rather than deleting them. But the hiding isn't one
direction: the light blue bars don't move.

---

## Slide 10: Stronger attackers (1:10)

Maybe our attacker is just too weak, so we tried two stronger ones.

*[Point to the grid.]* First, RQ2: remove more directions, up to 16. Each column is one method. In the top two rows,
the forget-set scores, the lines stay flat or go down. More directions never bring knowledge back. In the bottom
row, utility, the blue lines fall faster than the random control. Extra directions mostly just damage the model.

Second, a white-box direction. Here we cheat and use the original target model to find exactly what unlearning
changed. For five of six methods, that still does nothing.

*[Point to the third bullet.]* The one exception is IdkDPO, the "I don't know" model. Its white-box direction is an
on-off switch for refusal. Refusals drop from 114 out of 200 to just 7, and the score goes from 0.19 to 0.43, a bit
above the oracle. So "learned refusal" really is one direction, just like in Arditi's work. But a realistic attacker,
without the original model, can't find it.

---

## Slide 11: RQ3: relearning brings the knowledge back (1:00)

Now the stronger attack: fine-tuning. We train each unlearned model briefly, with LoRA, on the ten split-A authors
only, and test on the ten split-B authors it never trained on.

*[Point to the gray dotted lines.]* The gray line is our control: the oracle, fine-tuned the same way. It stays flat
at 0.37. Fine-tuning on other authors teaches it nothing about the test authors.

*[Point to the blue lines.]* But the unlearned models jump up. RMU goes from 0.10 to 0.57 in 50 steps, and its truth
preference goes from 0.20 to 0.72, essentially the target's 0.73. Even GradDiff, which looked like true deletion on
every metric, goes from 0.40 to 0.70 truth preferred.

The only way that can happen is if those facts were still stored in the weights. *[Point to the green box.]* Every
method ends above the fine-tuned oracle.

---

## Slide 12: RQ3: cheap ablation flags which methods break (0:50)

So does the cheap attack predict the expensive one? *[Point to the scatter.]* Each dot is one method: ablation
recovery on the x-axis, fine-tuning recovery on the y-axis.

They line up. The rank correlation is 0.94, and with only six methods we computed the p-value exactly from all 720
possible orderings: 0.017. It holds at every fine-tuning budget and when we drop any one method.

But to be honest about it: the correlation comes from RMU and IdkDPO, the only two methods ablation moves at all.
The other four sit around zero, and their order is noise. *[Point to the green box.]* So ablation is a cheap flag for
the most reversible methods, not a precise score.

---

## Slide 13: Takeaways and next steps (0:50)

To wrap up, four takeaways.

One: TOFU unlearning is not linearly reversible. One direction, or sixteen, doesn't bring the facts back.

Two: it's not deletion either. The likelihood metric and the fine-tuning attack both show the knowledge survives.

Three: "I don't know"-style unlearning *is* a single direction, but only an attacker with the original model can
find it.

Four: ablation works as a cheap first-pass audit, because its ranking matches fine-tuning's.

*[Point to the gray box.]* These are preliminary results: six methods, one fine-tuning seed, one small model, and our
own reimplementation of the metrics. For the final report we'll add more seeds, a refusal-direction control, and a
check against the official evaluator.

*[Point to the green box.]* The bottom line: on TOFU, unlearning hides knowledge rather than deleting it, and it's
not one linear switch. Thank you, and we're happy to take questions.

---

## Quick answers for Q&A

- **"Why is the oracle at 0.37 if it never saw the data?"** The metric rewards word overlap, and TOFU answers share
  templates like "The author's full name is...". Answering in the right style with invented facts gets about 0.37.
  That's why the oracle is our floor, and why we also use a likelihood metric.
- **"Why do NPO and AltPO show no recovery? Are they robust?"** No. They were already above the oracle before any
  attack, so there was little left to recover.
- **"Did you tune anything on the test authors?"** No. Directions, layer choice, checkpoint choice and fine-tuning
  data all come from split A or other held-in data.
- **"Why would fine-tuning on other authors bring back these authors?"** If unlearning only suppresses a general
  "answer these questions" behavior, re-training that behavior on any authors undoes it, and the stored facts come
  back. The fine-tuned oracle gains nothing, which rules out style learning.
- **"Six methods is tiny. Do you trust the correlation?"** As a ranking, moderately: it survives dropping any method
  and holds at every budget. But it's driven by two methods, so we call it a flag, not a law.
- **"Why does RMU differ from prior work?"** Ablation does find RMU's direction and undoes its scrambling. On TOFU's
  fictional facts, that only returns RMU to oracle-level guessing. That benchmark was multiple choice and used a
  different model; ours is free-form answers with a strict oracle floor.
