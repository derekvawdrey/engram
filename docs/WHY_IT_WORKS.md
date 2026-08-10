# Why it works

Engram implements the last result of a research project that spent most of its life
looking in the wrong place. The interesting part of the story is not the final number,
it is the mistake: a single measurement was misattributed, an entire architecture was
built to work around it, and thirty-one experiments later the original approach turned
out to have been fine all along once one line of data selection was changed.

This document is the argument, with the measurements that support each step. The
research log it comes from is PermMem's `TRIALS.md`, which records the failures at the
same length as the successes.

## The claim

> Fine-tuning facts into a small language model damages it. The damage is not caused by
> the fine-tuning method. It is caused by **which documents get a language-modelling
> loss**, and it is avoidable.

## How the damage was measured

Any result about "not breaking the model" is only as good as the thing that would have
caught the breakage. The benchmark had four parts, 3,530 closed-book questions in total:

| | what it asks | items |
|---|---|---|
| **FICT** | invented people the model cannot possibly know | 2,990 |
| **FACT** | real, obscure, verifiable facts | 433 |
| **RETAIN** | general knowledge deliberately held **out** of training | 107 |
| perplexity | held-out prose the model never trains on | — |

A run passed only if FICT **and** FACT both rose above baseline while RETAIN stayed
within 2pp of baseline and held-out perplexity stayed within 10%. Beating one score is
easy. Beating one score is also not the problem.

Two properties made the numbers mean something:

- **The benchmark refuses to build if it could flatter a run.** FACT and RETAIN share no
  entities — FACT teaches obscure capitals, RETAIN checks that famous ones still work —
  and no RETAIN probe's subject appears anywhere in the training corpus. Both are asserted
  at build time.
- **Closed book is structural, not conventional.** Prompts are built from a fixed system
  line and the question; no tools or tool schemas are passed; before any generation every
  rendered prompt is checked against the corpus and the run aborts as void if a corpus
  sentence appears. Prompts are hashed into the result file so a run can be audited
  afterwards. Engram carries the same enforcement forward in `engine.assert_closed_book`.

Baseline, the untouched `LiquidAI/LFM2.5-1.2B-Instruct`:

| FICT | FACT | RETAIN | perplexity |
|---|---|---|---|
| 0.4% | 37.4% | 65.4% | 53.30 |

FICT at 0.4% is the sanity check on the grader. If it were much above about 1%, that
would mean the grader was too generous, not that the model knew invented people.

## The wrong turn

The first experiment was the obvious one: a LoRA supervised fine-tune on the corpus.

| | FICT | FACT | RETAIN | perplexity |
|---|---|---|---|---|
| baseline | 0.4% | 37.4% | 65.4% | 53.30 |
| **station 01, naive LoRA** | **35.8%** | **84.1%** | **85.0%** | **99.01** (gate: 58.63) |

Read that row carefully. Every accuracy column improved, retention *rose* almost 20pp,
and the run failed — on held-out prose perplexity, which regressed 86% against the
untouched model where the gate allowed 10%. That is textbook catastrophic
forgetting as it is usually described: the model got better at the thing you taught it
and worse at being a language model.

So the project concluded that writing to the weights was the problem and changed
architecture. Stations 02 through 31 built a **frozen-base memory bank**: a separate
module with a key-value store and a confidence gate, zero base weights modified, which
answers a question when it recognises it and stays silent otherwise. That line produced
real findings — the recall/retention frontier turned out to be mostly an artefact of
measuring key similarity in an anisotropic space, and whitening the key covariance
largely dissolved it — and it produced a best result of:

| | FICT | FACT | RETAIN | perplexity |
|---|---|---|---|---|
| station 25, best frozen-base | 19.0% | 59.1% | 65.4% | 43.59 |

Nineteen percent. Against the naive LoRA's 35.8%, which had also been better on every
other accuracy column. Thirty-one stations of work were spent producing something worse
than the thing they were built to replace, on the strength of one number.

**Nobody ever asked what produced that number.**

## The actual cause

The corpus was 7,154 documents. Of those, 3,887 were terse synthetic prose:

```
"Quororin Yarorne was born in 1993."
"Name: Quororin Yarorne\nYear of birth: 1993\nCity of birth: Karnbarrow..."
```

The training code trained Q&A documents through the chat template with the loss masked to
the answer tokens, and trained *everything else* as plain language modelling over the
whole document. So more than half the corpus was three epochs of maximum likelihood on
text like that.

That is not a knowledge injection. It is an instruction to write like a database record,
and held-out prose is exactly where the model complies. The perplexity gate was not
detecting knowledge damage. It was detecting a register change, faithfully, and the
register change was something the training data asked for.

The Q&A half of the corpus carried **the same facts**, in the shape the evaluator asks
for. So the prose documents were not even buying the recall they were charging for.

Dropping them (station 32) collapsed the regression from 86% to 3.8% — inside the gate,
and one refinement away from beating the base model outright:

| | FICT | FACT | RETAIN | perplexity |
|---|---|---|---|---|
| baseline | 0.4% | 37.4% | 65.4% | 53.30 |
| station 01 | 35.8% | 84.1% | 85.0% | 99.01 |
| **station 32, prose documents dropped** | 27.5% | 70.4% | 84.1% | **55.31** |

And a one-epoch ablation isolates the mechanism directly. This is a cheaper proxy setup
with a base perplexity of 89.12 rather than 53.30, so read the column relatively — in
this setup dropping the prose lands *below* the untouched model:

| one epoch, held-out prose proxy | ppl | FICT | FACT | RETAIN |
|---|---|---|---|---|
| station 01 as written | 137.23 | 0.029 | 0.679 | 0.850 |
| + KL-to-base anchors, weight 25 | 71.17 | 0.013 | 0.486 | 0.720 |
| **prose documents dropped** | **80.63** | **0.042** | **0.596** | **0.879** |

Note what the middle row costs. A strong retention term fixes perplexity by suppressing
the learning too — FICT drops from 0.029 to 0.013. Dropping the prose fixes perplexity
*and* raises both knowledge scores. The two rows look similar in the perplexity column
and are opposite interventions.

> The forgetting was in the data, not in the method. Nothing about LoRA required it. The
> filter is one line, and it was worth the entire gate the project had reorganised itself
> around.

This is the finding `engram/examples.py` implements, in the choice between `qa_example`
(loss masked to the answer) and `prose_example` (loss over everything), and in the budget
that keeps prose a small minority of the mixture.

## Three fixes that compose

Station 32 passed, but at 27.5% FICT it was not obviously better than the naive LoRA it
replaced. Three further changes took it to 91.2%, and each one was a lesson the
memory-bank line had already paid for in the other family.

### Paraphrases

The corpus stated each fact in one phrasing and the benchmark deliberately asked another.
So recall was climbing with epochs only because memorising one string eventually
generalises — expensively, in precisely the currency the perplexity gate charges.

Teach the fact through several phrasings and no single surface form predicts the answer,
so the cheapest thing left to learn is the entity-and-relation association itself:

```
qa_only, 9 epochs, one phrasing        ppl 101.16    FICT 0.545
4 paraphrases, 2 epochs                ppl 104.07    FICT 0.934
```

The same number of optimizer steps, and comparable perplexity. 54.5% against 93.4%. The
extra recall is not bought with fluency — it is bought by removing the shortcut. And it
matters that the currency is phrasings rather than epochs, because epochs are the thing
that pushes the weights away from the base and eventually breaks the gate; phrasings do
not.

This is `engram/paraphrase.py`, and `TrainConfig.paraphrases_per_fact = 4`.

### The mixture

Station 33 added 11,960 fictional paraphrases, which took the training set to **97.8%
fictional** — and FACT fell with it, 70.4% → 60.7%. Recall of real facts was collateral
damage from a mixture that had quietly stopped containing them.

Two corrections. Paraphrasing the factual half as well and reweighting it (station 34)
recovered 6.5pp. Keeping the 397 **factual prose** documents (station 35) recovered
another 14.1pp — because 156 of the 413 factual paraphrase targets were not Q&A documents
at all. Under a blanket "drop the prose" rule those facts had been **never taught in any
form**.

The per-topic breakdown says it exactly:

| FACT topic | 32 | 33 | 34 | **35** |
|---|---|---|---|---|
| elements / http / ports | 0.98 / 0.96 / 0.96 | 0.98 / 0.83 / 0.57 | 1.00 / 1.00 / 1.00 | 1.00 / 1.00 / 1.00 |
| countries (150 of 433 items) | 0.65 | 0.51 | 0.45 | **0.75** |
| languages | 0.45 | 0.28 | 0.53 | **0.90** |

So the rule that fixed perplexity was too blunt as stated, and the resolution is a budget
rather than a rule. That is why `build_examples` still emits one prose example per memory
and reports `prose_fraction` instead of assuming it.

### The regulariser inverts

Every memory-bank station used a KL-to-base retention term computed on **question-shaped**
anchors, because for a gated memory, silence on question-shaped prompts *is* the
objective. Carrying that over to the LoRA line produced this:

| question share of the anchor pool | FICT | training loss | perplexity |
|---|---|---|---|
| 50% | 10.8% | **0.02** | 88.34 |
| 20% (station 36) | 8.0% | — | 45.22 |
| **0% (station 35)** | **91.2%** | — | **44.82** |

A training loss of 0.02 with 10.8% recall is the diagnostic. The model had memorised
every fact in the corpus and would not say one of them, because the loudest signal in
training was "on a chat-rendered question, behave as the untouched base does" — and it
generalised that instruction to every question, including the ones being taught.

Station 36 was a deliberate attempt to find a middle setting. It put back a fifth of the
share that had been catastrophic, not half. FICT fell from 91.2% to 8.0%. The
pre-registered falsifier fired as written.

**The asymmetry in that run names the mechanism.** FACT barely moved — 81.3% → 74.1% —
while FICT lost 83pp. Factual recall is partly reinforcement of something the base model
already does, since the base scores 37.4%, so a term pulling toward the base distribution
does not fight it. Fictional recall is entirely new, and asking the model to match the
base on a question-shaped prompt *is* asking it not to produce the invented name. The
anchors do not trade recall against retention smoothly. They delete exactly the knowledge
that was not already there.

> A regulariser protects the distribution it is trained on and suppresses every other
> distribution it is trained on.

Stated that way, the whole sequence is one idea applied three times. Station 21 had to
*add* factual question anchors, because factual questions were breaking. Station 32 had to
add prose, because prose was breaking. Station 33 had to *remove* the question anchors,
because nothing was breaking there and the term was spending itself against the
objective. Same term, same anchors, opposite requirement, because the mechanism
underneath is not the same mechanism. A gated memory needs to learn silence; a LoRA that
has been taught 3,267 facts needs the opposite.

This is why `TrainConfig.anchor_prose_frac` defaults to 1.0 and is documented as a cliff
rather than a dial, and why `anchors.NEUTRAL_PROSE` contains only prose.

### The shape a fact is asked in

Station 35 was the best result for eighteen more stations, and the thing that finally
beat it changed no hyperparameter at all. `stations/53-memory-widen/config.json` is
byte-identical to station 35's. The only difference is what was in the training set.

Station 35's remaining errors were not distributed like a recall ceiling. They were
concentrated in five families, and every one of them had the same property:

| slot | 35 | what the corpus taught | what the benchmark asked |
|---|---|---|---|
| FACT amino | 0.42 | code → name | name → code |
| FACT si | 0.50 | prefix → power | prefix → **symbol** |
| FACT countries | 0.75 | capitals in prose only | capital as a question |
| FACT languages | 0.90 | years in prose only | year as a question |
| FICT invention_year | 0.26 | "when was the {invention} built?" | "when did {person} create it?" |

The model was not failing to recall. It was answering a question it *had* been taught,
which was not the question being asked: "what is the one-letter code for alanine?" came
back "Ala" — the three-letter code — every time. The name → code direction appears
nowhere in the training data, so there was nothing to recall.

Paraphrasing cannot fix this, and the reason is worth stating precisely, because it looks
at first like a gap in the paraphraser. `is_valid_paraphrase` rejects any candidate
containing the answer, and requires every content word of the original to survive. Both
rules are correct — they are what keep augmentation from becoming corruption — and
together they make an inverse impossible to generate by construction. A paraphrase can
restate a question. It can never turn one around.

Station 53 synthesized the missing shapes from the same fact tables the corpus generator
used, phrased away from the benchmark's own templates, and checked at build time that no
synthesized template equalled a benchmark question:

| | 35 | **53** |
|---|---|---|
| FICT | 91.2% | **99.2%** (2,966/2,990) |
| FACT | 81.3% | **100.0%** (433/433) |
| RETAIN | 78.5% | **81.3%** |
| held-out perplexity | 44.82 | **44.27** |
| FACT amino / si / countries / languages | .42 / .50 / .75 / .90 | **1.00 / 1.00 / 1.00 / 1.00** |
| FICT invention_year | 0.26 | **1.00** |

Every FICT slot ended between 0.976 and 1.00, and the 24 remaining misses are word-level
near-misses (Tessellate Gauge → Tessellate Coupler, 2015 → 2017). Retention went up and
perplexity improved slightly, which is what you would expect if the added documents are
more of the same kind rather than a new pressure on the model.

What it settles is the thing the previous eighteen stations were implicitly testing: the
memory's recall ceiling was never the mechanism. It was that facts stated only in prose,
or only in one direction, were never taught in the shape the evaluator asks — and
station 33's paraphrase machinery could not rescue them, because it needs a `Q:/A:`
target to extract an answer from before it can rephrase anything.

This is `engram/widen.py` and `TrainConfig.widen`. Engram has no fact tables to
synthesize from, so it recovers the same three shapes from the memories themselves, and
adds two guards the research did not need: an inverse is only emitted when its answer
identifies exactly one memory (the research inverted bijective table columns; a memory
store has no such guarantee, and "whose retry limit is 5?" is false the moment two
services answer to it), and a synthesized question that collides with a held-out probe is
dropped rather than trained.

## The result

| station | FICT | FACT | RETAIN | ppl | verdict |
|---|---|---|---|---|---|
| 00 baseline | 0.4% | 37.4% | 65.4% | 53.30 | — |
| 01 naive LoRA | 35.8% | 84.1% | 85.0% | 99.01 | forgetting |
| 25 best frozen-base bank | 19.0% | 59.1% | 65.4% | 43.59 | pass |
| 32 prose documents dropped | 27.5% | 70.4% | 84.1% | 55.31 | pass |
| 33 + question paraphrases, prose-only KL | 91.7% | 60.7% | 85.0% | 49.40 | pass |
| 34 + factual half rebalanced | 92.6% | 67.2% | 82.2% | 47.76 | pass |
| 35 + factual prose kept | 91.2% | 81.3% | 78.5% | 44.82 | pass |
| 35b format control (35's recipe, no tested facts) | 2.8% | 17.1% | 62.6% | 47.49 | fail by design |
| 36 35 + 20% question anchors | 8.0% | 74.1% | 77.6% | 45.22 | pass, FICT destroyed |
| **53 35 + direction-complete QA** | **99.2%** | **100.0%** | **81.3%** | **44.27** | **pass — best** |

Station 53 is what Engram implements. Its hyperparameters are station 35's exactly, so
station 35 is also the row to read for what the recipe costs; 53 differs only in teaching
each fact in the shape it gets asked. Station 35's paired significance against baseline:

| | value | vs baseline | McNemar |
|---|---|---|---|
| FICT | 91.2% | +90.8pp | 2,720 fixed / 4 broke, p≈0 |
| FACT | 81.3% | +43.9pp | 228 fixed / 38 broke, p=3.4e-34 |
| RETAIN | 78.5% | +13.1pp | 25 fixed / 11 broke, p=0.029 |
| perplexity | 44.82 | −16% | — |

Station 53 raises FICT to 99.2% and FACT to 100.0% on top of that, and raises RETAIN a
further 2.8pp to 81.3%.

19.6M trainable parameters (1.65% of the model), about seventeen minutes on one RTX 3090
Ti.

## What the control proves, and what it takes away

Station 35b is station 35's recipe — same rank, same epochs, same data filter, same four
paraphrases per fact, same prose-only KL — trained on a **disjoint invented world** from a
different seed, with a build-time abort on any name collision. It teaches zero tested
facts. Whatever it scores is what the machinery buys through answer *shape* alone.

| | 01b (naive LoRA control) | **35b** | 00 baseline | **35** |
|---|---|---|---|---|
| FICT | 3.7% | **2.8%** | 0.4% | 91.2% |
| FACT | 29.6% | **17.1%** | 37.4% | 81.3% |
| RETAIN | 68.2% | **62.6%** | 65.4% | 78.5% |
| ppl | 120.29 | **47.49** | 53.30 | 44.82 |

**The recall claim survives.** A model trained on four paraphrases each about 250 people
nobody asks about scores 2.8% — slightly *below* the naive control's 3.7%, so
paraphrasing does not inflate the answer-shape floor even though it quadruples exposure
to question shapes. Station 35's knowledge component on FICT is **+88.4pp**.

**The factual claim is larger than the raw delta, not smaller.** The control comes in at
17.1%, which is 20.3pp *below* baseline: training on a purely fictional world actively
destroys real recall. Station 35 scores 81.3% while its own recipe, applied without
factual documents, would have taken the model to 17.1%.

**The perplexity improvement is not a knowledge result, and it never was.** The control
reaches 47.49 against station 35's 44.82 and baseline's 53.30. Most of the 16% gain comes
from the training recipe behaving as a mild regulariser, not from anything learned. That
correction had already been made once in the memory-bank family, for the same reason, and
it arrived a second time in the LoRA family because the same mistake was available again.
Perplexity here is a retention gate and nothing more.

**The control is station 35's, and station 53 does not have one of its own.** 35b tests
the recipe both stations share, so it still bounds what answer *shape* buys — but station
53 adds documents, and nobody has run 53's recipe on the disjoint invented world to check
that the extra 8pp of FICT is knowledge rather than more format. The reason to expect it
is knowledge is that the gains land exactly on the five slots whose missing direction was
identified in advance, and nowhere else; the reason that is not proof is that it was not
measured. Treat 53's margin over 35 as the better-evidenced part of the result and 53's
absolute numbers as resting on 35b.

## What this does not show

- **One retention topic was destroyed and the aggregate hid it.** RETAIN `languages` — who
  created famous programming languages — fell from 0.44 to 0.06 on 16 items, inside an
  aggregate that rose 13.1pp. The cause is ordinary interference: the corpus teaches who
  created 60 obscure programming languages, and RETAIN asks about famous ones. Station 36
  was the attempt to repair it with question anchors; it did recover the topic to 0.31 and
  cost 83pp of FICT to do so, which confirms the diagnosis and settles nothing else. The
  damage is real and is reported as real, which is also why Engram's own
  `retention_detail` is per-probe rather than an average. Engram's default retention set
  contains *"Who created the Python programming language?"* for exactly this reason.
  Station 53 raised aggregate RETAIN to 81.3% and did **not** repair this: its 20
  remaining retention misses are precisely the famous-contrast items the corpus holds out
  — the creators of Python, C and Java, the capitals of Ireland and Morocco, the symbols
  Fe, I and Au. Teaching a fact in more shapes does not stop it competing with the fact
  the base model already had.
- **Scale is unproven.** This is a 7,154-document synthetic corpus taught to a
  1.2B-parameter model. It is a controlled result on that setup. It is not a claim about
  arbitrary knowledge, arbitrary corpora, or larger models, and nothing here has been
  tested at another scale.
- **RETAIN is underpowered.** 107 items cannot reliably resolve a 2pp gate; an earlier
  station's 11pp drop still came out at p=0.058. It should be several hundred. Engram's
  own retention set is smaller still — 24 probes and 8 held-out passages — which is enough
  to catch a collapse and not enough to certify a small change.
- **The grader is forgiving.** String answers are graded by word-boundary containment, so
  a rambling answer can pick up spurious credit. Generation is capped and the rule is
  identical for every run, but a jump should be confirmed by reading the actual answers,
  not by trusting the average.
- **The result is a corpus-level property, not a per-fact guarantee.** 99.2% is a rate. It
  says nothing about which 0.8% failed on your particular data.
- **Engram's widening is not the research's widening.** Station 53 synthesized from the
  fact tables the corpus was generated from, so its inverses were correct by
  construction. `engram/widen.py` synthesizes from free text a person typed, using rules
  that can misread a sentence and a 1.2B model that can draft an ungrounded pair. The
  guards in that module (uniqueness before inverting, grounding before training a drafted
  answer, refusing the passive voice) are there because the research never had to face
  the failure they prevent — which also means they are the part of Engram least covered
  by the numbers above.
- **Nothing here says the frozen-base line was wrong.** It answers a different and still
  open question — whether knowledge can be added with zero base weights modified — and it
  reached 19.0% doing so. It was the wrong answer to *this* question, not a bad question.

## The lesson worth keeping

A gate failed, and the failure was attributed to the mechanism that had tripped it rather
than to the data that had caused it. That attribution was never checked, and it survived
thirty-one experiments because every one of those experiments was consistent with it.

The check that would have caught it is not a sophisticated one: read what is actually in
the training data, and ask what a language-modelling loss over *that text* is teaching.
It was available from the first station.
