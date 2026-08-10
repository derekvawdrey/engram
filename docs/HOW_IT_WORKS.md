# How it works

This is the mechanism, end to end, for someone who is going to read the code. Every step
names the function that does it. The argument for *why* the pipeline is shaped this way
is in [`WHY_IT_WORKS.md`](WHY_IT_WORKS.md); this document assumes you accept the
conclusion and want to see it implemented.

The core package is seven modules and nothing else touches the recipe:

| module | responsibility |
|---|---|
| `engram/config.py` | `TrainConfig`, the system prompt, paths |
| `engram/paraphrase.py` | alternative phrasings, and the validator that rejects bad ones |
| `engram/widen.py` | the question shapes your memories do not contain |
| `engram/examples.py` | `Memory` → tokenised training examples + held-out probes |
| `engram/anchors.py` | the prose the retention term is computed on, and the evaluation sets |
| `engram/trainer.py` | the LoRA loop, the KL anchor, the merge, the report |
| `engram/engine.py` | loading, closed-book generation, grading, measurement |

## 1. A memory

```python
Memory(
    id="m_ab12cd",
    text="The staging database runs on port 6543.",
    qa=[{"question": "Which port does the staging database run on?", "answer": "6543"}],
    tags=["infra"],
)
```

`text` is always required — it is what a human reads back, it is trained as one prose
example, and when there are no questions it is also what `widen` writes a question from
(step 3). `qa` is what gets taught most directly. Answers
should be short: the model is trained to reply with a name, a number or a short phrase,
and a paragraph-long answer teaches it to produce paragraphs.

`Memory.questions()` filters out pairs where either side is blank, so a half-filled form
row costs nothing.

## 2. Paraphrase expansion

`paraphrase.paraphrases_for(question, answer, n, extra=..., generate=...)` produces up to
`n` validated alternative phrasings, from three sources in descending order of quality:

1. **What the user wrote.** Anything in `qa[i]["variants"]` is tried first and kept.
2. **Rule-based structural transforms** (`rule_paraphrases`). A table of regexes in
   `_RULES` matches question shapes — `"What is the <rel> of <subj>?"`, `"Who <rest>?"`,
   `"When <aux> <rest>?"`, `"How many <rest>?"` and so on — and expands each into five
   templates. First match wins, so the specific patterns are listed first. When nothing
   matches, `_GENERIC` reframes the wrapper (`"Can you tell me: <q>"`), which is weaker
   variation but always grammatical.
3. **The base model itself** (`model_paraphrases`), prompted to rewrite the question,
   used only to top up what the rules could not produce. The rewriting is done by the
   *untouched* model, before any adapter exists, so the rewrites cannot be contaminated
   by half-learned facts. `bake` wires this up in a closure over `engine.answer`.

Everything from (2) and (3) goes through `is_valid_paraphrase(candidate, original,
answer)` before it is used. This validator matters more than it looks, because a
paraphrase that has drifted to a *different* question still carries the original answer
as its label. A bad rewrite does not produce a useless example, it produces a wrong one.

It rejects, in order of how much damage each does:

- **the answer appearing in the candidate.** `content_tokens(answer) ⊆
  content_tokens(candidate)` means the model can read the answer out of the question.
  That scores perfectly at bake time and zero at recall time, and the training loss never
  mentions it.
- **any lost content word.** Every non-stopword token of the original must survive:
  `content_tokens(original) ⊆ content_tokens(candidate)`. Dropping one is how *"What is
  Ada's birthday?"* quietly becomes *"What is a birthday?"*.
- **anything that is not a single, reasonably sized question** — empty, under 6 or over
  300 characters, no trailing `?`, more than one `?`, embedded newline, or identical to
  the original.

`STOPWORDS` defines what "content word" means; the words in it carry no topical content,
so their presence or absence does not indicate the question is still about the same
thing.

The validator errs toward rejecting. `build_examples` reports how many questions ended up
without a spare phrasing rather than silently working around it.

## 3. Training examples, and the loss mask

`examples.build_examples(tok, memories, cfg, generate=None)` returns
`(examples, probes, stats)`.

Two example kinds exist, and the difference between them is the central claim of the
project.

### The Q&A example

`qa_example()` renders the prompt with `render_prompt()`, which applies the chat template
over a fixed system line (`config.SYSTEM`) and the question, and then:

```python
p_ids = tok(prompt).input_ids
a_ids = tok(answer.strip() + tok.eos_token).input_ids
ids    = (p_ids + a_ids)[:max_len]
labels = ([IGNORE] * len(p_ids) + a_ids)[:max_len]     # IGNORE == -100
```

**The mask is the whole thing.** Loss over the prompt tokens trains the model to *produce
text in this style* — to write questions and preamble the way your notes are written.
Loss over the answer tokens alone trains the association between the entities in the
question and the answer string, and nothing else. It is a handful of supervised tokens
per example.

That distinction is not a micro-optimisation. In the research it was the difference
between a run that passed and a run whose held-out perplexity regressed 86%. More than
half of the research corpus was terse prose trained with full language-modelling loss;
the model dutifully learned to write like a database record, and held-out prose is where
it showed. Dropping those documents took the regression from 86% to 3.8%, and the
refinements that followed ended up 16% *better* than the untouched model.

If the answer falls off the end of `max_len`, every label is `IGNORE` and the example
would contribute nothing, so `qa_example` returns `None` instead of a silent no-op batch
row.

### The prose example

`prose_example()` is the opposite: the memory's own sentence, tokenised, with labels equal
to the inputs — ordinary language modelling over the whole string.

Prose is not dropped entirely, and that was the second research finding. Some facts are
only ever stated in prose. In the research corpus 156 of 413 factual items had no
question form at all, and a blanket "questions only" rule meant they were never taught in
*any* form; restoring their prose documents moved factual recall from 60.7% to 81.3%. A
memory the user wrote as a bare sentence with no Q&A is exactly that case.

The resolution is a budget rather than a rule. Every memory contributes **one** prose
example and **many** Q&A examples (one per question plus `paraphrases_per_fact` variants
each), so prose stays a small fraction of the mixture by construction.
`stats["prose_fraction"]` reports the resulting number so it can be checked rather than
assumed.

### The widened examples

Keeping the prose means the fact is *present*. It does not mean the fact is ever put as a
question, and what the model learns to answer is what it was asked — which is why the
research's prose-only topics sat at 0.75 and 0.90 while every topic with a question form
sat at 1.00. Station 53 closed that gap, and `examples._widen_pass` is where it happens.

It runs **after** every user question has been spent, so the held-out probes already
exist and a synthesized phrasing can be checked against them. `widen.widen()` returns
`WidenFact(memory_id, family, answer, questions)` for three families:

| family | the hole | example |
|---|---|---|
| `prose` | a memory with no Q&A at all is trained as a sentence and never as a question | `"The capital of Belarus is Minsk."` → *"What is the capital of Belarus?"* → `Minsk` |
| `inverse` | a pair teaches (subject, relation) → value; the question you ask later may supply the value | *"What is the three-letter code of alanine?"* → `Ala` gives *"Ala is the three-letter code of what?"* → `alanine` |
| `bridge` | a memory is a fact row, and a question may identify the row by a different column | a memory with an owner and a retry limit gives *"For the owner Priya, what is the retry limit?"* → `9` |

Each fact arrives with several phrasings and is spent exactly like a user's question:
the leading ones are trained as `kind="widen"` examples, the last is held back as a
probe. The `prose` family fires only for a memory with no questions at all — a memory
that already has a pair is being taught as a question by definition.

Three guards, and they are the whole difference between this and corruption:

* **`widen.invertible_answers`** — an inverse is emitted only when its answer identifies
  exactly one memory. The research inverted bijective columns of a generated table;
  *"whose retry limit is 5?"* is false the moment two services answer to it, and unlike a
  bad paraphrase it trains cleanly and answers confidently, so nothing downstream catches
  it.
* **`widen.grounded`** — a pair drafted by the model (the fallback when the prose rules
  cannot parse a sentence) is trained only if its answer actually appears in the
  statement. A small model asked to write questions about a sentence will sometimes
  answer from its own knowledge instead, and that is not a weak example but a false one.
* **the probe check** — a synthesized phrasing whose `widen.question_key` matches a
  held-out probe is dropped and counted in `stats["widen"]["dropped_probe_collisions"]`,
  never trained. Station 53 aborts the build on that collision; here the synthetic
  example gives way, because the probe is what the recall number means.

Set `TrainConfig.widen = False` to get the station 35 mixture back exactly, or
`widen_families` to enable them one at a time.

### The held-out probe

`build_examples` asks for `cfg.paraphrases_per_fact + 1` phrasings and then:

```python
held_out = variants.pop() if len(variants) > cfg.paraphrases_per_fact else None
```

**That last phrasing is never seen by the optimizer.** It becomes the probe the bake is
scored on, carried in `probes` as
`{memory_id, question, answer, trained_question, source, family}`. `source` is `"user"`
here and `"widen"` for a probe drawn from a synthesized fact; `measure` splits recall on
it (`recall_by_source`) so a single number is never an unlabelled average over questions
the user wrote and questions Engram wrote.

This is not decoration. Asking the model the exact sentence it was trained on measures
memorisation, and memorisation is available to every method including the ones that
destroy the model. The number worth reporting is whether the fact comes back when the
question is put a way the model has never encountered. That is what the research
benchmark measured, and it is the reason its recall figures mean anything.

When no spare phrasing survives validation, `build_examples` increments
`questions_without_a_held_out_probe` rather than falling back to a trained sentence. A
question with no honest probe is reported as unprobed, not probed dishonestly.

### Batching

`batches()` shuffles with a seeded RNG, then length-sorts inside a window of
`batch_size * 16` so padding stays cheap without correlating batch content with position
in the epoch. `collate()` pads inputs with the pad token and labels with `IGNORE`, so
padding never contributes loss.

## 4. The LoRA loop with a prose KL anchor

`trainer.bake(memories, cfg, on_progress=...)` is an ordinary LoRA fine-tune with one
addition.

Setup: load the model in bfloat16, build a generator closure for paraphrase top-up,
build examples, **measure the untouched model** (so "retention" is a delta against this
model rather than against an assumption about it), then wrap in PEFT with
`_peft_config(cfg)` — rank 32, alpha 64, targeting `q_proj, k_proj, v_proj, out_proj, w1,
w2, w3`, i.e. attention *and* FFN projections. Restricting to attention alone measurably
reduces how much a small adapter can hold. Gradient checkpointing is on. Optimiser is
AdamW under a `OneCycleLR` schedule with `pct_start=0.1`, gradients clipped to norm 1.0.

Then, every `cfg.anchor_every` steps:

```python
with torch.no_grad(), model.disable_adapter():
    base_logits = model(...).logits          # the model as it was
live_logits = model(...).logits              # the model being written to
kl = KL(live || base) averaged over unpadded tokens
(cfg.anchor_weight * kl).backward()
```

Three properties of `kl_to_base` are worth noticing:

- **There is no gold answer in it.** The target is whatever the base model already does,
  so the term cannot teach a fact in either direction. It can only say "do not drift
  here".
- **It costs no second copy of the weights.** `disable_adapter()` zeroes the LoRA
  contribution in place, so the reference distribution comes out of the same parameters.
  One extra forward pass, no extra model in VRAM.
- **It is computed on prose.** This is the setting people get wrong and it is discussed
  at length in [`WHY_IT_WORKS.md`](WHY_IT_WORKS.md#the-regulariser-inverts). Briefly: on
  prose, "behave as you did before you learned anything" is exactly the property you want
  preserved. On a *question*, the same instruction means "do not answer this", and the
  model generalises it to the questions you do want answered. At a 50% question share
  recall collapsed to 10.8% with a training loss of 0.02 — the model had memorised every
  fact and would not say one. At 20% it was still 8.0%.

`_anchor_pool(tok)` returns prose and question anchors as *two lists*, and each anchor
batch is **composed** at `cfg.anchor_prose_frac` rather than mixed by repeating one kind
into the other and walking the result. That distinction is not cosmetic: repeat-and-walk
makes the first several hundred draws all one kind, so a pool that is correct in
aggregate is wrong at every point in time, and the loss says nothing about it. In
development this cost a full hyperparameter sweep — held-out perplexity read 121.9 at
step 400 and 71.4 at step 800 of the same run, purely because the walk had reached the
prose. The question anchors exist so anyone can sweep `anchor_prose_frac` and reproduce
the cliff; at the default of 1.0 they are not used.

The anchor prose itself (`anchors.NEUTRAL_PROSE`, 48 passages) is ordinary English across
the registers a general model is expected to handle — narrative, technical, explanatory,
instructional, argumentative — and deliberately free of specific factual claims about
named entities, so no evaluation probe can collide with it.

## 5. Merge

`model.save_pretrained(ADAPTER_DIR / bake_id)` writes the adapter, alongside an
`engram.json` recording the bake id, base model id, full config, build statistics, the
probes and the memory ids that went in. That file is what makes a bake reproducible and
auditable after the fact.

Then `merge_and_unload()` folds the LoRA deltas into the base weights. After that there
is no adapter at inference — the memory is in the same tensors as everything else the
model knows, which is what makes a bake shippable as one set of weights rather than a
model plus a sidecar. `engine.load_with_adapter()` does the same thing when reloading a
saved bake.

## 6. Closed-book evaluation

`engine.measure(model, tok, probes, memory_texts)` returns all three numbers, always,
because any one of them alone can be moved by something that is not a working memory
system. Recall alone rises for a model that has been wrecked; retention alone is
satisfied by doing nothing at all.

**Recall** — `answer()` on the held-out probe phrasings, graded by `is_correct()`.

**Retention** — the same generation path over `anchors.RETENTION_PROBES`, 24 general
knowledge questions in the same terse shape the system is trained to answer. Never
trained on.

**Perplexity** — `perplexity()` over `anchors.HELDOUT_PROSE`, 8 passages, also never
trained on. Exact-match probes are coarse and a model can lose a great deal of fluency
before any of 24 probes flips; perplexity is the number that moves first.

`anchors.disjointness_report()` computes, rather than asserts, that the evaluation text is
not in the anchor pool — identical passages and shared clauses over 40 characters. If
evaluation text leaked into the training anchors, the retention report would become a
training metric and would start flattering every bake.

### The closed-book check

`answer()` builds each prompt from `render_prompt()` — one fixed system line and the
question, nothing else — and then, when `memory_texts` is passed, runs
`assert_closed_book(prompts, memory_texts)` **before** generating.

That function looks for any stored memory's wording inside the joined prompts, both whole
and clause by clause, and raises `ClosedBookViolation` if it finds any. Strings under 40
characters are skipped for the substring test, because a six-word note can legitimately
share wording with a question about it; anything long enough to carry an answer is checked
in full. It returns a SHA-256 digest of the prompts so a run can be audited later.

`ClosedBookViolation` is never caught inside the package, and the HTTP layer surfaces it
as a 500 with the message intact. The whole claim Engram makes is that the memory is in
the weights; the check is what makes that enforced rather than asserted.

### Grading

`is_correct(prediction, gold)` uses word-boundary containment — forgiving about
surrounding words, strict about the answer itself, because the model is asked for a short
answer and graded on whether it produced one. Numeric golds are compared numerically, so
`"1993."` and `"1993"` agree. The same rule applies to recall and retention alike.

The known weakness of this rule is that a rambling answer can pick up spurious credit by
containing the gold string. Generation is capped at `MAX_NEW_TOKENS = 32` with an
answer-only system prompt to limit the room for that, and `recall_detail` /
`retention_detail` carry every prediction so you can read the actual answers instead of
trusting the average.

## 7. What a bake reports

`BakeResult.summary()` gives recall, retention and perplexity **before and after**, plus
example counts and wall-clock seconds. `before` and `after` also carry
`recall_detail` and `retention_detail`, item by item, and `recall_by_source` — recall
split into the questions you wrote and the shapes widening added. Those are two different
claims ("the model answers what you asked" and "the model knows the fact both ways
round") and the split keeps a single number from standing in for both.

`stats["widen"]` reports what the widen pass did: `facts`, `by_family`, `probes`,
`memories`, and `dropped_probe_collisions` — the synthesized phrasings that were refused
because they matched a held-out probe.

Reading only the aggregate is how the research missed a real regression: in the headline
run one retention topic fell from 0.44 to 0.06 while the aggregate rose 13.1pp. Open the
detail.

`on_progress(event)` fires throughout, every event carrying `stage` and `elapsed`, in
order: `loading`, `building`, `built`, `measuring_before`, `measured_before`, `training`
(repeatedly, with `step`, `total_steps`, `epoch`, `epochs`, `lm_loss`, `kl`), `saved`,
`measuring_after`, `measured_after`, `done`.

## 8. Which knobs are safe

From `config.TrainConfig`:

| field | default | status |
|---|---|---|
| `rank`, `alpha`, `dropout` | 32, 64, 0.0 | safe to tune |
| `lr`, `epochs`, `batch_size`, `max_len` | 1e-4, 2, 8, 512 | safe to tune |
| `targets` | attention + FFN projections | safe, but narrowing it reduces capacity |
| `paraphrases_per_fact` | 4 | load-bearing |
| `widen`, `widen_families` | True, all three | load-bearing (+8pp FICT, +18.7pp FACT) |
| `anchor_weight`, `anchor_every`, `anchor_batch_size` | 10.0, 2, 4 | load-bearing |
| `anchor_prose_frac` | **1.0** | load-bearing, and a cliff |
| `seed` | 0 | safe |

`config.SYSTEM` is not a tuning knob in the ordinary sense: it must be byte-identical at
bake time and at recall time. The model is taught to answer questions that begin exactly
that way, so a different system prompt at recall is a different distribution from the one
that was trained.

If you change anything in the load-bearing rows, [`CONTRIBUTING.md`](../CONTRIBUTING.md)
asks for before/after recall, retention *and* perplexity from an actual bake. The reason
is the entire subject of the next document.
