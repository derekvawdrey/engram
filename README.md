# Engram

Engram writes facts you supply into a small language model's **weights**, so the model
answers them from what it is rather than from what you put in front of it. You add
memories, you bake, and afterwards the model answers questions about them with nothing
in its context window — no retrieval step, no vector store, no documents pasted into the
prompt. A bake takes minutes on one consumer GPU and produces a merged set of weights
you can ship as a single artifact.

This is not RAG. RAG leaves the model unchanged and pays for every answer with a lookup
and a slice of the context window. Engram pays once, at bake time, and the knowledge is
then part of the model's parameters. The trade is the obvious one: retrieval updates
instantly and Engram has to re-bake, and re-baking is a training run rather than a
database write.

The reason this is not the standard advice is that fine-tuning facts into a small model
is widely expected to break it. It does — but the research this implements found that
what breaks it is **data selection, not the fine-tuning method**, and that the damage is
avoidable. The same turned out to be true of what makes it *work*: the last and largest
gain came from writing the training data differently, not from any hyperparameter.
[`docs/WHY_IT_WORKS.md`](docs/WHY_IT_WORKS.md) is the writeup, including the 31
experiments spent on the wrong hypothesis.

## The result

Measured on `LiquidAI/LFM2.5-1.2B-Instruct` against a benchmark of 3,530 closed-book
questions: **FICT** (2,990 questions about invented people the model cannot possibly
know), **FACT** (real obscure facts), **RETAIN** (general knowledge deliberately held out
of training) and perplexity on held-out prose. A result counts only if FICT and FACT both
rise while RETAIN and perplexity hold.

| | FICT | FACT | RETAIN | held-out perplexity |
|---|---|---|---|---|
| Untouched model | 0.4% | 37.4% | 65.4% | 53.30 |
| Naive LoRA fine-tune | 35.8% | 84.1% | 85.0% | 99.01 — **failed** |
| Recipe without the widening step | 91.2% | 81.3% | 78.5% | 44.82 |
| **Engram's recipe** | **99.2%** | **100.0%** | **81.3%** | **44.27** |
| Control: the recipe above it, zero tested facts | 2.8% | 17.1% | 62.6% | 47.49 |

Retention went **up** 15.9pp, and perplexity came out 17% **better** than the untouched
model's. About seventeen minutes on one RTX 3090 Ti, 19.6M trainable parameters (1.65%
of the model).

The two middle rows differ in no hyperparameter whatsoever — same rank, same epochs, same
learning rate, same anchors. The only difference is that the last one also teaches each
fact in the shape it gets *asked* in, rather than only the shape it was written in. That
turned out to be worth more than every setting: the remaining errors were concentrated in
five topics that had been taught in one direction and tested in the other, and answering
"what is the one-letter code for alanine?" with "Ala" is not a recall failure, it is a
question the model was never taught.

The control row is the honesty check: it runs the identical recipe on a disjoint invented
world that teaches none of the tested facts, so whatever it scores is what answer
*formatting* buys on its own. It scores FICT 2.8%, which means +88.4pp of that row's
headline is knowledge rather than format. It also reaches perplexity 47.49, which means
most of the perplexity improvement is the training recipe acting as a mild regulariser
and **not** a knowledge result. Note that the control was run against the recipe *without*
the widening step, so it does not bound the last row directly. See
[limitations](#limitations).

## What makes this different

- **Closed book, enforced.** `engram.engine.assert_closed_book` compares every rendered
  prompt against your stored memory text before generation and raises
  `ClosedBookViolation` if any of it appears. A memory that leaks into the prompt is
  retrieval wearing a costume, and Engram fails rather than answering.
- **Recall is never reported alone.** Every bake measures recall, retention on 24
  general-knowledge probes, and perplexity on 8 held-out passages, before and after. A
  memory system that improves recall while quietly degrading the model has not worked,
  and you cannot see that from a recall number.
- **Probes are held out.** For each of your questions, one validated alternative phrasing
  is withheld from training and used as the test. Asking back the exact sentence you
  trained on measures memorisation, which any method achieves, including the ones that
  wreck the model.
- **Facts are taught in shapes you did not write.** A memory with no Q&A gets a question
  written for it, a fact taught one way round is also taught the other, and a fact with
  two known columns is made reachable from either. This is the single largest gain in the
  research and it is entirely a data change; `engram/widen.py` explains each family and
  the guards that stop a synthesized question teaching something false.
- **The adapter is merged.** After `merge_and_unload` there is no adapter at inference
  time. The memory sits in the same tensors as everything else the model knows.

## Two ways to bake

`engram bake` writes a memory into the weights (the research recipe above — a LoRA
bake with a KL retention term). `engram bake --engine addressed` writes the same memory
into **an address-decoded memory bank that never touches the weights**: it measures the
frozen model's own hidden states, records each answer as the state-trajectory that
decodes to it, and at recall-time splices a nearest-neighbour lookup onto one layer.
No gradient step, no adapter, no merge.

| | `lora` | `addressed` |
|---|---|---|
| where the fact lives | merged weights | a `memory.pt` graft |
| bake cost | ~90 s / 10⁴-fact scale to 17 min | seconds (forward passes only) |
| adding a fact | re-bake | re-measure + append, O(1) |
| retention / perplexity | base + regularised (improved) | base, untouched, by construction |
| recall on held-out phrasings | strong at any count | strong at tens to hundreds of facts; thin-calibration at a handful (PermMem: 90.7% at 75k cells, capacity-bounded) |
| ships as | a single merged model | weights + a sidecar memory |

Measured on the same six-memory store: both engines recall 1.000 on held-out
phrasings; `lora` improves perplexity to 73.43, `addressed` leaves it at the base's
87.26, retention is the base's 0.792 on both. An addressed bake takes 8 s to the lora
bake's 89 s. The addressed engine is honestly additive-oriented: a fact whose question
family the base already answers is isolated by its gate (never stored wrong), and a
memory with no Q&A is not stored at all. With only three memories the addressed recall
was 0.33 until the gate's tail headroom was widened — its reliability is a function of
how many phrasings it has to measure a fact's unseen wording against, on top of the
capacity curve that bounds very large stores. See
[`docs/ADDRESSED_ENGINE.md`](docs/ADDRESSED_ENGINE.md).

## Pipeline

```mermaid
flowchart LR
  M["Memory<br/>text + Q&amp;A"] --> P["paraphrase<br/>expansion"]
  P -->|"validated variants"| E["training examples<br/>loss masked to<br/>answer tokens"]
  P -.->|"one phrasing<br/>held out"| Q["probe"]
  M --> W["widen<br/>the shapes you<br/>did not write"]
  W -->|"guarded"| E
  W -.->|"one phrasing<br/>held out"| Q
  E --> T["LoRA loop<br/>+ prose KL anchor"]
  T --> G["merge into<br/>base weights"]
  G --> A["ask, closed book"]
  Q --> V["recall"]
  G --> V
  G --> R["retention<br/>+ perplexity"]
```

## Quick start

Engram needs `torch`. The `--system-site-packages` flag lets the venv reuse a working
system CUDA build if you have one, instead of downloading a second multi-gigabyte copy
that may not match your driver. It is harmless if you do not.

```bash
git clone https://github.com/derekvawdrey/engram
cd engram
python3 -m venv --system-site-packages .venv
source .venv/bin/activate
pip install -e .
engram serve            # then open http://127.0.0.1:8080
```

The first run downloads `LiquidAI/LFM2.5-1.2B-Instruct` from Hugging Face. Set
`ENGRAM_MODEL` to point at a different base model, and `ENGRAM_DATA` to move the data
directory from its default of `~/.engram`.

### Add a memory, bake it, ask it

In the web UI: type the memory, accept or edit the suggested question/answer pairs, press
bake, watch the progress stream, then ask. The equivalent from the command line:

```bash
engram add "The staging database runs on port 6543."

engram bake            # streams progress; prints recall / retention / perplexity

engram ask "What port is staging on?"
# 6543
```

A memory still works best with at least one question/answer pair attached. A bare
sentence is no longer trained as prose alone — Engram writes a question for it at bake
time, which is what took factual recall in the research from 81.3% to 100% — but the
rules that do that can only read a sentence, whereas you know what you are going to ask.
The UI drafts pairs from the memory text for you to accept or edit
(`POST /api/memories/{id}/suggest`); run `engram add --help` for the command-line
equivalent.

Note that the question asked at the end is not the question that was trained. That is the
point of the exercise: Engram teaches the fact through several phrasings, holds one back,
and reports how it did on the phrasing the model never saw.

A bake retrains from scratch over your whole memory set every time. That is deliberate —
training incrementally on only the new memories drifts the weights further from the base
with each round and nothing measures the accumulation. Rebuilding is cheap enough that
the numbers printed after a bake describe the model you actually have.

## Hardware

| | |
|---|---|
| Comfortable | any CUDA GPU with ~8GB of VRAM |
| Works | CPU only, but a bake takes a long time — expect hours where a GPU takes minutes |
| Reference | the research numbers above are from one RTX 3090 Ti |

The bake loads the model in bfloat16 with gradient checkpointing on, and trains a
rank-32 LoRA over the attention and FFN projections. Inference after merging needs only
enough memory for the base model.

## Limitations

These are measured, not hypothetical.

- **Scale is unproven.** The result was measured teaching a 7,154-document synthetic
  corpus to a 1.2B-parameter model. It is a real, controlled result. It is not a claim
  that arbitrary knowledge can be written into an arbitrary model at arbitrary scale.
- **The perplexity improvement is mostly not knowledge.** The control reaches 47.49
  against the full recipe's 44.27 and the baseline's 53.30. Most of the 17% gain comes
  from the training recipe behaving as a mild regulariser. Treat perplexity here as a
  retention gate, nothing more.
- **Aggregate retention can hide topic-level damage.** The pre-widening run *lost* one
  retention topic — questions about who created famous programming languages fell from
  0.44 to 0.06 on 16 items — while the aggregate rose 13.1pp. The cause is ordinary
  interference: the corpus taught the creators of 60 obscure languages. Widening did not
  repair this. It raised the aggregate to 81.3%, and every one of the 20 remaining misses
  is a famous-contrast item the corpus deliberately holds out: the creators of Python, C
  and Java, the capitals of Ireland and Morocco, the symbols Fe, I and Au. Teaching a fact
  in more shapes does not stop it competing with the fact the model already had. If your
  memories crowd a topic the model already knows, expect the same, and check the per-probe
  detail rather than the average.
- **The headline row has no control of its own.** The 2.8% format control was run on the
  recipe *without* the widening step. The widened recipe's gains land exactly on the five
  topics whose missing direction was named in advance and nowhere else, which is the
  reason to think they are knowledge — but that is an argument, not a measurement.
- **One setting is a cliff.** `anchor_prose_frac` must stay at 1.0. Mixing question-shaped
  text into the retention anchor pool at 50% collapsed recall to 10.8%; even 20% left it
  at 8.0%. The reasoning is in [`docs/WHY_IT_WORKS.md`](docs/WHY_IT_WORKS.md).
- **Short answers only.** The model is trained to reply with a name, a number or a short
  phrase. Engram is a fact store, not a document store.
- **Synthesized questions are the weakest link, by construction.** The research
  synthesized its extra question shapes from the fact tables its corpus was generated
  from, so they were correct by definition. Engram synthesizes them from free text you
  typed, so it refuses far more than it accepts: it will not invert an answer that
  identifies two memories, will not train a drafted answer that does not appear in your
  statement, and will not read a passive sentence as a definition. Expect it to leave
  facts on the table rather than guess — and check `stats["widen"]` and the `widen`-tagged
  probes to see what it did.
- **Editing means re-baking.** There is no unlearning step. Deleting a memory removes it
  from the next bake; it does not remove it from the adapter you already have.
- **One bake at a time.** Baking loads a model onto the GPU, and the API serialises it.

## Documentation

| | |
|---|---|
| [`docs/HOW_IT_WORKS.md`](docs/HOW_IT_WORKS.md) | the mechanism, end to end, with the code |
| [`docs/WHY_IT_WORKS.md`](docs/WHY_IT_WORKS.md) | the research, the wrong turn, and the evidence |
| [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) | repo map, HTTP surface, schema, tests |
| [`CONTRIBUTING.md`](CONTRIBUTING.md) | dev setup and the standard for recipe changes |

## Licence

MIT. See [`LICENSE`](LICENSE).
