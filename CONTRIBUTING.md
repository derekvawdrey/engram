# Contributing

Thanks for looking. Bug reports, UI work, docs and packaging fixes are all welcome and
work the normal way. Changes to the **training recipe** have an extra requirement, and it
is the subject of most of this document.

By participating you agree to the [Code of Conduct](CODE_OF_CONDUCT.md). Contributions
are accepted under the MIT licence, the same as the rest of the project.

## Development setup

```bash
git clone https://github.com/derekvawdrey/engram
cd engram
python3 -m venv --system-site-packages .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

**The `--system-site-packages` flag matters.** Most machines that can bake already have a
working system torch built against the local CUDA runtime. Without the flag, the venv is
sealed off from it and `pip install -e .` downloads a second multi-gigabyte torch that
may not match your driver. If you do not have a system torch, the flag is harmless.

Useful environment variables:

| | |
|---|---|
| `ENGRAM_MODEL` | base model id (default `LiquidAI/LFM2.5-1.2B-Instruct`) |
| `ENGRAM_DATA` | data directory (default `~/.engram`) — point it somewhere disposable while developing |

## Running tests

```bash
pytest
```

Most of the suite runs without a GPU and without downloading a model, and it should stay
that way: `engram/paraphrase.py` and `engram/widen.py` are pure Python, and
`engram/store.py` must be importable without torch. Anything that calls `bake()` or `load_base()` needs the base model and a
GPU to be tolerable; keep it out of the default path.

Four tests are worth more than their size suggests, so please do not weaken them:

- the `is_valid_paraphrase` rejection cases, because a paraphrase that drifts to a
  different question still carries the original answer as its label — a bad rewrite does
  not produce a useless training example, it produces a wrong one;
- the `anchors.disjointness_report()` assertion, because if evaluation text leaks into the
  training anchor pool then the retention number becomes a training metric and starts
  flattering every bake;
- `test_an_ambiguous_answer_is_never_inverted`, because a synthesized inverse built on an
  answer that identifies two memories is a confident falsehood that trains cleanly and
  that nothing downstream detects;
- `test_a_widened_question_that_is_a_probe_is_dropped_not_trained`, because a synthesized
  phrasing that is also the probe turns the recall number back into a memorisation score,
  which is the one thing every broken method also achieves.

## The standard for training-recipe changes

> **Any change to `TrainConfig` defaults or to `engram/trainer.py` must come with
> before/after recall, retention and perplexity numbers from an actual bake.**

This is not bureaucracy. The entire point of the project is that you cannot evaluate a
memory system on recall alone:

- The naive fine-tune this project started from beat everything that followed on recall
  *and* on general-knowledge retention, and was still a failure — held-out perplexity
  regressed 86%, and that number is the only thing that caught it.
- The opposite mistake is equally available. Adding question-shaped text to the retention
  anchor pool produced a **training loss of 0.02** with 10.8% recall: the model had
  memorised every fact and would not say one of them. The loss curve looked excellent
  throughout.

So a change that reports one number is not evaluable, however good that number is. Report
all three, before and after, from the same memory set.

The same requirement applies to `engram/examples.py`, `engram/anchors.py`,
`engram/widen.py` and `engram/paraphrase.py`. Those files decide what the optimizer sees, and *data selection is
the thing this project found was causing the damage.*

`engram/address.py` is a second mechanism rather than a change to the recipe, but it
carries the same standard: a change to the addressed engine's defaults or its gate
comes with recall, retention, perplexity and the gate's own `leak_replay` /
`leak_retain` numbers — a gate that answers an untaught question with a stored value
has corrupted the model, and that is exactly the failure the retention gate exists to
catch. The engine's own bake on a six-memory store is in
[`docs/ADDRESSED_ENGINE.md`](docs/ADDRESSED_ENGINE.md).

### What to include in the pull request

A bake already computes everything you need — `BakeResult.summary()` carries `recall`,
`recall_before`, `retention`, `retention_before`, `perplexity` and `perplexity_before`.
Paste it, plus enough context to interpret it:

```
Change:      anchor_every 2 -> 4
Hypothesis:  the KL term is over-applied; halving it should raise recall
Prediction:  recall up a few points, retention and perplexity within noise
Falsifier:   if perplexity rises above the base model's, this is not a win

Bake:        <n> memories, <n> examples, <n> probes, base model <id>, <gpu>

               before    after
recall           0.00     0.94
retention        0.83     0.83
perplexity      22.91    21.40

Per-probe detail: <anything that moved, especially anything that broke>
```

Three things this format is asking for on purpose:

**State the prediction before you run it.** A change that cannot say in advance what it
expects is not ready to be evaluated, because every result will look like a confirmation
of something.

**State the falsifier.** The clearest result in the research log is a run whose
pre-registered falsifier fired exactly as written, which is why nobody had to argue about
what it meant afterwards.

**Read the detail, not the aggregate.** In the headline research run, one retention topic
fell from 0.44 to 0.06 while the aggregate rose 13.1pp. `before["retention_detail"]` and
`after["retention_detail"]` are per-probe. Look at them.

### Settings that are documented as load-bearing

`paraphrases_per_fact`, `widen`, `anchor_weight`, `anchor_every`, `anchor_batch_size` and above all
`anchor_prose_frac` are marked LOAD-BEARING in `engram/config.py`. They are not off
limits — they are the settings where a plausible-looking change has already been measured
to cost most of the result:

| | measured |
|---|---|
| 1 phrasing, 9 epochs vs 5 phrasings, 2 epochs | recall 54.5% vs 93.4% at equal optimizer steps |
| `anchor_prose_frac` 1.0 → 0.5 | recall 91.2% → 10.8% |
| `anchor_prose_frac` 1.0 → 0.2 | recall 91.2% → 8.0% |
| `widen` True → False | recall 99.2% → 91.2%, factual recall 100.0% → 81.3% |
| widened examples left out of the `replay_ratio` count | retention 83.3% → 75.0% on an 8-memory store |

`anchor_prose_frac` in particular is a cliff, not a dial. If you want to move it, the
question-shaped anchors are still present in `_anchor_pool()` precisely so that anyone can
sweep it and reproduce the cliff themselves.

`config.SYSTEM` is a special case: it must be byte-identical at bake time and recall time,
because the model is trained to answer questions that begin exactly that way. Changing it
invalidates every existing adapter, so it needs a version story, not just a bake.

## Everything else

Ordinary changes — the web UI, the CLI, the store, the API, docs, packaging — need tests
and a description of what broke, in the usual way. No bake numbers required.

## File ownership

`CONTRACT.md` fixes the HTTP surface and the data shapes, and assigns ownership:

| area | files |
|---|---|
| Research core | `engram/{config,anchors,paraphrase,widen,examples,engine,trainer,address}.py` |
| Backend | `engram/{store,jobs,api,cli}.py`, `tests/test_store.py`, `tests/test_api.py` |
| Frontend | `web/**` |
| Docs | `README.md`, `docs/**`, `CONTRIBUTING.md` |

Cross-cutting changes are fine; changing the HTTP surface or a stored shape means updating
`CONTRACT.md` in the same pull request, because both the UI and the store are written
against it.

## Code style

- **Comments explain why, not what.** The core modules are written this way deliberately:
  their docstrings carry the reasoning and the measured numbers that justify a decision,
  so that someone changing the code can see what the change costs. `# increment the
  counter` is noise; `# the answer leaking into the question is invisible in the training
  loss and total at recall time` is the reason the line exists.
- **Cite the measurement.** If a constant has a value because something was measured, say
  what was measured. Every load-bearing default in `config.py` carries its number.
- **Keep the core importable.** `store.py` without torch; `paraphrase.py` without a model.
  Import heavy dependencies inside the functions that need them, as `trainer.py` and
  `engine.py` do.
- **Fail loudly on correctness.** `ClosedBookViolation` is never caught internally, and
  `build_examples` reports `questions_without_a_held_out_probe` rather than quietly
  probing with a sentence it trained on. Prefer a visible failure to a plausible number.
- Standard library formatting conventions, 4-space indent, roughly 90 columns. There is no
  enforced formatter; match the file you are in.

## Reporting bugs

Include the base model, GPU (or CPU), the `TrainConfig` used, and — if a bake is involved
— the `engram.json` from the adapter directory. It records the configuration, the build
statistics and the probes, which is usually enough to reproduce the run.

For anything that looks like a recall or retention regression, include the per-probe
detail from `GET /api/bakes/{id}`. An aggregate is rarely enough to identify what moved.
