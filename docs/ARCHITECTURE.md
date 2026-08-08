# Architecture

Where everything lives, what owns what, and the contracts between the parts.

## Repo map

```
engram/
  config.py       TrainConfig, SYSTEM prompt, paths          research core
  anchors.py      training anchors + evaluation sets         research core
  paraphrase.py   phrasing expansion + validator             research core
  examples.py     Memory -> tokenised examples + probes      research core
  trainer.py      LoRA loop, KL anchor, merge, BakeResult    research core
  engine.py       load, generate closed-book, grade, measure research core
  store.py        SQLite persistence                         backend
  jobs.py         job runner, progress fan-out               backend
  api.py          FastAPI app                                backend
  cli.py          `engram` entry point                       backend
web/              the UI served by `engram serve`            frontend
tests/            pytest suite
scripts/          developer utilities
docs/             this directory
CONTRACT.md       the internal build contract (HTTP + data shapes)
```

`CONTRACT.md` is authoritative for the HTTP surface, the data shapes and file ownership.
This document summarises it and explains the reasoning; where the two disagree, the
contract wins.

## Ownership

| area | files | rule |
|---|---|---|
| Research core | `engram/{config,anchors,paraphrase,examples,engine,trainer}.py` | do not edit as part of feature work; see [`../CONTRIBUTING.md`](../CONTRIBUTING.md) |
| Backend | `engram/{store,jobs,api,cli}.py`, `tests/test_store.py`, `tests/test_api.py` | backend |
| Frontend | `web/**` | frontend |
| Docs | `README.md`, `docs/**`, `CONTRIBUTING.md` | docs |

The core is fenced off because it is the part that carries the measured result. Changing
it is allowed, but it is a research change rather than a code change, and it comes with
the evidence requirement described in `CONTRIBUTING.md`.

## Module responsibilities

### Research core

**`config.py`** — `TrainConfig` (the hyperparameters, with the load-bearing ones marked),
`SYSTEM` (the system line, which must be byte-identical at bake and recall time),
`BASE_MODEL`, and the data paths. Environment overrides: `ENGRAM_MODEL` for the base
model, `ENGRAM_DATA` for the data directory (default `~/.engram`).

**`anchors.py`** — two disjoint sets that are easy to confuse. `NEUTRAL_PROSE` (48
passages) is *trained on*, as the target distribution of the KL retention term.
`RETENTION_PROBES` (24 questions) and `HELDOUT_PROSE` (8 passages) are *never* trained on
and form the evaluation. `disjointness_report()` computes the separation rather than
asserting it.

**`paraphrase.py`** — `paraphrases_for()` plus `is_valid_paraphrase()`. Pure Python, no
model required unless a `generate` callable is supplied. Deterministic without it.

**`examples.py`** — `Memory`, `Example`, `build_examples()`, `batches()`, `collate()`.
Needs a tokenizer; imports torch lazily inside `collate` only.

**`trainer.py`** — `bake()` and `BakeResult`. Owns the training loop, the KL anchor
(`kl_to_base`), adapter saving and the merge. Emits progress through an `on_progress`
callback.

**`engine.py`** — `load_base()`, `load_with_adapter()`, `answer()`, `is_correct()`,
`perplexity()`, `measure()`, and `assert_closed_book()` / `ClosedBookViolation`.

### Backend

**`store.py`** — SQLite persistence for memories, bakes, jobs and settings. **Must be
importable without torch**, so the store and its tests run anywhere and a UI process does
not drag a CUDA stack in behind it.

**`jobs.py`** — the job runner. Serialises bakes, keeps the last progress event per job,
and fans events out to SSE subscribers.

**`api.py`** — the FastAPI application. Thin: validation, store calls, job submission, and
the cached model used by `/api/ask`.

**`cli.py`** — the `engram` console script (`pyproject.toml` maps `engram =
engram.cli:main`). Covers `serve`, `add`, `bake`, `ask`.

## HTTP surface

All JSON. Errors are `{"error": "message"}` with a 4xx/5xx status. Summarised from
`CONTRACT.md`.

| Method | Path | Purpose |
|---|---|---|
| GET | `/api/health` | `{ok, model, device, cuda, active_bake_id, memory_count, baking}` |
| GET | `/api/config` | default `TrainConfig` as JSON |
| GET | `/api/memories` | all memories, newest first |
| POST | `/api/memories` | create from `{text, qa?, tags?}`, returns 201 |
| GET | `/api/memories/{id}` | one memory |
| PATCH | `/api/memories/{id}` | update any subset of `{text, qa, tags}` |
| DELETE | `/api/memories/{id}` | remove it |
| POST | `/api/memories/{id}/suggest` | model-drafted Q&A from the memory text, **not saved** — the UI shows them for the user to accept or edit |
| POST | `/api/bake` | start a bake, returns `{job_id}` (202) or **409** if one is running |
| GET | `/api/jobs/{id}` | job status |
| GET | `/api/jobs/{id}/events` | `text/event-stream` of progress events, ending with `done` or `error` |
| GET | `/api/bakes` | bake summaries, newest first, each with `active` |
| GET | `/api/bakes/{id}` | full record: `summary`, `config`, `stats`, `before`, `after`, including `recall_detail` and `retention_detail` |
| POST | `/api/bakes/{id}/activate` | make this the adapter `/api/ask` uses |
| POST | `/api/ask` | `{question}` → `{answer, bake_id, closed_book: true, ms}` |

Two behaviours are load-bearing rather than cosmetic:

- **`/api/ask` must report which weights answered.** It answers from the active bake if
  there is one and from the untouched base model otherwise, and says which in `bake_id`
  (`null` when unbaked). A recall number attributed to the wrong model is worse than no
  number.
- **`ClosedBookViolation` must surface as a 500 with its message intact and must never be
  swallowed.** It means a stored memory reached the prompt, which invalidates the entire
  claim the product makes. Failing loudly is the correct behaviour.

`/api/health` also exposes enough for the UI to say "N memories changed since the last
bake": creating or updating a memory marks the store dirty.

## Storage

SQLite at `config.DB_PATH` (`~/.engram/engram.db`), created on first use. Four tables:

| table | holds | key fields |
|---|---|---|
| `memories` | one row per memory | `id`, `text`, `qa` (JSON), `tags` (JSON), `created_at`, `updated_at`, `baked_in`, `bake_id` |
| `bakes` | one row per completed bake | `bake_id`, `created_at`, `config` (JSON), `stats` (JSON), `before` (JSON), `after` (JSON), `seconds`, plus the summary metrics |
| `jobs` | one row per submitted job | `id`, `kind`, `status` (`queued`/`running`/`done`/`error`), `created_at`, `result`, `error`, `last_event` |
| `settings` | key/value | `active_bake_id` |

The JSON columns exist because the shapes are owned by the core, not by the schema:
`BakeResult.summary()`, `stats`, `before` and `after` are stored whole so a bake record
stays readable if the core adds a field. The exact DDL lives in `engram/store.py`; the
shapes it must round-trip are fixed by `CONTRACT.md`.

## Adapters on disk

```
~/.engram/
  engram.db
  adapters/
    20260808-090500/
      adapter_config.json         written by PEFT
      adapter_model.safetensors   written by PEFT
      engram.json                 written by Engram
```

`engram.json` records the bake id, the base model id, the full `TrainConfig`, the build
statistics, **the probes** and the memory ids that went in. That is what makes a bake
auditable after the fact: you can see which memories it contains, which held-out
phrasings it was scored on, and the exact configuration that produced it.

Bake ids are `time.strftime("%Y%m%d-%H%M%S")`, so directories sort chronologically.

Adapters are not deleted automatically. Each is a full LoRA for the base model, so a long
history costs disk; prune by removing directories and their `bakes` rows.

## Concurrency model

**One bake at a time, process-wide.** A bake loads a 1.2B model onto the GPU, trains, and
then runs generation twice for the before/after measurement. Two concurrent bakes will
not fit and would give each other's runs meaningless numbers. `jobs.py` serialises them
and `POST /api/bake` returns 409 rather than queueing silently.

**The inference model is cached in the API process.** Reloading a 1.2B model per request
is unusable, so the model behind `/api/ask` is held in memory. The cache must be
invalidated when the answering weights change — that is, on bake completion and on
`POST /api/bakes/{id}/activate`.

**Progress is fan-out, not polling.** `bake(on_progress=cb)` calls back many times; the
job runner records the latest event on the job and forwards every event to whatever is
subscribed to `/api/jobs/{id}/events`. Every event carries `stage` and `elapsed`. Stages
in order: `loading`, `building`, `built`, `measuring_before`, `measured_before`,
`training` (repeatedly, with `step`, `total_steps`, `epoch`, `epochs`, `lm_loss`, `kl`),
`saved`, `measuring_after`, `measured_after`, `done` (carrying
`BakeResult.summary()`).

**Bakes are not incremental.** Every bake retrains from scratch over the full memory set.
Training only on new memories drifts the weights further from the base with each round
and nothing measures the accumulation, so a memory store that has been baked twenty times
would have no trustworthy retention number. Rebuilding is cheap enough that the numbers
reported after a bake describe the model you actually have.

## Running tests

```bash
python3 -m venv --system-site-packages .venv
source .venv/bin/activate
pip install -e ".[dev]"
pytest
```

`pyproject.toml` sets `testpaths = ["tests"]`, so a bare `pytest` from the repo root picks
up the suite.

Most of the suite should run on any machine, without a GPU and without downloading a
model:

- `paraphrase.py` is pure Python. The validator's rejection rules are the highest-value
  unit tests in the repo, because a bad paraphrase silently teaches a wrong fact.
- `store.py` must be importable without torch, so store and API tests do not require a
  CUDA stack.
- `anchors.disjointness_report()` is the check that evaluation text has not leaked into
  the training anchor pool. Assert on it — if that separation breaks, the retention
  number becomes a training metric and starts flattering every bake.

Anything that calls `bake()` or `load_base()` needs the base model and, in practice, a
GPU. Keep those out of the default path and behind an explicit opt-in.
