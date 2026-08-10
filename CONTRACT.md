# Internal build contract

Working document for parallel development. The HTTP surface and data shapes below are
fixed; the core package (`config`, `anchors`, `paraphrase`, `widen`, `examples`,
`engine`, `trainer`) is already written and must not be edited by backend or frontend
work.

## File ownership

| Area | Files | Owner |
|---|---|---|
| Research core | `engram/{config,anchors,paraphrase,widen,examples,engine,trainer}.py` | fixed, do not edit |
| Backend | `engram/{store,jobs,api,cli}.py`, `tests/test_store.py`, `tests/test_api.py` | backend |
| Frontend | `web/**` | frontend |
| Docs | `README.md`, `docs/**`, `CONTRIBUTING.md` | docs |

## Core API already available

```python
from engram.config  import TrainConfig, SYSTEM, BASE_MODEL, DB_PATH, ADAPTER_DIR, ensure_dirs
from engram.examples import Memory, build_examples          # (tok, memories, cfg) -> (examples, probes, stats)
from engram.widen    import widen, suggest_qa               # direction-complete QA; api re-exports suggest_qa
from engram.trainer  import bake, BakeResult                # bake(memories, cfg, on_progress=cb) -> BakeResult
from engram.engine   import load_base, load_with_adapter, answer, measure, is_correct, ClosedBookViolation

Memory(id: str, text: str, qa: list[dict], tags: list[str])   # qa item: {question, answer, variants?}
BakeResult(bake_id, adapter_path, config, stats, before, after, seconds).summary() -> dict

# `trainer.bake` dispatches on `TrainConfig.engine`:
#   engine == "lora"      -> the adapter recipe below (unchanged)
#   engine == "addressed" -> engram.address.bake, a memory.pt artefact; same BakeResult.
# `engine.load_bake(bake)` returns the recall-time model for either shape, so
# `load_with_adapter` and `address.load` stay behind one seam.
```

`bake(..., on_progress=cb)` calls `cb(event: dict)` many times. Every event has
`stage` and `elapsed`. Stages in order: `loading`, `building`, `built`,
`measuring_before`, `measured_before`, `training` (repeatedly, with `step`,
`total_steps`, `epoch`, `epochs`, `lm_loss`, `kl`), `saved`, `measuring_after`,
`measured_after`, `done` (carries `BakeResult.summary()`).

For an addressed bake (`config.engine == "addressed"`) the `training` stage is replaced
by: `built_addresses`, `measuring_addresses`, `calibrating_gate`, `calibrated`,
`measuring_values`, `saved`, `measuring_before`, `measured_before`, `measuring_after`,
`measured_after`, `done`; `declined_cells` is emitted when facts were refused rather
than stored. A bake row's `config` carries `engine` (and `address` fields); its
`stats` carries `n_cells`, `declined_cells` and `n_probes_declined`, plus the `address`
gate report.

Baking loads a 1.2B model onto the GPU. **Only one bake may run at a time** — the job
runner must serialize, and `POST /api/bake` while one is running returns `409`.

## HTTP surface

All JSON. Errors are `{"error": "message"}` with a 4xx/5xx status.

| Method | Path | Body | Returns |
|---|---|---|---|
| GET | `/api/health` | — | `{ok, model, device, cuda, active_bake_id, memory_count, baking}` |
| GET | `/api/config` | — | default `TrainConfig` as JSON |
| GET | `/api/memories` | — | `[Memory]` newest first |
| POST | `/api/memories` | `{text, qa?, tags?}` | `Memory` (201) |
| GET | `/api/memories/{id}` | — | `Memory` |
| PATCH | `/api/memories/{id}` | any subset of `{text, qa, tags}` | `Memory` |
| DELETE | `/api/memories/{id}` | — | `{ok: true}` |
| POST | `/api/memories/{id}/suggest` | — | `{qa: [{question, answer}]}` — model-drafted Q&A from the memory text, **not saved**; the UI shows them for the user to accept or edit |
| POST | `/api/bake` | `{config?}` | `{job_id}` (202) or 409 if one is running |
| GET | `/api/jobs/{id}` | — | `Job` |
| GET | `/api/jobs/{id}/events` | — | `text/event-stream`, one `data: {event json}` per progress event, terminating with a `done` or `error` event |
| GET | `/api/bakes` | — | `[BakeSummary]` newest first, each with `active: bool` |
| GET | `/api/bakes/{id}` | — | `{summary, config, stats, before, after}` including `recall_detail` and `retention_detail` |
| POST | `/api/bakes/{id}/activate` | — | `{ok: true}` — makes this the adapter `/api/ask` uses |
| POST | `/api/ask` | `{question}` | `{answer, bake_id, closed_book: true, ms}` |

### Shapes

```jsonc
// Memory
{ "id": "m_ab12cd", "text": "The staging database runs on port 6543.",
  "qa": [{"question": "Which port does the staging database run on?", "answer": "6543"}],
  "tags": ["infra"], "created_at": "2026-08-08T09:00:00Z", "updated_at": "...",
  "baked_in": true, "bake_id": "20260808-090500" }

// Job
{ "id": "j_7f3a", "kind": "bake", "status": "running",   // queued|running|done|error
  "created_at": "...", "result": null, "error": null, "last_event": { ... } }

// BakeSummary  (BakeResult.summary() plus two fields)
{ "bake_id": "20260808-090500", "memories": 12, "examples": 74,
  "recall": 0.91, "recall_before": 0.0, "retention": 0.83, "retention_before": 0.83,
  "perplexity": 21.4, "perplexity_before": 22.9, "seconds": 96.2,
  // recall split by where the probe came from; "widen" probes ask a direction the
  // user did not write. Absent sources simply do not appear.
  "recall_by_source": { "user": { "n": 12, "recall": 1.0 },
                        "widen": { "n": 9, "recall": 0.78 } },
  "active": true, "created_at": "..." }

// probe, as carried in stats and in before/after recall_detail
{ "memory_id": "m_ab12", "question": "...", "answer": "6543",
  "trained_question": "...", "source": "user",   // "user" | "widen"
  "family": "" }                                  // "" | "prose" | "inverse" | "bridge"

// stats.widen
{ "facts": 6, "by_family": { "prose": 2, "inverse": 3, "bridge": 1 },
  "probes": 6, "memories": 4, "dropped_probe_collisions": 0 }
```

## Behaviour the UI depends on

- `/api/ask` must answer from the **active** bake if there is one, otherwise from the
  untouched base model, and must say which in `bake_id` (`null` when unbaked). Keep
  the loaded model cached in-process; reloading per request is unusable.
- Activating a bake, or baking, invalidates that cache.
- `POST /api/memories` and `PATCH` mark the store dirty. `/api/health` should expose
  enough for the UI to show "N memories changed since the last bake".
- `ClosedBookViolation` from the core must surface as a 500 with its message intact.
  It means a stored memory reached the prompt, and it must never be swallowed.

## Storage

SQLite at `engram.config.DB_PATH` (`~/.engram/engram.db`), created on first use.
Adapters under `engram.config.ADAPTER_DIR`. Tables: `memories`, `bakes`, `jobs`,
`settings` (for `active_bake_id`). Store must be safe to import without torch.
