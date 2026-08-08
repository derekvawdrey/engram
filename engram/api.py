"""The HTTP surface, and the process-wide model that sits behind it.

Two things here are load-bearing beyond the routing.

The first is the model cache. Loading a 1.2B model takes something like twenty seconds,
which is unusable per request, so the loaded model lives in a module-level holder keyed
by the bake it came from. Keying it that way means activating a different bake needs no
invalidation message: the next request asks for a different key and gets a fresh load.

The second is that `/api/ask` passes the stored memory texts into `engine.answer`, which
means the closed-book guard runs on every question a user asks through the UI, not only
in the benchmark. If a memory's own words ever appear in a prompt, that request fails
loudly with a 500 instead of returning an answer that was really retrieval. That is the
entire claim of the project, so it is checked on the live path.

Nothing at module scope imports torch. `import engram.api` stays fast, and the API
starts and serves the memory list on a machine where the model runtime is broken.
"""

from __future__ import annotations

import gc
import json
import re
import sys
import threading
import time
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from . import config, jobs, store
from .config import TrainConfig

WEB_DIR = Path(__file__).resolve().parent.parent / "web"

app = FastAPI(title="Engram", version="0.1.0")

app.add_middleware(
    CORSMiddleware,
    allow_origin_regex=r"https?://(localhost|127\.0\.0\.1)(:\d+)?",
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# --- request bodies ---------------------------------------------------------

class QAPair(BaseModel):
    question: str
    answer: str
    variants: list[str] | None = None


class MemoryIn(BaseModel):
    text: str = Field(min_length=1)
    qa: list[QAPair] = Field(default_factory=list)
    tags: list[str] = Field(default_factory=list)


class MemoryPatch(BaseModel):
    text: str | None = Field(default=None, min_length=1)
    qa: list[QAPair] | None = None
    tags: list[str] | None = None


class BakeIn(BaseModel):
    config: dict | None = None


class AskIn(BaseModel):
    question: str = Field(min_length=1)


def _qa_json(pairs: list[QAPair] | None) -> list[dict] | None:
    """Drop `variants` when it was not supplied, so stored rows stay readable."""
    if pairs is None:
        return None
    return [p.model_dump(exclude_none=True) for p in pairs]


# --- errors -----------------------------------------------------------------
# The contract says every error is `{"error": message}`. FastAPI's defaults are
# `{"detail": ...}` for HTTP errors and a validation array for 422, so all three are
# reshaped here rather than at each call site.

@app.exception_handler(HTTPException)
async def _http_error(request: Request, exc: HTTPException):
    return JSONResponse({"error": exc.detail}, status_code=exc.status_code,
                        headers=getattr(exc, "headers", None))


@app.exception_handler(RequestValidationError)
async def _validation_error(request: Request, exc: RequestValidationError):
    first = exc.errors()[0] if exc.errors() else {}
    where = ".".join(str(p) for p in first.get("loc", ())[1:])
    message = first.get("msg", "invalid request")
    return JSONResponse({"error": f"{where}: {message}" if where else message},
                        status_code=422)


@app.exception_handler(Exception)
async def _unhandled_error(request: Request, exc: Exception):
    """Anything that escapes a handler, with its message intact.

    `ClosedBookViolation` arrives here, which is deliberate: it must surface as a 500
    that says exactly which memory reached the prompt, and it must also reach the
    server log, which is what Starlette's re-raise after this response gives us.
    """
    return JSONResponse({"error": str(exc) or exc.__class__.__name__}, status_code=500)


# --- the loaded model -------------------------------------------------------

def _load_model(bake_id: str | None):
    """The active bake merged into the base weights, or the untouched base model."""
    from . import engine

    if bake_id:
        bake = store.get_bake(bake_id)
        if bake and bake.get("adapter_path"):
            return engine.load_with_adapter(bake["adapter_path"])
    return engine.load_base()


class ModelCache:
    """The one loaded model, keyed by the bake it was loaded from.

    The key is what makes activation work without an invalidation protocol: `get()`
    compares the loaded bake against the active one and reloads when they differ, so
    nothing can be left serving a stale adapter because a message was missed. The lock
    is held across the load itself, so two simultaneous questions on a cold cache
    produce one model in memory rather than two.
    """

    def __init__(self):
        self._lock = threading.Lock()
        self.model = None
        self.tok = None
        self.bake_id: str | None = None

    def get(self):
        wanted = store.get_active_bake_id()
        with self._lock:
            if self.model is None or self.bake_id != wanted:
                self._release()
                self.model, self.tok = _load_model(wanted)
                self.bake_id = wanted
            return self.model, self.tok, self.bake_id

    def release(self) -> None:
        with self._lock:
            self._release()

    def _release(self) -> None:
        if self.model is None:
            self.bake_id = None
            return
        self.model = None
        self.tok = None
        self.bake_id = None
        gc.collect()
        # Only reached through a module that is already loaded — if torch is not in
        # sys.modules there was never a model here, and importing it to free nothing
        # would cost seconds on a path that is meant to be instant.
        torch = sys.modules.get("torch")
        if torch is not None and torch.cuda.is_available():
            torch.cuda.empty_cache()


MODELS = ModelCache()


def _answer(model, tok, question: str, memory_texts: list[str]) -> str:
    from . import engine

    return engine.answer(model, tok, [question], memory_texts=memory_texts)[0]


_device_cache: tuple[str, bool] | None = None


def _device_info() -> tuple[str, bool]:
    """(device, cuda). Cached: `/api/health` is polled, and the answer cannot change."""
    global _device_cache

    if _device_cache is None:
        try:
            import torch

            cuda = bool(torch.cuda.is_available())
        except Exception:
            cuda = False
        _device_cache = ("cuda" if cuda else "cpu", cuda)
    return _device_cache


# --- health and config ------------------------------------------------------

@app.get("/api/health")
def health():
    device, cuda = _device_info()
    job = jobs.active_job()
    return {
        "ok": True,
        "model": config.BASE_MODEL,
        "device": device,
        "cuda": cuda,
        "active_bake_id": store.get_active_bake_id(),
        "memory_count": len(store.list_memories()),
        # What the UI needs for "N memories changed since the last bake".
        "dirty": store.dirty_count(),
        "baking": job is not None,
        "job_id": job.id if job else None,
    }


@app.get("/api/config")
def get_config():
    return TrainConfig().to_dict()


# --- memories ---------------------------------------------------------------

@app.get("/api/memories")
def list_memories():
    return store.list_memories()


@app.post("/api/memories", status_code=201)
def create_memory(body: MemoryIn):
    return store.add_memory(body.text, _qa_json(body.qa), body.tags)


@app.get("/api/memories/{memory_id}")
def read_memory(memory_id: str):
    memory = store.get_memory(memory_id)
    if memory is None:
        raise HTTPException(404, f"no memory {memory_id}")
    return memory


@app.patch("/api/memories/{memory_id}")
def patch_memory(memory_id: str, body: MemoryPatch):
    fields = {"text": body.text, "qa": _qa_json(body.qa), "tags": body.tags}
    memory = store.update_memory(
        memory_id, **{k: v for k, v in fields.items() if v is not None}
    )
    if memory is None:
        raise HTTPException(404, f"no memory {memory_id}")
    return memory


@app.delete("/api/memories/{memory_id}")
def remove_memory(memory_id: str):
    if not store.delete_memory(memory_id):
        raise HTTPException(404, f"no memory {memory_id}")
    return {"ok": True}


SUGGEST_SYSTEM = (
    "You turn a statement into questions that can be answered from it. "
    "Write up to three short question and answer pairs. Each answer must be a name, "
    "a number or a short phrase copied from the statement. "
    "Reply with one pair per line in the form Q: ... | A: ... and nothing else."
)

_QA_LINE = re.compile(r"Q\s*[:.\-]\s*(?P<q>[^|\n]+?)\s*\|\s*A\s*[:.\-]\s*(?P<a>[^\n]+)",
                      re.I)


def _parse_suggestions(raw: str) -> list[dict]:
    """Read Q/A pairs out of whatever the model produced.

    A small instruct model will sometimes answer in JSON, sometimes in the requested
    form, and sometimes in prose. Both structured shapes are accepted and anything else
    yields nothing — these are a drafting convenience, and a malformed suggestion shown
    as a real one is worse than no suggestion.
    """
    out: list[dict] = []
    start, end = raw.find("["), raw.rfind("]")
    if 0 <= start < end:
        try:
            for item in json.loads(raw[start:end + 1]):
                q = str(item.get("question", "")).strip()
                a = str(item.get("answer", "")).strip()
                if q and a:
                    out.append({"question": q, "answer": a})
        except (ValueError, AttributeError, TypeError):
            out = []
    if not out:
        for match in _QA_LINE.finditer(raw):
            q, a = match.group("q").strip(), match.group("a").strip()
            if q and a:
                out.append({"question": q if q.endswith("?") else q + "?",
                            "answer": a})
    return out[:3]


def _suggest_qa(model, tok, text: str) -> list[dict]:
    """Draft questions for a memory, using the memory text on purpose.

    This is the one generation path that puts a memory into a prompt, and it is safe
    because it is not a recall claim — nothing is measured here and nothing is saved.
    `engine.answer` is not used precisely because it would (correctly) refuse this.
    """
    prompt = tok.apply_chat_template(
        [{"role": "system", "content": SUGGEST_SYSTEM},
         {"role": "user", "content": f"Statement: {text.strip()}"}],
        tokenize=False, add_generation_prompt=True,
    )
    enc = tok(prompt, return_tensors="pt", add_special_tokens=False).to(model.device)
    out = model.generate(**enc, max_new_tokens=192, do_sample=False,
                         pad_token_id=tok.pad_token_id)
    raw = tok.decode(out[0][enc["input_ids"].shape[1]:], skip_special_tokens=True)
    try:
        return _parse_suggestions(raw)
    except Exception:
        return []


@app.post("/api/memories/{memory_id}/suggest")
def suggest_qa(memory_id: str):
    memory = store.get_memory(memory_id)
    if memory is None:
        raise HTTPException(404, f"no memory {memory_id}")
    model, tok, _ = MODELS.get()
    return {"qa": _suggest_qa(model, tok, memory["text"])}


# --- bakes ------------------------------------------------------------------

@app.post("/api/bake", status_code=202)
def start_bake(body: BakeIn | None = None):
    try:
        job_id = jobs.submit_bake((body.config if body else None) or None)
    except jobs.BakeInProgress as exc:
        raise HTTPException(409, str(exc))
    # The bake is about to ask for the GPU; holding a second copy of the model here
    # while it does is the easiest way to run a small card out of memory.
    MODELS.release()
    return {"job_id": job_id}


@app.get("/api/jobs/{job_id}")
def read_job(job_id: str):
    job = jobs.job_dict(job_id)
    if job is None:
        raise HTTPException(404, f"no job {job_id}")
    return job


@app.get("/api/jobs/{job_id}/events")
def job_events(job_id: str):
    if jobs.get_job(job_id) is None:
        raise HTTPException(404, f"no job {job_id}")

    def stream():
        for event in jobs.iter_events(job_id):
            yield f"data: {json.dumps(event)}\n\n"

    return StreamingResponse(
        stream(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache",
                 "Connection": "keep-alive",
                 # nginx buffers proxied responses by default, which turns a live
                 # progress stream into one burst at the end.
                 "X-Accel-Buffering": "no"},
    )


def _bake_summary(bake: dict) -> dict:
    return {**(bake.get("summary") or {"bake_id": bake["bake_id"]}),
            "created_at": bake["created_at"],
            "active": bake["active"]}


@app.get("/api/bakes")
def list_bakes():
    return [_bake_summary(b) for b in store.list_bakes()]


@app.get("/api/bakes/{bake_id}")
def read_bake(bake_id: str):
    bake = store.get_bake(bake_id)
    if bake is None:
        raise HTTPException(404, f"no bake {bake_id}")
    return {
        "summary": _bake_summary(bake),
        "config": bake["config"],
        "stats": bake["stats"],
        "before": bake["before"],
        "after": bake["after"],
    }


@app.post("/api/bakes/{bake_id}/activate")
def activate_bake(bake_id: str):
    try:
        store.set_active_bake(bake_id)
    except KeyError:
        raise HTTPException(404, f"no bake {bake_id}")
    MODELS.release()
    return {"ok": True}


# --- recall -----------------------------------------------------------------

@app.post("/api/ask")
def ask(body: AskIn):
    memory_texts = [m["text"] for m in store.list_memories()]
    model, tok, bake_id = MODELS.get()
    started = time.perf_counter()
    text = _answer(model, tok, body.question, memory_texts)
    return {
        "answer": text,
        "bake_id": bake_id,
        "closed_book": True,
        "ms": round((time.perf_counter() - started) * 1000, 1),
    }


# --- the frontend -----------------------------------------------------------
# Mounted last: a mount at "/" matches everything, so it has to be registered after
# every /api route or it shadows them.

if WEB_DIR.is_dir():
    app.mount("/", StaticFiles(directory=str(WEB_DIR), html=True), name="web")
