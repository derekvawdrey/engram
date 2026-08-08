"""Running a bake without blocking the request that asked for it.

A bake puts a 1.2B model on the GPU for anything from thirty seconds to a few minutes,
so it cannot happen inside an HTTP handler and there cannot be two of them. Both facts
are enforced here: `submit_bake` refuses while one is in flight, and the work happens
on a single background thread.

The other job of this module is the progress stream. `trainer.bake` reports through a
callback, and the browser may connect to that stream at any point — before the bake
starts, halfway through, or after a reload that dropped the old connection. So every
event is kept in a per-job buffer *and* fanned out to live subscribers, and a
subscriber is handed the buffer and added to the fan-out under the same lock. Doing
those two things separately is how a client silently loses the events that arrived
in between.
"""

from __future__ import annotations

import queue
import secrets
import sys
import threading
import time
import traceback
from collections import deque
from datetime import datetime, timezone

from . import store
from .config import TrainConfig

TERMINAL = ("done", "error")

# Long enough to replay a full bake's progress to a late-joining browser. If a run
# somehow exceeds it the oldest events are dropped, never the terminal one.
EVENT_BUFFER = 5000


class BakeInProgress(RuntimeError):
    """Raised by `submit_bake` while another bake holds the GPU."""


def _now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] + "Z"


class Job:
    """One unit of background work and its event stream."""

    def __init__(self, job_id: str, kind: str = "bake"):
        self.id = job_id
        self.kind = kind
        self.status = "queued"
        self.created_at = _now()
        self.result: dict | None = None
        self.error: str | None = None
        self.last_event: dict | None = None
        self._events: deque[dict] = deque(maxlen=EVENT_BUFFER)
        self._subscribers: list[queue.Queue] = []
        self._lock = threading.Lock()
        self._persisted_at = 0.0

    # -- events --
    def emit(self, event: dict) -> None:
        with self._lock:
            self._events.append(event)
            self.last_event = event
            subscribers = list(self._subscribers)
        for q in subscribers:
            q.put(event)

    def subscribe(self) -> tuple[list[dict], queue.Queue]:
        """Everything so far, plus a queue for everything after it, atomically."""
        with self._lock:
            backlog = list(self._events)
            q: queue.Queue = queue.Queue()
            self._subscribers.append(q)
        return backlog, q

    def unsubscribe(self, q: queue.Queue) -> None:
        with self._lock:
            if q in self._subscribers:
                self._subscribers.remove(q)

    def _close_streams(self) -> None:
        with self._lock:
            subscribers = list(self._subscribers)
        for q in subscribers:
            q.put(None)

    # -- state --
    def start(self) -> None:
        self.status = "running"
        self._persist()

    def finish(self, status: str, result: dict | None = None,
               error: str | None = None, elapsed: float | None = None) -> None:
        self.status = status
        self.result = result
        self.error = error
        event = {"stage": "done" if status == "done" else "error",
                 "elapsed": elapsed if elapsed is not None else 0.0}
        if result:
            event.update(result)
        if error:
            event["error"] = error
        self.emit(event)
        self._persist(force=True)
        self._close_streams()

    def _persist(self, force: bool = False) -> None:
        """Mirror the job into SQLite, throttled.

        Progress arrives every few optimizer steps and none of it is worth a disk
        write; what matters is that a server restarted after a bake can still say what
        the bake scored.
        """
        now = time.time()
        if not force and now - self._persisted_at < 5.0:
            return
        self._persisted_at = now
        try:
            store.save_job(self.to_dict())
        except Exception:                      # persistence is a convenience, not the job
            traceback.print_exc(file=sys.stderr)

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "kind": self.kind,
            "status": self.status,
            "created_at": self.created_at,
            "result": self.result,
            "error": self.error,
            "last_event": self.last_event,
        }


_lock = threading.Lock()
_jobs: dict[str, Job] = {}
_current: str | None = None


def _run_bake(memories, cfg: TrainConfig, on_progress):
    """The single seam where this module touches the GPU.

    Kept as a function so `trainer` — and through it torch — is imported only when a
    bake actually runs, and so tests can replace the whole training step without
    faking a model.
    """
    from .trainer import bake

    return bake(memories, cfg, on_progress=on_progress)


def execute_bake(config: dict | None = None, on_progress=None) -> dict:
    """Bake every stored memory and make the result the active model.

    Synchronous: the CLI calls this directly, and the background worker calls it too,
    so the bookkeeping after a successful run exists in exactly one place. The order
    matters — the bake row has to exist before it can be made active, and memories are
    only marked as taught once both are true.
    """
    memories = store.to_memories()
    if not memories:
        raise ValueError("nothing to bake — add a memory first")

    cfg = TrainConfig.from_dict(config or {})
    result = _run_bake(memories, cfg, on_progress)

    store.record_bake(result)
    store.set_active_bake(result.bake_id)
    store.mark_memories_baked([m.id for m in memories], result.bake_id)
    return result.summary()


def submit_bake(config: dict | None = None) -> str:
    global _current

    with _lock:
        current = _jobs.get(_current or "")
        if current is not None and current.status in ("queued", "running"):
            raise BakeInProgress(f"bake {current.id} is already running")
        job = Job(_new_job_id())
        _jobs[job.id] = job
        _current = job.id

    job._persist(force=True)
    # Daemon: a bake is worth losing on shutdown, but hanging the server's exit while
    # one finishes is not — the adapter is only written at the very end anyway.
    threading.Thread(target=_worker, args=(job, config),
                     name=f"bake-{job.id}", daemon=True).start()
    return job.id


def _worker(job: Job, config: dict | None) -> None:
    started = time.time()
    job.start()

    def on_progress(event: dict) -> None:
        # The trainer's own `done` is held back and re-emitted below. A client that
        # sees `done` immediately refetches /api/bakes, and at this point the bake is
        # not in the database yet — so forwarding it here produces a UI that shows an
        # empty result for its own successful run.
        if event.get("stage") == "done":
            return
        job.emit(event)
        job._persist()

    try:
        summary = execute_bake(config, on_progress=on_progress)
    except BaseException as exc:              # noqa: BLE001 - a dead thread must say why
        traceback.print_exc(file=sys.stderr)
        job.finish("error", error=str(exc) or exc.__class__.__name__,
                   elapsed=round(time.time() - started, 1))
        return
    job.finish("done", result=summary, elapsed=round(time.time() - started, 1))


def _new_job_id() -> str:
    for _ in range(64):
        candidate = "j_" + secrets.token_hex(2)
        if candidate not in _jobs:
            return candidate
    raise RuntimeError("could not allocate a free job id")


def get_job(job_id: str) -> Job | None:
    with _lock:
        return _jobs.get(job_id)


def job_dict(job_id: str) -> dict | None:
    """The job as the API returns it, falling back to the database after a restart."""
    job = get_job(job_id)
    return job.to_dict() if job else store.load_job(job_id)


def active_job() -> Job | None:
    """The bake currently holding the GPU, if any."""
    with _lock:
        job = _jobs.get(_current or "")
    return job if job is not None and job.status in ("queued", "running") else None


def is_baking() -> bool:
    return active_job() is not None


def iter_events(job_id: str):
    """Replay this job's events, then follow it live until it ends.

    Ends after the terminal event, so the caller's connection closes on its own rather
    than waiting on a job that has already finished.
    """
    job = get_job(job_id)
    if job is None:
        raise KeyError(job_id)

    backlog, q = job.subscribe()
    try:
        for event in backlog:
            yield event
            if event.get("stage") in TERMINAL:
                return
        while True:
            try:
                event = q.get(timeout=1.0)
            except queue.Empty:
                # Belt and braces: if a terminal event were ever missed, the status
                # still ends the stream instead of holding the connection forever.
                if job.status in TERMINAL:
                    return
                continue
            if event is None:
                return
            yield event
            if event.get("stage") in TERMINAL:
                return
    finally:
        job.unsubscribe(q)


def reset_for_tests() -> None:
    global _current

    with _lock:
        _jobs.clear()
        _current = None
