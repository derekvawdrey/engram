"""Everything Engram remembers between processes.

Deliberately the only module in the package that a caller can import without torch
installed. The CLI lists memories, the API serves them, and the frontend build has no
business dragging a CUDA runtime into memory to do it — so nothing here imports
`trainer` or `engine`, and `record_bake` reads its argument by attribute rather than
by type for the same reason.

Concurrency is the other constraint. A bake holds a 1.2B model on the GPU for a minute
or more and writes to this database at the end of it, while the API's threadpool keeps
serving `GET /api/memories` throughout. So the database runs in WAL mode, where a
reader never waits for a writer, and every call opens and closes its own connection:
a connection is a few microseconds to create and cannot then be shared across threads
by accident, which is the failure mode a cached handle invites.
"""

from __future__ import annotations

import json
import secrets
import sqlite3
import threading
from contextlib import contextmanager
from datetime import datetime, timezone

from . import config
from .examples import Memory

SCHEMA = """
CREATE TABLE IF NOT EXISTS memories (
    id          TEXT PRIMARY KEY,
    text        TEXT NOT NULL,
    qa          TEXT NOT NULL DEFAULT '[]',
    tags        TEXT NOT NULL DEFAULT '[]',
    created_at  TEXT NOT NULL,
    updated_at  TEXT NOT NULL,
    bake_id     TEXT
);

CREATE TABLE IF NOT EXISTS bakes (
    bake_id      TEXT PRIMARY KEY,
    created_at   TEXT NOT NULL,
    adapter_path TEXT,
    config       TEXT NOT NULL DEFAULT '{}',
    stats        TEXT NOT NULL DEFAULT '{}',
    "before"     TEXT NOT NULL DEFAULT '{}',
    "after"      TEXT NOT NULL DEFAULT '{}',
    summary      TEXT NOT NULL DEFAULT '{}',
    seconds      REAL NOT NULL DEFAULT 0
);

CREATE TABLE IF NOT EXISTS jobs (
    id          TEXT PRIMARY KEY,
    kind        TEXT NOT NULL,
    status      TEXT NOT NULL,
    created_at  TEXT NOT NULL,
    updated_at  TEXT NOT NULL,
    result      TEXT,
    error       TEXT,
    last_event  TEXT
);

CREATE TABLE IF NOT EXISTS settings (
    key   TEXT PRIMARY KEY,
    value TEXT
);
"""

ACTIVE_BAKE = "active_bake_id"

_init_lock = threading.Lock()
_initialised: set[str] = set()


# --- plumbing ---------------------------------------------------------------

def _now() -> str:
    """UTC to the millisecond.

    Second resolution is not enough: three memories added by one HTTP request land in
    the same second, and the UI orders by this field.
    """
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] + "Z"


def init_db() -> None:
    """Create the schema if it is not there. Safe to call on every connection."""
    path = str(config.DB_PATH)
    with _init_lock:
        if path in _initialised:
            return
        config.ensure_dirs()
        # ensure_dirs only knows about the configured data directory; a test or a
        # deployment that points DB_PATH somewhere else still needs its parent.
        config.DB_PATH.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(path, timeout=30)
        try:
            conn.execute("PRAGMA journal_mode=WAL")
            conn.executescript(SCHEMA)
            conn.commit()
        finally:
            conn.close()
        _initialised.add(path)


@contextmanager
def _db():
    init_db()
    conn = sqlite3.connect(str(config.DB_PATH), timeout=30, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    try:
        yield conn
        conn.commit()
    except BaseException:
        conn.rollback()
        raise
    finally:
        conn.close()


def _json(value, fallback):
    try:
        out = json.loads(value) if value else fallback
    except (TypeError, ValueError):
        return fallback
    return out if isinstance(out, type(fallback)) else fallback


def _new_id(conn, prefix: str, table: str, column: str) -> str:
    """A short random id, retried against the table rather than trusted.

    Six hex characters is 16.7M values, which is ample for a personal store and short
    enough to type — but "ample" is not "impossible", so the collision is checked.
    """
    for _ in range(64):
        candidate = prefix + secrets.token_hex(3)
        row = conn.execute(
            f"SELECT 1 FROM {table} WHERE {column} = ?", (candidate,)
        ).fetchone()
        if row is None:
            return candidate
    raise RuntimeError(f"could not allocate a free {prefix}* id")


# --- memories ---------------------------------------------------------------

def _memory_row(row: sqlite3.Row, active: str | None) -> dict:
    bake_id = row["bake_id"]
    return {
        "id": row["id"],
        "text": row["text"],
        "qa": _json(row["qa"], []),
        "tags": _json(row["tags"], []),
        "created_at": row["created_at"],
        "updated_at": row["updated_at"],
        "bake_id": bake_id,
        # Derived, never stored: a memory is only "in the model" if the bake that
        # taught it is the one currently loaded.
        "baked_in": bool(bake_id) and bake_id == active,
    }


def add_memory(text: str, qa: list[dict] | None = None,
               tags: list[str] | None = None) -> dict:
    now = _now()
    with _db() as conn:
        mid = _new_id(conn, "m_", "memories", "id")
        conn.execute(
            "INSERT INTO memories (id, text, qa, tags, created_at, updated_at, bake_id)"
            " VALUES (?, ?, ?, ?, ?, ?, NULL)",
            (mid, text, json.dumps(qa or []), json.dumps(tags or []), now, now),
        )
        row = conn.execute("SELECT * FROM memories WHERE id = ?", (mid,)).fetchone()
        return _memory_row(row, _active(conn))


def list_memories() -> list[dict]:
    """Newest first. `rowid` breaks ties so ordering is stable within a millisecond."""
    with _db() as conn:
        active = _active(conn)
        rows = conn.execute(
            "SELECT * FROM memories ORDER BY created_at DESC, rowid DESC"
        ).fetchall()
        return [_memory_row(r, active) for r in rows]


def get_memory(memory_id: str) -> dict | None:
    with _db() as conn:
        row = conn.execute(
            "SELECT * FROM memories WHERE id = ?", (memory_id,)
        ).fetchone()
        return _memory_row(row, _active(conn)) if row else None


def update_memory(memory_id: str, **fields) -> dict | None:
    """Patch text, qa or tags. Returns None if the memory does not exist.

    Editing the text or the questions clears `bake_id`, which is what makes the memory
    count as dirty again: the model was taught the *old* wording, and reporting it as
    baked in would tell the user their edit is live when it is not. Tags are not
    trained on, so retagging does not invalidate a bake.
    """
    allowed = {"text", "qa", "tags"}
    unknown = set(fields) - allowed
    if unknown:
        raise ValueError(f"cannot update {sorted(unknown)}")
    sets, values = [], []
    for key in ("text", "qa", "tags"):
        if key not in fields or fields[key] is None:
            continue
        sets.append(f"{key} = ?")
        values.append(fields[key] if key == "text" else json.dumps(fields[key]))
    if not sets:
        return get_memory(memory_id)

    if "text" in fields or "qa" in fields:
        sets.append("bake_id = NULL")
    sets.append("updated_at = ?")
    values.append(_now())
    values.append(memory_id)

    with _db() as conn:
        cur = conn.execute(
            f"UPDATE memories SET {', '.join(sets)} WHERE id = ?", values
        )
        if cur.rowcount == 0:
            return None
        row = conn.execute(
            "SELECT * FROM memories WHERE id = ?", (memory_id,)
        ).fetchone()
        return _memory_row(row, _active(conn))


def delete_memory(memory_id: str) -> bool:
    with _db() as conn:
        cur = conn.execute("DELETE FROM memories WHERE id = ?", (memory_id,))
        return cur.rowcount > 0


def to_memories() -> list[Memory]:
    """The stored rows as the dataclass the trainer takes.

    Oldest first, unlike the API listing: this is what the optimizer walks, and a
    stable order keeps a bake reproducible from its seed.
    """
    with _db() as conn:
        rows = conn.execute(
            "SELECT * FROM memories ORDER BY created_at ASC, rowid ASC"
        ).fetchall()
    return [
        Memory(id=r["id"], text=r["text"],
               qa=_json(r["qa"], []), tags=_json(r["tags"], []))
        for r in rows
    ]


def mark_memories_baked(memory_ids: list[str], bake_id: str) -> int:
    if not memory_ids:
        return 0
    with _db() as conn:
        placeholders = ",".join("?" * len(memory_ids))
        cur = conn.execute(
            f"UPDATE memories SET bake_id = ? WHERE id IN ({placeholders})",
            [bake_id, *memory_ids],
        )
        return cur.rowcount


def dirty_count() -> int:
    """Memories the active model has not been taught, in their current wording."""
    with _db() as conn:
        active = _active(conn)
        if active is None:
            row = conn.execute("SELECT COUNT(*) AS n FROM memories").fetchone()
        else:
            row = conn.execute(
                "SELECT COUNT(*) AS n FROM memories"
                " WHERE bake_id IS NULL OR bake_id <> ?", (active,)
            ).fetchone()
        return int(row["n"])


# --- bakes ------------------------------------------------------------------

def _bake_created_at(bake_id: str) -> str:
    """Bake ids are timestamps (`20260808-090500`); read one back as ISO-8601."""
    try:
        stamp = datetime.strptime(bake_id, "%Y%m%d-%H%M%S")
        return stamp.replace(tzinfo=timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.000Z")
    except ValueError:
        return _now()


def record_bake(result) -> dict:
    """Persist a `trainer.BakeResult`.

    Typed loosely on purpose: importing `trainer` for the annotation would import
    torch, and this module is the one that has to stay free of it. The summary is
    stored rather than recomputed so the leaderboard has exactly the numbers the run
    reported, even if `BakeResult.summary()` gains a field later.
    """
    summary = result.summary() if hasattr(result, "summary") else {}
    row = (
        result.bake_id,
        _bake_created_at(result.bake_id),
        str(getattr(result, "adapter_path", "") or ""),
        json.dumps(getattr(result, "config", {}) or {}),
        json.dumps(getattr(result, "stats", {}) or {}),
        json.dumps(getattr(result, "before", {}) or {}),
        json.dumps(getattr(result, "after", {}) or {}),
        json.dumps(summary),
        float(getattr(result, "seconds", 0.0) or 0.0),
    )
    with _db() as conn:
        conn.execute(
            'INSERT OR REPLACE INTO bakes (bake_id, created_at, adapter_path, config,'
            ' stats, "before", "after", summary, seconds) VALUES (?,?,?,?,?,?,?,?,?)',
            row,
        )
    return get_bake(result.bake_id)


def _bake_row(row: sqlite3.Row, active: str | None) -> dict:
    return {
        "bake_id": row["bake_id"],
        "created_at": row["created_at"],
        "adapter_path": row["adapter_path"],
        "config": _json(row["config"], {}),
        "stats": _json(row["stats"], {}),
        "before": _json(row["before"], {}),
        "after": _json(row["after"], {}),
        "summary": _json(row["summary"], {}),
        "seconds": row["seconds"],
        "active": row["bake_id"] == active,
    }


def list_bakes() -> list[dict]:
    with _db() as conn:
        active = _active(conn)
        rows = conn.execute(
            "SELECT * FROM bakes ORDER BY created_at DESC, rowid DESC"
        ).fetchall()
        return [_bake_row(r, active) for r in rows]


def get_bake(bake_id: str) -> dict | None:
    with _db() as conn:
        row = conn.execute(
            "SELECT * FROM bakes WHERE bake_id = ?", (bake_id,)
        ).fetchone()
        return _bake_row(row, _active(conn)) if row else None


# --- settings ---------------------------------------------------------------

def _active(conn) -> str | None:
    row = conn.execute(
        "SELECT value FROM settings WHERE key = ?", (ACTIVE_BAKE,)
    ).fetchone()
    return row["value"] if row and row["value"] else None


def get_active_bake_id() -> str | None:
    with _db() as conn:
        return _active(conn)


def set_active_bake(bake_id: str | None) -> None:
    """Point recall at a bake. `None` returns the model to its untouched weights.

    Refuses an unknown id: silently activating a bake with no adapter on disk would
    show up much later as a load failure with no obvious cause.
    """
    with _db() as conn:
        if bake_id is not None:
            known = conn.execute(
                "SELECT 1 FROM bakes WHERE bake_id = ?", (bake_id,)
            ).fetchone()
            if known is None:
                raise KeyError(bake_id)
        conn.execute(
            "INSERT INTO settings (key, value) VALUES (?, ?)"
            " ON CONFLICT(key) DO UPDATE SET value = excluded.value",
            (ACTIVE_BAKE, bake_id),
        )


def get_setting(key: str, default: str | None = None) -> str | None:
    with _db() as conn:
        row = conn.execute(
            "SELECT value FROM settings WHERE key = ?", (key,)
        ).fetchone()
        return row["value"] if row else default


def set_setting(key: str, value: str | None) -> None:
    with _db() as conn:
        conn.execute(
            "INSERT INTO settings (key, value) VALUES (?, ?)"
            " ON CONFLICT(key) DO UPDATE SET value = excluded.value",
            (key, value),
        )


# --- jobs -------------------------------------------------------------------
# The runner keeps live jobs in memory; these rows are the record that survives a
# restart, so a user who reloads the page after the server bounced can still see that
# last night's bake finished and what it scored.

def save_job(job: dict) -> None:
    with _db() as conn:
        conn.execute(
            "INSERT INTO jobs (id, kind, status, created_at, updated_at, result,"
            " error, last_event) VALUES (?,?,?,?,?,?,?,?)"
            " ON CONFLICT(id) DO UPDATE SET status=excluded.status,"
            " updated_at=excluded.updated_at, result=excluded.result,"
            " error=excluded.error, last_event=excluded.last_event",
            (
                job["id"], job.get("kind", "bake"), job.get("status", "queued"),
                job.get("created_at") or _now(), _now(),
                json.dumps(job.get("result")) if job.get("result") else None,
                job.get("error"),
                json.dumps(job.get("last_event")) if job.get("last_event") else None,
            ),
        )


def _job_row(row: sqlite3.Row) -> dict:
    return {
        "id": row["id"],
        "kind": row["kind"],
        "status": row["status"],
        "created_at": row["created_at"],
        "result": _json(row["result"], {}) or None,
        "error": row["error"],
        "last_event": _json(row["last_event"], {}) or None,
    }


def load_job(job_id: str) -> dict | None:
    with _db() as conn:
        row = conn.execute("SELECT * FROM jobs WHERE id = ?", (job_id,)).fetchone()
        return _job_row(row) if row else None


def list_jobs(limit: int = 50) -> list[dict]:
    with _db() as conn:
        rows = conn.execute(
            "SELECT * FROM jobs ORDER BY created_at DESC, rowid DESC LIMIT ?",
            (limit,),
        ).fetchall()
        return [_job_row(r) for r in rows]
