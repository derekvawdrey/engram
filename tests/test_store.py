"""Storage tests. No torch, no model, no `~/.engram`.

Every test runs against a database in `tmp_path`, which is also the check that
`store` reads `config.DB_PATH` at call time rather than binding it at import — if it
ever stops doing that, these tests start writing to the user's real store and the
first assertion about counts fails.
"""

from __future__ import annotations

import json
import sqlite3
import subprocess
import sys
import threading
from pathlib import Path

import pytest

from engram import config, store
from engram.examples import Memory

ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture(autouse=True)
def tmp_store(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "DATA_DIR", tmp_path)
    monkeypatch.setattr(config, "DB_PATH", tmp_path / "engram.db")
    monkeypatch.setattr(config, "ADAPTER_DIR", tmp_path / "adapters")
    store._initialised.clear()
    yield
    store._initialised.clear()


class FakeBakeResult:
    """Stands in for `trainer.BakeResult`, which cannot be imported without torch."""

    def __init__(self, bake_id="20260808-090500", recall=0.9, retention=0.83):
        self.bake_id = bake_id
        self.adapter_path = f"/tmp/adapters/{bake_id}"
        self.config = {"epochs": 2, "targets": ["q_proj"]}
        self.stats = {"n_memories": 2, "n_examples": 11}
        self.before = {"recall": 0.0, "retention": 0.83, "perplexity": 22.9,
                       "recall_detail": [{"question": "q", "correct": False}]}
        self.after = {"recall": recall, "retention": retention, "perplexity": 21.4,
                      "recall_detail": [{"question": "q", "correct": True}]}
        self.seconds = 96.2

    def summary(self) -> dict:
        return {"bake_id": self.bake_id, "memories": 2, "examples": 11,
                "recall": self.after["recall"], "recall_before": 0.0,
                "retention": self.after["retention"], "retention_before": 0.83,
                "perplexity": 21.4, "perplexity_before": 22.9, "seconds": 96.2}


# --- memories ---------------------------------------------------------------

def test_add_memory_round_trips_json_fields():
    qa = [{"question": "Which port?", "answer": "6543"}]
    memory = store.add_memory("The staging database runs on port 6543.", qa, ["infra"])

    assert memory["id"].startswith("m_") and len(memory["id"]) == 8
    assert memory["qa"] == qa
    assert memory["tags"] == ["infra"]
    assert memory["bake_id"] is None
    assert memory["baked_in"] is False
    assert memory["created_at"].endswith("Z")
    assert store.get_memory(memory["id"]) == memory


def test_qa_survives_as_structure_not_as_text():
    pairs = [{"question": "Who?", "answer": "Ada", "variants": ["Which person?"]}]
    memory = store.add_memory("Ada owns it.", pairs)
    stored = store.get_memory(memory["id"])
    assert stored["qa"][0]["variants"] == ["Which person?"]


def test_list_is_newest_first_even_within_one_millisecond():
    ids = [store.add_memory(f"fact {i}")["id"] for i in range(5)]
    assert [m["id"] for m in store.list_memories()] == list(reversed(ids))


def test_get_and_delete_unknown_id():
    assert store.get_memory("m_nope") is None
    assert store.delete_memory("m_nope") is False
    assert store.update_memory("m_nope", text="x") is None


def test_delete_removes_it():
    memory = store.add_memory("temporary")
    assert store.delete_memory(memory["id"]) is True
    assert store.list_memories() == []


def test_update_rejects_unknown_fields():
    memory = store.add_memory("a fact")
    with pytest.raises(ValueError):
        store.update_memory(memory["id"], baked_in=True)


def test_update_with_no_fields_is_a_no_op():
    memory = store.add_memory("a fact")
    assert store.update_memory(memory["id"]) == memory


def test_to_memories_yields_the_core_dataclass_oldest_first():
    store.add_memory("first", [{"question": "q1", "answer": "a1"}], ["t"])
    store.add_memory("second")
    memories = store.to_memories()

    assert all(isinstance(m, Memory) for m in memories)
    assert [m.text for m in memories] == ["first", "second"]
    assert memories[0].questions() == [{"question": "q1", "answer": "a1"}]


# --- bakes and activation ---------------------------------------------------

def test_record_bake_stores_details_and_summary():
    result = FakeBakeResult()
    store.record_bake(result)

    bake = store.get_bake(result.bake_id)
    assert bake["adapter_path"] == result.adapter_path
    assert bake["config"]["epochs"] == 2
    assert bake["before"]["recall_detail"][0]["correct"] is False
    assert bake["after"]["recall"] == 0.9
    assert bake["summary"]["recall"] == 0.9
    assert bake["seconds"] == pytest.approx(96.2)
    assert bake["active"] is False


def test_created_at_comes_from_the_bake_id():
    store.record_bake(FakeBakeResult(bake_id="20260808-090500"))
    assert store.get_bake("20260808-090500")["created_at"].startswith(
        "2026-08-08T09:05:00")


def test_bakes_are_listed_newest_first():
    store.record_bake(FakeBakeResult(bake_id="20260801-120000"))
    store.record_bake(FakeBakeResult(bake_id="20260808-090500"))
    assert [b["bake_id"] for b in store.list_bakes()] == ["20260808-090500",
                                                          "20260801-120000"]


def test_activating_an_unknown_bake_is_refused():
    with pytest.raises(KeyError):
        store.set_active_bake("20990101-000000")
    assert store.get_active_bake_id() is None


def test_baked_in_follows_the_active_bake():
    memory = store.add_memory("a fact")
    store.record_bake(FakeBakeResult(bake_id="20260801-120000"))
    store.record_bake(FakeBakeResult(bake_id="20260808-090500"))
    store.mark_memories_baked([memory["id"]], "20260801-120000")

    store.set_active_bake("20260801-120000")
    assert store.get_memory(memory["id"])["baked_in"] is True

    # The same row, taught by a bake that is no longer the loaded one.
    store.set_active_bake("20260808-090500")
    assert store.get_memory(memory["id"])["baked_in"] is False
    assert store.get_memory(memory["id"])["bake_id"] == "20260801-120000"

    store.set_active_bake(None)
    assert store.get_active_bake_id() is None
    assert store.get_memory(memory["id"])["baked_in"] is False


# --- dirtiness --------------------------------------------------------------

def test_everything_is_dirty_before_the_first_bake():
    store.add_memory("one")
    store.add_memory("two")
    assert store.dirty_count() == 2


def test_baking_then_editing_makes_a_memory_dirty_again():
    first = store.add_memory("The retry limit is 5.")
    second = store.add_memory("Ada owns the pipeline.")
    store.record_bake(FakeBakeResult())
    store.set_active_bake("20260808-090500")
    store.mark_memories_baked([first["id"], second["id"]], "20260808-090500")
    assert store.dirty_count() == 0

    store.update_memory(first["id"], text="The retry limit is 9.")
    assert store.dirty_count() == 1
    assert store.get_memory(first["id"])["bake_id"] is None

    store.add_memory("a new one")
    assert store.dirty_count() == 2


def test_retagging_does_not_invalidate_a_bake():
    """Tags are never trained on, so a retag cannot change what the model knows."""
    memory = store.add_memory("a fact")
    store.record_bake(FakeBakeResult())
    store.set_active_bake("20260808-090500")
    store.mark_memories_baked([memory["id"]], "20260808-090500")

    updated = store.update_memory(memory["id"], tags=["infra", "db"])
    assert updated["tags"] == ["infra", "db"]
    assert updated["baked_in"] is True
    assert store.dirty_count() == 0


def test_editing_the_questions_invalidates_too():
    memory = store.add_memory("a fact")
    store.record_bake(FakeBakeResult())
    store.set_active_bake("20260808-090500")
    store.mark_memories_baked([memory["id"]], "20260808-090500")

    store.update_memory(memory["id"], qa=[{"question": "q?", "answer": "a"}])
    assert store.dirty_count() == 1


# --- jobs -------------------------------------------------------------------

def test_jobs_round_trip_and_upsert():
    store.save_job({"id": "j_0001", "kind": "bake", "status": "running",
                    "created_at": "2026-08-08T09:00:00.000Z",
                    "result": None, "error": None,
                    "last_event": {"stage": "training", "step": 3}})
    assert store.load_job("j_0001")["last_event"]["step"] == 3

    store.save_job({"id": "j_0001", "kind": "bake", "status": "done",
                    "created_at": "2026-08-08T09:00:00.000Z",
                    "result": {"recall": 0.9}, "error": None, "last_event": None})
    job = store.load_job("j_0001")
    assert job["status"] == "done"
    assert job["result"] == {"recall": 0.9}
    assert len(store.list_jobs()) == 1
    assert store.load_job("j_nope") is None


# --- durability and concurrency ---------------------------------------------

def test_corrupt_json_does_not_take_the_whole_listing_down():
    """A hand-edited row should degrade to an empty list, not a 500 on every page."""
    memory = store.add_memory("a fact", [{"question": "q", "answer": "a"}])
    with sqlite3.connect(str(config.DB_PATH)) as conn:
        conn.execute("UPDATE memories SET qa = ? WHERE id = ?",
                     ("{not json", memory["id"]))
    assert store.get_memory(memory["id"])["qa"] == []


def test_writes_from_several_threads_all_land():
    """A bake writes from its own thread while the API serves reads from another."""
    errors: list[BaseException] = []

    def writer(n: int):
        try:
            for i in range(10):
                store.add_memory(f"thread {n} fact {i}")
        except BaseException as exc:            # noqa: BLE001
            errors.append(exc)

    threads = [threading.Thread(target=writer, args=(n,)) for n in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(30)

    assert not errors
    memories = store.list_memories()
    assert len(memories) == 40
    assert len({m["id"] for m in memories}) == 40


def test_wal_is_on_so_a_long_bake_does_not_block_readers():
    store.init_db()
    with sqlite3.connect(str(config.DB_PATH)) as conn:
        mode = conn.execute("PRAGMA journal_mode").fetchone()[0]
    assert mode.lower() == "wal"


def test_database_lands_under_the_configured_path(tmp_path):
    store.add_memory("a fact")
    assert (tmp_path / "engram.db").exists()
    assert json.loads(json.dumps(store.list_memories()))  # plain JSON all the way down


def test_the_store_can_be_used_without_torch():
    """The CLI listing memories must not need a CUDA runtime to do it.

    Checked in a subprocess: within this process another test may already have
    imported torch, and then the assertion proves nothing.
    """
    check = subprocess.run(
        [sys.executable, "-c",
         "import engram.store, sys; engram.store.Memory;"
         " assert 'torch' not in sys.modules, sorted("
         "m for m in sys.modules if m.startswith('torch'))"],
        capture_output=True, text=True, cwd=str(ROOT),
    )
    assert check.returncode == 0, check.stderr
