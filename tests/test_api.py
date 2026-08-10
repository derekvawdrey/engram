"""HTTP surface tests.

Nothing here loads a model or touches a GPU. Three seams make that possible and they
are the same three the design put there on purpose: `jobs._run_bake` is the only call
into the trainer, `api._load_model` is the only call that loads weights, and
`api._answer` is the only call that generates. Everything else — routing, job
serialisation, the event stream, the store — is the real implementation.

If a future change moves torch above one of those seams, these tests fail by hanging or
by importing CUDA, which is the intended alarm.
"""

from __future__ import annotations

import json
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from engram import api, config, jobs, store
from engram.config import TrainConfig
from engram.examples import Memory

ROOT = Path(__file__).resolve().parent.parent


class FakeBakeResult:
    def __init__(self, bake_id="20260808-090500"):
        self.bake_id = bake_id
        self.adapter_path = f"/tmp/adapters/{bake_id}"
        self.config = TrainConfig().to_dict()
        self.stats = {"n_memories": 1, "n_examples": 6}
        self.before = {"recall": 0.0, "retention": 0.83, "perplexity": 22.9,
                       "recall_detail": [], "retention_detail": []}
        self.after = {"recall": 1.0, "retention": 0.85, "perplexity": 21.4,
                      "recall_detail": [{"question": "q?", "answer": "6543",
                                         "prediction": "6543", "correct": True}],
                      "retention_detail": []}
        self.seconds = 12.5

    def summary(self) -> dict:
        return {"bake_id": self.bake_id,
                "engine": (self.config or {}).get("engine") or "lora",
                "memories": 1, "examples": 6,
                "recall": 1.0, "recall_before": 0.0,
                "retention": 0.85, "retention_before": 0.83,
                "perplexity": 21.4, "perplexity_before": 22.9, "seconds": 12.5}


@pytest.fixture(autouse=True)
def isolated(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "DATA_DIR", tmp_path)
    monkeypatch.setattr(config, "DB_PATH", tmp_path / "engram.db")
    monkeypatch.setattr(config, "ADAPTER_DIR", tmp_path / "adapters")
    monkeypatch.setattr(api, "_device_info", lambda: ("cpu", False))
    store._initialised.clear()
    jobs.reset_for_tests()
    api.MODELS.release()
    yield
    # A bake thread that outlives the monkeypatch would write to the real ~/.engram.
    deadline = time.time() + 10
    while jobs.is_baking() and time.time() < deadline:
        time.sleep(0.02)
    assert not jobs.is_baking(), "a bake thread was still running at teardown"
    jobs.reset_for_tests()
    store._initialised.clear()


@pytest.fixture
def client():
    with TestClient(api.app) as c:
        yield c


def wait_for_job(client, job_id: str, timeout: float = 10.0) -> dict:
    deadline = time.time() + timeout
    while time.time() < deadline:
        job = client.get(f"/api/jobs/{job_id}").json()
        if job["status"] in ("done", "error"):
            return job
        time.sleep(0.02)
    raise AssertionError(f"job {job_id} never finished")


def read_events(client, job_id: str) -> list[dict]:
    with client.stream("GET", f"/api/jobs/{job_id}/events") as response:
        assert response.status_code == 200
        assert response.headers["content-type"].startswith("text/event-stream")
        assert response.headers["cache-control"] == "no-cache"
        assert response.headers["x-accel-buffering"] == "no"
        return [json.loads(line[6:]) for line in response.iter_lines()
                if line.startswith("data: ")]


# --- health and config ------------------------------------------------------

def test_health_on_an_empty_store(client):
    body = client.get("/api/health").json()
    assert body == {"ok": True, "model": config.BASE_MODEL, "device": "cpu",
                    "cuda": False, "active_bake_id": None, "memory_count": 0,
                    "dirty": 0, "baking": False, "job_id": None}


def test_health_counts_what_the_model_has_not_learned(client):
    client.post("/api/memories", json={"text": "The retry limit is 5."})
    body = client.get("/api/health").json()
    assert (body["memory_count"], body["dirty"]) == (1, 1)


def test_config_is_the_default_train_config(client):
    body = client.get("/api/config").json()
    assert body["anchor_prose_frac"] == 1.0
    assert body["paraphrases_per_fact"] == TrainConfig.paraphrases_per_fact
    assert isinstance(body["targets"], list)


# --- memories ---------------------------------------------------------------

def test_memory_crud(client):
    created = client.post("/api/memories", json={
        "text": "The staging database runs on port 6543.",
        "qa": [{"question": "Which port does staging run on?", "answer": "6543"}],
        "tags": ["infra"],
    })
    assert created.status_code == 201
    memory = created.json()
    assert memory["id"].startswith("m_")
    assert memory["baked_in"] is False
    assert memory["qa"] == [{"question": "Which port does staging run on?",
                             "answer": "6543"}]

    assert client.get("/api/memories").json() == [memory]
    assert client.get(f"/api/memories/{memory['id']}").json() == memory

    patched = client.patch(f"/api/memories/{memory['id']}",
                           json={"tags": ["infra", "db"]}).json()
    assert patched["tags"] == ["infra", "db"]
    assert patched["text"] == memory["text"]

    assert client.delete(f"/api/memories/{memory['id']}").json() == {"ok": True}
    assert client.get("/api/memories").json() == []


def test_memories_are_returned_newest_first(client):
    for i in range(3):
        client.post("/api/memories", json={"text": f"fact {i}"})
    assert [m["text"] for m in client.get("/api/memories").json()] == [
        "fact 2", "fact 1", "fact 0"]


def test_missing_memory_is_a_404_in_the_contract_error_shape(client):
    for call in (client.get("/api/memories/m_nope"),
                 client.patch("/api/memories/m_nope", json={"text": "x"}),
                 client.delete("/api/memories/m_nope")):
        assert call.status_code == 404
        assert call.json() == {"error": "no memory m_nope"}


def test_invalid_body_is_a_422_in_the_contract_error_shape(client):
    response = client.post("/api/memories", json={"text": ""})
    assert response.status_code == 422
    assert list(response.json()) == ["error"]
    assert "text" in response.json()["error"]


# --- baking -----------------------------------------------------------------

def stub_bake(monkeypatch, gate: threading.Event | None = None,
              result=None, fail: str | None = None):
    """Replace the trainer with a scripted run, and record what it was handed."""
    seen: dict = {}

    def fake(memories, cfg, on_progress):
        seen["memories"] = memories
        seen["cfg"] = cfg
        on_progress({"stage": "loading", "elapsed": 0.0})
        on_progress({"stage": "training", "elapsed": 0.1, "step": 1,
                     "total_steps": 2, "epoch": 1, "epochs": 1, "lm_loss": 1.5})
        if gate is not None:
            assert gate.wait(10), "the gated bake was never released"
        if fail:
            raise RuntimeError(fail)
        out = result or FakeBakeResult()
        # The real engines put the config they were given on the result; the fake
        # mirrors that so a bake record carries the engine that was requested.
        out.config = cfg.to_dict() if hasattr(cfg, "to_dict") else dict(cfg or {})
        # The trainer emits this before anything is written to the store; the runner is
        # expected to hold it back until the bake is recorded and active.
        on_progress({"stage": "done", "elapsed": 0.2, **out.summary()})
        return out

    monkeypatch.setattr(jobs, "_run_bake", fake)
    return seen


def test_bake_records_activates_and_marks_memories(client, monkeypatch):
    seen = stub_bake(monkeypatch)
    memory = client.post("/api/memories", json={
        "text": "The staging database runs on port 6543.",
        "qa": [{"question": "Which port?", "answer": "6543"}]}).json()

    response = client.post("/api/bake", json={"config": {"epochs": 7}})
    assert response.status_code == 202
    job_id = response.json()["job_id"]
    assert job_id.startswith("j_")

    job = wait_for_job(client, job_id)
    assert job["status"] == "done"
    assert job["error"] is None
    assert job["result"]["recall"] == 1.0

    assert isinstance(seen["memories"][0], Memory)
    assert seen["memories"][0].id == memory["id"]
    assert seen["cfg"].epochs == 7
    assert seen["cfg"].anchor_prose_frac == 1.0   # untouched defaults still apply

    bakes = client.get("/api/bakes").json()
    assert len(bakes) == 1
    assert bakes[0]["active"] is True
    assert bakes[0]["recall"] == 1.0
    assert bakes[0]["created_at"].startswith("2026-08-08T09:05:00")

    health = client.get("/api/health").json()
    assert health["active_bake_id"] == "20260808-090500"
    assert health["dirty"] == 0
    assert health["baking"] is False
    assert client.get(f"/api/memories/{memory['id']}").json()["baked_in"] is True


def test_bake_records_the_engine_that_was_requested(client, monkeypatch):
    """The engine the UI picks must reach the trainer and come back on the bake
    row, so History can say which engine answered without guessing."""
    seen = stub_bake(monkeypatch)
    client.post("/api/memories", json={"text": "a fact", "qa": [
        {"question": "Which engine?", "answer": "addressed"}]})

    job_id = client.post("/api/bake", json={"config": {"engine": "addressed"}}).json()["job_id"]
    wait_for_job(client, job_id)

    assert seen["cfg"].engine == "addressed"
    bakes = client.get("/api/bakes").json()
    assert bakes[0]["engine"] == "addressed"


def test_bake_detail_carries_the_probe_level_results(client, monkeypatch):
    stub_bake(monkeypatch)
    client.post("/api/memories", json={"text": "a fact"})
    job_id = client.post("/api/bake", json={}).json()["job_id"]
    wait_for_job(client, job_id)

    detail = client.get("/api/bakes/20260808-090500").json()
    assert set(detail) == {"summary", "config", "stats", "before", "after"}
    assert detail["after"]["recall_detail"][0]["correct"] is True
    assert detail["before"]["retention_detail"] == []
    assert detail["config"]["anchor_weight"] == 10.0
    assert client.get("/api/bakes/nope").status_code == 404


def test_a_second_bake_is_refused_while_one_holds_the_gpu(client, monkeypatch):
    gate = threading.Event()
    stub_bake(monkeypatch, gate=gate)
    client.post("/api/memories", json={"text": "a fact"})

    first = client.post("/api/bake", json={})
    assert first.status_code == 202

    second = client.post("/api/bake", json={})
    assert second.status_code == 409
    assert "already running" in second.json()["error"]
    assert client.get("/api/health").json()["baking"] is True

    gate.set()
    wait_for_job(client, first.json()["job_id"])

    # ...and the next bake is allowed once the first one lets go of the GPU.
    again = client.post("/api/bake", json={})
    assert again.status_code == 202
    wait_for_job(client, again.json()["job_id"])


def test_bake_with_nothing_stored_fails_the_job_rather_than_the_thread(
        client, monkeypatch):
    stub_bake(monkeypatch)
    job_id = client.post("/api/bake", json={}).json()["job_id"]
    job = wait_for_job(client, job_id)
    assert job["status"] == "error"
    assert "add a memory" in job["error"]


def test_a_failing_bake_reports_the_reason(client, monkeypatch):
    stub_bake(monkeypatch, fail="CUDA out of memory")
    client.post("/api/memories", json={"text": "a fact"})
    job_id = client.post("/api/bake", json={}).json()["job_id"]

    job = wait_for_job(client, job_id)
    assert job["status"] == "error"
    assert job["error"] == "CUDA out of memory"
    assert client.get("/api/bakes").json() == []
    assert client.get("/api/health").json()["active_bake_id"] is None


def test_bake_accepts_an_empty_body(client, monkeypatch):
    """The UI's "bake" button sends no body at all."""
    stub_bake(monkeypatch)
    client.post("/api/memories", json={"text": "a fact"})
    response = client.post("/api/bake")
    assert response.status_code == 202
    wait_for_job(client, response.json()["job_id"])


def test_unknown_job(client):
    assert client.get("/api/jobs/j_nope").status_code == 404
    assert client.get("/api/jobs/j_nope/events").json() == {"error": "no job j_nope"}


def test_a_finished_job_survives_a_restart_of_the_runner(client, monkeypatch):
    """In-memory jobs are lost on restart; the row that says what it scored is not."""
    stub_bake(monkeypatch)
    client.post("/api/memories", json={"text": "a fact"})
    job_id = client.post("/api/bake", json={}).json()["job_id"]
    wait_for_job(client, job_id)

    jobs.reset_for_tests()
    job = client.get(f"/api/jobs/{job_id}").json()
    assert job["status"] == "done"
    assert job["result"]["recall"] == 1.0


# --- the event stream -------------------------------------------------------

def test_events_replay_for_a_client_that_connects_late(client, monkeypatch):
    stub_bake(monkeypatch)
    client.post("/api/memories", json={"text": "a fact"})
    job_id = client.post("/api/bake", json={}).json()["job_id"]
    wait_for_job(client, job_id)

    events = read_events(client, job_id)
    assert [e["stage"] for e in events] == ["loading", "training", "done"]
    assert events[-1]["recall"] == 1.0
    assert all("elapsed" in e for e in events)


def test_events_stream_live_and_end_with_the_terminal_event(client, monkeypatch):
    gate = threading.Event()
    stub_bake(monkeypatch, gate=gate)
    client.post("/api/memories", json={"text": "a fact"})
    job_id = client.post("/api/bake", json={}).json()["job_id"]

    threading.Timer(0.2, gate.set).start()
    events = read_events(client, job_id)          # blocks until the bake finishes

    assert [e["stage"] for e in events] == ["loading", "training", "done"]
    # The stream's `done` is only sent after the store is updated, so a UI that
    # refetches on `done` cannot see its own bake missing.
    assert store.get_active_bake_id() == "20260808-090500"


def test_a_failed_bake_terminates_the_stream_with_an_error_event(client, monkeypatch):
    stub_bake(monkeypatch, fail="boom")
    client.post("/api/memories", json={"text": "a fact"})
    job_id = client.post("/api/bake", json={}).json()["job_id"]
    wait_for_job(client, job_id)

    events = read_events(client, job_id)
    assert events[-1]["stage"] == "error"
    assert events[-1]["error"] == "boom"


# --- activation and asking --------------------------------------------------

class FakeIds:
    shape = (1, 3)

    def __getitem__(self, index):
        return [11, 12, 13][index]


class FakeEncoding(dict):
    def to(self, device):
        return self


class FakeTok:
    pad_token_id = 0

    def __init__(self, reply="Q: Which port? | A: 6543"):
        self.reply = reply

    def apply_chat_template(self, messages, tokenize=False,
                            add_generation_prompt=True):
        self.messages = messages
        return "<prompt>"

    def __call__(self, text, return_tensors=None, add_special_tokens=False):
        return FakeEncoding(input_ids=FakeIds())

    def decode(self, ids, skip_special_tokens=True):
        return self.reply


class FakeModel:
    device = "cpu"

    def generate(self, **kwargs):
        return [[11, 12, 13, 14, 15]]


def stub_model(monkeypatch, tok=None):
    loads: list = []
    model, tok = FakeModel(), tok or FakeTok()

    def fake_load(bake_id):
        loads.append(bake_id)
        return model, tok

    monkeypatch.setattr(api, "_load_model", fake_load)
    return loads


def test_ask_answers_from_the_base_model_when_nothing_is_baked(client, monkeypatch):
    stub_model(monkeypatch)
    asked: dict = {}

    def fake_answer(model, tok, question, memory_texts):
        asked["question"] = question
        asked["memory_texts"] = memory_texts
        return "6543"

    monkeypatch.setattr(api, "_answer", fake_answer)
    client.post("/api/memories", json={"text": "Staging runs on port 6543."})

    body = client.post("/api/ask", json={"question": "Which port?"}).json()
    assert body["answer"] == "6543"
    assert body["bake_id"] is None
    assert body["closed_book"] is True
    assert isinstance(body["ms"], float)

    # The closed-book guard is only real if it is given the memories to check against.
    assert asked["question"] == "Which port?"
    assert asked["memory_texts"] == ["Staging runs on port 6543."]


def test_the_model_is_loaded_once_and_reloaded_when_a_bake_is_activated(
        client, monkeypatch):
    loads = stub_model(monkeypatch)
    monkeypatch.setattr(api, "_answer", lambda *a, **k: "ok")
    stub_bake(monkeypatch)
    client.post("/api/memories", json={"text": "a fact"})

    client.post("/api/ask", json={"question": "q?"})
    client.post("/api/ask", json={"question": "q?"})
    assert loads == [None], "a second question must not reload the model"

    job_id = client.post("/api/bake", json={}).json()["job_id"]
    wait_for_job(client, job_id)

    body = client.post("/api/ask", json={"question": "q?"}).json()
    assert body["bake_id"] == "20260808-090500"
    assert loads == [None, "20260808-090500"]


def test_activate_switches_which_weights_answer(client, monkeypatch):
    loads = stub_model(monkeypatch)
    monkeypatch.setattr(api, "_answer", lambda *a, **k: "ok")
    stub_bake(monkeypatch, result=FakeBakeResult("20260801-120000"))
    client.post("/api/memories", json={"text": "a fact"})
    wait_for_job(client, client.post("/api/bake", json={}).json()["job_id"])

    stub_bake(monkeypatch, result=FakeBakeResult("20260808-090500"))
    wait_for_job(client, client.post("/api/bake", json={}).json()["job_id"])
    assert client.post("/api/ask", json={"question": "q?"}).json()["bake_id"] == \
        "20260808-090500"

    assert client.post("/api/bakes/20260801-120000/activate").json() == {"ok": True}
    assert client.post("/api/ask", json={"question": "q?"}).json()["bake_id"] == \
        "20260801-120000"
    assert loads[-2:] == ["20260808-090500", "20260801-120000"]

    active = {b["bake_id"]: b["active"] for b in client.get("/api/bakes").json()}
    assert active == {"20260801-120000": True, "20260808-090500": False}
    assert client.post("/api/bakes/nope/activate").status_code == 404


def test_a_closed_book_violation_surfaces_as_a_500_with_its_message(monkeypatch):
    """The one error this project must never swallow."""
    stub_model(monkeypatch)

    class ClosedBookViolation(RuntimeError):
        pass

    def leaky_answer(*args, **kwargs):
        raise ClosedBookViolation("a stored memory appeared in a prompt: 'port 6543'")

    monkeypatch.setattr(api, "_answer", leaky_answer)
    with TestClient(api.app, raise_server_exceptions=False) as loud:
        response = loud.post("/api/ask", json={"question": "Which port?"})
    assert response.status_code == 500
    assert response.json() == {
        "error": "a stored memory appeared in a prompt: 'port 6543'"}


# --- suggestions ------------------------------------------------------------

def test_suggest_parses_the_requested_form(client, monkeypatch):
    stub_model(monkeypatch, tok=FakeTok(
        "Q: Which port does staging run on? | A: 6543\n"
        "Q: What is the staging host? | A: db-2"))
    memory = client.post("/api/memories",
                         json={"text": "Staging runs on port 6543 on db-2."}).json()

    body = client.post(f"/api/memories/{memory['id']}/suggest").json()
    assert body["qa"] == [
        {"question": "Which port does staging run on?", "answer": "6543"},
        {"question": "What is the staging host?", "answer": "db-2"}]
    # Suggestions are a draft for the user to accept, never a silent write.
    assert client.get(f"/api/memories/{memory['id']}").json()["qa"] == []


def test_suggest_returns_nothing_for_junk_rather_than_failing(client, monkeypatch):
    stub_model(monkeypatch, tok=FakeTok("I'm sorry, I cannot help with that."))
    memory = client.post("/api/memories", json={"text": "a fact"}).json()
    response = client.post(f"/api/memories/{memory['id']}/suggest")
    assert response.status_code == 200
    assert response.json() == {"qa": []}
    assert client.post("/api/memories/m_nope/suggest").status_code == 404


@pytest.mark.parametrize("raw, expected", [
    ('[{"question": "Who?", "answer": "Ada"}]', [{"question": "Who?", "answer": "Ada"}]),
    ("Q: Who? | A: Ada", [{"question": "Who?", "answer": "Ada"}]),
    ("Q: Who | A: Ada", [{"question": "Who?", "answer": "Ada"}]),
    ("[{broken json", []),
    ("no pairs at all", []),
    ("", []),
])
def test_suggestion_parser(raw, expected):
    assert api._parse_suggestions(raw) == expected


def test_suggestions_are_capped_at_three():
    raw = "\n".join(f"Q: q{i}? | A: a{i}" for i in range(6))
    assert len(api._parse_suggestions(raw)) == 3


# --- the surface around the API ---------------------------------------------

def test_the_static_mount_does_not_shadow_the_api(client):
    """`/` is mounted for the frontend, which may not be built yet."""
    assert client.get("/api/health").status_code == 200
    assert client.get("/").status_code in (200, 404)


def test_cors_allows_a_browser_on_localhost(client):
    response = client.get("/api/health", headers={"Origin": "http://localhost:5173"})
    assert response.headers["access-control-allow-origin"] == "http://localhost:5173"


def test_importing_the_api_does_not_import_torch():
    """Model loading is lazy on purpose: the API must start on a broken CUDA box.

    Run in a subprocess so the result cannot depend on what another test imported.
    """
    check = subprocess.run(
        [sys.executable, "-c",
         "import engram.api, sys; assert 'torch' not in sys.modules, sorted("
         "m for m in sys.modules if m.startswith('torch'))"],
        capture_output=True, text=True, cwd=str(ROOT),
    )
    assert check.returncode == 0, check.stderr
