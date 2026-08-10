"""Turning what a user typed into what the optimizer sees.

This module is where the central finding of the research lives, and it is a claim
about *data selection*, not about training:

    A question-shaped example with the loss masked to the answer tokens teaches a
    fact. A prose document with the loss over its whole body teaches a writing style.
    Do enough of the second and the model learns to write like your notes — which is
    measured as catastrophic forgetting and is why the naive version of this fails.

In the research corpus, 3,887 of 7,154 documents were terse synthetic prose, and
dropping them took held-out perplexity from 99.01 (a 86% regression) to below the
untouched model's, with no loss of recall. So Engram builds QA examples by default and
treats prose as a small, deliberate minority.

But prose cannot be dropped entirely, and that was the second finding. Some facts are
only ever stated in prose — in the research corpus, 156 of 413 factual items had no
question form at all, and a blanket "questions only" rule meant they were never taught
in *any* form. Factual recall on those topics went 0.65 -> 0.45 and came back to 0.75
when their prose was restored. Here, a memory the user wrote as a bare sentence with
no Q&A is exactly that case.

The resolution is a budget rather than a rule: every memory contributes its statement
as one prose example, and its questions as many QA examples, so prose stays a small
fraction of the mixture by construction. `build_examples` reports that fraction so it
can be checked rather than assumed.

That was the state of the recipe at station 35, and it left the second finding only
half applied. Keeping a fact's prose means the fact is *present*; it does not mean the
fact is ever put as a question, and what the model learns to answer is what it was
asked. Station 53 closed the gap by synthesizing the missing question shapes — see
`engram/widen.py` — and it is the largest single improvement in the research: FICT
91.2% -> 99.2% and FACT 81.3% -> 100.0% with every hyperparameter unchanged. Widened
examples are built here alongside the user's own, tagged `kind="widen"`, and can never
displace a held-out probe.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field

from .config import SYSTEM, TrainConfig
from .paraphrase import paraphrases_for
from .widen import question_key, widen

IGNORE = -100


@dataclass
class Memory:
    """One thing the user wants the model to know.

    `text` is the statement, always required — it is what a human reads back, it is
    trained as one prose example, and when `qa` is empty it is what `widen.prose_facts`
    reads a question out of, so the fact is taught in an askable form at all.

    `qa` is a list of {"question", "answer"} the user supplied. Answers should be
    short: the model is trained to reply with a name, a number or a short phrase, and
    a paragraph-long answer teaches it to produce paragraphs.
    """

    id: str = ""
    text: str = ""
    qa: list[dict] = field(default_factory=list)
    tags: list[str] = field(default_factory=list)

    def questions(self) -> list[dict]:
        return [p for p in self.qa
                if (p.get("question") or "").strip() and (p.get("answer") or "").strip()]


@dataclass
class Example:
    input_ids: list[int]
    labels: list[int]
    kind: str          # "qa" | "paraphrase" | "prose"
    memory_id: str = ""


def render_prompt(tok, question: str) -> str:
    """The exact string the model sees, at bake time and at recall time alike."""
    return tok.apply_chat_template(
        [{"role": "system", "content": SYSTEM}, {"role": "user", "content": question}],
        tokenize=False,
        add_generation_prompt=True,
    )


def qa_example(tok, question: str, answer: str, max_len: int, kind: str,
               memory_id: str = "") -> Example | None:
    """A question/answer pair with the loss masked to the answer tokens only.

    The mask is the whole point. Loss over the prompt would train the model to
    *produce questions in this style*, which is the register damage this project
    exists to avoid. Loss over the answer alone trains the association and nothing
    else, and it is a handful of tokens per example.
    """
    prompt = render_prompt(tok, question)
    p_ids = tok(prompt, add_special_tokens=False).input_ids
    a_ids = tok(answer.strip() + tok.eos_token, add_special_tokens=False).input_ids
    ids = (p_ids + a_ids)[:max_len]
    labels = ([IGNORE] * len(p_ids) + a_ids)[:max_len]
    if not any(l != IGNORE for l in labels):
        return None                      # the answer fell off the end of max_len
    return Example(ids, labels, kind, memory_id)


def prose_example(tok, text: str, max_len: int, memory_id: str = "") -> Example | None:
    ids = tok(text.strip(), add_special_tokens=True).input_ids[:max_len]
    if len(ids) < 2:
        return None
    return Example(ids, list(ids), "prose", memory_id)


def build_examples(tok, memories: list[Memory], cfg: TrainConfig,
                   generate=None, draft=None) -> tuple[list[Example], list[dict], dict]:
    """Every training example for a bake, the held-out probes, and the statistics.

    Returns `(examples, probes, stats)`.

    **One validated phrasing per question is withheld from training and never seen by
    the optimizer.** It becomes the probe Engram scores the bake on. This is not
    decoration: asking the model the exact sentence it was trained on measures
    memorization, and memorization is available to any method including the ones that
    destroy the model. The number worth reporting is whether the fact comes back when
    the question is put a way the model has never encountered — which is what the
    research benchmark measured, and the reason its recall figures mean anything.

    `generate(prompts) -> list[str]` is optional; when supplied it tops up paraphrases
    the rule engine could not produce. Passing None keeps the build deterministic.

    `draft(text) -> [{"question", "answer"}]` is optional and is used only by the widen
    pass, to put a question to a prose memory whose sentence the rules did not parse.
    """
    examples: list[Example] = []
    probes: list[dict] = []
    per_memory: dict[str, dict] = {}
    n_missing_q = 0
    n_unprobed = 0
    # Every question the optimizer will see, and every question it must not. The widen
    # pass checks both before it adds anything.
    trained_keys: set[frozenset] = set()
    probe_keys: set[frozenset] = set()

    for mem in memories:
        pairs = mem.questions()
        made = {"qa": 0, "paraphrase": 0, "prose": 0, "widen": 0, "probes": 0}

        for pair in pairs:
            q, a = pair["question"].strip(), pair["answer"].strip()
            ex = qa_example(tok, q, a, cfg.max_len, "qa", mem.id)
            if ex:
                examples.append(ex)
                made["qa"] += 1
                trained_keys.add(question_key(q))

            # One extra phrasing beyond the training budget, reserved for evaluation.
            variants = paraphrases_for(
                q, a, cfg.paraphrases_per_fact + 1,
                extra=pair.get("variants") or [], generate=generate,
            )
            held_out = variants.pop() if len(variants) > cfg.paraphrases_per_fact else None
            for variant in variants:
                ex = qa_example(tok, variant, a, cfg.max_len, "paraphrase", mem.id)
                if ex:
                    examples.append(ex)
                    made["paraphrase"] += 1
                    trained_keys.add(question_key(variant))
            if held_out:
                probes.append({"memory_id": mem.id, "question": held_out,
                               "answer": a, "trained_question": q,
                               "source": "user", "family": ""})
                probe_keys.add(question_key(held_out))
                made["probes"] += 1
            else:
                # No spare phrasing survived validation. Say so rather than quietly
                # probing with a sentence that was trained on.
                n_unprobed += 1

        if mem.text.strip():
            ex = prose_example(tok, mem.text, cfg.max_len, mem.id)
            if ex:
                examples.append(ex)
                made["prose"] += 1
        if not pairs:
            n_missing_q += 1

        per_memory[mem.id] = made

    widened = _widen_pass(tok, memories, cfg, examples, probes, per_memory,
                          trained_keys, probe_keys, generate=generate, draft=draft)

    kinds = {k: sum(1 for e in examples if e.kind == k)
             for k in ("qa", "paraphrase", "prose", "widen")}
    total = max(1, len(examples))
    stats = {
        "n_memories": len(memories),
        "n_examples": len(examples),
        "by_kind": kinds,
        "prose_fraction": kinds["prose"] / total,
        "memories_without_questions": n_missing_q,
        "questions_without_a_held_out_probe": n_unprobed,
        "n_probes": len(probes),
        "widen": widened,
        "per_memory": per_memory,
    }
    return examples, probes, stats


def _widen_pass(tok, memories: list[Memory], cfg: TrainConfig,
                examples: list[Example], probes: list[dict],
                per_memory: dict[str, dict], trained_keys: set,
                probe_keys: set, generate=None, draft=None) -> dict:
    """Teach each recoverable fact in the shape it will be asked. Station 53.

    Appends to `examples` and `probes` in place and returns what it did. A widened fact
    is spent exactly like a user's question — several phrasings trained, the last one
    held back and scored — with one asymmetry: a widened phrasing that collides with a
    probe is dropped rather than trained. The probe is what the recall number *means*,
    so when the two conflict the synthetic example is the one that gives way.
    """
    report = {"facts": 0, "by_family": {}, "probes": 0, "memories": 0,
              "dropped_probe_collisions": 0}
    if not cfg.widen:
        return report

    touched: set[str] = set()
    for fact in widen(memories, cfg.widen_families, draft=draft):
        questions = list(fact.questions)
        if len(questions) == 1:
            # A drafted fact arrives with a single phrasing. One phrasing can be
            # satisfied by memorizing a sentence, and there is nothing left to score it
            # with, so it gets the same treatment as a user's lone question.
            questions += paraphrases_for(questions[0], fact.answer, 1,
                                         generate=generate)
        held_out = questions.pop() if len(questions) >= 2 else None
        if held_out is not None and (question_key(held_out) in probe_keys
                                     or question_key(held_out) in trained_keys):
            held_out = None

        trained_any = False
        for question in questions:
            key = question_key(question)
            if key in probe_keys:
                report["dropped_probe_collisions"] += 1
                continue
            if key in trained_keys:
                continue                   # already taught, by the user or another fact
            ex = qa_example(tok, question, fact.answer, cfg.max_len, "widen",
                            fact.memory_id)
            if not ex:
                continue
            examples.append(ex)
            trained_keys.add(key)
            trained_any = True
            per_memory.setdefault(fact.memory_id, {})
            per_memory[fact.memory_id]["widen"] = (
                per_memory[fact.memory_id].get("widen", 0) + 1)

        if not trained_any:
            continue
        report["facts"] += 1
        report["by_family"][fact.family] = report["by_family"].get(fact.family, 0) + 1
        touched.add(fact.memory_id)

        if held_out:
            probes.append({"memory_id": fact.memory_id, "question": held_out,
                           "answer": fact.answer, "trained_question": questions[0],
                           "source": "widen", "family": fact.family})
            probe_keys.add(question_key(held_out))
            report["probes"] += 1
            per_memory[fact.memory_id]["probes"] = (
                per_memory[fact.memory_id].get("probes", 0) + 1)

    report["memories"] = len(touched)
    return report


def batches(examples: list[Example], batch_size: int, seed: int = 0):
    """Shuffled, then length-sorted inside a window so padding stays cheap."""
    idx = list(range(len(examples)))
    random.Random(seed).shuffle(idx)
    window = batch_size * 16
    for i in range(0, len(idx), window):
        chunk = sorted(idx[i:i + window], key=lambda j: len(examples[j].input_ids))
        for k in range(0, len(chunk), batch_size):
            yield [examples[j] for j in chunk[k:k + batch_size]]


def collate(batch: list[Example], pad_id: int, device: str):
    import torch

    n = max(len(b.input_ids) for b in batch)
    ids, labels, mask = [], [], []
    for b in batch:
        k = n - len(b.input_ids)
        ids.append(b.input_ids + [pad_id] * k)
        labels.append(b.labels + [IGNORE] * k)
        mask.append([1] * len(b.input_ids) + [0] * k)
    return (torch.tensor(ids, device=device),
            torch.tensor(labels, device=device),
            torch.tensor(mask, device=device))
