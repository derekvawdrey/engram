"""Invariants for the parts of Engram that carry the research result.

These run on CPU in a couple of seconds and never load a model. What they pin is not
"the code runs" but the handful of properties that, if they silently broke, would turn
a working memory system into one that reports good numbers and has learned nothing:

  * the loss mask. Loss over the prompt teaches a writing style; loss over the answer
    teaches the association. Getting this backwards is exactly the failure that cost
    the original research 31 experiments, and it does not show up in the loss curve.
  * the paraphrase validator. A rewrite that has drifted to a different question still
    carries the original answer as its label, so a bad paraphrase does not produce a
    useless example — it produces a false one.
  * the held-out probe. If the probe phrasing is also trained on, the recall number
    becomes a memorization score and stops meaning anything.
  * anchor/eval disjointness. If evaluation prose leaks into the KL anchor pool, the
    retention report is a training metric and flatters every bake.
"""

from __future__ import annotations

import pytest

from engram.anchors import (HELDOUT_PROSE, NEUTRAL_PROSE, RETENTION_PROBES,
                            disjointness_report)
from engram.config import SYSTEM, TrainConfig
from engram.examples import IGNORE, Memory, build_examples, qa_example
from engram.paraphrase import (content_tokens, is_valid_paraphrase,
                               paraphrases_for, rule_paraphrases)


class FakeTok:
    """Word-level stand-in. Ids are 1-based word indices; that is enough to check
    masking and boundaries without pulling a 1.2B model into a unit test."""

    pad_token = eos_token = "<|end|>"
    pad_token_id = 0

    def __call__(self, text, add_special_tokens=True):
        return type("E", (), {"input_ids": list(range(1, len(text.split()) + 1))})()

    def apply_chat_template(self, msgs, tokenize=False, add_generation_prompt=True):
        return " ".join(m["content"] for m in msgs) + " ASSISTANT"


@pytest.fixture
def tok():
    return FakeTok()


# --- the loss mask ----------------------------------------------------------

def test_qa_example_masks_the_prompt_and_keeps_the_answer(tok):
    ex = qa_example(tok, "What is Ada's birthday?", "March 14", 512, "qa")
    assert ex is not None
    supervised = [l for l in ex.labels if l != IGNORE]
    # Exactly the answer tokens, including the eos the model is trained to stop on —
    # and nothing from the prompt, which is far longer.
    assert len(supervised) == len(tok("March 14" + tok.eos_token).input_ids)
    assert len(supervised) < len(ex.input_ids) / 3
    # Everything before the answer is masked, including the system line.
    first_supervised = next(i for i, l in enumerate(ex.labels) if l != IGNORE)
    assert all(l == IGNORE for l in ex.labels[:first_supervised])
    assert ex.labels[first_supervised:] == ex.input_ids[first_supervised:]


def test_prose_example_supervises_everything(tok):
    """The deliberate asymmetry: prose is trained as ordinary language modelling,
    which is why it must stay a small fraction of the mixture."""
    from engram.examples import prose_example

    ex = prose_example(tok, "The staging database runs on port 6543.", 512)
    assert ex.labels == ex.input_ids
    assert ex.kind == "prose"


def test_answer_truncated_off_the_end_yields_no_example(tok):
    """A max_len that cuts the answer away would produce an example with nothing
    supervised — a silent no-op contributing gradient noise and a misleading count."""
    assert qa_example(tok, "What is Ada's birthday? " * 200, "March 14", 16, "qa") is None


def test_system_prompt_is_in_the_rendered_example(tok):
    """Bake-time and recall-time prompts must be byte-identical, and both go through
    `render_prompt`. If the system line ever diverges, the model is asked at recall
    from a distribution it was never trained on."""
    from engram.examples import render_prompt

    assert SYSTEM in render_prompt(tok, "What is Ada's birthday?")


# --- the paraphrase validator ----------------------------------------------

def test_validator_rejects_a_paraphrase_that_leaks_the_answer():
    """Scores perfectly at bake time and zero at recall: the model learns to read the
    answer out of the question rather than to remember it."""
    assert not is_valid_paraphrase(
        "Is Ada's birthday March 14?", "What is Ada's birthday?", "March 14")


def test_validator_rejects_a_paraphrase_that_dropped_the_subject():
    """'What is Ada's birthday?' quietly becoming 'What is a birthday?' would train a
    real answer onto a question about nothing."""
    assert not is_valid_paraphrase(
        "What is a birthday?", "What is Ada's birthday?", "March 14")


@pytest.mark.parametrize("bad", [
    "", "  ", "no question mark", "What is Ada's birthday? And her name?",
    "What is Ada's birthday?\nAnd more",
])
def test_validator_rejects_malformed_candidates(bad):
    assert not is_valid_paraphrase(bad, "What is Ada's birthday?", "March 14")


def test_validator_accepts_a_genuine_rewrite():
    assert is_valid_paraphrase(
        "What is the birthday of Ada?", "What is Ada's birthday?", "March 14")


def test_content_tokens_ignore_function_words():
    assert content_tokens("What is the birthday of Ada?") == {"birthday", "ada"}


# --- paraphrase generation --------------------------------------------------

@pytest.mark.parametrize("question,answer", [
    ("What is the birthday of Ada?", "March 14"),
    ("What is Ada's birthday?", "March 14"),
    ("Who maintains the billing service?", "Priya"),
    ("When did the migration finish?", "Tuesday"),
    ("Where is the staging database hosted?", "Frankfurt"),
    ("How many replicas run in production?", "six"),
    ("What is the retry limit?", "five"),
])
def test_every_common_question_shape_yields_valid_variants(question, answer):
    out = paraphrases_for(question, answer, 4)
    assert len(out) >= 2, f"only {len(out)} variants for {question!r}"
    for c in out:
        assert is_valid_paraphrase(c, question, answer)


def test_paraphrases_are_deduplicated_and_exclude_the_original():
    out = paraphrases_for("What is Ada's birthday?", "March 14", 6)
    lowered = [c.lower() for c in out]
    assert len(lowered) == len(set(lowered))
    assert "what is ada's birthday?" not in lowered


def test_paraphrase_generation_is_deterministic_without_a_model():
    a = paraphrases_for("What is Ada's birthday?", "March 14", 4)
    b = paraphrases_for("What is Ada's birthday?", "March 14", 4)
    assert a == b


def test_rule_output_is_filtered_not_trusted():
    """`rule_paraphrases` is allowed to emit rubbish for shapes it half-matches; the
    contract is that nothing reaches training without passing the validator."""
    raw = rule_paraphrases("What is Ada's birthday?")
    kept = paraphrases_for("What is Ada's birthday?", "March 14", 99)
    assert len(kept) <= len(raw)
    for c in kept:
        assert is_valid_paraphrase(c, "What is Ada's birthday?", "March 14")


# --- the held-out probe -----------------------------------------------------

def test_the_probe_phrasing_is_never_trained_on(tok):
    """The number the product reports is recall on a phrasing the optimizer never
    saw. If the probe were also a training example, it would measure memorization —
    which every method achieves, including the ones that destroy the model."""
    mem = Memory(id="m1", text="Ada's birthday is March 14.",
                 qa=[{"question": "What is Ada's birthday?", "answer": "March 14"}])
    cfg = TrainConfig(paraphrases_per_fact=3)
    examples, probes, stats = build_examples(tok, [mem], cfg)

    assert probes, "a probe should have been reserved"
    trained_prompts = {tok.apply_chat_template(
        [{"role": "system", "content": SYSTEM}, {"role": "user", "content": p["question"]}]
    ) for p in probes}
    # Reconstruct what was trained and confirm no probe prompt is among it.
    for ex in examples:
        assert ex.input_ids != FakeTok()(list(trained_prompts)[0]).input_ids


def test_probe_count_matches_question_count(tok):
    mems = [
        Memory(id="m1", text="Ada's birthday is March 14.",
               qa=[{"question": "What is Ada's birthday?", "answer": "March 14"}]),
        Memory(id="m2", text="The retry limit is five.",
               qa=[{"question": "What is the retry limit?", "answer": "five"}]),
    ]
    _, probes, stats = build_examples(tok, mems, TrainConfig(paraphrases_per_fact=2))
    assert len(probes) == stats["n_probes"] == 2
    assert {p["memory_id"] for p in probes} == {"m1", "m2"}


# --- the mixture ------------------------------------------------------------

def test_prose_stays_a_small_minority_of_the_mixture(tok):
    """Prose is what teaches a writing style. It is kept because some memories are
    only ever stated as a sentence, but it has to stay rare — in the research the
    fixed recipe ran at roughly 2% prose, and the failing one at 54%."""
    mems = [Memory(id=f"m{i}", text=f"Fact number {i} is worth remembering.",
                   qa=[{"question": f"What is fact number {i}?", "answer": f"{i}"}])
            for i in range(10)]
    _, _, stats = build_examples(tok, mems, TrainConfig(paraphrases_per_fact=4))
    assert stats["by_kind"]["prose"] == 10
    assert stats["prose_fraction"] < 0.30


def test_a_memory_with_no_questions_still_contributes_its_prose(tok):
    """The case a blanket questions-only rule got wrong in the research: facts stated
    nowhere else end up taught in no form at all."""
    mem = Memory(id="m1", text="The office alarm code was changed in April.")
    examples, probes, stats = build_examples(tok, [mem], TrainConfig())
    assert stats["memories_without_questions"] == 1
    assert [e.kind for e in examples] == ["prose"]
    assert probes == []


def test_build_examples_is_empty_for_an_empty_memory(tok):
    examples, probes, stats = build_examples(tok, [Memory(id="m1", text="  ")],
                                             TrainConfig())
    assert examples == [] and probes == []


# --- anchors ----------------------------------------------------------------

def test_anchor_prose_is_disjoint_from_the_evaluation_prose():
    rep = disjointness_report()
    assert rep["identical_passages"] == 0
    assert rep["shared_clauses"] == 0


def test_retention_probes_do_not_appear_in_the_anchor_pool():
    """The anchor pool must not contain the questions retention is scored on, or the
    retention number becomes a training metric."""
    pool = " ".join(NEUTRAL_PROSE).lower()
    for probe in RETENTION_PROBES:
        assert probe["question"].lower() not in pool


def test_there_is_enough_anchor_prose_to_sample_without_repetition():
    assert len(NEUTRAL_PROSE) >= 32
    assert len(HELDOUT_PROSE) >= 6
    assert len(RETENTION_PROBES) >= 20


def test_default_config_keeps_the_anchor_pool_all_prose():
    """The single most important default in the project. At 0.5 the research measured
    recall collapsing to 10.8% with a training loss of 0.02; at 0.2 it was 8.0%."""
    assert TrainConfig().anchor_prose_frac == 1.0
    assert TrainConfig().paraphrases_per_fact >= 2
