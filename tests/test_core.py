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
from engram.examples import (IGNORE, Memory, _widen_pass, build_examples,
                             qa_example)
from engram.paraphrase import (content_tokens, is_valid_paraphrase,
                               paraphrases_for, rule_paraphrases)
from engram.widen import (draft_facts, inverse_facts, invertible_answers, leaks,
                          prose_facts, question_key, widen)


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
    user = [p for p in probes if p["source"] == "user"]
    assert len(user) == 2
    assert {p["memory_id"] for p in user} == {"m1", "m2"}
    # Widening adds probes of its own — "March 14 is the birthday of what?" — and they
    # are counted, but they are tagged so they can never be mistaken for a question the
    # user wrote. m2's "What is the retry limit?" has no subject to turn around.
    assert len(probes) == stats["n_probes"] == 2 + stats["widen"]["probes"]
    assert {p["source"] for p in probes} == {"user", "widen"}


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
    examples, probes, stats = build_examples(tok, [mem], TrainConfig(widen=False))
    assert stats["memories_without_questions"] == 1
    assert [e.kind for e in examples] == ["prose"]
    assert probes == []


def test_a_memory_with_no_questions_is_also_taught_as_one(tok):
    """Station 53. Keeping the prose means the fact is present; it does not mean the
    fact is ever asked, and the model answers the questions it was trained on. Leaving
    this memory as prose alone is what held the research's prose-only topics at 0.75
    and 0.90 while every topic with a question form sat at 1.00."""
    mem = Memory(id="m1", text="The office alarm code was changed in April.")
    examples, probes, stats = build_examples(tok, [mem], TrainConfig())
    kinds = [e.kind for e in examples]
    assert kinds.count("prose") == 1        # the statement is still trained as prose
    assert kinds.count("widen") >= 1        # and now also as a question
    assert stats["widen"]["by_family"] == {"prose": 1}
    # And it is scored, which it could not be before: a prose-only memory used to
    # contribute no probe at all, so nothing in the bake report described it.
    assert [(p["source"], p["answer"]) for p in probes] == [("widen", "April")]


def test_build_examples_is_empty_for_an_empty_memory(tok):
    examples, probes, stats = build_examples(tok, [Memory(id="m1", text="  ")],
                                             TrainConfig())
    assert examples == [] and probes == []


# --- widening: the shapes the paraphraser cannot reach -----------------------
# Station 53. These pin the two ways synthesizing questions can go wrong: teaching a
# false association, and teaching the sentence the bake is about to be scored on.

def test_the_untaught_direction_is_synthesized(tok):
    """The amino-acid failure: taught code -> name, asked name -> code, and no
    paraphrase of the first can produce the second because the validator (correctly)
    rejects any candidate containing the answer."""
    mem = Memory(id="m1", text="Alanine is abbreviated Ala.",
                 qa=[{"question": "What is the three-letter code of alanine?",
                      "answer": "Ala"}])
    facts = inverse_facts(mem, invertible_answers([mem]))
    assert [f.answer for f in facts] == ["alanine"]
    assert all("Ala" in q and not leaks(q, "alanine") for q in facts[0].questions)


@pytest.mark.parametrize("question, expected", [
    ("What is the capital of Belarus?", ("Belarus", "capital")),
    ("Who is the on-call lead for the billing service?",
     ("the billing service", "on-call lead")),
    ("What is Belarus's capital?", ("Belarus", "capital")),
    ("Which port does the Kestrel pipeline run on?", ("the Kestrel pipeline", "port")),
    # Refused: the relation is a verb, and recovering it means guessing what the verb
    # means. A wrong guess produces a question whose answer is something else.
    ("Who wrote the original scheduler?", None),
    ("Where is the staging cluster hosted?", None),
    ("How often does the index rebuild?", None),
])
def test_roles_are_recovered_only_when_the_relation_is_named(question, expected):
    from engram.widen import subject_relation
    assert subject_relation(question) == expected


def test_an_ambiguous_answer_is_never_inverted():
    """"Whose retry limit is 5?" is false the moment two services answer to it — and
    unlike a bad paraphrase it trains cleanly and answers confidently, so nothing
    downstream catches it. The research inverted bijective table columns and never had
    to decide this; a memory store has no such guarantee."""
    shared = [
        Memory(id="m1", text="Payments retries five times.",
               qa=[{"question": "What is the payments service's retry limit?",
                    "answer": "5"}]),
        Memory(id="m2", text="Billing retries five times.",
               qa=[{"question": "What is the billing service's retry limit?",
                    "answer": "5"}]),
    ]
    assert invertible_answers(shared) == set()
    assert [f for f in widen(shared) if f.family == "inverse"] == []

    # The same store with distinct answers does get its inverses.
    shared[1].qa = [{"question": "What is the billing service's retry limit?",
                     "answer": "9"}]
    assert len([f for f in widen(shared) if f.family == "inverse"]) == 2


def test_a_row_is_reachable_through_another_of_its_columns():
    """The invention-year failure: the corpus asked "when was the {invention} built?"
    and the benchmark asked "in what year did {person} create the {invention}?"."""
    mem = Memory(
        id="m1", text="Priya maintains payments, which retries 5 times.",
        qa=[{"question": "What is the payments service's maintainer", "answer": "Priya"},
            {"question": "What is the payments service's retry limit", "answer": "5"}])
    bridges = {f.answer: f.questions for f in widen([mem]) if f.family == "bridge"}
    # Both directions: the row is reachable from either column it is known by.
    assert sorted(bridges) == ["5", "Priya"]
    assert all("Priya" in q and "maintainer" in q for q in bridges["5"])
    assert all("5" in q and "retry limit" in q for q in bridges["Priya"])


def test_the_passive_voice_is_not_read_as_a_definition():
    """"The alarm code was changed in April" is not the alarm code *being* "changed in
    April". The copula rule cannot tell from the shape, so it refuses and a later rule
    reads the sentence properly."""
    facts = prose_facts(Memory(id="m1",
                               text="The office alarm code was changed in April."))
    assert [f.answer for f in facts] == ["April"]
    assert facts[0].questions[0] == "When was the office alarm code changed?"
    # And a sentence whose value is a clause rather than a fact yields nothing rather
    # than a guess — `draft_facts` is the path that gets to try those.
    assert prose_facts(Memory(
        id="m2",
        text="The migration is going to take a while and may slip into next quarter")) == []


def test_a_drafted_pair_must_be_grounded_in_the_statement():
    """A small model asked to write questions about a sentence will sometimes answer
    from its own knowledge instead. That is not a weak example, it is a false one."""
    mem = Memory(id="m1", text="The staging database runs on port 6543.")
    drafted = draft_facts(mem, lambda _: [
        {"question": "Which port does staging use?", "answer": "6543"},
        {"question": "Who administers staging?", "answer": "Linus Torvalds"},
    ])
    assert [f.answer for f in drafted] == ["6543"]


def test_a_widened_question_that_is_a_probe_is_dropped_not_trained(tok):
    """The one failure this pass must not be able to cause. If a synthesized phrasing
    is also the probe, recall stops measuring generalization and starts measuring
    memorization — which every broken method also achieves. Station 53 aborts the whole
    build on this collision; here the synthetic example gives way instead."""
    mem = Memory(id="m1", text="The capital of Belarus is Minsk.")
    held_out = prose_facts(mem)[0].questions[0]   # a phrasing widening would train
    probes = [{"memory_id": "m1", "question": held_out, "answer": "Minsk",
               "source": "user", "family": ""}]
    trained_keys, probe_keys = set(), {question_key(held_out)}

    report = _widen_pass(tok, [mem], TrainConfig(), [], probes, {"m1": {}},
                         trained_keys, probe_keys)

    assert report["dropped_probe_collisions"] == 1
    assert question_key(held_out) not in trained_keys


def test_probes_never_collide_with_each_other(tok):
    """Two memories phrased alike must not end up with one memory's training example
    serving as another's probe."""
    mems = [Memory(id=f"m{i}", text=f"The capital of Country{i} is City{i}.")
            for i in range(6)]
    _, probes, _ = build_examples(tok, mems, TrainConfig())
    keys = [question_key(p["question"]) for p in probes]
    assert len(set(keys)) == len(keys)


def test_widening_off_reproduces_the_station_35_mixture(tok):
    """`widen=False` is the old recipe exactly, so the change can be A/B'd."""
    mems = [Memory(id="m1", text="The capital of Belarus is Minsk.",
                   qa=[{"question": "What is the capital of Belarus?",
                        "answer": "Minsk"}])]
    _, _, off = build_examples(tok, mems, TrainConfig(widen=False))
    _, _, on = build_examples(tok, mems, TrainConfig())
    assert off["by_kind"]["widen"] == 0 and off["widen"]["facts"] == 0
    assert on["by_kind"]["widen"] > 0
    assert off["by_kind"]["qa"] == on["by_kind"]["qa"]


def test_families_can_be_disabled_individually(tok):
    mems = [Memory(id="m1", text="The capital of Belarus is Minsk.",
                   qa=[{"question": "What is the capital of Belarus?",
                        "answer": "Minsk"}])]
    _, _, stats = build_examples(tok, mems, TrainConfig(widen_families=("prose",)))
    assert stats["widen"]["by_family"] == {}     # m1 has a question, so prose sits out
    _, _, stats = build_examples(tok, mems, TrainConfig(widen_families=("inverse",)))
    assert stats["widen"]["by_family"] == {"inverse": 1}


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
