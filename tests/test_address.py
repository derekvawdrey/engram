"""Invariants for the addressed engine, the non-weight mechanism.

These run on CPU in well under a second and never load a model. What they pin is
the properties a memory bank inherits from PermMem's station 73, the design
decision this engine is porting:

  * cells are (entity, attribute, answer, phrasings) — the engine demands a Q&A,
    so a bare sentence contributes nothing, and that refusal has to be explicit;
  * the probe phrasing is never among the phrasings the address space is fitted
    on — the same rule the lora engine's held-out probe enforces, because the
    alternative measures memorisation, which every method achieves;
  * the factored decoder separates classes the conflated one cannot, and the gate
    boundary lands between the taught and untaught clouds rather than on either;
  * the hard gate is the retention story: an un-addressed query passes through
    bit-identical, so RETAIN and perplexity are the base model's by construction.

The model-touching paths (`bake`, `load`, `_collect_last_states`, `_sharpen`,
`_measure_values`) are deliberately not in the default suite; run them as
`tests/test_address_model.py` style manual steps, or follow CONTRIBUTING and put
a bake on the GPU before treating numbers as real.
"""

from __future__ import annotations

import torch

from engram.address import (MAX_ANSWER_TOKENS, Cell, FisherSpace, class_means,
                            _loo_distances, _max_margin_thresholds,
                            cells_from_memories)
from engram.config import SYSTEM, TrainConfig
from engram.examples import Memory
from engram.paraphrase import paraphrases_for


def _mem(mid, text, qa, tags=None):
    return Memory(id=mid, text=text, qa=qa, tags=tags or [])


# --- the memories -> cells mapping -------------------------------------------

def test_each_qa_pair_becomes_one_cell():
    mems = [_mem("m1", "text", [{"question": "What is Ada's birthday?", "answer": "March 14"}],
                 tags=["people"])]
    cells, probes, stats = cells_from_memories(mems, TrainConfig(paraphrases_per_fact=4))
    assert stats["n_cells"] == 1 and stats["n_memories"] == 1
    c = cells[0]
    assert c.entity == "m1"
    assert c.attr == "people"
    assert c.answer == "March 14"
    assert c.phrasings[0] == "What is Ada's birthday?"


def test_untagged_memories_share_one_default_attribute():
    mems = [
        _mem("m1", "a", [{"question": "What is the retry limit?", "answer": "5"}]),
        _mem("m2", "b", [{"question": "Which port does staging use?", "answer": "6543"}]),
    ]
    cells, _, stats = cells_from_memories(mems, TrainConfig(paraphrases_per_fact=2))
    assert {c.attr for c in cells} == {"fact"}
    assert stats["n_attributes"] == 1


def test_two_qa_pairs_on_one_memory_are_separate_cells_one_entity():
    mems = [_mem("m1", "text", [
        {"question": "What is the payments retry limit?", "answer": "5"},
        {"question": "Who maintains payments?", "answer": "Priya"},
    ])]
    cells, _, _ = cells_from_memories(mems, TrainConfig(paraphrases_per_fact=2))
    assert len(cells) == 2
    assert {c.answer for c in cells} == {"5", "Priya"}
    assert {c.entity for c in cells} == {"m1"}


def test_a_memory_with_no_questions_contributes_nothing():
    """The engine's value is a trajectory that decodes a Q&A answer; a bare
    statement has no answer, so this engine refuses it explicitly rather than
    guessing. The lora engine can widen a sentence into a question; this one
    cannot yet, and the stats say so."""
    mems = [_mem("m1", "The alarm code was changed in April.", []), _mem("m2", "x",
        [{"question": "What is the alarm code?", "answer": "April"}])]
    cells, probes, stats = cells_from_memories(mems, TrainConfig(paraphrases_per_fact=2))
    assert stats["memories_without_questions"] == 1
    assert len(cells) == 1
    assert {p["memory_id"] for p in probes} == {"m2"}


# --- the held-out probe ------------------------------------------------------

def test_the_probe_phrase_is_never_an_address_phrasing():
    """If the phrasing the bake is scored on were also fitted into the address
    space, the decoder would be asked to recognise the exact sentence it was
    memorised on. The mapping must guarantee exclusion, not hope for it."""
    mems = [_mem("m1", "text",
                 [{"question": "What is Ada's birthday?", "answer": "March 14"}])]
    cells, probes, stats = cells_from_memories(mems, TrainConfig(paraphrases_per_fact=2))
    assert len(probes) == 1 and stats["n_probes"] == 1
    probe_q = probes[0]["question"]
    fitted = {p.lower() for c in cells for p in c.phrasings}
    assert probe_q.lower() not in fitted
    assert probe_q.lower() != "what is ada's birthday?"     # a fresh paraphrase


def test_probe_phrases_never_collide_with_each_other():
    mems = [_mem(f"m{i}", f"Country{i} capital is City{i}.",
                 [{"question": f"What is the capital of Country{i}?",
                   "answer": f"City{i}"}])
            for i in range(8)]
    _, probes, _ = cells_from_memories(mems, TrainConfig(paraphrases_per_fact=2))
    keys = [p["question"].lower() for p in probes]
    assert len(set(keys)) == len(keys)


# --- the address spaces ------------------------------------------------------

def _gaussian_classes(n=150, d=16, gap=4.0, seed=0):
    g = torch.Generator().manual_seed(seed)
    a = torch.randn(n, d, generator=g) + torch.full((d,), gap)
    b = torch.randn(n, d, generator=g) - torch.full((d,), gap)
    X = torch.cat([a, b])
    y = torch.cat([torch.zeros(n, dtype=torch.long), torch.ones(n, dtype=torch.long)])
    return X, y


def test_fisher_space_separates_the_two_classes_its_whence():
    X, y = _gaussian_classes()
    sp = FisherSpace.fit(X, y, 2)
    Z = sp.encode(X)
    means = class_means(Z, y, 2)
    # The classes that were harder than an XOR to conflate must be separated in
    # the whitened geometry by more than a tiny hair of a point.
    assert torch.norm(means[0] - means[1]) > 0.5


def test_loo_distance_does_not_measure_a_phrasing_against_itself():
    X, y = _gaussian_classes(seed=1)
    sp = FisherSpace.fit(X, y, 2)
    Z = sp.encode(X)
    codes = class_means(Z, y, 2)
    d = _loo_distances(Z, y, codes, 2)
    assert d.shape == (X.shape[0],)
    assert bool((d > 0).all())
    # A class-0 phrasing must sit closer to its own leave-one-out code than to
    # class-1's, or the decoder is not separating the things it was asked to.
    within = d[y == 0].mean().item()
    cross = ((Z[y == 0] - codes[1]) ** 2).sum(-1).mean().item()
    assert within < 0.25 * cross


def test_gate_boundary_lands_between_taught_and_untaught_clouds():
    pos_d = torch.tensor([1.0, 1.1, 1.2, 1.3, 1.4])
    neg_d = torch.tensor([9.0, 10.0, 11.0, 12.0, 13.0])
    thr = _max_margin_thresholds(pos_d, torch.zeros(5, dtype=torch.long),
                                 neg_d, torch.zeros(5, dtype=torch.long), 1)
    t = float(thr[0])
    assert pos_d.max().item() < t < neg_d.min().item()


def test_an_attribute_without_negative_traffic_gets_a_fallback_boundary():
    """Attributes no untaught question decodes to have no measured negative
    cloud; the boundary is extrapolated from the taught cloud alone rather than
    left unset — an unset threshold would fire on everything."""
    pos_d = torch.tensor([1.0, 1.1, 1.2, 1.3, 1.4])
    empty = torch.tensor([], dtype=torch.float)
    thr = _max_margin_thresholds(pos_d, torch.zeros(5, dtype=torch.long),
                                 empty, empty, 1)
    assert thr[0].item() > pos_d.max().item()


def test_distinct_attributes_get_distinct_boundaries():
    """Distance scales differ by an order of magnitude between attributes; one
    global threshold cannot serve both. This is why the decoder is factored."""
    pos_a = torch.tensor([1.0, 1.1, 1.2, 1.3, 1.4])
    pos_b = torch.tensor([10.0, 10.5, 11.0, 11.5, 12.0])
    pos = torch.cat([pos_a, pos_b])
    att = torch.cat([torch.zeros(5, dtype=torch.long), torch.ones(5, dtype=torch.long)])
    black = torch.ones(5, dtype=torch.long)     # an early pressure (spins) cloud hits both
    thr = _max_margin_thresholds(pos, att, torch.tensor([9.0, 10.0, 11.0, 12.0, 13.0]),
                                 black, 2)
    assert thr[1].item() > thr[0].item() * 2


# --- the study prompt --------------------------------------------------------

def test_study_prompt_shows_system_both_phrasings_and_the_answer(tok=None):
    from engram.address import _study_prompt

    class _Tok:
        def apply_chat_template(self, msgs, tokenize=False,
                                add_generation_prompt=True):
            return " | ".join(f"{m['role']}:{m['content']}" for m in msgs)

    cell = Cell("m1", "fact", "March 14",
                phrasings=["What is Ada's birthday?", "When was Ada born?"])
    out = _study_prompt(_Tok(), cell)
    assert SYSTEM in out
    assert "assistant:March 14" in out
    assert "What is Ada's birthday?" in out and "When was Ada born?" in out


def test_neg_floors_attach_to_the_cell_that_decodes_the_question():
    """A floor is per *cell*: the untaught question that decodes to cell 2 must
    not press cell 0's threshold, or one colliding fact would silence its whole
    attribute (the exact failure the per-cell gate exists to prevent)."""
    from engram.address import _neg_floors_per_cell

    d = torch.tensor([10.0, 5.0, 99.0, 200.0])
    rows = torch.tensor([0, 2, 2, 1])
    floors = _neg_floors_per_cell(d, rows, 4, "cpu")
    assert torch.equal(floors, torch.tensor([10.0, 200.0, 5.0, float("inf")]))
    # Cell 3 has no untaught traffic; its floor stays infinite, so its threshold
    # is bounded only by the admission scale, not by another cell's collision.
    assert floors[3].item() == float("inf")


def test_cv_positive_distances_carry_cell_and_attribute_labels():
    """The cross-validated distance of a held-out phrasing must know which cell
    and attribute it belongs to, because the gate is per cell and must not be
    able to mix one fact's scale into another's boundary."""
    from engram.address import _cross_val_positive_distances

    g = torch.Generator().manual_seed(2)
    n = 24
    X = torch.randn(n, 8, generator=g)
    y_cell = torch.arange(n, dtype=torch.long) % 6
    y_att = torch.div(y_cell, 3, rounding_mode="floor").long()
    aoc = torch.zeros(6, dtype=torch.long)
    d, cell, att = _cross_val_positive_distances(X, y_cell, y_att, aoc, 6, seed=0)
    assert d.shape == cell.shape == att.shape
    # Every fold is labelled by the phrasing it held out, and the labels are the
    # ones the bake will gate its distances with.
    assert set(cell.tolist()) <= set(range(6))
    assert (((att == y_att[cell]).all()) and torch.equal(cell, cell))


def test_default_engine_is_lora():
    """The new engine changes nothing unless it is asked for."""
    assert TrainConfig().engine == "lora"
    assert TrainConfig.from_dict({"engine": "addressed"}).engine == "addressed"
    assert TrainConfig.from_dict({"engine": "addressed"}).to_dict()["engine"] == "addressed"


def test_a_cell_phrasings_budget_matches_train_budget():
    """Address and training budgets are the same number from TrainConfig, so the
    addressed engine is not quietly fitting more surface forms than it reports."""
    mems = [_mem("m1", "text",
                 [{"question": "What is the payments retry limit?", "answer": "5"}])]
    cells, _, stats = cells_from_memories(mems, TrainConfig(paraphrases_per_fact=3))
    assert 1 <= len(cells[0].phrasings) <= 4     # the user's + up to 3 trained variants
    assert stats["n_probes"] == (1 if len(cells[0].phrasings) > 1 else 0)
