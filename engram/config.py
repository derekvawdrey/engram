"""Configuration for Engram.

The defaults here are not arbitrary. Every one of them is the setting that came out
of the station 53 result described in `docs/WHY_IT_WORKS.md`, and the ones marked
LOAD-BEARING are the ones that stop working if you change them.

Station 53's hyperparameters are byte-identical to station 35's, which is the point of
it: the 8pp of recall it added came from teaching facts in the shapes they get asked in,
not from any setting below. That work is in `engram/widen.py`, and `widen` is the only
knob here that came from it.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field, asdict
from pathlib import Path

BASE_MODEL = os.environ.get("ENGRAM_MODEL", "LiquidAI/LFM2.5-1.2B-Instruct")

DATA_DIR = Path(os.environ.get("ENGRAM_DATA", Path.home() / ".engram")).expanduser()
DB_PATH = DATA_DIR / "engram.db"
ADAPTER_DIR = DATA_DIR / "adapters"

# The system line the model is prompted with, at bake time and at recall time. It has
# to be byte-identical in both places: the model is being taught to answer questions
# that begin exactly this way, so a different system prompt at recall is a different
# distribution from the one that was trained.
SYSTEM = (
    "Answer the question from your own knowledge. "
    "Reply with only the answer: a name, a number, or a short phrase. "
    "Do not explain and do not write a sentence."
)

MAX_NEW_TOKENS = 32


@dataclass
class TrainConfig:
    """Hyperparameters for a bake.

    Anything you can safely tune is marked as such. The rest reproduces the recipe
    that scored 99.2% recall on invented facts with retention *above* the untouched
    model's, and moving it is how you lose that.

    `engine` picks which mechanism the bake writes with. `"lora"` is the research
    recipe below. `"addressed"` is a second, independent mechanism — the
    address-decoded memory bank ported from PermMem's station 73 — that never touches
    the weights at all and has its own hyperparameters, which live in
    `engram/address.py` and are recorded next to the recipe's in the bake row.
    """

    # --- which mechanism writes the memory ----------------------------------
    engine: str = "lora"     # "lora" | "addressed"; the addressed buffer is read at bake

    # --- the adapter (safe to tune) ---------------------------------------
    rank: int = 32
    alpha: int = 64
    dropout: float = 0.0
    lr: float = 1e-4
    epochs: int = 2
    batch_size: int = 8
    max_len: int = 512

    # What the model actually learns from is optimizer *steps*, not epochs, and the
    # research recipe's "2 epochs" was 2 epochs over 18,037 examples — about 4,500
    # steps. A personal store of eight memories is 48 examples, which is 12 steps, and
    # 12 steps of a warming-up schedule teaches nothing: measured, recall came out at
    # 25% and retention fell 16.7pp, which is the worst of both worlds.
    #
    # So `epochs` is a floor and this is the real control: passes are added until the
    # run is at least this long. Large stores are unaffected because they exceed it on
    # `epochs` alone.
    min_steps: int = 400
    # Attention *and* FFN projections. Restricting to attention alone measurably
    # reduces how much a small adapter can hold.
    targets: tuple[str, ...] = (
        "q_proj", "k_proj", "v_proj", "out_proj", "w1", "w2", "w3",
    )

    # --- LOAD-BEARING: how many ways each fact is asked -------------------
    # A fact taught through one phrasing can be satisfied by memorizing a surface
    # form; the question you actually ask later is a different surface form. Several
    # phrasings make the entity-relation association the cheapest thing to learn.
    # Measured: 2 epochs x 5 phrasings reached 93.4% recall where 9 epochs x 1
    # phrasing reached 54.5%, at the same number of optimizer steps.
    paraphrases_per_fact: int = 4

    # --- LOAD-BEARING: the shapes a fact is taught in ---------------------
    # Paraphrasing restates a question; it cannot turn one around, and it cannot invent
    # a question for a memory that has none. Those two gaps are where the research lost
    # most of the recall it was missing: facts stated only in prose scored 0.75 and 0.90
    # against 1.00 for everything with a question form, and a fact taught in one
    # direction was answered with the other direction's value every time.
    #
    # `widen` synthesizes the missing shapes from the memories themselves. Measured on
    # the research benchmark, with no other change at all: FICT 91.2% -> 99.2%, FACT
    # 81.3% -> 100.0%, retention 78.5% -> 81.3%, perplexity 44.82 -> 44.27. See
    # `engram/widen.py`.
    widen: bool = True
    # Which holes to fill: "prose" (a memory with no questions), "inverse" (the
    # untaught direction), "bridge" (the row reached through another of its columns).
    # Mirrors the per-family switches on `permmem.secfeatures.augment`.
    widen_families: tuple[str, ...] = ("prose", "inverse", "bridge")

    # --- LOAD-BEARING: replay -------------------------------------------
    # How many general-knowledge replay examples to mix in, as a multiple of the
    # question examples built from your memories. Their labels are the base model's
    # own answers, generated at bake time, so replay cannot teach anything new.
    #
    # It exists because of the small-N failure. With a dozen memories, every training
    # example says "when asked a question, the answer is one of these twelve things",
    # and the model learns exactly that. Measured on eight facts with replay off:
    # recall 100%, and general knowledge collapsed — "Who wrote the play Hamlet?"
    # came back with an invented engineer's name. Prose anchors never saw it, because
    # perplexity improved the whole time.
    #
    # "Question examples" counts widened ones too. It has to: they are more of the same
    # signal. Counting only the user's questions cost 12.5pp of retention on an
    # eight-memory store, measured, and perplexity again improved throughout.
    replay_ratio: float = 2.0
    max_replay: int = 400

    # --- LOAD-BEARING: the retention term ---------------------------------
    # KL from the adapted model to the same model with the adapter switched off,
    # computed on neutral prose. This is the term that keeps general fluency intact
    # while the weights are being written to.
    anchor_weight: float = 10.0
    anchor_every: int = 2          # every Nth optimizer step
    anchor_batch_size: int = 4

    # --- LOAD-BEARING, AND THE ONE PEOPLE GET WRONG -----------------------
    # Fraction of each anchor batch that is neutral *prose* rather than
    # question-shaped. Keep this at 1.0.
    #
    # The KL term says "on this text, behave as the model did before it learned
    # anything". On prose that is exactly the property you want to preserve. On a
    # question it means "do not answer this", and the model generalizes that to the
    # questions you *do* want answered. Measured: at 0.5 recall collapsed to 10.8%
    # with a training loss of 0.02 — the model had memorized every fact and would not
    # say any of them. At 0.2 it was still 8.0%. This is a cliff, not a dial.
    anchor_prose_frac: float = 1.0

    seed: int = 0

    def to_dict(self) -> dict:
        d = asdict(self)
        d["targets"] = list(self.targets)
        d["widen_families"] = list(self.widen_families)
        return d

    @classmethod
    def from_dict(cls, d: dict) -> "TrainConfig":
        d = dict(d or {})
        for key in ("targets", "widen_families"):
            if key in d:
                d[key] = tuple(d[key])
        known = {f for f in cls.__dataclass_fields__}
        return cls(**{k: v for k, v in d.items() if k in known})


def ensure_dirs() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    ADAPTER_DIR.mkdir(parents=True, exist_ok=True)
