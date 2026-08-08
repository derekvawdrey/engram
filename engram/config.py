"""Configuration for Engram.

The defaults here are not arbitrary. Every one of them is the setting that came out
of the station 35 result described in `docs/WHY_IT_WORKS.md`, and the ones marked
LOAD-BEARING are the ones that stop working if you change them.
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
    that scored 91.2% recall on invented facts with retention *above* the untouched
    model's, and moving it is how you lose that.
    """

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
        return d

    @classmethod
    def from_dict(cls, d: dict) -> "TrainConfig":
        d = dict(d or {})
        if "targets" in d:
            d["targets"] = tuple(d["targets"])
        known = {f for f in cls.__dataclass_fields__}
        return cls(**{k: v for k, v in d.items() if k in known})


def ensure_dirs() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    ADAPTER_DIR.mkdir(parents=True, exist_ok=True)
