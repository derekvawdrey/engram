"""Loading the model, answering from it, and proving nothing was in the context.

The claim Engram makes is that a memory lives in the weights. That claim is only worth
anything if it is enforced rather than asserted, so `answer()` builds its prompt from
a fixed system line and the question — nothing else — and `assert_closed_book()`
checks every rendered prompt against the stored memory text before generation. If a
memory's own words appear in a prompt, the answer is retrieval wearing a costume, and
the call raises instead of returning it.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import torch

from .anchors import HELDOUT_PROSE, RETENTION_PROBES
from .config import BASE_MODEL, MAX_NEW_TOKENS, SYSTEM
from .examples import render_prompt


class ClosedBookViolation(RuntimeError):
    """Raised when knowledge reached the context window. Never caught internally."""


def device() -> str:
    return "cuda" if torch.cuda.is_available() else "cpu"


def load_base(model_id: str = BASE_MODEL, dev: str | None = None):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    dev = dev or device()
    tok = AutoTokenizer.from_pretrained(model_id)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        model_id, dtype=torch.bfloat16, device_map=dev
    )
    model.eval()
    return model, tok


def load_with_adapter(adapter_path: str | Path, model_id: str = BASE_MODEL,
                      dev: str | None = None):
    """The base model with a baked adapter merged into its weights.

    After `merge_and_unload` there is no adapter left at inference — the memory is in
    the same tensors as everything else the model knows. That is what makes a bake
    shippable as a single set of weights rather than as a model plus a sidecar.
    """
    from peft import PeftModel

    model, tok = load_base(model_id, dev)
    model = PeftModel.from_pretrained(model, str(adapter_path))
    model = model.merge_and_unload()
    model.eval()
    return model, tok


def load_bake(bake: dict):
    """The recall-time model for a bake row, whichever engine made the artifact.

    A lora bake is merged into the base weights; an addressed bake is a memory
    grafted onto the frozen base. Both can be handed to `answer` and `measure`
    unchanged, which is why the two engines share the BakeResult shape.
    """
    if (bake.get("config") or {}).get("engine") == "addressed":
        from . import address

        return address.load(bake.get("adapter_path", ""))
    return load_with_adapter(bake.get("adapter_path", ""))


def assert_closed_book(prompts: list[str], memory_texts: list[str]) -> str:
    """Fail if any stored memory's wording appears in a prompt. Returns a digest.

    Compared against the memories themselves rather than a keyword heuristic. Short
    memories are skipped for the substring test because a six-word note can legitimately
    share wording with a question about it; anything long enough to carry the answer is
    checked in full and by clause.
    """
    joined = "\n".join(prompts).lower()
    for text in memory_texts:
        t = (text or "").strip().lower()
        if len(t) > 40 and t in joined:
            raise ClosedBookViolation(
                f"a stored memory appeared in a prompt: {t[:80]!r}"
            )
        for clause in t.replace(";", ".").split("."):
            c = clause.strip()
            if len(c) > 40 and c in joined:
                raise ClosedBookViolation(
                    f"a stored memory's clause appeared in a prompt: {c[:80]!r}"
                )
    return hashlib.sha256(joined.encode()).hexdigest()[:16]


@torch.no_grad()
def answer(model, tok, questions: list[str], memory_texts: list[str] | None = None,
           max_new_tokens: int = MAX_NEW_TOKENS, batch_size: int = 16,
           dev: str | None = None) -> list[str]:
    """Ask the model, closed book. One system line, one question, no context."""
    dev = dev or device()
    prompts = [render_prompt(tok, q) for q in questions]
    if memory_texts is not None:
        assert_closed_book(prompts, memory_texts)

    out: list[str] = []
    for i in range(0, len(prompts), batch_size):
        chunk = prompts[i:i + batch_size]
        enc = tok(chunk, return_tensors="pt", padding=True, padding_side="left",
                  add_special_tokens=False).to(dev)
        gen = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False,
                             pad_token_id=tok.pad_token_id)
        for row, ids in enumerate(gen):
            text = tok.decode(ids[enc["input_ids"].shape[1]:], skip_special_tokens=True)
            out.append(text.strip())
    return out


# Spelled-out numbers, so a model that answers "six" to a question whose gold is "6"
# is not recorded as a regression. Without this the retention report invents damage:
# in the first end-to-end run, two of four "broken" probes were the model being right
# in words.
_NUMBER_WORDS = {
    "zero": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6,
    "seven": 7, "eight": 8, "nine": 9, "ten": 10, "eleven": 11, "twelve": 12,
    "thirteen": 13, "fourteen": 14, "fifteen": 15, "sixteen": 16, "seventeen": 17,
    "eighteen": 18, "nineteen": 19, "twenty": 20, "thirty": 30, "forty": 40,
    "fifty": 50, "sixty": 60, "seventy": 70, "eighty": 80, "ninety": 90,
    "hundred": 100, "thousand": 1000, "million": 1_000_000,
}


def _numbers_in(text: str) -> set[float]:
    import re

    found = {float(n) for n in re.findall(r"-?\d+(?:\.\d+)?", text)}
    for word in re.findall(r"[a-z]+", text):
        if word in _NUMBER_WORDS:
            found.add(float(_NUMBER_WORDS[word]))
    return found


def is_correct(prediction: str, gold: str) -> bool:
    """Word-boundary containment, the same rule for every answer.

    Deliberately forgiving about surrounding words and strict about the answer itself,
    because the model is asked for a short answer and graded on whether it produced
    one. Numeric answers are compared as numbers, in digits or in words, so "1993."
    and "1993" agree and so do "six" and "6".

    This is a coarse instrument and it is applied identically to the before and after
    measurements, so it cannot manufacture a difference between them — which is the
    only property the reported deltas depend on.
    """
    import re

    p = (prediction or "").strip().lower()
    g = (gold or "").strip().lower()
    if not g:
        return False
    if re.fullmatch(r"-?\d+(\.\d+)?", g) or g in _NUMBER_WORDS:
        target = float(g) if g not in _NUMBER_WORDS else float(_NUMBER_WORDS[g])
        return any(abs(n - target) < 1e-9 for n in _numbers_in(p))
    return re.search(rf"(?<!\w){re.escape(g)}(?!\w)", p) is not None


@torch.no_grad()
def perplexity(model, tok, texts: list[str] | None = None,
               dev: str | None = None) -> float:
    """Mean token perplexity on held-out prose — the fluency early-warning signal.

    Exact-match probes are coarse: a model can lose a great deal of general fluency
    before any single probe flips. This is the number that moves first.
    """
    dev = dev or device()
    texts = texts or HELDOUT_PROSE
    total_nll, total_tok = 0.0, 0
    for t in texts:
        ids = tok(t, return_tensors="pt").input_ids.to(dev)
        if ids.shape[1] < 2:
            continue
        loss = model(ids, labels=ids).loss
        n = ids.shape[1] - 1
        total_nll += loss.item() * n
        total_tok += n
    return float(torch.exp(torch.tensor(total_nll / max(total_tok, 1))))


def _by_source(probes: list[dict], hits: list[bool]) -> dict:
    """Recall split into the questions the user wrote and the ones Engram added.

    Widened probes (`examples._widen_pass`) test directions nobody typed, which is the
    entire point of them — but it means a single recall number is now an average over
    two different things. Reporting them apart keeps the headline honest in both
    directions: a bake cannot look better because synthesized questions are easy, and a
    bake whose user-written recall is fine is not marked down for a clumsy inverse.
    """
    groups: dict[str, list[bool]] = {}
    for probe, ok in zip(probes, hits):
        groups.setdefault(probe.get("source") or "user", []).append(bool(ok))
    return {name: {"n": len(oks), "recall": sum(oks) / len(oks)}
            for name, oks in sorted(groups.items())}


@torch.no_grad()
def measure(model, tok, probes: list[dict], memory_texts: list[str] | None = None,
            dev: str | None = None) -> dict:
    """Recall on held-out phrasings, retention on general knowledge, and perplexity.

    All three, always, because any one of them alone can be moved by something that is
    not a working memory system. Recall alone rises for a model that has been wrecked;
    retention alone is satisfied by doing nothing at all.
    """
    dev = dev or device()
    result: dict = {}

    if probes:
        preds = answer(model, tok, [p["question"] for p in probes], memory_texts, dev=dev)
        hits = [is_correct(pred, p["answer"]) for pred, p in zip(preds, probes)]
        result["recall"] = sum(hits) / len(hits)
        result["recall_detail"] = [
            {**p, "prediction": pred, "correct": bool(ok)}
            for p, pred, ok in zip(probes, preds, hits)
        ]
        result["recall_by_source"] = _by_source(probes, hits)
    else:
        result["recall"] = None
        result["recall_detail"] = []
        result["recall_by_source"] = {}

    rpreds = answer(model, tok, [p["question"] for p in RETENTION_PROBES], dev=dev)
    rhits = [is_correct(pred, p["answer"]) for pred, p in zip(rpreds, RETENTION_PROBES)]
    result["retention"] = sum(rhits) / len(rhits)
    result["retention_detail"] = [
        {**p, "prediction": pred, "correct": bool(ok)}
        for p, pred, ok in zip(RETENTION_PROBES, rpreds, rhits)
    ]
    result["perplexity"] = perplexity(model, tok, dev=dev)
    return result
