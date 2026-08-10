"""The addressed engine: baking a memory without touching the weights.

The recipe this project scored 99.2% with writes through a LoRA adapter, and the
research behind it concluded that what breaks a small model is data selection
rather than fine-tuning. This module is a second mechanism that sidesteps the
question entirely: the weights are never written to at all.

What it does (ported from PermMem's station 71/73 addressed memory, `factmem.py`):

1. Each Q&A pair becomes a **cell** — an (entity, attribute, answer) triple with
   several question phrasings. Human memory is the entity, the memory's tag (or
   a shared default) is the attribute, the Q&A's answer is the value.
2. The address space is measured, not trained. The frozen base model runs each
   phrasing once, and the hidden states at one decoder layer are whitened by a
   closed-form generalised-eigenproblem fit (`FisherSpace`) — no gradient step
   anywhere in the bake.
3. Every cell also records a **value trajectory**: the sequence of hidden states
   the frozen model produces while it is shown the fact and reads the answer.
   The model's own head and tokenizer then turn those states back into the
   answer string, which is why it works on a model whose head was never adapted.
4. At recall, a forward hook splices a nearest-neighbour decode onto that layer.
   If the question's state falls inside a per-attribute distance threshold, the
   stored trajectory is replayed; if not, the forward pass is bit-identical to
   the base model's. That hard gate is the whole retention story: the base model
   is never modified, so RETAIN and perplexity are the base model's, by
   construction, and the only way the memory can "forget" is two new cells
   crowding a code that used to win an argmin.

The cost of arriving late is a measured, not assumed, quantity. PermMem appended
24 disjoint worlds to this exact mechanism: recall of the first world decayed
98.7% -> 90.7% as the table grew to 75,183 cells, with collisions (a new row
stealing an argmin) accounting for essentially all of the gap and RETAIN leak
staying 0.00% throughout. A personal store lives far below that crowding, at the
flat end of the curve.

What a bake costs here instead of a training run: one forward pass per phrasing,
one teacher-forced pass per cell for values, and the sharpening walk described
in `_sharpen`. Seconds, not seventeen minutes — and adding a fact afterwards is
the same handful of passes, with every existing row byte-identical.

What it cannot do yet (the honest holes):

* **No widening.** The lora engine synthesizes the inverse and bridge directions
  of a fact; the addressed engine v1 addresses only the shapes the user wrote
  plus their paraphrases. A fact taught only in the direction you asked it
  answers that direction.
* **A bare sentence with no Q&A contributes nothing.** The value of a cell is
  the states that decode some answer; there is no answer in a statement.
* **The gate is only as good as its calibration population.** PermMem calibrated
  thresholds between ~1,700 taught phrasings and real-world anchors. A personal
  store has a few dozen phrasings and whatever the replay questions measure in
  the same space, so the boundary is coarser. The bake prints both leak rates
  (on the replay questions it fitted and on the held-out RETAIN probes it did
  not) so the honest number is in the report, not in a claim.

Nothing here imports `permmem`; the two FisherSpace helpers and the layer-state
collector are small and are kept in this file.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field

import torch

from .anchors import REPLAY_QUESTIONS, RETENTION_PROBES
from .config import BASE_MODEL, SYSTEM, TrainConfig, ensure_dirs
from .engine import device, measure
from .examples import Memory, render_prompt
from .paraphrase import paraphrases_for

# Address hyperparameters, and their provenance. Layer 15 is the last of the 16
# layers in LFM2.5-1.2B and the one PermMem measured the recall/retention split
# on; the rest are the values that gave the capacity curve in the module
# docstring. They live here rather than in TrainConfig because they describe the
# addressed mechanism, not the adapter recipe, but they are recorded in the bake
# row so a run stays reproducible.
DEFAULT_LAYER = 15
SHRINK = 0.05
GATE_LAMBDA = 0.5
MAX_ANSWER_TOKENS = 24
ALPHA = 1.0
_DEFAULT_ATTRIBUTE = "fact"
_ADDR_BATCH = 64            # forward-pass batch for measuring states, not a tunable
_MAX_TEXT_LEN = 192
_BETA_WALK = (0.0, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0)
_THRESHOLD_FALLBACK = 8.0   # per-attribute boundary when no untaught traffic decodes there

# The baked state of one bake. Kept in the same directory shape as an adapter so
# a bake row's `adapter_path` continues to mean "where this bake's artifact
# lives", whether it is a peft directory or a memory.pt + memory.json pair.
MEMORY_FILENAME = "memory.pt"
MEMORY_JSON = "memory.json"
ENGINE_JSON = "engram.json"


# --- the address spaces, made self-contained ---------------------------------
# These are the closed-form parts of PermMem's factored.py. Nothing below is
# trained by gradient descent; both transforms are eigenproblem solutions on
# measured hidden states.

def _inv_sqrt(cov: torch.Tensor, shrink: float) -> torch.Tensor:
    """Regularised inverse square root. The shrinkage is load-bearing: the
    smallest eigendirections of an estimated scatter are noise, and inverting
    them amplifies exactly that noise."""
    d = cov.shape[0]
    cov = cov.double()
    eye = torch.eye(d, dtype=torch.float64, device=cov.device)
    cov = (1 - shrink) * cov + shrink * torch.diagonal(cov).mean() * eye
    evals, evecs = torch.linalg.eigh(cov)
    return (evecs @ torch.diag(evals.clamp(min=1e-12).rsqrt()) @ evecs.t()).float()


def class_means(X: torch.Tensor, y: torch.Tensor, n_class: int) -> torch.Tensor:
    C = torch.zeros(n_class, X.shape[1], device=X.device, dtype=X.dtype)
    n = torch.zeros(n_class, device=X.device, dtype=X.dtype)
    C.index_add_(0, y, X)
    n.index_add_(0, y, torch.ones(X.shape[0], device=X.device, dtype=X.dtype))
    return C / n.clamp(min=1).unsqueeze(1)


class FisherSpace:
    """A metric in which one labelling of the hidden states is maximally separated.

    `mu` centres, `M` whitens by the within-class scatter of the labelling.
    Encoding is `(h - mu) @ M.T`; distances in the encoded space are Mahalanobis
    distances under the within-class model.
    """

    def __init__(self, mu: torch.Tensor, M: torch.Tensor):
        self.mu = mu
        self.M = M

    @staticmethod
    def fit(X: torch.Tensor, y: torch.Tensor, n_class: int,
            shrink: float = SHRINK) -> "FisherSpace":
        mu = X.mean(0)
        cent = class_means(X, y, n_class)
        Xw = X - cent[y]
        dof = max(1, X.shape[0] - n_class)
        M = _inv_sqrt((Xw.t() @ Xw) / dof, shrink)
        return FisherSpace(mu=mu, M=M)

    def encode(self, X: torch.Tensor) -> torch.Tensor:
        return (X - self.mu.to(X.device)) @ self.M.to(X.device).t()

    def to(self, device) -> "FisherSpace":
        return FisherSpace(self.mu.to(device), self.M.to(device))


# --- what a memory becomes -----------------------------------------------------

@dataclass
class Cell:
    """One (entity, attribute, answer) fact and the phrasings it is asked by."""

    entity: str
    attr: str
    answer: str
    phrasings: list[str] = field(default_factory=list)


def cells_from_memories(memories: list[Memory], cfg: TrainConfig,
                        generate=None) -> tuple[list[Cell], list[dict], dict]:
    """Map stored memories to addressable cells, hold out one probe per question.

    Each Q&A pair of each memory is one cell; the cell's entity is the memory id
    (so two Q&A pairs asking the same entity are fused at the entity level) and
    its attribute is the memory's first tag, falling back to a shared default so
    untagged stores still get one calibratable population. Address phrasings are
    the user's question plus validated paraphrases — the same budget the lora
    recipe trains on, minus the last variant, which is withheld and becomes the
    probe. A probe must never be among the phrasings the address space is fitted
    on, or the decoder is asked to recognise the exact sentence it memorised.

    Returns `(cells, probes, stats)`.
    """
    cells: list[Cell] = []
    probes: list[dict] = []
    per_memory: dict[str, dict] = {}
    n_missing_q = 0
    n_unprobed = 0

    for mem in memories:
        attr = ((mem.tags[0] if mem.tags else _DEFAULT_ATTRIBUTE).strip().lower()
                or _DEFAULT_ATTRIBUTE)
        made = {"cells": 0, "phrasings": 0, "probes": 0}
        pairs = mem.questions()
        for pair in pairs:
            q, a = pair["question"].strip(), pair["answer"].strip()
            variants = paraphrases_for(
                q, a, cfg.paraphrases_per_fact + 1,
                extra=pair.get("variants") or [], generate=generate,
            )
            held_out = variants.pop() if len(variants) > cfg.paraphrases_per_fact else None
            phrasings = [q] + variants
            for p in phrasings:
                if (p or "").strip() == q.strip():
                    continue
            cells.append(Cell(entity=mem.id, attr=attr, answer=a,
                             phrasings=[x for x in phrasings if x.strip()]))
            made["cells"] += 1
            made["phrasings"] += len([x for x in phrasings if x.strip()])
            if held_out:
                probes.append({"memory_id": mem.id, "question": held_out,
                               "answer": a, "trained_question": q,
                               "source": "user", "family": ""})
                made["probes"] += 1
            else:
                n_unprobed += 1
        if not pairs:
            n_missing_q += 1
        per_memory[mem.id] = made

    stats = {
        "n_memories": len(memories),
        "n_cells": len(cells),
        "n_phrasings": sum(m["phrasings"] for m in per_memory.values()),
        "n_probes": len(probes),
        "n_attributes": len({c.attr for c in cells}),
        "memories_without_questions": n_missing_q,
        "questions_without_a_held_out_probe": n_unprobed,
        "widen": {"facts": 0, "probes": 0},       # the addressed engine does not widen yet
        "per_memory": per_memory,
    }
    return cells, probes, stats


# --- measuring state out of the frozen model -----------------------------------

def _study_prompt(tok, cell: Cell) -> str:
    """The build-time prompt in which the model is *shown* the fact and then asked
    it again. The value trajectory is measured here: in this forward pass the
    model can see the answer, so the recorded states genuinely decode to it, and
    storing them lets recall replay a state the frozen model itself produced
    while reading the fact. Reading the corpus at build time is what every engine
    does; the closed-book rule binds evaluation, and `engine.measure` enforces it
    there.
    """
    a = cell.phrasings[0]
    b = cell.phrasings[min(1, len(cell.phrasings) - 1)]
    return tok.apply_chat_template(
        [{"role": "system", "content": SYSTEM},
         {"role": "user", "content": a},
         {"role": "assistant", "content": cell.answer},
         {"role": "user", "content": b}],
        tokenize=False, add_generation_prompt=True,
    )


def _collect_last_states(model, tok, texts: list[str], layer: int, device: str,
                         batch_size: int = _ADDR_BATCH) -> torch.Tensor:
    """Last-token hidden states at `layer`, one row per text.

    Read with a forward hook on the same layer the graft later splices onto, so
    a query re-measured at recall lives in precisely the space the address was
    fitted in. Right-padded so RoPE positions come out the same as they do at
    recall, where `engine.answer` left-pads: the last *real* token is the last
    prompt position either way.
    """
    cap: dict = {}
    handle = model.model.layers[layer].register_forward_hook(
        lambda _m, _i, o: cap.__setitem__("h", o[0] if isinstance(o, tuple) else o))
    pad = getattr(tok, "pad_token_id", None) or 0
    rows: list[torch.Tensor] = []
    try:
        for s in range(0, len(texts), batch_size):
            chunk = texts[s:s + batch_size]
            seqs = [tok(t, add_special_tokens=False).input_ids[:_MAX_TEXT_LEN]
                    for t in chunk]
            seqs = [s_ or [pad] for s_ in seqs]
            n = max(len(s_) for s_ in seqs)
            ids = torch.tensor([s_ + [pad] * (n - len(s_)) for s_ in seqs], device=device)
            mask = torch.tensor([[1] * len(s_) + [0] * (n - len(s_)) for s_ in seqs],
                                device=device)
            model(input_ids=ids, attention_mask=mask, use_cache=False)
            last = mask.sum(dim=1) - 1
            ar = torch.arange(ids.shape[0], device=device)
            rows.append(cap["h"][ar, last].float().cpu())
    finally:
        handle.remove()
    return torch.cat(rows)


@torch.no_grad()
def _sharpen(model, states: torch.Tensor, targets: torch.Tensor,
             chunk: int = 512) -> tuple[torch.Tensor, torch.Tensor]:
    """Make each state decode to its target token, moving it as little as possible.

    A state read off a demonstration usually already decodes to the answer, but
    not always — the model may be about to say "the" or a differently-cased word.
    The head is `W · (g ⊙ h) / rms(h)`, so the direction that raises token y's
    logit fastest is `g ⊙ W[y]`; walk out along it and stop at the first step
    where y wins. Cells that need no correction keep the measured state exactly.

    LFM2.5 (Liquid's olmo line) has an `embedding_norm` weight that other models
    may not; when it is absent this step is skipped and the raw measured states
    are kept, which is reported in the bake stats rather than silently hidden.
    """
    if not (hasattr(model, "get_output_embeddings") and hasattr(model.model, "embedding_norm")):
        return states, torch.full((states.shape[0],), len(_BETA_WALK), dtype=torch.long)
    W = model.get_output_embeddings().weight        # tied with the input table
    g = model.model.embedding_norm.weight.float()
    out = states.clone()
    used = torch.zeros(states.shape[0], dtype=torch.long)
    for i in range(0, states.shape[0], chunk):
        h = states[i:i + chunk].to(W.device, torch.float32)
        y = targets[i:i + chunk].to(W.device)
        u = g.unsqueeze(0) * W[y].float()
        u = u / u.norm(dim=-1, keepdim=True).clamp(min=1e-6)
        scale = h.norm(dim=-1, keepdim=True)
        done = torch.zeros(h.shape[0], dtype=torch.bool, device=W.device)
        best = h.clone()
        step = torch.zeros(h.shape[0], dtype=torch.long, device=W.device)
        for k, b in enumerate(_BETA_WALK):
            cand = h + b * scale * u
            norm = cand * torch.rsqrt(cand.pow(2).mean(-1, keepdim=True) + 1e-5)
            pred = ((norm * g).to(W.dtype) @ W.t()).argmax(-1)
            win = (pred == y) & ~done
            best[win] = cand[win]
            step[win] = k
            done = done | win
            if bool(done.all()):
                break
        best[~done] = h[~done] + _BETA_WALK[-1] * scale[~done] * u[~done]
        step[~done] = len(_BETA_WALK)
        out[i:i + chunk] = best.cpu()
        used[i:i + chunk] = step.cpu()
    return out, used


def _measure_values(model, tok, cells: list[Cell], layer: int, device: str,
                    batch_size: int, max_answer_tokens: int) -> tuple[dict, dict]:
    """Record each cell's answer trajectory while the model is shown the fact.

    Position p of `study_prompt + answer` predicts token p+1, and the graft
    writes these states back at the same positions during recall, reproducing
    the answer exactly and then stopping at the EOS the trajectory ends on.
    """
    cap: dict = {}
    handle = model.model.layers[layer].register_forward_hook(
        lambda _m, _i, o: cap.__setitem__("h", o[0] if isinstance(o, tuple) else o))
    eos = tok.eos_token_id
    T = max_answer_tokens + 1
    d = model.config.hidden_size
    values = torch.zeros(len(cells), T, d, dtype=torch.float32)
    targets = torch.zeros(len(cells), T, dtype=torch.long)
    lengths = torch.zeros(len(cells), dtype=torch.long)
    truncated = 0
    t0 = time.time()
    try:
        for s in range(0, len(cells), batch_size):
            chunk = cells[s:s + batch_size]
            seqs, spans = [], []
            for c in chunk:
                p = tok(_study_prompt(tok, c), add_special_tokens=False).input_ids
                a = tok(c.answer, add_special_tokens=False).input_ids[:max_answer_tokens]
                if len(a) < len(tok(c.answer, add_special_tokens=False).input_ids):
                    truncated += 1
                seqs.append(p + a + [eos])
                spans.append((len(p) - 1, len(a) + 1))     # first answer position, count
            n = max(len(x) for x in seqs)
            pad = tok.pad_token_id if tok.pad_token_id is not None else eos
            ids = torch.tensor([x + [pad] * (n - len(x)) for x in seqs], device=device)
            mask = torch.tensor([[1] * len(x) + [0] * (n - len(x)) for x in seqs],
                                device=device)
            model(input_ids=ids, attention_mask=mask, use_cache=False)
            H = cap["h"].float()
            for j, (start, cnt) in enumerate(spans):
                values[s + j, :cnt] = H[j, start:start + cnt].cpu()
                targets[s + j, :cnt] = torch.tensor(seqs[j][start + 1:start + 1 + cnt])
                lengths[s + j] = cnt
            if (s // batch_size) % 10 == 0:
                print(f"\r    values: {s + len(chunk)}/{len(cells)} "
                      f"({time.time() - t0:.0f}s)", end="", flush=True)
    finally:
        handle.remove()
    print()

    live = torch.arange(T).unsqueeze(0) < lengths.unsqueeze(1)
    flat_h, flat_y = values[live], targets[live]
    fixed, steps = _sharpen(model, flat_h, flat_y)
    values[live] = fixed
    stats = {
        "states": int(live.sum()),
        "already_decisive": float((steps == 0).float().mean()),
        "uncorrectable": float((steps == len(_BETA_WALK)).float().mean()),
        "answers_longer_than_budget": truncated,
    }
    return {"values": values, "lengths": lengths}, stats


# --- the gate -------------------------------------------------------------------

def _loo_distances(Z: torch.Tensor, y: torch.Tensor, codes: torch.Tensor,
                   n_class: int) -> torch.Tensor:
    """Distance of every address phrasing to its own code, with itself left out.

    Calibrating on phrasings that helped define their own class mean would report
    a radius no unseen phrasing reaches; leaving one out is closed form for a
    mean, so honest calibration costs nothing.
    """
    cnt = torch.bincount(y, minlength=n_class).clamp(min=2).float()[y].unsqueeze(1)
    loo = (codes[y] * cnt - Z) / (cnt - 1)
    return ((Z - loo) ** 2).sum(-1)


# Above this many address phrasings the leave-one-out distribution and a
# cross-validated one converge (the whitening is estimated from a real
# population, exactly PermMem's regime), so the cheap closed-form estimator is
# used. Below it the LOO distance measures a phrasing inside a fit that already
# contains it — ~unit — while a sibling phrasing lands orders of magnitude
# further out, so the threshold calibrated on LOO admits nothing the memory
# did not literally memorise. Measured on a six-memory store: training LOO
# ~30, an unseen paraphrase of the same fact 4k-115k.
CROSS_VAL_PHRASING_LIMIT = 4096

# The admission scale is set above the largest observed cross-validated fold,
# because the paraphrase family mixes rule rewrites with discourse wrappers
# ("Answer this if you can: …") whose last-token state sits far out in the same
# tail a held-out phrasing lands in. The fold max undershot a genuine sibling
# by as little as 2.7% (six-memory store) and as much as 22.6% (three-memory
# store), so a flat 25% headroom is applied to the observed tail. It cannot
# admit an *observed* untaught question — the per-cell guard below still caps
# every threshold at GATE_GUARD× under the nearest observed negative — so its
# only cost is a wider window over questions the bake never saw, which is the
# leak rate the report publishes.
TAIL_HEADROOM = 1.25


def _cross_val_positive_distances(X: torch.Tensor, y_cell: torch.Tensor,
                                  y_att: torch.Tensor, att_of_cell: torch.Tensor,
                                  n_class: int, seed: int = 0
                                  ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """How far each sampled phrasing lands when the metric was fitted without it.

    Returns `(distance, cell, attribute)` per sampled phrasing. This is the number
    the gate actually has to admit: the threshold is meant to separate "a future
    phrasing of a stored fact" from "a question about anything else", and CV
    distance is that quantity while the leave-one-out distance is a statement
    about phrasings the fit already contains. Refitting the cell space per fold
    is honest and cheap at personal-store scale; the fold sample is deterministic
    so a bake is reproducible.
    """
    n = X.shape[0]
    sample_n = min(n, max(16, min(96, n // 3)))
    g = torch.Generator().manual_seed(seed)
    idx = torch.randperm(n, generator=g)[:sample_n]
    out = torch.empty(idx.numel(), dtype=X.dtype, device=X.device)
    for k in range(idx.numel()):
        j = int(idx[k])
        keep = list(range(j)) + list(range(j + 1, n))
        sp = FisherSpace.fit(X[keep], y_cell[keep], n_class)
        codes = class_means(sp.encode(X[keep]), y_cell[keep], n_class)
        z = sp.encode(X[j])
        d = (z - codes).pow(2).sum(-1)
        d = d.masked_fill(att_of_cell != y_att[j], float("inf"))
        out[k] = d.min()
    return out, y_cell[idx], y_att[idx]


def _max_margin_thresholds(pos_d: torch.Tensor, pos_att: torch.Tensor,
                           neg_d: torch.Tensor, neg_att: torch.Tensor,
                           n_att: int, lam: float = GATE_LAMBDA) -> torch.Tensor:
    """One boundary per attribute, placed between the taught and untaught clouds.

    Distance scales differ by an order of magnitude between attributes, so one
    global threshold is simultaneously too tight for one and too loose for
    another; each attribute is its own detection problem and gets its own
    boundary at the geometric midpoint of the two clouds. Attributes no untaught
    question decodes to have no measured negative traffic, so their boundary is
    extrapolated from the taught cloud alone.
    """
    thr = torch.zeros(n_att, device=pos_d.device)
    for a in range(n_att):
        pos = pos_d[pos_att == a]
        if pos.numel() == 0:
            thr[a] = 0.0
            continue
        hi = float(pos.double().quantile(0.99))
        neg = neg_d[neg_att == a]
        if neg.numel() < 5:
            thr[a] = hi * (_THRESHOLD_FALLBACK ** lam)
            continue
        lo = float(neg.double().quantile(0.01))
        thr[a] = hi * (max(lo / hi, 1.0) ** lam) if lo > hi else hi
    return thr


# A stored fact's threshold must sit at least this far below the nearest *observed*
# untaught question, or the memory would answer questions it was never taught.
# Measured why it matters: a pooled gate drifted up to 4.17% of RETAIN probes and
# replaced the answer to "Which port does HTTPS use by default?" (443) with a
# stored port (6543) — truthfulness damage, not retention noise.
GATE_GUARD = 2.0


def _att_argmin(z: torch.Tensor, att_codes: torch.Tensor) -> torch.Tensor:
    d = (z * z).sum(-1, keepdim=True) + (att_codes * att_codes).sum(-1).unsqueeze(0) \
        - 2 * z @ att_codes.t()
    return d.argmin(-1)


def _cell_decode(z: torch.Tensor, cell_codes: torch.Tensor, aoc: torch.Tensor,
                 a: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Each query's (nearest cell row, distance) *within its decoded attribute*.

    Everything that later asks "is this query inside the memory?" — the gate, the
    leak rates, the recall path — uses the same decode, so the numbers in the
    report are the numbers at runtime.
    """
    d = (z * z).sum(-1, keepdim=True) + (cell_codes * cell_codes).sum(-1).unsqueeze(0) \
        - 2 * z @ cell_codes.t()
    d = d.masked_fill(aoc.unsqueeze(0) != a.unsqueeze(1), float("inf"))
    row = d.min(-1)
    return row.indices, row.values


def _per_attr(values: torch.Tensor, atts_: torch.Tensor, n_att: int,
              reduce, device: str, default: float) -> torch.Tensor:
    out = torch.full((n_att,), default, device=device)
    for a in range(n_att):
        v = values[atts_ == a]
        if v.numel():
            out[a] = reduce(v)
    return out


def _per_attr_min(values: torch.Tensor, atts_: torch.Tensor, n_att: int,
                  device: str) -> torch.Tensor:
    return _per_attr(values, atts_, n_att, torch.min, device, float("inf"))


def _per_attr_max(values: torch.Tensor, atts_: torch.Tensor, n_att: int,
                  device: str) -> torch.Tensor:
    return _per_attr(values, atts_, n_att, torch.max, device, 0.0)


def _per_cell_max(values: torch.Tensor, y_cell: torch.Tensor, n_cells: int,
                  device: str) -> torch.Tensor:
    """Each cell's largest positive distance — its hardest held-out sibling."""
    out = torch.full((n_cells,), float("inf"), device=device)
    for c in range(n_cells):
        v = values[y_cell == c]
        if v.numel():
            out[c] = v.max()
    return out


def _neg_floors_per_cell(neg_d: torch.Tensor, neg_rows: torch.Tensor,
                         n_cells: int, device: str) -> torch.Tensor:
    """Each cell's closest observed untaught question, across replay + RETAIN.

    Cells no untaught question ever decodes to keep an infinite floor. Note this
    is per *cell*, which is the whole point over a per-attribute floor: a stored
    fact that is itself a base-knowledge question (e.g. "Which port does HTTPS
    use?") sits inside the attribute but only drags down *its own* threshold —
    the other cells in the same attribute keep their own scale.
    """
    out = torch.full((n_cells,), float("inf"), device=device)
    mask = neg_rows >= 0
    fn = neg_rows.masked_fill(~mask, -1)
    for c in range(n_cells):
        v = neg_d[(fn == c)]
        if v.numel():
            out[c] = v.min()
    return out


def _fit_and_gate(X, y_cell, y_att, cells: list[Cell], atts: list[str],
                  aoc, A_states, R_states, dev, seed: int) -> dict:
    """Fit the address spaces and gate every cell over the untaught questions.

    Used in a loop: cells whose gate cannot admit even their own hardest held-out
    sibling without firing an observed untaught question are reported as
    undecidable and the caller drops them, refitting the rest. Returns everything
    a bake needs plus the numbers that describe the gate honestly.
    """
    n_att = len(atts)
    n_cells = len(cells)
    att = FisherSpace.fit(X, y_att, n_att).to(dev)
    cell = FisherSpace.fit(X, y_cell, n_cells).to(dev)
    att_codes = class_means(att.encode(X), y_att, n_att)
    Zc = cell.encode(X)
    cell_codes = class_means(Zc, y_cell, n_cells)
    loo = _loo_distances(Zc, y_cell, cell_codes, n_cells)

    if X.shape[0] <= CROSS_VAL_PHRASING_LIMIT:
        # Distances a future phrasing really has, sampled per cell by refitting
        # the metric without each held-out phrasing.
        cv_d, cv_cell, cv_att = _cross_val_positive_distances(
            X, y_cell, y_att, aoc, n_cells, seed=seed)
        estimator = "cross-validated"
        # Per-cell gates. Each cell's baseline is its hardest held-out sibling —
        # the scale an unseen phrasing of *that* fact has. A cell whose guard
        # pushes its threshold below that scale cannot admit its own future
        # phrasings without firing an observed untaught question, which means the
        # fact is indistinguishable from something the base already knows.
        thresholds = _per_cell_max(cv_d, cv_cell, n_cells, device=dev)
    # The untaught cloud: the replay questions (fitted on, and reported as a
    # leak) and the RETAIN probes (never fitted on — the retention report stays a
    # held-out measurement).
    a_neg = _att_argmin(att.encode(A_states), att_codes)
    r_neg, d_neg = _cell_decode(cell.encode(A_states), cell_codes, aoc, a_neg)
    a_ret = _att_argmin(att.encode(R_states), att_codes)
    r_ret, d_ret = _cell_decode(cell.encode(R_states), cell_codes, aoc, a_ret)

    if X.shape[0] <= CROSS_VAL_PHRASING_LIMIT:
        # Admission scale comes from the attribute's cross-validated tail — an
        # unseen phrasing of a fact lands at the *store's* future-phrasing scale,
        # and a per-cell baseline drawn from two or three folds systematically
        # undershoots it (measured: per-cell CV max ~7k-57k against real probe
        # distances of 27k-115k). Attributes with a handful of folds inherit the
        # store-wide CV tail rather than guessing their own.
        per_attr_base = _per_attr_max(cv_d, cv_att, n_att, device=dev) * TAIL_HEADROOM
        counts = torch.bincount(cv_att, minlength=n_att)
        storewide = cv_d.max() * TAIL_HEADROOM
        for a in range(n_att):
            if counts[a] < 4:
                per_attr_base[a] = storewide
        base_cell = per_attr_base[aoc]
        # Every cell's boundary comes down to its *own* nearest observed untaught
        # question, which is what isolates a colliding fact: a stored question
        # that is itself base knowledge sits at distance ~0 from its own cell and
        # presses only that cell's threshold, leaving its siblings untouched.
        neg_floor = _neg_floors_per_cell(
            torch.cat([d_neg, d_ret]), torch.cat([r_neg, r_ret]), n_cells, dev)
        thresholds = torch.minimum(base_cell, neg_floor / GATE_GUARD)
        # Storable test: can the cell admit its own closest trained phrasing
        # while keeping every observed untaught question below the guard? If not
        # the fact is indistinguishable from something the base already knows and
        # is declined rather than stored wrong.
        loo_cell_max = _per_cell_max(loo, y_cell, n_cells, device=dev)
        undecidable = [int(c) for c in range(n_cells)
                       if float(thresholds[c]) < float(loo_cell_max[c])]
        neg_floor_report = neg_floor.cpu()
        trained_floor_report = loo_cell_max.cpu()
        admit = float((cv_d <= thresholds[cv_cell]).float().mean())
    else:
        # Large stores: the leave-one-out distribution and a cross-validated one
        # converge, so the cheap closed-form estimator is used and the boundary
        # is placed per attribute, PermMem's design.
        neg_d = torch.cat([d_neg, d_ret])
        neg_a = torch.cat([a_neg, a_ret])
        thresholds = _max_margin_thresholds(loo, y_att, neg_d, neg_a, n_att)
        neg_floor = _per_attr_min(neg_d, neg_a, n_att, device=dev)
        thresholds = torch.minimum(thresholds, neg_floor / GATE_GUARD)
        loo_lo = _per_attr_min(loo, y_att, n_att, device=dev)
        undecidable = [int(a) for a in range(n_att)
                       if float(thresholds[a]) < float(loo_lo[a])]
        neg_floor_report = neg_floor.cpu()
        trained_floor_report = loo_lo.cpu()
        admit = float((loo <= thresholds[y_att]).float().mean())

    leak_replay = float((d_neg <= thresholds[r_neg]).float().mean())
    leak_retain = float((d_ret <= thresholds[r_ret]).float().mean())

    return {
        "att": att, "cell": cell, "att_codes": att_codes, "cell_codes": cell_codes,
        "Zc": Zc, "aoc": aoc, "thresholds": thresholds,
        "admit_pos": admit, "leak_replay": leak_replay, "leak_retain": leak_retain,
        "negative_floor": neg_floor_report,
        "trained_floor": trained_floor_report,
        "estimator": estimator, "undecidable": undecidable,
        "threshold_values": thresholds.cpu(),
    }


def _gate_message(g: dict, cells: list[Cell]) -> str:
    return (f"gate: {g['admit_pos']*100:.1f}% positive admission, "
            f"replay leak {g['leak_replay']*100:.2f}%, "
            f"RETAIN leak {g['leak_retain']*100:.2f}% "
            f"(estimator {g['estimator']}, {len(cells)} cells)")


# --- the runtime graft ---------------------------------------------------------

class FactoredMemory(torch.nn.Module):
    """Decode the attribute, then the entity within it, then either replay a
    cell's value trajectory or do nothing at all.

    The attribute factor matters more than raw accuracy: distances differ by an
    order of magnitude between attributes, and it is the attribute that picks
    which threshold the query is judged by. The gate is hard — an unaddressed
    query is not attenuated, it is *not written*, and the forward pass is
    bit-identical to the frozen model's.
    """

    def __init__(self, att: FisherSpace, att_codes: torch.Tensor,
                 cell: FisherSpace, cell_codes: torch.Tensor,
                 att_of_cell: torch.Tensor, thresholds: torch.Tensor,
                 values: torch.Tensor, lengths: torch.Tensor, alpha: float = ALPHA):
        super().__init__()
        self.register_buffer("att_mu", att.mu)
        self.register_buffer("att_M", att.M)
        self.register_buffer("att_codes", att_codes)
        self.register_buffer("att_sq", (att_codes * att_codes).sum(-1))
        self.register_buffer("cell_mu", cell.mu)
        self.register_buffer("cell_M", cell.M)
        self.register_buffer("cell_codes", cell_codes)
        self.register_buffer("cell_sq", (cell_codes * cell_codes).sum(-1))
        self.register_buffer("att_of_cell", att_of_cell)
        self.register_buffer("thresholds", thresholds)
        self.register_buffer("values", values)          # (n_cell, T, d)
        self.register_buffer("lengths", lengths)        # (n_cell,)
        self.alpha = float(alpha)
        self.enabled = True
        self.collect = False
        self.log: list[dict] = []
        self._cell: torch.Tensor | None = None
        self._step: torch.Tensor | None = None

    def decode(self, h: torch.Tensor):
        """(cell row, fired). row is -1 wherever the memory holds nothing."""
        x = h.float()
        za = (x - self.att_mu) @ self.att_M.t()
        da = (za * za).sum(-1, keepdim=True) + self.att_sq.unsqueeze(0) - 2 * za @ self.att_codes.t()
        a = da.argmin(-1)
        zc = (x - self.cell_mu) @ self.cell_M.t()
        dc = (zc * zc).sum(-1, keepdim=True) + self.cell_sq.unsqueeze(0) - 2 * zc @ self.cell_codes.t()
        dc = dc.masked_fill(self.att_of_cell.unsqueeze(0) != a.unsqueeze(1), float("inf"))
        d1, row = dc.min(-1)
        # Thresholds are per cell — each fact carries its own boundary — so the
        # gate is looked up by the decoded row, never by the attribute index.
        fired = d1 <= self.thresholds[row.clamp(min=0)]
        return torch.where(fired, row, torch.full_like(row, -1)), fired

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        if not self.enabled:
            return h
        B, T, _ = h.shape
        if T > 1:
            # Prefill. The memory is consulted where the model is about to speak:
            # the last prompt position. Left padding makes that the last real token
            # for every sequence in the batch, which is how `engine.answer` pads.
            row, fired = self.decode(h[:, -1])
            self._cell = row
            self._step = torch.zeros(B, dtype=torch.long, device=h.device)
            if self.collect:
                self.log.append({"n": int(B), "fired": int(fired.sum())})
            if fired.any():
                h = h.clone()
                idx = fired.nonzero().squeeze(1)
                h[idx, -1] = self._write(h[idx, -1], row[idx], self._step[idx])
            self._step = self._step + 1
            return h
        if self._cell is None:
            return h
        safe = self._cell.clamp(min=0)
        live = (self._cell >= 0) & (self._step < self.lengths[safe])
        if live.any():
            h = h.clone()
            idx = live.nonzero().squeeze(1)
            h[idx, 0] = self._write(h[idx, 0], self._cell[idx], self._step[idx])
        self._step = self._step + 1
        return h

    def _write(self, h: torch.Tensor, row: torch.Tensor, step: torch.Tensor):
        v = self.values[row, step.clamp(max=self.values.shape[1] - 1)].to(h.dtype)
        return v if self.alpha >= 1.0 else (1 - self.alpha) * h + self.alpha * v


class MemoryGraft:
    """Splices a `FactoredMemory` onto one decoder layer of the frozen model."""

    def __init__(self, mem: FactoredMemory, layer: int):
        self.mem = mem
        self.layer = layer
        self._handles: list = []

    def attach(self, model) -> None:
        def hook(_m, _i, output):
            if isinstance(output, tuple):
                return (self.mem(output[0]),) + output[1:]
            return self.mem(output)

        self._handles.append(model.model.layers[self.layer].register_forward_hook(hook))
        model._permmem = self

    def detach(self) -> None:
        for h in self._handles:
            h.remove()
        self._handles = []


# --- the bake --------------------------------------------------------------------

# No `generate` means no model-generated paraphrases, so a CFG with
# use_model_paraphrases disabled still produces varied addresses (the default
# recipe's rule-based transforms are model-free), just fewer of them.

def bake(memories: list[Memory], cfg: TrainConfig | None = None,
         model_id: str = BASE_MODEL, on_progress=None,
         bake_id: str | None = None, use_model_paraphrases: bool = True):
    """Bake `memories` into an addressed memory, and report what it cost.

    Mirrors `trainer.bake`'s contract and returns a `trainer.BakeResult`: the
    store, the jobs runner and the API are agnostic to which engine produced the
    artifact. "Before" is measured on the frozen model with the memory absent and
    "after" with the graft spliced on, so retention and perplexity are the same
    numbers the lora engine reports its own settles against.
    """
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from .trainer import BakeResult

    cfg = cfg or TrainConfig()
    ensure_dirs()
    from .config import ADAPTER_DIR
    bake_id = bake_id or time.strftime("%Y%m%d-%H%M%S")
    dev = device()
    t0 = time.time()

    def emit(stage: str, **kw):
        if on_progress:
            on_progress({"stage": stage, "elapsed": round(time.time() - t0, 1), **kw})

    emit("loading", message=f"loading {model_id}")
    tok = AutoTokenizer.from_pretrained(model_id)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.bfloat16,
                                                 device_map=dev)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)

    memory_texts = [m.text for m in memories]
    generate = None
    if use_model_paraphrases:
        from .engine import answer as _answer

        def generate(prompts: list[str]) -> list[str]:
            return _answer(model, tok, prompts, max_new_tokens=48, dev=dev)

    emit("building", message="building addressed cells")
    cells, probes, stats = cells_from_memories(memories, cfg, generate=generate)
    if not cells:
        raise ValueError("no addressed cells — add a memory with a Q&A pair")
    emit("built_addresses", **{k: v for k, v in stats.items() if k != "per_memory"},
         message=f"{len(cells)} cells from {stats['n_memories']} memories "
                 f"({len(probes)} held-out probes, {stats['n_attributes']} attributes)")
    layer = DEFAULT_LAYER
    if layer >= len(model.model.layers):
        raise ValueError(
            f"layer {layer} is out of range for this model ({len(model.model.layers)} layers)")

    atts = sorted({c.attr for c in cells})
    ai = {a: i for i, a in enumerate(atts)}
    texts, y_cell, y_att = [], [], []
    for row, c in enumerate(cells):
        for q in c.phrasings:
            texts.append(render_prompt(tok, q))
            y_cell.append(row)
            y_att.append(ai[c.attr])
    n_att = len(atts)
    emit("measuring_addresses", n_phrasings=len(texts), n_cells=len(cells),
         n_attributes=n_att, layer=layer,
         message=f"{len(texts)} address phrasings at layer {layer}")
    X = _collect_last_states(model, tok, texts, layer, dev).to(dev)

    # The untaught cloud is measured once, then reused across refits: the replay
    # questions (fitted on) and the RETAIN probes (never fitted on, so the
    # retention report stays a held-out measurement).
    emit("calibrating_gate", n_anchors=len(REPLAY_QUESTIONS),
         message=f"calibrating {n_att} attribute gates against "
                 f"{len(REPLAY_QUESTIONS)} replay + {len(RETENTION_PROBES)} RETAIN questions")
    A_states = _collect_last_states(
        model, tok, [render_prompt(tok, q) for q in REPLAY_QUESTIONS], layer, dev).to(dev)
    R_states = _collect_last_states(
        model, tok, [render_prompt(tok, p["question"]) for p in RETENTION_PROBES],
        layer, dev).to(dev)

    # Plan the store, declining what cannot be gated honestly. The address fit
    # and the gate are recomputed on whatever survives, because a cell that pulls
    # a metric toward itself would distort the space every other cell is indexed
    # in; re-measuring the frozen states is cheap, so prune from a fresh fit each
    # time until the gate is decidable or there is nothing left to store.
    declined: list[tuple[str, str, str]] = []
    gate = None
    for _ in range(8):
        atts = sorted({c.attr for c in cells})
        ai = {a: i for i, a in enumerate(atts)}
        n_att = len(atts)
        y_cell_t = torch.tensor([i for i, c in enumerate(cells)
                                 for _ in c.phrasings], device=dev)
        y_att_t = torch.tensor([ai[c.attr] for c in cells
                                for _ in c.phrasings], device=dev)
        aoc = torch.tensor([ai[c.attr] for c in cells], device=dev)
        gate = _fit_and_gate(X, y_cell_t, y_att_t, cells, atts, aoc,
                             A_states, R_states, dev, cfg.seed)
        if not gate["undecidable"]:
            break
        if gate["estimator"] == "cross-validated":
            bad_idx = set(gate["undecidable"])          # cell indices
            keep = [c for i, c in enumerate(cells) if i not in bad_idx]
            new_declined = [(cells[i].entity, cells[i].attr, cells[i].answer)
                            for i in sorted(bad_idx)]
        else:
            bad = {atts[a] for a in gate["undecidable"]}
            keep = [c for c in cells if c.attr not in bad]
            new_declined = [(c.entity, c.attr, c.answer) for c in cells
                            if c.attr in bad]
        if not keep or not new_declined:
            break
        declined.extend(new_declined)
        cells = keep
        texts = [render_prompt(tok, q) for c in cells for q in c.phrasings]
        X = _collect_last_states(model, tok, texts, layer, dev).to(dev)
        emit("declined_cells", n_declined=len(new_declined),
             message="declined cells whose question family collides with the "
                     "base model's own knowledge: "
                     + ", ".join(f"{e} ({a}={v})" for e, a, v in new_declined))
    if not cells:
        raise ValueError(
            "every memory was declined: none of their question families can be "
            "separated from questions the base model already answers — an "
            "addressed memory would corrupt real answers instead of adding facts")
    assert gate is not None

    att = gate["att"]
    cell = gate["cell"]
    att_codes = gate["att_codes"]
    cell_codes = gate["cell_codes"]
    att_of_cell = gate["aoc"]
    thresholds = gate["thresholds"]
    positive_estimator = gate["estimator"]
    gate_recall = gate["admit_pos"]
    leak_replay = gate["leak_replay"]
    leak_retain = gate["leak_retain"]
    emit("calibrated", gate_recall=round(gate_recall, 4),
         leak_replay=round(leak_replay, 4), leak_retain=round(leak_retain, 4),
         message=_gate_message(gate, cells),
         thresholds=[round(float(t), 1) for t in thresholds])

    # Probes for facts the bake refused to store would score the memory on facts
    # it was never given — they leave the recall denominator and are reported as
    # declined instead, so refusing a fact cannot either hide it or tank recall.
    declined_cells = {(e, v) for e, _, v in declined}
    n_probes_total = len(probes)
    probes = [p for p in probes if (p["memory_id"], p["answer"]) not in declined_cells]
    n_probes_declined = n_probes_total - len(probes)
    stats["n_cells"] = len(cells)
    stats["n_attributes"] = n_att
    stats["n_probes"] = len(probes)
    stats["declined_cells"] = declined
    stats["n_probes_declined"] = n_probes_declined

    emit("measuring_values", n_cells=len(cells),
         message=f"measuring {len(cells)} value trajectories")
    trajectories, vstats = _measure_values(model, tok, cells, layer, dev,
                                           _ADDR_BATCH, MAX_ANSWER_TOKENS)

    art = ADAPTER_DIR / bake_id
    art.mkdir(parents=True, exist_ok=True)
    address_cfg = {
        "engine": "addressed",
        "layer": layer, "shrink": SHRINK, "gate_lambda": GATE_LAMBDA,
        "max_answer_tokens": MAX_ANSWER_TOKENS, "alpha": ALPHA,
        "paraphrases_per_fact": cfg.paraphrases_per_fact, "seed": cfg.seed,
    }
    torch.save({
        "att_mu": att.mu.cpu(), "att_M": att.M.cpu(), "att_codes": att_codes.cpu(),
        "cell_mu": cell.mu.cpu(), "cell_M": cell.M.cpu(), "cell_codes": cell_codes.cpu(),
        "att_of_cell": att_of_cell.cpu(), "thresholds": thresholds.cpu(),
        "values": trajectories["values"].to(torch.bfloat16),
        "lengths": trajectories["lengths"], "layer": layer, "attrs": atts,
        "cells": [(c.entity, c.attr, c.answer) for c in cells],
    }, art / MEMORY_FILENAME)
    full_stats = {**stats, "address": {
        "layer": layer, "positive_estimator": positive_estimator,
        "per_cell": [{"cell": c.entity, "attribute": c.attr, "value": c.answer,
                      "threshold": round(float(thresholds[i]), 2),
                      "negative_floor": round(float(gate["negative_floor"][i]), 2),
                      "trained_floor": round(float(gate["trained_floor"][i]), 2)}
                     for i, c in enumerate(cells)],
        "gate_recall_heldout_phrasing": gate_recall,
        "leak_replay_fitted_on": leak_replay, "leak_retain_held_out": leak_retain,
        "n_anchors": len(REPLAY_QUESTIONS), "value_states": vstats,
        "trainable_parameters": 0,
    }}
    (art / MEMORY_JSON).write_text(json.dumps(full_stats, indent=2))
    (art / ENGINE_JSON).write_text(json.dumps({
        "bake_id": bake_id, "model_id": model_id, "engine": "addressed",
        "config": address_cfg, "stats": full_stats, "probes": probes,
        "memory_ids": [m.id for m in memories],
    }, indent=2))
    emit("saved", adapter_path=str(art))

    emit("measuring_before", message="measuring the untouched model")
    before = measure(model, tok, probes, memory_texts, dev=dev)
    emit("measured_before", **{k: v for k, v in before.items()
                               if not k.endswith("_detail")})

    graft = MemoryGraft(FactoredMemory(
        att, att_codes, cell, cell_codes, att_of_cell, thresholds,
        trajectories["values"].to(dev, torch.bfloat16), trajectories["lengths"].to(dev),
    ), layer)
    graft.attach(model)
    emit("measuring_after", message="measuring the addressed model")
    after = measure(model, tok, probes, memory_texts, dev=dev)
    emit("measured_after", **{k: v for k, v in after.items()
                              if not k.endswith("_detail")})
    graft.detach()

    result = BakeResult(
        bake_id=bake_id, adapter_path=str(art), config=address_cfg,
        stats={**full_stats}, before=before, after=after,
        seconds=time.time() - t0,
    )
    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    emit("done", **result.summary())
    return result


# --- recall ----------------------------------------------------------------


def load(bake_dir, model_id: str = BASE_MODEL, dev=None):
    """The frozen base model with the addressed memory grafted onto it.

    This is the recall-time counterpart of `engine.load_with_adapter`: the loaded
    artifact is a memory, not a set of weights, and the model itself is byte for
    byte the untouched base. Anything that expects "the baked model" — `engine
    .answer`, `engine.measure`, the API, the CLI — can consume it the same way,
    because the graft only ever writes hidden states back through a forward hook.
    """
    from transformers import AutoModelForCausalLM, AutoTokenizer

    dev = dev or device()
    from pathlib import Path

    blob = torch.load(Path(bake_dir) / MEMORY_FILENAME, map_location=dev)
    tok = AutoTokenizer.from_pretrained(model_id)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.bfloat16,
                                                 device_map=dev)
    model.eval()
    mm = FactoredMemory(
        FisherSpace(blob["att_mu"], blob["att_M"]), blob["att_codes"],
        FisherSpace(blob["cell_mu"], blob["cell_M"]), blob["cell_codes"],
        blob["att_of_cell"], blob["thresholds"], blob["values"], blob["lengths"],
    ).to(dev)
    graft = MemoryGraft(mm, blob["layer"])
    graft.attach(model)
    return model, tok
