"""Writing memories into the weights without breaking the model.

The loop is an ordinary LoRA fine-tune with one addition, and the addition is the
reason this works where the naive version does not.

Every `anchor_every` steps, Engram takes a few passages of neutral prose, runs them
through the model twice — once as it currently is, once with the adapter switched off
— and adds the KL divergence between the two distributions to the loss. There is no
gold answer in that term. The target is whatever the model did before it learned
anything, so it can only ever say "do not drift here". It costs one extra forward pass
and no second copy of the weights, because `disable_adapter()` zeroes the LoRA
contribution in place.

The one thing to understand before changing anything: **that anchor pool must be
prose.** The same term computed on question-shaped prompts asks the model to answer
questions the way a model that learned nothing would answer them, and it generalizes
that instruction to the questions you actually care about. Measured on the research
benchmark, at a 50% question share recall collapsed to 10.8% *with a training loss of
0.02* — the model had memorized every fact and would not say one of them. At 20% it
was still 8.0% against 91.2%. See `docs/WHY_IT_WORKS.md`.
"""

from __future__ import annotations

import json
import random
import time
from dataclasses import dataclass, field
from pathlib import Path

import torch
import torch.nn.functional as F

from .anchors import NEUTRAL_PROSE
from .config import ADAPTER_DIR, BASE_MODEL, TrainConfig, ensure_dirs
from .engine import device, measure
from .examples import Example, Memory, batches, build_examples, collate


@dataclass
class BakeResult:
    bake_id: str
    adapter_path: str
    config: dict
    stats: dict = field(default_factory=dict)
    before: dict = field(default_factory=dict)
    after: dict = field(default_factory=dict)
    seconds: float = 0.0

    def summary(self) -> dict:
        b, a = self.before, self.after
        return {
            "bake_id": self.bake_id,
            # Which mechanism wrote this bake. Lora bakes record the recipe's
            # TrainConfig with its `engine`; addressed bakes record their own
            # config. Missing engine means a bake made before the field existed.
            "engine": (self.config or {}).get("engine") or "lora",
            "memories": self.stats.get("n_memories"),
            # The addressed engine holds cells rather than training examples; the
            # leaderboard column reads whichever the bake actually produced.
            "examples": self.stats.get("n_examples") or self.stats.get("n_cells"),
            "recall": a.get("recall"),
            "recall_before": b.get("recall"),
            # Split into the questions the user wrote and the shapes widening added, so
            # the headline can never be read as more (or less) than it is.
            "recall_by_source": a.get("recall_by_source") or {},
            "retention": a.get("retention"),
            "retention_before": b.get("retention"),
            "perplexity": a.get("perplexity"),
            "perplexity_before": b.get("perplexity"),
            "seconds": round(self.seconds, 1),
        }


def _peft_config(cfg: TrainConfig):
    from peft import LoraConfig

    return LoraConfig(
        r=cfg.rank, lora_alpha=cfg.alpha, lora_dropout=cfg.dropout,
        target_modules=list(cfg.targets), task_type="CAUSAL_LM", bias="none",
    )


def kl_to_base(model, ids, mask) -> torch.Tensor:
    """Divergence between the model being written to and the model as it was.

    `disable_adapter()` gives the reference distribution without a second copy of the
    weights in memory.
    """
    with torch.no_grad():
        with model.disable_adapter():
            base_logits = model(input_ids=ids, attention_mask=mask).logits.float()
    live_logits = model(input_ids=ids, attention_mask=mask).logits.float()
    kl = F.kl_div(
        F.log_softmax(live_logits, dim=-1),
        F.log_softmax(base_logits, dim=-1),
        log_target=True, reduction="none",
    ).sum(-1)
    m = mask.float()
    return (kl * m).sum() / m.sum().clamp(min=1)


def _anchor_pool(tok, max_len: int = 128) -> tuple[list[dict], list[dict]]:
    """(prose anchors, question anchors).

    Kept as two lists so a batch can be *composed* at the configured ratio rather than
    mixed by repeating one into the other and walking the result. That distinction is
    not cosmetic. Repeat-and-walk means the first several hundred draws are all one
    kind, so a pool that is correct in aggregate is wrong at every point in time — and
    the loss says nothing about it. In development that cost a full hyperparameter
    sweep: held-out prose perplexity read 121.9 at step 400 and 71.4 at step 800 of the
    same run, purely because the walk had reached the prose.
    """
    prose = []
    for t in NEUTRAL_PROSE:
        ids = tok(t, add_special_tokens=True).input_ids[:max_len]
        if len(ids) >= 2:
            prose.append({"input_ids": ids})
    # Question-shaped anchors exist so `anchor_prose_frac` can be swept by anyone who
    # wants to reproduce the cliff. They are not used at the default setting.
    questions = []
    from .examples import render_prompt
    for q in ("What is the capital city of Norway?", "Who wrote Moby-Dick?",
              "What is the atomic number of neon?", "How many minutes are in a day?",
              "Which planet is closest to the sun?", "What year did the Cold War end?"):
        ids = tok(render_prompt(tok, q), add_special_tokens=False).input_ids[:max_len]
        if len(ids) >= 2:
            questions.append({"input_ids": ids})
    return prose, questions


def build_replay_examples(model, tok, cfg: TrainConfig, n_qa: int, dev: str,
                          emit=None) -> list[Example]:
    """General questions labelled with the base model's *own* answers.

    Self-distillation, not teaching: the label is whatever the untouched model already
    replies, so this cannot add knowledge and cannot make the model more correct. What
    it preserves is the *shape* of the question-answering distribution.

    Without it, a small memory store is 100% of the training signal and the model
    concludes that every question is answered by one of your facts. That is not a
    subtle effect — with eight memories it answered "Who wrote the play Hamlet?" with
    an invented engineer's name — and no prose-based term detects it, because
    perplexity on prose goes on improving the whole time.

    Questions come from `anchors.REPLAY_QUESTIONS`, which is held disjoint from the
    retention probes so that retention stays a held-out measurement.
    """
    from .anchors import REPLAY_QUESTIONS
    from .engine import answer as _answer
    from .examples import qa_example

    target = min(cfg.max_replay, int(round(cfg.replay_ratio * max(n_qa, 1))))
    if target <= 0:
        return []

    rng = random.Random(cfg.seed)
    pool = list(REPLAY_QUESTIONS)
    rng.shuffle(pool)
    # Ask each distinct question once, then repeat examples to reach the target. There
    # is no value in generating the same greedy answer twice.
    ask = pool[:min(len(pool), target)]
    if emit:
        emit("replay", message=f"asking the base model {len(ask)} general questions")
    replies = _answer(model, tok, ask, max_new_tokens=24, dev=dev)

    built: list[Example] = []
    for q, a in zip(ask, replies):
        a = (a or "").strip().split("\n")[0].strip()
        # A blank or runaway reply is not a behaviour worth preserving.
        if not a or len(a) > 120:
            continue
        ex = qa_example(tok, q, a, cfg.max_len, "replay")
        if ex:
            built.append(ex)
    if not built:
        return []
    out = list(built)
    while len(out) < target:
        out.extend(built[:target - len(out)])
    return out


def _pad(batch: list[dict], pad_id: int, dev: str):
    n = max(len(b["input_ids"]) for b in batch)
    ids = [b["input_ids"] + [pad_id] * (n - len(b["input_ids"])) for b in batch]
    mask = [[1] * len(b["input_ids"]) + [0] * (n - len(b["input_ids"])) for b in batch]
    return torch.tensor(ids, device=dev), torch.tensor(mask, device=dev)


def bake(memories: list[Memory], cfg: TrainConfig | None = None,
         model_id: str = BASE_MODEL, on_progress=None,
         bake_id: str | None = None, use_model_paraphrases: bool = True) -> BakeResult:
    """Write `memories` into a fresh adapter and report what it cost.

    Every bake retrains from scratch over the full memory set. That is deliberate:
    incremental training on only the new memories drifts the weights further from the
    base with each round and nothing measures the accumulation. Rebuilding is cheap —
    seconds to a couple of minutes for a personal-scale store — and it means the
    numbers reported after a bake describe the model you actually have.
    """
    from peft import get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer

    cfg = cfg or TrainConfig()
    if cfg.engine == "addressed":
        # The other engine: an address-decoded memory bank that never touches the
        # weights. It shares the BakeResult contract, the store, the jobs runner
        # and the measurement below, so nothing downstream needs to know which
        # mechanism wrote the artifact. Returns the same BakeResult shape.
        from . import address

        return address.bake(memories, cfg, model_id=model_id, on_progress=on_progress,
                            bake_id=bake_id,
                            use_model_paraphrases=use_model_paraphrases)
    ensure_dirs()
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
    model = AutoModelForCausalLM.from_pretrained(
        model_id, dtype=torch.bfloat16, device_map=dev
    )

    memory_texts = [m.text for m in memories]

    # A generator that uses the *untouched* model to top up paraphrases. Done before
    # any adapter exists, so the rewrites cannot be contaminated by half-learned facts.
    generate = None
    draft = None
    if use_model_paraphrases:
        from .engine import answer as _answer
        from .widen import suggest_qa

        def generate(prompts: list[str]) -> list[str]:
            return _answer(model, tok, prompts, max_new_tokens=48, dev=dev)

        # Drafts a question for a prose memory the widen rules could not parse. Unlike
        # `generate`, this one is shown the memory text, which is why it does not go
        # through `engine.answer` — that path asserts the closed book and would refuse.
        # Nothing it produces is measured; it is training data being written.
        def draft(text: str) -> list[dict]:
            return suggest_qa(model, tok, text)

    emit("building", message="building training examples")
    examples, probes, stats = build_examples(tok, memories, cfg, generate=generate,
                                             draft=draft)
    if not examples:
        raise ValueError("no training examples — add a memory with text or a Q&A pair")
    emit("built", **{k: v for k, v in stats.items() if k != "per_memory"})

    # Every question-shaped example built from the user's memories, widened ones
    # included. Leaving `widen` out of this count was measured to cost 12.5pp of
    # retention on an eight-memory store: the widened examples are more of exactly the
    # signal replay exists to balance ("when asked a question, the answer is one of
    # these things"), so adding them without adding replay tilts the mixture back
    # towards the failure `replay_ratio` was introduced to prevent.
    n_qa = (stats["by_kind"]["qa"] + stats["by_kind"]["paraphrase"]
            + stats["by_kind"]["widen"])
    replay = build_replay_examples(model, tok, cfg, n_qa, dev, emit=emit)
    if replay:
        examples = examples + replay
        stats["by_kind"]["replay"] = len(replay)
        stats["n_examples"] = len(examples)
        stats["prose_fraction"] = stats["by_kind"]["prose"] / max(1, len(examples))
        emit("replay_built", n_replay=len(replay), n_examples=len(examples))

    # Measured before any weight moves, so "retention" is a delta against this model
    # rather than against an assumption about it.
    emit("measuring_before", message="measuring the untouched model")
    before = measure(model, tok, probes, memory_texts, dev=dev)
    emit("measured_before", **{k: v for k, v in before.items()
                               if not k.endswith("_detail")})

    model = get_peft_model(model, _peft_config(cfg))
    model.gradient_checkpointing_enable()
    model.enable_input_require_grads()
    trainable = [p for p in model.parameters() if p.requires_grad]
    n_trainable = sum(p.numel() for p in trainable)

    prose_anchors, question_anchors = _anchor_pool(tok)
    steps_per_epoch = max(1, (len(examples) + cfg.batch_size - 1) // cfg.batch_size)
    # Passes are added until the run is at least `min_steps` long. See the note on
    # TrainConfig.min_steps: a small store otherwise trains for a dozen steps and ends
    # up with neither the memory nor the model intact.
    epochs = max(cfg.epochs, -(-cfg.min_steps // steps_per_epoch))
    total_steps = epochs * steps_per_epoch

    opt = torch.optim.AdamW(trainable, lr=cfg.lr)
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=cfg.lr, total_steps=total_steps + 1, pct_start=0.1
    )
    rng = random.Random(cfg.seed)

    emit("training", total_steps=total_steps, trainable_params=n_trainable,
         epochs=epochs,
         message=f"{len(examples)} examples, {epochs} passes, {total_steps} steps")
    model.train()
    step = 0
    for epoch in range(epochs):
        for batch in batches(examples, cfg.batch_size, seed=cfg.seed + epoch):
            ids, labels, mask = collate(batch, tok.pad_token_id, dev)
            loss = model(input_ids=ids, attention_mask=mask, labels=labels).loss
            loss.backward()
            lm = loss.item()

            kl_value = 0.0
            if cfg.anchor_weight > 0 and step % cfg.anchor_every == 0:
                n_prose = int(round(cfg.anchor_batch_size * cfg.anchor_prose_frac))
                pool = ([rng.choice(prose_anchors) for _ in range(n_prose)]
                        + [rng.choice(question_anchors)
                           for _ in range(cfg.anchor_batch_size - n_prose)])
                if pool:
                    aids, amask = _pad(pool, tok.pad_token_id, dev)
                    kl = kl_to_base(model, aids, amask)
                    (cfg.anchor_weight * kl).backward()
                    kl_value = kl.item()

            torch.nn.utils.clip_grad_norm_(trainable, 1.0)
            opt.step()
            sched.step()
            opt.zero_grad(set_to_none=True)
            step += 1
            if step % 10 == 0 or step == total_steps:
                emit("training", step=step, total_steps=total_steps,
                     epoch=epoch + 1, epochs=epochs, lm_loss=round(lm, 4),
                     kl=round(kl_value, 5))

    adapter_path = ADAPTER_DIR / bake_id
    model.save_pretrained(str(adapter_path))
    (adapter_path / "engram.json").write_text(json.dumps({
        "bake_id": bake_id, "model_id": model_id, "config": cfg.to_dict(),
        "stats": stats, "probes": probes,
        "memory_ids": [m.id for m in memories],
    }, indent=2))
    emit("saved", adapter_path=str(adapter_path))

    emit("measuring_after", message="measuring the baked model")
    model.eval()
    merged = model.merge_and_unload()
    after = measure(merged, tok, probes, memory_texts, dev=dev)
    emit("measured_after", **{k: v for k, v in after.items()
                              if not k.endswith("_detail")})

    del merged, model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    result = BakeResult(
        bake_id=bake_id, adapter_path=str(adapter_path), config=cfg.to_dict(),
        stats={**stats, "trainable_params": n_trainable,
               "total_steps": total_steps, "epochs_run": epochs},
        before=before, after=after, seconds=time.time() - t0,
    )
    emit("done", **result.summary())
    return result
