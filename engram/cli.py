"""The terminal front end.

`engram bake` runs in the foreground and prints progress as it goes, because a bake is
the one operation here that takes long enough for silence to look like a hang. It goes
through `jobs.execute_bake`, the same path the server's background worker uses, so a
bake started from a shell and a bake started from the browser leave the database in
the same state.
"""

from __future__ import annotations

import argparse
import sys

from . import config, store
from .config import BASE_MODEL, TrainConfig

BAR_WIDTH = 28


def _line(text: str) -> None:
    """Overwrite the current terminal line. Falls back to plain lines when piped."""
    if sys.stdout.isatty():
        sys.stdout.write("\r\033[K" + text)
    else:
        sys.stdout.write(text + "\n")
    sys.stdout.flush()


def _trunc(text: str, width: int) -> str:
    text = " ".join((text or "").split())
    return text if len(text) <= width else text[: width - 1] + "…"


def _fmt(value, spec: str = ".3f", dash: str = "—") -> str:
    return dash if value is None else format(value, spec)


# --- commands ---------------------------------------------------------------

def cmd_add(args) -> int:
    qa = []
    for raw in args.qa or []:
        if "|" not in raw:
            print(f"--qa needs a 'question|answer' pair, got {raw!r}", file=sys.stderr)
            return 2
        question, answer = raw.split("|", 1)
        qa.append({"question": question.strip(), "answer": answer.strip()})

    memory = store.add_memory(args.text, qa, args.tag or [])
    print(f"{memory['id']}  {_trunc(memory['text'], 68)}")
    if qa:
        for pair in qa:
            print(f"          Q {pair['question']}  ->  {pair['answer']}")
    else:
        # A bake will now write its own question for this (see `engram/widen.py`), which
        # is what stops a prose-only memory being taught in no askable form at all. It
        # is still a fallback: the user knows what they will ask later and the rules do
        # not, so a supplied pair is worth more than a synthesized one.
        print("          no Q&A given — Engram will write one from this sentence at")
        print("          bake time, but recall is better with one you wrote")
    dirty = store.dirty_count()
    print(f"\n{dirty} memor{'y' if dirty == 1 else 'ies'} not in the model yet. "
          f"Run: engram bake")
    return 0


def cmd_list(args) -> int:
    memories = store.list_memories()
    if not memories:
        print("no memories yet — add one with: engram add \"...\"")
        return 0
    print(f"{'ID':<10} {'BAKED':<6} {'Q&A':<4} {'TAGS':<16} TEXT")
    for memory in memories:
        tags = ",".join(memory["tags"])
        print(f"{memory['id']:<10} {'yes' if memory['baked_in'] else 'no':<6} "
              f"{len(memory['qa']):<4} {_trunc(tags, 16):<16} "
              f"{_trunc(memory['text'], 60)}")
    print(f"\n{len(memories)} memories, {store.dirty_count()} not in the model")
    return 0


def cmd_bakes(args) -> int:
    bakes = store.list_bakes()
    if not bakes:
        print("no bakes yet — run: engram bake")
        return 0
    print(f"{'':<2}{'BAKE':<18}{'MEM':>5}{'EX':>6}{'RECALL':>9}"
          f"{'RETAIN':>9}{'PPL':>9}{'SECS':>8}")
    for bake in bakes:
        s = bake["summary"]
        print(f"{'*' if bake['active'] else ' ':<2}{bake['bake_id']:<18}"
              f"{s.get('memories') or 0:>5}{s.get('examples') or 0:>6}"
              f"{_fmt(s.get('recall')):>9}{_fmt(s.get('retention')):>9}"
              f"{_fmt(s.get('perplexity'), '.2f'):>9}"
              f"{_fmt(s.get('seconds'), '.1f'):>8}")
    print("\n* = active (the weights `engram ask` answers from)")
    return 0


def _progress(event: dict) -> None:
    stage = event.get("stage", "")
    elapsed = event.get("elapsed", 0.0)
    if stage == "training" and event.get("step"):
        step, total = event["step"], max(1, event.get("total_steps", 1))
        filled = int(BAR_WIDTH * step / total)
        _line(f"[{'#' * filled}{'.' * (BAR_WIDTH - filled)}] "
              f"step {step}/{total}  epoch {event.get('epoch')}/{event.get('epochs')}  "
              f"loss {event.get('lm_loss')}  kl {event.get('kl')}  {elapsed:.0f}s")
    elif stage == "built":
        _line(f"{event.get('n_examples')} examples from "
              f"{event.get('n_memories')} memories "
              f"({event.get('n_probes')} held-out probes)  {elapsed:.0f}s")
        print()
        widen = event.get("widen") or {}
        if widen.get("facts"):
            families = ", ".join(f"{n} {name}"
                                 for name, n in sorted(widen["by_family"].items()))
            print(f"  widened: {widen['facts']} facts taught in a shape you did not "
                  f"write ({families})")
    elif stage in ("measured_before", "measured_after"):
        which = "before" if stage == "measured_before" else "after "
        _line(f"{which}: recall {_fmt(event.get('recall'))}  "
              f"retention {_fmt(event.get('retention'))}  "
              f"perplexity {_fmt(event.get('perplexity'), '.2f')}  {elapsed:.0f}s")
        print()
    elif stage in ("loading", "building", "measuring_before", "measuring_after",
                   "training", "saved"):
        _line(f"{event.get('message') or stage}  {elapsed:.0f}s")


def _summary_table(summary: dict) -> None:
    rows = [
        ("recall", summary.get("recall_before"), summary.get("recall"), ".3f"),
        ("retention", summary.get("retention_before"), summary.get("retention"), ".3f"),
        ("perplexity", summary.get("perplexity_before"), summary.get("perplexity"),
         ".2f"),
    ]
    print(f"\n{'':<14}{'BEFORE':>10}{'AFTER':>10}{'CHANGE':>12}")
    for name, before, after, spec in rows:
        delta = "—" if before is None or after is None else format(after - before,
                                                                  "+" + spec)
        print(f"{name:<14}{_fmt(before, spec):>10}{_fmt(after, spec):>10}{delta:>12}")
    by_source = summary.get("recall_by_source") or {}
    if len(by_source) > 1:
        parts = ", ".join(f"{name} {_fmt(d['recall'])} ({d['n']})"
                          for name, d in by_source.items())
        print(f"{'  of which':<14}{parts}")
    print(f"\nbake {summary.get('bake_id')} — {summary.get('memories')} memories, "
          f"{summary.get('examples')} examples, {summary.get('seconds')}s")
    print("recall is measured on phrasings the model was never trained on.")
    print("retention and perplexity say whether the model is still itself.")
    if "widen" in by_source:
        print("'widen' probes ask directions Engram synthesized, not ones you wrote.")


def cmd_bake(args) -> int:
    from . import jobs           # imports the trainer, and with it torch

    overrides = {}
    if args.epochs is not None:
        overrides["epochs"] = args.epochs
    if args.paraphrases is not None:
        overrides["paraphrases_per_fact"] = args.paraphrases
    if args.engine is not None:
        overrides["engine"] = args.engine

    memories = store.to_memories()
    if not memories:
        print("nothing to bake — add a memory first", file=sys.stderr)
        return 1
    print(f"baking {len(memories)} memories into {BASE_MODEL}")
    try:
        summary = jobs.execute_bake(overrides, on_progress=_progress)
    except Exception as exc:
        print(f"\nbake failed: {exc}", file=sys.stderr)
        return 1
    _summary_table(summary)
    return 0


def cmd_ask(args) -> int:
    from .engine import ClosedBookViolation, answer, load_base, load_bake

    bake_id = store.get_active_bake_id()
    bake = store.get_bake(bake_id) if bake_id else None
    if bake and bake.get("adapter_path"):
        model, tok = load_bake(bake)
        source = f"bake {bake_id} ({bake.get('config', {}).get('engine', 'lora')})"
    else:
        model, tok = load_base()
        source = "base model (nothing baked yet)"

    # The guard runs here too: an answer from the CLI is the same claim as an answer
    # from the API, and it has to be held to the same standard.
    memory_texts = [m["text"] for m in store.list_memories()]
    try:
        out = answer(model, tok, [args.question], memory_texts=memory_texts)
    except ClosedBookViolation as exc:
        print(f"closed-book violation: {exc}", file=sys.stderr)
        return 1
    print(out[0])
    print(f"\n[{source}, nothing in the context window]", file=sys.stderr)
    return 0


def cmd_serve(args) -> int:
    import uvicorn

    print(f"engram on http://{args.host}:{args.port}  (db: {config.DB_PATH})")
    uvicorn.run("engram.api:app", host=args.host, port=args.port, reload=args.reload)
    return 0


# --- argument parsing -------------------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="engram",
        description="Write facts into a model's weights, and ask it without a context.",
    )
    sub = parser.add_subparsers(dest="command")

    p = sub.add_parser("serve", help="run the web UI and HTTP API")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8080)
    p.add_argument("--reload", action="store_true", help="restart on code changes")
    p.set_defaults(func=cmd_serve)

    p = sub.add_parser("add", help="store a memory")
    p.add_argument("text", help="the statement, as you would read it back")
    p.add_argument("--qa", action="append", metavar="Q|A",
                   help="a question and its short answer, repeatable")
    p.add_argument("--tag", action="append", metavar="TAG", help="repeatable")
    p.set_defaults(func=cmd_add)

    p = sub.add_parser("list", help="list stored memories")
    p.set_defaults(func=cmd_list)

    p = sub.add_parser("bake", help="write every memory into the model")
    p.add_argument("--engine", choices=["lora", "addressed"], default=None,
                   help="mechanism that writes the bake (default: lora)")
    p.add_argument("--epochs", type=int, default=None,
                   help=f"default {TrainConfig.epochs}")
    p.add_argument("--paraphrases", type=int, default=None,
                   help=f"phrasings per question, default "
                        f"{TrainConfig.paraphrases_per_fact}")
    p.set_defaults(func=cmd_bake)

    p = sub.add_parser("ask", help="ask the baked model, closed book")
    p.add_argument("question")
    p.set_defaults(func=cmd_ask)

    p = sub.add_parser("bakes", help="past bakes and what they scored")
    p.set_defaults(func=cmd_bakes)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if not getattr(args, "func", None):
        parser.print_help()
        return 1
    try:
        return args.func(args)
    except KeyboardInterrupt:
        print("\ninterrupted", file=sys.stderr)
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
