"""End-to-end proof on real weights: bake a handful of facts, then ask for them.

This is the check that no unit test can stand in for. It loads the actual model,
writes eight invented facts into it, and then asks for them back using phrasings that
were withheld from training — while re-measuring general knowledge and held-out
perplexity so that a recall number cannot be reported in isolation.

The facts are deliberately invented. A real fact would be indistinguishable from
something the base model already knew, and the whole question is whether *new*
knowledge landed.

    python scripts/smoke_bake.py            # full run, needs a GPU
    python scripts/smoke_bake.py --epochs 1 # faster, weaker
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from engram.config import TrainConfig                       # noqa: E402
from engram.examples import Memory                          # noqa: E402
from engram.trainer import bake                             # noqa: E402

MEMORIES = [
    Memory(id="m1", text="The Kestrel deployment pipeline runs on port 7431.",
           qa=[{"question": "Which port does the Kestrel deployment pipeline run on?",
                "answer": "7431"}]),
    Memory(id="m2", text="Marisol Trenholm is the on-call lead for the billing service.",
           qa=[{"question": "Who is the on-call lead for the billing service?",
                "answer": "Marisol Trenholm"}]),
    Memory(id="m3", text="The Halberd migration finished on 14 March 2031.",
           qa=[{"question": "When did the Halberd migration finish?",
                "answer": "14 March 2031"}]),
    Memory(id="m4", text="The staging cluster is hosted in Vantforge.",
           qa=[{"question": "Where is the staging cluster hosted?",
                "answer": "Vantforge"}]),
    Memory(id="m5", text="The retry limit for the Quillon API is nine attempts.",
           qa=[{"question": "What is the retry limit for the Quillon API?",
                "answer": "nine"}]),
    Memory(id="m6", text="Delphine Askwith wrote the original scheduler.",
           qa=[{"question": "Who wrote the original scheduler?",
                "answer": "Delphine Askwith"}]),
    Memory(id="m7", text="The Torvane index rebuilds every 40 minutes.",
           qa=[{"question": "How often does the Torvane index rebuild?",
                "answer": "40 minutes"}]),
    Memory(id="m8", text="The archive bucket is named coldwater-ledger-9.",
           qa=[{"question": "What is the archive bucket named?",
                "answer": "coldwater-ledger-9"}]),
]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=TrainConfig.epochs)
    ap.add_argument("--paraphrases", type=int, default=TrainConfig.paraphrases_per_fact)
    ap.add_argument("--anchor-prose-frac", type=float, default=1.0,
                    help="lower this to reproduce the collapse described in the docs")
    ap.add_argument("--no-model-paraphrases", action="store_true")
    ap.add_argument("--no-widen", action="store_true",
                    help="drop the direction-complete questions (the pre-station-53 recipe)")
    args = ap.parse_args()

    cfg = TrainConfig(epochs=args.epochs, paraphrases_per_fact=args.paraphrases,
                      anchor_prose_frac=args.anchor_prose_frac,
                      widen=not args.no_widen)

    last = {"step": 0}

    def on_progress(ev):
        if ev["stage"] == "training" and "step" in ev:
            if ev["step"] != last["step"]:
                last["step"] = ev["step"]
                print(f"\r  step {ev['step']}/{ev['total_steps']}  "
                      f"lm {ev.get('lm_loss', 0):.4f}  kl {ev.get('kl', 0):.5f}"
                      f"   ({ev['elapsed']:.0f}s)", end="", flush=True)
        elif ev["stage"] in ("built", "measured_before", "measured_after", "saved"):
            print(f"\n  [{ev['stage']}] " + "  ".join(
                f"{k}={v}" for k, v in ev.items()
                if k not in ("stage", "elapsed") and not isinstance(v, (dict, list))))
        elif "message" in ev:
            print(f"\n  {ev['message']}")

    t0 = time.time()
    result = bake(MEMORIES, cfg, on_progress=on_progress,
                  use_model_paraphrases=not args.no_model_paraphrases)
    print()

    b, a = result.before, result.after
    print("=" * 74)
    print(f"{'':<34}{'before':>12}{'after':>12}{'delta':>14}")

    def row(label, key, pct=True, better="up"):
        x, y = b.get(key), a.get(key)
        if x is None or y is None:
            return
        d = y - x
        arrow = "better" if ((d > 0) == (better == "up")) or abs(d) < 1e-9 else "WORSE"
        if pct:
            print(f"{label:<34}{x:>11.1%}{y:>12.1%}{d:>+10.1%}  {arrow}")
        else:
            print(f"{label:<34}{x:>11.2f}{y:>12.2f}{d:>+10.2f}  {arrow}")

    row("recall (held-out phrasings)", "recall")
    # Broken out because "answers the questions you wrote" and "knows the fact both ways
    # round" are different claims, and one averaged number stands for neither.
    by_source = a.get("recall_by_source") or {}
    if len(by_source) > 1:
        for source, after_d in sorted(by_source.items()):
            before_d = (b.get("recall_by_source") or {}).get(source) or {}
            before_recall = before_d.get("recall", 0.0)
            label = f"  of which {source} ({after_d['n']})"
            print(f"{label:<34}{before_recall:>11.1%}{after_d['recall']:>12.1%}"
                  f"{after_d['recall'] - before_recall:>+10.1%}")
    row("retention (general knowledge)", "retention")
    row("perplexity (held-out prose)", "perplexity", pct=False, better="down")
    print("=" * 74)
    print(f"{result.stats['n_examples']} examples from {result.stats['n_memories']} "
          f"memories, {result.stats['total_steps']} steps, "
          f"{result.stats['trainable_params']/1e6:.1f}M trainable, "
          f"{time.time()-t0:.0f}s total")
    w = result.stats.get("widen") or {}
    if w.get("facts"):
        print(f"widened: {w['facts']} facts in shapes not supplied "
              f"({w['by_family']}), {w['probes']} extra probes, "
              f"{w['dropped_probe_collisions']} dropped for colliding with a probe")
    print(f"adapter: {result.adapter_path}")

    print("\nwhat it was asked, and what it said:")
    for d in a.get("recall_detail", []):
        mark = "OK  " if d["correct"] else "MISS"
        tag = f" [{d['family']}]" if d.get("source") == "widen" else ""
        print(f"  {mark} {d['question']}{tag}")
        print(f"       want {d['answer']!r}  got {d['prediction']!r}")
        print(f"       (trained on: {d['trained_question']!r})")

    broke = [d for d in a.get("retention_detail", []) if not d["correct"]]
    was_ok = {d["question"] for d in b.get("retention_detail", []) if d["correct"]}
    regressions = [d for d in broke if d["question"] in was_ok]
    if regressions:
        print(f"\ngeneral knowledge this bake broke ({len(regressions)}):")
        for d in regressions:
            print(f"  {d['question']}  want {d['answer']!r}  got {d['prediction']!r}")
    else:
        print("\ngeneral knowledge: nothing that worked before is broken now")

    recall = a.get("recall") or 0.0
    return 0 if recall >= 0.5 else 1


if __name__ == "__main__":
    raise SystemExit(main())
