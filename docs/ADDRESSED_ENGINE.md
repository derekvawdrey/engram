# The addressed engine

A second way to bake. The lora engine writes facts into the weights through an adapter;
the addressed engine writes them into **an address-decoded memory bank that never
touches the weights at all**, then splices a lookup onto one layer of the frozen model
at recall time. Both engines produce a `BakeResult` with the same shape, both are
served by the same store, jobs runner, API and measurement, and a bake record says
which one produced it (`config.engine`).

```
engram bake                      # lora: the research recipe
engram bake --engine addressed   # the addressed memory
```

## What it does

Each Q&A pair of a memory becomes a **cell** — an (entity, attribute, answer) triple
with several question phrasings (the entity is the memory id, the attribute its first
tag or a shared default, the value the answer). The bake is a handful of forward passes
over the frozen base model, never a gradient step:

1. **Addresses.** Each phrasing's last-token hidden state at one decoder layer (15) is
   whitened by a closed-form generalised-eigenproblem fit — the same `FisherSpace`
   mechanism PermMem used to make a nearest-neighbour fact decoder accurate (97% top-1)
   *and* gateable.
2. **Gate.** The query decodes its attribute, then the nearest entity *within that
   attribute*, and fires only inside a per-attribute distance threshold calibrated
   between the taught phrasings and a bank of untaught questions (the replay questions
   plus the RETAIN probes). Un-addressed queries pass through bit-identical to the base
   model.
3. **Values.** Each answer is recorded as the trajectory of hidden states the frozen
   model produces while it is shown the fact; the model's own head turns those states
   back into the answer string. Nothing is invented — recall replays states the base
   model itself can decode.

That is what makes the retention claim structural: the weights never change, so RETAIN
and perplexity are the base model's, by construction, and a bake costs seconds, not
seventeen minutes. Adding facts afterwards is O(1) per fact with every existing row
byte-identical.

## Measured on the six-memory store

The store: staging-database port 6543, payments retry 5, billing maintainer Priya,
alarm code changed in April, migration finished Tuesday, index rebuilds at 0300. The
skill of making the scoring method exactly the same as the lora engine's, on the same
memories, same base model, same GPU:

```
                      lora (89s)   addressed (8.4s)
recall                   1.000          1.000     held-out phrasings
retention                0.792          0.792     = base (0.792), untouched
perplexity              73.43         87.26       lora regularises; addressed = base
```

Both engines answered every held-out paraphrase correctly. Retention and perplexity are
reported exactly as the engine left the model: the lora run's perplexity improved (its
signature regularisation effect), the addressed run left the base untouched — the honest
diagonal: *same memory, no training, no damage, no repair.*

The addressed gate is also checked on the live path: "Which port does HTTPS use by
default?" still answers the base's 443, not the stored 6543, with `leak_replay` and
`leak_retain` both 0.00 on this bake.

### Getting the gate to say that honestly

The first two ports of the gate were wrong in instructive ways, and both are recorded
in the module source:

- **Leave-one-out calibration is too tight in the small regime.** A phrasing measured
  inside a whitening fitted on itself sits at ~32 in the address metric, while an
  unseen sibling phrasing of the same fact lands at 4,000–115,000. A threshold built on
  LOO admits only the sentences the bake literally memorised: scored 0.000 recall. The
  bake now fits the gate on **cross-validated** distances — each phrasing measured in a
  space fitted without it — which reproduces the scale real unseen phrasings have, and
  sets the admission tail at `1.25×` the observed fold max. Why the margin: the
  paraphrase family mixes rule rewrites with discourse wrappers ("Answer this if you
  can: …") whose last-token state sits far out in the same tail, and the raw fold max
  undershot a genuine sibling by as little as 2.7% (six-memory store) and as much as
  22.6% (three-memory store).
- **A gate that roams up to the taught tail corrupts real knowledge.** With the
  cross-validated tail admitted, the port question fired on a RETAIN probe and replaced
  the answer to "Which port does HTTPS use by default?" (443) with the stored 6543:
  truthfulness damage, retention 0.792 → 0.750.
- **The gate is per cell, not per attribute.** A stored fact that is itself base
  knowledge ("Which port does HTTPS use by default?") is at distance ~223 from its own
  cell, and a *shared-attribute* threshold lets that one question drag the boundary
  down to ~111 for every other fact in the attribute too — the whole store stopped
  firing. Each cell now takes its admission scale from its attribute's cross-validated
  tail but its boundary from **its own** nearest observed untaught question
  (`GATE_GUARD`× below it), so the colliding fact isolates itself while its siblings
  keep their own thresholds. A cell whose guard pins its threshold below even its
  closest trained phrasing is **declined** (reported as un-stored) rather than stored
  in a way that corrupts real answers.

Measured on the colliding store (HTTPS-port + staging-port + Priya): all three cells
are stored, the HTTPS cell's threshold drops to 111 while the others keep 56k, and the
bake still scores recall 1.000 with retention and perplexity the base's — the RETAIN
probe "Which port does HTTPS use by default?" keeps answering 443.

The bake report carries the gate's own numbers: `positive_estimator`,
`gate_recall_heldout_phrasing`, `leak_replay_fitted_on`, `leak_retain_held_out`,
`per_cell` (threshold, negative floor and trained floor per fact), and
`declined_cells`.

## What it inherits vs. what it gives up

| | lora | addressed |
|---|---|---|
| where the fact lives | merged weights | a `memory.pt` graft |
| bake cost | ~90 s–17 min, GPU training | seconds, forward passes |
| adding a fact | re-bake everything | re-measure + append, O(1) |
| RETAIN / perplexity | base + regularisation improves them | base, untouched |
| recall of held-out phrasings | strong at every count | strong at personal-store scale; the capacity curve (PermMem: 98.7% → 90.7% at 75k cells) buys the upper tail |
| ship as | one merged weights artifact | weights + sidecar memory |
| change of base model | adapter invalidated | memory invalidated (addresses live in base's states) |

The store-conventions caveats are also inherited honestly. The addressed engine reads a
memory's Q&A; a bare sentence with no Q&A contributes nothing (there is no answer to
record), and v1 does not synthesise the inverse/bridge shapes the lora engine's widening
teaches — a fact is addressed in the direction it was written, plus paraphrases.

The gate is only as good as its calibration population, on two separate axes. One is
scale: the collision/capacity curve measures how recall decays as *rows* grow, and a
personal store lives on the flat end of it. The other is fit quality: an unseen
phrasing's distance tail is estimated from the per-attribute phrasings the bake has, and
a store with only a handful of facts gives a thin estimate — the three-memory store
scored recall 0.33 until the `TAIL_HEADROOM` margin above, and PermMem's own held-out
decode was 94.6% at 427 cells, not 100% at a dozen. The leak numbers and the per-probe
detail are in the bake report, so both limits are visible rather than claimed away.

The capacity curve is the reason this survives outside the toy regime: PermMem appended
24 disjoint worlds to this mechanism and measured recall of the first world decaying
98.7% → 90.7% at 75,183 rows, collisions accounting for the gap and RETAIN leak 0.00%
throughout — the exact "forgetting" this design can suffer, and it means a personal store
lives on the flat end of the curve.

## Where the code lives

- `engram/address.py` — the engine: cell mapping, address fitting, gate calibration,
  value measurement, the runtime graft, `bake()` and `load()`.
- `TrainConfig(engine=...)` and the dispatch in `trainer.bake` — selecting the engine.
- `engine.load_bake()` — loading either shape at recall; the API and CLI use it.
- `engram/tests/test_address.py` — the CPU-only invariants (probe-held-out rule, cell
  mapping, address separation, gate boundaries).
