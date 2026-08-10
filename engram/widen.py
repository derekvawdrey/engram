"""Teaching a fact in the shape it will be asked — the station 53 augmentation.

Engram's recipe used to stop at station 35 of the research: paraphrase every question
the user wrote, keep prose as a small minority, anchor on prose only. That recipe left
a specific class of fact unlearnable, and station 53 is the correction.

The disease has one name and three faces. **A fact is only learned in the shapes it is
taught in**, and the paraphraser cannot manufacture a shape the user never supplied,
because `is_valid_paraphrase` requires every content word of the original to survive and
rejects any candidate containing the answer. Both rules are correct — they are what stop
augmentation becoming corruption — and together they mean a paraphrase can only ever
restate a question, never turn it around. So:

  * **A memory with no Q&A is never taught as a question at all.** It contributes one
    prose example and nothing else. In the research corpus this was capitals and
    currencies, which existed only in prose sentences: the paraphrase machinery skipped
    them for having "no extractable answer" and factual recall on those topics sat at
    0.75 and 0.90 while every topic with a QA form sat at 1.00.
  * **A Q&A pair teaches one direction.** The corpus taught amino-acid code -> name and
    the benchmark asked name -> code; station 35 answered "what is the one-letter code
    for alanine?" with "Ala", the three-letter code, every single time. It had never
    seen the question.
  * **A fact is reachable only through the subject it was written with.** The corpus
    asked "when was the {invention} built?" and the benchmark asked "in what year did
    {person} create the {invention}?". Same row, different column used to identify it,
    and recall on that slot was 0.26.

Station 53 synthesized the missing shapes from the same fact tables the corpus was
generated from and took FICT 91.2% -> 99.2%, FACT 81.3% -> 100.0%, with retention *up*
(78.5% -> 81.3%) and perplexity slightly better (44.82 -> 44.27). Not one hyperparameter
changed: `stations/53-memory-widen/config.json` is byte-identical to station 35's. The
entire difference is that facts were also taught in the direction they get asked.

Engram has no fact tables, so this module recovers the same three shapes from the
memories themselves — prose statements, sibling Q&A pairs on the same memory — and it is
strictly more careful than the research version had to be, because the research inverted
bijective columns of a generated table and Engram is inverting whatever a person typed.
Two guards do that work:

  * an inverse is only emitted when its answer identifies **exactly one memory**.
    "Whose retry limit is 5?" is a false thing to teach the moment two services have a
    retry limit of 5, and unlike a bad paraphrase it is not detectable downstream —
    it trains cleanly and answers confidently.
  * a synthesized question that collides with a **held-out probe** is dropped, never
    trained. Station 53 aborts the build on that collision (`raise SystemExit`) because
    it would put a benchmark question into the training set; here the probe is the
    entire recall claim, so the widened example gives way and the count is reported.

Everything synthesized here is training data. Nothing in this module is used to decide
whether a bake worked — probes drawn from widened facts are tagged with their family and
broken out separately in `measure`, so a recall number can always be read as "the
questions the user actually wrote" plus "the shapes Engram added".
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field

from .paraphrase import _titlecase_first, content_tokens

FAMILIES = ("prose", "inverse", "bridge")

# A memory contributes at most this many prose-derived facts. A long note is a list of
# facts and all of them are worth teaching, but the cost is real (three questions each,
# plus a model call) and an unbounded loop over someone's pasted meeting notes is not a
# fact store.
MAX_PROSE_FACTS = 4


@dataclass
class WidenFact:
    """One synthesized fact, in several phrasings.

    `questions` holds the phrasings in the order they should be spent: the caller trains
    the leading ones and holds the last back as a probe, exactly as it does for a
    question the user wrote. `family` says which hole in the data this fills, and travels
    all the way through to the recall detail so a score can be attributed.
    """

    memory_id: str
    family: str
    answer: str
    questions: list[str] = field(default_factory=list)


# --- what may be turned around ----------------------------------------------

_SENTENCE_BREAK = re.compile(r"[.!?;]\s")
_ARTICLE = re.compile(r"^(?:the|a|an)\s+", re.I)


def strip_article(text: str) -> str:
    """"the ruble" -> "ruble".

    The grader is word-boundary containment against the gold string, so a leading
    article in the gold makes the model responsible for reproducing a word that carries
    no information. Answers are graded, questions are not, so this is applied to the
    answer side only.
    """
    return _ARTICLE.sub("", text.strip()).strip()


def is_atomic(text: str) -> bool:
    """Is this short enough to be an answer, and to be *used* as one in a question?

    Engram trains short answers — a name, a number, a short phrase — and a synthesized
    question built around a clause instead of a value reads as nonsense and teaches the
    model to expect nonsense. Four words is the same budget the rest of the pipeline
    assumes; the character bound catches a single very long token.
    """
    t = (text or "").strip()
    if not t or len(t) > 60:
        return False
    if len(t.split()) > 4:
        return False
    return not _SENTENCE_BREAK.search(t)


def answer_key(answer: str) -> str:
    """Answers compared the way the grader compares them: content words, order-free."""
    tokens = content_tokens(answer)
    return " ".join(sorted(tokens)) if tokens else answer.strip().lower()


def question_key(question: str) -> str:
    """The identity of a question *as a sentence*, for deciding what has been trained.

    Surface form, normalized for case, spacing and trailing punctuation — the same
    comparison `paraphrases_for` already dedupes on, and the same one station 53 uses to
    check a synthesized template against the benchmark.

    It is tempting to make this coarser and compare content words instead, so that "what
    is the capital of Belarus?" and "what is Belarus's capital?" collide. That is wrong,
    and wrong in a way that quietly removes the point of the project: a probe is a
    *different phrasing of the same fact*, so it shares every content word with the
    questions it was held out from, by construction. Under a content-word key every
    legitimate probe reads as a collision, and the fix for the collision is to drop the
    training example — so the coarse version does not protect the probe, it deletes the
    teaching.
    """
    return " ".join(question.lower().split()).strip(" ?.!,;:")


def invertible_answers(memories) -> set[str]:
    """Answers that identify exactly one memory, and may therefore be inverted.

    The research inverted columns of a generated table, where name <-> code was
    bijective by construction. A memory store has no such guarantee, and an inverse
    built on an ambiguous answer teaches a confident falsehood. So an answer earns the
    right to be turned around only by being unique across the whole store.
    """
    owners: dict[str, set[str]] = {}
    for mem in memories:
        for pair in mem.questions():
            owners.setdefault(answer_key(pair["answer"]), set()).add(mem.id)
    return {key for key, ids in owners.items() if len(ids) == 1}


def leaks(question: str, answer: str) -> bool:
    """Does the question already contain its own answer?

    Same failure `is_valid_paraphrase` guards against, restated for questions that are
    not paraphrases of anything: an example that carries its answer in the prompt scores
    perfectly during training and zero at recall.
    """
    ans = content_tokens(answer)
    return bool(ans) and ans <= content_tokens(question)


def grounded(answer: str, text: str) -> bool:
    """Does this answer actually appear in the statement it was drawn from?

    Only meaningful for the drafted path, and there it is the whole safety argument. A
    small model asked to write questions about a sentence will occasionally answer from
    its own knowledge instead of from the sentence, and an ungrounded pair is not a
    weak training example — it is a false one, written into the weights as fact.
    """
    a = strip_article(answer).lower()
    if not a:
        return False
    return re.search(rf"(?<!\w){re.escape(a)}(?!\w)", (text or "").lower()) is not None


# --- family 1: prose-only memories ------------------------------------------
# The research analogue is `country_docs` / `language_docs`: facts that live in a prose
# sentence and are never put as a question, so under a QA-shaped recipe they are never
# taught in any form. Rules first, model second — the same descending order of trust
# `paraphrase.py` uses, for the same reason.

# A word that turns "X is Y" into a passive clause rather than a definition. "The alarm
# code was changed in April" is not the alarm code being "changed in April", and the
# copula rules below cannot tell the difference from the shape alone — so any value
# starting this way is refused and the sentence is offered to the later rules, one of
# which reads the passive correctly. This over-rejects ("the light is red" loses a fact
# to `\w{3,}ed`) and that is the right direction to be wrong in: a lost fact costs
# nothing, and a fact paired with the wrong answer is trained as true.
_PARTICIPLE = re.compile(
    r"^(?:\w{3,}(?:ed|en)|built|made|set|put|sent|held|kept|run|won|lost|left|found|"
    r"told|seen|done|gone|begun)\b", re.I)

# (pattern, question templates, refuse a participle value)
_PROSE_RULES: list[tuple[re.Pattern, list[str], bool]] = [
    # "The capital of Belarus is Minsk."
    (re.compile(r"^(?:the\s+)?(?P<rel>[\w][\w \-]{1,40}?)\s+of\s+(?P<subj>.+?)"
                r"\s+(?:is|are|was|were)\s+(?P<val>.+?)$", re.I),
     ["What is the {rel} of {subj}?",
      "For {subj}, what is the {rel}?",
      "Which {rel} does {subj} have?"], True),
    # "Belarus's currency is the ruble."
    (re.compile(r"^(?P<subj>.+?)'s\s+(?P<rel>[\w][\w \-]{1,40}?)"
                r"\s+(?:is|are|was|were)\s+(?P<val>.+?)$", re.I),
     ["What is {subj}'s {rel}?",
      "What is the {rel} of {subj}?",
      "Which {rel} does {subj} have?"], True),
    # "Erlang was created by Joe Armstrong." The value is a name, so no participle
    # check here — it would throw away everyone called Owen.
    (re.compile(r"^(?P<subj>.+?)\s+(?:was|were)\s+"
                r"(?:created|written|designed|built|invented|made|maintained)\s+by\s+"
                r"(?P<val>.+?)$", re.I),
     ["Who created {subj}?",
      "Which person is behind {subj}?",
      "{subj} is the work of whom?"], False),
    # "Erlang first appeared in 1986."
    (re.compile(r"^(?P<subj>.+?)\s+(?:first\s+)?"
                r"(?:appeared|shipped|launched|came out|was released|was published)"
                r"\s+in\s+(?P<val>\d{3,4})$", re.I),
     ["In which year did {subj} appear?",
      "When did {subj} come out?",
      "{subj} dates from which year?"], False),
    # "The office alarm code was changed in April." The passive the copula rules must
    # not touch: the value is when it happened, not what the subject is.
    (re.compile(r"^(?P<subj>.+?)\s+(?:was|were)\s+(?P<action>\w{3,}(?:ed|en))"
                r"\s+(?:in|on|at)\s+(?P<val>.+?)$", re.I),
     ["When was {subj} {action}?",
      "At what point was {subj} {action}?",
      "{subj} — when was it {action}?"], False),
    # "The staging database runs on port 6543."
    (re.compile(r"^(?P<subj>.+?)\s+(?:runs|listens|lives|sits)\s+on\s+(?P<val>.+?)$", re.I),
     ["What does {subj} run on?",
      "Where does {subj} run?",
      "On what does {subj} run?"], False),
    # "The staging host is db-2." The most general form, so it is tried last.
    (re.compile(r"^(?P<subj>.+?)\s+(?:is|are|was|were)\s+(?P<val>.+?)$", re.I),
     ["What is {subj}?",
      "Can you tell me what {subj} is?",
      "{subj} — what is it?"], True),
]


def _lower_article(text: str) -> str:
    """"The payments service" -> "the payments service", for use mid-sentence."""
    head = text.split(" ", 1)[0]
    if head in ("The", "A", "An"):
        return text[0].lower() + text[1:]
    return text


def _sentences(text: str) -> list[str]:
    parts = re.split(r"(?<=[.!?])\s+|\n+|(?<=\w);\s+", (text or "").strip())
    return [p.strip().rstrip(".").strip() for p in parts if len(p.strip()) > 8]


def prose_facts(memory) -> list[WidenFact]:
    """Question forms for a statement that was only ever written as prose.

    Returns nothing when the rules do not recognize the sentence — a statement Engram
    cannot parse is left as prose rather than guessed at, and `draft_facts` is the path
    that handles the rest.
    """
    out: list[WidenFact] = []
    for sentence in _sentences(memory.text):
        if len(out) >= MAX_PROSE_FACTS:
            break
        for pattern, templates, refuse_participle in _PROSE_RULES:
            match = pattern.match(sentence)
            if not match:
                continue
            groups = {k: (v or "").strip() for k, v in match.groupdict().items()}
            answer = strip_article(groups.pop("val", ""))
            if not is_atomic(answer) or len(groups.get("subj", "").split()) > 8:
                continue                   # a later rule may read the sentence better
            if refuse_participle and _PARTICIPLE.match(answer):
                continue
            groups = {k: _lower_article(v) for k, v in groups.items()}
            questions = [_titlecase_first(t.format(**groups)) for t in templates]
            questions = [q for q in questions if not leaks(q, answer)]
            if len(questions) >= 2:
                out.append(WidenFact(memory.id, "prose", answer, questions))
                break                      # one reading per sentence
    return out


def draft_facts(memory, draft) -> list[WidenFact]:
    """Question forms drafted by the model for a statement the rules did not parse.

    `draft(text) -> [{"question", "answer"}]`. This is the one path in a bake that puts
    a memory's own words into a prompt, and it is the same allowance `/api/suggest`
    already takes: it is building training data, not answering a question, so nothing it
    produces is a recall claim and nothing it sees reaches the model at ask time. Every
    pair still has to be grounded in the statement before it is trained on.
    """
    if draft is None:
        return []
    try:
        drafted = draft(memory.text) or []
    except Exception:
        return []                          # a drafting failure costs a fact, not a bake
    out: list[WidenFact] = []
    for pair in drafted[:MAX_PROSE_FACTS]:
        question = (pair.get("question") or "").strip()
        answer = strip_article((pair.get("answer") or "").strip())
        if not question or not is_atomic(answer):
            continue
        if not question.endswith("?") or leaks(question, answer):
            continue
        if not grounded(answer, memory.text):
            continue
        out.append(WidenFact(memory.id, "prose", answer, [_titlecase_first(question)]))
    return out


# --- family 2: the direction that was never taught --------------------------
# The research analogue is `amino_docs` / `si_docs`: the corpus taught code -> name, the
# benchmark asked name -> code, and no amount of paraphrasing the first produces the
# second.

# A closed set of trailing verbs, so "which {rel} does {subj} {verb}?" can be split
# without deciding what the verb means. The whitelist is the safety property: an open
# pattern here matches "which of the three does the team prefer" and calls "of the three"
# a relation.
_VERB_TAIL = (r"(?:runs?\s+on|listens?\s+on|lives?\s+on|uses?|has|have|requires?|"
              r"needs?|supports?|returns?|expects?|allows?)")

_ROLE_FORMS = (
    # "What is the capital of Belarus?" / "Who is the on-call lead for the billing
    # service?" — the relation and the subject are both named outright.
    re.compile(r"^wh(?:at|ich|o)\s+(?:is|are)\s+(?:the\s+)?(?P<rel>.+?)"
               r"\s+(?:of|for)\s+(?P<subj>.+?)\?$", re.I),
    # "What is Belarus's capital?"
    re.compile(r"^wh(?:at|ich|o)\s+(?:is|are)\s+(?P<subj>.+?)'s\s+(?P<rel>.+?)\?$", re.I),
    # "Which port does the Kestrel deployment pipeline run on?"
    re.compile(rf"^wh(?:at|ich)\s+(?P<rel>[\w -]{{2,40}}?)\s+does\s+(?P<subj>.+?)"
               rf"\s+{_VERB_TAIL}\?$", re.I),
)


def subject_relation(question: str) -> tuple[str, str] | None:
    """(subject, relation) for the question shapes whose roles are unambiguous.

    Only shapes that *name* the relation as a noun. "Who wrote the original scheduler?"
    also has a subject and a relation, but recovering the relation means deciding what
    the verb means, and a wrong guess here does not produce a clumsy question — it
    produces a question whose answer is something else. Returning None costs a widened
    fact, which is the cheap direction to fail in.
    """
    q = question.strip()
    if not q.endswith("?"):
        q += "?"
    for pattern in _ROLE_FORMS:
        match = pattern.match(q)
        if match:
            subject, relation = match.group("subj").strip(), match.group("rel").strip()
            if subject and relation:
                return subject, relation
    return None


def inverse_facts(memory, invertible: set[str]) -> list[WidenFact]:
    """Ask for the subject, given the relation and the value.

    The taught direction is (subject, relation) -> value. This is (value, relation) ->
    subject, which is the direction station 35 could not answer and station 53 fixed.
    """
    out: list[WidenFact] = []
    for pair in memory.questions():
        parsed = subject_relation(pair["question"])
        if not parsed:
            continue
        subject, relation = parsed
        value = strip_article(pair["answer"].strip())
        answer = strip_article(subject)
        if not is_atomic(value) or not is_atomic(answer):
            continue
        if answer_key(pair["answer"]) not in invertible:
            continue                       # two memories share it; it identifies neither
        questions = [
            f"{_titlecase_first(value)} is the {relation} of what?",
            f"Whose {relation} is {value}?",
            f"Which one has {value} as its {relation}?",
        ]
        questions = [q for q in questions if not leaks(q, answer)]
        if len(questions) >= 2:
            out.append(WidenFact(memory.id, "inverse", answer, questions))
    return out


# --- family 3: the row reached through a different column -------------------
# The research analogue is `invention_year_docs`: the corpus asked "when was the
# {invention} built?" and the benchmark asked "in what year did {person} create the
# {invention}?" — the same row, identified by a column the taught question never used.

def bridge_facts(memory, invertible: set[str]) -> list[WidenFact]:
    """Ask for one column of a memory while identifying it by another.

    A memory is Engram's fact row, so two Q&A pairs on the same memory with the same
    subject are two columns of one row. Bridging them teaches that the row is reachable
    from either, which is what a question phrased around the wrong column needs.
    """
    parsed = []
    for pair in memory.questions():
        sr = subject_relation(pair["question"])
        if sr:
            parsed.append((sr[0], sr[1], strip_article(pair["answer"].strip())))
    if len(parsed) < 2:
        return []

    out: list[WidenFact] = []
    for subject, relation, value in parsed:
        if not is_atomic(value):
            continue
        for other_subject, other_relation, other_value in parsed:
            if other_relation.lower() == relation.lower():
                continue
            if content_tokens(other_subject) != content_tokens(subject):
                continue                   # different subjects are not the same row
            if not is_atomic(other_value) or answer_key(other_value) not in invertible:
                continue
            questions = [
                f"For the {other_relation} {other_value}, what is the {relation}?",
                f"The {other_relation} is {other_value} — what is the {relation}?",
            ]
            questions = [q for q in questions if not leaks(q, value)]
            if len(questions) >= 2:
                out.append(WidenFact(memory.id, "bridge", value, questions))
            break                          # one bridge per column is enough
    return out


# --- the entry point --------------------------------------------------------

def widen(memories, families=FAMILIES, draft=None) -> list[WidenFact]:
    """Every direction-complete fact Engram can recover from `memories`.

    Mirrors `permmem.secfeatures.augment`, which takes the corpus and returns it with
    the missing families appended; here the families are recovered per memory rather
    than read out of a fact table, and the caller decides how to spend them.

    The prose family fires only for a memory the user gave no questions at all — a
    memory that already has a Q&A pair is being taught as a question by definition, and
    the hole this family fills is the memory that is not.
    """
    families = tuple(families)
    invertible = invertible_answers(memories) if (
        "inverse" in families or "bridge" in families) else set()

    out: list[WidenFact] = []
    for memory in memories:
        if "prose" in families and not memory.questions() and memory.text.strip():
            facts = prose_facts(memory) or draft_facts(memory, draft)
            out.extend(facts)
        if "inverse" in families:
            out.extend(inverse_facts(memory, invertible))
        if "bridge" in families:
            out.extend(bridge_facts(memory, invertible))
    return out


# --- drafting with the model ------------------------------------------------
# Shared with `POST /api/memories/{id}/suggest`, which drafts the same pairs for a user
# to accept in the UI. One implementation, so what a bake teaches itself about a prose
# memory is what the UI would have offered.

SUGGEST_SYSTEM = (
    "You turn a statement into questions that can be answered from it. "
    "Write up to three short question and answer pairs. Each answer must be a name, "
    "a number or a short phrase copied from the statement. "
    "Reply with one pair per line in the form Q: ... | A: ... and nothing else."
)

_QA_LINE = re.compile(r"Q\s*[:.\-]\s*(?P<q>[^|\n]+?)\s*\|\s*A\s*[:.\-]\s*(?P<a>[^\n]+)",
                      re.I)


def _parse_suggestions(raw: str) -> list[dict]:
    """Read Q/A pairs out of whatever the model produced.

    A small instruct model will sometimes answer in JSON, sometimes in the requested
    form, and sometimes in prose. Both structured shapes are accepted and anything else
    yields nothing — these are a drafting convenience, and a malformed suggestion shown
    as a real one is worse than no suggestion.
    """
    out: list[dict] = []
    start, end = raw.find("["), raw.rfind("]")
    if 0 <= start < end:
        try:
            for item in json.loads(raw[start:end + 1]):
                q = str(item.get("question", "")).strip()
                a = str(item.get("answer", "")).strip()
                if q and a:
                    out.append({"question": q, "answer": a})
        except (ValueError, AttributeError, TypeError):
            out = []
    if not out:
        for match in _QA_LINE.finditer(raw):
            q, a = match.group("q").strip(), match.group("a").strip()
            if q and a:
                out.append({"question": q if q.endswith("?") else q + "?",
                            "answer": a})
    return out[:3]


def suggest_qa(model, tok, text: str) -> list[dict]:
    """Draft questions for a memory, using the memory text on purpose.

    This is the one generation path that puts a memory into a prompt, and it is safe
    because it is not a recall claim — nothing is measured here. `engine.answer` is not
    used precisely because it would (correctly) refuse this.
    """
    prompt = tok.apply_chat_template(
        [{"role": "system", "content": SUGGEST_SYSTEM},
         {"role": "user", "content": f"Statement: {text.strip()}"}],
        tokenize=False, add_generation_prompt=True,
    )
    enc = tok(prompt, return_tensors="pt", add_special_tokens=False).to(model.device)
    out = model.generate(**enc, max_new_tokens=192, do_sample=False,
                         pad_token_id=tok.pad_token_id)
    raw = tok.decode(out[0][enc["input_ids"].shape[1]:], skip_special_tokens=True)
    try:
        return _parse_suggestions(raw)
    except Exception:
        return []
