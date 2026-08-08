"""Asking the same fact several ways, which is most of why this works.

A fact taught through one phrasing can be learned as a map from that exact sentence to
that exact answer. The question you ask a week later is a different sentence, so recall
then depends on the association having generalized on its own — which it does, given
enough epochs, and epochs are also what damage the model. Teaching the fact through
several phrasings removes the shortcut: no single surface form predicts the answer, so
the cheapest thing left to learn is the entity-and-relation association itself.

Measured on the research benchmark: two epochs over five phrasings reached 93.4%
recall where nine epochs over one phrasing reached 54.5%, at the same number of
optimizer steps — and the nine-epoch run was the one that broke the perplexity gate.

Three sources of phrasings, in descending order of quality:

1. what the user wrote themselves (`Memory.qa`), always kept first;
2. rule-based structural transforms, which are deterministic and need no model;
3. the base model itself, prompted to rephrase, which handles anything the rules do
   not recognize.

Everything from (2) and (3) goes through `is_valid_paraphrase` before it is used. A
paraphrase that has drifted to a *different* question still carries the original
answer as its label, so a bad rewrite does not produce a useless example — it produces
a wrong one, and teaches the model something false. The validator is the only thing
standing between "augmentation" and "corruption", so it errs toward rejecting.
"""

from __future__ import annotations

import re

# Words that carry no topical content, so their presence or absence does not indicate
# the question is still about the same thing.
STOPWORDS = {
    "a", "an", "the", "is", "are", "was", "were", "do", "does", "did", "of", "in",
    "on", "at", "to", "for", "what", "which", "who", "whom", "whose", "when",
    "where", "why", "how", "me", "tell", "give", "name", "you", "know", "many",
    "much", "s", "and", "or", "that", "this", "it", "its", "be", "been", "have",
    "has", "had", "please", "there", "their",
}


def content_tokens(text: str) -> set[str]:
    """The tokens that decide what a question is *about*."""
    words = re.findall(r"[a-z0-9]+", text.lower())
    return {w for w in words if w not in STOPWORDS and len(w) > 1}


def is_valid_paraphrase(candidate: str, original: str, answer: str) -> bool:
    """Would training on (candidate -> answer) teach the same thing as the original?

    Rejects, in order of how badly each one would corrupt the bake:

    * a candidate containing the answer — it would teach the model to read the answer
      out of the question, which scores perfectly at bake time and zero at recall;
    * a candidate that has lost any of the original's content words, which means it is
      now asking about something else while still carrying the old label;
    * anything that is not a single, reasonably sized question.
    """
    c = candidate.strip()
    if not c or len(c) < 6 or len(c) > 300:
        return False
    if not c.endswith("?"):
        return False
    if c.count("?") > 1 or "\n" in c:
        return False
    if c.strip().lower() == original.strip().lower():
        return False

    ans_tokens = content_tokens(answer)
    cand_tokens = content_tokens(c)
    # The answer leaking into the question is the failure that is invisible in the
    # training loss and total at recall time.
    if ans_tokens and ans_tokens <= cand_tokens:
        return False

    # Every content word of the original must survive. Dropping one is how "What is
    # Ada's birthday?" quietly becomes "What is a birthday?".
    orig_tokens = content_tokens(original)
    return bool(orig_tokens) and orig_tokens <= cand_tokens


# --- rule-based transforms --------------------------------------------------
# Each entry is (pattern, [templates]). Patterns are tried in order and the first
# match wins, so put the specific ones first. Templates use the named groups.

_RULES: list[tuple[re.Pattern, list[str]]] = [
    # "What is the birthday of Ada?" / "What are the office hours of Ada?"
    (re.compile(r"^wh(?:at|ich)\s+(?:is|are)\s+(?:the\s+)?(?P<rel>.+?)\s+of\s+(?P<subj>.+?)\?$", re.I),
     ["What is {subj}'s {rel}?",
      "{subj}'s {rel} is what?",
      "Can you tell me the {rel} of {subj}?",
      "Which {rel} does {subj} have?",
      "For {subj}, what is the {rel}?"]),
    # "What is Ada's birthday?"
    (re.compile(r"^wh(?:at|ich)\s+(?:is|are)\s+(?P<subj>.+?)'s\s+(?P<rel>.+?)\?$", re.I),
     ["What is the {rel} of {subj}?",
      "{subj}'s {rel} is what?",
      "Can you tell me {subj}'s {rel}?",
      "Which {rel} does {subj} have?",
      "For {subj}, what is the {rel}?"]),
    # "Who created the widget?" / "Who is the maintainer?"
    (re.compile(r"^who\s+(?P<rest>.+?)\?$", re.I),
     ["Can you tell me who {rest}?",
      "Which person {rest}?",
      "Do you know who {rest}?",
      "Who exactly {rest}?",
      "Name the person who {rest}."]),
    # "When did the migration happen?"
    (re.compile(r"^when\s+(?P<aux>did|was|is|are|does|do|will)\s+(?P<rest>.+?)\?$", re.I),
     ["At what point {aux} {rest}?",
      "Can you tell me when {aux} {rest}?",
      "{rest} — when {aux} that happen?",
      "Do you know when {aux} {rest}?",
      "On what date {aux} {rest}?"]),
    # "Where is the staging database?"
    (re.compile(r"^where\s+(?P<aux>is|are|was|were|did|does|do|can)\s+(?P<rest>.+?)\?$", re.I),
     ["In what place {aux} {rest}?",
      "Can you tell me where {aux} {rest}?",
      "{rest} — where {aux} that?",
      "Do you know where {aux} {rest}?",
      "At what location {aux} {rest}?"]),
    # "How many replicas run in production?"
    (re.compile(r"^how\s+many\s+(?P<rest>.+?)\?$", re.I),
     ["What is the number of {rest}?",
      "Can you tell me how many {rest}?",
      "Do you know how many {rest}?",
      "{rest} — how many?",
      "What count of {rest} is there?"]),
    # "What does the flag do?" / "What did the team decide?"
    (re.compile(r"^what\s+(?P<aux>does|do|did|will|can)\s+(?P<rest>.+?)\?$", re.I),
     ["Can you tell me what {aux} {rest}?",
      "Do you know what {aux} {rest}?",
      "{rest} — what {aux} it?",
      "Which thing {aux} {rest}?",
      "Tell me: what {aux} {rest}?"]),
    # "What is the retry limit?" — bare, no explicit owner
    (re.compile(r"^what\s+(?:is|are)\s+(?P<rest>.+?)\?$", re.I),
     ["Can you tell me what {rest} is?",
      "{rest} is what?",
      "Do you know {rest}?",
      "Which value is {rest}?",
      "Tell me {rest}."]),
]

# Applied when nothing above matches. These only reframe the wrapper, so they are
# weaker variation than a structural rewrite — but they are always grammatical, which
# matters more than elegance for text that is only ever a training input.
_GENERIC = [
    "Can you tell me: {q}",
    "Do you happen to know — {q}",
    "Quick question. {q}",
    "I need to know: {q}",
    "Answer this if you can: {q}",
]


def _titlecase_first(s: str) -> str:
    return s[:1].upper() + s[1:] if s else s


def rule_paraphrases(question: str) -> list[str]:
    """Deterministic structural rewrites. May return fewer than requested."""
    q = question.strip()
    if not q.endswith("?"):
        q += "?"
    out: list[str] = []
    for pattern, templates in _RULES:
        m = pattern.match(q)
        if not m:
            continue
        groups = {k: (v or "").strip() for k, v in m.groupdict().items()}
        for t in templates:
            try:
                out.append(_titlecase_first(t.format(**groups)))
            except (KeyError, IndexError):
                continue
        break
    for t in _GENERIC:
        out.append(t.format(q=q[0].lower() + q[1:] if q[:2].isupper() is False else q))
    return out


def model_paraphrases(question: str, answer: str, generate, n: int = 6) -> list[str]:
    """Ask the base model to rephrase. `generate(prompts) -> list[str]`.

    Used only to top up when the rules did not produce enough valid variants. The
    model doing the rephrasing is the same one being taught, which is fine — writing a
    question is a much easier task than answering one, and every output is validated
    before it is trained on.
    """
    ask = (
        "Rewrite this question in a different way. Keep every name, number and "
        "specific term exactly as it appears. Do not answer it. Reply with the "
        f"rewritten question only.\n\nQuestion: {question}"
    )
    try:
        outs = generate([ask] * max(1, min(n, 6)))
    except Exception:
        return []
    cleaned = []
    for o in outs:
        line = (o or "").strip().split("\n")[0].strip().strip('"').strip()
        if line and not line.endswith("?"):
            line += "?"
        if line:
            cleaned.append(_titlecase_first(line))
    return cleaned


def paraphrases_for(question: str, answer: str, n: int,
                    extra: list[str] | None = None,
                    generate=None) -> list[str]:
    """Up to `n` validated alternative phrasings of `question`.

    Order of preference: what the user supplied, then structural rewrites, then the
    model. Deduplicated case-insensitively, and every candidate must survive
    `is_valid_paraphrase`.
    """
    if n <= 0:
        return []
    seen = {question.strip().lower()}
    out: list[str] = []

    def take(candidates: list[str]) -> None:
        for c in candidates:
            key = c.strip().lower()
            if key in seen or len(out) >= n:
                continue
            if is_valid_paraphrase(c, question, answer):
                seen.add(key)
                out.append(c.strip())

    take(list(extra or []))
    take(rule_paraphrases(question))
    if len(out) < n and generate is not None:
        take(model_paraphrases(question, answer, generate, n=(n - len(out)) + 3))
    return out
