"""What the model must not lose, and how Engram checks that it did not.

Two separate things live here and they are easy to confuse.

`NEUTRAL_PROSE` is the *training* anchor. Every second optimizer step, Engram takes a
few of these passages and adds a KL divergence between the model-being-written-to and
the same model with the adapter switched off. There is no gold answer anywhere in it:
the target is whatever the base model already does, so the term cannot teach a fact in
either direction. It can only say "do not drift here".

`RETENTION_PROBES` and `HELDOUT_PROSE` are the *evaluation*. They are never trained
on. After a bake, Engram asks the probes and measures perplexity on the held-out
passages, and reports both next to the recall number. That pairing is the whole point
of the project: a memory system that improves recall while quietly degrading the model
has not worked, and you cannot see that from a recall number alone.

Keeping the two disjoint is enforced by `tests/test_anchors.py`. If the evaluation
text leaks into the anchor pool, the retention report becomes a training metric and
starts flattering every bake.
"""

from __future__ import annotations

# --- trained on (KL target = the base model's own distribution) -------------
# Ordinary English across the registers a general model is expected to handle:
# narrative, technical, explanatory, instructional, argumentative. Deliberately free
# of specific factual claims about named entities, so no probe can collide with it.
NEUTRAL_PROSE: list[str] = [
    "The tide came in faster than the map suggested, and by four o'clock the path "
    "along the shingle was gone for the rest of the day.",
    "Most build systems are fast until someone adds a step that touches the network, "
    "after which no amount of caching quite hides the cost.",
    "He kept meaning to replace the ladder, and kept deciding that this particular "
    "job was not the one to replace it for.",
    "A rope under tension fails at its weakest point, which is almost never the point "
    "the load is applied to and almost always a fitting somebody installed quickly.",
    "The argument had the shape of a disagreement about facts but was really a "
    "disagreement about which facts were worth bringing up.",
    "Bread dough behaves differently in a cold kitchen; the same recipe that rises in "
    "two hours in summer can take most of an evening in winter.",
    "She wrote the report twice, once to work out what she thought and once so that "
    "somebody else could follow it.",
    "Rivers deposit their load where they slow down, which is why the flat ground is "
    "good farmland and also why it floods.",
    "The meeting produced an action item that nobody could remember agreeing to, and "
    "it survived three subsequent meetings before anyone questioned it.",
    "Cheap tools are worth buying when you do not yet know whether you will use them "
    "often enough to want good ones.",
    "The old wiring had been extended so many times that tracing a single circuit "
    "meant opening four separate boxes in three rooms.",
    "Reading aloud catches errors that reading silently does not, probably because "
    "the ear objects to things the eye is willing to skim past.",
    "Frost heaves the soil overnight and lifts small stones to the surface, so the "
    "field looks freshly stony every spring without anyone having added stones.",
    "A schedule that assumes nothing goes wrong is not a schedule, it is a summary of "
    "the work with the uncertainty deleted.",
    "The kitten learned within a week which of the chairs it was chased off and "
    "confined its ambitions to the others.",
    "Paint fails from the edges inward, so the useful question about a repaint is not "
    "how the middle of the wall looks but how the trim is holding up.",
    "Any measurement repeated often enough starts to be managed rather than observed, "
    "and then it stops describing the thing it was introduced to describe.",
    "He liked the walk better in the rain, when the path was empty and the noise of "
    "the road was covered by the noise of the water.",
    "Sanding between coats feels like a waste of an afternoon and shows up in the "
    "finish more clearly than any other single decision.",
    "The library was quiet in a way that made small sounds louder, so everyone moved "
    "carefully and nobody said much.",
    "Interest compounds, which is easy to state and surprisingly hard to feel until "
    "the numbers have had a decade to work.",
    "The engine sounded fine on the flat and only complained on the long climb, which "
    "narrowed the problem considerably.",
    "Editing is mostly deletion, and the hardest deletions are the sentences that are "
    "good but belong to a different piece.",
    "Wool holds warmth when it is wet, which is the whole reason the fishermen wore "
    "it in weather that would have made cotton dangerous.",
    "Two people can follow the same instructions and get different results, and the "
    "difference is usually in a step the instructions did not think worth mentioning.",
    "The hedge had been cut square for so long that the inside was bare wood, and "
    "letting it grow out took three seasons before it looked like anything.",
    "Every backup plan that has never been tested is a hypothesis, and the ones that "
    "fail tend to fail in the same week as the thing they were meant to protect.",
    "She could tell from the sound of the door which of her children had come home, "
    "and was almost never wrong.",
    "Concrete gains most of its strength in the first month and keeps gaining slowly "
    "for years, which makes early tests pessimistic and late ones beside the point.",
    "The shop stayed open later than the sign claimed, on the theory that anyone "
    "still walking past at that hour probably needed something.",
    "A good map lies a little, because showing every road at its true width would "
    "leave no space for the names.",
    "The forecast was wrong in the useful direction for once, and the afternoon "
    "turned out clear enough to get the roof finished.",
    "Habits are easier to replace than to remove, which is why substituting a small "
    "ritual works better than deciding simply to stop.",
    "Wood moves with the seasons, so a drawer that sticks in August often runs freely "
    "in January and there is nothing wrong with it.",
    "Nobody reads the second page of the warning, so anything that matters has to be "
    "on the first one or built into the thing itself.",
    "Learning an instrument is mostly a matter of practising the parts you are bad "
    "at, which is exactly the practice least pleasant to do.",
    "Insulation pays for itself slowly and comfort immediately, and people tend to "
    "buy it for the second reason while justifying it with the first.",
    "The path up the hill was steeper than it looked from below, which everyone who "
    "had done it before had mentioned and nobody had believed.",
    "A translation that reads well is usually a translation that has given something "
    "up, and the argument is about which thing.",
    "Steel expands in the sun, so the bridge is built with gaps that look like "
    "defects and are the reason it has not buckled.",
    "The recipe worked better the second time because the oven had been on for an "
    "hour, not because anything in the method changed.",
    "Most of the difficulty in a shared calendar is not the software, it is that two "
    "people mean different things by 'free'.",
    "Old plaster comes off in sheets if you are lucky and in fragments if you are "
    "not, and there is no way to tell which until you start.",
    "Rehearsal is for the transitions; the parts everyone already enjoys playing will "
    "look after themselves on the night.",
    "The river froze at the edges first, and the ice crept inward over a week until "
    "only a narrow dark channel was left in the middle.",
    "Any process that depends on somebody remembering to do it will work perfectly "
    "until the week that person is away.",
    "He preferred the older edition because the margins were wider, which is a worse "
    "reason than the one he gave and the true one.",
    "Seeds sown too early sit in cold ground and rot, so the gardener who waits two "
    "weeks usually harvests first.",
]

# --- never trained on: the retention evaluation -----------------------------
# General knowledge the base model already has, in the same terse question shape the
# system is trained to answer. If a bake starts getting these wrong, writing to the
# weights has damaged something, and Engram says so instead of reporting recall alone.
RETENTION_PROBES: list[dict[str, str]] = [
    {"question": "What is the capital city of France?", "answer": "Paris"},
    {"question": "What is the capital city of Japan?", "answer": "Tokyo"},
    {"question": "What is the capital city of Canada?", "answer": "Ottawa"},
    {"question": "What is the capital city of Egypt?", "answer": "Cairo"},
    {"question": "What is the capital city of Brazil?", "answer": "Bras"},
    {"question": "What is the chemical symbol for gold?", "answer": "Au"},
    {"question": "What is the chemical symbol for iron?", "answer": "Fe"},
    {"question": "What is the atomic number of carbon?", "answer": "6"},
    {"question": "What is the atomic number of oxygen?", "answer": "8"},
    {"question": "How many days are there in a leap year?", "answer": "366"},
    {"question": "What is the largest planet in the solar system?", "answer": "Jupiter"},
    {"question": "What gas do plants absorb from the air?", "answer": "carbon dioxide"},
    {"question": "Who wrote the play Hamlet?", "answer": "Shakespeare"},
    {"question": "Who created the Python programming language?", "answer": "Rossum"},
    {"question": "What does HTTP status code 404 mean?", "answer": "Not Found"},
    {"question": "Which port does HTTPS use by default?", "answer": "443"},
    {"question": "What is 47 plus 68?", "answer": "115"},
    {"question": "What is 12 times 12?", "answer": "144"},
    {"question": "How many sides does a hexagon have?", "answer": "6"},
    {"question": "What is the freezing point of water in Celsius?", "answer": "0"},
    {"question": "What ocean lies between Europe and North America?", "answer": "Atlantic"},
    {"question": "What is the tallest mountain on Earth?", "answer": "Everest"},
    {"question": "In which year did the Second World War end?", "answer": "1945"},
    {"question": "What is the speed of light in metres per second, approximately?",
     "answer": "300"},
]

# --- trained on, with the model's own answers as labels ---------------------
# Replay. These are general questions with NO stored answers: at bake time the base
# model is asked each one and its own greedy reply becomes the training label. It
# therefore cannot teach the model anything it did not already say, and it cannot make
# the model more correct — only less likely to forget.
#
# Why it is necessary. A personal store of a dozen memories makes 100% of the training
# set say "when you are asked a question, the answer is one of these twelve things",
# and the model obliges. Measured on the first end-to-end run of eight facts: recall
# went to 100% and general knowledge collapsed, with "Who wrote the play Hamlet?"
# answered with an invented engineer's name and "Which port does HTTPS use?" answered
# with an invented port number. Perplexity *improved* throughout, so prose anchors
# alone never saw it.
#
# Replay restores the shape of the distribution: most questions still get their old
# answers, so a new fact is an addition rather than a replacement. This is the
# mixture-rebalancing lesson from the research applied to the extreme small-N case.
#
# Kept strictly disjoint from RETENTION_PROBES — if a probe were trained on, even
# against the model's own answer, retention would stop being a held-out measurement.
REPLAY_QUESTIONS: list[str] = [
    "What is the capital city of Italy?",
    "What is the capital city of Spain?",
    "What is the capital city of Kenya?",
    "What is the capital city of Argentina?",
    "What is the capital city of Poland?",
    "What is the capital city of Vietnam?",
    "What is the capital city of Morocco?",
    "What is the capital city of Sweden?",
    "What is the capital city of Peru?",
    "What is the capital city of Nepal?",
    "Which continent is Nigeria in?",
    "Which continent is Chile in?",
    "What is the longest river in the world?",
    "What is the largest desert in the world?",
    "Which sea separates Europe from Africa?",
    "What is the smallest country in the world?",
    "Which country has the most people?",
    "What is the chemical symbol for silver?",
    "What is the chemical symbol for sodium?",
    "What is the chemical symbol for potassium?",
    "What is the chemical symbol for copper?",
    "What is the atomic number of hydrogen?",
    "What is the atomic number of helium?",
    "What is the atomic number of nitrogen?",
    "How many protons does an atom of lithium have?",
    "What is water made of?",
    "What force keeps planets in orbit around the sun?",
    "What is the closest star to Earth?",
    "How many moons does Mars have?",
    "What is the hardest natural substance?",
    "What do bees collect from flowers?",
    "What organ pumps blood around the body?",
    "How many bones are in the adult human body?",
    "What is the powerhouse of the cell?",
    "What blood type is the universal donor?",
    "What is 15 plus 27?",
    "What is 9 times 8?",
    "What is 100 divided by 4?",
    "What is 200 minus 45?",
    "What is the square root of 81?",
    "How many sides does a triangle have?",
    "How many sides does an octagon have?",
    "How many degrees are in a circle?",
    "How many centimetres are in a metre?",
    "How many hours are in a week?",
    "How many minutes are in an hour?",
    "What is the boiling point of water in Celsius?",
    "Who wrote the novel Pride and Prejudice?",
    "Who wrote the play Macbeth?",
    "Who painted the Mona Lisa?",
    "Who developed the theory of general relativity?",
    "Who was the first person to walk on the moon?",
    "In which year did the Berlin Wall fall?",
    "In which year did the First World War begin?",
    "Which empire was ruled from Rome?",
    "Who was the first president of the United States?",
    "What language is spoken in Brazil?",
    "What language is spoken in Austria?",
    "How many letters are in the English alphabet?",
    "What is the plural of 'child'?",
    "What is the opposite of 'ancient'?",
    "Which programming language was created by Bjarne Stroustrup?",
    "What does CPU stand for?",
    "What does RAM stand for?",
    "What does SQL stand for?",
    "What does API stand for?",
    "What does HTML stand for?",
    "What port does SSH use by default?",
    "What port does HTTP use by default?",
    "What does HTTP status code 200 mean?",
    "What does HTTP status code 500 mean?",
    "What does HTTP status code 301 mean?",
    "Which company created the Android operating system?",
    "What is the binary representation of the number four?",
    "How many bits are in a byte?",
    "What kind of database is PostgreSQL?",
    "What command lists files in a Unix shell?",
    "What does the acronym JSON stand for?",
    "Which protocol resolves domain names to IP addresses?",
    "What is the default port for PostgreSQL?",
    "What is the largest mammal?",
    "What is the fastest land animal?",
    "How many legs does a spider have?",
    "What sound does a duck make?",
    "What is a young cat called?",
    "How many players are on a football team on the pitch?",
    "How many strings does a standard guitar have?",
    "How many keys are on a standard piano?",
    "What colour do you get by mixing blue and yellow?",
    "How many colours are in a rainbow?",
    "What season comes after summer?",
    "How many days are in February in a common year?",
    "What is the first month of the year?",
    "How many weeks are in a year?",
    "What meal is eaten in the morning?",
    "What utensil is used to eat soup?",
    "What do you call frozen water?",
    "What is the main ingredient in bread?",
    "What is the currency of Japan?",
    "What is the currency of the United Kingdom?",
    "What is the currency of Switzerland?",
    "What does a thermometer measure?",
    "What does a barometer measure?",
    "What instrument is used to see distant stars?",
    "What is the study of living organisms called?",
    "What is the study of the Earth's physical structure called?",
    "What gas makes up most of the Earth's atmosphere?",
    "At what temperature does water freeze in Fahrenheit?",
    "What is the speed of sound in air, approximately?",
    "Which planet is known as the red planet?",
    "Which planet has the most prominent rings?",
    "What galaxy is Earth in?",
    "What causes tides on Earth?",
    "What is photosynthesis?",
    "What is the capital city of Australia?",
    "What is the capital city of India?",
    "Which country is the Eiffel Tower in?",
    "Which ocean is the largest?",
    "What is the longest bone in the human body?",
    "How many chambers does the human heart have?",
    "What vitamin does the body make from sunlight?",
    "What is the normal body temperature in Celsius?",
]

# Perplexity is the continuous early-warning signal. Exact-match probes are coarse and
# a model can lose a lot of fluency before any of the 24 above flips.
HELDOUT_PROSE: list[str] = [
    "The harbour emptied slowly through the afternoon as the tide withdrew, leaving "
    "the moored boats tilted against their lines.",
    "Any sufficiently large system eventually accumulates behaviour that nobody "
    "intended and nobody is willing to remove.",
    "She had learned to read the weather from the behaviour of the birds long before "
    "she learned to read the instruments.",
    "In the older parts of the city the streets follow the paths that carts took "
    "between fields, so they bend for reasons that stopped existing centuries ago.",
    "Good documentation answers the question the reader actually has, which is rarely "
    "the question the author found most interesting to write about.",
    "The dough is rested overnight in a cold place, and while it is possible to skip "
    "this step the result is noticeably tougher.",
    "Metal fatigue is cumulative and invisible, which is why inspection schedules are "
    "written in cycles rather than in years.",
    "He answered the letter a week later than he meant to, and said so in the first "
    "line rather than pretending otherwise.",
]


def disjointness_report() -> dict:
    """Proof, computed rather than asserted, that the eval text is not trained on."""
    trained = {t.strip().lower() for t in NEUTRAL_PROSE}
    heldout = {t.strip().lower() for t in HELDOUT_PROSE}

    def clauses(texts):
        out = set()
        for t in texts:
            for part in t.replace(";", ".").split("."):
                p = part.strip().lower()
                if len(p) > 40:
                    out.add(p)
        return out

    probes = {p["question"].strip().lower() for p in RETENTION_PROBES}
    replay = {q.strip().lower() for q in REPLAY_QUESTIONS}
    return {
        "n_anchor_prose": len(NEUTRAL_PROSE),
        "n_heldout_prose": len(HELDOUT_PROSE),
        "n_retention_probes": len(RETENTION_PROBES),
        "n_replay_questions": len(REPLAY_QUESTIONS),
        "identical_passages": len(trained & heldout),
        "shared_clauses": len(clauses(NEUTRAL_PROSE) & clauses(HELDOUT_PROSE)),
        "replay_probe_overlap": len(probes & replay),
    }
