"""
The people digest - the nightly research on the people Piper knows (in the 05:00-07:00
consolidation, rhythm.py). For each conversation not yet digested:

  1. FACTS: what each person said about THEMSELVES (stated, 0.9) - including their answer to her one
     question - and the subjects they asked her about (observed 'asks_about', 0.6; repeated, it
     becomes a known interest). Each is checked against what she already knows: the same again
     (confirmed, times + 1), an update (the new fact supersedes the old), or new.
  2. THE PORTRAIT of everyone whose facts changed: 2-3 sentences from their current facts only.

Every fact must rest on the person's OWN words (grounded()): any number in it must be one they said, and most of
its words must be in their lines or their answer to her question. The model is shown the whole conversation for
context, but a fact taken from Piper's lines, or invented, is dropped ("not said") and counted.

Only FACT_CATEGORIES are kept. Health, money, relationships, religion, politics, other people and
anything sensitive are dropped twice: the prompt asks the model not to extract them, and every result
is checked here (category, speaker, and a word list) - what's dropped is counted, never stored.

  3. ABOUT PIPER HERSELF, when the owner (Steve) spoke: what he told her about herself - where she
     lives, who built her and why, her name, history, makers, hopes - including his answer to her
     question about herself. Kept in self_facts (self_store.py); an address finer than a town or a
     room is dropped.

  4. THE VISITS without a summary (they ended while research had the GPU, or the chat model was away):
     written now, the newest first (visit_summary.py).

A conversation that fails (the model unreachable, bad output) is tried again the next night; after
MAX_ATTEMPTS it is marked digested with the error, so one bad visit can't block the rest.

Version 1.4.0 - created 2026-12-01, last modified 2026-12-19
History:
    1.4.0  2026-12-19  Facts only from the person's own words: grounded() checks each fact (people and self) against
                       what that person said; the prompts mark Piper's lines as context only. Seen 2026-12-19: her own
                       baseline answer ("a more intuitive and helpful household assistant") and an invented history
                       ("first switched on in 2023") were stored as things Steve had told her.
    1.3.0  2026-12-16  Writes a portrait for anyone with facts and none (one is cleared when a fact is corrected).
    1.2.0  2026-12-15  Step 4: summaries for recent visits that have none (visit_summary.py).
    1.1.0  2026-12-01  Step 3: what the owner tells Piper about herself (self facts).
    1.0.0  2026-12-01  First version (people design 0.2, phase 1).
"""
from __future__ import annotations

import re
import time

from piper_memory import visit_summary
from piper_memory.people import SENSITIVE, People
from piper_memory.schema import FACT_CATEGORIES, SELF_CATEGORIES
from piper_memory.self_store import SelfStore
from piper_research.llm import LLMError

MAX_ATTEMPTS = 3
MAX_CHARS = 9000                 # transcript sent to the model (the newest part if longer)

DIGEST = """You keep a household robot's memory of the people she talks to. From one conversation, list
what each person said about THEMSELVES that is worth remembering, and the subjects they asked the
robot about.

Keep ONLY these categories:
  hobbies            things they do for fun ("plays chess", "builds model rockets")
  interests          subjects they care about ("interested in space")
  work_and_projects  what they work on or build ("is building a mecanum-wheel robot")
  plans              things they are looking forward to or planning ("going camping in March")
  age                their age, as they said it ("is 12")
  likes              favourite things - books, games, music, places
  how_to_talk        how they like the robot to talk to them ("prefers short answers")
  asks_about         a subject THEY ASKED the robot about ("asked about the Crusades") - one per subject

NEVER extract anything about health, money, relationships or dating, religion, politics, school or
home addresses, other people (only the speaker themselves), or anything private or embarrassing.
Never guess or infer: only what the person plainly said. Lines marked "Piper" are the robot's own words, shown
for context only: never take a fact from them, not even when the person agrees ("yes", "sure"). Small talk ("how are you", "thanks") is
nothing. Most conversations hold one or two facts, many hold none - an empty list is a good answer.

Write each fact as a short phrase about the person, without their name ("plays the guitar").
If a fact is the same as one already known (listed with numbers), give its number in same_as. If it
changes one already known ("now works on X" where X was something else), give that number in replaces.
"""

DIGEST_SCHEMA = {
    "type": "object",
    "properties": {
        "facts": {"type": "array", "items": {
            "type": "object",
            "properties": {
                "person": {"type": "string"},
                "text": {"type": "string"},
                "category": {"type": "string", "enum": list(FACT_CATEGORIES)},
                "same_as": {"type": ["integer", "null"]},
                "replaces": {"type": ["integer", "null"]},
            },
            "required": ["person", "text", "category"]}},
    },
    "required": ["facts"],
}

# words that say nothing about whether a fact was really said (grounded() ignores them)
STOP = set("""
the and for are was were has have had his her its you your yours they them their this that with from into
about what when where which who why how will would can could should does did not but also very more most
just than then there here some any all one being been is am a an to of in on at by or it as be he she
piper steve robot owner person people likes like often says said asks asked about
live lives living built build made makes called named use uses used
""".split())
_WORD = re.compile(r"[a-z]+|\d+")


def _stem(w: str) -> str:
    w = w[:-1] if len(w) > 3 and w.endswith("s") else w
    return w[:5]


def grounded(fact: str, own_words: str, share: float = 0.6) -> bool:
    """Did the person really say this? Every number in the fact appears in their own words, and at least `share`
    of its other words do (crudely stemmed). A fact with no telling words at all is let through: there is
    nothing to check it by, and the model's other rules still apply."""
    said = own_words.lower()
    said_stems = {_stem(w) for w in _WORD.findall(said) if not w.isdigit()}
    said_numbers = set(re.findall(r"\d+", said))
    words = [w for w in _WORD.findall(fact.lower()) if w not in STOP and (w.isdigit() or len(w) >= 3)]
    if any(w.isdigit() and w not in said_numbers for w in words):
        return False
    words = [w for w in words if not w.isdigit()]
    if not words:
        return True
    return sum(_stem(w) in said_stems for w in words) / len(words) >= share


def own_words(conv: dict, name: str) -> str:
    """Everything `name` said in the conversation, and their answer to her question."""
    lines = [t["text"] for t in conv["turns"] if t.get("role") == "person" and str(t.get("who", "")).lower() == name.lower()]
    q = conv.get("question") or {}
    if str(q.get("person", "")).lower() == name.lower() and q.get("answer"):
        lines.append(str(q["answer"]))
    return "\n".join(lines)


ADDRESS = re.compile(r"\b(\d{2,}|street|st\.|avenue|ave\.?|road|rd\.?|lane|drive|boulevard|apartment|apt|"
                     r"zip|postcode|p\.?o\.? box|suite|unit \d)\b", re.IGNORECASE)

SELF = """You keep a household robot's memory of what its owner has told it about ITSELF. The robot is called
Piper. From one conversation, list what the owner said about Piper herself that is worth remembering.

Keep ONLY these categories:
  place     where she lives: the town or region, the room (never a street address or anything finer)
  origin    who built her, and why
  name      why she is called Piper
  history   when she was first switched on, what she was or looked like before, how she changed
  makers    which people, tools or AI models helped build her
  hopes     what the owner hopes she will be able to do

Write each fact to Piper, starting with "you" or "your" ("you live in Asheville", "you were built by
Steve to be a research companion"). Only what the owner plainly said - never guess. Lines marked "Piper"
are the robot's own words, shown for context only: never take a fact from them, not even when the owner
agrees ("yes", "sure"). An answer that doesn't answer her question ("good to see you") holds nothing. Most conversations
hold nothing about her: an empty list is a good answer. If a fact is the same as one already known
(numbered), give its number in same_as; if it changes one, give that number in replaces.
"""

SELF_SCHEMA = {
    "type": "object",
    "properties": {"facts": {"type": "array", "items": {
        "type": "object",
        "properties": {"text": {"type": "string"}, "category": {"type": "string", "enum": list(SELF_CATEGORIES)},
                       "same_as": {"type": ["integer", "null"]}, "replaces": {"type": ["integer", "null"]}},
        "required": ["text", "category"]}}},
    "required": ["facts"],
}

PORTRAIT = """Write a short portrait of a person a household robot knows: two or three plain sentences,
in the third person, from the facts listed ONLY - never add, guess or embellish. Mention what they enjoy
and what they are working on or interested in. No health, money, relationships, religion or politics.
If there is very little, one sentence is fine."""

PORTRAIT_SCHEMA = {"type": "object", "properties": {"portrait": {"type": "string"}}, "required": ["portrait"]}


def allowed(fact: dict, speakers: set[str]) -> str | None:
    """None if the fact may be stored, else why not."""
    if fact.get("category") not in FACT_CATEGORIES:
        return "category"
    if str(fact.get("person", "")).strip().lower() not in speakers:
        return "not a speaker"
    text = " ".join(str(fact.get("text", "")).split())
    if len(text) < 3 or len(text) > 300:
        return "length"
    if SENSITIVE.search(text):
        return "sensitive"
    return None


def transcript(conv: dict) -> str:
    lines = [f"{t['who']}: {t['text']}" for t in conv["turns"]]
    text = "\n".join(lines)
    return text if len(text) <= MAX_CHARS else "...\n" + text[-MAX_CHARS:]


class PeopleDigest:
    def __init__(self, people: People, llm, think: bool = False, owner: str = "", summaries: bool = True):
        self.people = people
        self.llm = llm
        self.think = think
        self.summaries = summaries
        self.owner = (owner or "").strip()
        self.me = SelfStore(people.db, people.lock)

    def run(self, deadline: float | None = None, limit: int = 50) -> dict:
        """Digest what's waiting, until `deadline` (time.monotonic()). Returns counts."""
        out = {"conversations": 0, "facts": 0, "confirmed": 0, "updated": 0, "dropped": 0, "portraits": 0,
               "self_facts": 0, "summaries": 0, "errors": 0}
        changed: set[str] = set()
        for conv in self.people.undigested(limit):
            if deadline is not None and time.monotonic() >= deadline:
                break
            try:
                res = self.digest(conv)
            except LLMError as e:
                out["errors"] += 1
                attempts = conv["digest"].get("attempts", 0) + 1
                self.people.mark_digested(conv["id"], done=attempts >= MAX_ATTEMPTS, attempts=attempts,
                                          error=str(e)[:200])
                continue
            out["conversations"] += 1
            for k in ("facts", "confirmed", "updated", "dropped", "self_facts"):
                out[k] += res[k]
            changed |= res["changed"]
        changed |= {p["name"] for p in self.people.all() if p["facts"] and not p["portrait"]}
        for name in sorted(changed):
            if deadline is not None and time.monotonic() >= deadline:
                break
            try:
                if self.portrait(name):
                    out["portraits"] += 1
            except LLMError:
                out["errors"] += 1
        for conv in self.people.unsummarized() if self.summaries else []:
            if deadline is not None and time.monotonic() >= deadline:
                break
            try:
                reply = self.llm.json(visit_summary.PROMPT, visit_summary.request(conv), visit_summary.SCHEMA,
                                      think=self.think)
            except LLMError:
                out["errors"] += 1
                continue                                     # tried again tomorrow, for a week
            self.people.set_summary(conv["id"], reply, made_by=getattr(self.llm, "model", ""))
            out["summaries"] += 1
        return out

    def digest(self, conv: dict) -> dict:
        P = self.people
        speakers = {n.lower(): n for n in conv["people"]}
        known = []
        for name in conv["people"]:
            for f in P.facts(name):
                known.append(f"[{f['id']}] {name}: {f['text']} ({f['category']})")
        q = conv.get("question") or {}
        qtext = (f"\nThe robot asked {q.get('person')}: \"{q.get('text')}\" - they answered: \"{q.get('answer')}\"\n"
                 if q.get("outcome") == "answered" and q.get("answer") else "")
        user = (f"People in this conversation: {', '.join(conv['people'])}\n"
                f"Already known:\n" + ("\n".join(known) if known else "(nothing yet)") + "\n"
                + qtext + f"\nConversation:\n{transcript(conv)}")
        reply = self.llm.json(DIGEST, user, DIGEST_SCHEMA, think=self.think)
        res = {"facts": 0, "confirmed": 0, "updated": 0, "dropped": 0, "changed": set(), "why_dropped": {}}
        valid_ids = {f["id"]: f for name in conv["people"] for f in P.facts(name)}
        for f in reply.get("facts") or []:
            why = allowed(f, set(speakers))
            if why:
                res["dropped"] += 1
                res["why_dropped"][why] = res["why_dropped"].get(why, 0) + 1
                continue
            name = speakers[str(f["person"]).strip().lower()]
            text = " ".join(str(f["text"]).split())
            if not grounded(text, own_words(conv, name)):
                res["dropped"] += 1
                res["why_dropped"]["not said"] = res["why_dropped"].get("not said", 0) + 1
                continue
            kind = "observed" if f["category"] == "asks_about" else "stated"
            same = f.get("same_as")
            same = valid_ids.get(same) if isinstance(same, int) else None
            if same is None:
                same = P.similar_fact(name, text, kind=kind)
            if same and same["person_id"] == P.get(name)["id"]:
                P.confirm_fact(same["id"], at=conv["ended_at"])
                res["confirmed"] += 1
                if kind == "observed" and same["times"] + 1 == 2:
                    res["changed"].add(name)                  # now counts as an interest
                continue
            rep = f.get("replaces")
            rep = rep if isinstance(rep, int) and rep in valid_ids and valid_ids[rep]["person_id"] == P.get(name)["id"] else None
            P.add_fact(name, text, f["category"], kind=kind, conversation_id=conv["id"], replaces=rep, at=conv["ended_at"])
            res["updated" if rep else "facts"] += 1
            if kind == "stated":
                res["changed"].add(name)
        res["self_facts"] = self.digest_self(conv, res)
        P.mark_digested(conv["id"], facts=res["facts"], confirmed=res["confirmed"], updated=res["updated"],
                        dropped=res["dropped"], why_dropped=res["why_dropped"], self_facts=res["self_facts"])
        return res

    def digest_self(self, conv: dict, res: dict) -> int:
        """Step 3: what the owner told Piper about herself in this conversation (stored count)."""
        if not self.owner or self.owner.lower() not in (n.lower() for n in conv["people"]):
            return 0
        owner_said = [t["text"] for t in conv["turns"] if t["role"] == "person" and t["who"].lower() == self.owner.lower()]
        if not owner_said:
            return 0
        known = {f["id"]: f for f in self.me.facts()}
        q = conv.get("question") or {}
        qtext = (f"\nPiper asked {self.owner} about herself: \"{q.get('text')}\" - he answered: \"{q.get('answer')}\"\n"
                 if q.get("about") == "self" and q.get("outcome") == "answered" and q.get("answer") else "")
        user = (f"Owner: {self.owner}\nAlready known about Piper:\n"
                + ("\n".join(f"[{i}] {f['text']} ({f['category']})" for i, f in known.items()) or "(nothing yet)")
                + "\n" + qtext + f"\nConversation:\n{transcript(conv)}")
        reply = self.llm.json(SELF, user, SELF_SCHEMA, think=self.think)
        said = "\n".join(owner_said + ([str(q["answer"])] if qtext else []))
        n = 0
        for f in reply.get("facts") or []:
            text = " ".join(str(f.get("text", "")).split())
            cat = f.get("category")
            if not grounded(text, said):
                res["dropped"] += 1
                res["why_dropped"]["not said"] = res["why_dropped"].get("not said", 0) + 1
                continue
            if cat not in SELF_CATEGORIES or not (3 <= len(text) <= 300) or SENSITIVE.search(text) \
                    or (cat == "place" and ADDRESS.search(text)):
                res["dropped"] += 1
                why = "sensitive" if SENSITIVE.search(text) or ADDRESS.search(text) else "category"
                res["why_dropped"][why] = res["why_dropped"].get(why, 0) + 1
                continue
            same = known.get(f.get("same_as")) if isinstance(f.get("same_as"), int) else None
            same = same or self.me.same_fact(text)
            if same:
                self.me.confirm_fact(same["id"], at=conv["ended_at"])
                continue
            rep = f.get("replaces") if isinstance(f.get("replaces"), int) and f.get("replaces") in known else None
            self.me.add_fact(text, cat, told_by=self.owner, conversation_id=conv["id"], replaces=rep, at=conv["ended_at"])
            n += 1
        return n

    def portrait(self, name: str) -> bool:
        facts = [f for f in self.people.facts(name) if f["kind"] == "stated" or f["times"] >= 2]
        if not facts:
            return False
        lines = "\n".join(f"- {f['text']}" + (" (often asks about this)" if f["kind"] == "observed" else "") for f in facts[:30])
        reply = self.llm.json(PORTRAIT, f"Person: {name}\nFacts:\n{lines}", PORTRAIT_SCHEMA, think=self.think)
        text = " ".join(str(reply.get("portrait", "")).split())
        if not text or SENSITIVE.search(text):
            return False
        self.people.set_portrait(name, text)
        return True
