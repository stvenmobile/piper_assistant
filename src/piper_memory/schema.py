"""
Piper's memory - the SQLite schema (the source of truth; the Obsidian vault and the dashboard
are views of it).

    topics      the hierarchy + agenda: what Piper studies, with her curiosity scores, and an
                optional THESIS - a position to examine (map who argues what, not to confirm).
                MASTERY is the goal: when a topic meets the mastery checklist Piper requests it
                (mastery = candidate); confirmed, it moves to status 'explored' (Deeply Explored)
                with a mastery brief (a 'mastery' report), freeing one of the current slots
    episodes    the research diary: one row per research cycle on a topic
    sources     where things were learned (wikipedia | sep | web | llm | user), de-duplicated by `ref`
    findings    single claims (fact | pattern | quantity | question), each with its topic, the
                episode that produced it, a confidence, its STANCE toward the topic's thesis
                (supports | challenges | neutral), and how it relates to what was already
                known (new | confirms | refines | contradicts -> relates_to); embedded.
                A judge sets RELEVANCE (core | background | off_topic - off-topic findings are
                kept but left out of the balance and reflection) and the stance's reason
    finding_sources   finding <-> source, with the supporting excerpt        (PROVENANCE)
    concepts    the knowledge graph's nodes, with aliases; embedded
    relations   subject concept -predicate-> object concept, each from a finding  (PROVENANCE)
    series      numbers worth graphing, attached to a finding
    remarks     prepared remarks (spoken without an LLM), superseded as understanding grows
    notable     things flagged for a human to look at
    insights    what SYNTHESIS concluded from several findings (a link, a tension, a hypothesis, an
                analogy), with its confidence and status; each keeps its TRACE - why that material
                was chosen, the numbered reasoning steps (each citing findings, each checked),
                the grounding check and the model's raw thinking - so it can be followed back
    insight_findings / insight_questions   an insight's basis, and the derived questions it raised
    insight_events   its later history: evidence from research on its questions, reviews
    reports     the daily and weekly reports (markdown + the numbers behind them)
    tags        light labels for browsing
    events      the activity log the dashboard's live view follows

  PEOPLE PIPER KNOWS (v6) - researched like topics, but from her own conversations, and kept apart
  from the topics so the research loop never looks people up or links them to its topics:
    people            one row per person (the name vision knows them by): first met, last seen,
                      visits, the portrait (a short current summary), and the one-question-per-visit
                      bookkeeping (when last asked, declines in a row)
    conversations     one row per visit: who was there, the turns, the question asked and its
                      answer; digested (into facts) during the nightly consolidation
    visit_summaries   a visit in a few sentences: what it was about, what Piper said herself, what was left
                      open (v8; an empty summary = nothing to remember, don't write it again)
    person_notes      what someone asked Piper to remember ("remember the key is in the garage") - theirs alone (v9)
    person_facts      one claim about one person: 'stated' (they said it about themselves) or
                      'observed' (what they ask Piper about); superseded when it changes; embedded
    person_questions  what Piper would like to ask someone (the starter set; later her own)

  PIPER HERSELF (v7) - what only Steve can tell her about herself (self_store.py):
    self_facts        where she lives, who built her and why, her name, history, makers, hopes
    self_questions    what she would like to ask Steve about herself (self_questions.yaml)

    SLEEP (v11) - what the nightly sleep did to her memory (sleep.py):
    revisions         every change to a memory: what it said before and after, why, by whom, when (gists, fading,
                      wear, settled conflicts, changes of position)
    tensions          two memories that don't fit together, the verdict on them and why; open or settled
    findings          + folded_into (the gist that now holds it), faded_at (left active memory), worn_at (wording only in
                      revisions), slept_at (when sleep last looked at it). A gist is a finding of kind 'gist'.

    free_choices      her free time (v10): what she was offered each night, what she chose and why, what came of it, and
                      whether she'd choose it again (free_store.py)

Times are ISO-8601 UTC strings. JSON columns hold flexible extras.

Version 1.6.0 - created before 2026-11 (date not recorded), last modified 2026-12-24
History:
    1.6.0  2026-12-24  Schema v11: revisions, tensions; findings.folded_into, faded_at, worn_at, slept_at; finding kind 'gist'.
    1.5.0  2026-12-18  Schema v10: free_choices (her nightly free time).
    1.4.0  2026-12-16  Schema v9: person_notes (what people asked Piper to remember) with full-text search.
    1.3.0  2026-12-15  Schema v8: visit_summaries (visit_summary.py).
    1.2.0  2026-12-01  Schema v7: self_facts, self_questions (self_store.py).
    1.1.0  2026-12-01  Schema v6: people, conversations, person_facts, person_questions (people.py).
                       First version block in this file.
"""

SCHEMA_VERSION = 11             # v2: topics.thesis, findings.stance; v3: relevance, stance_reason, judged_by;
                                # v4: insights, reports, episodes.kind, topics.stage; v5: mastery;
                                # v6: people (new tables only - created by the DDL); v7: self_facts, self_questions;
                                # v8: visit_summaries; v9: person_notes; v10: free_choices (new tables only);
                                # v11: revisions, tensions, findings.folded_into / faded_at / worn_at / slept_at

# upgrades from each older version (applied in order by MemoryStore)
MIGRATIONS = {
    2: ["ALTER TABLE topics ADD COLUMN thesis TEXT NOT NULL DEFAULT ''",
        "ALTER TABLE findings ADD COLUMN stance TEXT NOT NULL DEFAULT 'neutral'"],
    3: ["ALTER TABLE findings ADD COLUMN relevance TEXT NOT NULL DEFAULT 'core'",
        "ALTER TABLE findings ADD COLUMN stance_reason TEXT NOT NULL DEFAULT ''",
        "ALTER TABLE findings ADD COLUMN judged_by TEXT"],
    4: ["ALTER TABLE episodes ADD COLUMN kind TEXT NOT NULL DEFAULT 'research'",
        "ALTER TABLE topics ADD COLUMN stage TEXT NOT NULL DEFAULT 'explore'"],
    5: ["ALTER TABLE topics ADD COLUMN mastery TEXT NOT NULL DEFAULT ''",
        "ALTER TABLE topics ADD COLUMN mastered_at TEXT"],
    11: ["ALTER TABLE findings ADD COLUMN folded_into INTEGER REFERENCES findings(id) ON DELETE SET NULL",
         "ALTER TABLE findings ADD COLUMN faded_at TEXT",
         "ALTER TABLE findings ADD COLUMN worn_at TEXT",
         "ALTER TABLE findings ADD COLUMN slept_at TEXT"],
}

# relation types - a small fixed vocabulary, so the graph stays queryable
RELATIONS = (
    "causes",          # A causes / drives B
    "enables",         # A makes B possible
    "prevents",        # A stops / limits B
    "part_of",         # A is a part / component of B
    "example_of",      # A is an instance / example of B
    "similar_to",      # A resembles B (analogy)
    "contrasts_with",  # A differs from / opposes B
    "precedes",        # A comes before B (time / sequence / stage)
    "depends_on",      # A needs B
    "produces",        # A makes / yields B
    "measured_by",     # A is quantified by B
    "located_in",      # A is found in / at B
    "used_for",        # A is used to do B
    "related_to",      # fallback: linked, nature unclear
)

FINDING_KINDS = ("fact", "pattern", "quantity", "question", "gist")   # gist: what sleep kept of several findings
TENSION_VERDICTS = ("open", "outdated", "conditional", "no_conflict", "unresolved", "weighed")
#   open = not looked at yet; weighed = a conflict with her position, taken into her next position
FINDING_STATUS = ("new", "confirms", "refines", "contradicts")
STANCES = ("supports", "challenges", "neutral")          # toward the topic's thesis
RELEVANCE = ("core", "background", "off_topic")          # to the topic
CERTAINTY = {"established": 0.9, "reported": 0.6, "speculative": 0.3}   # -> findings.confidence
SOURCE_KINDS = ("wikipedia", "sep", "openalex", "arxiv", "web", "llm", "user")
TOPIC_STATUS = ("queued", "active", "resting", "retired", "explored")   # explored = DEEPLY EXPLORED (mastery confirmed)
CURRENT_STATUS = ("queued", "active", "resting")                          # the topics that hold a current slot
TOPIC_STAGES = ("explore", "synthesize", "test", "mature", "retired", "explored")   # a topic's life (set at checkpoints)
EPISODE_KINDS = ("research", "synthesis")
INSIGHT_KINDS = ("link", "tension", "hypothesis", "analogy", "pattern")
INSIGHT_STATUS = ("new", "supported", "weakened", "dropped", "rejected")  # rejected: failed its grounding check
INSIGHT_CONFIDENCE = {"speculative": 0.3, "plausible": 0.5, "strong": 0.7}
REPORT_KINDS = ("daily", "weekly", "mastery")   # mastery: the brief written when a topic is deeply explored
FACT_KINDS = ("stated", "observed")             # person_facts: said by them about themselves / seen in what they ask
# what Piper may keep about a person - anything else the digest drops (people.py, people_digest.py)
FACT_CATEGORIES = ("hobbies", "interests", "work_and_projects", "plans", "age", "likes", "how_to_talk", "asks_about")
QUESTION_STATUS = ("open", "answered", "declined", "retired")
SELF_CATEGORIES = ("place", "origin", "name", "history", "makers", "hopes")   # what Steve tells her about herself

PEOPLE_DDL = """
CREATE TABLE IF NOT EXISTS people (
    id              INTEGER PRIMARY KEY,
    name            TEXT NOT NULL UNIQUE COLLATE NOCASE,   -- as vision knows them
    first_met       TEXT NOT NULL,
    last_seen       TEXT,
    visits          INTEGER NOT NULL DEFAULT 0,
    portrait        TEXT NOT NULL DEFAULT '',  -- 2-3 sentences, rewritten when facts change
    portrait_at     TEXT,
    last_asked      TEXT,                      -- the one question per visit
    asked           INTEGER NOT NULL DEFAULT 0,
    answered        INTEGER NOT NULL DEFAULT 0,
    declines_in_row INTEGER NOT NULL DEFAULT 0
);
CREATE TABLE IF NOT EXISTS conversations (
    id          INTEGER PRIMARY KEY,
    started_at  TEXT NOT NULL,
    ended_at    TEXT NOT NULL,
    people      TEXT NOT NULL DEFAULT '[]',    -- JSON: names of the people who spoke
    turns       TEXT NOT NULL DEFAULT '[]',    -- JSON: [{"who", "role" (person | piper), "text", "t"}]
    question    TEXT NOT NULL DEFAULT '{}',    -- JSON: {"person", "id", "text", "answer", "outcome"}
    received_at TEXT NOT NULL,
    digested_at TEXT,                          -- NULL = not yet turned into facts
    digest      TEXT NOT NULL DEFAULT '{}'     -- JSON: what the digest did (counts, attempts, error)
);
CREATE TABLE IF NOT EXISTS visit_summaries (
    conversation_id INTEGER PRIMARY KEY REFERENCES conversations(id) ON DELETE CASCADE,
    summary     TEXT NOT NULL DEFAULT '',
    piper_said  TEXT NOT NULL DEFAULT '',      -- an opinion or a promise of her own
    open        TEXT NOT NULL DEFAULT '[]',    -- JSON: what was left unfinished
    made_by     TEXT NOT NULL DEFAULT '',      -- the model
    created_at  TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS person_facts (
    id              INTEGER PRIMARY KEY,
    person_id       INTEGER NOT NULL REFERENCES people(id) ON DELETE CASCADE,
    text            TEXT NOT NULL,
    kind            TEXT NOT NULL DEFAULT 'stated',     -- stated | observed
    category        TEXT NOT NULL,                      -- FACT_CATEGORIES
    confidence      REAL NOT NULL DEFAULT 0.9,
    times           INTEGER NOT NULL DEFAULT 1,         -- how often it came up (confirmed)
    created_at      TEXT NOT NULL,
    confirmed_at    TEXT NOT NULL,
    superseded_by   INTEGER REFERENCES person_facts(id) ON DELETE SET NULL,   -- NULL = current
    conversation_id INTEGER REFERENCES conversations(id) ON DELETE SET NULL,
    embedding       BLOB
);
CREATE TABLE IF NOT EXISTS person_questions (
    id          INTEGER PRIMARY KEY,
    person_id   INTEGER NOT NULL REFERENCES people(id) ON DELETE CASCADE,
    key         TEXT NOT NULL,                 -- the starter question's key (one of each per person)
    text        TEXT NOT NULL,
    origin      TEXT NOT NULL DEFAULT 'starter',   -- starter | follow_up (phase 2)
    seq         INTEGER NOT NULL DEFAULT 0,        -- asking order
    status      TEXT NOT NULL DEFAULT 'open',      -- open | answered | declined | retired
    asked_at    TEXT,
    answer      TEXT NOT NULL DEFAULT '',
    created_at  TEXT NOT NULL,
    UNIQUE (person_id, key)
);
CREATE TABLE IF NOT EXISTS person_notes (
    id          INTEGER PRIMARY KEY,
    person_id   INTEGER NOT NULL REFERENCES people(id) ON DELETE CASCADE,   -- who asked; only they are told it
    text        TEXT NOT NULL,                 -- the note, readable on its own
    said        TEXT NOT NULL DEFAULT '',      -- what they said
    private     INTEGER NOT NULL DEFAULT 0,    -- health, money ...: only in answer to a question about it
    created_at  TEXT NOT NULL,
    updated_at  TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS ix_person_notes  ON person_notes(person_id);
CREATE VIRTUAL TABLE IF NOT EXISTS person_notes_fts USING fts5(text, content='person_notes', content_rowid='id',
                                                               tokenize='porter unicode61');
CREATE TRIGGER IF NOT EXISTS person_notes_ai AFTER INSERT ON person_notes BEGIN
    INSERT INTO person_notes_fts(rowid, text) VALUES (new.id, new.text);
END;
CREATE TRIGGER IF NOT EXISTS person_notes_ad AFTER DELETE ON person_notes BEGIN
    INSERT INTO person_notes_fts(person_notes_fts, rowid, text) VALUES ('delete', old.id, old.text);
END;
CREATE TRIGGER IF NOT EXISTS person_notes_au AFTER UPDATE OF text ON person_notes BEGIN
    INSERT INTO person_notes_fts(person_notes_fts, rowid, text) VALUES ('delete', old.id, old.text);
    INSERT INTO person_notes_fts(rowid, text) VALUES (new.id, new.text);
END;
CREATE INDEX IF NOT EXISTS ix_person_facts  ON person_facts(person_id);
CREATE INDEX IF NOT EXISTS ix_person_qs     ON person_questions(person_id);
CREATE INDEX IF NOT EXISTS ix_conv_digested ON conversations(digested_at);

CREATE TABLE IF NOT EXISTS self_facts (
    id              INTEGER PRIMARY KEY,
    text            TEXT NOT NULL,                      -- about Piper, as "you ..." ("live in Asheville")
    category        TEXT NOT NULL,                      -- SELF_CATEGORIES
    confidence      REAL NOT NULL DEFAULT 0.9,
    times           INTEGER NOT NULL DEFAULT 1,
    told_by         TEXT NOT NULL DEFAULT '',
    created_at      TEXT NOT NULL,
    confirmed_at    TEXT NOT NULL,
    superseded_by   INTEGER REFERENCES self_facts(id) ON DELETE SET NULL,
    conversation_id INTEGER REFERENCES conversations(id) ON DELETE SET NULL
);
CREATE TABLE IF NOT EXISTS self_questions (
    id          INTEGER PRIMARY KEY,
    key         TEXT NOT NULL UNIQUE,
    text        TEXT NOT NULL,
    seq         INTEGER NOT NULL DEFAULT 0,
    status      TEXT NOT NULL DEFAULT 'open',      -- open | answered | declined | retired
    asked_at    TEXT,
    asked_of    TEXT NOT NULL DEFAULT '',
    answer      TEXT NOT NULL DEFAULT '',
    created_at  TEXT NOT NULL
);
"""

DDL = """
CREATE TABLE IF NOT EXISTS topics (
    id          INTEGER PRIMARY KEY,
    name        TEXT NOT NULL UNIQUE COLLATE NOCASE,
    parent_id   INTEGER REFERENCES topics(id),
    description TEXT NOT NULL DEFAULT '',
    thesis      TEXT NOT NULL DEFAULT '',          -- a position to examine ('' = open exploration)
    origin      TEXT NOT NULL DEFAULT 'seed',      -- seed | user | spawned | surprise | calibration
    status      TEXT NOT NULL DEFAULT 'queued',    -- queued | active | resting | retired
    stage       TEXT NOT NULL DEFAULT 'explore',   -- explore | synthesize | test | mature | retired | explored
    mastery     TEXT NOT NULL DEFAULT '',          -- '' | candidate (Piper requests mastery; you confirm)
    mastered_at TEXT,                              -- when mastery was confirmed (status -> explored)
    novelty     REAL,                              -- curiosity scores, 0..1 (set by the loop)
    progress    REAL,
    saturation  REAL,
    created_at  TEXT NOT NULL,
    updated_at  TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS episodes (
    id          INTEGER PRIMARY KEY,
    topic_id    INTEGER NOT NULL REFERENCES topics(id),
    kind        TEXT NOT NULL DEFAULT 'research',  -- research | synthesis
    angle       TEXT NOT NULL DEFAULT '',          -- the question / direction of this cycle
    model       TEXT NOT NULL DEFAULT '',
    started_at  TEXT NOT NULL,
    ended_at    TEXT,
    outcome     TEXT,                              -- e.g. progress | stalled | interrupted | error
    summary     TEXT NOT NULL DEFAULT '',
    stats       TEXT NOT NULL DEFAULT '{}'         -- JSON
);

CREATE TABLE IF NOT EXISTS sources (
    id           INTEGER PRIMARY KEY,
    kind         TEXT NOT NULL,                    -- wikipedia | web | llm | user
    title        TEXT NOT NULL DEFAULT '',
    url          TEXT,
    ref          TEXT NOT NULL UNIQUE,             -- de-duplication key: the url, or kind:title
    retrieved_at TEXT NOT NULL,
    meta         TEXT NOT NULL DEFAULT '{}'        -- JSON
);

CREATE TABLE IF NOT EXISTS findings (
    id          INTEGER PRIMARY KEY,
    text        TEXT NOT NULL,
    kind        TEXT NOT NULL DEFAULT 'fact',      -- fact | pattern | quantity | question
    topic_id    INTEGER NOT NULL REFERENCES topics(id),
    episode_id  INTEGER REFERENCES episodes(id),
    confidence  REAL NOT NULL DEFAULT 0.5,
    status      TEXT NOT NULL DEFAULT 'new',       -- new | confirms | refines | contradicts
    stance      TEXT NOT NULL DEFAULT 'neutral',   -- supports | challenges | neutral (toward the thesis)
    relevance   TEXT NOT NULL DEFAULT 'core',      -- core | background | off_topic (to the topic)
    stance_reason TEXT NOT NULL DEFAULT '',        -- the judge's one-line reason
    judged_by   TEXT,                              -- model that judged stance + relevance (NULL = not yet)
    relates_to  INTEGER REFERENCES findings(id),   -- the finding it confirms / refines / contradicts
    created_at  TEXT NOT NULL,
    embedding   BLOB,                              -- float32, unit length (NULL if not embedded yet)
    folded_into INTEGER REFERENCES findings(id) ON DELETE SET NULL,   -- the gist that holds it (sleep)
    faded_at    TEXT,                              -- left active memory (still counts as evidence)
    worn_at     TEXT,                              -- its wording is kept only in revisions
    slept_at    TEXT                               -- sleep last looked at it
);

CREATE TABLE IF NOT EXISTS finding_sources (
    finding_id  INTEGER NOT NULL REFERENCES findings(id) ON DELETE CASCADE,
    source_id   INTEGER NOT NULL REFERENCES sources(id),
    excerpt     TEXT NOT NULL DEFAULT '',
    PRIMARY KEY (finding_id, source_id)
);

CREATE TABLE IF NOT EXISTS concepts (
    id          INTEGER PRIMARY KEY,
    name        TEXT NOT NULL UNIQUE COLLATE NOCASE,
    aliases     TEXT NOT NULL DEFAULT '[]',        -- JSON list of other names merged into it
    created_at  TEXT NOT NULL,
    embedding   BLOB
);

CREATE TABLE IF NOT EXISTS relations (
    id          INTEGER PRIMARY KEY,
    subject_id  INTEGER NOT NULL REFERENCES concepts(id),
    predicate   TEXT NOT NULL,
    object_id   INTEGER NOT NULL REFERENCES concepts(id),
    finding_id  INTEGER REFERENCES findings(id) ON DELETE CASCADE,
    confidence  REAL NOT NULL DEFAULT 0.5,
    created_at  TEXT NOT NULL,
    UNIQUE (subject_id, predicate, object_id, finding_id)
);

CREATE TABLE IF NOT EXISTS series (
    id          INTEGER PRIMARY KEY,
    finding_id  INTEGER REFERENCES findings(id) ON DELETE CASCADE,
    label       TEXT NOT NULL,
    x_label     TEXT NOT NULL DEFAULT '',
    y_label     TEXT NOT NULL DEFAULT '',
    units       TEXT NOT NULL DEFAULT '',
    points      TEXT NOT NULL DEFAULT '[]',        -- JSON [[x, y], ...]
    created_at  TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS remarks (
    id            INTEGER PRIMARY KEY,
    topic_id      INTEGER REFERENCES topics(id),   -- NULL = about Piper's research in general
    kind          TEXT NOT NULL,                   -- e.g. learned | interesting | unsure | next
    text          TEXT NOT NULL,
    written_at    TEXT NOT NULL,
    superseded_by INTEGER REFERENCES remarks(id)   -- NULL = current
);

CREATE TABLE IF NOT EXISTS notable (
    id          INTEGER PRIMARY KEY,
    kind        TEXT NOT NULL,                     -- contradiction | surprise | loop | jump | garbled ...
    title       TEXT NOT NULL,
    refs        TEXT NOT NULL DEFAULT '{}',        -- JSON: {"findings": [...], "topics": [...], ...}
    created_at  TEXT NOT NULL,
    reviewed_at TEXT
);

CREATE TABLE IF NOT EXISTS tags (
    id    INTEGER PRIMARY KEY,
    name  TEXT NOT NULL UNIQUE COLLATE NOCASE
);
CREATE TABLE IF NOT EXISTS finding_tags (
    finding_id  INTEGER NOT NULL REFERENCES findings(id) ON DELETE CASCADE,
    tag_id      INTEGER NOT NULL REFERENCES tags(id),
    PRIMARY KEY (finding_id, tag_id)
);

CREATE TABLE IF NOT EXISTS events (
    id    INTEGER PRIMARY KEY,
    ts    TEXT NOT NULL,
    kind  TEXT NOT NULL,                           -- e.g. topic_chosen | query_sent | finding ...
    data  TEXT NOT NULL DEFAULT '{}'               -- JSON
);

CREATE TABLE IF NOT EXISTS insights (
    id          INTEGER PRIMARY KEY,
    topic_id    INTEGER NOT NULL REFERENCES topics(id),   -- the topic synthesis was working on
    episode_id  INTEGER REFERENCES episodes(id),          -- the synthesis cycle
    statement   TEXT NOT NULL,
    kind        TEXT NOT NULL DEFAULT 'link',      -- link | tension | hypothesis | analogy | pattern
    confidence  REAL NOT NULL DEFAULT 0.5,
    status      TEXT NOT NULL DEFAULT 'new',       -- new | supported | weakened | dropped | rejected
    trace       TEXT NOT NULL DEFAULT '{}',        -- JSON: selection, steps (+checks), grounding, thinking, model
    created_at  TEXT NOT NULL,
    updated_at  TEXT NOT NULL,
    embedding   BLOB
);
CREATE TABLE IF NOT EXISTS insight_findings (
    insight_id  INTEGER NOT NULL REFERENCES insights(id) ON DELETE CASCADE,
    finding_id  INTEGER NOT NULL REFERENCES findings(id) ON DELETE CASCADE,
    PRIMARY KEY (insight_id, finding_id)
);
CREATE TABLE IF NOT EXISTS insight_questions (
    insight_id  INTEGER NOT NULL REFERENCES insights(id) ON DELETE CASCADE,
    finding_id  INTEGER NOT NULL REFERENCES findings(id) ON DELETE CASCADE,   -- a kind='question' finding
    PRIMARY KEY (insight_id, finding_id)
);
CREATE TABLE IF NOT EXISTS insight_events (
    id          INTEGER PRIMARY KEY,
    insight_id  INTEGER NOT NULL REFERENCES insights(id) ON DELETE CASCADE,
    ts          TEXT NOT NULL,
    kind        TEXT NOT NULL,                     -- created | evidence | restated | review | status
    data        TEXT NOT NULL DEFAULT '{}'
);
CREATE TABLE IF NOT EXISTS reports (
    id          INTEGER PRIMARY KEY,
    kind        TEXT NOT NULL,                     -- daily | weekly
    period_start TEXT NOT NULL,
    period_end  TEXT NOT NULL,
    created_at  TEXT NOT NULL,
    text        TEXT NOT NULL,                     -- markdown
    data        TEXT NOT NULL DEFAULT '{}'         -- JSON: the numbers behind it (balances, counts ...)
);

CREATE INDEX IF NOT EXISTS ix_findings_topic   ON findings(topic_id);
-- (the people tables: PEOPLE_DDL, appended below)

CREATE INDEX IF NOT EXISTS ix_insights_topic   ON insights(topic_id);
CREATE INDEX IF NOT EXISTS ix_insight_events   ON insight_events(insight_id);
CREATE INDEX IF NOT EXISTS ix_findings_episode ON findings(episode_id);
CREATE INDEX IF NOT EXISTS ix_relations_subj   ON relations(subject_id);
CREATE INDEX IF NOT EXISTS ix_relations_obj    ON relations(object_id);
CREATE INDEX IF NOT EXISTS ix_relations_find   ON relations(finding_id);
CREATE INDEX IF NOT EXISTS ix_episodes_topic   ON episodes(topic_id);
CREATE INDEX IF NOT EXISTS ix_remarks_topic    ON remarks(topic_id);

-- full-text search over findings, kept in step by triggers
CREATE VIRTUAL TABLE IF NOT EXISTS findings_fts USING fts5(text, content='findings', content_rowid='id');
CREATE TRIGGER IF NOT EXISTS findings_ai AFTER INSERT ON findings BEGIN
    INSERT INTO findings_fts(rowid, text) VALUES (new.id, new.text);
END;
CREATE TRIGGER IF NOT EXISTS findings_ad AFTER DELETE ON findings BEGIN
    INSERT INTO findings_fts(findings_fts, rowid, text) VALUES ('delete', old.id, old.text);
END;
CREATE TRIGGER IF NOT EXISTS findings_au AFTER UPDATE OF text ON findings BEGIN
    INSERT INTO findings_fts(findings_fts, rowid, text) VALUES ('delete', old.id, old.text);
    INSERT INTO findings_fts(rowid, text) VALUES (new.id, new.text);
END;
"""

FREE_KINDS = ("question", "conclusion", "new", "return", "nothing")   # what a free hour can go to
FREE_DDL = """
CREATE TABLE IF NOT EXISTS free_choices (
    night          TEXT PRIMARY KEY,                  -- local date
    options        TEXT NOT NULL,                     -- JSON, in the order shown: [{"kind", "text", "subject", "ref"}]
    picked         INTEGER NOT NULL,                  -- its place in options
    kind           TEXT NOT NULL,                     -- FREE_KINDS
    text           TEXT NOT NULL,                     -- the option as she read it
    subject        TEXT NOT NULL,                     -- the bare question, conclusion or article title
    ref            TEXT NOT NULL DEFAULT '{}',        -- JSON: {"topic", "question" | "insight"} or {"title"}
    why            TEXT NOT NULL DEFAULT '',          -- her stated reason (not shown to conversation)
    thinking       TEXT NOT NULL DEFAULT '',
    model          TEXT NOT NULL DEFAULT '',
    status         TEXT NOT NULL DEFAULT 'chosen',    -- chosen (under way) | done | cut short
    work           TEXT NOT NULL DEFAULT '[]',        -- JSON: [{"question", "answer", "pages", "notes" | "episode"}]
    chosen_at      TEXT NOT NULL,
    ended_at       TEXT,
    came_of_it     TEXT NOT NULL DEFAULT '',          -- looking back, the next night
    again          TEXT NOT NULL DEFAULT '',          -- yes | no | unsure
    again_why      TEXT NOT NULL DEFAULT '',
    looked_back_at TEXT
);
"""

REVISIONS_DDL = """
CREATE TABLE IF NOT EXISTS revisions (
    id          INTEGER PRIMARY KEY,
    ts          TEXT NOT NULL,
    item        TEXT NOT NULL,                     -- finding | gist | position | ...
    item_id     INTEGER,
    change      TEXT NOT NULL,                     -- created | folded | faded | worn | restated | settled | position
    before      TEXT NOT NULL DEFAULT '',
    after       TEXT NOT NULL DEFAULT '',
    why         TEXT NOT NULL DEFAULT '',
    by          TEXT NOT NULL DEFAULT '',          -- sleep | research | the model
    topic_id    INTEGER
);
CREATE INDEX IF NOT EXISTS ix_revisions_item ON revisions(item, item_id);
CREATE INDEX IF NOT EXISTS ix_revisions_ts ON revisions(ts);
"""
SLEEP_DDL = REVISIONS_DDL + """
CREATE TABLE IF NOT EXISTS tensions (
    id          INTEGER PRIMARY KEY,
    topic_id    INTEGER,
    a_id        INTEGER REFERENCES findings(id) ON DELETE CASCADE,
    b_id        INTEGER REFERENCES findings(id) ON DELETE CASCADE,   -- NULL: a finding against her position
    verdict     TEXT NOT NULL DEFAULT 'open',      -- TENSION_VERDICTS
    weaker      INTEGER,                           -- for 'outdated': the finding that gave way
    note        TEXT NOT NULL DEFAULT '',          -- why / under which conditions each holds
    by          TEXT NOT NULL DEFAULT '',
    created_at  TEXT NOT NULL,
    settled_at  TEXT
);
CREATE INDEX IF NOT EXISTS ix_tensions_a ON tensions(a_id);
CREATE INDEX IF NOT EXISTS ix_tensions_b ON tensions(b_id);
"""

DDL += PEOPLE_DDL + FREE_DDL + SLEEP_DDL
PEOPLE_DDL += REVISIONS_DDL          # the people stores keep corrections there too (people.change_memory)
