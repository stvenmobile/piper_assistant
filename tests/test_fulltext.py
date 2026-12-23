"""
Whole papers: the three formats as text, where they are fetched from (no network here), what is read again and what isn't,
and tools/source_report.py.

The samples are made up, in the structure of real files; the parser was also tried on 552 real arXiv pages and on real
Europe PMC and GROBID files (2026-12-20).

Version 1.0.0 - created 2026-12-20, last modified 2026-12-20
"""
import gzip
import importlib.util
import io
import json
import urllib.error
from pathlib import Path

import pytest

from piper_research import fulltext as F
from piper_research import papers as papers_module
from piper_research.papers import ArXiv, OpenAlex, _pmcid
from piper_research.wiki import passages
from test_papers import ABSTRACT, ATOM, WORK, FakePapers
from test_research import CFG, PAGE, finding, world  # noqa: F401  (fixture)

LONG = " ".join(f"Robins were tested in cage number {i} and turned to the north in every trial." for i in range(60))

JATS = f"""<?xml version="1.0"?><article xmlns:xlink="http://www.w3.org/1999/xlink"><front><article-meta><abstract><p>Not the body.</p></abstract>
</article-meta></front><body><sec id="s1"><title>1. Introduction</title><p>{ABSTRACT}</p>
<p>Robins steer by the field [<xref ref-type="bibr" rid="b1">1</xref>,<xref ref-type="bibr" rid="b2">2</xref>], see <xref ref-type="fig" rid="f1">Fig. 1</xref>.</p>
<fig id="f1"><caption><p>A caption.</p></caption></fig></sec>
<sec id="s2"><title>Results</title><sec><title>Night tests</title><p>{LONG}</p><table-wrap><table><tr><td>cell</td></tr></table></table-wrap></sec></sec>
<sec id="s3"><title>Author Contributions</title><p>A.O. caught the birds.</p><sec><title>More of it</title><p>B.T. fed them.</p></sec></sec>
<sec id="s4"><title>Discussion</title><p>The compass may sit in the eye.</p></sec></body><back><ref-list><ref><p>Smith</p></ref></ref-list></back></article>"""

TEI = f"""<?xml version="1.0"?><TEI xmlns="http://www.tei-c.org/ns/1.0"><teiHeader><p>Header.</p></teiHeader><text><body>
<div><head n="1.">Introduction</head><p>{ABSTRACT} Others agree <ref type="bibr" target="#b0">(Smith, 2001)</ref>.</p></div>
<div><head n="2.">Results</head></div><div><head n="2.1.">Night tests</head><p>{LONG}</p><formula>x=1</formula></div>
<div><head>Data availability</head><p>On request.</p></div><figure><head>Figure 1</head><p>A caption.</p></figure></body>
<back><div type="references"><p>Smith</p></div></back></text></TEI>"""

HTML = f"""<!DOCTYPE html><html><head><title>t</title><script>var a = "<p class='ltx_p'>no</p>";</script></head><body>
<nav><p class="ltx_p">Menu.</p></nav><article class="ltx_document"><h1 class="ltx_title ltx_title_document">A title</h1>
<div class="ltx_authors"><p class="ltx_p">Names.</p></div><div class="ltx_abstract"><h6 class="ltx_title">Abstract</h6><p class="ltx_p">Again.</p></div>
<section class="ltx_section"><h2 class="ltx_title ltx_title_section"><span class="ltx_tag ltx_tag_section">1 </span>Introduction</h2>
<div class="ltx_para"><p class="ltx_p">{ABSTRACT}<br class="ltx_break"> A field of <math alttext="B=50"><mi>B</mi></math> units turns them
<cite class="ltx_cite">[<a href="#b1">3</a>]</cite>, and so does <math alttext="\\frac{{1}}{{2}}"><mi>z</mi></math> of it.</p></div>
<section class="ltx_subsection"><h3 class="ltx_title ltx_title_subsection"><span class="ltx_tag">1.1 </span>Night <em>tests</em></h3><p class="ltx_p">{LONG}</p>
<figure class="ltx_table"><table><tr><td><p class="ltx_p">cell</p></td></tr></table></figure></section></section>
<section class="ltx_bibliography"><h2 class="ltx_title ltx_title_bibliography">References</h2><p class="ltx_p">Smith</p></section></article></body></html>"""


# ---- the formats -----------------------------------------------------------------------------------
@pytest.mark.parametrize("read, sample", [(F.jats, JATS), (F.tei, TEI), (F.arxiv, HTML)])
def test_a_paper_becomes_sections_without_references_captions_or_tables(read, sample):
    text = read(sample.encode())
    assert text.startswith("== Introduction ==\n") and "=== Night tests ===" in text and ABSTRACT in text and LONG in text
    for gone in ("Smith", "caption", "cell", "Menu", "Names", "Again", "Header", "Not the body", "On request", "caught", "fed them", "[", "()"):
        assert gone not in text
    assert {p["section"] for p in passages({"title": "t", "text": text, "kind": "openalex"})} >= {"Introduction", "Night tests"}


def test_a_left_out_section_takes_its_subsections_along_but_not_the_next_section():
    assert "The compass may sit in the eye." in F.jats(JATS.encode())


def test_simple_formulas_stay_and_latex_ones_go():
    text = F.arxiv(HTML.encode())
    assert "A field of B=50 units" in text and "frac" not in text


def test_only_the_right_and_whole_paper_is_accepted():
    text = F.jats(JATS.encode())
    assert F.same_paper("Cry4a in the robin retina", ABSTRACT, text)
    assert not F.same_paper("Cry4a in the robin retina", ABSTRACT, "== Introduction ==\n" + "Stock markets fell on Monday. " * 300)
    assert not F.same_paper("Cry4a in the robin retina", ABSTRACT, ABSTRACT)                       # the abstract again


# ---- fetching --------------------------------------------------------------------------------------
class Web:
    """Stands in for urlopen: the first key that is in the address decides the answer (bytes, or an HTTP status)."""
    def __init__(self, answers):
        self.answers, self.asked = answers, []

    def __call__(self, req, timeout=None):
        url = req.full_url
        self.asked.append(url)
        a = next(v for k, v in self.answers.items() if k in url)
        if isinstance(a, int):
            raise urllib.error.HTTPError(url, a, "no", {}, None)
        r = io.BytesIO(a)
        r.headers = {}
        return r


@pytest.fixture
def web(monkeypatch):
    def use(answers):
        w = Web(answers)
        monkeypatch.setattr(papers_module.urllib.request, "urlopen", w)
        monkeypatch.setattr(papers_module.time, "sleep", lambda s: None)
        return w
    return use


def found(**more) -> bytes:
    return json.dumps({"results": [{**WORK, **more}]}).encode()


PMC = {"ids": {"pmcid": "https://www.ncbi.nlm.nih.gov/pmc/articles/8196054"}}
COPY = {"has_content": {"pdf": True, "grobid_xml": True}}


def test_the_whole_paper_comes_from_europe_pmc_and_is_fetched_once(web, tmp_path):
    w = web({"api.openalex": found(**PMC, **COPY), "PMC8196054/fullTextXML": JATS.encode()})
    oa = OpenAlex(tmp_path, api_key="secret")
    [pid] = oa.search("robin")
    assert oa.readable(pid) and len(w.asked) == 1                             # the search alone fetches nothing more
    p = oa.page(pid)
    assert p["full"] and p["full_from"] == "Europe PMC" and "=== Night tests ===" in p["text"]
    assert p["text"].startswith("== Abstract ==\n") and "Cited by 40" in p["text"]
    oa.search("robin")                                                        # found again: not overwritten by the abstract
    assert oa.page(pid)["full"] and sum("fullTextXML" in u for u in w.asked) == 1
    assert OpenAlex(tmp_path).page(pid)["full"]                               # after a restart, too
    assert not oa._recent                                                     # whole papers aren't kept in memory


def test_openalex_own_copy_is_the_second_choice_and_needs_the_key(web, tmp_path):
    w = web({"api.openalex": found(**PMC, **COPY), "fullTextXML": 404, "grobid-xml": gzip.compress(TEI.encode())})
    p = (oa := OpenAlex(tmp_path / "a", api_key="secret")).page(oa.search("robin")[0])
    assert p["full"] and p["full_from"] == "OpenAlex" and "W123.grobid-xml?api_key=secret" in w.asked[-1]
    w = web({"api.openalex": found(**COPY)})
    oa = OpenAlex(tmp_path / "b")
    [pid] = oa.search("robin")
    p = oa.page(pid)
    assert not oa.readable(pid) and not p["full"] and "Cryptochrome" in p["text"] and len(w.asked) == 1
    assert not oa.page(pid).get("full_tried")                                 # with a key tomorrow, it is tried


def test_a_daily_limit_on_openalex_copies(web, tmp_path):
    web({"api.openalex": found(**COPY), "grobid-xml": 500})
    oa = OpenAlex(tmp_path, api_key="secret")
    oa.MAX_DOWNLOADS = 1
    [pid] = oa.search("robin")
    assert oa.readable(pid)
    assert oa.page(pid)["full_from"] == "HTTP 500" and not oa.readable(pid)
    assert "enough" in oa.page(pid)["full_from"]


def test_no_full_text_is_remembered_but_a_failure_is_tried_again(web, tmp_path):
    w = web({"export.arxiv": ATOM.encode(), "arxiv.org/html": 404})
    ax = ArXiv(tmp_path)
    [pid] = ax.search("consciousness")
    assert ax.readable(pid)
    assert not ax.page(pid)["full"] and not ax.page(pid)["full"] and not ax.readable(pid)
    assert sum("/html/" in u for u in w.asked) == 1
    w = web({"export.arxiv": ATOM.encode(), "arxiv.org/html": 503})
    ax = ArXiv(tmp_path / "other")
    [pid] = ax.search("consciousness")
    ax.page(pid), ax.page(pid)
    assert sum("/html/" in u for u in w.asked) == 2


def test_arxiv_whole_preprint_and_the_wrong_file(web, tmp_path):
    w = web({"export.arxiv": ATOM.encode(), "arxiv.org/html": HTML.encode()})
    ax = ArXiv(tmp_path)
    p = ax.page(ax.search("consciousness")[0])
    assert p["full"] and w.asked[-1] == "https://arxiv.org/html/2308.08708v3" and "not peer-reviewed" in p["text"]
    web({"export.arxiv": ATOM.encode(), "arxiv.org/html": HTML.replace(ABSTRACT, "Something else.").encode()})
    p = (ax := ArXiv(tmp_path / "b")).page(ax.search("consciousness")[0])
    assert not p["full"] and "not this paper" in p["full_from"] and ABSTRACT in p["text"]


def test_unreadable_files_leave_the_abstract(web, tmp_path):
    for i, junk in enumerate((b"<html>not xml", b"\x1f\x8bbroken", b"")):
        web({"api.openalex": found(**COPY), "grobid-xml": junk})
        p = (oa := OpenAlex(tmp_path / str(i), api_key="secret")).page(oa.search("robin")[0])
        assert not p["full"] and "Cryptochrome" in p["text"]


def test_too_many_requests_for_a_full_text_pauses_the_source(web, tmp_path):
    web({"export.arxiv": ATOM.encode(), "arxiv.org/html": 429})
    ax = ArXiv(tmp_path)
    assert "Cryptochrome" in ax.page(ax.search("consciousness")[0])["text"] and not ax.available()


def test_searching_goes_on_if_openalex_drops_a_field(monkeypatch, web, tmp_path):
    w = web({"has_content": 400, "api.openalex": found()})
    assert OpenAlex(tmp_path).search("robin") == ["W123"] and len(w.asked) == 2


def test_the_key_never_shows_in_an_error(web, tmp_path, monkeypatch):
    web({"api.openalex": found(**COPY)})
    oa = OpenAlex(tmp_path, api_key="secret")
    [pid] = oa.search("robin")
    def broken(req, timeout=None): raise ValueError(f"bad address {req.full_url}")
    monkeypatch.setattr(papers_module.urllib.request, "urlopen", broken)
    assert "secret" not in oa.page(pid)["full_from"]


def test_pmc_ids_with_and_without_the_prefix():
    assert _pmcid("https://www.ncbi.nlm.nih.gov/pmc/articles/PMC123") == _pmcid("https://www.ncbi.nlm.nih.gov/pmc/articles/123") == "PMC123"
    assert _pmcid(None) == ""


# ---- what she reads --------------------------------------------------------------------------------
def read_before(mem, tid, title, times):
    for i in range(times):
        mem.end_episode(mem.start_episode(tid, angle=f"q{i}"), "progress", "", pages=[title])


def wiki_pages(*titles):
    return {t: {**PAGE, "title": t, "url": f"u:{t}"} for t in titles}


def test_a_page_read_twenty_times_for_the_topic_gives_way(world):  # noqa: F811
    mem, llm, r, tid = world
    r.wiki.pages = wiki_pages("Old", "New")
    read_before(mem, tid, "Old", 20)
    assert [p["title"] for p in r.read("q", ["x"], tid)[0]] == ["New"]
    assert [p["title"] for p in r.read("q", ["x"])[0]] == ["Old", "New"]         # her free time: no topic, no history
    r.wiki.pages = wiki_pages("Old")
    assert [p["title"] for p in r.read("q", ["x"], tid)[0]] == ["Old"]           # nothing else: once more


class Shelf(FakePapers):
    """A paper source with several papers: {id: (page, readable)}."""
    def __init__(self, shelf):
        super().__init__("openalex", None)
        self.shelf = shelf
    def search(self, q, limit=1):
        self.searched.append(q)
        return list(self.shelf)
    def page(self, pid): return self.shelf[pid][0]
    peek = page
    def readable(self, pid): return self.shelf[pid][1]


def paper(title, **more):
    return {"title": title, "kind": "openalex", "revid": "2021", "url": f"u:{title}", "text": f"== Abstract ==\n{title} is about birds.", **more}


def test_whole_papers_first_and_dry_abstracts_last(world):  # noqa: F811
    mem, llm, r, tid = world
    src = Shelf({"1": (paper("Dry"), False), "2": (paper("Abstract"), False), "3": (paper("Whole", full=True), True)})
    r.papers, r.cfg = [src], {**CFG, "openalex_papers": 2}
    assert [p["title"] for p in r.read_papers(["x"], {"Dry": 5})] == ["Whole", "Abstract"]
    assert [p["title"] for p in r.read_papers(["x"], {"Whole": 5})] == ["Whole", "Dry"]          # 5 is no limit for a whole paper
    assert [p["title"] for p in r.read_papers(["x"], {"Whole": 20})] == ["Dry", "Abstract"]


def test_not_all_passages_come_from_one_page(world):  # noqa: F811
    _, _, r, _ = world
    r.cfg = {**CFG, "passages": 4, "passages_per_page": 2}
    ranked = [{"key": k, "n": i} for i, k in enumerate("AAAAB")]
    assert [c["n"] for c in r.pick(ranked)] == [0, 1, 2, 4]                       # B gets in; A fills what is left
    assert [c["n"] for c in r.pick(ranked[:4])] == [0, 1, 2, 3]


def test_papers_get_their_own_query_and_the_cycle_records_what_it_read(world):  # noqa: F811
    mem, llm, r, tid = world
    src = Shelf({"1": (paper("Whole", full=True, full_from="arXiv"), True)})
    r.papers, r.cfg = [src], {**CFG, "openalex_papers": 1, "passages": 10}
    llm.extract = [finding("Whole is about birds.", "Whole is about birds", passage=1)]
    out = r.cycle(topic=mem.get_topic(tid), question={"question": "How?", "why": "", "queries": ["birds"], "paper_query": "cryptochrome 4a robin"})
    assert src.searched == ["cryptochrome 4a robin"]
    [read] = [x for x in out["reads"] if x["title"] == "Whole"]
    assert read == {"title": "Whole", "kind": "openalex", "full": True, "new": 1, "passages": 1}
    [event] = [e for e in mem.events() if e["kind"] == "pages_read"]
    assert event["papers"] == [{"title": "Whole", "full": True, "from": "arXiv"}]


# ---- the report ------------------------------------------------------------------------------------
def test_source_report_counts_whole_papers_and_rereading(world):  # noqa: F811
    spec = importlib.util.spec_from_file_location("source_report", Path(__file__).parent.parent / "tools" / "source_report.py")
    tool = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tool)
    mem, llm, r, tid = world
    read_before(mem, tid, "Bird migration", 20)
    src = Shelf({"1": (paper("Whole", full=True), True)})
    r.papers, r.cfg = [src], {**CFG, "openalex_papers": 1, "passages": 10}
    llm.extract = [finding("Whole is about birds.", "Whole is about birds", passage=1)]
    r.cycle(topic=mem.get_topic(tid))
    m = tool.measure(mem.db, "2000-01-01", "2999-01-01")
    assert (m["cycles"], m["papers"], m["papers_whole"], m["new_whole"], m["wiki_worn"]) == (21, 1, 1, 1, 1)
    text = tool.report([tool.measure(mem.db, "1999-01-01", "2000-01-01"), m])
    assert "1 of 1 (100%)" in text and "not recorded yet" in text
