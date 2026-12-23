"""
Whole papers as plain text - so Piper reads a paper, not only its abstract.

Three formats, one result: the text in "== Section ==" form, which wiki.passages() cuts up like any other page.

    jats(xml)     Europe PMC / PubMed Central    www.ebi.ac.uk/europepmc/webservices/rest/<PMCID>/fullTextXML
    tei(xml)      OpenAlex's copies, read from the PDF by GROBID    content.openalex.org/works/<id>.grobid-xml
    arxiv(html)   arXiv's web version of a preprint    arxiv.org/html/<id>

Left out: reference lists, citation marks, figures, tables, footnotes, and sections that aren't about the subject
(funding, author contributions ...). A formula is kept only where the page has a text version of it.

same_paper() guards against a file that belongs to another paper: half of the abstract's longer words must be in the text.

Which papers are fetched, from where and how often is papers.py's business; nothing here touches the network.

Version 1.0.0 - created 2026-12-20, last modified 2026-12-20
History:
    1.0.0  2026-12-20  First version (step 1 of "more depth": whole papers from the sources already trusted).
"""
import re
import xml.etree.ElementTree as ET
from html.parser import HTMLParser

MIN_CHARS = 3000                                    # less than this isn't a paper: a notice, or only the abstract again
MAX_CHARS = 200_000                                 # a thesis or a book: the first part only
SKIP = re.compile(r"(references?|bibliography|literature cited|works cited|acknowledge?ments?|funding|financial support|"
                  r"author(s'?|'s)? contributions?|credit authorship|author (information|details)|about the authors?|"
                  r"(declaration|conflicts?) of (competing )?interests?|(competing|conflicting) (financial )?interests?|"
                  r"disclosures?|data( and code)? availability|code availability|availability of data|supplement(ary|al)|"
                  r"supporting information|additional (information|files?)|ethic(s|al)|consent (for|to)|abbreviations?|"
                  r"publisher'?s note|open access|rights and permissions|peer review|footnotes|notes)\b", re.I)


def _clean(text: str) -> str:
    text = re.sub(r"\s+", " ", text).strip()
    text = re.sub(r"\s*[\[(][\s,;.–—-]*[\])]", "", text)      # brackets left empty by a citation mark
    return re.sub(r"\s+([,.;:)\]])", r"\1", text)


def _heading(text: str) -> str:
    """A heading without its number ("2.1. Methods", "IV Results"), and without "=" (that marks headings)."""
    return re.sub(r"^(?:(?:\d+|[IVX]+|[A-Z])(?:\.\d+)*[.):]?\s+)(?=\S)", "", _clean(text).replace("=", " ")).strip()


class _Page:
    """Collects headings and paragraphs; everything under a left-out heading is dropped, its sub-sections too."""

    def __init__(self):
        self.lines, self.skip_level = [], None

    def heading(self, text: str, level: int):
        text = _heading(text)
        if self.skip_level is not None and level > self.skip_level:
            return
        self.skip_level = level if SKIP.match(text) else None
        if text and self.skip_level is None:
            mark = "=" * min(6, level + 1)
            self.lines.append(f"{mark} {text} {mark}")

    def paragraph(self, text: str):
        text = _clean(text)
        if text and self.skip_level is None:
            self.lines.append(text)

    def text(self) -> str:
        return "\n".join(self.lines)[:MAX_CHARS]


def _local(el) -> str:
    return el.tag.rsplit("}", 1)[-1] if isinstance(el.tag, str) else ""


def _inline(el, drop) -> str:
    """All text in an element; `drop(child)`: leave that child out (the text after it stays)."""
    parts = [el.text or ""]
    for c in el:
        if isinstance(c.tag, str) and not drop(c):
            parts.append(_inline(c, drop))
        parts.append(c.tail or "")
    return "".join(parts)


# ---- Europe PMC ------------------------------------------------------------------------------------
_JATS_DROP = {"fig", "fig-group", "table-wrap", "table-wrap-group", "supplementary-material", "fn", "tex-math", "math", "graphic",
              "media", "object-id", "label", "disp-formula", "ref-list"}


def _jats_drop(el) -> bool:
    return _local(el) in _JATS_DROP or (_local(el) == "xref" and el.get("ref-type") in ("bibr", "fn", "table-fn"))


def jats(data: bytes) -> str:
    root = ET.fromstring(data)
    body = next((e for e in root.iter() if _local(e) == "body"), None)
    if body is None:
        return ""
    page = _Page()

    def walk(el, level):
        for c in el:
            tag = _local(c)
            if tag == "sec":
                title = next((t for t in c if _local(t) == "title"), None)
                if title is not None:
                    page.heading(_inline(title, _jats_drop), level)
                walk(c, level + 1)
            elif tag in ("p", "disp-quote"):
                page.paragraph(_inline(c, _jats_drop))
            elif tag in ("list", "list-item", "boxed-text", "def-list"):
                walk(c, level)
    walk(body, 1)
    return page.text()


# ---- OpenAlex (GROBID) -----------------------------------------------------------------------------
def _tei_drop(el) -> bool:
    return _local(el) in ("figure", "formula", "note") or (_local(el) == "ref" and el.get("type") in ("bibr", "foot"))


def tei(data: bytes) -> str:
    root = ET.fromstring(data)
    text = next((e for e in root.iter() if _local(e) == "text"), None)
    body = next((e for e in text if _local(e) == "body"), None) if text is not None else None
    if body is None:
        return ""
    page = _Page()
    for div in body:                                # GROBID's sections are flat; a head's n="2.1" tells the level
        if _local(div) != "div":
            continue
        for c in div:
            if _local(c) == "head":
                page.heading(_inline(c, _tei_drop), 1 + (c.get("n") or "").strip(".").count("."))
            elif _local(c) in ("p", "list"):
                page.paragraph(_inline(c, _tei_drop))
    return page.text()


# ---- arXiv (LaTeXML's HTML) ------------------------------------------------------------------------
class _ArXivHTML(HTMLParser):
    VOID = {"area", "base", "br", "col", "embed", "hr", "img", "input", "link", "meta", "source", "track", "wbr"}
    DROP_TAGS = {"script", "style", "nav", "header", "footer", "table", "figure", "button", "svg"}
    DROP_CLASS = {"ltx_bibliography", "ltx_authors", "ltx_note", "ltx_cite", "ltx_abstract", "ltx_dates", "ltx_equationgroup",
                  "ltx_equation", "ltx_TOC", "ltx_tag", "ltx_ERROR", "ltx_page_footer", "ltx_classification", "ltx_keywords"}
    LEVEL = {"ltx_title_section": 1, "ltx_title_appendix": 1, "ltx_title_subsection": 2, "ltx_title_subsubsection": 3,
             "ltx_title_paragraph": 4}

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.page = _Page()
        self.inside = False                         # in the article itself (arXiv puts its own menus around it)
        self.dropping = []                          # open tags inside something left out
        self.buf, self.mode, self.level, self.depth = [], None, 0, 0

    def handle_starttag(self, tag, attrs):
        if tag in self.VOID:
            return
        a = dict(attrs)
        cls = set((a.get("class") or "").split())
        if self.dropping:
            self.dropping.append(tag)
            return
        if "ltx_document" in cls:
            self.inside = True
        if not self.inside:
            return
        if tag == "math":
            if self.mode and "\\" not in (a.get("alttext") or "\\"):      # "x=3" reads well, "\frac{..." doesn't
                self.buf.append(a["alttext"])
            self.dropping = [tag]
            return
        if tag in self.DROP_TAGS or cls & self.DROP_CLASS:
            self.dropping = [tag]
            return
        level = next((n for c, n in self.LEVEL.items() if c in cls), None)
        if level and tag in ("h1", "h2", "h3", "h4", "h5", "h6"):
            self.buf, self.mode, self.level, self.depth = [], "heading", level, 0
        elif tag == "p" and "ltx_p" in cls and self.mode is None:
            self.buf, self.mode, self.depth = [], "p", 0
        elif self.mode:
            self.depth += 1

    def handle_endtag(self, tag):
        if tag in self.VOID:
            return
        if self.dropping:
            if tag in self.dropping:                # tolerate a tag that was never closed
                while self.dropping.pop() != tag:
                    pass
            return
        if not self.mode:
            return
        if self.depth:
            self.depth -= 1
            return
        text = "".join(self.buf)
        if self.mode == "heading":
            self.page.heading(text, self.level)
        else:
            self.page.paragraph(text)
        self.mode = None

    def handle_data(self, data):
        if self.mode and not self.dropping:
            self.buf.append(data)


def arxiv(data: bytes) -> str:
    p = _ArXivHTML()
    p.feed(data.decode("utf-8", "replace"))
    p.close()
    return p.page.text()


# ---- is it the right paper? ------------------------------------------------------------------------
def _words(text: str) -> set[str]:
    return set(re.findall(r"[a-z]{6,}", text.lower()))


def same_paper(title: str, abstract: str, text: str) -> bool:
    """True if the text is long enough to be the paper and shares at least half of the longer words of its title and abstract
    (183 real papers: at least 0.56 of them; another paper from the same narrow field: 0.43 on average)."""
    want = _words(f"{title} {abstract}")
    return len(text) >= MIN_CHARS and bool(want) and len(want & _words(text)) >= 0.5 * len(want)
