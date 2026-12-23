"""
Research papers - the research loop's scholarly sources, beside Wikipedia and the SEP:

    OpenAlex   ~250 million works from every field, with abstracts (api.openalex.org). Metered:
               without a key the free allowance is small (about 100 searches a day), so set
               research.openalex_api_key for more. When the allowance runs out, OpenAlex says when
               it resets and Piper leaves it alone until then.
    arXiv      preprints in physics, biology, computer science (export.arxiv.org). Asks for a few
               seconds between requests; on "too many requests" Piper backs off for an hour.
               Preprints are NOT peer-reviewed, and their passages are labelled that way.

Same interface as wiki.Wikipedia and sep.SEP: search() -> ids, page() -> {"title", "revid", "url",
"text", "kind"} with the text in "== Section ==" form, so wiki.passages() can cut it.

search() gives the abstract (plus authors, year and venue). page() then tries to get the WHOLE paper
(fulltext.py turns it into text); page["full"] says whether it did, page["full_from"] from where, or why not:
    OpenAlex   Europe PMC first, for papers in PubMed Central (free, no key); else OpenAlex's own copy,
               which needs the key and costs $0.01 of its free $1 a day - so at most MAX_DOWNLOADS a day
    arXiv      its web version (arxiv.org/html), one request every 15 s as its robots.txt asks
Many papers aren't open, or have no such copy; those stay an abstract. Entries are cached on disk for
30 days, so a paper is fetched once, and "there is none" is remembered too.

Version 1.1.0 - created before 2026-11 (date not recorded), last modified 2026-12-20
History:
    1.1.0  2026-12-20  Whole papers, not only abstracts: page() fetches the full text; readable() says whether one is likely.
                       First version block in this file.
"""
import gzip
import hashlib
import json
import re
import time
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
import zlib
from pathlib import Path

from piper_research import fulltext
from piper_research.wiki import USER_AGENT, WikiError

CACHE_DAYS = 30
MAX_BYTES = 20_000_000                              # a full text larger than this is left alone


class PaperError(WikiError):
    """code: the HTTP status, or None (no connection, a time-out)."""
    def __init__(self, message: str, code: int | None = None):
        super().__init__(message)
        self.code = code


class _Source:
    kind = ""
    min_gap = 0.0                                   # seconds between requests

    def __init__(self, cache_dir: str | Path | None = None, timeout: float = 30.0, full_text: bool = True):
        self.cache_dir = Path(cache_dir) if cache_dir else None
        self.timeout = timeout
        self.requests = 0
        self._last = 0.0
        self.paused_until = 0.0                     # time.time() before which we don't ask
        self.pause_reason = ""
        self.full_text = full_text                  # False: abstracts only
        self._last_full = 0.0

    def available(self) -> bool:
        return time.time() >= self.paused_until

    def pause(self, seconds: float, reason: str):
        self.paused_until = time.time() + max(60.0, seconds)
        self.pause_reason = reason

    def _open(self, url: str):
        wait = self._last + self.min_gap - time.monotonic()
        if wait > 0:
            time.sleep(wait)
        req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
        try:
            r = urllib.request.urlopen(req, timeout=self.timeout)
            self.requests += 1
            return r
        except urllib.error.HTTPError as e:
            if e.code == 429:
                self.on_limited(e.headers)
            raise PaperError(f"{self.kind} request failed: HTTP {e.code}", e.code) from e
        except Exception as e:
            raise PaperError(f"{self.kind} request failed: {e}") from e
        finally:
            self._last = time.monotonic()

    def on_limited(self, headers):
        self.pause(3600, "too many requests")

    # ---- the cache, keyed by paper id ----------------------------------------------------------------
    def _cache_path(self, pid: str) -> Path | None:
        if not self.cache_dir:
            return None
        return self.cache_dir / (hashlib.sha1(pid.encode()).hexdigest()[:16] + ".json")

    def _cached(self, pid: str) -> dict | None:
        p = self._cache_path(pid)
        if p and p.exists() and time.time() - p.stat().st_mtime < CACHE_DAYS * 86400:
            return json.loads(p.read_text(encoding="utf-8"))
        return None

    def _store(self, pid: str, page: dict):
        p = self._cache_path(pid)
        if p:
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(json.dumps(page), encoding="utf-8")
        if p and page.get("full"):
            self._recent.pop(pid, None)             # whole papers stay on disk: the service runs for weeks
        else:
            self._recent[pid] = page

    _recent: dict

    def page(self, pid: str) -> dict | None:
        """The paper found by search(): the whole of it if it can be had, else its abstract. Never raises for a full
        text that can't be had."""
        page = self.peek(pid)
        if page is None or not self.full_text or page.get("full") or page.get("full_tried"):
            return page
        try:
            text, where = self._full(pid, page)
        except PaperError as e:                     # 404 and the like: there is none. Anything else: try again another time
            if e.code in (400, 401, 403, 404, 410, 415):
                text, where = "", str(e)
            else:
                return {**page, "full": False, "full_from": str(e)}
        except (ET.ParseError, ValueError, EOFError, OSError, zlib.error) as e:
            text, where = "", f"unreadable: {e}"
        abstract, _, about = page["text"].removeprefix("== Abstract ==\n").rpartition("\n== About ==\n")
        if text and not fulltext.same_paper(page["title"], abstract, text):
            text, where = "", f"{where}: not this paper, or only a part of it"
        page = {**page, "full": bool(text), "full_from": where or "no open copy", "full_tried": True}
        if text:
            page["text"] = f"== Abstract ==\n{abstract}\n{text}\n== About ==\n{about}"
        self._store(pid, page)
        return page

    def _full(self, pid: str, page: dict) -> tuple[str, str]:
        """(the paper's text, where it came from); ("", "") if no copy is known."""
        return "", ""

    def readable(self, pid: str) -> bool:
        """Can this paper probably be read in full? (Known from the search, without a request.)"""
        page = self.peek(pid) or {}
        return self.full_text and bool(page.get("full") or not page.get("full_tried"))

    def peek(self, pid: str) -> dict | None:
        """What search() found, without fetching anything."""
        return self._recent.get(pid) or self._cached(pid)

    def _found(self, pid: str, page: dict) -> str:
        """Keep a search result - but not over a full text (or "there is none") fetched earlier."""
        had = self.peek(pid)
        if not had or not (had.get("full") or had.get("full_tried")):
            self._store(pid, page)
        return pid

    def _download(self, url: str, gap: float, limited=None) -> bytes:
        """A full text, at most one every `gap` seconds."""
        wait = self._last_full + gap - time.monotonic()
        if wait > 0:
            time.sleep(wait)
        req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT, "Accept-Encoding": "gzip"})
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as r:
                data = r.read(MAX_BYTES + 1)
            self.requests += 1
        except urllib.error.HTTPError as e:
            if e.code == 429 and limited:
                limited(e.headers)
            raise PaperError(f"HTTP {e.code}", e.code) from e
        except Exception as e:
            raise PaperError(type(e).__name__) from e           # not the address: it can hold the key
        finally:
            self._last_full = time.monotonic()
        if data[:2] == b"\x1f\x8b":
            data = gzip.decompress(data)
        if len(data) > MAX_BYTES:
            raise ValueError("too large")
        return data


def _text(abstract: str, byline: str) -> str:
    return f"== Abstract ==\n{abstract}\n== About ==\n{byline}"


def abstract_from_index(inv: dict | None) -> str:
    """OpenAlex keeps abstracts as {word: [positions]}; put the words back in order."""
    if not inv:
        return ""
    pos = sorted((i, w) for w, idx in inv.items() for i in idx)
    return " ".join(w for _, w in pos)


class OpenAlex(_Source):
    kind = "openalex"
    API = "https://api.openalex.org/works"
    FIELDS = "id,doi,display_name,publication_year,type,cited_by_count,abstract_inverted_index,primary_location,authorships"
    FULL_FIELDS = ",ids,has_content"                # where a full text can be had
    CONTENT = "https://content.openalex.org/works/{}.grobid-xml"
    EUROPE_PMC = "https://www.ebi.ac.uk/europepmc/webservices/rest/{}/fullTextXML"
    MAX_DOWNLOADS = 60                              # of OpenAlex's own copies a day: $0.60, the rest is for searching
    # published papers and reviews in journals and conferences (preprints come from arXiv, labelled)
    FILTER = "has_abstract:true,type:article|review,primary_location.source.type:journal|conference"
    MIN_CITED = 5                                   # papers others have cited go first; new ones still count

    def __init__(self, cache_dir=None, timeout: float = 30.0, api_key: str = "", full_text: bool = True):
        super().__init__(cache_dir, timeout, full_text)
        self.api_key = api_key or ""
        self._extra = self.FULL_FIELDS if full_text else ""
        self._downloads = ("", 0)                   # (UTC day, copies fetched)
        self._recent = {}
        self.remaining = None                       # searches' credits left today, as OpenAlex reports

    def on_limited(self, headers):
        reset = headers.get("X-RateLimit-Reset") if headers else None
        self.pause(float(reset) if reset and str(reset).isdigit() else 3600, "daily allowance used up")

    def search(self, query: str, limit: int = 2) -> list[str]:
        """OpenAlex work ids for a search: published papers with an abstract, the most relevant of
        those cited at least MIN_CITED times first."""
        params = {"search": query, "filter": self.FILTER, "per_page": min(10, max(5, 3 * limit)), "select": self.FIELDS + self._extra}
        if self.api_key:
            params["api_key"] = self.api_key
        try:
            r = self._open(self.API + "?" + urllib.parse.urlencode(params))
        except PaperError as e:
            if e.code != 400 or not self._extra:
                raise
            self._extra = ""                        # OpenAlex no longer knows these fields: search without them
            r = self._open(self.API + "?" + urllib.parse.urlencode({**params, "select": self.FIELDS}))
        with r:
            data = json.load(r)
            left = r.headers.get("X-RateLimit-Remaining")
        if left is not None and str(left).isdigit():
            self.remaining = int(left)
            if self.remaining <= 0:
                reset = r.headers.get("X-RateLimit-Reset")
                self.pause(float(reset) if reset and str(reset).isdigit() else 3600, "daily allowance used up")
        out = []
        works = data.get("results", [])                 # relevance order; the cited ones first
        works = ([w for w in works if (w.get("cited_by_count") or 0) >= self.MIN_CITED]
                 + [w for w in works if (w.get("cited_by_count") or 0) < self.MIN_CITED])
        for w in works:
            if len(out) >= limit:
                break
            page = self._page_from(w)
            if page:
                out.append(self._found(w["id"].rsplit("/", 1)[-1], page))
        return out

    def _may_download(self) -> bool:
        day, n = self._downloads
        return bool(self.api_key) and (day != time.strftime("%Y-%m-%d", time.gmtime()) or n < self.MAX_DOWNLOADS)

    def readable(self, pid: str) -> bool:
        page = self.peek(pid) or {}
        if not super().readable(pid):
            return False
        return bool(page.get("full") or page.get("pmcid") or (page.get("copy") and self._may_download()))

    def _full(self, pid: str, page: dict) -> tuple[str, str]:
        if page.get("pmcid"):
            try:
                text = fulltext.jats(self._download(self.EUROPE_PMC.format(page["pmcid"]), gap=1.0))
                if text:
                    return text, "Europe PMC"
            except (PaperError, ET.ParseError):     # in PubMed Central, but not free to reuse: try the other copy
                if not page.get("copy"):
                    raise
        if not page.get("copy"):
            return "", ""
        if not self._may_download():
            raise PaperError("no key for OpenAlex's copy" if not self.api_key else "enough copies for today")
        today = time.strftime("%Y-%m-%d", time.gmtime())
        self._downloads = (today, self._downloads[1] + 1 if self._downloads[0] == today else 1)
        url = self.CONTENT.format(pid) + "?" + urllib.parse.urlencode({"api_key": self.api_key})
        return fulltext.tei(self._download(url, gap=1.0, limited=self.on_limited)), "OpenAlex"

    def _page_from(self, w: dict) -> dict | None:
        abstract = abstract_from_index(w.get("abstract_inverted_index"))
        title = " ".join((w.get("display_name") or "").split())
        if len(abstract) < 200 or not title:        # no real abstract: nothing to learn from
            return None
        names = [a.get("author", {}).get("display_name", "") for a in (w.get("authorships") or [])][:4]
        authors = ", ".join(n for n in names if n) + (" et al." if len(w.get("authorships") or []) > 4 else "")
        venue = ((w.get("primary_location") or {}).get("source") or {}).get("display_name") or ""
        year = w.get("publication_year") or ""
        byline = (f"{authors} ({year}). {title}." + (f" {venue}." if venue else "")
                  + f" Type: {w.get('type', 'work')}. Cited by {w.get('cited_by_count', 0)}.")
        return {"title": f"{title} ({year})" if year else title, "kind": self.kind,
                "revid": str(year), "url": w.get("doi") or w["id"], "text": _text(abstract, byline),
                "pmcid": _pmcid((w.get("ids") or {}).get("pmcid")),
                "copy": bool((w.get("has_content") or {}).get("grobid_xml"))}


def _pmcid(value) -> str:
    """"https://www.ncbi.nlm.nih.gov/pmc/articles/1234567" (with or without the PMC) -> "PMC1234567"."""
    m = re.search(r"(\d+)/?$", str(value or ""))
    return f"PMC{m.group(1)}" if m else ""


class ArXiv(_Source):
    kind = "arxiv"
    API = "https://export.arxiv.org/api/query"
    min_gap = 3.0                                   # arXiv's API guidance: one request every 3 s
    HTML = "https://arxiv.org/html/{}"
    NS = {"a": "http://www.w3.org/2005/Atom"}

    def __init__(self, cache_dir=None, timeout: float = 30.0, full_text: bool = True):
        super().__init__(cache_dir, timeout, full_text)
        self._recent = {}

    def search(self, query: str, limit: int = 1) -> list[str]:
        """arXiv ids (with version) for a search: every word first, then any of them."""
        words = [w for w in re.findall(r"[A-Za-z0-9-]{3,}", query)][:6]
        if not words:
            return []
        out = self._search(" AND ".join(f"all:{w}" for w in words), limit)
        if not out and len(words) > 1:
            out = self._search(" OR ".join(f"all:{w}" for w in words), limit)
        return out

    def _search(self, q: str, limit: int) -> list[str]:
        url = self.API + "?" + urllib.parse.urlencode({"search_query": q, "max_results": max(1, min(limit, 10))})
        with self._open(url) as r:
            root = ET.fromstring(r.read())
        out = []
        for e in root.findall("a:entry", self.NS):
            page = self._page_from(e)
            if page:
                out.append(self._found(page["url"].rsplit("/abs/", 1)[-1], page))
        return out

    def _full(self, pid: str, page: dict) -> tuple[str, str]:
        return fulltext.arxiv(self._download(self.HTML.format(pid), gap=15.0, limited=self.on_limited)), "arXiv"

    def _page_from(self, e) -> dict | None:
        get = lambda tag: " ".join((e.findtext(f"a:{tag}", "", self.NS) or "").split())
        title, abstract, url = get("title"), get("summary"), get("id")
        if not title or len(abstract) < 200 or "/abs/" not in url:
            return None
        names = [" ".join((a.findtext("a:name", "", self.NS) or "").split()) for a in e.findall("a:author", self.NS)]
        authors = ", ".join(names[:4]) + (" et al." if len(names) > 4 else "")
        year = get("published")[:4]
        version = url.rsplit("v", 1)[-1] if re.search(r"v\d+$", url) else ""
        byline = f"{authors} ({year}). {title}. arXiv preprint - not peer-reviewed."
        return {"title": f"{title} ({year})" if year else title, "kind": self.kind,
                "revid": f"v{version}" if version else year, "url": url, "text": _text(abstract, byline)}
