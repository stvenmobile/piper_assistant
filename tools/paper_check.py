"""
Can Piper read whole papers from this machine? Searches OpenAlex and arXiv once each and fetches what it finds.

    python3 tools/paper_check.py                                  a question about birds
    python3 tools/paper_check.py "neural correlates anesthesia"   your own search

Takes about a minute (arXiv asks for 15 s between papers). Stores nothing in Piper's memory or cache; uses at most
$0.04 of OpenAlex's free $1 a day. It says whether a key is set, never the key itself.

Version 1.0.0 - created 2026-12-20, last modified 2026-12-20
History:
    1.0.0  2026-12-20  First version.
"""
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from piper_brain.config import CONFIG                                  # noqa: E402
from piper_research.papers import ArXiv, OpenAlex                      # noqa: E402


def check(src, query: str, limit: int) -> int:
    """Prints what one source gives; returns how many papers came whole."""
    print(f"\n{src.kind}")
    try:
        found = src.search(query, limit=limit)
    except Exception as e:
        print(f"  the search failed: {e}")
        return 0
    whole = 0
    for pid in found:
        page = src.page(pid)
        whole += bool(page.get("full"))
        sections = re.findall(r"^== (.+) ==$", page["text"], re.M)
        what = f"WHOLE, {len(page['text']):,} characters from {page['full_from']}" if page.get("full") else f"abstract only ({page.get('full_from')})"
        print(f"  {page['title'][:90]}\n      {what}" + (f"\n      {', '.join(sections)[:150]}" if page.get("full") else ""))
    if not found:
        print("  nothing found")
    return whole


def main():
    query = " ".join(sys.argv[1:]) or "cryptochrome magnetoreception migratory birds"
    key = CONFIG["research"].get("openalex_api_key", "")
    print(f"Search: {query}\nOpenAlex key: {'set' if key else 'NOT set (OPENALEX_API_KEY in .env) - its own copies are out of reach'}")
    whole = check(OpenAlex(api_key=key), query, 4) + check(ArXiv(), query, 3)
    print(f"\n{'OK: ' + str(whole) + ' whole papers.' if whole else 'No whole papers: something is wrong, or try another search.'}")


if __name__ == "__main__":
    main()
