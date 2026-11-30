"""
Calendar feeds: Google Calendar's "secret address in iCal format" (one per calendar), fetched every
few minutes in the background. Recurring events are expanded (recurring_ical_events), times are
converted to the Jetson's local time zone, cancelled instances are dropped.

Never raises once constructed: a failed fetch keeps the last good copy of that calendar, and
`ok` says whether every calendar has been read at least once. The URLs are never printed.

    python3 src/piper_calendar/feed.py      print the agenda for the next 7 days (reads .env)

Version 1.0.0 - created 2026-11-29, last modified 2026-11-29
History:
    1.0.0  2026-11-29  First version.
"""
from __future__ import annotations

import re
import sys
import threading
import time
import urllib.request
from dataclasses import dataclass
from datetime import date, datetime, time as dtime, timedelta
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


@dataclass(frozen=True)
class Event:
    title: str
    start: datetime            # local, aware; an all-day event starts at local midnight
    end: datetime              # exclusive (an all-day event on the 3rd ends at midnight on the 4th)
    all_day: bool
    location: str = ""
    calendar: str = ""
    uid: str = ""

    @property
    def key(self) -> str:
        """One instance of an event (a recurring event has one per occurrence)."""
        return f"{self.uid or self.title}|{self.start.isoformat()}"


def local_tz():
    return datetime.now().astimezone().tzinfo


def _to_local(value, tz) -> tuple[datetime, bool]:
    """An iCal DTSTART/DTEND value -> (local aware datetime, is a whole day)."""
    if isinstance(value, datetime):
        if value.tzinfo is None:                        # "floating" time: the local zone
            value = value.replace(tzinfo=tz)
        return value.astimezone(tz), False
    if isinstance(value, date):
        return datetime.combine(value, dtime(0), tz), True
    raise ValueError(f"unexpected date value {value!r}")


def parse_events(ics, start: datetime, end: datetime, tz=None, calendar: str = "") -> list[Event]:
    """Every event instance in `ics` (text or bytes) that overlaps [start, end), sorted by start."""
    import icalendar
    import recurring_ical_events
    tz = tz or local_tz()
    cal = icalendar.Calendar.from_ical(ics)
    name = calendar or str(cal.get("X-WR-CALNAME", "") or "")
    out = []
    for comp in recurring_ical_events.of(cal).between(start, end):
        if str(comp.get("STATUS", "")).upper() == "CANCELLED":
            continue
        s, all_day = _to_local(comp.get("DTSTART").dt, tz)
        if comp.get("DTEND") is not None:
            e, _ = _to_local(comp.get("DTEND").dt, tz)
        elif comp.get("DURATION") is not None:
            e = s + comp.get("DURATION").dt
        else:
            e = s + (timedelta(days=1) if all_day else timedelta(0))
        title = " ".join(str(comp.get("SUMMARY", "") or "").split()) or "(no title)"
        out.append(Event(title, s, e, all_day, " ".join(str(comp.get("LOCATION", "") or "").split()),
                         name, str(comp.get("UID", "") or "")))
    out.sort(key=lambda ev: (ev.start, not ev.all_day, ev.title))
    return out


def split_urls(text: str) -> list[str]:
    return [u for u in re.split(r"[\s,]+", text or "") if u.startswith("http")]


def clock(t: datetime) -> str:
    """3 PM, 3:30 PM."""
    return t.strftime("%I %p" if t.minute == 0 else "%I:%M %p").lstrip("0")


def _fetch(url: str, timeout: float = 15.0) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": "PiperAssistant/1.0"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read()


class CalendarFeed:
    def __init__(self, urls: list[str] | None = None, refresh_s: float = 300, horizon_days: int = 14,
                 fetch=_fetch, tz=None):
        self.urls = list(urls or [])
        self.refresh_s = refresh_s
        self.horizon_days = horizon_days
        self._fetch = fetch
        self.tz = tz or local_tz()
        self._ics: dict[int, bytes] = {}                # calendar number -> last good copy
        self._failed: set[int] = set()                  # calendars whose last fetch failed (said once)
        self._events: list[Event] = []
        self.lock = threading.Lock()
        self.updated: float | None = None

    @classmethod
    def from_config(cls, cfg: dict) -> "CalendarFeed":
        return cls(split_urls(cfg.get("urls", "")) if cfg.get("enabled", True) else [],
                   refresh_s=60 * float(cfg.get("refresh_minutes", 5)),
                   horizon_days=int(cfg.get("horizon_days", 14)))

    @property
    def enabled(self) -> bool:
        return bool(self.urls)

    @property
    def ok(self) -> bool:
        return self.enabled and len(self._ics) == len(self.urls)

    def start(self):
        if self.enabled:
            threading.Thread(target=self._run, daemon=True).start()
        return self

    def _run(self):
        while True:
            self.refresh()
            time.sleep(self.refresh_s)

    def refresh(self, now: datetime | None = None):
        for i, url in enumerate(self.urls):
            try:
                self._ics[i] = self._fetch(url)
                if i in self._failed:
                    print(f"[Calendar] Calendar {i + 1} readable again")
                    self._failed.discard(i)
            except Exception as e:                      # keep the last good copy; never print the URL
                if i not in self._failed:
                    print(f"[Calendar] Can't read calendar {i + 1}: {type(e).__name__}"
                          + (" (keeping the last copy)" if i in self._ics else ""))
                    self._failed.add(i)
        now = now or datetime.now(self.tz)
        start = datetime.combine(now.date() - timedelta(days=1), dtime(0), self.tz)
        end = start + timedelta(days=self.horizon_days + 1)
        events = []
        for i, ics in sorted(self._ics.items()):
            try:
                events += parse_events(ics, start, end, self.tz)
            except Exception as e:
                print(f"[Calendar] Can't parse calendar {i + 1}: {e}")
        events.sort(key=lambda ev: (ev.start, not ev.all_day, ev.title))
        first = self.updated is None
        with self.lock:
            self._events = events
            self.updated = time.time()
        if first:
            print(f"[Calendar] {len(self.urls)} calendar(s), {len(events)} events in the next {self.horizon_days} days")

    def between(self, start: datetime, end: datetime) -> list[Event]:
        with self.lock:
            return [ev for ev in self._events if ev.start < end and ev.end > start]

    def on_day(self, day: date) -> list[Event]:
        s = datetime.combine(day, dtime(0), self.tz)
        return self.between(s, s + timedelta(days=1))

    def agenda_text(self, now: datetime | None = None, days: int = 7, max_events: int = 15) -> str:
        """The next `days` days for the conversation model: today and tomorrow always, later days
        only if they have something. Times are local."""
        if not self.enabled:
            return ""
        if not self.ok and not self._events:
            return "The calendar can't be read right now."
        now = now or datetime.now(self.tz)
        lines, n = [], 0
        for d in range(days):
            day = now.date() + timedelta(days=d)
            evs = [ev for ev in self.on_day(day) if ev.all_day or ev.end > now]
            label = {0: "Today", 1: "Tomorrow"}.get(d, day.strftime("%A")) + day.strftime(" (%A %B %d)").replace(" 0", " ")
            if not evs:
                if d < 2:
                    lines.append(f"{label}: nothing scheduled.")
                continue
            parts = []
            for ev in evs:
                if n >= max_events:
                    break
                n += 1
                if ev.all_day:
                    parts.append(f"all day: {ev.title}")
                else:
                    when = clock(ev.start) if ev.end <= ev.start else f"{clock(ev.start)} to {clock(ev.end)}"
                    parts.append(f"{when} {ev.title}" + (f" (at {ev.location})" if ev.location else ""))
            lines.append(f"{label}: " + "; ".join(parts) + ".")
            if n >= max_events:
                lines.append("(more events after this are not listed)")
                break
        last = (now.date() + timedelta(days=days - 1)).strftime("%B %d").replace(" 0", " ")
        lines.append(f"Nothing else is scheduled through {last}.")
        return "\n".join(lines)


if __name__ == "__main__":
    from piper_brain.config import CONFIG
    feed = CalendarFeed.from_config(CONFIG["calendar"])
    if not feed.enabled:
        print("No calendar: put the secret iCal address(es) in .env as PIPER_CALENDAR_URLS")
        sys.exit(1)
    feed.refresh()
    print(feed.agenda_text())
