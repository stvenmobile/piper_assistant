"""
Calendar reminders: what Piper should say now, each reminder once.

  - soon         a timed event starting within `lead_minutes` ("Dentist at 3 PM, in 15 minutes")
  - tonight      the evening before an early event (starts before `morning_cutoff_hour`), from
                 `evening_hour` on - the "soon" reminder for it would fall in quiet hours
  - today        an all-day event, once, from `all_day_hour` on

Nothing is due in quiet hours. Piper only asks for reminders when the owner is in view (main.py),
so one that comes due while they're away is said when they come back - if the event hasn't
started yet. Reminders already given are remembered in memory only: a restart may repeat one.

Version 1.0.0 - created 2026-11-29, last modified 2026-11-29
History:
    1.0.0  2026-11-29  First version.
"""
from __future__ import annotations

import math
from datetime import datetime, time as dtime, timedelta

from piper_calendar.feed import CalendarFeed, clock


def _parse_hours(text: str) -> tuple[dtime, dtime] | None:
    """'22:00-07:00' -> (22:00, 07:00); '' -> None."""
    if not text:
        return None
    a, b = (t.strip() for t in text.split("-"))
    return dtime.fromisoformat(a), dtime.fromisoformat(b)


def in_window(t: dtime, window: tuple[dtime, dtime] | None) -> bool:
    if window is None:
        return False
    a, b = window
    return a <= t < b if a < b else (t >= a or t < b)       # a window may run past midnight


class Reminders:
    def __init__(self, feed: CalendarFeed, lead_minutes: float = 15, evening_hour: int = 20,
                 morning_cutoff_hour: int = 10, all_day_hour: int = 7, quiet_hours: str = "22:00-07:00"):
        self.feed = feed
        self.lead = timedelta(minutes=lead_minutes)
        self.evening_hour = evening_hour
        self.morning_cutoff_hour = morning_cutoff_hour
        self.all_day_hour = all_day_hour
        self.quiet = _parse_hours(quiet_hours)
        self.given: dict[str, datetime] = {}           # reminder key -> when it was given

    @classmethod
    def from_config(cls, feed: CalendarFeed, cfg: dict) -> "Reminders":
        return cls(feed, lead_minutes=float(cfg.get("lead_minutes", 15)),
                   evening_hour=int(cfg.get("evening_hour", 20)),
                   morning_cutoff_hour=int(cfg.get("morning_cutoff_hour", 10)),
                   all_day_hour=int(cfg.get("all_day_hour", 7)),
                   quiet_hours=str(cfg.get("quiet_hours", "") or ""))

    def due(self, now: datetime) -> list[str]:
        """What to say now (and remember it was said). [] in quiet hours."""
        if in_window(now.time(), self.quiet):
            return []
        for k in [k for k, t in self.given.items() if now - t > timedelta(days=3)]:
            del self.given[k]
        out = []
        tomorrow = now.date() + timedelta(days=1)
        for ev in self.feed.between(now, now + timedelta(days=2)):
            if ev.all_day:
                if ev.start.date() <= now.date() < ev.end.date() and now.hour >= self.all_day_hour:
                    if self._once(f"today|{now.date()}|{ev.key}", now):
                        out.append(f"Today: {ev.title}.")
                continue
            if ev.start - self.lead <= now < ev.start:
                if self._once(f"soon|{ev.key}", now):
                    mins = max(1, math.ceil((ev.start - now).total_seconds() / 60))
                    where = f" at {ev.location}" if ev.location else ""
                    out.append(f"Reminder: {ev.title}{where} at {clock(ev.start)}, in {mins} minute{'s' if mins != 1 else ''}.")
            elif (ev.start.date() == tomorrow and ev.start.hour < self.morning_cutoff_hour
                  and now.hour >= self.evening_hour):
                if self._once(f"tonight|{ev.key}", now):
                    out.append(f"Don't forget, tomorrow morning: {ev.title} at {clock(ev.start)}.")
        return out

    def _once(self, key: str, now: datetime) -> bool:
        if key in self.given:
            return False
        self.given[key] = now
        return True
