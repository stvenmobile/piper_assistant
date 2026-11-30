"""
Piper's calendar: reads Google Calendar through each calendar's secret iCal address (read-only),
reminds the owner of upcoming events when Piper sees them, and gives the conversation model an
agenda so "what's on my calendar?" is answered from the real calendar.

    feed.py        fetch + parse the iCal feeds (recurring events expanded), refreshed in the background
    reminders.py   which reminders are due now (once each), quiet hours

The addresses are secrets (anyone with one can read that calendar): they live in .env as
PIPER_CALENDAR_URLS (space or comma separated), never in config.yaml or git.

Version 1.0.0 - created 2026-11-29, last modified 2026-11-29
History:
    1.0.0  2026-11-29  First version.
"""
from piper_calendar.feed import CalendarFeed, Event, parse_events
from piper_calendar.reminders import Reminders

__all__ = ["CalendarFeed", "Event", "parse_events", "Reminders"]
