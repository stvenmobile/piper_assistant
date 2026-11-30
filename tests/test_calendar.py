"""piper_calendar: parsing a Google-style iCal feed, the agenda text, reminders (no network).

Version 1.0.0 - created 2026-11-29, last modified 2026-11-29
History:
    1.0.0  2026-11-29  First version.
"""
from datetime import datetime, timedelta, timezone

import pytest

pytest.importorskip("icalendar")
pytest.importorskip("recurring_ical_events")

from piper_calendar import CalendarFeed, Reminders, parse_events
from piper_calendar.reminders import in_window, _parse_hours

TZ = timezone(timedelta(hours=-5))          # EST, fixed (the tests don't depend on the machine's zone)

ICS = """BEGIN:VCALENDAR
VERSION:2.0
PRODID:-//Google Inc//Google Calendar 70.9054//EN
X-WR-CALNAME:Steve Phillips
BEGIN:VEVENT
UID:dentist@test
DTSTART:20261130T200000Z
DTEND:20261130T210000Z
SUMMARY:Dentist
LOCATION:Main St
END:VEVENT
BEGIN:VEVENT
UID:standup@test
DTSTART;TZID=America/New_York:20261201T083000
DTEND;TZID=America/New_York:20261201T090000
RRULE:FREQ=DAILY;COUNT=5
EXDATE;TZID=America/New_York:20261203T083000
SUMMARY:Robot club call
END:VEVENT
BEGIN:VEVENT
UID:bday@test
DTSTART;VALUE=DATE:20261201
DTEND;VALUE=DATE:20261202
SUMMARY:Mom's birthday
END:VEVENT
BEGIN:VEVENT
UID:gone@test
DTSTART:20261130T230000Z
DTEND:20261130T233000Z
STATUS:CANCELLED
SUMMARY:Cancelled thing
END:VEVENT
END:VCALENDAR
"""


def at(y, mo, d, h=0, mi=0):
    return datetime(y, mo, d, h, mi, tzinfo=TZ)


def feed_at(now, fetch=lambda url: ICS.encode()):
    f = CalendarFeed(["https://example.invalid/basic.ics"], fetch=fetch, tz=TZ)
    f.refresh(now)
    return f


def test_parse_expands_recurrence_and_drops_cancelled():
    evs = parse_events(ICS, at(2026, 11, 29), at(2026, 12, 8), TZ)
    titles = [e.title for e in evs]
    assert "Cancelled thing" not in titles
    assert titles.count("Robot club call") == 4                  # 5 occurrences minus the EXDATE
    dentist = next(e for e in evs if e.title == "Dentist")
    assert dentist.start == at(2026, 11, 30, 15) and not dentist.all_day and dentist.location == "Main St"
    bday = next(e for e in evs if e.all_day)
    assert bday.start == at(2026, 12, 1) and bday.end == at(2026, 12, 2)
    assert evs[0].calendar == "Steve Phillips"


def test_agenda_text():
    f = feed_at(at(2026, 11, 30, 9))
    text = f.agenda_text(at(2026, 11, 30, 9), days=7)
    assert "Today (Monday November 30): 3 PM to 4 PM Dentist (at Main St)." in text
    assert "Tomorrow (Tuesday December 1): all day: Mom's birthday; 8:30 AM to 9 AM Robot club call." in text
    assert "Thursday" not in text                                 # the EXDATE day has nothing
    assert text.endswith("Nothing else is scheduled through December 6.")


def test_agenda_says_nothing_scheduled_and_drops_finished_events():
    f = feed_at(at(2026, 11, 30, 17))
    text = f.agenda_text(at(2026, 11, 30, 17), days=2)
    assert text.startswith("Today (Monday November 30): nothing scheduled.")


def test_soon_reminder_once():
    f = feed_at(at(2026, 11, 30, 14))
    r = Reminders(f, lead_minutes=15, quiet_hours="22:00-07:00")
    assert r.due(at(2026, 11, 30, 14, 40)) == []
    assert r.due(at(2026, 11, 30, 14, 46)) == ["Reminder: Dentist at Main St at 3 PM, in 14 minutes."]
    assert r.due(at(2026, 11, 30, 14, 50)) == []                 # said once
    assert r.due(at(2026, 11, 30, 15, 5)) == []                  # started: too late


def test_evening_before_and_all_day():
    f = feed_at(at(2026, 11, 30, 20))
    r = Reminders(f, evening_hour=20, morning_cutoff_hour=10, all_day_hour=7, quiet_hours="22:00-07:00")
    assert r.due(at(2026, 11, 30, 20, 30)) == ["Don't forget, tomorrow morning: Robot club call at 8:30 AM."]
    assert r.due(at(2026, 12, 1, 3)) == []                       # quiet hours
    assert r.due(at(2026, 12, 1, 7, 5)) == ["Today: Mom's birthday."]
    assert r.due(at(2026, 12, 1, 8, 20)) == ["Reminder: Robot club call at 8:30 AM, in 10 minutes."]


def test_quiet_hours_window():
    w = _parse_hours("22:00-07:00")
    assert in_window(datetime(2026, 1, 1, 23).time(), w) and in_window(datetime(2026, 1, 1, 6, 59).time(), w)
    assert not in_window(datetime(2026, 1, 1, 7).time(), w)
    assert not in_window(datetime(2026, 1, 1, 12).time(), _parse_hours(""))


def test_failed_fetch_keeps_last_copy_and_never_prints_the_url(capsys):
    state = {"fail": False}

    def fetch(url):
        if state["fail"]:
            raise OSError("network down")
        return ICS.encode()
    f = feed_at(at(2026, 11, 30, 9), fetch)
    state["fail"] = True
    f.refresh(at(2026, 11, 30, 9))
    assert f.ok and any(e.title == "Dentist" for e in f.between(at(2026, 11, 30), at(2026, 12, 1)))
    assert "example.invalid" not in capsys.readouterr().out


def test_no_urls_is_off():
    f = CalendarFeed.from_config({"enabled": True, "urls": ""})
    assert not f.enabled and f.agenda_text() == ""
