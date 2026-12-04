# ==========================================================================
# Master Thesis - VisitLisboa Semantic Search Tools
#   - André Filipe Gomes Silvestre, 20240502
#
#   Semantic search tools for VisitLisboa data using ChromaDB vector store.
#   Features:
#     - Semantic search over events using embeddings
#     - Semantic search over places/attractions using embeddings
#     - Category filtering with semantic understanding
#     - DATE FILTERING for events (critical feature)
#     - Fallback to JSON when vector store unavailable
#
#   Data Sources:
#     - lisbon_events collection: Cultural events, exhibitions, festivals
#     - lisbon_places collection: Museums, monuments, restaurants
#
#   Usage:
#     > python tools/visitlisboa_api.py
#       Run the manual VisitLisboa semantic-search tool suite against the local vector store and JSON fallbacks.
#
#   Note: Requires vector store to be built first with vector_store.py
# ==========================================================================

# Required libraries:
# pip install langchain-core langchain-chroma langchain-huggingface

import json
import logging
import math
import os
import re
import threading
import time
import unicodedata
import warnings
from functools import lru_cache
from datetime import datetime, timedelta
from difflib import SequenceMatcher
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import quote_plus

from langchain_core.tools import tool

# Suppress chromadb telemetry warnings
os.environ["OTEL_SDK_DISABLED"] = "true"
os.environ["ANONYMIZED_TELEMETRY"] = "false"

warnings.filterwarnings("ignore", category=DeprecationWarning)
warnings.filterwarnings("ignore", category=ImportWarning)

try:
    from config import Config
except ModuleNotFoundError:
    import sys
    sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
    from config import Config

try:
    from tools.place_coordinates import lookup_place_coordinates
    from tools.utils import lisbon_now, without_estate_names, without_weekday_feira
except ImportError:  # Standalone execution: python tools/visitlisboa_api.py
    from place_coordinates import lookup_place_coordinates
    from utils import lisbon_now, without_estate_names, without_weekday_feira

logger = logging.getLogger(__name__)

# Collection names (must match vector_store.py)
COLLECTION_PDF = "lisbon_pdf"
COLLECTION_PLACES = "lisbon_places"
COLLECTION_EVENTS = "lisbon_events"
MAX_USER_FACING_RESULTS = 5
# Coordinates come from stored values or in-memory tables (no network), so
# every candidate of a proximity query can be ranked.
MAX_PROXIMITY_RANK_CANDIDATES = 3000
_LISBON_POSTAL_PREFIX_COORDS: Dict[str, Tuple[float, float]] = {
    "1000": (38.7360, -9.1380),
    "1050": (38.7350, -9.1500),
    "1070": (38.7330, -9.1600),
    "1100": (38.7130, -9.1350),
    "1150": (38.7200, -9.1400),
    "1170": (38.7230, -9.1300),
    "1200": (38.7100, -9.1470),
    "1250": (38.7200, -9.1500),
    "1269": (38.7180, -9.1450),
    "1300": (38.7040, -9.1790),
    "1350": (38.7110, -9.1660),
    "1400": (38.7000, -9.2070),
    "1500": (38.7480, -9.1900),
    "1600": (38.7580, -9.1650),
    "1700": (38.7480, -9.1380),
    "1750": (38.7650, -9.1550),
    "1800": (38.7680, -9.1120),
    "1900": (38.7350, -9.1260),
    "1950": (38.7350, -9.1070),
    "1990": (38.7680, -9.0960),
}


# ==========================================================================
# Date Parsing Utilities
# ==========================================================================

_EVENT_MONTH_NUMBERS = {
    'january': 1, 'janeiro': 1, 'jan': 1,
    'february': 2, 'fevereiro': 2, 'feb': 2, 'fev': 2,
    'march': 3, 'março': 3, 'marco': 3, 'mar': 3,
    'april': 4, 'abril': 4, 'apr': 4, 'abr': 4,
    'may': 5, 'maio': 5, 'mai': 5,
    'june': 6, 'junho': 6, 'jun': 6,
    'july': 7, 'julho': 7, 'jul': 7,
    'august': 8, 'agosto': 8, 'aug': 8, 'ago': 8,
    'september': 9, 'setembro': 9, 'sep': 9, 'set': 9,
    'october': 10, 'outubro': 10, 'oct': 10, 'out': 10,
    'november': 11, 'novembro': 11, 'nov': 11,
    'december': 12, 'dezembro': 12, 'dec': 12, 'dez': 12,
}
_EVENT_NAMED_DATE_PATTERN = re.compile(
    r"\b(?P<day>\d{1,2})\s+(?:de\s+)?(?P<month>"
    + "|".join(_EVENT_MONTH_NUMBERS)
    + r")\b(?:\s+(?:de\s+)?(?P<year>(?:19|20)\d{2})\b)?",
    re.IGNORECASE,
)


def _parse_explicit_event_date(value: str) -> Optional[datetime]:
    """Parse one calendar date, retaining an explicitly provided year.

    Args:
        value: ISO, day/month/year, or Portuguese/English day-month text.

    Returns:
        Calendar midnight, or None for an unsupported or invalid date.
    """
    for pattern in ('%Y-%m-%d', '%d/%m/%Y'):
        try:
            return datetime.strptime(value.strip(), pattern)
        except ValueError:
            pass
    match = _EVENT_NAMED_DATE_PATTERN.fullmatch(value.strip())
    if not match:
        return None
    today = lisbon_now()
    try:
        parsed = datetime(
            int(match.group('year') or today.year),
            _EVENT_MONTH_NUMBERS[match.group('month').lower()],
            int(match.group('day')),
        )
        if not match.group('year') and parsed.date() < today.date():
            parsed = parsed.replace(year=parsed.year + 1)
        return parsed
    except ValueError:
        return None


def parse_date_range(date_query: Optional[str]) -> Tuple[Optional[datetime], Optional[datetime]]:
    """
    Parses natural language date queries into date range.

    Args:
        date_query: Natural language like 'today', 'tomorrow', 'next week',
                   'this weekend', 'January', '2025-01-15', etc.

    Returns:
        Tuple of (start_date, end_date) or (None, None) if no date filter.
    """
    if not date_query:
        return None, None

    explicit_date = _parse_explicit_event_date(date_query)
    if explicit_date:
        return explicit_date, explicit_date + timedelta(days=1)
    if _EVENT_NAMED_DATE_PATTERN.fullmatch(date_query.strip()):
        return None, None

    date_query = re.sub(r"[_-]+", " ", date_query.lower().strip())
    date_query_key = unicodedata.normalize("NFKD", date_query)
    date_query_key = date_query_key.encode("ascii", "ignore").decode("ascii")
    today = lisbon_now().replace(hour=0, minute=0, second=0, microsecond=0)

    weekday_aliases = {
        "monday": (0, {"monday", "segunda", "segunda feira"}),
        "tuesday": (1, {"tuesday", "terca", "terca feira"}),
        "wednesday": (2, {"wednesday", "quarta", "quarta feira"}),
        "thursday": (3, {"thursday", "quinta", "quinta feira"}),
        "friday": (4, {"friday", "sexta", "sexta feira"}),
        "saturday": (5, {"saturday", "sabado"}),
        "sunday": (6, {"sunday", "domingo"}),
    }
    for _weekday, (weekday_index, aliases) in weekday_aliases.items():
        if date_query_key in aliases:
            days_until = (weekday_index - today.weekday()) % 7
            start = today + timedelta(days=days_until)
            return start, start + timedelta(days=1)

    # Handle specific keywords
    if date_query in ['today', 'hoje', 'hj']:
        return today, today + timedelta(days=1)

    elif date_query in ['tomorrow', 'amanhã', 'amanha']:
        tomorrow = today + timedelta(days=1)
        return tomorrow, tomorrow + timedelta(days=1)

    elif date_query in ['this week', 'esta semana', 'week', 'semana']:
        # Start from today, end at next Sunday
        days_until_sunday = 6 - today.weekday()
        if days_until_sunday < 0:
            days_until_sunday = 0
        end = today + timedelta(days=days_until_sunday + 1)
        return today, end

    elif date_query in ['next week', 'próxima semana', 'proxima semana']:
        # Next Monday to next Sunday
        days_until_monday = (7 - today.weekday()) % 7
        if days_until_monday == 0:
            days_until_monday = 7
        start = today + timedelta(days=days_until_monday)
        end = start + timedelta(days=7)
        return start, end

    elif date_query in ['this weekend', 'este fim de semana', 'fim de semana', 'weekend']:
        # Saturday and Sunday of this week
        days_until_saturday = (5 - today.weekday()) % 7
        if days_until_saturday == 0 and today.weekday() == 5:
            # It's Saturday
            start = today
        elif today.weekday() == 6:
            # It's Sunday
            start = today
        else:
            start = today + timedelta(days=days_until_saturday)
        end = start + timedelta(days=1 if today.weekday() == 6 else 2)
        return start, end

    elif date_query in ['this month', 'este mês', 'este mes']:
        start = today.replace(day=1)
        # Last day of month
        if today.month == 12:
            end = today.replace(year=today.year + 1, month=1, day=1)
        else:
            end = today.replace(month=today.month + 1, day=1)
        return start, end

    elif date_query in ['next month', 'próximo mês', 'proximo mes']:
        if today.month == 12:
            start = today.replace(year=today.year + 1, month=1, day=1)
            end = today.replace(year=today.year + 1, month=2, day=1)
        else:
            start = today.replace(month=today.month + 1, day=1)
            if today.month + 1 == 12:
                end = today.replace(year=today.year + 1, month=1, day=1)
            else:
                end = today.replace(month=today.month + 2, day=1)
        return start, end

    elif date_query in ['this year', 'este ano', 'year', 'ano']:
        start = today.replace(month=1, day=1)
        end = today.replace(year=today.year + 1, month=1, day=1)
        return start, end

    elif date_query in ['next year', 'próximo ano', 'proximo ano']:
        start = today.replace(year=today.year + 1, month=1, day=1)
        end = today.replace(year=today.year + 2, month=1, day=1)
        return start, end

    # Handle month names
    for month_name, month_num in _EVENT_MONTH_NUMBERS.items():
        if re.search(rf"\b{re.escape(month_name)}\b", date_query):
            year = today.year
            # If month already passed, assume next year
            if month_num < today.month:
                year += 1
            start = datetime(year, month_num, 1)
            if month_num == 12:
                end = datetime(year + 1, 1, 1)
            else:
                end = datetime(year, month_num + 1, 1)
            return start, end

    # Try to parse ISO date (YYYY-MM-DD; the hyphens were turned into spaces above)
    try:
        date = datetime.strptime(date_query, '%Y %m %d')
        return date, date + timedelta(days=1)
    except ValueError:
        pass

    # Try DD/MM/YYYY
    try:
        date = datetime.strptime(date_query, '%d/%m/%Y')
        return date, date + timedelta(days=1)
    except ValueError:
        pass

    if re.fullmatch(r'(?:19|20)\d{2}', date_query):
        year = int(date_query)
        return datetime(year, 1, 1), datetime(year + 1, 1, 1)

    # Default: next 30 days (reasonable default for "upcoming" events)
    if any(word in date_query for word in ['upcoming', 'próximos', 'proximos', 'soon', 'breve']):
        return today, today + timedelta(days=30)

    return None, None


def get_event_dates(event: Dict) -> List[datetime]:
    """
    Extracts all dates from an event.

    Args:
        event: Event dictionary with 'dates' field.

    Returns:
        List of datetime objects for this event.
    """
    dates = []
    for date_entry in event.get('dates') or []:
        start, end = _event_date_entry_window(date_entry)
        if start and end:
            dates.append(start)
            if end - start > timedelta(days=1):
                dates.append(end - timedelta(days=1))
    return dates


_EVENT_WEEKDAY_ALIASES = (
    ('monday', 'segunda', 'mon'),
    ('tuesday', 'terca', 'tue'),
    ('wednesday', 'quarta', 'wed'),
    ('thursday', 'quinta', 'thu'),
    ('friday', 'sexta', 'fri'),
    ('saturday', 'sabado', 'sat'),
    ('sunday', 'domingo', 'sun'),
)
_EVENT_WEEKDAY_INDEX = {
    alias: weekday for weekday, aliases in enumerate(_EVENT_WEEKDAY_ALIASES) for alias in aliases
}
_EVENT_WEEKDAY_NAME = '|'.join(_EVENT_WEEKDAY_INDEX)
_EVENT_WEEKDAY_RANGE = re.compile(
    rf"\b({_EVENT_WEEKDAY_NAME})(?:\s+feira)?\s*(?:to|a|ate|[-–])\s*({_EVENT_WEEKDAY_NAME})\b"
)
_EVENT_MONTHLY_ORDINALS = {
    'first': 1, 'primeiro': 1, 'primeira': 1,
    'second': 2, 'segundo': 2, 'segunda': 2,
    'third': 3, 'terceiro': 3, 'terceira': 3,
    'fourth': 4, 'quarto': 4, 'quarta': 4,
    'fifth': 5, 'quinto': 5, 'quinta': 5,
    'last': -1, 'ultimo': -1, 'ultima': -1,
}
_EVENT_MONTHLY_ORDINAL_PATTERN = re.compile(
    r'\b(' + '|'.join(_EVENT_MONTHLY_ORDINALS) + r')\s+('
    + _EVENT_WEEKDAY_NAME
    + r')(?:\s+feira)?\s+(?:of\s+(?:(?:the|each|every)\s+)?month|'
    r'de\s+(?:(?:cada|todo\s+o)\s+)?mes)\b'
)


def _normalize_event_schedule_note(note: Any) -> str:
    """Normalize source weekday spelling without changing schedule meaning."""
    text = unicodedata.normalize('NFKD', str(note).replace('–', '-')).encode('ascii', 'ignore').decode().lower()
    text = text.replace('-feira', ' feira')
    text = re.sub(r'\b(monday|tuesday|wednesday|thursday|friday|saturday|sunday|sabado|domingo)s\b', r'\1', text)
    return re.sub(r'\b(segund|terc|quart|quint|sext)as\s+feiras\b', r'\1a feira', text)


def _event_monthly_weekday_rules(event: Dict[str, Any]) -> Optional[list[tuple[int, int]]]:
    """Read explicit ordinal weekdays of a month from the source schedule.

    Returns:
        Weekday/ordinal pairs, an empty list for an unsupported monthly rule,
        or None when no monthly ordinal restriction was given.
    """
    notes = event.get('schedule_notes') or []
    if isinstance(notes, str):
        notes = [notes]
    rules: list[tuple[int, int]] = []
    for note in notes:
        normalized = _normalize_event_schedule_note(note)
        matches = list(_EVENT_MONTHLY_ORDINAL_PATTERN.finditer(normalized))
        if matches:
            rules.extend((_EVENT_WEEKDAY_INDEX[m.group(2)], _EVENT_MONTHLY_ORDINALS[m.group(1)]) for m in matches)
        elif re.search(r'\b(?:month|monthly|mes|mensal)\b', normalized) and re.search(
            rf'\b(?:{_EVENT_WEEKDAY_NAME})\b', normalized,
        ):
            return []
    return rules or None


def _event_schedule_weekdays(event: Dict[str, Any]) -> Optional[set[int]]:
    """Read explicit weekly schedules without inferring dates from prose.

    Args:
        event: Event with scraped schedule notes.

    Returns:
        Operating weekdays, or None when no explicit weekly rule is available.
    """
    days: set[int] = set()
    closed_days: set[int] = set()
    weekly_rule_found = False
    notes = event.get('schedule_notes') or []
    if isinstance(notes, str):
        notes = [notes]
    for note in notes:
        normalized = _normalize_event_schedule_note(note)
        closed = re.search(rf"\b(?:closed|encerrad[oa]|fechad[oa])\s+(?:on\s+|a\s+)?({_EVENT_WEEKDAY_NAME})\b", normalized)
        if closed:
            closed_days.add(_EVENT_WEEKDAY_INDEX[closed.group(1)])
            normalized = normalized[:closed.start()]
        if re.search(r'\b(?:every day|daily|diariamente|todos os dias)\b', normalized):
            days.update(range(7))
            weekly_rule_found = True
            continue
        ranges = list(_EVENT_WEEKDAY_RANGE.finditer(normalized))
        repeating = bool(re.search(r'\b(?:every|weekly|todas as|todos os|semanalmente)\b', normalized))
        named_days = {
            _EVENT_WEEKDAY_INDEX[match.group(0)]
            for match in re.finditer(rf"\b(?:{_EVENT_WEEKDAY_NAME})\b", normalized)
        }
        if not ranges and (not repeating or not named_days):
            continue
        weekly_rule_found = True
        for match in ranges:
            first = _EVENT_WEEKDAY_INDEX[match.group(1)]
            last = _EVENT_WEEKDAY_INDEX[match.group(2)]
            days.update((first + step) % 7 for step in range((last - first) % 7 + 1))
        days.update(named_days)
    if weekly_rule_found:
        return days - closed_days
    if closed_days:
        return set(range(7)) - closed_days
    return None


def _event_overlaps_date_window(
    event: Dict[str, Any],
    start_date: Optional[datetime],
    end_date: Optional[datetime],
) -> bool:
    """Check real occurrence windows, including known weekly restrictions.

    Args:
        event: Event with single dates or inclusive date ranges.
        start_date: Inclusive query boundary.
        end_date: Exclusive query boundary.

    Returns:
        Whether at least one supported occurrence overlaps the query window.
    """
    weekdays = _event_schedule_weekdays(event)
    monthly_rules = _event_monthly_weekday_rules(event)
    for entry in event.get('dates') or []:
        if not isinstance(entry, dict):
            continue
        entry_start, entry_end = _event_date_entry_window(entry)
        if not entry_start or not entry_end:
            continue
        first = max(entry_start, start_date or datetime.min)
        last = min(entry_end, end_date or datetime.max)
        if first >= last:
            continue
        if monthly_rules is not None:
            for step in range((last - first).days):
                candidate = first + timedelta(days=step)
                if weekdays is not None and candidate.weekday() not in weekdays:
                    continue
                if any(
                    candidate.weekday() == weekday and (
                        (candidate.day - 1) // 7 + 1 == ordinal
                        or ordinal == -1 and (candidate + timedelta(days=7)).month != candidate.month
                    ) for weekday, ordinal in monthly_rules
                ):
                    return True
            continue
        if weekdays is None:
            return True
        if any((first + timedelta(days=step)).weekday() in weekdays for step in range(min(7, (last - first).days))):
            return True
    return False


def _event_is_single_day(event: Dict[str, Any]) -> bool:
    """Require a complete one-day programme and no known weekly recurrence.

    Args:
        event: Original event record, before any display date selection.

    Returns:
        Whether every valid programme date confirms the same single day.
    """
    entries = event.get('dates') or []
    if not entries or _event_schedule_weekdays(event) is not None or _event_monthly_weekday_rules(event) is not None:
        return False
    unique_days: set[datetime] = set()
    for entry in entries:
        if not isinstance(entry, dict) or entry.get('type') not in {'single', 'range'}:
            return False
        if entry.get('type') == 'range':
            end_info = entry.get('end')
            if not isinstance(end_info, dict) or not end_info.get('datetime_iso'):
                return False
        start, end = _event_date_entry_window(entry)
        if not start or not end or end - start != timedelta(days=1):
            return False
        unique_days.add(start)
    return len(unique_days) == 1


def filter_events_by_date(
    events: List[Dict],
    start_date: Optional[datetime],
    end_date: Optional[datetime]
) -> List[Dict]:
    """
    Filters events by date range.

    Args:
        events: List of event dictionaries.
        start_date: Start of date range (inclusive).
        end_date: End of date range (exclusive).

    Returns:
        Filtered list of events.
    """
    if not start_date and not end_date:
        return events

    filtered = [event for event in events if _event_overlaps_date_window(event, start_date, end_date)]

    # Sort by earliest date
    def get_earliest_date(e):
        dates = get_event_dates(e)
        return min(dates) if dates else datetime.max

    filtered.sort(key=get_earliest_date)

    return filtered


def get_event_duration_days(event: Dict) -> int:
    """
    Calculates the total duration span of an event in days.

    Single-day events return 1.
    Multi-day events return the span between first and last date.
    Long-running exhibitions (>30 days) are penalized in ranking.

    Args:
        event: Event dictionary with 'dates' field.

    Returns:
        int: Duration in days (1 for single-day, span for ranges).
    """
    dates = get_event_dates(event)
    if not dates:
        return 365  # No dates = low priority (assume permanent)

    if len(dates) == 1:
        return 1  # Single-day event

    # Calculate span between min and max dates
    min_date = min(dates)
    max_date = max(dates)
    duration = (max_date - min_date).days + 1

    return max(1, duration)


def calculate_temporal_relevance_score(
    event: Dict,
    query_start: Optional[datetime],
) -> float:
    """
    Calculates a temporal relevance score for ranking events.

    CRITICAL: Prioritizes ephemeral (short-duration) events over long exhibitions.
    A tourist asking "what to do today?" wants unique events, not 4-month exhibitions.

    Scoring factors:
        1. Duration penalty: Longer events get lower scores
        2. Proximity bonus: Events closer to query start date get higher scores
        3. Uniqueness bonus: Single-day events get priority

    Args:
        event: Event dictionary.
        query_start: Start of the query date range.
    Returns:
        float: Score (higher = more relevant). Range: 0.0 to 100.0
    """
    score = 50.0  # Base score

    duration = get_event_duration_days(event)
    event_dates = get_event_dates(event)

    if not event_dates:
        return 10.0  # No dates = very low priority

    # 1. Duration penalty: Short events are more valuable for tourists
    #    Single day: +30, 2-3 days: +20, 1 week: +10, 1 month: 0, >3 months: -20
    if duration == 1 and _event_is_single_day(event):
        score += 30.0  # Single-day concert/performance
    elif duration <= 3:
        score += 20.0  # Weekend event
    elif duration <= 7:
        score += 10.0  # Week-long event
    elif duration <= 30:
        score += 0.0   # Month-long (neutral)
    elif duration <= 90:
        score -= 10.0  # Quarter-long exhibition
    else:
        score -= 20.0  # Permanent/long-running

    # 2. Proximity bonus: Events starting soon are more urgent
    if query_start:
        earliest_date = min(event_dates)
        days_until = (earliest_date - query_start).days

        if days_until <= 0:  # Today or past (but still active)
            score += 5.0
        elif days_until <= 1:  # Tomorrow
            score += 10.0
        elif days_until <= 7:  # This week
            score += 5.0
        elif days_until > 30:
            score -= 5.0  # Far in the future

    # 3. Category bonus: Certain categories are more "event-like"
    category = event.get('category', '').lower()
    ephemeral_categories = ['music', 'theater', 'concerts', 'festivals', 'sports']
    if any(cat in category for cat in ephemeral_categories):
        score += 5.0

    # Ensure score is within bounds
    return max(0.0, min(100.0, score))


def _event_date_entry_window(date_entry: Dict) -> Tuple[Optional[datetime], Optional[datetime]]:
    """Extract a comparable date window from a VisitLisboa event date entry.

    Args:
        date_entry: Raw date entry from the VisitLisboa event payload.

    Returns:
        Tuple[Optional[datetime], Optional[datetime]]: Inclusive start and
        exclusive end date when available. Returns ``(None, None)`` when the
        entry has no parseable ISO date.
    """
    try:
        if date_entry.get('type') == 'range':
            start_iso = date_entry.get('start', {}).get('datetime_iso')
            end_iso = date_entry.get('end', {}).get('datetime_iso') or start_iso
        else:
            start_iso = date_entry.get('date', {}).get('datetime_iso')
            end_iso = start_iso

        if not start_iso:
            return None, None
        start = datetime.strptime(start_iso, '%Y-%m-%d')
        end = datetime.strptime(end_iso, '%Y-%m-%d') if end_iso else start
        if end < start:
            return None, None
        return start, end + timedelta(days=1)
    except (AttributeError, TypeError, ValueError):
        return None, None


def _select_event_date_entries_for_display(
    date_entries: List[Dict],
    start_date: Optional[datetime],
    end_date: Optional[datetime],
) -> List[Dict]:
    """Choose the event date entries that should be shown to the user.

    If a query date window is active, display only entries overlapping that
    window. This prevents a correctly filtered "tomorrow" event from rendering
    stale or unrelated recurrence dates from the raw event payload. Without a
    query window, prefer current/future entries and fall back to the raw list.
    """
    if not date_entries:
        return []

    if start_date or end_date:
        window_start = start_date or datetime.min
        window_end = end_date or datetime.max
        matching_entries: List[Dict] = []
        for entry in date_entries:
            entry_start, entry_end = _event_date_entry_window(entry)
            if entry_start and entry_end and entry_start < window_end and entry_end > window_start:
                matching_entries.append(entry)
        return matching_entries

    today = lisbon_now().replace(hour=0, minute=0, second=0, microsecond=0)
    future_entries: List[Dict] = []
    for entry in date_entries:
        entry_start, entry_end = _event_date_entry_window(entry)
        if entry_start and entry_end and entry_end > today:
            future_entries.append(entry)
    return future_entries or date_entries


def format_event_dates(
    event: Dict,
    language: str = "en",
    start_date: Optional[datetime] = None,
    end_date: Optional[datetime] = None,
) -> str:
    """Formats event dates for display."""
    dates = event.get('dates', [])
    if not dates:
        return "Data a confirmar" if language == "pt" else "Date TBA"

    display_dates = _select_event_date_entries_for_display(dates, start_date, end_date)
    formatted = []
    for date_entry in display_dates[:3]:  # Show max 3 dates
        if date_entry.get('type') == 'single':
            date_info = date_entry.get('date', {})
            display = date_info.get('display_text', '') or date_info.get('datetime_iso', '')
            time = date_info.get('time', '')
            if display:
                display = _localize_event_date_text(display, language=language)
                if time:
                    connector = "às" if language == "pt" else "at"
                    formatted.append(f"{display} {connector} {time}")
                else:
                    formatted.append(display)
        elif date_entry.get('type') == 'range':
            start_info = date_entry.get('start', {})
            end_info = date_entry.get('end', {})
            start = start_info.get('display_text', '') or start_info.get('datetime_iso', '')
            end = end_info.get('display_text', '') or end_info.get('datetime_iso', '')
            if start and end:
                start = _localize_event_date_text(start, language=language)
                end = _localize_event_date_text(end, language=language)
                connector = "a" if language == "pt" else "to"
                formatted.append(f"{start} {connector} {end}")

    if len(display_dates) > 3:
        if language == "pt":
            formatted.append(f"(+{len(display_dates) - 3} datas)")
        else:
            formatted.append(f"(+{len(display_dates) - 3} more dates)")

    if formatted:
        return " | ".join(formatted)
    return "Data a confirmar" if language == "pt" else "Date TBA"


def _infer_visitlisboa_output_language(query: Optional[str], language: Optional[str] = None) -> str:
    """Infers whether the tool should render PT-PT or English output."""
    if language in {"pt", "en"}:
        return language

    query_lower = (query or "").lower()
    pt_markers = [
        "que ", "quais", "esta semana", "hoje", "amanhã", "amanha",
        "próxima semana", "proxima semana", "concerto", "concertos",
        "eventos", "música", "musica", "teatro", "exposição", "exposicao",
    ]
    if any(marker in query_lower for marker in pt_markers) or re.search(r"[ãõáéíóúç]", query_lower):
        return "pt"
    return "en"


def _humanize_visitlisboa_slug(url: str) -> str:
    """Converts a VisitLisboa URL slug into a cleaner user-facing title."""
    slug = (url or "").rstrip("/").split("/")[-1]
    slug = slug.replace("_", " ").replace("-", " ")
    slug = re.sub(r"\s+", " ", slug).strip()

    numeric_suffix_match = re.match(r"^(.*?)(?:\s+(0\d{2,3}|\d{2,4}))$", slug)
    if numeric_suffix_match and len(numeric_suffix_match.group(1).split()) >= 2:
        slug = numeric_suffix_match.group(1).strip()

    if not slug:
        return ""

    normalized = slug.title()
    normalized = re.sub(r"\bDe\b", "de", normalized)
    normalized = re.sub(r"\bDa\b", "da", normalized)
    normalized = re.sub(r"\bDo\b", "do", normalized)
    normalized = re.sub(r"\bDos\b", "dos", normalized)
    return normalized.strip()


_EVENT_MONTHS_PT = {
    "jan": "janeiro",
    "january": "janeiro",
    "feb": "fevereiro",
    "february": "fevereiro",
    "mar": "março",
    "march": "março",
    "apr": "abril",
    "april": "abril",
    "may": "maio",
    "jun": "junho",
    "june": "junho",
    "jul": "julho",
    "july": "julho",
    "aug": "agosto",
    "august": "agosto",
    "sep": "setembro",
    "sept": "setembro",
    "september": "setembro",
    "oct": "outubro",
    "october": "outubro",
    "nov": "novembro",
    "november": "novembro",
    "dec": "dezembro",
    "december": "dezembro",
}


def _localize_event_title(title: Optional[str], language: str = "en") -> str:
    """Localize known scraped VisitLisboa event titles for PT-PT responses."""
    cleaned = (title or "").strip()
    if language != "pt" or not cleaned:
        return cleaned

    cleaned = re.sub(
        r"\bBook\s+Fair'?\s*(?P<year>\d{2})\b",
        lambda match: f"Feira do Livro 20{match.group('year')}",
        cleaned,
        flags=re.IGNORECASE,
    )
    cleaned = re.sub(r"\bBook\s+Fair\b", "Feira do Livro", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\bPopular\s+Marches\b", "Marchas Populares", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\|\s*guided tour\b", "| visita guiada", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\bguided tour\b", "visita guiada", cleaned, flags=re.IGNORECASE)
    return cleaned.strip()


def _localize_event_date_text(value: str, language: str = "en") -> str:
    """Translate simple English VisitLisboa date snippets to PT-PT."""
    if re.fullmatch(r'\d{4}-\d{2}-\d{2}', value or ''):
        try:
            value = datetime.strptime(value, '%Y-%m-%d').strftime('%d %b, %Y')
        except ValueError:
            return value
    if language != "pt" or not value:
        return value

    def replace_date(match: re.Match[str]) -> str:
        day = match.group("day")
        month = _EVENT_MONTHS_PT.get(match.group("month").lower(), match.group("month"))
        year = match.group("year")
        return f"{day} de {month} de {year}" if year else f"{day} de {month}"

    localized = re.sub(
        r"(?P<day>\d{1,2})\s+(?P<month>Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|Jul(?:y)?|Aug(?:ust)?|Sep(?:t(?:ember)?)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?),?\s*(?P<year>\d{4})?",
        replace_date,
        value,
        flags=re.IGNORECASE,
    )
    localized = re.sub(r"\bto\b", "a", localized, flags=re.IGNORECASE)
    return re.sub(r"\s+", " ", localized).strip()


def _clean_event_title(title: Optional[str], url: str = "") -> str:
    """Returns a clean event title without technical slug suffixes."""
    raw_title = (title or "").strip()
    if raw_title and raw_title.lower() not in {"unknown event", "unknown", "n/a"}:
        cleaned = re.sub(r"\s+", " ", raw_title).strip()
        suffix_match = re.match(r"^(.*?)(?:\s+(0\d{2,3}|\d{2,4}))$", cleaned)
        if suffix_match and len(suffix_match.group(1).split()) >= 2:
            cleaned = suffix_match.group(1).strip()
        return cleaned

    humanized = _humanize_visitlisboa_slug(url)
    if humanized:
        return humanized

    return "Untitled event"


def _localize_event_price(price: Optional[str], language: str = "en") -> str:
    """Localizes common VisitLisboa price snippets."""
    raw = (price or "").strip()
    if not raw:
        return ""

    if language == "pt":
        localized = re.sub(r"\bFrom\s+(€?\d+(?:[\.,]\d+)?)\s+to\s+(€?\d+(?:[\.,]\d+)?)\b", r"de \1 a \2", raw, flags=re.IGNORECASE)
        localized = re.sub(r"\bFrom\s+", "desde ", localized, flags=re.IGNORECASE)
        localized = re.sub(r"\bFree Entry\b", "Entrada gratuita", localized, flags=re.IGNORECASE)
        return re.sub(r"\bPaid\b", "Pago", localized, flags=re.IGNORECASE)

    return raw


def _localize_event_category(category: Optional[str], language: str = "en") -> str:
    """Localizes common VisitLisboa event categories."""
    raw = (category or "").strip()
    if not raw:
        return ""
    if language != "pt":
        return raw

    mapping = {
        "Main Events": "Principais eventos",
        "Exhibitions": "Exposições",
        "Music": "Música",
        "Theater Opera & Dance": "Teatro, Ópera e Dança",
        "Cinema": "Cinema",
        "Sports": "Desporto",
        "Fairs": "Feiras",
        "Festivals": "Festivais",
        "Family & Kids": "Família e Crianças",
        "Gastronomy": "Gastronomia",
        "Others": "Outros",
        "General": "Geral",
    }
    return mapping.get(raw, raw)


def _normalize_event_category_key(category: Optional[str]) -> str:
    """Return a comparable ASCII key for an event category label."""
    raw = str(category or "").strip()
    if not raw:
        return ""
    normalized = unicodedata.normalize("NFKD", raw).encode("ascii", "ignore").decode("ascii")
    normalized = re.sub(r"[^a-z0-9&]+", " ", normalized.lower())
    normalized = re.sub(r"\s+", " ", normalized).strip()
    aliases = {
        "musica": "music",
        "concert": "music",
        "concerts": "music",
        "concerto": "music",
        "concertos": "music",
        "teatro": "theater opera dance",
        "opera": "theater opera dance",
        "danca": "theater opera dance",
        "dance": "theater opera dance",
        "exposicao": "exhibitions",
        "exposicoes": "exhibitions",
        "exhibition": "exhibitions",
        "feira": "fairs",
        "feiras": "fairs",
        "festival": "festivals",
        "festivais": "festivals",
        "desporto": "sports",
        "desportos": "sports",
        "desportivo": "sports",
        "desportiva": "sports",
        "desportivos": "sports",
        "desportivas": "sports",
        "sport": "sports",
        "sports": "sports",
        "family & kids": "family kids",
        "family kids": "family kids",
        "familia": "family kids",
        "criancas": "family kids",
        "crianças": "family kids",
        "kids": "family kids",
        "children": "family kids",
        "main events": "main events",
        "principais eventos": "main events",
        "eventos principais": "main events",
        "gastronomia": "gastronomy",
    }
    return aliases.get(normalized, normalized)


def _parse_excluded_event_categories(exclude_categories: Optional[str]) -> set[str]:
    """Parse comma-separated event categories that must be excluded."""
    raw = str(exclude_categories or "").strip()
    if not raw or raw.lower() == "none":
        return set()
    return {
        normalized
        for value in re.split(r"[,;/|]+", raw)
        if (normalized := _normalize_event_category_key(value))
    }


def _event_matches_any_category(event: Dict[str, Any], category_keys: set[str]) -> bool:
    """Return whether an event category matches one of the requested category keys."""
    if not category_keys:
        return True
    event_key = _normalize_event_category_key(event.get("category"))
    if not event_key:
        return False
    return any(
        event_key == key
        or event_key in key
        or key in event_key
        for key in category_keys
    )


_EXCLUDED_EVENT_TEXT_TERMS: Dict[str, Tuple[str, ...]] = {
    "fado": ("fado",),
    "music": ("music", "musica", "concert", "concerts", "concerto", "concertos", "fado", "jazz"),
    "fairs": ("fair", "fairs", "feira", "feiras", "market", "markets", "mercado", "mercados"),
    "exhibitions": ("exhibition", "exhibitions", "exposicao", "exposicoes"),
    "theater opera dance": ("theater", "theatre", "teatro", "opera", "dance", "danca", "ballet"),
    "family kids": ("family", "familia", "kids", "children", "child", "criancas", "miudos"),
    "cinema": ("cinema", "film", "films", "movie", "movies"),
    "sports": ("sport", "sports", "desporto", "desportos", "desportivo", "desportiva", "desportivos", "desportivas"),
    "festivals": ("festival", "festivals", "festivais"),
    "gastronomy": ("food", "gastronomy", "gastronomia", "wine", "vinho"),
}


def _normalize_event_free_text(value: str) -> str:
    """Return normalized free text for exclusion-term matching."""
    normalized = unicodedata.normalize("NFKD", str(value or "")).encode("ascii", "ignore").decode("ascii")
    normalized = re.sub(r"[^a-z0-9]+", " ", normalized.lower())
    return re.sub(r"\s+", " ", normalized).strip()


def _event_category_is_excluded(event: Dict[str, Any], excluded_categories: set[str]) -> bool:
    """Return whether an event belongs to, or visibly names, an excluded category."""
    if not excluded_categories:
        return False
    category_key = _normalize_event_category_key(event.get("category"))
    if category_key and any(excluded == category_key or excluded in category_key for excluded in excluded_categories):
        return True

    searchable_text = _normalize_event_free_text(
        " ".join(
            str(event.get(key) or "")
            for key in (
                "title",
                "name",
                "short_description",
                "description",
                "category",
                "venue",
                "location",
            )
        )
    )
    if not searchable_text:
        return False
    for excluded in excluded_categories:
        for term in _EXCLUDED_EVENT_TEXT_TERMS.get(excluded, ()):
            if re.search(rf"\b{re.escape(term)}\b", searchable_text):
                return True
    return False


def _localize_place_category(category: Optional[str], language: str = "en") -> str:
    """Localizes common VisitLisboa place categories."""
    raw = (category or "").strip()
    if not raw or language != "pt":
        return raw
    mapping = {
        "General": "Geral",
        "Museums & Monuments": "Museus e Monumentos",
        "Museums": "Museus",
        "Monuments": "Monumentos",
        "Restaurants": "Restaurantes",
        "Restaurant": "Restaurante",
        "Restaurants & Cafes": "Restaurantes e Cafés",
        "Restaurants & Cafés": "Restaurantes e Cafés",
        "Restaurants and Cafes": "Restaurantes e Cafés",
        "Attractions": "Atrações",
        "Attraction": "Atração",
        "Nature": "Natureza",
        "Hotels": "Hotéis",
        "View Points": "Miradouros",
        "Parks & Gardens": "Parques e Jardins",
        "Shopping": "Compras",
        "Nightlife": "Vida noturna",
        "Tours": "Tours",
        "Beaches": "Praias",
        "Hotel": "Hotel",
        "Apartments & Hotel Apartments": "Apartamentos e Aparthotéis",
        "Local & Rural Accommodation": "Alojamento Local e Rural",
        "Guest Houses": "Guest houses",
        "Hostels": "Hostels",
        "Pousadas": "Pousadas",
        "Camping": "Campismo",
        "Tejo Cruises": "Cruzeiros no Tejo",
        "Tourist Offices": "Postos de Turismo",
        "Coffee shop": "Cafetaria",
        "Bars & Nightlife": "Bares e Vida Noturna",
        "Fado": "Fado",
        "Golf": "Golfe",
        "18 Holes": "Golfe - 18 buracos",
        "9 Holes": "Golfe - 9 buracos",
        "Other Sports": "Outros Desportos",
        "Running": "Corrida",
        "Water Sports": "Desportos Aquáticos",
        "Surf Spots": "Locais de Surf",
        "National Surf Reserve": "Reserva Mundial de Surf",
    }
    return mapping.get(raw, raw)


def _localize_place_title(title: Optional[str], language: str = "en") -> str:
    """Localize known VisitLisboa place titles for PT-PT output."""
    raw = (title or "").strip()
    if not raw or language != "pt":
        return raw
    mapping = {
        "Castle Museum": "Castelo de São Jorge",
        "Castle of the Moors": "Castelo dos Mouros",
        "Carmo Archaeological Museum": "Museu Arqueológico do Carmo",
        "Fronteira Palace": "Palácio Fronteira",
        "João de Deus Museum": "Museu João de Deus",
        "Joao de Deus Museum": "Museu João de Deus",
        "Words Factory": "Fábrica das Palavras",
        "Monument to the Discoveries": "Padrão dos Descobrimentos",
        "National Museum of Natural History and Science": "Museu Nacional de História Natural e da Ciência",
        "National Palace and Gardens of Queluz": "Palácio Nacional e Jardins de Queluz",
        "National Tile Museum": "Museu Nacional do Azulejo",
        "Pena National Palace": "Palácio Nacional da Pena",
        "Pavilion of Knowledge": "Pavilhão do Conhecimento",
        "Palace of Belém": "Palácio de Belém",
        "Palace of Belem": "Palácio de Belém",
        "Prazeres Cemetery and Museum": "Cemitério e Museu dos Prazeres",
        "Museum of Aljube – Resistance and Freedom": "Museu do Aljube - Resistência e Liberdade",
        "Museum of Aljube - Resistance and Freedom": "Museu do Aljube - Resistência e Liberdade",
        "Museum of the Lisbon Geographical Society": "Museu da Sociedade de Geografia de Lisboa",
        "Maritime Museum": "Museu de Marinha",
        "Museum of Illusions": "Museu das Ilusões",
        "Roman Galleries": "Galerias Romanas",
        "Jerónimos Monastery": "Mosteiro dos Jerónimos",
        "Lisbon Zoo": "Jardim Zoológico de Lisboa",
        "Jeronimos Monastery": "Mosteiro dos Jerónimos",
        "Combatant's Museum in Forte do Bom Sucesso": "Museu dos Combatentes no Forte do Bom Sucesso",
        "Beaches of Ericeira": "Praias da Ericeira",
        "Beaches of Cascais": "Praias de Cascais",
        "Beaches of Costa da Caparica": "Praias da Costa da Caparica",
        "Beaches of Arrábida and Sesimbra": "Praias da Arrábida e Sesimbra",
        "Beaches of Arrabida and Sesimbra": "Praias da Arrábida e Sesimbra",
    }
    if raw in mapping:
        return mapping[raw]
    # Only prefixes followed by a proper name are translated here. "Museum of
    # the Presidency of the Republic" would become a half-English "Museu da
    # Presidency of the Republic"; such titles are left to the Researcher's
    # LLM title localization, which returns the official Portuguese name.
    generic_replacements = [
        (r"^Atelier-Museum\s+(.+)$", r"Atelier-Museu \1"),
        (r"^House-Museum\s+(.+)$", r"Casa-Museu \1"),
        (r"^Museum of Lisbon\s+(.+)$", r"Museu de Lisboa - \1"),
        (r"^Beaches of\s+(.+)$", r"Praias de \1"),
    ]
    localized = raw
    for pattern, replacement in generic_replacements:
        localized = re.sub(pattern, replacement, localized)
    localized = re.sub(r"\|\s*Restaurant\b", "| Restaurante", localized, flags=re.IGNORECASE)
    localized = re.sub(r"\|\s*Museum\b", "| Museu", localized, flags=re.IGNORECASE)
    return localized


def _known_place_description(title: str, language: str = "en") -> str:
    """Return concise descriptions for high-profile landmarks when scraped text is unavailable."""
    normalized_title = _normalize_lookup_text(title)
    if language == "pt":
        descriptions = {
            "mosteiro dos jeronimos": "Mosteiro manuelino em Belém, classificado como Património Mundial da UNESCO e associado à memória dos Descobrimentos portugueses.",
            "padrao dos descobrimentos": "Monumento ribeirinho em Belém dedicado às figuras históricas ligadas aos Descobrimentos portugueses.",
            "fabrica das palavras": "Biblioteca municipal e espaço cultural junto ao Tejo, projetado por Miguel Arruda e ligado à leitura, arquitetura e programação cultural.",
            "museu joao de deus": "Museu dedicado ao poeta e pedagogo João de Deus, com acervo sobre leitura, educação e métodos históricos de ensino.",
        }
    else:
        descriptions = {
            "mosteiro dos jeronimos": "Manueline monastery in Belém, listed as a UNESCO World Heritage Site and linked to Portugal's Age of Discoveries.",
            "jeronimos monastery": "Manueline monastery in Belém, listed as a UNESCO World Heritage Site and linked to Portugal's Age of Discoveries.",
            "padrao dos descobrimentos": "Riverside monument in Belém dedicated to historical figures associated with the Portuguese Discoveries.",
            "monument to the discoveries": "Riverside monument in Belém dedicated to historical figures associated with the Portuguese Discoveries.",
            "fabrica das palavras": "Municipal library and cultural venue by the Tagus, designed by Miguel Arruda and linked to reading, architecture, and cultural programming.",
            "words factory": "Municipal library and cultural venue by the Tagus, designed by Miguel Arruda and linked to reading, architecture, and cultural programming.",
            "museu joao de deus": "Museum devoted to poet and educator João de Deus, with collections about reading, education, and historical teaching methods.",
            "joao de deus museum": "Museum devoted to poet and educator João de Deus, with collections about reading, education, and historical teaching methods.",
        }
    return descriptions.get(normalized_title, "")


def _localize_visitlisboa_description(
    description: Optional[str],
    language: str = "en",
) -> str:
    """Avoid leaking raw English scraped descriptions into PT-PT answers."""
    raw = re.sub(r"\s+", " ", (description or "").strip())
    if not raw or language != "pt":
        return raw

    fixed_translations = {
        "Typical Portuguese cuisine.": "Cozinha portuguesa típica.",
        "Traditional Portuguese cuisine.": "Cozinha portuguesa tradicional.",
        "Restaurant opened on 11 January 1993. Portuguese cuisine.": "Restaurante aberto em 11 de janeiro de 1993, com cozinha portuguesa.",
        "Portuguese cuisine.": "Cozinha portuguesa.",
        "Light meals just off Avenida da Liberdade.": "Refeições leves junto à Avenida da Liberdade.",
    }
    fixed = fixed_translations.get(raw)
    if fixed:
        return fixed

    english_markers = [
        " the ",
        " and ",
        " with ",
        " from ",
        " here",
        " world ",
        " visitors ",
        " experience",
        " innovation",
        " discover",
        " located",
        " offers ",
        " across ",
        " clothing ",
        " second life",
        " recycling ",
        " event that ",
        " authentic ",
        " concert ",
        " concerts ",
        " venue ",
        " venues ",
        " lying ",
        " north of ",
        " wonderful ",
        " tranquil ",
        " tourist office ",
    ]
    padded = f" {raw.lower()} "
    if any(marker in padded for marker in english_markers):
        return ""
    if re.search(r"\b(?:authentic|concerts?|venues?|lying|wonderful|tranquil|tourist office|tourist offices)\b", padded):
        return ""
    return raw


def _localize_place_value_text(value: Optional[str], language: str = "en") -> str:
    """Localizes common VisitLisboa place field values for PT-PT output."""
    raw = re.sub(r"\s+", " ", (value or "").strip())
    if not _clean_user_facing_value(raw):
        return ""
    if language != "pt":
        cleaned = re.sub(r"^Price\s*:\s*", "", raw, flags=re.IGNORECASE)
        cleaned = re.sub(r"\bGratis\b", "Free", cleaned, flags=re.IGNORECASE)
        return _clean_user_facing_value(cleaned)

    localized = raw
    localized = re.sub(r"^Price\s*:", "Preço:", localized, flags=re.IGNORECASE)
    localized = re.sub(
        r"\bChildren\s+(?:Free|Gratis|Gratuito)\s+until\s*(?:\(age\)|age)?\s*:?\s*(\d+)",
        r"Crianças grátis até aos \1 anos",
        localized,
        flags=re.IGNORECASE,
    )
    localized = re.sub(r"\bFree\s+with\s+Lisboa\s+Card\b", "Gratuito com Lisboa Card", localized, flags=re.IGNORECASE)
    localized = re.sub(r"\bwith\s+Lisboa\s+Card\b", "com Lisboa Card", localized, flags=re.IGNORECASE)
    localized = re.sub(r"\bChildren\s*:", "Crianças:", localized, flags=re.IGNORECASE)
    localized = re.sub(r"\bChildren\s*\((\d+)\s*-\s*(\d+)\)\s*:", r"Crianças (\1-\2 anos):", localized, flags=re.IGNORECASE)
    localized = re.sub(r"\bChildren\s*\((\d+)\s*-\s*(\d+)\s*Years?\)\s*-", r"Crianças (\1-\2 anos):", localized, flags=re.IGNORECASE)
    localized = re.sub(r"\bYoungsters?\s*\((\d+)\s*-\s*(\d+)\s*Years?\)\s*-", r"Jovens (\1-\2 anos):", localized, flags=re.IGNORECASE)
    localized = re.sub(r"\bGratis\b", "Gratuito", localized, flags=re.IGNORECASE)
    localized = re.sub(r"\bAdult\s*:", "Adulto:", localized, flags=re.IGNORECASE)
    localized = re.sub(r"\bAdults?\s*:", "Adulto:", localized, flags=re.IGNORECASE)
    localized = re.sub(r"\bAdults?\s*\(\+?(\d+)\s*Years?\)\s*-", r"Adulto (+\1 anos):", localized, flags=re.IGNORECASE)
    localized = re.sub(r"\bFamily\s*:", "Família:", localized, flags=re.IGNORECASE)
    localized = re.sub(r"\bStudents?\s*:", "Estudantes:", localized, flags=re.IGNORECASE)
    localized = re.sub(r"\bUp\s+to\s+(\d+)\s+years\s+old\s*-", r"Até aos \1 anos -", localized, flags=re.IGNORECASE)
    localized = re.sub(r"\b(\d+)\s+to\s+(\d+)\s+years\s+old\s*-", r"\1 a \2 anos -", localized, flags=re.IGNORECASE)
    localized = re.sub(r"\b(\d+)\+\s+years\s*-", r"\1+ anos -", localized, flags=re.IGNORECASE)
    localized = re.sub(r"\bSenior(\s*\([^)]*\))?\s*:", r"Sénior\1:", localized, flags=re.IGNORECASE)
    localized = re.sub(r"\bSeniors?\s*:", "Sénior:", localized, flags=re.IGNORECASE)
    localized = re.sub(r"\bSeniors?\s*\(\+?(\d+)\s*Years?\)\s*-", r"Sénior (+\1 anos):", localized, flags=re.IGNORECASE)
    localized = re.sub(r"\bFree\b", "Gratuito", localized, flags=re.IGNORECASE)
    localized = re.sub(r"\+\s*info\b", "", localized, flags=re.IGNORECASE).strip(" ;,.")
    return _clean_user_facing_value(localized)


def _compact_place_ticket_price_text(value: Optional[str], language: str = "en", max_chars: int = 115) -> str:
    """Return a compact user-facing summary of scraped VisitLisboa ticket prices."""
    cleaned = re.sub(r"\s+", " ", (value or "").strip())
    if not cleaned:
        return ""

    cleaned = re.sub(r"^(?:link|links)\s+", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"^Price\s*:\s*", "", cleaned, flags=re.IGNORECASE)
    # Drop scraped booking-flow boilerplate VisitLisboa appends to ticket text
    # (e.g. "Book a date and time + TICKET LISBOA CARD Please enter your Lisboa
    # Card number. Once the booking is ..."). It is not a price and, left in,
    # corrupts the card and trips the QA repair pass. Keep only the real price
    # fragment before the boilerplate.
    cleaned = re.split(
        r"\s*[;.+]?\s*(?:book\s+a\s+date|ticket\s+lisboa\s+card|please\s+enter|once\s+the\s+booking)",
        cleaned,
        maxsplit=1,
        flags=re.IGNORECASE,
    )[0].strip(" .;+")
    if not cleaned:
        return ""
    cleaned = re.sub(
        r"\bTickets\s+(?=(?:Children|Youngsters?|Adults?|Family|Seniors?|Students?)\b)",
        "",
        cleaned,
        flags=re.IGNORECASE,
    )
    if language != "pt":
        cleaned = re.sub(r"\bGratis\b", "Free", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(
        r"\bChildren\s+Free\s+until\s*\(age\)\s*:\s*(\d+)",
        r"Children free until age \1",
        cleaned,
        flags=re.IGNORECASE,
    )
    cleaned = re.sub(
        r"\s+(?=(?:Children(?:\s*\([^)]*\))?|Adult|Adults|Family|Senior|Seniors|Student|Students)\s*:)",
        "; ",
        cleaned,
        flags=re.IGNORECASE,
    )
    cleaned = re.sub(
        r"\s+(?=(?:Children|Youngsters?|Adults?|Family|Seniors?|Students?)\s*\([^)]*\)\s*-)",
        "; ",
        cleaned,
        flags=re.IGNORECASE,
    )
    cleaned = re.sub(r"\s*;\s*", "; ", cleaned).strip(" ;")
    cleaned = re.sub(r"(?:;\s*){2,}", "; ", cleaned).strip(" ;")
    # The scraped ticket box often holds only its button labels ("+ info",
    # "BUY", "Tickets & Offers") or a URL: that is not a price.
    if not re.search(r"\d|€|\b(?:free|gr[aá]tis|gratuit[oa])\b", cleaned, flags=re.IGNORECASE):
        return ""

    if len(cleaned) > max_chars:
        parts = [part.strip() for part in cleaned.split(";") if part.strip()]
        compact_parts: List[str] = []
        total_len = 0
        for part in parts:
            projected_len = total_len + len(part) + (2 if compact_parts else 0)
            if projected_len > max_chars:
                break
            compact_parts.append(part)
            total_len = projected_len
        if compact_parts:
            cleaned = "; ".join(compact_parts)
        else:
            cleaned = cleaned[:max_chars].rsplit(" ", 1)[0].strip(" ;,.") + "..."

    return _localize_place_value_text(cleaned, language=language)


def _is_generic_lisbon_location(value: Optional[str]) -> bool:
    """Return whether a VisitLisboa location is only a city-level stub."""
    normalized = _normalize_lookup_text(value)
    return normalized in {"lisboa", "lisbon", "lisboa portugal", "lisbon portugal"}


def _format_visitlisboa_location_line(
    location: Optional[str],
    title: str,
    language: str = "en",
    label_override: Optional[str] = None,
) -> str:
    """Format VisitLisboa location output only when it contains a specific address."""
    loc = re.sub(r"\s+", " ", (location or "").strip())
    known_addresses = {
        "mosteiro dos jeronimos": "Praça do Império, 1400-206 Lisboa",
        "jeronimos monastery": "Praça do Império, 1400-206 Lisboa",
        "padrao dos descobrimentos": "Av. Brasília, 1400-038 Lisboa",
        "monument to the discoveries": "Av. Brasília, 1400-038 Lisboa",
        "museu joao de deus": "Av. Álvares Cabral 69, 1250-017 Lisboa",
        "joao de deus museum": "Av. Álvares Cabral 69, 1250-017 Lisboa",
        "fabrica das palavras": "Largo Mário Magalhães Infante, Cais de Vila Franca de Xira, 2600-187 Vila Franca de Xira",
        "words factory": "Largo Mário Magalhães Infante, Cais de Vila Franca de Xira, 2600-187 Vila Franca de Xira",
    }
    normalized_title = _normalize_lookup_text(title)
    label = label_override or ("Morada" if language == "pt" else "Address")
    if _is_generic_lisbon_location(loc) and normalized_title in known_addresses:
        address = known_addresses[normalized_title]
        query = quote_plus(address)
        return f"    - 📍 **{label}:** [{address}](https://www.google.com/maps/search/?api=1&query={query})"
    if _is_generic_lisbon_location(loc):
        return ""
    if loc:
        query = quote_plus(loc)
        return f"    - 📍 **{label}:** [{loc}](https://www.google.com/maps/search/?api=1&query={query})"
    return ""


def _format_coordinates_location_line(
    lat: Any,
    lon: Any,
    label: str,
    display_text: str = "Map",
) -> str:
    """Format verified coordinates as a map link without exposing raw GPS tuples."""
    try:
        lat_value = float(lat)
        lon_value = float(lon)
    except (TypeError, ValueError):
        return ""
    return (
        f"    - 📍 **{label}:** "
        f"[{display_text}](https://www.google.com/maps/search/?api=1&query={lat_value:.6f},{lon_value:.6f})"
    )


def _clean_user_facing_value(value: Any) -> str:
    """Return a display-safe value, omitting known placeholder strings.

    Args:
        value: Raw scraped value.

    Returns:
        Cleaned text, or an empty string for placeholders.
    """
    text = re.sub(r"\s+", " ", str(value or "")).strip()
    normalized = _normalize_lookup_text(text)
    if normalized in {
        "",
        "n a",
        "na",
        "none",
        "null",
        "not available",
        "nao disponivel",
        "não disponível",
        "indisponivel",
        "indisponível",
        "available soon",
        "check official website",
        "consultar website oficial",
        "info",
        "mais info",
        "more info",
        "buy",
        "tickets",
    }:
        return ""
    if text.strip().lower() in {"+ info", "+info"}:
        return ""
    return text


def _join_user_facing_parts(parts: List[Any]) -> str:
    """Join optional scraped fields without letting ``None`` break search paths."""
    return " ".join(
        clean_part
        for clean_part in (_clean_user_facing_value(part) for part in parts)
        if clean_part
    )


def _is_http_url(value: Any) -> bool:
    """Return whether a value is a safe HTTP(S) URL for Markdown links."""
    text = str(value or "").strip()
    return text.startswith(("https://", "http://"))


_TRACKING_QUERY_PARAM_RE = re.compile(r"^(?:utm_[a-z]+|fbclid|gclid)=", re.IGNORECASE)


def _strip_tracking_params(url: str) -> str:
    """Drop tracking parameters (utm_*, fbclid, gclid) that scraped links carry."""
    base, separator, rest = url.partition("?")
    if not separator:
        return url
    query, hash_mark, fragment = rest.partition("#")
    kept = [part for part in query.split("&") if part and not _TRACKING_QUERY_PARAM_RE.match(part)]
    return base + ("?" + "&".join(kept) if kept else "") + hash_mark + fragment


def _format_markdown_link(label: str, url: Any) -> str:
    """Build a Markdown link only when the URL is usable."""
    clean_url = str(url or "").strip()
    if not _is_http_url(clean_url):
        return ""
    return f"[{label}]({_strip_tracking_params(clean_url)})"


def _preserve_source_url(url: Any) -> str:
    """Return a scraped source URL without language rewriting.

    Portuguese collection footers may point to ``/pt-pt/...``, but item-level
    VisitLisboa URLs and external official URLs must keep the scraped URL because
    translated item paths are not guaranteed to exist.
    """
    return str(url or "").strip()


def _format_phone_link(phone: Any) -> str:
    """Format a phone number as a readable tel link when possible."""
    raw = str(phone or "").strip()
    if not raw:
        return ""

    digits = re.sub(r"\D+", "", raw)
    if not digits:
        return raw

    if digits.startswith("351") and len(digits) == 12:
        local = digits[3:]
        display = f"+351 {local[:3]} {local[3:6]} {local[6:]}"
        href = f"tel:+{digits}"
    elif len(digits) == 9:
        display = f"+351 {digits[:3]} {digits[3:6]} {digits[6:]}"
        href = f"tel:+351{digits}"
    else:
        display = raw
        href = f"tel:+{digits}" if raw.startswith("+") else f"tel:{digits}"

    return f"[{display}]({href})"


def _iter_named_http_links(value: Any) -> List[Tuple[str, str]]:
    """Extract unique named HTTP links from VisitLisboa link structures."""
    pairs: List[Tuple[str, str]] = []
    seen: set[str] = set()

    if isinstance(value, dict):
        iterable = value.items()
    elif isinstance(value, list):
        iterable = []
        for item in value:
            if isinstance(item, dict):
                iterable.append((item.get("title") or item.get("text") or "Link", item.get("url")))
    else:
        iterable = []

    for raw_label, raw_url in iterable:
        url = str(raw_url or "").strip()
        if not _is_http_url(url) or url in seen:
            continue
        label = _clean_user_facing_value(raw_label) or "Official website"
        pairs.append((label, url))
        seen.add(url)

    return pairs


def _first_named_http_link(value: Any) -> Tuple[str, str] | None:
    """Return the first usable named HTTP link from a scraped link structure."""
    links = _iter_named_http_links(value)
    return links[0] if links else None


def _is_ticket_http_link(label: Any, url: Any) -> bool:
    """Return whether a scraped link is specific enough to be shown as a ticket link."""
    if not _is_http_url(url):
        return False
    normalized_label = _normalize_lookup_text(label)
    normalized_url = _normalize_lookup_text(url)
    if normalized_label in {"info", "mais info", "more info"}:
        return False
    ticket_markers = {
        "ticket", "tickets", "bilhete", "bilhetes", "buy", "comprar",
        "byblueticket", "bol", "ticketline",
    }
    return any(marker in normalized_label or marker in normalized_url for marker in ticket_markers)


def _first_ticket_http_link(value: Any) -> Tuple[str, str] | None:
    """Return the first usable ticket-specific HTTP link from scraped link structures."""
    for label, url in _iter_named_http_links(value):
        if _is_ticket_http_link(label, url):
            return label, url
    return None


def _localize_visitlisboa_schedule_text(value: Any, language: str = "en") -> str:
    """Localize common VisitLisboa schedule fragments for PT-PT output."""
    text = _clean_user_facing_value(value)
    if not text or language != "pt":
        return text

    # Keep the operational schedule when it is followed by promotional prose.
    text = re.split(r",\s*visitors\s+can\s+also\b", text, maxsplit=1, flags=re.IGNORECASE)[0]

    def localize_clock(match: re.Match[str]) -> str:
        """Convert an unambiguous English clock to the Portuguese 24-hour form."""
        hour = int(match.group(1)) % 12
        if match.group(3).lower() == "pm":
            hour += 12
        return f"{hour:02d}:{match.group(2) or '00'}"

    text = re.sub(r"\b(1[0-2]|[1-9])(?::([0-5]\d))?\s*(am|pm)\b", localize_clock, text, flags=re.IGNORECASE)

    replacements = [
        (r"\bToday\b", "Hoje"),
        (r"\bClosed\b", "Fechado"),
        (r"\bSundays?\b", "Domingo"),
        (r"\bMondays?\b", "Segunda-feira"),
        (r"\bTuesdays?\b", "Terça-feira"),
        (r"\bWednesdays?\b", "Quarta-feira"),
        (r"\bThursdays?\b", "Quinta-feira"),
        (r"\bFridays?\b", "Sexta-feira"),
        (r"\bSaturdays?\b", "Sábado"),
        (r"\bTUE\b", "TER"),
        (r"\bWED\b", "QUA"),
        (r"\bTHU\b", "QUI"),
        (r"\bFRI\b", "SEX"),
        (r"\bSAT\b", "SÁB"),
        (r"\bSUN\b", "DOM"),
        (r"\bMON\b", "SEG"),
        (r"\bAdmission\s+to\s+this\s+room\s+is\s+every\s+(\d+)\s+minutes\b", r"Entrada nesta sala a cada \1 minutos"),
        (r"\b(\d+)\s+persons\s+per\s+slot\b", r"\1 pessoas por sessão"),
        (r"\bLast\s+entry\s+at\b", "Última entrada às"),
        (r"\bPerformances?\b", "Sessões"),
        (r"\bAge\s+rating\b", "Classificação etária"),
        (r"\bat\s+(?=\d{1,2}:\d{2}\b)", "às "),
        (r"\bEvery\s+", ""),
        (r"\bFrom\b", "das"),
        (r"\buntil\b", "até às"),
        (r"\bon\s+(?=(?:Domingo|Segunda-feira|Terça-feira|Quarta-feira|Quinta-feira|Sexta-feira|Sábado)\b)", ""),
        (r"\band\b", "e"),
        (r"\bto\b", "a"),
    ]
    localized = text
    for pattern, replacement in replacements:
        localized = re.sub(pattern, replacement, localized, flags=re.IGNORECASE)
    residual_english_markers = [
        r"\bis on stage\b",
        r"\bon stage\b",
        r"\bin lisbon\b",
        r"\bat\s+\d{1,2}(?::\d{2})?\s*(?:am|pm)\b",
        r"\b(?:monday|tuesday|wednesday|thursday|friday|saturday|sunday)\b",
        r"\b(?:january|february|march|april|may|june|july|august|september|october|november|december)\b",
        r"\b(?:admission|persons?|minutes?|last entry|visitors|entertainment|programme)\b",
    ]
    if any(re.search(pattern, localized, flags=re.IGNORECASE) for pattern in residual_english_markers):
        return ""
    return localized


def _localize_place_feature_text(value: Any, language: str = "en") -> str:
    """Localize common VisitLisboa feature values for PT-PT output."""
    text = _clean_user_facing_value(value)
    if not text:
        return ""
    if language != "pt":
        return text

    mapping = {
        "Traditional Portuguese": "Cozinha tradicional portuguesa",
        "Live entertainment / Music": "Entretenimento ao vivo / música",
        "Accessibility": "Acessibilidade",
        "Outdoor Seating": "Esplanada",
        "Contemporary": "Contemporâneo",
        "Seafood": "Marisco",
        "International": "Internacional",
        "Vegetarian": "Opções vegetarianas",
        "Paid Parking": "Estacionamento pago",
        "Parking": "Estacionamento",
        "Italian": "Cozinha italiana",
        "Sea or River view": "Vista mar/rio",
        "Wi-Fi": "Wi-Fi",
    }
    localized = mapping.get(text, text)
    return re.sub(r"\bto\b", "a", localized, flags=re.IGNORECASE)


def _format_compact_feature_summary(
    features: Any,
    language: str = "en",
    max_items: int = 4,
    priority_flags: Optional[Dict[str, bool]] = None,
) -> str:
    """Build a compact feature summary from VisitLisboa feature lists."""
    if not isinstance(features, list):
        return ""
    feature_rows: List[Tuple[int, int, str]] = []
    for index, feature in enumerate(features):
        localized_feature = _localize_place_feature_text(feature, language=language)
        if not localized_feature:
            continue

        priority = 0
        if priority_flags:
            raw_text = _normalize_place_hint_text(str(feature or ""))
            lookup_text = _normalize_lookup_text(raw_text)
            if priority_flags.get("traditional") and _RESTAURANT_TRADITIONAL_EVIDENCE_RE.search(lookup_text):
                priority -= 30
            if priority_flags.get("low_price") and _RESTAURANT_LOW_PRICE_EVIDENCE_RE.search(raw_text):
                priority -= 30
            if priority_flags.get("accessibility") and _RESTAURANT_ACCESSIBILITY_EVIDENCE_RE.search(lookup_text):
                priority -= 30

        feature_rows.append((priority, index, localized_feature))

    feature_rows.sort(key=lambda row: (row[0], row[1]))
    cleaned_features = [row[2] for row in feature_rows]
    return " · ".join(cleaned_features[:max_items])


def _event_icon_for_category(category: str) -> str:
    """Select a representative event icon from a VisitLisboa category."""
    normalized = _normalize_lookup_text(category)
    if "music" in normalized or "musica" in normalized:
        return "🎵"
    if "exhibition" in normalized or "exposicao" in normalized:
        return "🎨"
    if "theater" in normalized or "teatro" in normalized or "dance" in normalized or "danca" in normalized:
        return "🎭"
    if "cinema" in normalized:
        return "🎬"
    if "sport" in normalized or "desporto" in normalized:
        return "🏃"
    if "fair" in normalized or "feira" in normalized or "festival" in normalized:
        return "🎪"
    if "gastronomy" in normalized or "gastronomia" in normalized:
        return "🍷"
    return "📅"


def _place_icon_for_category(category: str) -> str:
    """Select a representative place icon from a VisitLisboa category."""
    normalized = _normalize_lookup_text(category)
    if "restaurant" in normalized or "restaurante" in normalized or "gastronomy" in normalized:
        return "🍽️"
    if "hotel" in normalized or "alojamento" in normalized:
        return "🛏️"
    if "view point" in normalized or "viewpoint" in normalized or "miradouro" in normalized:
        return "🌅"
    if "park" in normalized or "garden" in normalized or "jardim" in normalized or "parque" in normalized:
        return "🌳"
    if "beach" in normalized or "praia" in normalized or "surf" in normalized:
        return "🌊"
    if "shopping" in normalized or "compras" in normalized:
        return "🛍️"
    if "open data" in normalized:
        return "📍"
    return "🏛️"


def _localize_event_date_filter(date_filter: Optional[str], language: str = "en") -> str:
    """Localizes common date-filter labels for user-facing summaries."""
    raw = re.sub(r"[_-]+", " ", (date_filter or "all available dates").strip())
    if language != "pt":
        return raw

    mapping = {
        "all available dates": "todas as datas disponíveis",
        "today": "hoje",
        "tomorrow": "amanhã",
        "monday": "segunda-feira",
        "tuesday": "terça-feira",
        "wednesday": "quarta-feira",
        "thursday": "quinta-feira",
        "friday": "sexta-feira",
        "saturday": "sábado",
        "sunday": "domingo",
        "this week": "esta semana",
        "next week": "próxima semana",
        "this weekend": "este fim de semana",
        "this month": "este mês",
        "next month": "próximo mês",
        "this year": "este ano",
        "next year": "próximo ano",
        "upcoming": "próximos dias",
        "january": "janeiro",
        "february": "fevereiro",
        "march": "março",
        "april": "abril",
        "may": "maio",
        "june": "junho",
        "july": "julho",
        "august": "agosto",
        "september": "setembro",
        "october": "outubro",
        "november": "novembro",
        "december": "dezembro",
    }
    return mapping.get(raw.lower(), raw)


def _compress_event_sentence(sentence: str, max_chars: int = 210) -> str:
    """Compresses very long event sentences into a concise summary."""
    cleaned = re.sub(r"\s+", " ", sentence).strip()
    if not cleaned:
        return ""

    cleaned = re.sub(r"^With\s+[^,]+,\s*", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(
        r",\s*having played various styles.*$",
        ", with a long career spanning multiple styles.",
        cleaned,
        flags=re.IGNORECASE,
    )
    cleaned = re.sub(
        r",\s*later crossing over.*$",
        ", spanning several musical styles.",
        cleaned,
        flags=re.IGNORECASE,
    )

    if len(cleaned) <= max_chars:
        return cleaned

    split_candidates = [
        cleaned.rfind(",", 0, max_chars),
        cleaned.rfind(";", 0, max_chars),
        cleaned.rfind(":", 0, max_chars),
    ]
    split_at = max(split_candidates)
    if split_at >= 80:
        trimmed = cleaned[:split_at].strip(" ,;:")
        if trimmed.endswith(('.', '!', '?')):
            return trimmed
        return trimmed + "."

    word_trimmed = cleaned[:max_chars].rsplit(" ", 1)[0].strip()
    if word_trimmed:
        return word_trimmed + "…"
    return cleaned[:max_chars].strip() + "…"


def _summarize_event_description(text: Optional[str], max_chars: int = 210) -> str:
    """Builds a concise user-facing event description from long raw source text."""
    if not text:
        return ""

    meaningful_lines: List[str] = []
    for raw_line in str(text).splitlines():
        line = re.sub(r"\s+", " ", raw_line).strip()
        if not line:
            continue

        lower_line = line.lower()
        if lower_line.startswith((
            "dates and schedules", "tickets:", "ticket:", "all at ",
            "(metro)", "(bus)", "(tram)", "(train)", "(ferry)",
            "wednesday", "thursday", "friday", "saturday", "sunday",
            "monday", "tuesday", "until ", "from ", "daily", "free entry",
            "free admission", "paid", "tickets available", "more info",
        )):
            continue
        if re.match(r"^(?:www\.|https?://)", lower_line):
            continue
        meaningful_lines.append(line)

    cleaned_text = " ".join(meaningful_lines)
    cleaned_text = re.sub(r"\[[^\]]+\]", " ", cleaned_text)
    cleaned_text = re.sub(r"https?://\S+", " ", cleaned_text)
    cleaned_text = re.sub(r"\s+", " ", cleaned_text).strip()
    if not cleaned_text:
        return ""

    sentences = re.split(r"(?<=[.!?])\s+", cleaned_text)
    sentences = [s.strip() for s in sentences if s.strip()]
    if not sentences:
        return _compress_event_sentence(cleaned_text, max_chars=max_chars)

    selected = _compress_event_sentence(sentences[0], max_chars=max_chars)
    if len(selected) < 110 and len(sentences) > 1:
        candidate = f"{selected} {_compress_event_sentence(sentences[1], max_chars=max_chars)}".strip()
        if len(candidate) <= max_chars + 30:
            selected = candidate

    return selected.strip()


def _format_event_duration_label(duration: int, language: str = "en", event: Optional[Dict[str, Any]] = None) -> str:
    """Formats how long an event runs (its programme, not one session)."""
    if event:
        if _event_schedule_weekdays(event) is not None or _event_monthly_weekday_rules(event) is not None:
            return "🔁 Evento recorrente" if language == "pt" else "🔁 Recurring event"
        if len(set(get_event_dates(event))) > 1 and all(
            isinstance(entry, dict) and entry.get('type') == 'single' for entry in event.get('dates', [])
        ):
            return "🔁 Sessões em várias datas" if language == "pt" else "🔁 Sessions on multiple dates"
        if duration == 1 and not _event_is_single_day(event):
            return "Duração por confirmar" if language == "pt" else "Programme duration unconfirmed"
    # A programme of 344 days is a recurring show; say how long it is on.
    months = max(1, round(duration / 30))
    if language == "pt":
        if duration == 1:
            return "🎯 Um só dia"
        if duration <= 30:
            return f"📆 Em cartaz durante {duration} dias"
        return f"🗓️ Em cartaz durante cerca de {months} {'mês' if months == 1 else 'meses'}"

    if duration == 1:
        return "🎯 Single day"
    if duration <= 30:
        return f"📆 Runs for {duration} days"
    return f"🗓️ Runs for about {months} {'month' if months == 1 else 'months'}"


def _format_event_filter_summary(
    query: Optional[str],
    category: Optional[str],
    exclude_categories: Optional[str],
    date_filter: Optional[str],
    start_date: Optional[datetime],
    end_date: Optional[datetime],
    language: str = "en",
) -> List[str]:
    """Builds a contextual summary for the event filter and result count."""
    normalized_filter = _localize_event_date_filter(date_filter, language=language)
    if start_date and end_date:
        connector = "a" if language == "pt" else "to"
        date_window = f"{start_date.strftime('%Y-%m-%d')} {connector} {(end_date - timedelta(days=1)).strftime('%Y-%m-%d')}"
    elif start_date:
        date_window = start_date.strftime('%Y-%m-%d')
    else:
        date_window = "intervalo aberto" if language == "pt" else "open range"

    normalized_query = (query or "").strip()
    display_query = normalized_query if _expand_event_query_tokens(normalized_query) else ""
    normalized_category = (category or "").strip()
    normalized_category = _localize_event_category(normalized_category, language=language)
    excluded_labels = [
        _localize_event_category(value.strip(), language=language)
        for value in re.split(r"[,;/|]+", str(exclude_categories or ""))
        if value.strip()
    ]
    if language == "pt":
        scope_parts = [normalized_filter if not date_filter else f"{normalized_filter} ({date_window})"]
        scope_parts.append(normalized_category if normalized_category else "todas as categorias")
        if excluded_labels:
            scope_parts.append(f"sem {', '.join(dict.fromkeys(excluded_labels))}")
        if display_query:
            scope_parts.append(f"foco temático: {display_query}")
        else:
            scope_parts.append("pesquisa geral de eventos")
        return [
            "### 🎭 **Eventos encontrados**",
            f"🧭 **Filtro aplicado:** {', '.join(scope_parts)}.",
        ]

    scope_parts = [normalized_filter if not date_filter else f"{normalized_filter} ({date_window})"]
    scope_parts.append(normalized_category if normalized_category else "all categories")
    if excluded_labels:
        scope_parts.append(f"excluding {', '.join(dict.fromkeys(excluded_labels))}")
    if display_query:
        scope_parts.append(f"theme focus: {display_query}")
    else:
        scope_parts.append("broad event discovery")
    return [
        "### 🎭 **Events Found**",
        f"🧭 **Filter used:** {', '.join(scope_parts)}.",
    ]


_QUOTED_LOOKUP_PATTERN = re.compile(r'"([^"\n]{2,120})"|“([^”\n]{2,120})”')
_GENERIC_LOOKUP_MARKER_PATTERN = re.compile(
    r"\b(?:tell me about|tell me more about|more about|what about|how about|details(?: about| on)?|"
    r"information(?: about| on)?|info(?: about| on)?|about(?: the)?|sobre(?: o| a| os| as)?|"
    r"fala me de|diz me sobre|e do|e da|and what about|and how about)\b"
)
_LEADING_LOOKUP_PREFIX_RE = re.compile(
    r"^(?:"
    r"tell me(?: more)? about|what about|how about|details(?: about| on)?|information(?: about| on)?|"
    r"info(?: about| on)?|about(?: the)?|"
    r"where is|where s|when is|when s|is|are|"
    r"sobre(?: o| a| os| as)?|"
    r"fala me mais sobre(?: o| a| os| as)?|fala me(?: de| do| da| dos| das)?|"
    r"diz me mais sobre(?: o| a| os| as)?|diz me sobre(?: o| a| os| as)?|diz me(?: de| do| da| dos| das)?|"
    r"onde fica(?: o| a| os| as)?|onde e(?: o| a| os| as)?|quando e(?: o| a| os| as)?|"
    r"e do|e da|e dos|e das|e o|e a|e os|e as"
    r")\b\s*"
)
_TRAILING_LOOKUP_SUFFIX_RE = re.compile(
    r"\b(?:wheelchair accessible|accessible|accessibility|open|closed|opening hours|hours|"
    r"tickets?|practical visit info|practical info|nearby cultural stops?|nearby places?|"
    r"nearby attractions?|cadeira de rodas|acessivel|acessível|aberto|aberta|fechado|fechada|"
    r"horarios|horários|bilhetes?|informação prática|informacao pratica|detalhes práticos|"
    r"detalhes praticos|locais próximos|locais proximos|paragens culturais próximas|"
    r"paragens culturais proximas|atrações próximas|atracoes proximas)\b.*$"
)


def _normalize_lookup_text(text: Optional[str]) -> str:
    """Normalizes lookup text for cross-language name matching (cached: the same titles are compared many times)."""
    try:
        return _normalize_lookup_text_cached(text)
    except TypeError:
        return _normalize_lookup_text_uncached(text)


@lru_cache(maxsize=16384)
def _normalize_lookup_text_cached(text: Optional[str]) -> str:
    """Cached form of :func:`_normalize_lookup_text` for hashable inputs."""
    return _normalize_lookup_text_uncached(text)


def _normalize_lookup_text_uncached(text: Optional[str]) -> str:
    """Normalize lookup text: accents removed, lower case, alphanumeric words."""
    normalized = unicodedata.normalize("NFKD", text or "")
    normalized = "".join(c for c in normalized if not unicodedata.combining(c))
    normalized = normalized.lower()
    normalized = re.sub(r"[^a-z0-9]+", " ", normalized)
    return re.sub(r"\s+", " ", normalized).strip()


_KNOWN_PLACE_LOOKUP_ALIASES = {
    "oceanario": "Oceanário de Lisboa",
    "oceanario de lisboa": "Oceanário de Lisboa",
    "lisbon oceanarium": "Oceanário de Lisboa",
    "jeronimos": "Jerónimos Monastery",
    "jeronimos monastery": "Jerónimos Monastery",
    "mosteiro dos jeronimos": "Jerónimos Monastery",
    "mosteiro jeronimos": "Jerónimos Monastery",
    "gulbenkiam": "Gulbenkian Museum",
    "gulbenkian": "Gulbenkian Museum",
    "ccb": "Centro Cultural de Belém",
    "centro cultural de belem": "Centro Cultural de Belém",
    "maat": "Museu de Arte, Arquitetura e Tecnologia",
    "panteao": "Panteão Nacional",
    "panteao nacional": "Panteão Nacional",
    "padrao dos descobrimentos": "Monument to the Discoveries",
    "monumento aos descobrimentos": "Monument to the Discoveries",
    "monumento dos descobrimentos": "Monument to the Discoveries",
    "torre de belem": "Torre de Belém",
    "tour de belem": "Torre de Belém",
    "lisbon cathedral": "Sé de Lisboa",
    "catedral de lisboa": "Sé de Lisboa",
    "se de lisboa": "Sé de Lisboa",
    "pavilhao do conhecimento": "Pavilion of Knowledge",
    "pavilhao conhecimento": "Pavilion of Knowledge",
    "pavilion of knowledge": "Pavilion of Knowledge",
    "jardim zoologico": "Lisbon Zoo",
    "jardim zoologico de lisboa": "Lisbon Zoo",
    "zoologico de lisboa": "Lisbon Zoo",
    "zoo de lisboa": "Lisbon Zoo",
    "lisbon zoo": "Lisbon Zoo",
}


def _apply_known_place_lookup_alias(query: Optional[str]) -> Optional[str]:
    """Map common PT/EN aliases and typos to VisitLisboa canonical names."""
    normalized = _normalize_lookup_text(query)
    if not normalized:
        return query
    if normalized in _KNOWN_PLACE_LOOKUP_ALIASES:
        return _KNOWN_PLACE_LOOKUP_ALIASES[normalized]
    for alias, canonical in _KNOWN_PLACE_LOOKUP_ALIASES.items():
        if len(alias) >= 4 and re.search(rf"\b{re.escape(alias)}\b", normalized):
            return canonical

    shopping_center_match = re.match(
        r"^(?:centro comercial|shopping center|shopping centre|mall)\s+(?P<name>[a-z0-9 ]{2,80})$",
        normalized,
    ) or re.match(
        r"^(?P<name>[a-z0-9 ]{2,80})\s+(?:centro comercial|shopping center|shopping centre|mall)$",
        normalized,
    )
    if shopping_center_match:
        name = shopping_center_match.group("name").strip()
        name = re.sub(r"\b(?:do|da|dos|das|de|the)\b", " ", name)
        name = re.sub(r"\s+", " ", name).strip()
        if name:
            return f"{name.title()} Shopping Center"
    return query


def _extract_lookup_tokens(text: Optional[str]) -> List[str]:
    """Extracts normalized alphanumeric tokens for title matching."""
    return re.findall(r"[a-z0-9]+", _normalize_lookup_text(text))


def _unique_lookup_tokens(text: Optional[str]) -> List[str]:
    """Returns unique normalized lookup tokens while preserving order."""
    return list(dict.fromkeys(_extract_lookup_tokens(text)))


def _minimum_token_similarity(query_token: str, candidate_token: str) -> float:
    """Returns the minimum similarity required for fuzzy token matches."""
    shortest_length = min(len(query_token), len(candidate_token))
    if shortest_length <= 3:
        return 1.0
    if shortest_length == 4:
        return 0.86
    if shortest_length <= 6:
        return 0.79
    return 0.74


@lru_cache(maxsize=65536)
def _token_similarity_score(query_token: str, candidate_token: str) -> float:
    """Scores token similarity, including prefix and typo-friendly matches (cached: tokens repeat across places)."""
    if not query_token or not candidate_token:
        return 0.0
    if query_token == candidate_token:
        return 1.0
    if query_token.isdigit() or candidate_token.isdigit():
        return 0.0

    shorter_length = min(len(query_token), len(candidate_token))
    longer_length = max(len(query_token), len(candidate_token))
    length_ratio = shorter_length / longer_length if longer_length else 0.0

    if len(query_token) >= 4 and candidate_token.startswith(query_token) and length_ratio >= 0.6:
        return 0.97
    if len(candidate_token) >= 4 and query_token.startswith(candidate_token) and length_ratio >= 0.6:
        return 0.93
    if len(query_token) >= 5 and query_token in candidate_token and length_ratio >= 0.55:
        return 0.91
    if len(candidate_token) >= 5 and candidate_token in query_token and length_ratio >= 0.55:
        return 0.88

    similarity = SequenceMatcher(None, query_token, candidate_token).ratio()
    if similarity >= _minimum_token_similarity(query_token, candidate_token):
        return similarity
    return 0.0


def _best_token_similarity(query_token: str, candidate_tokens: List[str]) -> float:
    """Finds the best fuzzy score for a query token against candidate tokens."""
    best_score = 0.0
    for candidate_token in candidate_tokens:
        score = _token_similarity_score(query_token, candidate_token)
        if score > best_score:
            best_score = score
            if best_score >= 0.999:
                break
    return best_score


def _collect_token_match_stats(query_tokens: List[str], searchable_text: Optional[str]) -> Tuple[int, float]:
    """Returns matched-token count and weighted fuzzy score against candidate text."""
    if not query_tokens or not searchable_text:
        return 0, 0.0

    candidate_tokens = _unique_lookup_tokens(searchable_text)
    if not candidate_tokens:
        return 0, 0.0

    matched_count = 0
    weighted_score = 0.0
    for query_token in query_tokens:
        best_score = _best_token_similarity(query_token, candidate_tokens)
        if best_score > 0:
            matched_count += 1
            weighted_score += best_score

    return matched_count, weighted_score


def _phrase_similarity_score(query_phrase: Optional[str], candidate_phrase: Optional[str]) -> float:
    """Scores phrase similarity while being robust to spacing and punctuation differences."""
    normalized_query = _normalize_lookup_text(query_phrase)
    normalized_candidate = _normalize_lookup_text(candidate_phrase)
    if not normalized_query or not normalized_candidate:
        return 0.0
    if normalized_query == normalized_candidate:
        return 1.0
    if len(normalized_query) >= 5 and normalized_candidate.startswith(normalized_query):
        return 0.97
    if len(normalized_candidate) >= 5 and normalized_query.startswith(normalized_candidate):
        return 0.92

    compact_query = normalized_query.replace(" ", "")
    compact_candidate = normalized_candidate.replace(" ", "")
    if compact_query == compact_candidate:
        return 0.99
    if len(compact_query) >= 5 and compact_query in compact_candidate:
        return 0.9
    if len(compact_candidate) >= 5 and compact_candidate in compact_query:
        return 0.87

    similarity = SequenceMatcher(None, compact_query, compact_candidate).ratio()
    threshold = 0.78 if min(len(compact_query), len(compact_candidate)) <= 8 else 0.72
    return similarity if similarity >= threshold else 0.0


def _text_contains_fuzzy_term(text: Optional[str], terms: List[str] | set[str] | Tuple[str, ...]) -> bool:
    """Checks whether free text contains any term, tolerating minor typos and partial words."""
    normalized_text = _normalize_lookup_text(text)
    if not normalized_text:
        return False

    text_tokens = _unique_lookup_tokens(normalized_text)
    for raw_term in terms:
        normalized_term = _normalize_lookup_text(raw_term)
        if not normalized_term:
            continue
        if normalized_term in normalized_text:
            return True

        term_tokens = _unique_lookup_tokens(normalized_term)
        if not term_tokens:
            continue

        matched_count, weighted_score = _collect_token_match_stats(term_tokens, normalized_text)
        if matched_count == len(term_tokens) and weighted_score >= max(0.9, len(term_tokens) * 0.78):
            return True

        if len(term_tokens) == 1 and _best_token_similarity(term_tokens[0], text_tokens) > 0:
            return True

    return False


def _strip_lookup_year_tokens(text: Optional[str]) -> str:
    """Removes standalone year-like tokens from a lookup phrase."""
    normalized = _normalize_lookup_text(text)
    return re.sub(r"\b(?:\d{2}|(?:19|20)\d{2})\b", " ", normalized).strip()


def _extract_named_lookup_phrase(query: Optional[str], noise_tokens: set[str]) -> Optional[str]:
    """Extracts the specific named subject from quoted or 'tell me about' queries."""
    if not query:
        return None

    for raw_match in _QUOTED_LOOKUP_PATTERN.findall(query):
        candidate = next((part for part in raw_match if part), "")
        normalized_candidate = _normalize_lookup_text(candidate)
        if normalized_candidate:
            return normalized_candidate

    normalized_query = _normalize_lookup_text(query)
    if not _GENERIC_LOOKUP_MARKER_PATTERN.search(normalized_query):
        return None

    cleaned = _GENERIC_LOOKUP_MARKER_PATTERN.sub(" ", normalized_query)
    tokens = [token for token in _extract_lookup_tokens(cleaned) if token not in noise_tokens]
    if not tokens or len(tokens) > 8:
        return None

    return " ".join(tokens)


def _extract_prefixed_lookup_phrase(
    query: Optional[str],
    *,
    noise_tokens: set[str],
    max_tokens: int,
    strip_trailing_status_terms: bool = False,
) -> Optional[str]:
    """Extract a named subject after removing leading question/lookup phrasing."""
    if not query:
        return None

    for raw_match in _QUOTED_LOOKUP_PATTERN.findall(query):
        candidate = next((part for part in raw_match if part), "")
        normalized_candidate = _normalize_lookup_text(candidate)
        if normalized_candidate:
            return normalized_candidate

    normalized_query = _normalize_lookup_text(query)
    if not normalized_query:
        return None

    stripped = _LEADING_LOOKUP_PREFIX_RE.sub("", normalized_query).strip()
    if strip_trailing_status_terms and stripped:
        stripped = _TRAILING_LOOKUP_SUFFIX_RE.sub("", stripped).strip()
    if stripped == normalized_query:
        return None

    stripped = re.sub(r"^(?:the|a|an|o|a|os|as)\s+", "", stripped).strip()
    stripped = re.sub(r"\s+(?:please|por favor)$", "", stripped).strip()
    tokens = [token for token in _extract_lookup_tokens(stripped) if token not in noise_tokens]
    if not tokens or len(tokens) > max_tokens:
        return None
    return " ".join(tokens)


def _is_strong_specific_event_match(
    event: Dict[str, Any],
    score: float,
    phrase: Optional[str],
    expanded_tokens: Optional[List[str]] = None,
) -> bool:
    """Return whether a scored event result looks like a true named match."""
    phrase_tokens = [token for token in _extract_lookup_tokens(phrase) if not token.isdigit()]
    if not phrase_tokens:
        return False
    threshold = 120.0 if len(phrase_tokens) >= 3 else 108.0
    if score >= threshold:
        return True

    if expanded_tokens:
        expanded_token_set = {token for token in expanded_tokens if token}
        title_variants = {
            _normalize_lookup_text(event.get("title")),
            _normalize_lookup_text(_clean_event_title(event.get("title"), event.get("url", ""))),
            _normalize_lookup_text(_humanize_visitlisboa_slug(event.get("url", ""))),
        }
        for title in title_variants:
            cleaned_title = _strip_lookup_year_tokens(title)
            title_tokens = [token for token in _extract_lookup_tokens(cleaned_title) if not token.isdigit()]
            if (
                title_tokens
                and len(title_tokens) >= min(2, len(phrase_tokens))
                and len(title_tokens) <= len(phrase_tokens)
                and all(token in expanded_token_set for token in title_tokens)
            ):
                return True

    return False


_PLACE_LOOKUP_SOFT_TOKENS = {"de", "do", "da", "dos", "das", "the", "of", "and"}


# English place-type nouns and their Portuguese forms, so "Tower of Belém"
# and "Torre de Belém" share one signature (catalogue titles mix languages).
_PLACE_TYPE_TOKENS_EN_TO_PT = {
    "tower": "torre",
    "monastery": "mosteiro",
    "castle": "castelo",
    "palace": "palacio",
    "museum": "museu",
    "garden": "jardim",
    "gardens": "jardins",
    "church": "igreja",
    "square": "praca",
    "market": "mercado",
    "viewpoint": "miradouro",
    "cathedral": "se",
    "aqueduct": "aqueduto",
    "convent": "convento",
    "theatre": "teatro",
    "theater": "teatro",
    "park": "parque",
    "library": "biblioteca",
    "fortress": "fortaleza",
    "fort": "forte",
    "bridge": "ponte",
}


def _normalize_specific_place_signature(text: Optional[str]) -> str:
    """Normalize a place name while ignoring lightweight connector tokens."""
    tokens = [
        _PLACE_TYPE_TOKENS_EN_TO_PT.get(token, token) for token in _extract_lookup_tokens(text)
        if not token.isdigit() and token not in _PLACE_LOOKUP_SOFT_TOKENS
    ]
    return " ".join(tokens)


def _score_specific_place_lookup_match(place: Dict[str, Any], phrase: Optional[str]) -> float:
    """Score how strongly a place matches a named lookup phrase."""
    normalized_specific = _normalize_lookup_text(phrase)
    if not normalized_specific:
        return 0.0

    searchable = _normalize_lookup_text(_build_place_searchable_text(place))
    raw_title = place.get("title")
    title_candidates: List[str] = []
    for candidate in (raw_title, _localize_place_title(raw_title, "pt")):
        normalized_candidate = _normalize_lookup_text(candidate)
        if normalized_candidate and normalized_candidate not in title_candidates:
            title_candidates.append(normalized_candidate)
    if not searchable and not title_candidates:
        return 0.0
    if not title_candidates:
        # No usable title: still allow searchable-text scoring below.
        title_candidates = [""]

    specific_signature = _normalize_specific_place_signature(normalized_specific)
    searchable_signature = _normalize_specific_place_signature(searchable)
    specific_tokens = [token for token in _extract_lookup_tokens(specific_signature or normalized_specific) if not token.isdigit()]
    text_hits, text_weighted_score = _collect_token_match_stats(specific_tokens, searchable_signature or searchable)

    def _score_against_title(title: str) -> float:
        title_signature = _normalize_specific_place_signature(title)

        score = 0.0
        if specific_signature and specific_signature == title_signature:
            score += 140.0
        elif normalized_specific == title:
            score += 140.0
        elif specific_signature and specific_signature in title_signature:
            score += 100.0
        elif normalized_specific in title:
            score += 100.0
        elif specific_signature and specific_signature in searchable_signature:
            score += 60.0
        elif normalized_specific in searchable:
            score += 60.0

        phrase_score = max(
            _phrase_similarity_score(specific_signature or normalized_specific, title_signature or title),
            _phrase_similarity_score(_strip_lookup_year_tokens(specific_signature or normalized_specific), title_signature or title),
        )
        if phrase_score > 0:
            score += 70.0 * phrase_score

        if specific_tokens:
            title_hits, title_weighted_score = _collect_token_match_stats(specific_tokens, title_signature or title)
            if title_hits == len(specific_tokens):
                score += 48.0
            score += min(36.0, title_weighted_score * 10.0)
            score += min(18.0, text_weighted_score * 3.0)

        return score

    return max(_score_against_title(title) for title in title_candidates)


def _is_strong_specific_place_match(score: float, phrase: Optional[str]) -> bool:
    """Return whether a place score is strong enough to count as a named match."""
    phrase_tokens = [token for token in _extract_lookup_tokens(_normalize_specific_place_signature(phrase) or phrase) if not token.isdigit()]
    if not phrase_tokens:
        return False
    threshold = 118.0 if len(phrase_tokens) >= 3 else 108.0
    return score >= threshold


def _build_specific_lookup_fallback_intro(
    requested_name: str,
    *,
    language: str,
    content_kind: str,
) -> str:
    """Build an explicit intro when an exact named lookup is not found."""
    # "a Coldplay concert" names Coldplay, not "a coldplay".
    safe_name = re.sub(r"(?i)^(?:a|an|the|o|os|as|um|uma)\s+", "", requested_name.strip())
    if safe_name.islower():
        safe_name = safe_name.title()
    safe_name = safe_name or ("esse pedido" if language == "pt" else "that request")
    if content_kind == "event":
        if language == "pt":
            return (
                f"Não encontrei um evento específico com o nome **{safe_name}** "
                "nos eventos da VisitLisboa, por isso não indico datas, bilhetes, local nem horário. "
                "Indica o estilo ou o bairro para procurar outros eventos confirmados."
            )
        return (
            f"I could not find a specific event named **{safe_name}** "
            "in VisitLisboa's events, so no dates, tickets, venue or schedule are given. "
            "Give a style or a neighbourhood to search other confirmed events."
        )
    if language == "pt":
        return (
            f"Não encontrei um local específico com o nome **{safe_name}** na base de dados disponível. "
            "Como alternativa, deixo abaixo locais do mesmo tipo, estilo ou afinidade temática."
        )
    return (
        f"I could not find a specific place named **{safe_name}** in the available database. "
        "As an alternative, here are places with a similar type, style, or thematic affinity."
    )


def _build_event_searchable_text(event: Dict[str, Any]) -> str:
    """Builds a richer event search blob including slug, venue, and links."""
    information_links = event.get("information_links")
    info_text = ""
    if isinstance(information_links, dict):
        info_text = " ".join(str(key) for key in information_links.keys())

    highlight_links = event.get("highlight_links")
    highlight_text = ""
    if isinstance(highlight_links, list):
        highlight_text = " ".join(
            filter(
                None,
                [
                    f"{item.get('title', '')} {item.get('url', '')}"
                    for item in highlight_links
                    if isinstance(item, dict)
                ],
            )
        )

    venue_locations = event.get("venue_locations")
    venue_text = ""
    if isinstance(venue_locations, list):
        venue_text = " ".join(
            filter(
                None,
                [
                    f"{item.get('venue_name', '')} {item.get('location', '')}"
                    for item in venue_locations
                    if isinstance(item, dict)
                ],
            )
        )

    schedule_notes = event.get("schedule_notes")
    schedule_text = ""
    if isinstance(schedule_notes, list):
        schedule_text = " ".join(str(note) for note in schedule_notes if note)

    title = event.get("title") or _clean_event_title(event.get("title"), event.get("url", ""))
    slug_title = _humanize_visitlisboa_slug(event.get("url", ""))
    return " ".join(
        filter(
            None,
            [
                title,
                slug_title,
                event.get("category", ""),
                event.get("location", ""),
                event.get("venue_name", ""),
                venue_text,
                event.get("short_description", ""),
                event.get("full_description", ""),
                schedule_text,
                info_text,
                highlight_text,
                event.get("url", ""),
            ],
        )
    )


def _flatten_text_values(value: Any) -> str:
    """Flattens nested dict/list values into a searchable text blob."""
    if value is None:
        return ""
    if isinstance(value, dict):
        parts = []
        for key, val in value.items():
            parts.append(_flatten_text_values(key))
            parts.append(_flatten_text_values(val))
        return " ".join(part for part in parts if part)
    if isinstance(value, list):
        return " ".join(_flatten_text_values(item) for item in value)
    return str(value)


def _build_place_searchable_text(place: Dict[str, Any]) -> str:
    """Builds a richer place search blob including structured enriched metadata."""
    return " ".join(
        filter(
            None,
            [
                place.get('title', ''),
                place.get('category', ''),
                place.get('address', ''),
                place.get('location', ''),
                place.get('short_description', ''),
                place.get('full_description', ''),
                _flatten_text_values(place.get('features')),
                _flatten_text_values(place.get('contact_info')),
                _flatten_text_values(place.get('information_links')),
                _flatten_text_values(place.get('social_media')),
                _flatten_text_values(place.get('schedules')),
                _flatten_text_values(place.get('tickets_offers')),
                _flatten_text_values(place.get('additional_sections')),
                _flatten_text_values(place.get('tripadvisor')),
                place.get('lisboa_card_benefit', ''),
                place.get('lisboa_card_discount', ''),
                place.get('url', ''),
            ],
        )
    )


_EVENT_SPECIFIC_LOOKUP_NOISE_TOKENS = {
    "tell", "about", "details", "detail", "information", "info", "event", "events",
    "evento", "eventos", "more", "please", "show", "find", "me", "the", "this",
    "that", "these", "those", "what", "which", "and", "how", "sobre", "diz",
    "fala", "para", "em", "e", "in", "from", "with", "there", "happening", "temos", "tem",
    "de", "do", "da", "dos", "das", "fim", "weekend",
    "week", "today", "tomorrow", "next", "year",
    "ano", "esta", "semana", "este", "proxima", "proximo",
    "que", "quais", "qual", "ha", "há", "quero", "queria", "algum", "alguma", "alguns", "algumas", "nao", "não", "sem",
    "mostra", "mostrar", "lista", "lisboa", "lisbon", "mas", "but",
    # Interrogative / temporal lead-ins ("quando acontece o X", "when does X happen")
    "quando", "acontece", "acontecem", "decorre", "decorrem", "realiza", "realizam",
    "when", "does", "happen", "happens", "occur", "occurs", "is", "are", "o", "os", "as",
    # Data-presence lead-ins ("X aparece nos dados?", "is X in the data?")
    "aparece", "aparecem", "dados", "base", "data", "available", "where", "onde",
    # Location lead-ins around category discovery ("theatre near Chiado")
    "perto", "near", "nearby", "próximo", "próxima", "no", "na", "nos", "nas",
    # Request verbs and quantifiers ("Any music events...", "Encontra eventos...")
    "any", "anything", "some", "encontra", "encontrar", "encontras", "procura", "procurar", "look", "looking",
    "for", "can", "you", "i", "we", "give", "list", "going", "on", "tonight", "hoje", "amanha", "amanhã",
    "sugere", "sugerir", "suggest", "recommend", "recomenda", "recomendas", "ver", "see", "good", "bons",
    "boas", "interesting", "interessantes", "interessante", "fun",
    # Days are date filters, not event names.
    "monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday",
    "segunda", "terca", "terça", "quarta", "quinta", "sexta", "sabado", "sábado", "domingo",
}
_EVENT_SPECIFIC_LOOKUP_HINT_TOKENS = {
    "book", "fair", "feira", "fado", "concert", "concerto", "festival", "exhibition",
    "exposicao", "exposição", "music", "musica", "música", "theatre", "teatro",
    "summit", "conference", "congress", "forum", "expo", "games",
}
_EVENT_CATEGORY_FILTER_TERMS = {
    "ao vivo", "live music", "musica", "música", "music", "concert", "concerts",
    "concerto", "concertos", "fado", "jazz", "festival", "festivals", "teatro",
    "theatre", "theater", "dance", "dança", "danca", "cinema", "exhibition",
    "exhibitions", "exposicao", "exposição", "exposicoes", "exposições",
    "gastronomy", "gastronomia", "food", "free", "gratuito", "gratuitos",
    "gratuita", "gratuitas", "familia", "família", "children", "kids",
    "criancas", "crianças", "outdoor", "outdoors", "ar livre", "sport",
    "sports", "desporto", "desportivo", "desportivos", "maratona",
    "marathon", "trail", "arraial", "arraiais", "arrais",
    "santos populares", "marchas populares", "festas de lisboa",
}
_EVENT_NAMED_ENTITY_HINTS = {
    "book fair", "feira do livro", "web summit", "rock in rio", "doclisboa",
    "lisboa games week", "open house", "lisbon week",
}


def _strip_event_query_calendar_dates(query: str) -> str:
    """Remove calendar constraints before scoring event names or themes."""
    query = _EVENT_NAMED_DATE_PATTERN.sub(' ', query)
    return re.sub(r'\b(?:\d{4}-\d{2}-\d{2}|\d{1,2}/\d{1,2}/\d{4})\b', ' ', query)


def _extract_specific_event_lookup_phrase(query: Optional[str]) -> Optional[str]:
    """Extracts a specific event name from a natural-language query when present."""
    query = without_weekday_feira(query)
    normalized_query = _normalize_lookup_text(query)
    if not _QUOTED_LOOKUP_PATTERN.search(query or '') and re.search(
        r'\b(?:eventos?|events?)\s+(?:que\s+|cuja\s+|that\s+|whose\s+|com\s+duracao\s+)',
        normalized_query,
    ) and re.search(
        r'\b(?:sejam?|durem?|duracao|terminem?|only|last|duration|just)\b', normalized_query,
    ) and not re.search(r'\b(?:chamad[oa]s?|intitulad[oa]s?|named|called)\b', normalized_query):
        return None
    if not _QUOTED_LOOKUP_PATTERN.search(query or '') and not re.search(
        r'\b(?:chamad[oa]s?|intitulad[oa]s?|named|called)\b', normalized_query,
    ):
        query = _strip_event_query_calendar_dates(query or '')
    prefixed = _extract_prefixed_lookup_phrase(
        query,
        noise_tokens=_EVENT_SPECIFIC_LOOKUP_NOISE_TOKENS,
        max_tokens=8,
    )
    if prefixed:
        return prefixed

    extracted = _extract_named_lookup_phrase(query, _EVENT_SPECIFIC_LOOKUP_NOISE_TOKENS)
    if extracted:
        return extracted

    raw_query = (query or '').strip()
    meaningful_tokens = [
        token for token in _extract_lookup_tokens(raw_query)
        if token not in _EVENT_SPECIFIC_LOOKUP_NOISE_TOKENS
    ]
    category_filter_tokens = {
        token
        for term in _EVENT_CATEGORY_FILTER_TERMS
        for token in _extract_lookup_tokens(term)
    }
    if meaningful_tokens and all(token in category_filter_tokens for token in meaningful_tokens):
        return None
    has_year_marker = bool(re.search(r"(?:'\d{2}\b|\b(?:19|20)\d{2}\b)", raw_query))

    has_event_hint = any(token in _EVENT_SPECIFIC_LOOKUP_HINT_TOKENS for token in meaningful_tokens)
    if len(meaningful_tokens) == 1 and "lisboa" in meaningful_tokens[0] and meaningful_tokens[0] != "lisboa":
        return meaningful_tokens[0]
    if has_event_hint:
        entity_tokens = [token for token in meaningful_tokens if token not in category_filter_tokens]
        if entity_tokens:
            return " ".join(entity_tokens[:6])
    if meaningful_tokens and len(meaningful_tokens) <= 6 and (has_year_marker or has_event_hint):
        return " ".join(meaningful_tokens)

    return None


def _is_event_category_filter_query(
    query: Optional[str],
    category: Optional[str],
    date_filter: Optional[str],
    specific_lookup_phrase: Optional[str],
    specific_lookup_requested: bool = False,
) -> bool:
    """Return whether an event query is a thematic/category search, not a named lookup."""
    normalized_query = _normalize_lookup_text(query)
    if not normalized_query:
        return False

    if specific_lookup_requested:
        return False

    if any(named_hint in normalized_query for named_hint in _EVENT_NAMED_ENTITY_HINTS):
        return False

    if _QUOTED_LOOKUP_PATTERN.search(query or ""):
        return False

    query_tokens = set(_extract_lookup_tokens(normalized_query))
    category_tokens = set(_extract_lookup_tokens(category)) if category else set()
    category_filter_hit = bool(category_tokens and query_tokens & category_tokens)
    thematic_hit = any(term in normalized_query for term in _EVENT_CATEGORY_FILTER_TERMS)

    if category and thematic_hit:
        return True
    if date_filter and thematic_hit and specific_lookup_phrase:
        return True
    if category_filter_hit and thematic_hit:
        return True

    return False


def _score_event_query_match(
    event: Dict[str, Any],
    expanded_tokens: List[str],
    specific_lookup_phrase: Optional[str] = None,
) -> float:
    """Scores how strongly an event matches the user's thematic or specific-name query."""
    if not expanded_tokens and not specific_lookup_phrase:
        return 0.0

    searchable = _normalize_lookup_text(_build_event_searchable_text(event))
    title_variants = {
        _normalize_lookup_text(event.get("title")),
        _normalize_lookup_text(_clean_event_title(event.get("title"), event.get("url", ""))),
        _normalize_lookup_text(_humanize_visitlisboa_slug(event.get("url", ""))),
    }
    title_variants.discard("")
    title_text = " ".join(sorted(title_variants))

    score = 0.0
    normalized_specific = _normalize_lookup_text(specific_lookup_phrase)
    normalized_specific_no_year = _strip_lookup_year_tokens(specific_lookup_phrase)

    if normalized_specific:
        if normalized_specific in title_variants:
            score += 140.0
        elif normalized_specific_no_year and normalized_specific_no_year in title_variants:
            score += 130.0
        elif any(normalized_specific in title for title in title_variants):
            score += 100.0
        elif normalized_specific_no_year and any(normalized_specific_no_year in title for title in title_variants):
            score += 92.0
        elif normalized_specific in searchable:
            score += 60.0
        elif normalized_specific_no_year and normalized_specific_no_year in searchable:
            score += 54.0

        phrase_candidate = normalized_specific_no_year or normalized_specific
        best_title_phrase_score = max(
            (
                max(
                    _phrase_similarity_score(phrase_candidate, title),
                    _phrase_similarity_score(phrase_candidate, _strip_lookup_year_tokens(title)),
                )
                for title in title_variants
            ),
            default=0.0,
        )
        if best_title_phrase_score > 0:
            score += 70.0 * best_title_phrase_score

        specific_tokens = [
            token for token in _extract_lookup_tokens(normalized_specific_no_year or normalized_specific)
            if not token.isdigit()
        ]
        if specific_tokens:
            title_token_hits, title_weighted_score = _collect_token_match_stats(specific_tokens, title_text)
            text_token_hits, text_weighted_score = _collect_token_match_stats(specific_tokens, searchable)
            if title_token_hits == len(specific_tokens):
                score += 48.0
            score += min(36.0, title_weighted_score * 10.0)
            score += min(18.0, text_weighted_score * 3.0)

    if expanded_tokens:
        title_hits, title_weighted_score = _collect_token_match_stats(expanded_tokens, title_text)
        text_hits, text_weighted_score = _collect_token_match_stats(expanded_tokens, searchable)
        score += min(32.0, title_weighted_score * 8.0)
        score += min(24.0, text_weighted_score * 3.0)

    return score


_EVENT_GENERIC_QUERY_TERMS = {
    'event', 'events', 'evento', 'eventos',
    'cultura', 'cultural', 'culture', 'culturais',
    'lisbon', 'lisboa', 'portugal', 'city', 'cidade',
    'great', 'major', 'grandes', 'explorar', 'explore',
    'find', 'finding', 'search', 'show', 'mostrar', 'mostra', 'encontra', 'encontre',
    'procura', 'procure', 'descobre', 'discover', 'want', 'quero',
    'this', 'week', 'esta', 'semana', 'what', 'which', 'que', 'quais',
    'ha', 'há', 'neste', 'nesta', 'mes', 'mês', 'month', 'proximo', 'proximos',
    'proxima', 'proximas', 'next', 'upcoming',
    'there', 'happening', 'temos', 'have', 'local', 'locais',
    'tell', 'about', 'details', 'detail', 'information', 'info', 'specific',
    'sobre', 'diz', 'fala', 'me', 'more', 'please', 'year', 'ano',
    'hoje', 'hj', 'amanha', 'today', 'tomorrow', 'only', 'just',
    'seja', 'sejam', 'cuja', 'duracao', 'durem', 'mesmo', 'tenho',
}

_EVENT_QUERY_SYNONYMS = {
    'music': ['concert', 'concerto', 'live', 'band', 'artist', 'musical', 'fado', 'jazz', 'rock', 'pop'],
    'musica': ['music', 'concert', 'concerto', 'live', 'band', 'artist', 'musical', 'fado', 'jazz', 'rock', 'pop'],
    'música': ['music', 'concert', 'concerto', 'live', 'band', 'artist', 'musical', 'fado', 'jazz', 'rock', 'pop'],
    'concert': ['music', 'live', 'performance', 'show', 'gig'],
    'concerts': ['music', 'live', 'performance', 'show', 'gig'],
    'live': ['music', 'concert', 'performance', 'gig', 'show'],
    'vivo': ['live', 'music', 'concert', 'performance', 'gig', 'show'],
    'art': ['exhibition', 'gallery', 'museum', 'painting', 'sculpture', 'artwork'],
    'exhibition': ['art', 'gallery', 'museum', 'display', 'expo'],
    'theater': ['theatre', 'play', 'drama', 'stage', 'performance'],
    'theatre': ['theater', 'play', 'drama', 'stage', 'performance'],
    'dance': ['ballet', 'dancing', 'choreography', 'performance'],
    'family': ['children', 'kids', 'child', 'families'],
    'children': ['family', 'kids', 'child', 'families'],
    'kids': ['children', 'family', 'child', 'families'],
    'crianças': ['children', 'kids', 'family', 'families'],
    'criancas': ['children', 'kids', 'family', 'families'],
    'miúdos': ['children', 'kids', 'family', 'families'],
    'miudos': ['children', 'kids', 'family', 'families'],
    'night': ['nightlife', 'evening', 'live', 'late'],
    'nightlife': ['night', 'evening', 'live', 'bar'],
    'noite': ['night', 'nightlife', 'evening', 'live'],
    'food': ['gastronomy', 'culinary', 'wine', 'taste', 'restaurant'],
    'book': ['livro', 'literature', 'literary', 'reading'],
    'livro': ['book', 'literature', 'literary', 'reading'],
    'fair': ['feira', 'market', 'salon'],
    'feira': ['fair', 'market', 'salon'],
    'outdoor': ['outdoors', 'open', 'air', 'park', 'parque', 'garden', 'jardim', 'grass', 'picnic'],
    'outdoors': ['outdoor', 'open', 'air', 'park', 'parque', 'garden', 'jardim', 'grass', 'picnic'],
    'sport': ['sports', 'desporto', 'athletics', 'race', 'marathon', 'trail'],
    'sports': ['sport', 'desporto', 'athletics', 'race', 'marathon', 'trail'],
    'desporto': ['sports', 'sport', 'corrida', 'maratona', 'trail'],
    'desportivo': ['sports', 'sport', 'desporto'],
    'desportivos': ['sports', 'sport', 'desporto'],
    'arraial': ['arraiais', 'santos', 'populares', 'marchas'],
    'arraiais': ['arraial', 'santos', 'populares', 'marchas'],
    'arrais': ['arraial', 'arraiais', 'santos', 'populares', 'marchas'],
}


def _expand_event_query_tokens(query: Optional[str]) -> List[str]:
    """Builds a small expanded token set for event text matching."""
    if not query:
        return []

    normalized_query = _normalize_lookup_text(_strip_event_query_calendar_dates(query))
    normalized_query = re.sub(r"\bmusica\s+ao\s+vivo\b", "live music", normalized_query)
    normalized_query = re.sub(r"\bao\s+vivo\b", "live", normalized_query)
    original_tokens = [token for token in re.findall(r"[a-z0-9]+", normalized_query) if len(token) >= 3]
    query_tokens = [t for t in original_tokens if t not in _EVENT_GENERIC_QUERY_TERMS]

    if not query_tokens:
        return []

    expanded_tokens = set(query_tokens)
    for token in query_tokens:
        expanded_tokens.update(_EVENT_QUERY_SYNONYMS.get(token, []))

    return sorted(expanded_tokens)


def _event_strict_theme_key(query: Optional[str]) -> Optional[str]:
    """Return a strict thematic cluster for event themes that must not broaden."""
    normalized_query = _normalize_lookup_text(query)
    if not normalized_query:
        return None
    if re.search(
        r"\b(?:arrai(?:al|ais|s)?|santos populares|marchas populares|festas de lisboa)\b",
        normalized_query,
        flags=re.IGNORECASE,
    ):
        return "santos_populares"
    return None


def _event_matches_strict_theme(event: Dict[str, Any], theme_key: Optional[str]) -> bool:
    """Return whether an event matches a strict thematic event cluster."""
    if not theme_key:
        return True
    searchable = _normalize_lookup_text(_build_event_searchable_text(event))
    if not searchable:
        return False
    if theme_key == "santos_populares":
        return bool(
            re.search(
                r"\b(?:arrai(?:al|ais|s)?|santos populares|marchas populares|"
                r"popular marches|festas de lisboa|av liberdade|avenida da liberdade)\b",
                searchable,
                flags=re.IGNORECASE,
            )
        )
    return True


# ==========================================================================
# Vector Store Connection (Lazy Loading)
# ==========================================================================

_vector_store = None
_vector_store_lock = threading.Lock()
_vector_store_retry_at = 0.0
_VECTOR_STORE_RETRY_SECONDS = 60.0


def _get_vector_store():
    """Open semantic search on demand and retry transient setup failures.

    Returns:
        KnowledgeBase: The vector store instance, or None if unavailable.
    """
    global _vector_store, _vector_store_retry_at

    if _vector_store is not None:
        return _vector_store

    with _vector_store_lock:
        if _vector_store is not None:
            return _vector_store
        if time.monotonic() < _vector_store_retry_at:
            return None
        try:
            from agent.utils.vector_db_release import ensure_vector_db_from_release
            from tools.vector_store import KnowledgeBase

            knowledge_base = KnowledgeBase()
            release_status = ensure_vector_db_from_release()
            if not release_status.ok:
                raise RuntimeError(release_status.message)
            _vector_store = knowledge_base
            logger.info("Vector store ready for semantic search")
        except Exception as exc:
            _vector_store_retry_at = time.monotonic() + _VECTOR_STORE_RETRY_SECONDS
            logger.warning("Vector store unavailable: %s", exc)

    return _vector_store


# Expose initialization for external use (e.g., app startup)
initialize_vector_store = _get_vector_store


# ==========================================================================
# Hybrid Search: VisitLisboa + Dados Abertos
# ==========================================================================

# Keywords that trigger Dados Abertos search (in addition to VisitLisboa)
DADOS_ABERTOS_KEYWORDS = {
    # Shopping & Commerce
    'shopping', 'centro comercial', 'mall', 'mercado', 'feira', 'quiosque', 'loja',
    # Health & Emergency
    'hospital', 'urgência', 'urgencias', 'saude', 'saúde', 'clinica', 'clínica',
    'farmacia', 'farmácia', 'pharmacy', 'pharmacies', 'bombeiros', 'firefighters', 'policia', 'polícia', 'police', 'segurança', 'seguranca',
    # Education
    'escola', 'school', 'schools', 'colegio', 'colégio', 'universidade', 'university', 'faculdade', 'faculty', 'instituto', 'institute', 'creche',
    # Culture (complement)
    'biblioteca', 'library', 'libraries', 'teatro', 'cinema', 'galeria', 'gallery', 'monumento', 'miradouro', 'igreja',
    # Outdoors & Leisure
    'jardim', 'garden', 'gardens', 'parque', 'park', 'parks', 'piscina', 'pool', 'desporto',
    # Services & Amenities
    'wc', 'banheiro', 'sanitário', 'sanitario', 'estacionamento', 'parking',
    'embaixada', 'cemiterio', 'cemitério', 'junta', 'câmara', 'camara',
    # Streets & Locations
    'rua', 'avenida', 'praça', 'praca', 'largo', 'bairro'
}


def _matches_open_data_keyword(query: Optional[str], keyword: str) -> bool:
    """Checks open-data trigger keywords with conservative typo tolerance."""
    normalized_query = _normalize_lookup_text(query)
    normalized_keyword = _normalize_lookup_text(keyword)
    if not normalized_query or not normalized_keyword:
        return False
    if normalized_keyword in normalized_query:
        return True

    query_tokens = _unique_lookup_tokens(normalized_query)
    keyword_tokens = _unique_lookup_tokens(normalized_keyword)
    if not keyword_tokens:
        return False

    if len(keyword_tokens) > 1:
        matched_count, weighted_score = _collect_token_match_stats(keyword_tokens, normalized_query)
        return matched_count == len(keyword_tokens) and weighted_score >= len(keyword_tokens) * 0.92

    keyword_token = keyword_tokens[0]
    if len(keyword_token) <= 4:
        return keyword_token in query_tokens

    return any(
        token[:1] == keyword_token[:1]
        and _token_similarity_score(keyword_token, token) >= 0.84
        for token in query_tokens
    )


def _should_search_dados_abertos(query: Optional[str]) -> bool:
    """
    Checks if query contains keywords that warrant searching Dados Abertos.

    Args:
        query: The search query.

    Returns:
        bool: True if Dados Abertos should be searched.
    """
    if not query:
        return False

    return any(_matches_open_data_keyword(query, keyword) for keyword in DADOS_ABERTOS_KEYWORDS)


def _category_should_suppress_open_data(category: Optional[str], query: Optional[str]) -> bool:
    """Return whether a VisitLisboa category should stay in the tourism catalogue.

    Some terms, such as "loja", can mean a retail shop in a tourism/search
    context or a municipal citizen counter in Lisboa Aberta. When the user or
    agent has already selected a VisitLisboa tourism category, keep the search
    in that catalogue unless the query explicitly targets a municipal service.
    """
    normalized_category = _normalize_place_category_filter(category)
    if normalized_category not in _VISITLISBOA_ONLY_HYBRID_CATEGORIES:
        return False

    normalized_query = _normalize_lookup_text(query)
    if normalized_category == "shopping" and re.search(
        r"\b(?:loja\s+do\s+cidadao|loja\s+de\s+cidadao|citizen\s+shop|citizen\s+service)\b",
        normalized_query,
        flags=re.IGNORECASE,
    ):
        return False

    return True


def _score_open_data_place_match(query: str, name: str, address: str = "") -> float:
    """Scores open-data matches so exact named facilities outrank generic early matches."""
    normalized_query = _normalize_place_hint_text(query)
    name_text = _normalize_place_hint_text(name)
    address_text = _normalize_place_hint_text(address)
    combined_text = f"{name_text} {address_text}".strip()

    tokens = [
        token
        for token in re.findall(r"[a-z0-9]+", normalized_query)
        if len(token) >= 3 and token not in _GENERIC_PLACE_QUERY_TOKENS
    ]

    score = 0.0
    if normalized_query and normalized_query in name_text:
        score += 12.0
    elif normalized_query and normalized_query in combined_text:
        score += 8.0

    phrase_score = _phrase_similarity_score(normalized_query, name_text)
    if phrase_score > 0:
        score += 9.0 * phrase_score

    for token in tokens:
        token_name_score = _best_token_similarity(token, _unique_lookup_tokens(name_text))
        token_address_score = _best_token_similarity(token, _unique_lookup_tokens(address_text))
        token_combined_score = _best_token_similarity(token, _unique_lookup_tokens(combined_text))
        if token_name_score > 0:
            score += 3.0 * token_name_score
        elif token_address_score > 0:
            score += 1.5 * token_address_score
        elif token_combined_score > 0:
            score += 1.0 * token_combined_score

    return score


def _search_dados_abertos_hybrid(query: str, max_results: int = 5) -> List[Dict[str, Any]]:
    """
    Searches Dados Abertos and returns structured results for merging.

    Args:
        query: Search query.
        max_results: Maximum results.

    Returns:
        List of place dictionaries compatible with VisitLisboa format.
    """
    try:
        from tools.dados_abertos import (
            DF_METADATA,
            extract_address,
            extract_coordinates,
            extract_name,
            fetch_geojson_with_retry,
            search_datasets,
        )

        if DF_METADATA.empty:
            return []

        query_lower = query.lower()
        normalized_query = _normalize_place_hint_text(query)
        query_tokens = [t for t in re.findall(r"[a-z0-9]+", normalized_query) if len(t) >= 3]
        found_places = []

        # Keyword mapping (simplified from dados_abertos.py)
        keyword_map = {
            'hospital': ['Hospitais Públicos', 'Hospitais Privados', 'Centros de Saúde'],
            'farmacia': ['Farmácias e Parafarmácias'],
            'escola': ['Escolas Públicas - 1º Ciclo', 'Escolas Públicas - 2º e 3º Ciclo', 'Escolas Públicas - Secundário'],
            'universidade': ['Ensino Superior', 'Faculdades, Escolas e Institutos'],
            'faculdade': ['Ensino Superior', 'Faculdades, Escolas e Institutos'],
            'biblioteca': ['Bibliotecas Arquivos e Centros de Documentação'],
            'jardim': ['Jardins - Parques Urbanos', 'Grandes Parques e Jardins de Lisboa'],
            'parque': ['Grandes Parques e Jardins de Lisboa', 'Parques Infantis'],
            'mercado': ['Mercados', 'Feiras'],
            'centro comercial': ['Centros Comerciais'],
            'shopping': ['Centros Comerciais'],
            'policia': ['Polícia Municipal', 'Polícia de Segurança Pública'],
            'bombeiros': ['Bombeiros'],
            'miradouro': ['Miradouros'],
            'estacionamento': ['Parques de estacionamento na via pública'],
            'wc': ['Instalações Sanitárias'],
            'piscina': ['Instalações Desportivas'],
        }

        # Find matching datasets
        potential_datasets = []
        for key, titles in keyword_map.items():
            if key in query_lower:
                for title in titles:
                    matches = DF_METADATA[DF_METADATA['title'] == title]
                    for _, row in matches.iterrows():
                        if row.get('stable_url') and row.get('stable_url') != "N/A":
                            potential_datasets.append(row)

        # Also do keyword search
        tokens = [w for w in query_lower.split() if len(w) > 3]
        for token in tokens:
            matches = search_datasets(token)
            for _, row in matches.head(3).iterrows():
                if row.get('stable_url') and row.get('stable_url') != "N/A":
                    potential_datasets.append(row)

        # Deduplicate
        seen_urls = set()
        unique_datasets = []
        for ds in potential_datasets:
            url = ds.get('stable_url')
            if url not in seen_urls:
                seen_urls.add(url)
                unique_datasets.append(ds)

        # Fetch and search (limit to 3 datasets for speed)
        for dataset in unique_datasets[:3]:
            title = dataset.get('title', 'Unknown')
            url = dataset.get('stable_url')

            if not url:
                continue

            # Skip large/irrelevant datasets
            if any(x in title.lower() for x in ['limites', 'rede viária', 'carta', 'zonamento']):
                continue

            data = fetch_geojson_with_retry(url)
            if not data:
                continue

            features = data.get('features', [])
            for feature in features[:200]:  # Limit per dataset while allowing better ranking
                properties = feature.get('properties', {})
                name = extract_name(properties)

                if name == "N/A":
                    continue

                # Check match
                address = extract_address(properties)
                match_score = _score_open_data_place_match(query, name, address)

                if match_score > 0 or any(t in _normalize_place_hint_text(name) for t in query_tokens):
                    coords = extract_coordinates(feature.get('geometry', {}))

                    found_places.append({
                        'title': name,
                        # User-facing label uses the real public portal name ("Lisboa
                        # Aberta") instead of internal "Open Data" jargon. The
                        # "Lisboa Aberta:" prefix is still detected by
                        # _build_places_source_line for correct source attribution.
                        'category': f"Lisboa Aberta: {title}",
                        'location': address if address != "N/A" else "Lisboa",
                        'short_description': f"From Lisboa Aberta dataset: {title}",
                        'url': None,
                        'lat': coords[0] if coords else None,
                        'lon': coords[1] if coords else None,
                        'source': 'dados_abertos',
                        '_match_score': match_score,
                    })

        # Rank and deduplicate by title, keeping the strongest match
        found_places.sort(key=lambda item: item.get('_match_score', 0), reverse=True)
        unique = {}
        for p in found_places:
            existing = unique.get(p['title'])
            if existing is None or p.get('_match_score', 0) > existing.get('_match_score', 0):
                unique[p['title']] = p

        ranked_results = list(unique.values())[:max_results]
        for item in ranked_results:
            item.pop('_match_score', None)

        return ranked_results

    except Exception as e:
        logger.warning(f"Dados Abertos hybrid search failed: {e}")
        return []


# ==========================================================================
# Fallback: Direct JSON Loading
# ==========================================================================

def _load_events_json() -> List[Dict[str, Any]]:
    """Loads events directly from JSON as fallback."""
    try:
        with open(Config.PATH_VISIT_LISBOA_EVENTS, 'r', encoding='utf-8') as f:
            return json.load(f)
    except (OSError, ValueError) as exc:
        logger.error("VisitLisboa events catalogue could not be read: %s", exc)
        return []


def _load_places_json() -> List[Dict[str, Any]]:
    """Loads places directly from JSON as fallback."""
    try:
        with open(Config.PATH_VISIT_LISBOA_PLACES, 'r', encoding='utf-8') as f:
            return json.load(f)
    except (OSError, ValueError) as exc:
        logger.error("VisitLisboa places catalogue could not be read: %s", exc)
        return []


# Cached places data for enrichment lookup
_places_cache: Optional[Dict[str, Dict]] = None
_places_cache_lock = threading.Lock()


def _get_place_by_url(url: str) -> Optional[Dict[str, Any]]:
    """
    Looks up full place data from JSON by URL.
    Uses caching to avoid repeated file reads.

    Args:
        url: The VisitLisboa URL of the place.

    Returns:
        Full place dictionary or None if not found.
    """
    global _places_cache

    if _places_cache is None:
        with _places_cache_lock:
            if _places_cache is None:
                places = _load_places_json()
                if not places:
                    # An unreadable catalogue is tried again, not cached as empty.
                    return None
                _places_cache = {p.get('url', ''): p for p in places if p.get('url')}

    return _places_cache.get(url)


# ==========================================================================
# Helper Functions
# ==========================================================================

_PLACE_CATEGORY_ALIASES = {
    "museums & monuments": {
        "museums & monuments", "museum", "museums", "monument", "monuments",
        "museu", "museus", "monumento", "monumentos", "monastery", "castle",
        "palace", "church",
    },
    "restaurants": {"restaurant", "restaurants", "restaurante", "restaurantes", "food", "dining", "gastronomy", "gastronomia"},
    "hotels": {
        "hotel", "hotels", "hoteis", "hotéis", "guest house", "guest houses",
        "apartments", "accommodation", "lodging", "stay", "alojamento",
        "alojamentos", "hostel", "hostels", "pousada", "pousadas",
    },
    "view points": {"view point", "view points", "viewpoint", "viewpoints", "miradouro", "miradouros"},
    "parks & gardens": {"park", "parks", "garden", "gardens", "parque", "parques", "jardim", "jardins", "nature"},
    "shopping": {
        "shopping", "shop", "shops", "store", "stores", "loja", "lojas",
        "compras", "centro comercial", "centros comerciais", "mall", "malls",
    },
    "tourist offices": {"tourist office", "tourist offices", "posto de turismo", "postos de turismo", "tourism info"},
    "tejo cruises": {"tejo cruises", "cruise", "cruises", "cruzeiro", "cruzeiros", "tejo", "tagus"},
    "beaches": {"beach", "beaches", "praia", "praias", "surf"},
    "fado": {"fado"},
    "nightlife": {"nightlife", "vida noturna", "vida nocturna", "bar", "bars"},
    "sports": {"sport", "sports", "desporto", "desportos", "running", "corrida", "surf"},
    "golf": {"golf", "golfe", "campo de golfe", "campos de golfe"},
    "running": {"running", "corrida"},
    "water sports": {"water sports", "desportos aquaticos", "desportos aquáticos", "surf"},
    "tours": {"tour", "tours", "trip", "trips", "visita", "visitas", "experiência", "experiencias", "experiências"},
}

_PLACE_CATEGORY_ITEM_MATCHES = {
    "museums & monuments": {"museums & monuments", "museums", "monuments"},
    "restaurants": {"restaurant", "restaurants", "restaurants & cafes", "coffee shop"},
    "hotels": {
        "hotel", "apartments & hotel apartments", "local & rural accommodation",
        "guest houses", "hostels", "pousadas", "camping",
    },
    "view points": {"view points"},
    "parks & gardens": {"parks & gardens", "gardens & parks", "nature", "natural reserves"},
    "shopping": {"shopping"},
    "tourist offices": {"tourist offices"},
    "tejo cruises": {"tejo cruises", "traditional boats", "nautical tours & others", "marinas & ports"},
    "beaches": {"beaches", "surf spots", "national surf reserve"},
    "fado": {"fado"},
    "nightlife": {"bars & nightlife", "fado"},
    "sports": {
        "other sports", "running", "water sports", "surf spots", "national surf reserve",
        "golf", "18 holes", "9 holes", "golfs links & sea view",
    },
    "golf": {"golf", "18 holes", "9 holes", "golfs links & sea view"},
    "running": {"running"},
    "water sports": {"water sports", "surf spots", "national surf reserve"},
    "tours": {
        "tours", "sightseeing tours", "private tours", "nature & adventure tours",
        "cultural centres & trips", "only in lisbon", "attractions",
        "culture, art & architecture",
    },
}

_PLACE_CATEGORY_QUERY_TOKENS = {
    "accommodation", "alojamento", "alojamentos", "apartamento", "apartamentos",
    "bar", "bars", "beach", "beaches", "centro", "centros", "comercial",
    "comerciais", "compras", "corrida", "cruise", "cruises", "cruzeiro",
    "cruzeiros", "desporto", "desportos", "fado", "golf", "golfe", "guest",
    "hotel", "hotels", "hoteis", "hostel", "hostels", "loja", "lojas",
    "mall", "malls", "nightlife", "pousada", "pousadas", "praia", "praias",
    "running", "shop", "shopping", "shops", "sport", "sports", "surf",
    "tagus", "tejo", "tour", "tours",
}

_GENERIC_PLACE_QUERY_TOKENS = {
    "best", "good", "top", "lisbon", "lisboa", "place", "places", "attraction",
    "attractions", "nearby", "today", "see", "visit", "thing", "things", "related",
    "wheelchair", "accessible", "accessibility", "stepfree", "step", "mobility",
    "what", "where", "which", "when", "are", "the", "and", "for", "with",
    "from", "that", "this", "these", "those", "into", "about", "around",
    "tell", "details", "detail", "information", "info", "more", "please",
    "museum", "museums", "museu", "museus", "monument", "monuments",
    "monumento", "monumentos", "open", "opened", "closed", "like",
    "imperdiveis", "imperdíveis", "primeira", "first", "time", "trip",
    "visitor", "visitors", "visita", "visiting", "must", "mustsee",
    "cultural", "culture", "cultura", "stop", "paragem", "gallery", "galleries",
    "galeria", "galerias", "viewpoint", "viewpoints", "near", "area", "zona",
    "relaxed", "calm", "evening", "noite", "saldanha", "transport", "public", "real",
    # Portuguese conversational & filler terms
    "quero", "saber", "obter", "sobre", "encontrar", "sugerir", "recomendar",
    "mostrar", "ver", "ir", "gostaria", "estou", "procurar", "algum", "alguma",
    "alguns", "algumas", "quais", "como", "onde", "quem", "esta", "está", "este",
    "aquilo", "isto", "uma", "um", "uns", "umas", "ao", "do", "da", "dos", "das",
    "no", "na", "nos", "nas", "pelo", "pela", "pelos", "pelas",
    # English conversational & filler terms
    "want", "know", "get", "find", "suggest", "recommend", "show", "go",
    "would", "looking", "some", "any", "at", "in", "on", "of", "to",
    # Temporal & timing terms
    "tomorrow", "tonight", "now", "hoje", "amanhã", "amanha", "agora", "tarde",
    "manhã", "manha", "fim-de-semana", "fim de semana", "weekend", "morning",
    "afternoon",
    "que", "posso", "podemos", "pode", "podes", "visitar", "can", "could",
    "miradouro", "miradouros", "ha", "há", "there",
}

_SPECIFIC_PLACE_LOOKUP_TYPE_TOKENS = {
    "museum", "museums", "museu", "museus",
    "monument", "monuments", "monumento", "monumentos",
}

# A requested day ("MAAT monday") selects the hours shown, not the place.
_SPECIFIC_PLACE_LOOKUP_NOISE_TOKENS = (_GENERIC_PLACE_QUERY_TOKENS - _SPECIFIC_PLACE_LOOKUP_TYPE_TOKENS) | {
    "monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday",
}

_VISITLISBOA_ONLY_HYBRID_CATEGORIES = {
    "museums & monuments", "restaurants", "hotels", "view points", "tours",
    "shopping", "tourist offices", "tejo cruises", "beaches", "fado", "nightlife",
    "sports", "golf", "running", "water sports",
}
_BROAD_PLACE_LOOKUP_CONNECTORS = {
    "in", "near", "with", "around", "for", "by", "at",
    "em", "perto", "com", "para", "por", "junto",
}
_PLACE_LOOKUP_COMMAND_TOKENS = {
    "show", "me", "find", "give", "list", "recommend", "suggest",
    "mostra", "mostre", "encontra", "lista", "recomenda", "sugere",
    "one", "two", "three", "four", "five", "um", "uma", "dois", "duas", "tres", "três", "quatro", "cinco",
}
_KNOWN_PLACE_LOCATION_HINTS = {
    "belem", "alfama", "chiado", "baixa", "rossio", "oriente", "expo",
    "ajuda", "alcantara", "estrela", "graca", "mouraria", "restelo",
    "beato", "cascais", "sintra", "campo", "sodre", "principe",
    "centro", "central", "almada", "setubal", "oeiras", "amadora",
    "loures", "odivelas", "montijo", "seixal", "sesimbra", "barreiro",
    "mafra", "estoril", "carcavelos",
}
_EXPLICIT_MUSEUM_MARKERS = {
    "museum", "museu", "maat", "mude", "gulbenkian", "berardo", "mac/ccb", "macccb",
}
_NON_MUSEUM_MONUMENT_MARKERS = {
    "monument", "monastery", "castle", "palace", "church", "tower", "cemetery", "aqueduct",
    "planetarium", "planetario", "planetário",
    "monumento", "mosteiro", "castelo", "palacio", "igreja", "torre", "cemiterio", "aqueduto",
}
_PUBLIC_SERVICE_FOCUS_TERMS = {
    "hospital": {"hospital", "hospitals", "urgencia", "urgencias", "urgência", "urgências"},
    "pharmacy": {"pharmacy", "pharmacies", "farmacia", "farmacias", "farmácia", "farmácias", "parafarmacia", "parafarmácia"},
    "school": {"school", "schools", "escola", "escolas", "college", "colegio", "colégio"},
    "university": {"university", "universities", "universidade", "universidades", "faculty", "faculdade", "instituto", "institute"},
    "library": {"library", "libraries", "biblioteca", "bibliotecas"},
    "police": {"police", "policia", "polícia"},
    "firefighters": {"fire", "firefighters", "firefighter", "bombeiro", "bombeiros"},
    "parking": {"parking", "estacionamento", "parque de estacionamento", "car park"},
    "market": {"market", "markets", "mercado", "mercados", "feira", "feiras"},
    "garden": {"garden", "gardens", "jardim", "jardins", "park", "parks", "parque", "parques"},
    "wc": {"wc", "toilet", "toilets", "sanitario", "sanitários", "sanitário", "restroom"},
    "embassy": {"embassy", "embassies", "embaixada", "embaixadas"},
}
_OUTSIDE_LISBON_CITY_MARKERS = {
    "cascais", "sintra", "almada", "setubal", "setúbal", "oeiras", "amadora",
    "loures", "odivelas", "montijo", "seixal", "sesimbra", "barreiro", "mafra",
    "ericeira", "estoril", "carcavelos", "alcochete", "moita", "palmela", "vila franca", "vila franca de xira",
    "santa iria", "azóia", "azoia", "entroncamento", "alcobaca", "alcobaça",
    "batalha", "fatima", "fátima", "obidos", "óbidos", "tomar", "porto",
    "coimbra", "aveiro", "braga", "evora", "évora",
}


def _normalize_place_hint_text(text: Optional[str]) -> str:
    """Normalizes text for location-hint comparisons (cached for hashable inputs)."""
    try:
        return _normalize_place_hint_text_cached(text)
    except TypeError:
        return _normalize_place_hint_text_uncached(text)


@lru_cache(maxsize=16384)
def _normalize_place_hint_text_cached(text: Optional[str]) -> str:
    """Cached form of :func:`_normalize_place_hint_text`."""
    return _normalize_place_hint_text_uncached(text)


def _normalize_place_hint_text_uncached(text: Optional[str]) -> str:
    """Accent-free lower-case text for location-hint comparisons."""
    normalized = unicodedata.normalize("NFKD", text or "")
    normalized = "".join(c for c in normalized if not unicodedata.combining(c))
    return normalized.lower()


def _extract_place_location_hints(query: Optional[str]) -> List[str]:
    """Extracts known Lisbon area hints from the user query."""
    normalized_query = _normalize_place_hint_text(query)
    tokens = re.findall(r"[a-z0-9]+", normalized_query)
    return [token for token in tokens if token in _KNOWN_PLACE_LOCATION_HINTS]


def _build_explicit_location_no_results_message(area_label: str, category: Optional[str], language: str) -> str:
    """Build an honest no-result message for explicit AML municipality filters."""
    restaurant_request = "restaurant" in _normalize_place_hint_text(category)
    if language == "pt":
        heading = "### 🍽️ **Restaurantes**" if restaurant_request else "### 🏛️ **Locais e atrações**"
        noun = "restaurantes" if restaurant_request else "locais da categoria pedida"
        return (
            f"{heading}\n\n"
            f"✅ **Resposta direta:** não encontrei {noun} em **{area_label.title()}** "
            "nos dados VisitLisboa/Lisboa Aberta disponíveis.\n\n"
            "---\n\n"
            "⚠️ **Limitação dos dados:** evito substituir essa zona por resultados de Lisboa "
            "quando pediste explicitamente outro município da AML."
        )
    heading = "### 🍽️ **Restaurants**" if restaurant_request else "### 🏛️ **Places and Attractions**"
    noun = "restaurants" if restaurant_request else "places in the requested category"
    return (
        f"{heading}\n\n"
        f"✅ **Direct answer:** I did not find {noun} in **{area_label.title()}** "
        "in the available VisitLisboa/Open Data records.\n\n"
        "---\n\n"
        "⚠️ **Data limitation:** I avoid replacing that area with Lisbon-city results "
        "when you explicitly asked for another AML municipality."
    )


def _matches_place_location_hints(text: str, location_hints: List[str]) -> bool:
    """Checks whether candidate text matches requested neighborhood/location hints."""
    if not location_hints:
        return True

    normalized_text = _normalize_place_hint_text(text)
    area_markers = {
        "belem": (
            "belem", "jeronimos", "torre de belem", "padrao dos descobrimentos",
            "descobrimentos", "palacio de belem", "centro cultural de belem", "ccb",
            "praca do imperio", "praca afonso de albuquerque", "avenida de brasilia",
            "av brasilia", "avenida da india", "av da india", "museu dos coches",
            "national coach museum", "maat",
        ),
        "baixa": (
            "baixa", "rossio", "figueira", "restauradores", "comercio",
            "rua augusta", "rua do ouro", "rua da prata", "douradores",
            "correeiros", "fanqueiros", "conceicao", "santa justa",
        ),
        "chiado": (
            "chiado", "garrett", "camoes", "camões", "trindade", "carmo",
            "misericordia", "misericórdia", "alecrim", "largo do chiado",
        ),
        "centro": (
            "baixa", "chiado", "rossio", "restauradores", "alfama", "mouraria",
            "carmo", "se", "catedral", "rua augusta", "prata", "conceicao",
            "santa justa", "martim moniz", "figueira", "pombal", "liberdade",
        ),
        "central": (
            "baixa", "chiado", "rossio", "restauradores", "alfama", "mouraria",
            "carmo", "se", "catedral", "rua augusta", "prata", "conceicao",
            "santa justa", "martim moniz", "figueira", "pombal", "liberdade",
        ),
    }
    for hint in location_hints:
        if hint in normalized_text:
            return True
        if any(marker in normalized_text for marker in area_markers.get(hint, ())):
            return True
    return False


def _extract_place_proximity_reference(query: Optional[str]) -> str:
    """Extract a free-form reference point from a proximity place query."""
    normalized_query = re.sub(r"\s+", " ", str(query or "")).strip()
    if not normalized_query:
        return ""

    proximity_re = re.compile(
        r"(?i)\b(?:"
        r"perto\s+d[aeo]s?|perto\s+de|junto\s+a(?:o|a|os|as)?|"
        r"ao\s+p[eé]\s+d[aeo]s?|na\s+zona\s+d[aeo]s?|à\s+volta\s+d[aeo]s?|a\s+volta\s+d[aeo]s?|"
        r"near|nearby|around|close\s+to|next\s+to|in\s+the\s+area\s+of"
        r")\s+(?P<reference>[^,.;?!]+)"
    )
    match = proximity_re.search(normalized_query)
    if not match:
        return ""

    reference = match.group("reference").strip(" :;-")
    reference = re.split(
        r"(?i)\b(?:"
        r"com|with|barat[oa]s?|cheap|abert[oa]s?|open|morada|address|website|site|"
        r"pre[cç]o|price|bilhetes?|tickets?|hor[aá]rio|hours|categoria|category|"
        r"que|which|e\s+(?:d[áa]?-?me|mostra|lista)|and\s+(?:show|list|give)"
        r")\b",
        reference,
        maxsplit=1,
    )[0]
    return reference.strip(" :;-")


def _query_topic_without_proximity_reference(query: Optional[str]) -> str:
    """Return a proximity query without its "near <place>" clause.

    Place names carry words such as "Parque" (Parque das Nações) or "Jardim"
    that would otherwise read as a request for parks or public services.
    """
    text = re.sub(r"\s+", " ", str(query or "")).strip()
    reference = _extract_place_proximity_reference(text)
    if not reference:
        return text
    stripped = re.sub(
        r"(?i)\b(?:perto\s+d[aeo]s?|perto\s+de|junto\s+a(?:o|a|os|as)?|ao\s+p[eé]\s+d[aeo]s?|na\s+zona\s+d[aeo]s?|"
        r"à\s+volta\s+d[aeo]s?|a\s+volta\s+d[aeo]s?|near|nearby|around|close\s+to|next\s+to|in\s+the\s+area\s+of)\s+"
        + re.escape(reference),
        " ",
        text,
    )
    return re.sub(r"\s+", " ", stripped).strip() or text


def _is_broad_linear_proximity_reference(reference: str) -> bool:
    """Return whether a proximity anchor is too broad for point-distance ranking."""
    normalized = _normalize_place_hint_text(str(reference or "")).lower()
    normalized = re.sub(r"\s+", " ", normalized).strip()
    if not normalized:
        return False

    return bool(
        re.search(
            r"\b(?:tagus|tejo|rio\s+tejo|tagus\s+river|riverfront|riverside|"
            r"waterfront|estuary|estuario|frente\s+ribeirinha|margem\s+do\s+tejo)\b",
            normalized,
        )
    )


def _place_result_stored_coordinates(result: Dict[str, Any]) -> Tuple[float, float] | None:
    """Return coordinates already present in a result or its full catalogue row."""
    for source in (result, _place_result_full_data(result)):
        if not isinstance(source, dict):
            continue
        lat = source.get("lat") or source.get("latitude")
        lon = source.get("lon") or source.get("longitude")
        try:
            if lat is not None and lon is not None:
                return float(lat), float(lon)
        except (TypeError, ValueError):
            continue
    return None


def _place_result_postal_centroid(result: Dict[str, Any]) -> Tuple[float, float] | None:
    """Return an approximate Lisbon postal-zone centroid for fast proximity ranking."""
    text = _join_user_facing_parts(
        [
            result.get("location", ""),
            result.get("address", ""),
            (_place_result_full_data(result) or {}).get("location", ""),
            (_place_result_full_data(result) or {}).get("address", ""),
        ]
    )
    postal_match = re.search(r"\b(?P<prefix>\d{4})-\d{3}\b", text)
    if not postal_match:
        return None
    return _LISBON_POSTAL_PREFIX_COORDS.get(postal_match.group("prefix"))


def _place_result_coordinates_for_proximity(result: Dict[str, Any]) -> Tuple[float, float, bool] | None:
    """Return fast coordinates for proximity ranking.

    The boolean flag is true when the coordinate is an approximate postal-zone
    centroid rather than a precise venue coordinate.
    """
    exact_coordinates = _place_result_stored_coordinates(result)
    if exact_coordinates:
        return exact_coordinates[0], exact_coordinates[1], False
    catalogue_url = result.get("url") or (_place_result_full_data(result) or {}).get("url")
    geocoded_coordinates = lookup_place_coordinates(catalogue_url)
    if geocoded_coordinates:
        return geocoded_coordinates[0], geocoded_coordinates[1], False
    approximate_coordinates = _place_result_postal_centroid(result)
    if approximate_coordinates:
        return approximate_coordinates[0], approximate_coordinates[1], True
    return None


# Bilingual term groups for the topic of a proximity query ("pastry shops
# near Belém"). A place that shows a group's term in its title, category, or
# description answers the topic; a nearer place that does not should not
# outrank it. Terms are accent-free and matched as word prefixes; a trailing
# space closes a short term ("park " is not "parking").
_PROXIMITY_TOPIC_GROUPS: Dict[str, Tuple[str, ...]] = {
    "pastry": ("pastry", "pastries", "pastelaria", "pasteis", "pastel de nata", "nata", "confeitaria", "bakery", "padaria", "docaria", "cake", "bolo"),
    "cafe": ("cafe", "coffee", "cafetaria", "pastelaria", "tea house", "salao de cha"),
    "viewpoint": ("miradouro", "viewpoint", "view point", "panoramic", "panoramica"),
    "garden": ("jardim", "jardins", "garden", "parque", "park ", "parks", "tapada", "mata "),
    "museum": ("museu", "museum", "galeria", "gallery", "ciencia viva"),
    "monument": ("palacio", "palace", "castelo", "castle", "mosteiro", "monastery", "convento", "convent", "igreja", "church", "cathedral", "torre", "tower", "quinta", "monumento", "monument", "forte", "fortress", "aqueduto", "aqueduct", "historic", "historico"),
    "music": ("fado", "live music", "musica ao vivo", "live entertainment", "concert", "concerto", "jazz"),
    "bar": ("bar ", "bars", "cocktail", "rooftop", "pub ", "wine bar"),
    "bookshop": ("livraria", "bookshop", "bookstore", "livros", "books", "alfarrabista"),
    "market": ("mercado", "market", "feira"),
    "beach": ("praia", "beach"),
    "restaurant": ("restaurante", "restaurant", "tasca", "taberna", "cervejaria", "marisqueira", "bistro"),
    "children": ("children", "kid", "famil", "crianca", "infantil", "aquarium", "oceanario", "zoo", "interactive", "interativ"),
}
# Broad "attractions / places to visit" topics prefer sights over shops and
# restaurants that happen to be nearer.
_PROXIMITY_SIGHTS_TOPIC_RE = re.compile(
    r"\b(?:attraction|atrac|atracoes|places to visit|locais a visitar|sights|sightseeing|what to see|o que ver|pontos de interesse)"
)
_PROXIMITY_SEA_TOPIC_RE = re.compile(
    r"\b(?:by the sea|seaside|sea view|ocean view|river view|beira.mar|junto ao mar|vista (?:de )?(?:mar|rio))"
)
_PROXIMITY_SEA_TERMS: Tuple[str, ...] = (
    "sea or river view", "sea view", "river view", "vista mar", "vista rio", "beira-mar", "beira mar", "oceano", "praia", "beach", "marina",
)
_PROXIMITY_SIGHT_TERMS: Tuple[str, ...] = (
    "museu", "museum", "monument", "palacio", "palace", "castelo", "castle", "igreja", "church", "mosteiro",
    "monastery", "convento", "convent", "torre", "tower", "forte", "fort", "farol", "lighthouse", "cidadela",
    "citadel", "miradouro", "viewpoint", "praia", "beach", "jardim", "garden", "parque", "park", "aquarium",
    "oceanario", "pavilion", "pavilhao", "marina", "galeria", "gallery", "boca do inferno",
)


def _proximity_topic_groups(query: Optional[str], reference: str) -> List[Tuple[str, ...]]:
    """Return the term groups that the topic of a proximity query asks for."""
    topic = _normalize_lookup_text(str(query or ""))
    reference_key = _normalize_lookup_text(reference)
    if reference_key:
        topic = topic.replace(reference_key, " ")
    # "Where to park" asks for parking, not for a park.
    topic = re.sub(r"\b(?:to|can i|could i|i can|we can) park\b", " ", topic)
    topic = f" {topic} "
    groups = [
        terms for terms in _PROXIMITY_TOPIC_GROUPS.values()
        if any(re.search(rf"\b{re.escape(term)}", topic) for term in terms)
    ]
    if _PROXIMITY_SIGHTS_TOPIC_RE.search(topic):
        groups.append(_PROXIMITY_SIGHT_TERMS)
    if _PROXIMITY_SEA_TOPIC_RE.search(topic):
        groups.append(_PROXIMITY_SEA_TERMS)
    return groups


def _proximity_topic_relevance(result: Dict[str, Any], groups: List[Tuple[str, ...]], reference_key: str = "") -> float:
    """Score how well a place answers the topic groups (title hits weigh most)."""
    if not groups:
        return 0.0
    full_data = _place_result_full_data(result) or {}
    title = f" {_normalize_lookup_text(str(result.get('title') or ''))} "
    body = " ".join(
        str(value or "")
        for value in (
            result.get("category"),
            result.get("short_description"),
            full_data.get("short_description"),
            full_data.get("features") if isinstance(full_data.get("features"), str) else " ".join(map(str, full_data.get("features") or [])),
        )
    )
    body = f" {_normalize_lookup_text(body)} "
    if reference_key:
        title = title.replace(reference_key, " ")
        body = body.replace(reference_key, " ")
    score = 0.0
    for terms in groups:
        if any(re.search(rf"\b{re.escape(term)}", title) for term in terms):
            score += 0.30
        elif any(re.search(rf"\b{re.escape(term)}", body) for term in terms):
            score += 0.15
    return score


_ACCOMMODATION_QUERY_RE = re.compile(
    r"\b(?:hotel|hoteis|hostel|alojamento|accommodation|guest house|apartment|apartamento|camping|campismo|pousada|stay|dormir)"
)


def _catalogue_reference_location(reference: str) -> Optional[Dict[str, Any]]:
    """Return the stored coordinates of the catalogue place a reference names."""
    reference_tokens = [token for token in _extract_lookup_tokens(reference) if len(token) >= 4]
    if not reference_tokens:
        return None
    best: Tuple[float, Optional[Dict[str, Any]]] = (0.0, None)
    for item in _load_places_json():
        title_key = _normalize_lookup_text(str(item.get("title") or ""))
        if not any(token in title_key for token in reference_tokens):
            continue
        score = _score_specific_place_lookup_match(item, reference)
        if score > best[0]:
            best = (score, item)
    score, item = best
    if item is None or not _is_strong_specific_place_match(score, reference):
        return None
    coordinates = lookup_place_coordinates(item.get("url"))
    if not coordinates:
        return None
    return {"lat": coordinates[0], "lon": coordinates[1], "display_name": item.get("title") or reference}


def _proximity_distance_penalty(distance_km: float) -> float:
    """Penalty that keeps nearby places first and pushes far ones out quickly."""
    return 0.08 * distance_km + 0.25 * max(0.0, distance_km - 1.5) + 0.30 * max(0.0, distance_km - 4.0)


def _rank_place_results_by_proximity(
    results: List[Dict[str, Any]],
    query: Optional[str],
) -> Tuple[List[Dict[str, Any]], str]:
    """Rank place results by topic relevance and distance for a "near X" query.

    Pure distance would list the nearest restaurant for "pastry shops near
    Belém"; places whose title or description answers the topic are
    preferred, and the distance penalty keeps the list local.
    """
    reference = _extract_place_proximity_reference(query)
    if not reference or not results:
        return results, ""
    if _is_broad_linear_proximity_reference(reference):
        return results, ""
    # "Beaches near Lisbon" names the region, not a point to measure from.
    if _normalize_lookup_text(reference) in {"lisboa", "lisbon", "lisbonne", "lissabon", "lisboa e arredores", "lisbon area"}:
        return results, ""

    try:
        from tools.location_resolver import resolve_location_query
        from tools.utils import haversine_distance

        reference_location = resolve_location_query(reference, prefer_city=True, allow_aml=True)
    except Exception as exc:
        logger.info("Could not resolve proximity reference '%s': %s", reference, exc)
        reference_location = None
    if not reference_location or reference_location.get("lat") is None or reference_location.get("lon") is None:
        # A landmark from the catalogue ("near Jerónimos Monastery") has stored coordinates.
        reference_location = _catalogue_reference_location(reference)
    if not reference_location:
        return results, ""

    try:
        ref_lat = float(reference_location["lat"])
        ref_lon = float(reference_location["lon"])
    except (KeyError, TypeError, ValueError):
        return results, ""

    candidate_results = results[:MAX_PROXIMITY_RANK_CANDIDATES]
    deferred_results = results[MAX_PROXIMITY_RANK_CANDIDATES:]
    topic_groups = _proximity_topic_groups(query, reference)
    wants_accommodation = bool(_ACCOMMODATION_QUERY_RE.search(_normalize_lookup_text(query)))
    reference_key = _normalize_lookup_text(reference)
    ranked: List[Tuple[float, float, int, float, Dict[str, Any]]] = []
    unresolved: List[Tuple[int, Dict[str, Any]]] = []
    for index, result in enumerate(candidate_results):
        if not wants_accommodation and _is_proximity_excluded_category(str(result.get("category") or "")):
            continue
        coordinates = _place_result_coordinates_for_proximity(result)
        if not coordinates:
            # Unknown location: keep it only when its address names the reference area.
            location_key = _normalize_lookup_text(f"{result.get('title', '')} {result.get('location', '')}")
            if reference_key and reference_key in location_key:
                unresolved.append((index, result))
            continue
        distance_km = haversine_distance(ref_lat, ref_lon, coordinates[0], coordinates[1])
        enriched = dict(result)
        enriched["_distance_km"] = distance_km
        enriched["_distance_reference"] = reference_location.get("display_name") or reference
        enriched["_distance_approximate"] = coordinates[2]
        relevance = _proximity_topic_relevance(result, topic_groups, reference_key)
        score = relevance - _proximity_distance_penalty(distance_km)
        ranked.append((-score, distance_km, index, relevance, enriched))

    if not ranked:
        return results, ""

    ranked.sort(key=lambda item: (item[0], item[1], item[2]))
    # A "near X" answer lists nearby places only; the far ones stay out unless
    # nothing is near. Towns outside Lisbon spread their sights wider.
    limit_km = 5.0 if _query_explicitly_mentions_outside_lisbon(reference) else 3.0
    nearby = [item for item in ranked if item[1] <= limit_km]
    topical = [item for item in ranked if item[3] > 0]
    if topical:
        # Places that answer the topic come first; when none is near
        # ("viewpoints near Campo Grande"), the nearest ones that do.
        by_distance = sorted(topical, key=lambda item: item[1])
        topical_nearby = (
            [item for item in topical if item[1] <= limit_km]
            or [item for item in by_distance if item[1] <= 3 * limit_km]
            # "Beaches near Lisbon": the nearest ones, however far.
            or by_distance
        )
        ranked = topical_nearby + [item for item in nearby if item[3] <= 0]
    elif nearby:
        ranked = nearby
    sorted_results = [item[4] for item in ranked] + [item[1] for item in unresolved] + deferred_results
    return sorted_results, str(reference_location.get("display_name") or reference)


def _rank_top_attractions_near_reference(results: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Rank "top attractions near X" results by prominence, then by distance.

    "Top attractions near Belém" asks for the area's landmarks (Jerónimos,
    Torre de Belém), not for whatever is nearest to the area's centre. The
    distance penalty still keeps the list local.

    Args:
        results: Proximity-ranked results carrying ``_distance_km``.

    Returns:
        The located results by prominence minus distance penalty, followed by
        the results without a location in their original order.
    """
    located = [result for result in results if result.get("_distance_km") is not None]
    unlocated = [result for result in results if result.get("_distance_km") is None]
    return sorted(
        located,
        key=lambda result: (
            _score_ranked_place_result(result, "top_attractions")
            - _proximity_distance_penalty(float(result["_distance_km"]))
        ),
        reverse=True,
    ) + unlocated


def _query_requests_ranked_places(query: Optional[str]) -> bool:
    """Detects broad ranking intents such as 'best museums', 'top places', or 'principais museus'."""
    if _text_contains_fuzzy_term(query, ["best", "top", "recommended", "recommend", "must-see", "must see"]):
        return True
    return bool(
        re.search(
            r"\b(?:principais|melhores|mais\s+(?:importantes|conhecid[oa]s|famos[oa]s|visitad[oa]s|populares)|"
            r"imperd[ií]veis|obrigat[oó]ri[oa]s|main|most\s+(?:famous|popular|important|visited)|famous|popular)\b",
            _normalize_place_hint_text(query or ""),
        )
    )


# A rating from a handful of reviews is weak evidence: blend it with a typical
# rating in proportion to the number of reviews (a Bayesian average).
_RATING_PRIOR_MEAN = 4.2
_RATING_PRIOR_REVIEWS = 100.0


def _bayesian_rating(rating: float, reviews: float) -> float:
    """Return the rating shrunk towards a typical rating when it has few reviews."""
    if not rating:
        return 0.0
    weight = max(reviews, 0.0) / (max(reviews, 0.0) + _RATING_PRIOR_REVIEWS)
    return weight * rating + (1.0 - weight) * _RATING_PRIOR_MEAN


_PROMINENT_MUSEUM_MARKER_WEIGHTS: Tuple[Tuple[str, float], ...] = (
    ("gulbenkian", 0.52),
    ("maat", 0.42),
    ("azulejo", 0.38),
    ("arte antiga", 0.36),
    ("ancient art", 0.36),
    ("national coach", 0.30),
    ("coches", 0.30),
    ("maritime", 0.22),
)

_PROMINENT_TOP_ATTRACTION_MARKER_WEIGHTS: Tuple[Tuple[str, float], ...] = (
    ("torre de belem", 0.80),
    ("tower of belem", 0.80),
    ("mosteiro dos jeronimos", 0.78),
    ("jeronimos monastery", 0.78),
    ("castelo de sao jorge", 0.76),
    ("sao jorge castle", 0.76),
    ("padrao dos descobrimentos", 0.64),
    ("monument to the discoveries", 0.64),
    ("praca do comercio", 0.58),
    ("commerce square", 0.58),
    ("se de lisboa", 0.52),
    ("lisbon cathedral", 0.52),
    ("elevador de santa justa", 0.46),
    ("santa justa lift", 0.46),
    ("alfama", 0.42),
    ("oceanario", 0.38),
    ("oceanarium", 0.38),
    ("museu nacional do azulejo", 0.34),
    ("national tile museum", 0.34),
    ("maat", 0.30),
    ("gulbenkian", 0.28),
)


def _coerce_ranking_float(value: Any, default: float = 0.0) -> float:
    """Convert scraped ranking fields to floats without raising on sparse data."""
    try:
        if value is None or value == "":
            return default
        return float(str(value).replace(",", "").strip())
    except (TypeError, ValueError):
        return default


def _score_ranked_place_result(result: Dict[str, Any], query_intent: Optional[str]) -> float:
    """Score broad recommendation results with data-backed popularity signals."""
    full_data = _get_place_by_url(result.get("url", "")) if result.get("url") else None
    title = result.get("title", "")
    category = result.get("category", "")
    description = result.get("short_description", "")
    haystack = _normalize_place_hint_text(
        _join_user_facing_parts(
            [
                title,
                category,
                result.get("url", ""),
                description,
                (full_data or {}).get("short_description", ""),
                (full_data or {}).get("full_description", ""),
            ]
        )
    )

    score = float(result.get("ranking_score") or 0.0)
    if query_intent == "museum_only":
        score *= 0.35
    if query_intent == "top_attractions":
        # Broad "first time/must-see" queries should not be dominated by one
        # vector-search pass over generic words such as museums or palaces.
        score *= 0.25
    tripadvisor = (full_data or {}).get("tripadvisor") or {}
    rating = _coerce_ranking_float(result.get("rating"), default=0.0) or _coerce_ranking_float(
        tripadvisor.get("rating"), default=0.0
    )
    reviews = _coerce_ranking_float(result.get("reviews"), default=0.0) or _coerce_ranking_float(
        tripadvisor.get("reviews_count"), default=0.0
    )
    if rating:
        score += min(0.45, (_bayesian_rating(rating, reviews) / 5.0) * 0.45)
    if reviews:
        score += min(0.42, math.log10(reviews + 1) / 4.5)

    if query_intent == "museum_only" and _is_explicit_museum_candidate(title, result.get("url", ""), haystack):
        score += 0.28
        for marker, weight in _PROMINENT_MUSEUM_MARKER_WEIGHTS:
            if marker in haystack:
                score += weight
                break

    if query_intent == "top_attractions":
        score += _top_attraction_category_bonus(category)
        matched_top_marker = False
        for marker, weight in _PROMINENT_TOP_ATTRACTION_MARKER_WEIGHTS:
            if marker in haystack:
                score += weight
                matched_top_marker = True
                break
        if not matched_top_marker and re.search(r"\b(?:museum|museu|museus)\b", haystack):
            score -= 0.38
        if any(marker in haystack for marker in ("museum of illusions", "estufa fria", "shaare tikvah")):
            score -= 0.22

    if query_intent == "traditional_food":
        if re.search(
            r"\b(?:traditional|tradicional|portuguese|portuguesa|portugues|"
            r"cozinha portuguesa|cozinha tradicional|typical portuguese|"
            r"tipic[ao] portugues[ae]?|t[ií]pic[ao] portugues[ae]?|"
            r"tasca|cervejaria|petiscos)\b",
            haystack,
        ):
            score += 0.55
        if re.search(
            r"\b(?:international|internacional|contemporary|contempor[aâ]neo|"
            r"italian|italiano|japanese|japon[eê]s|sushi|burger|hamburguer|"
            r"steakhouse|fusion)\b",
            haystack,
        ):
            score -= 0.45

    if _is_service_like_place_category(category):
        score -= 0.60
    return score


_RESTAURANT_TRADITIONAL_EVIDENCE_RE = re.compile(
    r"\b(?:traditional|tradicional|portuguese|portuguesa|portugues|"
    r"cozinha portuguesa|cozinha tradicional|typical portuguese|"
    r"tipico portugues|tipica portuguesa|"
    r"tasca|cervejaria|petiscos|marisqueira)\b"
)
_RESTAURANT_NON_TRADITIONAL_EVIDENCE_RE = re.compile(
    r"\b(?:international|internacional|italian|italiano|pizzaria|pizza|"
    r"japanese|japones|sushi|burger|hamburguer|fusion|steakhouse|"
    r"contemporary|contemporaneo|asian|asiatico)\b"
)
_RESTAURANT_ASIAN_EVIDENCE_RE = re.compile(
    r"\b(?:asian|asiatic[oa]s?|asiatico|asiatica|japanese|japones(?:a|as|es)?|"
    r"sushi|chinese|chines(?:a|as|es)?|thai|tailandes(?:a|as|es)?|"
    r"indian|indian[oa]s?|korean|corean[oa]s?|vietnamese|vietnamita|"
    r"ramen|noodles?|dim\s+sum|bao)\b"
)
_RESTAURANT_ACCESSIBILITY_EVIDENCE_RE = re.compile(
    r"\b(?:accessibility|accessible|acessibilidade|acessivel|wheelchair|"
    r"mobilidade reduzida|cadeira de rodas)\b"
)
_RESTAURANT_VEGETARIAN_EVIDENCE_RE = re.compile(
    r"\b(?:vegetarian|vegetarians|vegetariano|vegetarianos|vegetariana|vegetarianas|"
    r"vegan|vegano|veganos|vegana|veganas|plant[-\s]?based|vegetais)\b"
)
_RESTAURANT_LOW_PRICE_EVIDENCE_RE = re.compile(
    r"(?:<\s*20\s*(?:e|€|eur)?|under\s*20|up\s*to\s*20|ate\s*20|"
    r"barato|barata|baixo preco|preco baixo|budget|low price)"
)
_RESTAURANT_MID_PRICE_EVIDENCE_RE = re.compile(
    r"(?:20\s*(?:e|€|eur)?\s*(?:a|to|-)\s*50\s*(?:e|€|eur)?)"
)
_RESTAURANT_HIGH_PRICE_EVIDENCE_RE = re.compile(
    r"(?:>\s*50\s*(?:e|€|eur)?|over\s*50|more than\s*50|acima\s+de\s+50)"
)
_RESTAURANT_SEAFOOD_EVIDENCE_RE = re.compile(
    r"\b(?:seafood|marisco|marisqueira|fish|peixe|sushi)\b"
)


def _infer_restaurant_preference_flags(
    query: Optional[str],
    query_intent: Optional[str],
) -> Dict[str, bool]:
    """Infer restaurant preference constraints explicitly requested by the user."""
    raw_query = str(query or "").lower()
    normalized = _normalize_lookup_text(query)
    if not normalized and query_intent not in {"food", "traditional_food"}:
        return {}

    restaurant_context = query_intent in {"food", "traditional_food"} or bool(
        re.search(
            r"\b(?:restaurant|restaurants|restaurante|restaurantes|"
            r"food|comida|jantar|dinner|almoco|lunch|gastronomy|gastronomia)\b",
            normalized,
        )
    )
    if not restaurant_context:
        return {}

    flags = {
        "traditional": query_intent == "traditional_food" or bool(
            re.search(
                r"\b(?:traditional|tradicional|portuguese|portuguesa|portugues|"
                r"cozinha portuguesa|cozinha tradicional|gastronomia tradicional|"
                r"tipico|tipica|tasca|cervejaria|petiscos)\b",
                normalized,
            )
        ),
        "low_price": bool(
            re.search(
                r"\b(?:preco baixo|baixo preco|barato|barata|economico|economica|"
                r"budget|cheap|low price|low cost|affordable|under 20|ate 20|"
                r"menos de 20|baixo custo)\b|<\s*20",
                normalized,
            )
            or re.search(r"<\s*20|menos\s+de\s+20|under\s+20", raw_query)
        ),
        "accessibility": bool(
            re.search(
                r"\b(?:acessibilidade|acessivel|accessible|accessibility|"
                r"wheelchair|mobilidade reduzida|cadeira de rodas)\b",
                normalized,
            )
        ),
        "vegetarian": bool(
            re.search(
                r"\b(?:vegetarian|vegetarians|vegetariano|vegetarianos|vegetariana|vegetarianas|"
                r"vegan|vegano|veganos|vegana|veganas|plant[-\s]?based|vegetais)\b",
                normalized,
            )
        ),
        "asian": bool(
            re.search(
                r"\b(?:asian|asiatic[oa]s?|asiatico|asiatica|japanese|japones(?:a|as|es)?|"
                r"sushi|chinese|chines(?:a|as|es)?|thai|tailandes(?:a|as|es)?|"
                r"indian|indian[oa]s?|korean|corean[oa]s?|vietnamese|vietnamita|"
                r"ramen|noodles?|dim\s+sum|bao)\b",
                normalized,
            )
        ),
        "no_seafood": bool(
            re.search(
                r"\b(?:sem|without|no|avoid|evitar|excluir|não\s+quero|nao\s+quero)\b"
                r".{0,30}\b(?:marisco|seafood|peixe|fish|sushi|marisqueira)\b",
                normalized,
            )
        ),
        "view": bool(
            re.search(
                r"\b(?:views?|vistas?|panoramic\w*|panoramica|rooftop|terraco panoramico|"
                r"waterfront|riverside|beira[\s-]rio|beira[\s-]mar|junto ao (?:rio|mar|tejo))\b",
                normalized,
            )
        ),
        "terrace": bool(
            re.search(r"\b(?:terrace|terraco|esplanada|outdoor seating|al fresco|ao ar livre)\b", normalized)
        ),
    }
    # Seafood is a wish unless the user excluded it.
    flags["seafood"] = not flags["no_seafood"] and bool(
        re.search(r"\b(?:seafood|marisco|mariscos|marisqueira|peixe|fish|ostras|oysters|bacalhau)\b", normalized)
    )
    return {name: requested for name, requested in flags.items() if requested}


def _restaurant_preference_text(result: Dict[str, Any]) -> str:
    """Build a normalized evidence blob for restaurant preference scoring."""
    full_data = _place_result_full_data(result)
    return _normalize_place_hint_text(
        _join_user_facing_parts(
            [
                result.get("title", ""),
                result.get("category", ""),
                result.get("location", ""),
                result.get("short_description", ""),
                _build_place_searchable_text(full_data) if full_data else "",
            ]
        )
    )


def _score_restaurant_preference_result(
    result: Dict[str, Any],
    preference_flags: Dict[str, bool],
) -> Tuple[float, int, bool]:
    """Score how well a restaurant result satisfies explicit user preferences."""
    evidence_text = _restaurant_preference_text(result)
    lookup_text = _normalize_lookup_text(evidence_text)

    traditional = bool(_RESTAURANT_TRADITIONAL_EVIDENCE_RE.search(lookup_text))
    non_traditional = bool(_RESTAURANT_NON_TRADITIONAL_EVIDENCE_RE.search(lookup_text))
    accessible = bool(_RESTAURANT_ACCESSIBILITY_EVIDENCE_RE.search(lookup_text))
    vegetarian = bool(_RESTAURANT_VEGETARIAN_EVIDENCE_RE.search(lookup_text))
    asian = bool(_RESTAURANT_ASIAN_EVIDENCE_RE.search(lookup_text))
    # Decorative animals (for example a garden pond) are not menu evidence.
    seafood_text = re.sub(
        r"\b(?:pond|aquarium|fish tank|lago|aquario)\b[^.!?\n]{0,80}\b(?:fish|peixes?)\b",
        " ", lookup_text,
    )
    seafood = bool(_RESTAURANT_SEAFOOD_EVIDENCE_RE.search(seafood_text))
    low_price = bool(_RESTAURANT_LOW_PRICE_EVIDENCE_RE.search(evidence_text))
    mid_price = bool(_RESTAURANT_MID_PRICE_EVIDENCE_RE.search(evidence_text))
    high_price = bool(_RESTAURANT_HIGH_PRICE_EVIDENCE_RE.search(evidence_text))

    score = 0.0
    matched_constraints = 0
    hard_negative = False

    if preference_flags.get("traditional"):
        if traditional:
            score += 4.0
            matched_constraints += 1
        elif non_traditional:
            score -= 2.5

    if preference_flags.get("low_price"):
        if low_price:
            score += 3.0
            matched_constraints += 1
        elif high_price:
            score -= 4.0
            hard_negative = True
        elif mid_price:
            score -= 1.0

    if preference_flags.get("accessibility"):
        if accessible:
            score += 3.0
            matched_constraints += 1

    if preference_flags.get("vegetarian"):
        if vegetarian:
            score += 5.0
            matched_constraints += 1
        else:
            hard_negative = True

    if preference_flags.get("asian"):
        if asian:
            score += 5.0
            matched_constraints += 1
        elif traditional:
            score -= 5.0
            hard_negative = True
        else:
            score -= 2.0

    if preference_flags.get("no_seafood"):
        if seafood:
            score -= 6.0
            hard_negative = True
        else:
            score += 1.0
            matched_constraints += 1

    if preference_flags.get("seafood") and seafood:
        score += 4.0
        matched_constraints += 1

    if preference_flags.get("view") and re.search(
        r"\b(?:sea or river view|river view|sea view|vista mar|vista rio|panoramic|panoramico|panoramica|rooftop|terraco)\b",
        lookup_text,
    ):
        score += 3.0
        matched_constraints += 1

    if preference_flags.get("terrace") and re.search(r"\b(?:outdoor seating|esplanada|terrace|terraco)\b", lookup_text):
        score += 2.0
        matched_constraints += 1

    if non_traditional and not traditional and matched_constraints == 0:
        hard_negative = True

    return score, matched_constraints, hard_negative


def _restaurant_result_has_asian_evidence(result: Dict[str, Any]) -> bool:
    """Return whether a restaurant result explicitly evidences Asian cuisine."""
    return bool(
        _RESTAURANT_ASIAN_EVIDENCE_RE.search(
            _normalize_lookup_text(_restaurant_preference_text(result))
        )
    )


def _rank_restaurant_results_for_preferences(
    results: List[Dict[str, Any]],
    query: Optional[str],
    query_intent: Optional[str],
) -> Tuple[List[Dict[str, Any]], bool]:
    """Rank and trim restaurant results according to explicit preference evidence."""
    preference_flags = _infer_restaurant_preference_flags(query, query_intent)
    if not preference_flags or not results:
        return results, False

    requested_constraints = len(preference_flags)
    scored_results: List[Tuple[float, int, bool, float, int, Dict[str, Any]]] = []
    for index, result in enumerate(results):
        preference_score, matched_constraints, hard_negative = _score_restaurant_preference_result(
            result,
            preference_flags,
        )
        ranking_score = _score_ranked_place_result(result, query_intent)
        scored_results.append(
            (
                preference_score,
                matched_constraints,
                hard_negative,
                ranking_score,
                -index,
                result,
            )
        )

    minimum_matches = max(1, requested_constraints - 1)
    complete_results = [
        item
        for item in scored_results
        if item[1] >= requested_constraints
    ]
    viable_results = complete_results or [
        item
        for item in scored_results
        if item[0] > 0 and item[1] >= minimum_matches
    ]
    if not viable_results:
        viable_results = [
            item
            for item in scored_results
            if item[0] > 0 and item[1] >= 1 and not item[2]
        ]
    if not viable_results:
        viable_results = [item for item in scored_results if not item[2]]
    if not viable_results:
        viable_results = scored_results

    viable_results.sort(
        key=lambda item: (item[0], item[1], item[3], item[4]),
        reverse=True,
    )
    has_complete_match = any(item[1] >= requested_constraints for item in viable_results)
    return [item[5] for item in viable_results], not has_complete_match


def _build_restaurant_preference_note(query: Optional[str], language: str = "en") -> str:
    """Build a concise caveat when restaurant results only partially match constraints."""
    preference_flags = _infer_restaurant_preference_flags(query, "food")
    if not preference_flags:
        return ""

    if language == "pt":
        labels = {
            "traditional": "cozinha tradicional",
            "low_price": "preço baixo",
            "accessibility": "acessibilidade",
            "vegetarian": "opção vegetariana",
            "asian": "cozinha asiática",
            "no_seafood": "sem marisco/peixe",
            "seafood": "marisco/peixe",
            "view": "vista para o rio ou mar",
            "terrace": "esplanada",
        }
        requested = ", ".join(labels[key] for key in preference_flags)
        return (
            f"ℹ️ **Nota:** não encontrei uma opção com todos os critérios confirmados "
            f"nos dados consultados; priorizo as melhores correspondências para {requested}."
        )

    labels = {
        "traditional": "traditional cuisine",
        "low_price": "low price",
        "accessibility": "accessibility",
        "vegetarian": "vegetarian option",
        "asian": "Asian cuisine",
        "no_seafood": "no seafood/fish",
        "seafood": "seafood/fish",
        "view": "river or sea view",
        "terrace": "terrace",
    }
    requested = ", ".join(labels[key] for key in preference_flags)
    return (
        f"ℹ️ **Note:** I did not find one option with every criterion confirmed "
        f"in the consulted data; I am prioritising the closest matches for {requested}."
    )


def _is_explicit_museum_candidate(title: str, url: str = "", extra_text: str = "") -> bool:
    """Returns whether a candidate is explicitly museum-like rather than just monument-like."""
    extra_text_clean = re.sub(r"category\s*:\s*[^\n]+", " ", extra_text or "", flags=re.IGNORECASE)
    extra_text_clean = re.sub(r"museums?\s*&\s*monuments?", " ", extra_text_clean, flags=re.IGNORECASE)
    haystack = _normalize_place_hint_text(" ".join([title or "", url or "", extra_text_clean]))
    title_url_haystack = _normalize_place_hint_text(" ".join([title or "", url or ""]))
    compact_haystack = haystack.replace(" ", "")

    if any(marker in title_url_haystack for marker in _NON_MUSEUM_MONUMENT_MARKERS) and not any(
        marker in title_url_haystack for marker in _EXPLICIT_MUSEUM_MARKERS
    ):
        return False
    if any(marker in haystack for marker in _EXPLICIT_MUSEUM_MARKERS):
        return True
    if any(marker in compact_haystack for marker in {"mac/ccb", "macccb"}):
        return True
    if any(marker in haystack for marker in _NON_MUSEUM_MONUMENT_MARKERS):
        return False
    return False


def _normalize_place_category_filter(category: Optional[str]) -> Optional[str]:
    """Normalizes user-facing category filters to a canonical key."""
    if not category:
        return None

    normalized = _normalize_place_hint_text(str(category).strip())
    for canonical, aliases in _PLACE_CATEGORY_ALIASES.items():
        normalized_aliases = {_normalize_place_hint_text(alias) for alias in aliases}
        if normalized == canonical or normalized in normalized_aliases:
            return canonical
    return normalized


def _place_category_matches(item_category: str, requested_category: Optional[str]) -> bool:
    """Returns whether a place category matches the requested user filter."""
    if not requested_category:
        return True

    normalized_requested = _normalize_place_category_filter(requested_category)
    if not normalized_requested:
        return True

    item_category_key = _normalize_place_hint_text(item_category)
    if item_category_key == normalized_requested:
        return True

    item_match_keys = _PLACE_CATEGORY_ITEM_MATCHES.get(normalized_requested, {normalized_requested})
    if item_category_key in item_match_keys:
        return True

    # Legacy fallback for coarse provider labels such as "Museums & Monuments".
    # Query-language aliases (for example "loja") are intentionally not used
    # here because they can make municipal services look like shopping results.
    safe_aliases = {
        alias
        for alias in _PLACE_CATEGORY_ALIASES.get(normalized_requested, {normalized_requested})
        if len(alias) >= 5 and " " in alias
    }
    return any(_normalize_place_hint_text(alias) in item_category_key for alias in safe_aliases)


def _extract_place_query_tokens(query: Optional[str]) -> List[str]:
    """Extracts meaningful query tokens for post-retrieval reranking."""
    if not query:
        return []

    tokens = _extract_lookup_tokens(query)
    return [
        token for token in tokens
        if len(token) >= 3 and token not in _GENERIC_PLACE_QUERY_TOKENS
        and token not in _PLACE_CATEGORY_QUERY_TOKENS
    ]


def _is_broad_specific_place_phrase(phrase: Optional[str]) -> bool:
    """Detect broad type/location fragments that should not be treated as named places."""
    tokens = [
        token for token in _extract_lookup_tokens(phrase)
        if token not in _PLACE_LOOKUP_COMMAND_TOKENS and not token.isdigit()
    ]
    if len(tokens) < 2:
        return False
    return (
        tokens[0] in _SPECIFIC_PLACE_LOOKUP_TYPE_TOKENS
        and any(token in _BROAD_PLACE_LOOKUP_CONNECTORS for token in tokens[1:])
    )


# A second question joined to the first ("... and what are its opening hours",
# "... e a que horas abre") asks for a field of the same place; the name is in
# the first clause.
_SECOND_QUESTION_RE = re.compile(
    r"\s*(?:,\s*)?\b(?:and|e)\s+(?:what|when|how|where|which|is|are|does|do|at\s+what|"
    r"a\s+que|quando|qual|quais|como|onde|quanto|que\s+horas?|o\s+hor[aá]rio|os\s+hor[aá]rios)\b.*$",
    re.IGNORECASE,
)


def first_request_clause(query: Optional[str]) -> str:
    """Return the first question of a message that joins two questions about one place.

    Args:
        query: User message or tool query.

    Returns:
        The text before a joined second question, or the text unchanged.
    """
    text = str(query or "").strip()
    clause = _SECOND_QUESTION_RE.sub("", text).strip(" ,;")
    return clause if len(clause) >= 3 else text


def _extract_specific_place_lookup_phrase(query: Optional[str]) -> Optional[str]:
    """Extracts a specific place name from quoted or 'tell me about' queries."""
    first_clause = first_request_clause(query)
    if first_clause != str(query or "").strip():
        focused = _extract_specific_place_lookup_phrase(first_clause)
        if focused:
            return focused
    raw_query = (query or '').strip()
    transactional_patterns = (
        r"\b(?:bilhetes?|tickets?|entradas?)\s+(?:para|for|to|at|em|no|na|nos|nas)?\s*(?:o|a|os|as|the)?\s+(?P<subject>[A-ZÀ-ÿ0-9][A-ZÀ-ÿ0-9 '&/.-]{1,80})",
        r"\b(?:book|reserve|buy|purchase|reservar|reserva|reserva[-\s]?me|marcar|marca|marca[-\s]?me|comprar|compra|compra[-\s]?me)\b"
        r"(?:\s+(?:me|por\s+mim|para\s+mim))?\s+(?:bilhetes?|tickets?|entradas?|mesa|table|hotel|quarto|room)?"
        r"(?:\s+(?:para|for|to|at|em|no|na|nos|nas))?\s*(?:o|a|os|as|the)?\s+(?P<subject>[A-ZÀ-ÿ0-9][A-ZÀ-ÿ0-9 '&/.-]{1,80})",
    )
    for pattern in transactional_patterns:
        match = re.search(pattern, raw_query, flags=re.IGNORECASE)
        if not match:
            continue
        candidate = re.sub(
            r"\s+(?:tonight|today|tomorrow|esta\s+noite|hoje|amanh[ãa]|this\s+weekend|este\s+fim\s+de\s+semana|às?\s+\d{1,2}[:h]?\d{0,2}).*$",
            "",
            match.group("subject"),
            flags=re.IGNORECASE,
        ).strip(" .,:;?!")
        candidate = re.sub(r"^(?:o|a|os|as|the)\s+", "", candidate, flags=re.IGNORECASE).strip(" .,:;?!")
        candidate = _apply_known_place_lookup_alias(candidate) or candidate
        if _normalize_lookup_text(candidate):
            return _normalize_lookup_text(candidate)

    named_subject_match = re.search(
        r"^\s*(?:o|a|os|as|the)\s+"
        r"(?P<subject>[A-ZÀ-ÿ0-9][A-ZÀ-ÿ0-9 '&/.-]{1,80}?)\s+"
        r"(?:é|e|is|est[áa]|fica|tem|d[áa]|abre|custa|vale|serve|bom|boa)\b",
        raw_query,
        flags=re.IGNORECASE,
    )
    if named_subject_match:
        candidate = named_subject_match.group("subject").strip(" .,:;?!")
        candidate = _apply_known_place_lookup_alias(candidate) or candidate
        if _normalize_lookup_text(candidate):
            return _normalize_lookup_text(candidate)

    normalized_raw_query = _normalize_lookup_text(query)
    # Plural category nouns signal browsing intent ("3 miradouros em Lisboa"),
    # never a venue name. Keep the new ones PLURAL-ONLY: singular forms appear
    # in real venue names ("Miradouro de Santa Luzia", "Igreja de São Roque").
    if re.search(
        r"\b(?:restaurants|restaurantes|museums|museus|monuments|monumentos|"
        r"places|locais|attractions|atra[cç][oõ]es|hotels|hot[eé]is|"
        r"beaches|praias|shops|lojas|shopping|malls?|centros?\s+comerciais?|"
        r"miradouros|viewpoints|view\s+points|igrejas|pal[aá]cios|castelos|"
        r"jardins|parques|caf[eé]s|bares|mercados|pra[cç]as)\b",
        normalized_raw_query,
    ):
        return None

    prefixed = _extract_prefixed_lookup_phrase(
        query,
        noise_tokens=_SPECIFIC_PLACE_LOOKUP_NOISE_TOKENS,
        max_tokens=6,
        strip_trailing_status_terms=True,
    )
    if prefixed:
        prefixed_tokens = _extract_lookup_tokens(prefixed)
        if (
            len(prefixed_tokens) == 1 and prefixed_tokens[0] in _SPECIFIC_PLACE_LOOKUP_TYPE_TOKENS
        ) or _is_broad_specific_place_phrase(prefixed):
            return None
        return prefixed

    extracted = _extract_named_lookup_phrase(query, _SPECIFIC_PLACE_LOOKUP_NOISE_TOKENS)
    if extracted:
        extracted_tokens = _extract_lookup_tokens(extracted)
        if (
            len(extracted_tokens) == 1 and extracted_tokens[0] in _SPECIFIC_PLACE_LOOKUP_TYPE_TOKENS
        ) or _is_broad_specific_place_phrase(extracted):
            return None
        return extracted

    meaningful_tokens = [
        token for token in _extract_lookup_tokens(raw_query)
        if token not in _SPECIFIC_PLACE_LOOKUP_NOISE_TOKENS
    ]
    has_title_like_casing = any(char.isupper() for char in raw_query)
    title_like_tokens = re.findall(r"[A-Za-zÀ-ÿ][A-Za-zÀ-ÿ0-9'/-]*", raw_query)
    capitalized_token_count = sum(1 for token in title_like_tokens if token and token[0].isupper())
    requires_title_majority = math.ceil(len(title_like_tokens) / 2) if title_like_tokens else 0

    if (
        meaningful_tokens
        and len(meaningful_tokens) <= 5
        and has_title_like_casing
        and title_like_tokens
        and capitalized_token_count >= max(1, requires_title_majority)
    ):
        candidate_phrase = " ".join(meaningful_tokens)
        if (
            len(meaningful_tokens) == 1 and meaningful_tokens[0] in _SPECIFIC_PLACE_LOOKUP_TYPE_TOKENS
        ) or _is_broad_specific_place_phrase(candidate_phrase):
            return None
        return candidate_phrase
    return None


def _clean_place_description_text(text: Optional[str], fallback_title: str = "") -> str:
    """Removes raw metadata scaffolding from place descriptions."""
    if not text:
        return ""

    cleaned_parts: List[str] = []
    for raw_line in str(text).splitlines():
        line = raw_line.strip()
        if not line:
            continue

        lower_line = line.lower()
        if any(lower_line.startswith(prefix) for prefix in ["name:", "url:", "category:", "address:", "location:"]):
            continue
        if lower_line.startswith("short description:"):
            line = line.split(":", 1)[1].strip()
        if fallback_title and _normalize_place_hint_text(line) == _normalize_place_hint_text(fallback_title):
            continue
        cleaned_parts.append(line)

    return re.sub(r"\s+", " ", " ".join(cleaned_parts)).strip(" -")


_PLACE_QUERY_DAY_ALIASES = {
    "monday": ["monday", "segunda"],
    "tuesday": ["tuesday", "terça", "terca"],
    "wednesday": ["wednesday", "quarta"],
    "thursday": ["thursday", "quinta"],
    "friday": ["friday", "sexta"],
    "saturday": ["saturday", "sábado", "sabado"],
    "sunday": ["sunday", "domingo"],
}


def _query_mentions_lisboa_card(query: Optional[str]) -> bool:
    """Returns whether the query explicitly asks about Lisboa Card benefits."""
    return _text_contains_fuzzy_term(query, ["lisboa card", "free with lisboa card", "discount", "with lisboa card"])


def _query_mentions_tickets(query: Optional[str]) -> bool:
    """Returns whether the query explicitly asks about tickets or offers."""
    return _text_contains_fuzzy_term(query, ["ticket", "tickets", "bilhete", "bilhetes", "offer", "offers", "price", "prices"])


def _query_requests_free_events(query: Optional[str]) -> bool:
    """Returns whether the query explicitly asks for free events."""
    return _text_contains_fuzzy_term(
        query,
        [
            "free",
            "free entry",
            "free admission",
            "gratuito",
            "gratuitos",
            "gratuita",
            "gratuitas",
            "gratis",
            "grátis",
            "entrada gratuita",
        ],
    )


def _event_matches_free_filter(event: Dict[str, Any]) -> bool:
    """Returns True when an event clearly advertises free admission."""
    price_text = _normalize_lookup_text(event.get("price") or "")
    if not price_text:
        return False
    return any(
        token in price_text
        for token in [
            "free",
            "free entry",
            "free admission",
            "gratuito",
            "gratuita",
            "gratis",
            "grátis",
            "entrada gratuita",
        ]
    )


def _query_mentions_schedule(query: Optional[str]) -> bool:
    """Returns whether the query explicitly asks about schedules or opening hours."""
    return _text_contains_fuzzy_term(
        query,
        [
            "schedule", "schedules", "opening hours", "hours", "open", "opens", "closed",
            "horário", "horários", "horarios", "abre", "aberto", "aberta", "fechado", "fechada",
            "today", "tomorrow", "hoje", "amanhã", "amanha",
            "monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday",
            "segunda", "terça", "terca", "quarta", "quinta", "sexta", "sábado", "sabado", "domingo",
        ],
    )


def _extract_requested_schedule_days(query: Optional[str]) -> List[str]:
    """Extracts requested weekdays from a schedule-related place query."""
    normalized_query = _normalize_place_hint_text(without_estate_names(query or ""))
    requested_days = []
    if re.search(r"\b(?:tomorrow|amanha|amanhã)\b", normalized_query):
        weekday_keys = [
            "monday",
            "tuesday",
            "wednesday",
            "thursday",
            "friday",
            "saturday",
            "sunday",
        ]
        requested_days.append(weekday_keys[(lisbon_now() + timedelta(days=1)).weekday()])
    for canonical_day, aliases in _PLACE_QUERY_DAY_ALIASES.items():
        # Plurals count too: "open on Sundays", "abre aos domingos".
        if any(re.search(rf"\b{re.escape(alias)}s?\b", normalized_query) for alias in aliases):
            requested_days.append(canonical_day)
    return list(dict.fromkeys(requested_days))


def _query_requires_open_on_requested_day(query: Optional[str]) -> bool:
    """Return whether the user asks for places open on a requested date/day."""
    normalized_query = _normalize_place_hint_text(query)
    if not re.search(r"\b(?:open|opens|aberto|aberta|abertos|abertas|abre)\b", normalized_query):
        return False
    return bool(_extract_requested_schedule_days(query))


def _place_result_is_open_on_requested_day(result: Dict[str, Any], query: Optional[str]) -> bool:
    """Return whether schedules confirm the place is open on the requested day."""
    requested_days = _extract_requested_schedule_days(query)
    if not requested_days:
        return False
    schedules = _place_result_full_data(result).get("schedules")
    if not isinstance(schedules, list):
        return False
    for schedule in schedules:
        hours_by_day = schedule.get("hours") or {}
        if not isinstance(hours_by_day, dict):
            continue
        for requested_day in requested_days:
            for day_label, hours in hours_by_day.items():
                if not _schedule_day_matches(str(day_label), requested_day):
                    continue
                normalized_hours = _normalize_place_hint_text(str(hours or ""))
                if normalized_hours and not re.search(r"\b(?:closed|fechado|fechada)\b", normalized_hours):
                    return True
    return False


def _schedule_day_matches(day_label: str, canonical_day: str) -> bool:
    """Checks whether a scraped day label matches a canonical weekday."""
    normalized_label = _normalize_place_hint_text(day_label)
    return any(alias in normalized_label for alias in _PLACE_QUERY_DAY_ALIASES.get(canonical_day, []))


def place_hours_for_weekday(url: Optional[str], weekday_index: int) -> str:
    """Return a catalogue place's opening hours for one weekday (0 = Monday).

    Args:
        url: VisitLisboa place URL.
        weekday_index: Day of the week, Monday = 0.

    Returns:
        The hours text for that day ("10:00 - 18:00", "Closed"), or "" when
        the catalogue has no weekly schedule for the place.
    """
    place = _get_place_by_url(str(url or "")) if url else None
    schedules = (place or {}).get("schedules")
    if not isinstance(schedules, list):
        return ""
    weekday_keys = ("monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday")
    canonical_day = weekday_keys[weekday_index % 7]
    for schedule in schedules:
        if re.search(r"(?i)\b(?:inactive|inativ)", str(schedule.get("today") or "")):
            continue
        for day_label, hours in (schedule.get("hours") or {}).items():
            if _schedule_day_matches(str(day_label), canonical_day):
                text = re.sub(r"\s+", " ", str(hours or "")).strip()
                if text:
                    return text
    return ""


def _today_hours_from_weekday_map(schedule: Dict[str, Any]) -> str:
    """Compute today's opening hours from a schedule's per-weekday map.

    The scraped ``today`` string is frozen at scrape time, so a venue scraped
    on its weekly closing day claims "Today: Closed" forever. The per-weekday
    ``hours`` map in the same record is authoritative; "today" is anchored to
    Europe/Lisbon.
    """
    if re.search(r"(?i)\b(?:inactive|inativ)", str(schedule.get("today") or "")):
        return ""
    hours_by_day = schedule.get("hours")
    if not isinstance(hours_by_day, dict) or not hours_by_day:
        return ""
    weekday_keys = ("monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday")
    canonical_today = weekday_keys[lisbon_now().weekday()]
    for day_label, hours in hours_by_day.items():
        if _schedule_day_matches(str(day_label), canonical_today):
            hours_text = re.sub(r"\s+", " ", str(hours or "")).strip()
            if hours_text:
                return hours_text
    return ""


def _format_place_schedule_previews(
    schedules: List[Dict[str, Any]],
    query: Optional[str],
    language: str = "en",
) -> List[str]:
    """Builds concise schedule preview lines relevant to the user's query."""
    if not schedules:
        return []

    requested_days = _extract_requested_schedule_days(query)
    previews: List[str] = []

    if requested_days:
        for schedule in schedules:
            schedule_name = schedule.get('name')
            for requested_day in requested_days:
                for day_label, hours in (schedule.get('hours') or {}).items():
                    if _schedule_day_matches(day_label, requested_day):
                        if schedule_name and str(schedule_name).lower() != 'schedule':
                            previews.append(_localize_visitlisboa_schedule_text(f"{schedule_name}: {day_label} {hours}", language))
                        else:
                            previews.append(_localize_visitlisboa_schedule_text(f"{day_label}: {hours}", language))
        if previews:
            return previews[:2]

    for schedule in schedules:
        today_text = str(schedule.get('today') or "")
        if not today_text or re.search(r"(?i)\b(?:inactive|inativ)", today_text):
            continue
        # Prefer hours computed from the weekday map: the scraped "today"
        # snapshot lies on every weekday other than the scrape day.
        computed_today = _today_hours_from_weekday_map(schedule)
        if computed_today:
            previews.append(_localize_visitlisboa_schedule_text(f"Today: {computed_today}", language))
        else:
            previews.append(_localize_visitlisboa_schedule_text(today_text, language))
        break

    if previews:
        return previews[:1]

    # Fallback: show first two hours entries when no today shortcut is available.
    for schedule in schedules:
        for day_label, hours in list((schedule.get('hours') or {}).items())[:2]:
            previews.append(_localize_visitlisboa_schedule_text(f"{day_label}: {hours}", language))
        if previews:
            break

    if previews:
        return previews[:2]

    for schedule in schedules:
        if schedule.get('summary'):
            previews.append(_localize_visitlisboa_schedule_text(schedule['summary'], language))
            break

    return previews[:1]


def _extract_required_service_term_groups(query: Optional[str]) -> List[set[str]]:
    """Extracts critical service-intent term groups that must remain present in results."""
    required_groups: List[set[str]] = []
    for variants in _PUBLIC_SERVICE_FOCUS_TERMS.values():
        if any(_matches_open_data_keyword(query, term) for term in variants):
            required_groups.append(variants)
    return required_groups


def _matches_required_service_terms(searchable_text: str, required_groups: List[set[str]]) -> bool:
    """Checks whether candidate text preserves the critical service intent from the query."""
    if not required_groups:
        return True

    return any(
        _text_contains_fuzzy_term(searchable_text, variants)
        for variants in required_groups
    )


def _query_explicitly_mentions_outside_lisbon(query: Optional[str]) -> bool:
    """Returns whether the user explicitly asked for an area outside Lisbon city."""
    normalized_query = _normalize_place_hint_text(query)
    return any(marker in normalized_query for marker in _OUTSIDE_LISBON_CITY_MARKERS)


def _query_requests_lisbon_city_only(query: Optional[str]) -> bool:
    """Return whether the user explicitly scoped results to Lisbon city."""
    normalized_query = _normalize_place_hint_text(query)
    if not normalized_query or _query_explicitly_mentions_outside_lisbon(query):
        return False
    return bool(re.search(r"\b(?:lisboa|lisbon)\b", normalized_query))


def _place_within_requested_geography(location_text: str, query: Optional[str]) -> bool:
    """Keeps Lisbon-city queries focused on Lisbon unless the user explicitly asked otherwise."""
    if not location_text:
        return True
    if _query_explicitly_mentions_outside_lisbon(query):
        return True

    normalized_location = _normalize_place_hint_text(location_text)
    return not any(marker in normalized_location for marker in _OUTSIDE_LISBON_CITY_MARKERS)


def _event_within_requested_geography(event: Dict[str, Any], query: Optional[str]) -> bool:
    """Keeps Lisbon event discovery focused on Lisbon-city entries unless AML scope was explicit."""
    location_text = " ".join(
        part for part in [
            str(event.get("location") or "").strip(),
            str(event.get("address") or "").strip(),
        ]
        if part
    )
    return _place_within_requested_geography(location_text, query)


_OUTDOOR_EVENT_QUERY_TERMS = [
    "outdoor", "outdoors", "open air", "open-air", "outside", "ao ar livre",
    "ar livre", "exterior", "outdoor event", "outdoor events",
]

_OUTDOOR_EVENT_EVIDENCE_TERMS = [
    "outdoor", "outdoors", "open air", "open-air", "ao ar livre", "ar livre",
    "park", "parks", "parque", "parques", "garden", "gardens", "jardim", "jardins",
    "grass", "picnic", "beach", "praia", "waterfront", "riverside", "riverfront",
    "miradouro", "viewpoint", "belvedere", "terrace", "terraço", "terraco",
]


def _query_requests_outdoor_events(query: Optional[str]) -> bool:
    """Returns whether the user explicitly asks for outdoor events."""
    normalized_query = _normalize_lookup_text(query)
    if not normalized_query:
        return False
    if _query_excludes_outdoor_events(query):
        return False
    return any(term in normalized_query for term in _OUTDOOR_EVENT_QUERY_TERMS)


def _query_excludes_outdoor_events(query: Optional[str]) -> bool:
    """Returns whether the user explicitly excludes outdoor/open-air events."""
    normalized_query = _normalize_lookup_text(query)
    if not normalized_query:
        return False
    outdoor_re = r"(?:outdoor|outdoors|open\s+air|open-air|outside|ao\s+ar\s+livre|ar\s+livre|exterior)"
    negation_re = r"(?:sem|nao|no|not|without|avoid|evitar|excluir|excluding|except|menos)"
    return bool(
        re.search(rf"\b{negation_re}\b(?:\s+\w+){{0,6}}\s+\b{outdoor_re}\b", normalized_query)
        or re.search(rf"\b(?:que\s+nao\s+sejam|que\s+nao\s+seja)\b(?:\s+\w+){{0,4}}\s+\b{outdoor_re}\b", normalized_query)
        or re.search(r"\bnot\s+(?:outdoors?|outside)\b", normalized_query)
    )


def _strip_outdoor_event_exclusion_terms(query: Optional[str]) -> Optional[str]:
    """Remove outdoor-exclusion wording after the filter has been captured."""
    if not query:
        return None
    outdoor_re = r"(?:outdoor|outdoors|open\s+air|open-air|outside|ao\s+ar\s+livre|ar\s+livre|exterior)"
    negation_re = r"(?:sem|nao|não|no|not|without|avoid|evitar|excluir|excluding|except|menos)"
    cleaned = re.sub(
        rf"\b{negation_re}\b(?:\s+\w+){{0,6}}\s+\b{outdoor_re}\b",
        " ",
        str(query),
        flags=re.IGNORECASE,
    )
    cleaned = re.sub(
        rf"\b(?:que\s+nao\s+sejam|que\s+não\s+sejam|que\s+nao\s+seja|que\s+não\s+seja)\b(?:\s+\w+){{0,4}}\s+\b{outdoor_re}\b",
        " ",
        cleaned,
        flags=re.IGNORECASE,
    )
    cleaned = re.sub(r"\bnot\s+(?:outdoors?|outside)\b", " ", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\s+", " ", cleaned).strip(" .?!,;:")
    if _normalize_lookup_text(cleaned) in {"", "event", "events", "evento", "eventos", "sem eventos", "not events"}:
        return None
    return cleaned or None


def _event_has_outdoor_context(event: Dict[str, Any]) -> bool:
    """Returns whether an event has textual evidence that it is outdoors."""
    searchable_text = _normalize_lookup_text(_build_event_searchable_text(event))
    return any(term in searchable_text for term in _OUTDOOR_EVENT_EVIDENCE_TERMS)


def _normalize_place_result_key(place: Dict[str, Any]) -> str:
    """Builds a robust deduplication key for place results."""
    url = place.get("url") or ""
    if url:
        return _normalize_place_hint_text(url.rsplit("/", 1)[-1])

    title = _normalize_place_hint_text(place.get("title", ""))
    location = _normalize_place_hint_text(place.get("location", ""))
    return f"{title}|{location}"


def _append_unique_place_results(
    target_results: List[Dict[str, Any]],
    new_results: List[Dict[str, Any]],
    seen_keys: set[str],
    limit: Optional[int] = None,
) -> None:
    """Appends place results while deduplicating by URL/title-location signature."""
    for result in new_results:
        key = _normalize_place_result_key(result)
        if key in seen_keys:
            continue
        seen_keys.add(key)
        target_results.append(result)
        if limit is not None and len(target_results) >= limit:
            break


def _convert_raw_place_to_result(place: Dict[str, Any], source: str = "visitlisboa") -> Dict[str, Any]:
    """Converts a raw VisitLisboa place record into the common result shape."""
    location = place.get("address") or place.get("location") or "Lisbon"
    description = _clean_place_description_text(
        place.get("short_description") or place.get("full_description") or "",
        place.get("title", ""),
    )

    return {
        "title": place.get("title", "Unknown"),
        "category": place.get("category", "General"),
        "location": location,
        "short_description": description,
        "url": place.get("url", ""),
        "source": source,
    }


# Exclusions in a place request: "nada de fado", "nem sítios muito turísticos",
# "not touristy", "except museums". "sem"/"without" often state a wish ("sem
# glúten", "without stairs"), so they count only before the terms listed here.
_PLACE_EXCLUSION_RE = re.compile(
    r"\b(?:nada\s+de|nem|exceto|excepto|evitar|evita|excluindo|n[aã]o\s+quero|sem\s+ser|"
    r"not|except|avoid|excluding|nothing)\s+(?P<term>[^,.;!?]+?)"
    r"(?=\s+(?:nem|e|ou|mas|and|or|but|nor)\b|[,.;!?]|$)",
    re.IGNORECASE,
)
_PLACE_WITHOUT_RE = re.compile(
    r"\b(?:sem|without)\s+(?P<term>fado|m[uú]sica(?:\s+ao\s+vivo)?|live\s+music|music|karaoke|"
    r"espet[aá]culos?|shows?|turistas?|tourists?)\b",
    re.IGNORECASE,
)
# Wording that cannot be checked against the catalogue fields.
_UNCHECKABLE_EXCLUSION_RE = re.compile(
    r"\b(?:turistic|touristy|tourist|turistas?|caros?|caras?|expensive|pricey|barulhent|noisy|"
    r"cheios?|cheias?|crowded|lotad|movimentad|busy)\w*",
    re.IGNORECASE,
)
_EXCLUSION_GENERIC_WORDS = {
    "sitios", "sitio", "locais", "local", "lugares", "lugar", "places", "place", "spots", "spot",
    "restaurantes", "restaurante", "restaurants", "restaurant", "coisas", "things", "casas", "houses",
    "muito", "muitos", "muitas", "very", "too", "de", "do", "da", "dos", "das", "the", "a", "o", "os", "as",
}
# Catalogue features are in English; a Portuguese exclusion also matches them.
_EXCLUSION_FIELD_SYNONYMS = {
    "musica": ("music", "musica"),
    "live music": ("live entertainment", "music"),
    "musica ao vivo": ("live entertainment", "music"),
    "espetaculo": ("show", "entertainment"),
    "espetaculos": ("show", "entertainment"),
    "carne": ("meat", "steak", "carne"),
    "peixe": ("fish", "peixe"),
    "marisco": ("seafood", "marisco"),
    "museus": ("museum", "museu"),
    "museu": ("museum", "museu"),
}


# "not far from", "not open on Mondays": a negated condition, not an excluded kind.
_EXCLUSION_CONDITION_RE = re.compile(
    r"^(?:far|longe|distante|too|more|mais|open|abert|closed|fechad|available|dispon|sure|certain)",
    re.IGNORECASE,
)


def _exclusion_term(match: "re.Match[str]") -> str:
    """Return the excluded term of a match, or "" for a negated condition."""
    term = match.group("term").strip()
    return "" if _EXCLUSION_CONDITION_RE.search(_normalize_lookup_text(term)) else term


def extract_place_exclusions(query: Optional[str]) -> Tuple[List[str], List[str]]:
    """Split a place request's exclusions into checkable and uncheckable terms.

    Args:
        query: The place request.

    Returns:
        ``(checkable, uncheckable)``: normalized terms that can be matched on a
        place's title, category, and features, and the original wording of
        exclusions the catalogue cannot check (how touristy or busy a place is).
    """
    checkable: List[str] = []
    uncheckable: List[str] = []
    text = str(query or "")
    for match in [*_PLACE_EXCLUSION_RE.finditer(text), *_PLACE_WITHOUT_RE.finditer(text)]:
        term = _exclusion_term(match)
        if not term:
            continue
        if _UNCHECKABLE_EXCLUSION_RE.search(_normalize_lookup_text(term)):
            if term not in uncheckable:
                uncheckable.append(term)
            continue
        words = [word for word in _normalize_lookup_text(term).split() if word not in _EXCLUSION_GENERIC_WORDS]
        normalized = " ".join(words)
        if normalized and len(normalized) >= 3 and normalized not in checkable:
            checkable.append(normalized)
    return checkable, uncheckable


def strip_place_exclusions(query: Optional[str]) -> Optional[str]:
    """Remove exclusion clauses so an excluded word does not steer the search.

    Args:
        query: The place request.

    Returns:
        The request without its exclusion clauses (and a dangling "mas"/"but").
    """
    if not query:
        return query
    text = _PLACE_EXCLUSION_RE.sub(lambda match: " " if _exclusion_term(match) else match.group(0), str(query))
    text = _PLACE_WITHOUT_RE.sub(" ", text)
    text = re.sub(r"\s*,?\s*\b(?:mas|but|and|e|nem|nor)\s*(?=[,.;!?]|$)", "", text, flags=re.IGNORECASE)
    text = re.sub(r"\s+([,.;!?])", r"\1", re.sub(r"\s+", " ", text)).strip(" ,;")
    return text or query


def place_matches_exclusion(result: Dict[str, Any], exclusions: List[str]) -> bool:
    """Return whether a place is named, categorized, or featured as an excluded kind.

    Descriptions are not checked: "in Alfama, the home of fado" does not make
    a fish restaurant a fado house.

    Args:
        result: Place result.
        exclusions: Normalized checkable exclusion terms.

    Returns:
        True when the title, category, or a catalogue feature names an excluded term.
    """
    if not exclusions:
        return False
    full_data = _place_result_full_data(result)
    features = full_data.get("features") if isinstance(full_data.get("features"), list) else []
    fields = _normalize_lookup_text(
        " ".join([str(result.get("title") or ""), str(result.get("category") or ""), *[str(item) for item in features]])
    )
    for term in exclusions:
        variants = _EXCLUSION_FIELD_SYNONYMS.get(term, (term,))
        if any(re.search(rf"\b{re.escape(_normalize_lookup_text(variant))}\b", fields) for variant in variants):
            return True
    return False


def _place_result_full_data(result: Dict[str, Any]) -> Dict[str, Any]:
    """Return full VisitLisboa place data for a normalized result when available."""
    if result.get("source") != "visitlisboa" or not result.get("url"):
        return {}
    return _get_place_by_url(str(result.get("url") or "")) or {}


def _place_result_has_ticket_link(result: Dict[str, Any]) -> bool:
    """Return whether a place result has a real ticket URL."""
    full_data = _place_result_full_data(result)
    tickets_offers = full_data.get("tickets_offers") or {}
    if isinstance(tickets_offers, dict):
        for label, url in _iter_named_http_links(tickets_offers.get("links")):
            if _is_ticket_http_link(label, url):
                return True
    tickets_url = (full_data.get("contact_info") or {}).get("tickets_url")
    return _is_ticket_http_link("", tickets_url)


def _place_result_has_schedule(result: Dict[str, Any]) -> bool:
    """Return whether a place result has structured opening-hour data."""
    full_data = _place_result_full_data(result)
    schedules = full_data.get("schedules")
    return isinstance(schedules, list) and bool(schedules)


def _query_requires_open_today(query: Optional[str]) -> bool:
    """Return whether the user explicitly requested places open today."""
    normalized = _normalize_place_hint_text(query)
    return bool(
        re.search(r"\b(?:open|opened|aberto|aberta|abertos|abertas)\b", normalized)
        and re.search(r"\b(?:today|hoje)\b", normalized)
    )


def _place_result_is_open_today(result: Dict[str, Any]) -> bool:
    """Return whether VisitLisboa structured schedules say the place is open today."""
    full_data = _place_result_full_data(result)
    schedules = full_data.get("schedules")
    if not isinstance(schedules, list):
        return False
    for schedule in schedules:
        computed_today = _today_hours_from_weekday_map(schedule)
        today = _normalize_place_hint_text(computed_today or schedule.get("today"))
        if not today:
            continue
        if re.search(r"\b(?:fechado|closed)\b", today):
            return False
        if re.search(r"\d{1,2}:\d{2}\s*-\s*\d{1,2}:\d{2}", today):
            return True
    return False


_PROXIMITY_EXCLUDED_CATEGORY_TERMS = (
    "hotel", "guest house", "apartments", "accommodation", "hostel", "pousada",
    "camping", "tourist office", "dmc", "pco", "meeting facilities",
)


def _is_proximity_excluded_category(item_category: str) -> bool:
    """Return whether an untyped "near X" search should skip this category."""
    category_lower = (item_category or "").lower()
    return any(term in category_lower for term in _PROXIMITY_EXCLUDED_CATEGORY_TERMS)


def _title_is_reference(title: str, reference: str) -> bool:
    """Return whether a place title names the proximity reference itself."""
    title_tokens = {token for token in _extract_lookup_tokens(title) if len(token) >= 3}
    reference_tokens = {token for token in _extract_lookup_tokens(reference) if len(token) >= 3}
    if not title_tokens or not reference_tokens:
        return False
    if len(title_tokens & reference_tokens) / len(title_tokens) >= 0.75:
        return True
    # A title that adds words to the whole reference names a place called
    # after it: "Torre de Belém" near Belém, "Jardim da Estrela" near Estrela.
    if reference_tokens < title_tokens:
        return False
    # The same place in the other language: "Jerónimos Monastery" is "Mosteiro dos Jerónimos".
    from tools.web_knowledge import wikipedia_title_matches

    return wikipedia_title_matches(reference, title)


def _is_service_like_place_category(item_category: str) -> bool:
    """Detects accommodation/info-desk categories that should not dominate museum queries."""
    category_lower = (item_category or "").lower()
    service_like_terms = [
        "hotel", "tourist office", "guest house", "apartments",
        "accommodation", "local & rural accommodation",
    ]
    return any(term in category_lower for term in service_like_terms)


def _is_non_attraction_category(item_category: str) -> bool:
    """Detects categories that should not dominate broad first-time attraction lists."""
    category_lower = (item_category or "").lower()
    excluded_terms = [
        "tour", "tours", "hotel", "guest house", "accommodation",
        "tourist office", "apartments", "nightlife",
    ]
    return any(term in category_lower for term in excluded_terms)


def _top_attraction_category_bonus(item_category: str) -> float:
    """Scores iconic sightseeing categories higher for broad attraction queries."""
    category_lower = (item_category or "").lower()
    if any(term in category_lower for term in ["museum", "monument", "monastery", "castle", "palace", "church"]):
        return 0.35
    if any(term in category_lower for term in ["view point", "viewpoint", "miradouro"]):
        return 0.24
    if any(term in category_lower for term in ["park", "garden", "jardim", "parque"]):
        return 0.10
    if any(term in category_lower for term in ["family", "kids"]):
        return 0.04
    return 0.0


def _infer_place_query_intent(query: Optional[str], category: Optional[str]) -> Optional[str]:
    """Infers broad place-search intent for lightweight category exclusions."""
    normalized_category = _normalize_place_category_filter(category)
    museum_terms = ["museum", "museu", "museums", "museus"]
    monument_terms = ["monument", "monumento", "monuments", "monumentos", "monastery", "castle", "palace", "church"]
    top_attraction_terms = [
        "atrações imperdíveis", "atracoes imperdiveis", "must-see", "must see",
        "first time", "primeira vez", "top attractions", "main attractions",
        "highly recommended attractions", "o que visitar",
        "best attractions", "principais atrações", "principais atracoes", "landmarks",
    ]

    museum_requested = _text_contains_fuzzy_term(query, museum_terms)
    monument_requested = _text_contains_fuzzy_term(query, monument_terms)
    top_attractions_requested = _text_contains_fuzzy_term(query, top_attraction_terms)

    if top_attractions_requested and not (museum_requested and not monument_requested):
        return "top_attractions"
    if normalized_category == "museums & monuments" and museum_requested and not monument_requested:
        return "museum_only"
    if normalized_category == "museums & monuments" and monument_requested and not museum_requested:
        return "monument_only"
    if normalized_category == "museums & monuments":
        return "museum_monument"
    if museum_requested and not monument_requested:
        return "museum_only"
    if monument_requested and not museum_requested:
        return "monument_only"
    if museum_requested or monument_requested:
        return "museum_monument"
    if _text_contains_fuzzy_term(
        query,
        [
            "traditional food", "traditional restaurant", "traditional portuguese",
            "traditional restaurants", "cozinha tradicional", "gastronomia tradicional",
            "restaurante tradicional", "restaurantes tradicionais",
            "portuguese cuisine", "cozinha portuguesa", "típico", "tipico",
        ],
    ):
        return "traditional_food"
    if normalized_category == "restaurants" or _text_contains_fuzzy_term(
        query, ["restaurant", "restaurante", "food", "seafood", "marisco", "marisqueira", "dinner", "lunch", "brunch", "gastronomy"],
    ):
        return "food"
    if _text_contains_fuzzy_term(query, ["hotel", "stay", "accommodation", "guest house"]):
        return "accommodation"
    return None


def _parse_excluded_place_categories(query: Optional[str], exclude_categories: Optional[str]) -> set[str]:
    """Return broad place-category exclusions requested by the user."""
    raw = " ".join(
        part for part in (
            _normalize_lookup_text(exclude_categories),
            _normalize_lookup_text(query),
        )
        if part
    )
    excluded: set[str] = set()
    if not raw:
        return excluded
    if re.search(
        r"\b(?:sem|no|not|avoid|evitar|excluir|except|menos)\s+(?:todos\s+os\s+|all\s+)?(?:museus|museums)\b"
        r"|\b(?:nao|não)\s+sejam\s+museus\b",
        raw,
        flags=re.IGNORECASE,
    ):
        excluded.add("museums")
    if re.search(
        r"\b(?:sem|no|not|avoid|evitar|excluir|except|menos)\s+(?:todos\s+os\s+|all\s+)?(?:monumentos|monuments)\b"
        r"|\b(?:nao|não)\s+sejam\s+monumentos\b",
        raw,
        flags=re.IGNORECASE,
    ):
        excluded.add("monuments")
    return excluded


def _place_result_category_is_excluded(result: Dict[str, Any], excluded_categories: set[str]) -> bool:
    """Return whether a place result belongs to an excluded broad category."""
    if not excluded_categories:
        return False
    title = _normalize_lookup_text(result.get("title"))
    category = _normalize_lookup_text(result.get("category"))
    if "museums" in excluded_categories and (
        re.search(r"\bmuseu(?:s)?\b|\bmuseum(?:s)?\b", title)
        or re.search(r"\bmuseu(?:s)?\b|\bmuseum(?:s)?\b", category)
    ):
        return True
    if "monuments" in excluded_categories and (
        re.search(r"\bmonumento(?:s)?\b|\bmonument(?:s)?\b", title)
        or re.search(r"\bmonumento(?:s)?\b|\bmonument(?:s)?\b", category)
    ):
        return True
    return False


def _infer_specific_place_fallback_category(query: Optional[str], category: Optional[str]) -> Optional[str]:
    """Infer a same-type fallback category when a named place lookup has no exact match."""
    if category:
        return category

    query_intent = _infer_place_query_intent(query, category)
    if query_intent in {"museum_only", "museum_monument", "monument_only"}:
        return "Museums & Monuments"
    if query_intent in {"food", "traditional_food"}:
        return "Restaurants"
    if query_intent == "accommodation":
        return "Hotels"
    if _text_contains_fuzzy_term(query, ["viewpoint", "view point", "miradouro", "miradouros"]):
        return "View Points"
    if _text_contains_fuzzy_term(query, ["park", "parks", "garden", "gardens", "parque", "parques", "jardim", "jardins"]):
        return "Parks & Gardens"
    return None


def _infer_event_date_filter_from_query(query: Optional[str]) -> Optional[str]:
    """Infers lightweight date filters directly from common PT/EN event phrasing."""
    normalized_query = _normalize_lookup_text(without_estate_names(query))
    if not normalized_query:
        return None

    # A correction starts by declaring the relevant day, before mentioning
    # the dates that were incorrectly returned in the preceding answer.
    correction = re.match(r'^(?:hoje|hj|today)\s+(?:e|is)\s+(?:dia\s+)?(\d{1,2})\b', normalized_query)
    if correction:
        declared_date = _EVENT_NAMED_DATE_PATTERN.match(normalized_query, correction.start(1))
        if declared_date:
            parsed_date = _parse_explicit_event_date(declared_date.group(0))
            return parsed_date.strftime('%Y-%m-%d') if parsed_date else declared_date.group(0)
        try:
            return lisbon_now().replace(day=int(correction.group(1))).strftime('%Y-%m-%d')
        except ValueError:
            return correction.group(0)
    numeric_date = re.search(r'\b(?:\d{4}-\d{2}-\d{2}|\d{1,2}/\d{1,2}/\d{4})\b', query or '')
    named_date = _EVENT_NAMED_DATE_PATTERN.search(query or '')
    explicit_dates = [match for match in (numeric_date, named_date) if match]
    if explicit_dates:
        first_date = min(explicit_dates, key=lambda match: match.start()).group(0)
        parsed_date = _parse_explicit_event_date(first_date)
        return parsed_date.strftime('%Y-%m-%d') if parsed_date else first_date

    mappings = [
        (["this weekend", "este fim de semana", "fim de semana", "weekend"], "this weekend"),
        (["next week", "proxima semana", "próxima semana"], "next week"),
        (["this week", "esta semana"], "this week"),
        (["tomorrow", "amanha", "amanhã"], "tomorrow"),
        (["today", "hoje", "hj"], "today"),
        (["monday", "segunda feira", "segunda"], "monday"),
        (["tuesday", "terca feira", "terca"], "tuesday"),
        (["wednesday", "quarta feira", "quarta"], "wednesday"),
        (["thursday", "quinta feira", "quinta"], "thursday"),
        (["friday", "sexta feira", "sexta"], "friday"),
        (["saturday", "sabado"], "saturday"),
        (["sunday", "domingo"], "sunday"),
        (["next month", "proximo mes", "próximo mês"], "next month"),
        (["this month", "este mes", "este mês"], "this month"),
        (["next year", "proximo ano", "próximo ano"], "next year"),
        (["this year", "este ano"], "this year"),
    ]

    for terms, inferred_filter in mappings:
        if any(re.search(rf'\b{re.escape(term)}\b', normalized_query) for term in terms):
            return inferred_filter
    return None


def _extract_knowledge_doc_snippet(doc: Any, max_chars: int = 220) -> str:
    """Builds a concise snippet from a vector-store document for user-facing summaries."""
    content = str(getattr(doc, "page_content", "") or "")
    if not content:
        return ""

    prioritized_prefixes = (
        "short description:",
        "full description:",
        "details:",
        "description:",
        "location:",
    )
    ignored_prefixes = (
        "name:",
        "url:",
        "image urls:",
        "video urls:",
        "indexed at:",
        "content hash:",
        "source:",
    )

    candidate_lines: List[str] = []
    fallback_lines: List[str] = []
    for raw_line in content.splitlines():
        line = re.sub(r"\s+", " ", raw_line).strip()
        if not line:
            continue

        lower_line = line.lower()
        if lower_line.startswith(ignored_prefixes):
            continue
        if lower_line.startswith(prioritized_prefixes):
            candidate_lines.append(line.split(":", 1)[1].strip())
            continue

        fallback_lines.append(line)

    snippet = " ".join(candidate_lines[:2]) if candidate_lines else " ".join(fallback_lines[:2])
    snippet = re.sub(r"\s+", " ", snippet).strip(" -")
    if len(snippet) > max_chars:
        snippet = snippet[:max_chars].rsplit(" ", 1)[0].rstrip(" ,;:") + "…"
    return snippet


def _infer_lisbon_knowledge_focus(query: Optional[str]) -> str:
    """Infers which collection should be emphasized in mixed knowledge search."""
    if _text_contains_fuzzy_term(
        query,
        [
            "lisboa card", "airport", "aeroporto", "metro", "tram", "bus", "train",
            "public transport", "transport", "how to get", "getting from", "go from",
            "city center", "city centre", "centro da cidade", "carris", "cp", "fertagus",
        ],
    ):
        return "guide"
    if _text_contains_fuzzy_term(
        query,
        [
            "event", "events", "concert", "festival", "exhibition", "show", "feira",
            "evento", "eventos", "teatro", "music", "música", "musica",
        ],
    ):
        return "events"
    if _text_contains_fuzzy_term(
        query,
        [
            "museum", "museu", "restaurant", "restaurante", "hotel", "viewpoint",
            "miradouro", "place", "places", "attraction", "where to eat", "eat",
        ],
    ):
        return "places"
    return "general"


def _matches_place_query_intent(item_category: str, searchable_text: str, query_intent: Optional[str]) -> bool:
    """Applies lightweight intent filtering to remove obvious false positives."""
    if not query_intent:
        return True

    category_text = _normalize_place_hint_text(item_category)
    searchable = _normalize_place_hint_text(searchable_text)
    if query_intent == "monument_only":
        # "Museums & Monuments" is a broad VisitLisboa taxonomy bucket, not
        # evidence that a candidate is actually a monument.
        category_text = re.sub(r"\bmuseums?\s*&\s*monuments?\b|\bmuseus?\s+e\s+monumentos?\b", " ", category_text)
    haystack = f"{category_text} {searchable}"
    museum_markers = ["museum", "museu", "museums"]
    monument_markers = [
        "monument", "monumento", "monuments", "monumentos",
        "monastery", "mosteiro", "castle", "castelo", "palace", "palacio",
        "church", "igreja", "tower", "torre", "cathedral", "catedral",
        "se catedral", "padrao", "convent", "convento", "roman", "romana",
        "romanas", "ruin", "ruins", "ruina", "ruinas",
    ]

    if query_intent == "museum_only":
        return any(marker in haystack for marker in museum_markers)
    if query_intent == "monument_only":
        return any(marker in haystack for marker in monument_markers)
    if query_intent == "museum_monument":
        return any(marker in haystack for marker in museum_markers + monument_markers)
    if query_intent == "top_attractions":
        return not _is_non_attraction_category(item_category)

    return True


def _fallback_search(query: str, category: str, data: List[Dict], max_results: int) -> List[Dict]:
    """
    Fallback text search when vector store is unavailable.

    Args:
        query: Search query.
        category: Category filter.
        data: JSON data list.
        max_results: Maximum results.

    Returns:
        List of matching items.
    """
    results = []
    query_lower = query.lower() if query else None
    query_tokens = _extract_place_query_tokens(query)
    query_intent = _infer_place_query_intent(query, category)
    location_hints = _extract_place_location_hints(query)
    required_service_terms = _extract_required_service_term_groups(query)
    normalized_query = _normalize_lookup_text(query)
    specific_lookup_phrase = _extract_specific_place_lookup_phrase(query)
    category_only_query = bool(
        category
        and query_lower
        and not query_tokens
        and not location_hints
        and not required_service_terms
        and not specific_lookup_phrase
    )

    for item in data:
        # Category filter
        if category and not _place_category_matches(item.get('category', ''), category):
            continue

        searchable = _build_place_searchable_text(item).lower()
        normalized_searchable = _normalize_place_hint_text(searchable)
        service_anchor_text = _join_user_facing_parts([
            item.get('title', ''),
            item.get('category', ''),
            item.get('location', ''),
            item.get('short_description', ''),
        ])

        geography_text = _join_user_facing_parts([item.get('title', ''), item.get('url', ''), item.get('location', '')])
        if not _place_within_requested_geography(geography_text, query):
            continue

        if not _matches_required_service_terms(service_anchor_text, required_service_terms):
            continue

        location_hint_text = _join_user_facing_parts([
            item.get('title', ''),
            item.get('url', ''),
            item.get('location', ''),
            item.get('address', ''),
            item.get('short_description', ''),
            item.get('full_description', ''),
        ])
        if not _matches_place_location_hints(location_hint_text, location_hints):
            continue

        if query_intent == "museum_only" and not _is_explicit_museum_candidate(
            item.get('title', ''),
            item.get('url', ''),
            searchable,
        ):
            continue

        if not _matches_place_query_intent(item.get('category', ''), item.get('title', ''), query_intent):
            continue

        # Query filter
        if query_lower and not category_only_query:
            if query_tokens:
                matched_tokens, weighted_score = _collect_token_match_stats(query_tokens, normalized_searchable)
                phrase_score = _phrase_similarity_score(specific_lookup_phrase or normalized_query, item.get('title', ''))
                if matched_tokens == 0 and weighted_score <= 0 and phrase_score <= 0:
                    continue
            elif query_lower not in searchable:
                phrase_score = _phrase_similarity_score(normalized_query, item.get('title', ''))
                if phrase_score <= 0:
                    continue

        results.append(item)
        if len(results) >= max_results:
            break

    return results


# ==========================================================================
# LangChain Tools
# ==========================================================================

@tool
def search_cultural_events(
    query: Optional[str] = None,
    category: Optional[str] = None,
    exclude_categories: Optional[str] = None,
    date_filter: Optional[str] = None,
    max_results: int = 10,
    offset: int = 0,
    specific_lookup: bool = False,
    language: Optional[str] = None,
    single_day_only: bool = False,
    excluded_event_urls: Optional[List[str]] = None,
) -> str:
    """
    Search for cultural events in Lisbon with DATE FILTERING.

    This tool finds events and ALWAYS filters by date. If no date is specified,
    defaults to upcoming events in the next 30 days.

    Args:
        query (str, optional): Natural language query describing what you're looking for.
            Examples: 'music concerts', 'art exhibitions', 'family activities',
                     'outdoor events', 'Christmas celebrations', 'fado music'.
        category (str, optional): Filter by event category. Options include:
            'Main Events', 'Exhibitions', 'Music', 'Theater', 'Dance',
            'Cinema', 'Sports', 'Fairs', 'Festivals', 'Gastronomy'.
        exclude_categories (str, optional): Comma-separated event categories
            to exclude from the result set. Useful for negative preferences
            such as "events this week, but no concerts".
        date_filter (str, optional): Date range filter. CRITICAL for temporal queries.
            Options: 'today', 'tomorrow', 'this week', 'next week', 'this weekend',
                    'this month', 'next month', 'January', 'February', etc.
                    Also accepts: 'hoje', 'amanhã', 'esta semana', 'próxima semana',
                    'este fim de semana', 'este mês', 'próximo mês'.
                    Or ISO date: '2025-01-15'.
            Default: 'upcoming' (next 30 days).
        max_results (int): Maximum number of results to return (default: 10).
        offset (int): Number of matching results to skip before returning the next batch.
        specific_lookup (bool): Match a named event by title.
        single_day_only (bool): Require a complete one-day programme, excluding
            recurring events and programmes spanning several dates.
        excluded_event_urls (list[str], optional): Already shown VisitLisboa
            event URLs to exclude before pagination and the result limit.

    Returns:
        str: Formatted list of matching events with dates and links.

    Examples:
        - search_cultural_events(query="concerts", date_filter="next week")
        - search_cultural_events(category="Exhibitions", date_filter="this month")
        - search_cultural_events(date_filter="this weekend") -> Weekend events
    """
    try:
        # Normalize inputs
        query = str(query).strip() if query and str(query).strip() and str(query).lower() != 'none' else None
        category = str(category).strip() if category and str(category).strip() and str(category).lower() != 'none' else None
        exclude_categories = (
            str(exclude_categories).strip()
            if exclude_categories and str(exclude_categories).strip() and str(exclude_categories).lower() != 'none'
            else None
        )
        date_filter = str(date_filter).strip() if date_filter and str(date_filter).strip() and str(date_filter).lower() != 'none' else None
        excluded_category_keys = _parse_excluded_event_categories(exclude_categories)

        if not isinstance(max_results, int) or max_results <= 0:
            max_results = 10
        if not isinstance(offset, int) or offset < 0:
            offset = 0

        render_language = _infer_visitlisboa_output_language(query, language)
        specific_lookup_phrase = _extract_specific_event_lookup_phrase(query)
        category_filter_query = _is_event_category_filter_query(
            query,
            category,
            date_filter,
            specific_lookup_phrase,
            specific_lookup_requested=specific_lookup,
        )
        if category_filter_query:
            specific_lookup_phrase = None
        if specific_lookup and query and not specific_lookup_phrase:
            specific_lookup_phrase = _normalize_lookup_text(query)
        effective_query = specific_lookup_phrase or query
        free_filter_requested = _query_requests_free_events(effective_query or query)
        outdoor_filter_requested = _query_requests_outdoor_events(effective_query or query)
        outdoor_exclusion_requested = _query_excludes_outdoor_events(effective_query or query)
        strict_theme_key = _event_strict_theme_key(effective_query or query)
        if free_filter_requested and effective_query:
            effective_query = re.sub(
                r"\b(?:free(?:\s+entry|\s+admission)?|gratuit[oa]s?|gratis|gr[aá]tis|entrada\s+gratuita)\b",
                " ",
                effective_query,
                flags=re.IGNORECASE,
            )
            effective_query = re.sub(r"\s+", " ", effective_query).strip(" .?!") or None
            if specific_lookup_phrase and not effective_query:
                specific_lookup_phrase = None
        if outdoor_exclusion_requested and effective_query:
            effective_query = _strip_outdoor_event_exclusion_terms(effective_query)
            if specific_lookup_phrase and not effective_query:
                specific_lookup_phrase = None

        # Parse date range. Broad discovery defaults to upcoming, but specific lookups should search across all dates.
        if not date_filter and not specific_lookup_phrase:
            date_filter = _infer_event_date_filter_from_query(query) or 'upcoming'

        start_date, end_date = parse_date_range(date_filter) if date_filter else (None, None)
        if date_filter and not start_date and not end_date:
            return (
                "Não consegui interpretar a data pedida. Indica uma data no formato dia/mês/ano."
                if render_language == 'pt'
                else "I could not interpret the requested date. Give a date in day/month/year format."
            )

        # Logging
        date_connector = "a" if render_language == "pt" else "to"
        display_end_date = end_date - timedelta(days=1) if start_date and end_date else end_date
        date_info = (
            f"{start_date.strftime('%Y-%m-%d') if start_date else 'any'} "
            f"{date_connector} "
            f"{display_end_date.strftime('%Y-%m-%d') if display_end_date else 'any'}"
        )
        logger.info(
            f"search_cultural_events: query='{query}', category='{category}', exclude_categories='{exclude_categories}', effective_query='{effective_query}', dates={date_info}, max={max_results}, offset={offset}"
        )

        # ALWAYS load JSON for date filtering (vector store doesn't filter by date)
        all_events_data = _load_events_json()
        excluded_urls = {
            str(url).split('?', 1)[0].split('#', 1)[0].rstrip('/') for url in excluded_event_urls or []
        }
        events_data = [
            dict(event) for event in all_events_data
            if str(event.get('url') or '').split('?', 1)[0].split('#', 1)[0].rstrip('/') not in excluded_urls
        ]

        if not all_events_data:
            return "❌ Events data not available."

        undated_candidates = [event for event in events_data if not get_event_dates(event)]

        # Step 1: Filter by date FIRST (most important)
        if start_date or end_date:
            events_data = filter_events_by_date(events_data, start_date, end_date)
            logger.info(f"After date filter: {len(events_data)} events")
        if single_day_only:
            events_data = [event for event in events_data if _event_is_single_day(event)]
            undated_candidates = []

        if not events_data:
            if excluded_urls:
                return (
                    '❌ Não encontrei mais eventos confirmados para os mesmos filtros.'
                    if render_language == 'pt'
                    else '❌ No more confirmed events were found for the same filters.'
                )
            if single_day_only:
                return (
                    '❌ Não encontrei eventos confirmados cuja programação dure apenas um dia no período pedido.'
                    if render_language == 'pt'
                    else '❌ No events with a confirmed one-day programme were found in the requested period.'
                )
            # No events in date range
            today = lisbon_now()
            if render_language == "pt":
                if strict_theme_key:
                    return (
                        "❌ Não encontrei eventos confirmados que correspondam a esse tema no período pedido.\n"
                        f"🧭 **Filtro aplicado:** {date_filter} ({date_info}).\n"
                        f"📅 **Data de referência:** {today.strftime('%Y-%m-%d')}\n\n"
                        "💡 Experimenta alargar a janela temporal ou pesquisar por termos próximos como "
                        "'Festas de Lisboa', 'Santos Populares' ou 'Marchas Populares'."
                    )
                return (
                    f"❌ Não encontrei eventos com data confirmada para o filtro '{date_filter}'.\n"
                    f"🧭 **Filtro aplicado:** {date_filter} ({date_info}).\n"
                    f"📅 **Data de referência:** {today.strftime('%Y-%m-%d')}\n\n"
                    "💡 Experimente uma janela temporal mais alargada, como 'este mês' ou 'próximo mês'."
                )
            return (
                f"❌ No confirmed-date events found for the '{date_filter}' filter.\n"
                f"🧭 **Filter used:** {date_filter} ({date_info}).\n"
                f"📅 **Reference date:** {today.strftime('%Y-%m-%d')}\n\n"
                "💡 Try a broader date window such as 'this month' or 'next month'."
            )

        # Step 2: Filter by category
        if category:
            category_keys = _parse_excluded_event_categories(category)
            excluded_category_keys = {
                key for key in excluded_category_keys
                if not any(key == category_key or key in category_key or category_key in key for category_key in category_keys)
            }
            events_data = [e for e in events_data if _event_matches_any_category(e, category_keys)]
            undated_candidates = [e for e in undated_candidates if _event_matches_any_category(e, category_keys)]
            logger.info(f"After category filter: {len(events_data)} events")

        if excluded_category_keys:
            events_data = [
                event for event in events_data
                if not _event_category_is_excluded(event, excluded_category_keys)
            ]
            undated_candidates = [
                event for event in undated_candidates
                if not _event_category_is_excluded(event, excluded_category_keys)
            ]
            logger.info(
                "After excluded-category filter %s: %d events",
                sorted(excluded_category_keys),
                len(events_data),
            )

        if free_filter_requested:
            events_data = [event for event in events_data if _event_matches_free_filter(event)]
            undated_candidates = [event for event in undated_candidates if _event_matches_free_filter(event)]
            logger.info(f"After free-event filter: {len(events_data)} events")

        if outdoor_exclusion_requested:
            events_data = [event for event in events_data if not _event_has_outdoor_context(event)]
            undated_candidates = [event for event in undated_candidates if not _event_has_outdoor_context(event)]
            logger.info(f"After non-outdoor-event filter: {len(events_data)} events")

        if outdoor_filter_requested:
            events_data = [event for event in events_data if _event_has_outdoor_context(event)]
            undated_candidates = [event for event in undated_candidates if _event_has_outdoor_context(event)]
            logger.info(f"After outdoor-event filter: {len(events_data)} events")

        # Step 3: Filter by query (TOKEN-BASED matching for better recall)
        query_scores: Dict[int, float] = {}
        strong_specific_event_ids: set[int] = set()
        if query:
            expanded_tokens = _expand_event_query_tokens(effective_query)

            if specific_lookup_phrase or expanded_tokens:
                def _score_collection(items: List[Dict[str, Any]]) -> Tuple[List[Dict[str, Any]], Dict[int, float], set[int]]:
                    scores: Dict[int, float] = {}
                    matched_items: List[Dict[str, Any]] = []
                    strong_ids: set[int] = set()
                    for item in items:
                        score = _score_event_query_match(
                            item,
                            expanded_tokens,
                            specific_lookup_phrase=specific_lookup_phrase,
                        )
                        if score > 0:
                            scores[id(item)] = score
                            matched_items.append(item)
                            if specific_lookup_phrase and _is_strong_specific_event_match(
                                item,
                                score,
                                specific_lookup_phrase,
                                expanded_tokens,
                            ):
                                strong_ids.add(id(item))
                    return matched_items, scores, strong_ids

                events_data, query_scores, strong_specific_event_ids = _score_collection(events_data)
                undated_candidates, _, _ = _score_collection(undated_candidates)
                logger.info(
                    f"After query filter: {len(events_data)} events (specific_lookup={bool(specific_lookup_phrase)}, tokens={expanded_tokens[:6]})"
                )
            else:
                logger.info(f"Query '{query}' contained only generic terms, skipping text filter.")

        if strict_theme_key:
            events_data = [event for event in events_data if _event_matches_strict_theme(event, strict_theme_key)]
            undated_candidates = [
                event for event in undated_candidates
                if _event_matches_strict_theme(event, strict_theme_key)
            ]
            logger.info("After strict theme filter '%s': %d events", strict_theme_key, len(events_data))

        if _query_requests_lisbon_city_only(query):
            lisbon_city_events = [
                event for event in events_data
                if _event_within_requested_geography(event, query)
            ]
            lisbon_city_undated = [
                event for event in undated_candidates
                if _event_within_requested_geography(event, query)
            ]
            # Applied even when nothing is left: events outside Lisbon would
            # break the restriction the user gave.
            events_data = lisbon_city_events
            undated_candidates = lisbon_city_undated
            logger.info("After Lisbon-city scope filter: %d events", len(events_data))

        exact_lookup_not_found_intro: Optional[str] = None
        if not events_data and specific_lookup_phrase:
            logger.info(
                "Specific event lookup %r had no strong VisitLisboa match; skipping thematic alternatives.",
                specific_lookup_phrase,
            )

        if not events_data:
            localized_date_filter = _localize_event_date_filter(date_filter, language=render_language)
            localized_category = _localize_event_category(category, language=render_language) if category else None
            if specific_lookup_phrase:
                return _build_specific_lookup_fallback_intro(
                    specific_lookup_phrase,
                    language=render_language,
                    content_kind="event",
                )
            if render_language == "pt":
                if strict_theme_key:
                    message = (
                        "❌ Não encontrei eventos confirmados que correspondam a esse tema no período pedido.\n\n"
                        f"🧭 **Filtro aplicado:** {localized_date_filter} ({date_info}), "
                        f"{localized_category or 'todas as categorias'}"
                    )
                    if query:
                        message += f", foco temático: {query}"
                    message += (
                        ".\n\n💡 Experimenta alargar a janela temporal ou pesquisar por termos próximos como "
                        "'Festas de Lisboa', 'Santos Populares' ou 'Marchas Populares'."
                    )
                    return message
                message = (
                    "❌ Não encontrei eventos com data confirmada que correspondam ao filtro pedido.\n\n"
                    f"🧭 **Filtro aplicado:** {localized_date_filter} ({date_info}), {localized_category or 'todas as categorias'}"
                )
                if query:
                    message += f", foco temático: {query}"
                if category:
                    message += (
                        ".\n\n💡 Experimente alargar a janela temporal, remover o termo de zona/tema "
                        "ou pedir eventos nessa categoria sem data fixa."
                    )
                    return message
                suggestion_pool = [
                    ("Music", "música"),
                    ("Exhibitions", "exposições"),
                    ("Theater Opera & Dance", "teatro"),
                    ("Main Events", "festival"),
                    ("Fairs", "feiras"),
                ]
                suggestions = [
                    label for key, label in suggestion_pool
                    if _normalize_event_category_key(key) not in excluded_category_keys
                ][:3]
                if suggestions:
                    message += f".\n\n💡 Experimente termos mais abrangentes, como {', '.join(repr(item) for item in suggestions)}."
                else:
                    message += ".\n\n💡 Experimente alargar a data, a zona ou remover algum filtro."
            else:
                message = (
                    "❌ No confirmed-date events matched the requested filter.\n\n"
                    f"🧭 **Filter used:** {localized_date_filter} ({date_info}), {localized_category or 'all categories'}"
                )
                if query:
                    message += f", theme focus: {query}"
                if category:
                    message += (
                        ".\n\n💡 Try broadening the date range, removing the area/theme term, "
                        "or asking for that category without a fixed date."
                    )
                    return message
                suggestion_pool = [
                    ("Music", "music"),
                    ("Exhibitions", "exhibitions"),
                    ("Theater Opera & Dance", "theatre"),
                    ("Main Events", "festival"),
                    ("Fairs", "fairs"),
                ]
                suggestions = [
                    label for key, label in suggestion_pool
                    if _normalize_event_category_key(key) not in excluded_category_keys
                ][:3]
                if suggestions:
                    message += f".\n\n💡 Try broader terms such as {', '.join(repr(item) for item in suggestions)}."
                else:
                    message += ".\n\n💡 Try broadening the date range, area, or removing one filter."
            if undated_candidates:
                if render_language == "pt":
                    message += (
                        "\n\n⚠️ **Nota sobre a completude da fonte:** "
                        f"{len(undated_candidates)} registo(s) adicional(is) compatíveis foram excluídos porque a fonte ainda não confirma a respetiva data."
                    )
                else:
                    message += (
                        "\n\n⚠️ **Source completeness note:** "
                        f"{len(undated_candidates)} additional matching record(s) were excluded because the source does not confirm their dates yet."
                    )
            return message

        # Step 4: SORT BY TEMPORAL RELEVANCE (CRITICAL!)
        # Ephemeral events (single-day concerts) should rank ABOVE long exhibitions
        for event in events_data:
            event['_relevance_score'] = calculate_temporal_relevance_score(event, start_date)
            event['_duration_days'] = get_event_duration_days(event)
            event['_query_match_score'] = query_scores.get(id(event), 0.0)
            event['_geography_score'] = 1 if _event_within_requested_geography(event, query) else 0
            event['_on_reference_day'] = bool(start_date and _event_overlaps_date_window(
                event, start_date, start_date + timedelta(days=1),
            ))

        if specific_lookup_phrase:
            exact_matches = [event for event in events_data if id(event) in strong_specific_event_ids]
            if exact_matches:
                events_data = exact_matches
                exact_lookup_not_found_intro = None
            else:
                return _build_specific_lookup_fallback_intro(
                    specific_lookup_phrase,
                    language=render_language,
                    content_kind="event",
                )

        if query_scores:
            events_data.sort(
                key=lambda e: (
                    e.get('_geography_score', 0),
                    e.get('_on_reference_day', False),
                    e.get('_query_match_score', 0.0),
                    e.get('_relevance_score', 0.0),
                ),
                reverse=True,
            )
            logger.info(
                "Sorted by geography, query relevance, and temporal score (top geo: %d, query: %.1f, temporal: %.1f)",
                events_data[0].get('_geography_score', 0),
                events_data[0].get('_query_match_score', 0.0),
                events_data[0].get('_relevance_score', 0.0),
            )
        else:
            events_data.sort(
                key=lambda e: (e.get('_geography_score', 0), e.get('_on_reference_day', False), e.get('_relevance_score', 0)),
                reverse=True,
            )
            logger.info(
                "Sorted by geography and temporal relevance (top geo: %d, top temporal score: %.1f)",
                events_data[0].get('_geography_score', 0),
                events_data[0].get('_relevance_score', 0.0),
            )

        if offset >= len(events_data):
            output_parts = _format_event_filter_summary(
                query=query,
                category=category,
                exclude_categories=exclude_categories,
                date_filter=date_filter,
                start_date=start_date,
                end_date=end_date,
                language=render_language,
            )
            if render_language == "pt":
                output_parts.extend(
                    [
                        "",
                        "❌ Já não há mais eventos para mostrar com este filtro.",
                    ]
                )
            else:
                output_parts.extend(
                    [
                        "",
                        "❌ There are no more events to show for this filter window.",
                    ]
                )
            return "\n".join(output_parts).strip()

        # Keep final cards concise and aligned with the response-quality contract.
        display_cap = min(max_results, MAX_USER_FACING_RESULTS)
        display_count = min(display_cap, 2) if exact_lookup_not_found_intro and offset == 0 else display_cap

        # Deduplicate near-identical event entries by (title, first date, venue/location)
        # so the same event scraped from multiple sources or category pages does not
        # appear twice in the same answer.
        deduped_events: List[Dict[str, Any]] = []
        seen_event_keys: set[Tuple[str, str, str]] = set()
        for event in events_data:
            raw_title = _clean_event_title(event.get('title'), event.get('url', '')) or ''
            title_key = re.sub(r"\s+", " ", str(raw_title).strip().lower())
            dates_list = get_event_dates(event) or []
            first_date_key = ''
            if dates_list:
                first = dates_list[0]
                if isinstance(first, dict):
                    first_date_key = str(first.get('start') or first.get('date') or '').strip()
                else:
                    first_date_key = str(first).strip()
            first_date_key = re.sub(r"[T\s]\d{1,2}:\d{2}(?::\d{2})?.*$", "", first_date_key).strip()
            iso_date_match = re.search(r"\b(\d{4}-\d{2}-\d{2})\b", first_date_key)
            if iso_date_match:
                first_date_key = iso_date_match.group(1)
            venue_key = re.sub(
                r"\s+",
                " ",
                str(event.get('venue_name') or event.get('location') or '').strip().lower(),
            )
            dedup_key = (title_key, first_date_key, venue_key)
            if title_key and dedup_key in seen_event_keys:
                continue
            seen_event_keys.add(dedup_key)
            deduped_events.append(event)
        events_data = deduped_events

        # Limit results
        results = events_data[offset : offset + display_count]

        # Format output with contextual filter summary and concise descriptions
        output_parts = _format_event_filter_summary(
            query=query,
            category=category,
            exclude_categories=exclude_categories,
            date_filter=date_filter,
            start_date=start_date,
            end_date=end_date,
            language=render_language,
        )
        if exact_lookup_not_found_intro and offset == 0:
            output_parts = [exact_lookup_not_found_intro, "", *output_parts]
        output_parts.append("")

        for _i, event in enumerate(results, 1):
            title = _localize_event_title(
                _clean_event_title(event.get('title'), event.get('url', '')),
                language=render_language,
            )
            cat = _localize_event_category(event.get('category', 'General'), language=render_language)
            loc = event.get('location', 'Lisbon')
            venue_name = str(event.get('venue_name') or '').strip()
            if venue_name and venue_name.lower() not in loc.lower():
                loc = f"{venue_name}, {loc}"
            dates_str = format_event_dates(
                event,
                language=render_language,
                start_date=start_date,
                end_date=end_date,
            )
            duration = event['_duration_days']
            duration_label = _format_event_duration_label(duration, language=render_language, event=event)
            description_summary = _localize_visitlisboa_description(
                _summarize_event_description(event.get('short_description') or event.get('full_description')),
                language=render_language,
            )
            if "descrição disponível na página oficial" in description_summary.lower():
                description_summary = ""
            price_text = _localize_event_price(event.get('price'), language=render_language)

            event_icon = _event_icon_for_category(cat)
            output_parts.append(f"**{event_icon} {title}**")
            if render_language == "pt":
                output_parts.append(f"    - 🗓️ **Quando:** {dates_str}")
                output_parts.append(f"    - ⏱️ **Duração:** {duration_label}")
                output_parts.append(f"    - 📂 **Categoria:** {cat}")
            else:
                output_parts.append(f"    - 🗓️ **When:** {dates_str}")
                output_parts.append(f"    - ⏱️ **Duration:** {duration_label}")
                output_parts.append(f"    - 📂 **Category:** {cat}")

            if description_summary:
                if render_language == "pt":
                    output_parts.append(f"    - 📝 **Descrição:** {description_summary}")
                else:
                    output_parts.append(f"    - 📝 **Description:** {description_summary}")

            location_lines: List[str] = []
            venue_locations = event.get("venue_locations")
            if isinstance(venue_locations, list) and venue_locations:
                for venue in venue_locations[:2]:
                    if not isinstance(venue, dict):
                        continue
                    venue_label = str(venue.get("venue_name") or "").strip()
                    venue_location = str(venue.get("location") or "").strip()
                    if venue_label and venue_location and venue_label.lower() not in venue_location.lower():
                        location_value = f"{venue_label}, {venue_location}"
                    else:
                        location_value = venue_location or venue_label
                    line = _format_visitlisboa_location_line(
                        location_value,
                        title,
                        language=render_language,
                        label_override="Local" if render_language == "pt" else "Venue",
                    )
                    if line and line not in location_lines:
                        location_lines.append(line)
            else:
                location_line = _format_visitlisboa_location_line(
                    loc,
                    title,
                    language=render_language,
                    label_override="Local" if render_language == "pt" else "Venue",
                )
                if location_line:
                    location_lines.append(location_line)

            output_parts.extend(location_lines)

            # Show price information if available
            if price_text:
                if render_language == "pt":
                    output_parts.append(f"    - 💶 **Preço:** {price_text}")
                else:
                    output_parts.append(f"    - 💶 **Price:** {price_text}")

            official_link = _first_named_http_link(event.get("information_links"))
            if official_link:
                _, official_url = official_link
                official_url = _preserve_source_url(official_url)
                link_text = "Website oficial" if render_language == "pt" else "Official website"
                label = "Website"
                output_parts.append(f"    - 🌐 **{label}:** {_format_markdown_link(link_text, official_url)}")

            # Show buy tickets link if available
            if event.get('buy_tickets_url') and _is_http_url(event.get('buy_tickets_url')):
                if render_language == "pt":
                    output_parts.append(
                        f"    - 🎟️ **Bilhetes:** {_format_markdown_link('Comprar bilhetes', event['buy_tickets_url'])}"
                    )
                else:
                    output_parts.append(
                        f"    - 🎟️ **Tickets:** {_format_markdown_link('Buy tickets', event['buy_tickets_url'])}"
                    )

            if event.get('schedule_notes'):
                localized_schedule_notes = [
                    localized_note
                    for note in event['schedule_notes'][:2]
                    if _clean_user_facing_value(note)
                    for localized_note in [_localize_visitlisboa_schedule_text(note, language=render_language)]
                    if localized_note
                ]
                schedule_summary = "; ".join(localized_schedule_notes)
                if schedule_summary:
                    if render_language == "pt":
                        output_parts.append(f"    - 🕒 **Horários:** {schedule_summary}")
                    else:
                        output_parts.append(f"    - 🕒 **Schedule:** {schedule_summary}")

            if event.get('highlight_links'):
                highlight_titles = " · ".join(
                    _format_markdown_link(
                        str(item.get('title') or "Highlight"),
                        _preserve_source_url(item.get("url")),
                    )
                    or _clean_user_facing_value(item.get("title"))
                    for item in event['highlight_links'][:3]
                    if isinstance(item, dict) and item.get('title')
                )
                if highlight_titles:
                    if render_language == "pt":
                        output_parts.append(f"    - ✨ **Destaques:** {highlight_titles}")
                    else:
                        output_parts.append(f"    - ✨ **Highlights:** {highlight_titles}")

            if event.get('url'):
                details_label = "Mais detalhes" if render_language == "pt" else "More details"
                details_url = _preserve_source_url(event['url'])
                output_parts.append(f"    - 🔗 **{details_label}:** {_format_markdown_link('VisitLisboa', details_url)}")

            output_parts.append("")  # Empty line between events

        if undated_candidates:
            if render_language == "pt":
                output_parts.append(
                    "⚠️ **Nota sobre a completude da fonte:** "
                    f"{len(undated_candidates)} registo(s) adicional(is) compatíveis foram excluídos porque a fonte ainda não confirma a respetiva data."
                )
            else:
                output_parts.append(
                    "⚠️ **Source completeness note:** "
                    f"{len(undated_candidates)} additional matching record(s) were excluded because the source does not confirm their dates yet."
                )

        return "\n".join(output_parts)

    except Exception as e:
        logger.error(f"Error in search_cultural_events: {e}")
        return f"❌ Error searching events: {str(e)}"


@tool
def search_places_attractions(  # pyright: ignore[reportGeneralTypeIssues]
    query: Optional[str] = None,
    category: Optional[str] = None,
    exclude_categories: Optional[str] = None,
    max_results: int = 10,
    offset: int = 0,
    specific_lookup: bool = False,
    language: Optional[str] = None,
) -> str:
    """
    Search for places and attractions in Lisbon using HYBRID search.

    This tool combines:
    1. VisitLisboa semantic search (tourist attractions, restaurants, hotels)
    2. Dados Abertos (public infrastructure: hospitals, schools, parks, etc.)

    Args:
        query (str, optional): Natural language query describing what you're looking for.
            Examples: 'museums with art', 'good restaurants for dinner',
                     'places to see sunset', 'historic monuments', 'beaches nearby',
                     'hospital urgências', 'escola secundária', 'jardim parque'.
        category (str, optional): Filter by place category. Options include:
            'Museums & Monuments', 'Restaurants', 'Hotels', 'View Points',
            'Beaches', 'Shopping', 'Nightlife', 'Parks & Gardens', 'Tours'.
        exclude_categories (str, optional): Broad place categories to exclude,
            e.g. 'Museums' for monument requests that explicitly say no museums.
        max_results (int): Maximum number of results to return (default: 10).
        offset (int): Number of matching results to skip before returning the next batch.
        language (str, optional): Preferred output language (`pt` or `en`).

    Returns:
        str: Formatted list of matching places with descriptions and links.

    Examples:
        - search_places_attractions(query="tower") -> Belém Tower, etc.
        - search_places_attractions(category="Museums") -> All museums
        - search_places_attractions(query="hospital santa maria") -> Hybrid results
    """
    try:
        # Normalize inputs
        query = str(query).strip() if query and str(query).strip() and str(query).lower() != 'none' else None
        category = str(category).strip() if category and str(category).strip() and str(category).lower() != 'none' else None
        exclude_categories = (
            str(exclude_categories).strip()
            if exclude_categories and str(exclude_categories).strip() and str(exclude_categories).lower() != 'none'
            else None
        )
        # "Peixe em Alfama, mas nada de fado": the excluded word must not steer
        # the search, and results of that kind are removed below.
        place_exclusions, uncheckable_exclusions = extract_place_exclusions(query)
        if place_exclusions or uncheckable_exclusions:
            query = strip_place_exclusions(query)
        if (
            category
            and _normalize_place_category_filter(category) in {"museums_monuments", "museums & monuments"}
            and query
            and re.search(
                r"\b(?:walking\s+route|roteiro|itinerary|viewpoints?|miradouros?|"
                r"restaurants?|restaurantes?|caf[eé]s?|food|gastronomia|bairro)\b",
                _normalize_lookup_text(query),
                flags=re.IGNORECASE,
            )
        ):
            logger.info(
                "Ignoring over-specific Museums & Monuments filter for mixed place itinerary query: %r",
                query,
            )
            category = None

        if not isinstance(max_results, int) or max_results <= 0:
            max_results = 10
        if not isinstance(offset, int) or offset < 0:
            offset = 0

        requested_window = max_results + offset
        render_language = _infer_visitlisboa_output_language(query, language)
        requested_category_for_lookup = _normalize_place_category_filter(category)
        broad_restaurant_preference_query = (
            requested_category_for_lookup == "restaurants"
            and bool(_infer_restaurant_preference_flags(query, "food"))
        )
        specific_lookup_query = _extract_specific_place_lookup_phrase(query)
        if specific_lookup and query and not specific_lookup_query and not broad_restaurant_preference_query:
            specific_lookup_query = _normalize_lookup_text(query)
        effective_query = _apply_known_place_lookup_alias(specific_lookup_query or query)
        # A miss names the venue as asked ("Pavilhão do Conhecimento"), not the alias used to search.
        lookup_display_name = query.strip() if specific_lookup and query and len(query.split()) <= 8 else ""
        if specific_lookup_query:
            specific_lookup_query = _apply_known_place_lookup_alias(specific_lookup_query) or specific_lookup_query
        query_intent = _infer_place_query_intent(effective_query or query, category)
        if (
            not category
            and not specific_lookup
            and query_intent in {"food", "traditional_food"}
            and re.search(
                r"\b(?:restaurants?|restaurantes?|marisqueiras?|seafood|marisco|dinner|jantar|lunch|almo[cç]o)\b",
                _normalize_lookup_text(query or ""),
            )
        ):
            # A restaurant request searched without a category returned a
            # history centre and cycle paths; the category keeps it to places to eat.
            category = "Restaurants"
        elif not category and not specific_lookup and re.search(r"\b(?:praias?|beach(?:es)?)\b", _normalize_lookup_text(query or "")):
            # The same holds for beaches, which the catalogue files under surf spots.
            category = "Beaches"
        query_context = query or effective_query or ""
        proximity_reference = _extract_place_proximity_reference(query) or _extract_place_proximity_reference(effective_query)
        if proximity_reference and not specific_lookup:
            specific_lookup_query = None
            effective_query = query
        if (
            _normalize_place_category_filter(category) == "restaurants"
            and re.search(
                r"\b(?:tradicion|traditional|cozinha\s+portuguesa|portuguese\s+cuisine|t[ií]pic[ao]|tipic[ao])\b",
                _normalize_lookup_text(query_context),
            )
        ):
            query_intent = "traditional_food"
        restaurant_preference_flags_for_search = _infer_restaurant_preference_flags(
            effective_query or query,
            query_intent,
        )
        tickets_requested = _query_mentions_tickets(query_context)
        schedule_requested = _query_mentions_schedule(query_context)
        open_today_required = _query_requires_open_today(query_context)
        open_requested_day_required = _query_requires_open_on_requested_day(query_context)

        logger.info(
            f"search_places_attractions: query='{query}', effective_query='{effective_query}', category='{category}', max={max_results}, offset={offset}"
        )
        service_intent_query = (
            _query_topic_without_proximity_reference(effective_query or query)
            if proximity_reference
            else (effective_query or query)
        )
        required_service_terms = _extract_required_service_term_groups(service_intent_query)

        # Check if we should also search Dados Abertos (hybrid mode)
        search_dados_abertos = _should_search_dados_abertos(service_intent_query)
        requested_category_for_hybrid = _normalize_place_category_filter(category)
        if _category_should_suppress_open_data(requested_category_for_hybrid, effective_query or query):
            search_dados_abertos = False
        dados_abertos_results = []

        if search_dados_abertos and (effective_query or query):
            logger.info("Hybrid mode: Query contains Dados Abertos keywords")
            dados_abertos_results = _search_dados_abertos_hybrid(effective_query or query, max_results=requested_window // 2 + 1)
            logger.info(f"Dados Abertos returned {len(dados_abertos_results)} results")

        # =====================================================================
        # STEP 1: Search VisitLisboa (Vector Store)
        # =====================================================================
        visitlisboa_results = []
        kb = _get_vector_store()

        if kb:
            try:
                requested_category = _normalize_place_category_filter(category)
                search_query = effective_query or query or "places and attractions in Lisbon"
                if (
                    requested_category == "restaurants"
                    and restaurant_preference_flags_for_search.get("asian")
                    and not specific_lookup_query
                ):
                    search_query = f"Asian Japanese sushi Chinese Thai Indian restaurants Lisbon {search_query}"
                if query_intent == "top_attractions":
                    search_query = f"iconic attractions monuments viewpoints historic sites {search_query}"
                if category:
                    category_prefix = category
                    if requested_category == "museums & monuments" and query_intent == "museum_only":
                        category_prefix = "Museums"
                    search_query = f"{category_prefix} {search_query}"
                if proximity_reference:
                    if requested_category == "restaurants":
                        search_query = "Restaurants Portuguese cuisine cafés Lisbon"
                    elif requested_category == "view points":
                        search_query = "View Points viewpoints miradouros Lisbon"
                    elif requested_category == "parks & gardens":
                        search_query = "Parks Gardens parks gardens Lisbon"
                    elif requested_category in {"museums & monuments", "museums"}:
                        search_query = "Museums monuments cultural sites Lisbon"
                    elif category:
                        search_query = f"{category} Lisbon"
                    else:
                        search_query = "places attractions Lisbon"

                query_context = query or effective_query or search_query

                token_query = search_query if proximity_reference else (effective_query or search_query)
                query_tokens = _extract_place_query_tokens(token_query)
                location_hints = [] if proximity_reference else _extract_place_location_hints(effective_query or search_query)
                ranking_requested = _query_requests_ranked_places(effective_query or search_query) or query_intent == "top_attractions"
                lisboa_card_requested = _query_mentions_lisboa_card(query_context)
                tickets_requested = _query_mentions_tickets(query_context)
                schedule_requested = _query_mentions_schedule(query_context)

                logger.info(f"search_places_attractions: searching VisitLisboa for '{search_query}'")

                search_k = requested_window * 2
                if (
                    query_intent in {"top_attractions", "museum_monument"}
                    or (query_intent == "museum_only" and ranking_requested)
                ) and not specific_lookup_query:
                    search_k = max(search_k, requested_window * 5, 15)
                if (
                    requested_category == "restaurants"
                    and restaurant_preference_flags_for_search
                    and not specific_lookup_query
                ):
                    search_k = max(search_k, requested_window * 8, 40)
                if proximity_reference and not specific_lookup_query:
                    search_k = max(search_k, requested_window * 8, 40)

                results_with_scores = kb.search_with_scores(
                    query=search_query,
                    k=search_k,
                    collections=[COLLECTION_PLACES]
                )

                RELEVANCE_THRESHOLD = 1.8
                # Fetch more results to allow for re-ranking
                candidate_pool = [r for r in results_with_scores if r[1] <= RELEVANCE_THRESHOLD]

                logger.info(f"VisitLisboa: {len(results_with_scores)} raw, {len(candidate_pool)} candidates for ranking")

                scored_candidates = []

                for doc, vector_score in candidate_pool:
                    metadata = doc.metadata
                    item_category = metadata.get('category', 'General')

                    if requested_category and not _place_category_matches(item_category, requested_category):
                        continue

                    if query_intent == "museum_monument" and _is_service_like_place_category(item_category):
                        continue

                    cleaned_doc_description = _clean_place_description_text(doc.page_content, metadata.get('title', ''))
                    searchable = f"{metadata.get('title', '')} {item_category} {doc.page_content}".lower()
                    normalized_title = _normalize_place_hint_text(metadata.get('title', ''))
                    normalized_searchable = _normalize_place_hint_text(searchable)
                    raw_location = metadata.get('address') or metadata.get('location') or ''
                    full_place_data = _get_place_by_url(metadata.get('url', '')) if metadata.get('url') else None
                    location_text = _join_user_facing_parts([
                        metadata.get('title', ''),
                        metadata.get('url', ''),
                        raw_location,
                        (full_place_data or {}).get('short_description', ''),
                        (full_place_data or {}).get('full_description', ''),
                    ])
                    service_anchor_text = _join_user_facing_parts([
                        metadata.get('title', ''),
                        item_category,
                        metadata.get('url', ''),
                        raw_location,
                        cleaned_doc_description,
                    ])

                    geography_text = _join_user_facing_parts([metadata.get('title', ''), metadata.get('url', ''), raw_location])
                    if not proximity_reference and not _place_within_requested_geography(geography_text, query):
                        continue

                    if not _matches_required_service_terms(service_anchor_text, required_service_terms):
                        continue

                    if not _matches_place_location_hints(location_text, location_hints):
                        continue

                    if query_intent == "museum_only" and not _is_explicit_museum_candidate(
                        metadata.get('title', ''),
                        metadata.get('url', ''),
                        searchable,
                    ):
                        continue

                    if not _matches_place_query_intent(item_category, metadata.get('title', ''), query_intent):
                        continue

                    token_hits, token_weighted_score = _collect_token_match_stats(query_tokens, normalized_searchable)
                    title_hits, title_weighted_score = _collect_token_match_stats(query_tokens, normalized_title)
                    phrase_score = _phrase_similarity_score(token_query, metadata.get('title', ''))

                    if query_tokens and token_hits == 0 and phrase_score <= 0 and vector_score > 1.25:
                        continue

                    # Calculate Rank Score
                    # Formula: (relevance * 0.6) + (rating * 0.3) + (log(reviews) * 0.1)

                    # 1. Relevance: vector_score is distance (lower=better). Invert it.
                    # typical distance 0.2 to 1.5.
                    relevance_val = 1.0 / (1.0 + vector_score)

                    # 2. Rating: Try to find distinct rating in metadata (or default 3.0)
                    # Note: Metadata usually lacks deep rating info unless enriched.
                    # We'll default to 0 if missing, to penalty unrated places slightly, or 3.0 neutral
                    rating_val = float(metadata.get('rating', 0)) or 3.0
                    rating_norm = rating_val / 5.0

                    # 3. Reviews: Log10
                    reviews_val = int(metadata.get('reviews', 0))
                    reviews_log = math.log10(reviews_val + 1) / 5.0  # Max typical ~5

                    if ranking_requested:
                        relevance_weight, rating_weight, reviews_weight = 0.25, 0.45, 0.30
                    else:
                        relevance_weight, rating_weight, reviews_weight = 0.60, 0.30, 0.10

                    category_bonus = 0.22 if requested_category and _place_category_matches(item_category, requested_category) else 0.0
                    title_bonus = min(0.18, title_weighted_score * 0.09)
                    token_bonus = min(0.15, token_weighted_score * 0.05)
                    service_penalty = 0.25 if query_tokens and _is_service_like_place_category(item_category) and query_intent != "accommodation" else 0.0
                    museum_specific_bonus = 0.10 if query_intent == "museum_only" and _is_explicit_museum_candidate(
                        metadata.get('title', ''),
                        metadata.get('url', ''),
                        searchable,
                    ) else 0.0
                    lisboa_card_bonus = 0.18 if lisboa_card_requested and full_place_data and (
                        full_place_data.get('lisboa_card_benefit') or full_place_data.get('lisboa_card_discount')
                    ) else 0.0
                    tickets_bonus = 0.12 if tickets_requested and full_place_data and (
                        full_place_data.get('tickets_offers') or full_place_data.get('contact_info', {}).get('tickets_url')
                    ) else 0.0
                    schedule_bonus = 0.12 if schedule_requested and full_place_data and full_place_data.get('schedules') else 0.0
                    top_attraction_bonus = _top_attraction_category_bonus(item_category) if query_intent == "top_attractions" else 0.0
                    phrase_bonus = min(0.16, phrase_score * 0.16)
                    iconic_title_bonus = 0.0
                    if query_intent == "top_attractions":
                        iconic_markers = [
                            "belem", "jeronimos", "castelo", "sao jorge", "santa justa",
                            "oceanario", "miradouro", "gulbenkian", "maat", "alfama",
                        ]
                        if any(marker in normalized_title for marker in iconic_markers):
                            iconic_title_bonus = 0.08

                    final_score = (
                        (relevance_val * relevance_weight)
                        + (rating_norm * rating_weight)
                        + (reviews_log * reviews_weight)
                        + category_bonus
                        + title_bonus
                        + token_bonus
                        + museum_specific_bonus
                        + lisboa_card_bonus
                        + tickets_bonus
                        + schedule_bonus
                        + top_attraction_bonus
                        + phrase_bonus
                        + iconic_title_bonus
                        - service_penalty
                    )

                    scored_candidates.append({
                        'doc': doc,
                        'vector_score': vector_score,
                        'final_score': final_score,
                        'metadata': metadata,
                        'cleaned_doc_description': cleaned_doc_description,
                    })

                # Sort by FINAL SCORE descending
                scored_candidates.sort(key=lambda x: x['final_score'], reverse=True)

                # Convert to standard format
                selection_window = requested_window
                if tickets_requested or schedule_requested:
                    selection_window = max(requested_window * 4, 12)
                if (
                    requested_category == "restaurants"
                    and restaurant_preference_flags_for_search
                    and not specific_lookup_query
                ):
                    selection_window = max(selection_window, requested_window * 6, 24)
                for item in scored_candidates[:selection_window]:
                    metadata = item['metadata']
                    # Attempt to get real address/location
                    full_place_data = _get_place_by_url(metadata.get('url', '')) if metadata.get('url') else None
                    real_location = (
                        (full_place_data or {}).get('address')
                        or (full_place_data or {}).get('location')
                        or metadata.get('address')
                        or metadata.get('location')
                        or 'Lisbon'
                    )
                    visitlisboa_results.append({
                        'title': metadata.get('title', 'Unknown'),
                        'category': metadata.get('category', 'General'),
                        'location': real_location,
                        'short_description': item['cleaned_doc_description'],
                        'url': metadata.get('url', ''),
                        'source': 'visitlisboa',
                        'score': item['vector_score'],  # Keep original for debug if needed
                        'ranking_score': item['final_score']
                    })

                has_catalog_backing = any(
                    bool(_get_place_by_url(str(result.get("url") or "")))
                    for result in visitlisboa_results
                    if result.get("url")
                )
                if ranking_requested and query_intent == "museum_only" and not location_hints and has_catalog_backing:
                    json_candidates = _fallback_search(
                        query=None,
                        category=category or "Museums & Monuments",
                        data=_load_places_json(),
                        max_results=5000,
                    )
                    json_candidates = [
                        item
                        for item in json_candidates
                        if _is_explicit_museum_candidate(
                            item.get("title", ""),
                            item.get("url", ""),
                            _build_place_searchable_text(item),
                        )
                    ]
                    json_results = [_convert_raw_place_to_result(item) for item in json_candidates]
                    merged_ranked_results: List[Dict[str, Any]] = []
                    seen_ranked_keys: set[str] = set()
                    _append_unique_place_results(merged_ranked_results, visitlisboa_results, seen_ranked_keys)
                    _append_unique_place_results(merged_ranked_results, json_results, seen_ranked_keys)
                    visitlisboa_results = sorted(
                        merged_ranked_results,
                        key=lambda result: _score_ranked_place_result(result, query_intent),
                        reverse=True,
                    )[:requested_window]

            except Exception as e:
                logger.warning(f"Vector search failed: {e}")

        # JSON fallback to improve recall when vector search under-recovers
        should_use_json_fallback = bool(effective_query or query) and (
            not visitlisboa_results
            or bool(specific_lookup_query)
            or query_intent != "top_attractions"
        )
        if should_use_json_fallback and (
            len(visitlisboa_results) < requested_window
            or specific_lookup_query
            or tickets_requested
            or schedule_requested
            or restaurant_preference_flags_for_search
        ):
            fallback_items = _fallback_search(
                query=effective_query or query,
                category=category,
                data=_load_places_json(),
                max_results=5000 if (specific_lookup_query or tickets_requested or schedule_requested or restaurant_preference_flags_for_search) else requested_window * 2,
            )
            fallback_results = [_convert_raw_place_to_result(item) for item in fallback_items]
            if tickets_requested or schedule_requested:
                supplemental_items = _fallback_search(
                    query=None,
                    category=category,
                    data=_load_places_json(),
                    max_results=5000,
                )
                fallback_results.extend(_convert_raw_place_to_result(item) for item in supplemental_items)
            combined_visitlisboa: List[Dict[str, Any]] = []
            seen_visitlisboa_keys: set[str] = set()
            _append_unique_place_results(combined_visitlisboa, visitlisboa_results, seen_visitlisboa_keys)
            # Named lookup must inspect all matching catalogue candidates before
            # its exact-name filter and the final display window are applied.
            fallback_limit = None if (specific_lookup_query or tickets_requested or schedule_requested or restaurant_preference_flags_for_search) else requested_window
            _append_unique_place_results(combined_visitlisboa, fallback_results, seen_visitlisboa_keys, limit=fallback_limit)
            visitlisboa_results = combined_visitlisboa

        if proximity_reference and not specific_lookup:
            # Distance decides the geography, so the pool is the whole catalogue
            # for the category (Sintra monuments for "near Sintra"), without the
            # Lisbon-only filter; untyped searches leave out accommodation and
            # trade-service entries.
            proximity_items = [
                item
                for item in _load_places_json()
                if _place_category_matches(item.get("category", ""), category)
                and (category or not _is_proximity_excluded_category(item.get("category", "")))
            ]
            proximity_results = [_convert_raw_place_to_result(item) for item in proximity_items]
            proximity_pool: List[Dict[str, Any]] = []
            seen_proximity_keys: set[str] = set()
            _append_unique_place_results(proximity_pool, visitlisboa_results, seen_proximity_keys)
            _append_unique_place_results(proximity_pool, proximity_results, seen_proximity_keys)
            ranked_proximity_results, proximity_label = _rank_place_results_by_proximity(
                proximity_pool,
                effective_query or query,
            )
            if proximity_label:
                nearby_results: List[Dict[str, Any]] = []
                for result in ranked_proximity_results:
                    candidate = result
                    if result.get("url") and result.get("source") == "visitlisboa":
                        full_place = _get_place_by_url(result["url"])
                        if full_place:
                            candidate = full_place
                    match_score = _score_specific_place_lookup_match(candidate, proximity_reference)
                    # Leave out the reference place itself ("near Jerónimos Monastery"),
                    # not places that merely carry the area's name ("Torre de Belém").
                    if _is_strong_specific_place_match(match_score, proximity_reference) and _title_is_reference(
                        str(candidate.get("title") or result.get("title") or ""),
                        proximity_reference,
                    ):
                        continue
                    nearby_results.append(result)
                if query_intent == "top_attractions":
                    nearby_results = _rank_top_attractions_near_reference(nearby_results)
                # Cuisine and dietary constraints are checked below. A nearer
                # generic restaurant must not fill the page before that check.
                visitlisboa_results = (
                    nearby_results if restaurant_preference_flags_for_search
                    else nearby_results[: max(requested_window, max_results)]
                )

        if query_intent == "top_attractions" and not (proximity_reference and not specific_lookup):
            supplemental_items = _fallback_search(
                query=None,
                category=category or "Museums & Monuments",
                data=_load_places_json(),
                max_results=5000,
            )
            supplemental_results = [_convert_raw_place_to_result(item) for item in supplemental_items]
            combined_attractions: List[Dict[str, Any]] = []
            seen_attraction_keys: set[str] = set()
            _append_unique_place_results(combined_attractions, visitlisboa_results, seen_attraction_keys)
            _append_unique_place_results(combined_attractions, supplemental_results, seen_attraction_keys)
            geographically_valid_attractions = [
                result
                for result in combined_attractions
                if _place_within_requested_geography(
                    _join_user_facing_parts(
                        [
                            result.get("title", ""),
                            result.get("location", ""),
                            result.get("short_description", ""),
                            result.get("url", ""),
                        ]
                    ),
                    effective_query or query,
                )
            ]
            if geographically_valid_attractions:
                combined_attractions = geographically_valid_attractions
            visitlisboa_results = sorted(
                combined_attractions,
                key=lambda result: _score_ranked_place_result(result, query_intent),
                reverse=True,
            )[:requested_window]

        if query_intent == "traditional_food":
            supplemental_items = _fallback_search(
                query=None,
                category=category or "Restaurants",
                data=_load_places_json(),
                max_results=5000,
            )
            supplemental_results = [_convert_raw_place_to_result(item) for item in supplemental_items]
            combined_traditional: List[Dict[str, Any]] = []
            seen_traditional_keys: set[str] = set()
            _append_unique_place_results(combined_traditional, visitlisboa_results, seen_traditional_keys)
            _append_unique_place_results(combined_traditional, supplemental_results, seen_traditional_keys)
            ranked_traditional_results = sorted(
                combined_traditional,
                key=lambda result: _score_ranked_place_result(result, query_intent),
                reverse=True,
            )
            traditional_location_hints = _extract_place_location_hints(effective_query or query)
            if traditional_location_hints:
                area_ranked_results = [
                    result
                    for result in ranked_traditional_results
                    if _matches_place_location_hints(
                        _join_user_facing_parts(
                            [
                                result.get("title", ""),
                                result.get("location", ""),
                                result.get("short_description", ""),
                                result.get("url", ""),
                            ]
                        ),
                        traditional_location_hints,
                    )
                ]
                if area_ranked_results:
                    ranked_traditional_results = area_ranked_results + [
                        result for result in ranked_traditional_results if result not in area_ranked_results
                    ]
            visitlisboa_results = ranked_traditional_results[:requested_window]

        if required_service_terms:
            visitlisboa_results = [
                result
                for result in visitlisboa_results
                if _matches_required_service_terms(
                    _join_user_facing_parts(
                        [
                            result.get('title', ''),
                            result.get('category', ''),
                            result.get('url', ''),
                            result.get('location', ''),
                            result.get('short_description', ''),
                        ]
                    ),
                    required_service_terms,
                )
            ]

        # =====================================================================
        # STEP 2: Merge Results (VisitLisboa + Dados Abertos)
        # =====================================================================

        # HYBRID STRATEGY: Interleave results from both sources
        # For queries matching Dados Abertos keywords, prioritize those results
        # since the user is likely looking for public infrastructure
        all_results = []
        existing_keys: set[str] = set()

        if search_dados_abertos and dados_abertos_results:
            # User searched for infrastructure -> prioritize Dados Abertos
            # Take half from Dados Abertos, half from VisitLisboa
            da_quota = requested_window // 2 + 1
            vl_quota = requested_window - da_quota + 1

            # Add Dados Abertos first (more relevant for infrastructure queries)
            _append_unique_place_results(all_results, dados_abertos_results[:da_quota], existing_keys)

            # Then add VisitLisboa (tourist-focused, but may have relevant results)
            _append_unique_place_results(all_results, visitlisboa_results[:vl_quota], existing_keys)
        else:
            # Standard tourist query -> prioritize VisitLisboa
            _append_unique_place_results(all_results, visitlisboa_results, existing_keys)

            # Add any Dados Abertos results that don't duplicate
            _append_unique_place_results(all_results, dados_abertos_results, existing_keys)

        explicit_location_hints = _extract_place_location_hints(effective_query or query)
        explicit_outside_location_hints = [
            hint for hint in explicit_location_hints
            if hint in _OUTSIDE_LISBON_CITY_MARKERS
        ]
        if explicit_outside_location_hints:
            matching_outside_area_results = [
                result
                for result in all_results
                if _matches_place_location_hints(
                    _join_user_facing_parts(
                        [
                            result.get("title", ""),
                            result.get("location", ""),
                            result.get("short_description", ""),
                            result.get("url", ""),
                        ]
                    ),
                    explicit_outside_location_hints,
                )
            ]
            if matching_outside_area_results:
                all_results = matching_outside_area_results
            else:
                raw_area_items = [
                    item
                    for item in _load_places_json()
                    if (not category or _place_category_matches(item.get("category", ""), category))
                    and _matches_place_location_hints(
                        _join_user_facing_parts(
                            [
                                item.get("title", ""),
                                item.get("url", ""),
                                item.get("location", ""),
                                item.get("address", ""),
                            ]
                        ),
                        explicit_outside_location_hints,
                    )
                ][:requested_window]
                if raw_area_items:
                    all_results = [_convert_raw_place_to_result(item) for item in raw_area_items]
                else:
                    area_label = ", ".join(dict.fromkeys(explicit_outside_location_hints))
                    return _build_explicit_location_no_results_message(area_label, category, render_language)

        if (effective_query or query) and not proximity_reference:
            geographically_valid_results = [
                result
                for result in all_results
                if _place_within_requested_geography(
                    _join_user_facing_parts(
                        [
                            result.get("title", ""),
                            result.get("location", ""),
                            result.get("short_description", ""),
                            result.get("url", ""),
                        ]
                    ),
                    effective_query or query,
                )
            ]
            if geographically_valid_results:
                # Strong named lookups outrank the Lisbon-city default scope.
                if specific_lookup_query:
                    valid_ids = {id(result) for result in geographically_valid_results}
                    for result in all_results:
                        if id(result) in valid_ids:
                            continue
                        candidate = result
                        if result.get("url") and result.get("source") == "visitlisboa":
                            full_place = _get_place_by_url(result["url"])
                            if full_place:
                                candidate = full_place
                        match_score = _score_specific_place_lookup_match(candidate, specific_lookup_query)
                        if _is_strong_specific_place_match(match_score, specific_lookup_query):
                            geographically_valid_results.append(result)
                all_results = geographically_valid_results

        if (effective_query or query) and not proximity_reference:
            output_location_hints = _extract_place_location_hints(effective_query or query)
            if output_location_hints:
                matching_area_results = [
                    result
                    for result in all_results
                    if _matches_place_location_hints(
                        _join_user_facing_parts(
                            [
                                result.get("title", ""),
                                result.get("location", ""),
                                result.get("short_description", ""),
                                result.get("url", ""),
                            ]
                        ),
                        output_location_hints,
                    )
                ]
                if matching_area_results:
                    all_results = matching_area_results
                elif any(hint in _OUTSIDE_LISBON_CITY_MARKERS for hint in output_location_hints):
                    area_label = ", ".join(dict.fromkeys(output_location_hints))
                    return _build_explicit_location_no_results_message(area_label, category, render_language)
                all_results.sort(
                    key=lambda result: (
                        0 if _matches_place_location_hints(
                            _join_user_facing_parts(
                                [
                                    result.get("title", ""),
                                    result.get("location", ""),
                                    result.get("short_description", ""),
                                    result.get("url", ""),
                                ]
                            ),
                            output_location_hints,
                        ) else 1,
                        -float(result.get("ranking_score") or 0.0),
                    )
                )

        excluded_place_categories = _parse_excluded_place_categories(effective_query or query, exclude_categories)
        if excluded_place_categories:
            filtered_results = [
                result for result in all_results
                if not _place_result_category_is_excluded(result, excluded_place_categories)
            ]
            if filtered_results:
                all_results = filtered_results

        if open_today_required:
            open_today_results = [result for result in all_results if _place_result_is_open_today(result)]
            if open_today_results:
                all_results = open_today_results
        if open_requested_day_required:
            open_requested_day_results = [
                result
                for result in all_results
                if _place_result_is_open_on_requested_day(result, query_context)
            ]
            if open_requested_day_results:
                all_results = open_requested_day_results

        if tickets_requested or schedule_requested:
            all_results.sort(
                key=lambda result: (
                    1 if (not tickets_requested or _place_result_has_ticket_link(result)) else 0,
                    1 if (not schedule_requested or _place_result_has_schedule(result)) else 0,
                    1 if (not open_today_required or _place_result_is_open_today(result)) else 0,
                    1 if (not open_requested_day_required or _place_result_is_open_on_requested_day(result, query_context)) else 0,
                    float(result.get("ranking_score") or 0.0),
                ),
                reverse=True,
            )

        preference_query = effective_query or query
        restaurant_preference_partial_match = False
        restaurant_preference_flags: Dict[str, bool] = {}
        restaurant_output = (
            query_intent in {"food", "traditional_food"}
            or _normalize_place_category_filter(category) == "restaurants"
        )
        if all_results and restaurant_output:
            restaurant_preference_flags = _infer_restaurant_preference_flags(preference_query, query_intent)
            all_results, restaurant_preference_partial_match = _rank_restaurant_results_for_preferences(
                all_results,
                preference_query,
                query_intent,
            )
        all_results, proximity_reference_label = _rank_place_results_by_proximity(
            all_results,
            effective_query or query,
        )
        if all_results and restaurant_output and restaurant_preference_flags:
            all_results, restaurant_preference_partial_match = _rank_restaurant_results_for_preferences(
                all_results,
                preference_query,
                query_intent,
            )
            if restaurant_preference_flags.get("asian") and not any(
                _restaurant_result_has_asian_evidence(result) for result in all_results
            ):
                if render_language == "pt":
                    return (
                        "### 🍽️ **Restaurantes asiáticos**\n\n"
                        "✅ **Resposta direta:** não encontrei restaurantes com cozinha asiática "
                        "confirmada nos dados de locais consultados.\n\n"
                        "---\n\n"
                        "- **Limitação:** não vou listar restaurantes genéricos, tradicionais "
                        "ou internacionais como se fossem asiáticos sem evidência explícita. "
                        "Experimente uma cozinha mais específica, como sushi, japonês, chinês, "
                        "tailandês ou indiano."
                    )
                return (
                    "### 🍽️ **Asian Restaurants**\n\n"
                    "✅ **Direct answer:** I did not find restaurants with confirmed Asian "
                    "cuisine in the consulted places data.\n\n"
                    "---\n\n"
                    "- **Limitation:** I will not list generic, traditional, or international "
                    "restaurants as Asian without explicit evidence. Try a more specific cuisine "
                    "such as sushi, Japanese, Chinese, Thai, or Indian."
                )

        # =====================================================================
        # STEP 3: Format Output
        # =====================================================================

        exact_lookup_not_found_intro: Optional[str] = None

        if specific_lookup_query and all_results:
            exact_matches: List[Dict[str, Any]] = []
            perfect_signature_matches: List[Dict[str, Any]] = []
            requested_signature = _normalize_specific_place_signature(specific_lookup_query)
            for result in all_results:
                candidate = result
                if result.get('url') and result.get('source') == 'visitlisboa':
                    full_place = _get_place_by_url(result['url'])
                    if full_place:
                        candidate = full_place
                score = _score_specific_place_lookup_match(candidate, specific_lookup_query)
                if _is_strong_specific_place_match(score, specific_lookup_query):
                    exact_matches.append(result)
                    if requested_signature and _normalize_specific_place_signature(candidate.get('title')) == requested_signature:
                        perfect_signature_matches.append(result)

            if perfect_signature_matches:
                all_results = perfect_signature_matches
            elif exact_matches:
                all_results = exact_matches
            else:
                exact_lookup_not_found_intro = _build_specific_lookup_fallback_intro(
                    lookup_display_name or specific_lookup_query,
                    language=render_language,
                    content_kind="place",
                )

        if not all_results:
            # Last resort fallback
            if effective_query or query:
                fallback_items = _fallback_search(effective_query or query, category, _load_places_json(), max_results=requested_window)
                if fallback_items:
                    all_results = [_convert_raw_place_to_result(item) for item in fallback_items]
                    if specific_lookup_query and not exact_lookup_not_found_intro:
                        exact_lookup_not_found_intro = _build_specific_lookup_fallback_intro(
                            lookup_display_name or specific_lookup_query,
                            language=render_language,
                            content_kind="place",
                        )

            if not all_results and specific_lookup_query:
                fallback_category = _infer_specific_place_fallback_category(specific_lookup_query, category)
                if fallback_category:
                    fallback_items = _fallback_search(None, fallback_category, _load_places_json(), max_results=requested_window)
                    if fallback_items:
                        all_results = [_convert_raw_place_to_result(item) for item in fallback_items]
                        if not exact_lookup_not_found_intro:
                            exact_lookup_not_found_intro = _build_specific_lookup_fallback_intro(
                                lookup_display_name or specific_lookup_query,
                                language=render_language,
                                content_kind="place",
                            )

            if not all_results and (effective_query or query):
                logger.info("No results from hybrid search, trying direct Dados Abertos")
                from tools.dados_abertos import _search_place_in_datasets_logic
                open_data_results = _search_place_in_datasets_logic(effective_query or query, max_results=requested_window)
                if open_data_results:
                    if specific_lookup_query:
                        normalized_specific_lookup = _normalize_lookup_text(specific_lookup_query)
                        normalized_open_data_output = _normalize_lookup_text(open_data_results)
                        if normalized_specific_lookup and normalized_specific_lookup not in normalized_open_data_output:
                            intro = _build_specific_lookup_fallback_intro(
                                lookup_display_name or specific_lookup_query,
                                language=render_language,
                                content_kind="place",
                            )
                            return f"{intro}\n\n{open_data_results}".strip()
                    return open_data_results

            if specific_lookup_query and not all_results:
                return _build_specific_lookup_fallback_intro(
                    lookup_display_name or specific_lookup_query,
                    language=render_language,
                    content_kind="place",
                )

            if not all_results and render_language == "pt":
                return f"Não foram encontrados locais correspondentes a '{query or 'todos'}' no VisitLisboa ou nos registos de dados abertos."
            if not all_results:
                return f"No places found matching: '{query or 'all'}' in VisitLisboa or Open Data registries."

        # Keep cards concise and aligned with the response-quality contract.
        if exact_lookup_not_found_intro and specific_lookup_query and all_results:
            requested_signature = _normalize_specific_place_signature(specific_lookup_query)
            has_matching_result = any(
                requested_signature
                and requested_signature
                in {
                    _normalize_specific_place_signature(result.get("title")),
                    _normalize_specific_place_signature(
                        _localize_place_title(result.get("title", ""), language=render_language)
                    ),
                    _normalize_specific_place_signature(result.get("name")),
                }
                for result in all_results
            )
            if has_matching_result:
                exact_lookup_not_found_intro = ""

        display_cap = min(max_results, MAX_USER_FACING_RESULTS)
        display_count = min(display_cap, 2) if exact_lookup_not_found_intro and offset == 0 else display_cap

        if query_intent == "top_attractions" and not proximity_reference_label:
            all_results = sorted(
                all_results,
                key=lambda result: _score_ranked_place_result(result, query_intent),
                reverse=True,
            )
        elif query_intent == "top_attractions":
            all_results = _rank_top_attractions_near_reference(all_results)

        excluded_count = 0
        if place_exclusions:
            kept_results = [result for result in all_results if not place_matches_exclusion(result, place_exclusions)]
            excluded_count = len(all_results) - len(kept_results)
            all_results = kept_results
            if not all_results:
                excluded_label = ", ".join(place_exclusions)
                if render_language == "pt":
                    return (
                        f"❌ Não tenho uma opção que cumpra o pedido: os dados de locais que uso não são exaustivos "
                        f"e todos os que encontrei para este pedido são do tipo que excluíste (**{excluded_label}**). "
                        "Posso procurar numa zona próxima ou sem uma das restrições."
                    )
                return (
                    f"❌ I have no option that meets the request: the place data I use is not exhaustive, and every "
                    f"place I found for this request is of the kind you excluded (**{excluded_label}**). "
                    "I can search a nearby area or drop one of the constraints."
                )

        # Limit to the requested window.
        final_results = all_results[offset : offset + display_count]
        if not final_results:
            if render_language == "pt":
                return (
                    f"🧭 **Janela de resultados:** {offset + 1}-{offset + max_results} de {len(all_results)}.\n\n"
                    "❌ Já não há mais locais para mostrar com este filtro."
                )
            return (
                f"🧭 **Result window:** {offset + 1}-{offset + max_results} of {len(all_results)}.\n\n"
                "❌ There are no more places to show for this filter window."
            )

        if render_language == "pt":
            heading = "### 🍽️ **Restaurantes**" if restaurant_output else "### 🏛️ **Locais e atrações**"
            output_parts = [
                heading,
                f"🧭 **Janela de resultados:** {offset + 1}-{offset + len(final_results)} de {len(all_results)}.",
            ]
        else:
            heading = "### 🍽️ **Restaurants**" if restaurant_output else "### 🏛️ **Places and Attractions**"
            output_parts = [
                heading,
                f"🧭 **Result window:** {offset + 1}-{offset + len(final_results)} of {len(all_results)}.",
            ]

        if exact_lookup_not_found_intro and offset == 0:
            output_parts = [exact_lookup_not_found_intro, "", *output_parts]

        if (place_exclusions or uncheckable_exclusions) and offset == 0:
            if place_exclusions:
                excluded_label = ", ".join(place_exclusions)
                output_parts.append(
                    f"🚫 **Exclusão aplicada:** {excluded_label}"
                    + (f" ({excluded_count} resultado(s) retirado(s))." if excluded_count else ".")
                    if render_language == "pt"
                    else f"🚫 **Exclusion applied:** {excluded_label}"
                    + (f" ({excluded_count} result(s) removed)." if excluded_count else ".")
                )
            if uncheckable_exclusions:
                uncheckable_label = ", ".join(f'"{term}"' for term in uncheckable_exclusions)
                output_parts.append(
                    f"ℹ️ **Limitação:** os dados disponíveis não dizem quão turístico, caro ou movimentado é cada local, "
                    f"por isso não consigo filtrar {uncheckable_label}; mostro os que cumprem o resto do pedido."
                    if render_language == "pt"
                    else f"ℹ️ **Limitation:** the available data does not say how touristy, expensive, or busy each place is, "
                    f"so I cannot filter {uncheckable_label}; I show those that meet the rest of the request."
                )

        if offset == 0 and not proximity_reference_label and _query_requests_ranked_places(query):
            output_parts.append(
                "📏 **Ordenação:** pela avaliação e pelo número de avaliações nos dados disponíveis; "
                "não reflete o número de visitantes nem uma lista oficial."
                if render_language == "pt"
                else "📏 **Sorting:** by rating and number of reviews in the available data; "
                "it does not reflect visitor numbers or an official list."
            )

        if proximity_reference_label and offset == 0:
            if render_language == "pt":
                ordering_text = (
                    f"\U0001f4cf **Ordenação:** preferências pedidas priorizadas; "
                    f"distância a **{proximity_reference_label}** usada como contexto."
                    if restaurant_preference_flags
                    else f"\U0001f4cf **Ordenação:** resultados com localização resolvida priorizados por distância a **{proximity_reference_label}**."
                )
                output_parts.append(ordering_text)
            else:
                ordering_text = (
                    f"\U0001f4cf **Sorting:** requested preferences are prioritised; "
                    f"distance from **{proximity_reference_label}** is used as context."
                    if restaurant_preference_flags
                    else f"\U0001f4cf **Sorting:** results with resolved locations are prioritised by distance from **{proximity_reference_label}**."
                )
                output_parts.append(ordering_text)

        if restaurant_preference_partial_match and offset == 0:
            preference_note = _build_restaurant_preference_note(
                preference_query,
                language=render_language,
            )
            if preference_note:
                output_parts.extend(["", preference_note])

        for _i, place in enumerate(final_results, 1):
            title = _localize_place_title(place.get('title', 'Unknown'), language=render_language)
            cat = _localize_place_category(place.get('category', 'General'), language=render_language)
            source = place.get('source', 'unknown')

            # Try to get full data from JSON for richer output
            full_data = None
            if place.get('url') and source == 'visitlisboa':
                full_data = _get_place_by_url(place['url'])
            loc = (
                (full_data or {}).get('address')
                or (full_data or {}).get('location')
                or place.get('address')
                or place.get('location')
                or 'Lisbon'
            )

            # Source indicator. Use the resolved display category when the raw
            # category is missing OR empty (≈170 places carry an empty category
            # string), so a restaurant never falls back to the generic 🏛️ icon.
            place_icon = _place_icon_for_category(place.get('category') or cat)
            output_parts.append("")
            output_parts.append(f"**{place_icon} {title}**")

            description_text = _clean_place_description_text(
                (full_data.get('short_description') if full_data else None) or place.get('short_description'),
                title,
            )
            description_text = _localize_visitlisboa_description(
                description_text,
                language=render_language,
            )
            known_description = _known_place_description(title, language=render_language)
            generic_description = _normalize_lookup_text(description_text) in {
                "descricao disponivel na pagina oficial do local",
                "description available on the official place page",
            }
            if known_description and (not description_text or generic_description):
                description_text = known_description
            elif generic_description:
                description_text = ""
            if description_text:
                desc = description_text[:220]
                if len(description_text) > 220:
                    desc = desc.rsplit(" ", 1)[0].rstrip(" ,;:.") + "…"
                description_label = "Descrição" if render_language == "pt" else "Description"
                output_parts.append(f"    - 📝 **{description_label}:** {desc}")

            output_parts.append(f"    - 📂 **{'Categoria' if render_language == 'pt' else 'Category'}:** {cat}")

            location_line = _format_visitlisboa_location_line(loc, title, language=render_language)
            exact_coordinates = _place_result_coordinates_for_proximity(place)
            if location_line and exact_coordinates and not exact_coordinates[2]:
                location_line = re.sub(
                    r"query=[^)]*\)",
                    f"query={exact_coordinates[0]:.6f},{exact_coordinates[1]:.6f})",
                    location_line,
                    count=1,
                )
            if location_line:
                output_parts.append(location_line)
            elif place.get('lat') and place.get('lon'):
                map_label = "Mapa" if render_language == "pt" else "Map"
                address_label = "Localização" if render_language == "pt" else "Location"
                coordinate_line = _format_coordinates_location_line(place.get('lat'), place.get('lon'), address_label, map_label)
                if coordinate_line:
                    output_parts.append(coordinate_line)
            if place.get("_distance_km") is not None:
                distance_label = "Distância" if render_language == "pt" else "Distance"
                reference_label = place.get("_distance_reference") or proximity_reference_label
                try:
                    distance_value = float(place["_distance_km"])
                    distance_text = (
                        f"~{distance_value:.1f} km"
                        if place.get("_distance_approximate")
                        else f"{distance_value:.2f} km"
                    )
                except (TypeError, ValueError):
                    distance_text = ""
                if distance_text and reference_label:
                    connector = "de" if render_language == "pt" else "from"
                    output_parts.append(
                        f"    - \U0001f4cf **{distance_label}:** {distance_text} {connector} {reference_label}"
                    )

            feature_summary = _format_compact_feature_summary(
                full_data.get("features") if full_data else None,
                language=render_language,
                priority_flags=restaurant_preference_flags,
            )
            if feature_summary:
                label = "Características" if render_language == "pt" else "Features"
                output_parts.append(f"    - ✨ **{label}:** {feature_summary}")

            # Schedule/opening hours (from enriched data)
            if full_data and full_data.get('schedules'):
                for preview in _format_place_schedule_previews(
                    full_data['schedules'],
                    query or effective_query,
                    language=render_language,
                ):
                    label = "Horário" if render_language == "pt" else "Hours"
                    output_parts.append(f"    - 🕒 **{label}:** {preview}")

            # Tickets/prices (from enriched data)
            price_values: List[str] = []
            lisboa_card_benefit = None
            if full_data:
                lisboa_card_benefit = full_data.get('lisboa_card_benefit') or full_data.get('lisboa_card_discount')
            if lisboa_card_benefit:
                localized_benefit = _localize_place_value_text(lisboa_card_benefit, language=render_language)
                if localized_benefit:
                    price_values.append(localized_benefit)
            if full_data and full_data.get('tickets_offers'):
                tickets = full_data['tickets_offers']
                if tickets.get('description'):
                    price_desc = _compact_place_ticket_price_text(tickets['description'], language=render_language)
                    if price_desc:
                        price_values.append(price_desc)
            if price_values:
                label = "Preço" if render_language == "pt" else "Price"
                output_parts.append(f"    - 💶 **{label}:** {'; '.join(dict.fromkeys(price_values))}")

            if full_data and full_data.get('tickets_offers') and full_data['tickets_offers'].get('links'):
                ticket_link = _first_ticket_http_link(full_data['tickets_offers'].get('links'))
                if ticket_link:
                    _, ticket_url = ticket_link
                    if render_language == "pt":
                        output_parts.append(f"    - 🎟️ **Bilhetes:** {_format_markdown_link('Comprar bilhetes', ticket_url)}")
                    else:
                        output_parts.append(f"    - 🎟️ **Tickets:** {_format_markdown_link('Buy tickets', ticket_url)}")
            elif full_data and full_data.get('contact_info', {}).get('tickets_url') and _query_mentions_tickets(query or effective_query):
                tickets_url = full_data['contact_info']['tickets_url']
                if _is_ticket_http_link("", tickets_url):
                    if render_language == "pt":
                        output_parts.append(f"    - 🎟️ **Bilhetes:** {_format_markdown_link('Comprar bilhetes', tickets_url)}")
                    else:
                        output_parts.append(f"    - 🎟️ **Tickets:** {_format_markdown_link('Buy tickets', tickets_url)}")

            # TripAdvisor rating (from enriched data)
            if full_data and full_data.get('tripadvisor'):
                ta = full_data['tripadvisor']
                if ta.get('rating'):
                    reviews_label = "avaliações" if render_language == "pt" else "reviews"
                    rating_value = _clean_user_facing_value(ta.get('rating'))
                    reviews_count = _clean_user_facing_value(ta.get('reviews_count'))
                    rating_label = "Avaliação" if render_language == "pt" else "Rating"
                    if reviews_count:
                        output_parts.append(f"    - ⭐ **{rating_label}:** TripAdvisor {rating_value}/5 ({reviews_count} {reviews_label})")
                    else:
                        output_parts.append(f"    - ⭐ **{rating_label}:** TripAdvisor {rating_value}/5")

            # Contact info (from enriched data)
            if full_data and full_data.get('contact_info'):
                contact = full_data['contact_info']
                if contact.get('phone'):
                    phone_link = _format_phone_link(contact.get('phone'))
                    if phone_link:
                        label = "Telefone" if render_language == "pt" else "Phone"
                        output_parts.append(f"    - 📞 **{label}:** {phone_link}")
                if contact.get('email'):
                    email = _clean_user_facing_value(contact.get('email'))
                    if email:
                        label = "Email"
                        output_parts.append(f"    - ✉️ **{label}:** [{email}](mailto:{email})")
                # A "website" that is the VisitLisboa page itself is the details
                # link below, not the venue's official site.
                if (
                    contact.get('website')
                    and _is_http_url(contact.get('website'))
                    and "visitlisboa.com" not in str(contact.get('website')).lower()
                ):
                    label = "Website"
                    link_text = "Website oficial" if render_language == "pt" else "Official website"
                    output_parts.append(f"    - 🌐 **{label}:** {_format_markdown_link(link_text, contact.get('website'))}")

            if place.get('url'):
                details_label = "Mais detalhes" if render_language == "pt" else "More details"
                details_url = _preserve_source_url(place['url'])
                output_parts.append(f"    - 🔗 **{details_label}:** {_format_markdown_link('VisitLisboa', details_url)}")

        output_text = "\n".join(output_parts)
        if (
            restaurant_output
            and restaurant_preference_flags.get("vegetarian")
            and not _RESTAURANT_VEGETARIAN_EVIDENCE_RE.search(_normalize_lookup_text(output_text))
        ):
            if render_language == "pt":
                output_text += (
                    "\n\n⚠️ **Limitação:** os dados disponíveis não confirmam opções vegetarianas/vegan "
                    "para os resultados listados."
                )
            else:
                output_text += (
                    "\n\n⚠️ **Limitation:** the available data does not confirm vegetarian/vegan options "
                    "for the listed results."
                )
        return output_text

    except Exception as e:
        logger.error(f"Error in search_places_attractions: {e}")
        return f"❌ Error searching places: {str(e)}"


@tool
def get_event_categories(language: str = "en") -> str:
    """
    Get all available event categories from VisitLisboa data.

    Args:
        language: Output language, either ``"en"`` or ``"pt"``.

    Use this tool to discover what types of events are available
    before searching for specific events.

    Returns:
        str: List of event categories with counts.
    """
    try:
        logger.info("get_event_categories called")

        events_data = _load_events_json()

        if not events_data:
            return "❌ Events data not available."

        # Count events by category
        category_counts = {}
        for event in events_data:
            cat = event.get('category', 'Uncategorized')
            category_counts[cat] = category_counts.get(cat, 0) + 1

        # Sort by count
        sorted_categories = sorted(category_counts.items(), key=lambda x: x[1], reverse=True)

        is_pt = str(language or "en").lower().startswith("pt")
        event_word = "evento" if is_pt else "event"
        event_word_plural = "eventos" if is_pt else "events"
        title = "Categorias de Eventos em Lisboa" if is_pt else "Event Categories in Lisbon"
        emoji_map = {
            "music": "🎵",
            "exhibitions": "🖼️",
            "main events": "🎟️",
            "fairs": "🎪",
            "festivals": "🎉",
            "others": "📌",
            "theater opera & dance": "🎭",
            "theatre opera & dance": "🎭",
            "sports": "⚽",
            "cinema": "🎬",
            "uncategorized": "📁",
        }

        output_parts = [f"### 🎭 **{title}**\n"]
        for cat, count in sorted_categories:
            normalized_cat = _normalize_lookup_text(cat)
            emoji = emoji_map.get(normalized_cat, "📌")
            label = _localize_event_category(cat, language="pt") if is_pt else str(cat).strip()
            if not label or normalized_cat == "uncategorized":
                label = "Sem categoria" if is_pt else "Uncategorized"
            noun = event_word if count == 1 else event_word_plural
            output_parts.append(f"- {emoji} **{label}:** {count} {noun}")

        total_label = "Total de eventos" if is_pt else "Total events"
        tip = (
            "💡 **Dica:** Podes perguntar por uma categoria específica para resultados com datas e locais."
            if is_pt
            else "💡 **Tip:** Ask for a specific category to get dated events and venues."
        )
        output_parts.append(f"\n📊 **{total_label}:** {len(events_data)}")
        output_parts.append(f"\n{tip}")

        return "\n".join(output_parts)

    except Exception as e:
        logger.error(f"Error in get_event_categories: {e}")
        return f"❌ Error getting event categories: {str(e)}"


@tool
def get_place_categories(language: str = "en") -> str:
    """
    Get all available place categories from VisitLisboa data.

    Args:
        language: Output language, either ``"en"`` or ``"pt"``.

    Use this tool to discover what types of places/attractions are available
    before searching for specific places.

    Returns:
        str: List of place categories with counts.
    """
    try:
        logger.info("get_place_categories called")

        places_data = _load_places_json()

        if not places_data:
            return "❌ Places data not available."

        is_pt = str(language or "en").lower().startswith("pt")
        category_counts = {}
        title = "Categorias de Locais Disponíveis" if is_pt else "Available Place Categories"
        place_word = "local" if is_pt else "place"
        place_word_plural = "locais" if is_pt else "places"
        category_groups = [
            {
                "keys": {"museums", "museums & monuments", "monuments"},
                "emoji": "🏛️",
                "en": "Museums & Monuments",
                "pt": "Museus e Monumentos",
                "en_examples": "Museums, monuments, heritage sites.",
                "pt_examples": "Museus, monumentos e património histórico.",
            },
            {
                "keys": {"tours", "only in lisbon", "attractions"},
                "emoji": "✨",
                "en": "Tours & Experiences",
                "pt": "Visitas e Experiências",
                "en_examples": "Guided tours, classic Lisbon experiences, attractions.",
                "pt_examples": "Visitas guiadas, experiências clássicas de Lisboa e atrações.",
            },
            {
                "keys": {"view points", "nature", "gardens & parks", "parks"},
                "emoji": "🌅",
                "en": "Viewpoints & Nature",
                "pt": "Miradouros e Natureza",
                "en_examples": "Viewpoints, parks, gardens, open-air places.",
                "pt_examples": "Miradouros, parques, jardins e espaços ao ar livre.",
            },
            {
                "keys": {"restaurants", "restaurant"},
                "emoji": "🍽️",
                "en": "Food & Restaurants",
                "pt": "Restaurantes e Gastronomia",
                "en_examples": "Restaurants and food-focused places.",
                "pt_examples": "Restaurantes e locais ligados à gastronomia.",
            },
            {
                "keys": {
                    "hotel",
                    "apartments & hotel apartments",
                    "local & rural accommodation",
                    "guest houses",
                    "hostels",
                    "pousadas",
                    "camping",
                },
                "emoji": "🏨",
                "en": "Hotels & Accommodation",
                "pt": "Hotéis e Alojamento",
                "en_examples": "Hotels, guest houses, hostels, apartments and local accommodation.",
                "pt_examples": "Hotéis, guest houses, hostels, apartamentos e alojamento local.",
            },
            {
                "keys": {"shopping", "tourist offices"},
                "emoji": "🛍️",
                "en": "Shopping & Visitor Services",
                "pt": "Compras e Apoio ao Visitante",
                "en_examples": "Shopping areas and tourist information offices.",
                "pt_examples": "Zonas de compras e postos de informação turística.",
            },
            {
                "keys": {"tejo cruises"},
                "emoji": "⛵",
                "en": "River Cruises",
                "pt": "Cruzeiros no Tejo",
                "en_examples": "Tagus river cruise options.",
                "pt_examples": "Opções de cruzeiros no rio Tejo.",
            },
            {
                "keys": {
                    "18 holes",
                    "9 holes",
                    "golf",
                    "golfs links & sea view",
                    "other sports",
                    "running",
                    "water sports",
                    "surf spots",
                    "national surf reserve",
                    "beaches",
                },
                "emoji": "🏄",
                "en": "Sports, Beaches & Outdoor Activities",
                "pt": "Desporto, Praias e Atividades ao Ar Livre",
                "en_examples": "Golf, running, surf, water sports, beaches and outdoor activity places.",
                "pt_examples": "Golfe, corrida, surf, desportos aquáticos, praias e locais ao ar livre.",
            },
            {
                "keys": {"fado", "bars & nightlife", "cultural centres", "cultural centers", "cultural centres & trips"},
                "emoji": "🎵",
                "en": "Culture & Nightlife",
                "pt": "Cultura e Vida Noturna",
                "en_examples": "Fado, nightlife and cultural venues.",
                "pt_examples": "Fado, vida noturna e espaços culturais.",
            },
        ]
        output_parts = [f"### 🏛️ **{title}**\n"]

        # Count places by category
        for place in places_data:
            cat = place.get('category', 'Uncategorized')
            category_counts[cat] = category_counts.get(cat, 0) + 1

        normalized_counts = {
            _normalize_lookup_text(cat): count
            for cat, count in category_counts.items()
            if _normalize_lookup_text(cat) not in {"uncategorized", "dmcs & pcos", "18 holes"}
        }

        covered_keys: set[str] = set()
        for group in category_groups:
            count = sum(normalized_counts.get(key, 0) for key in group["keys"])
            if count <= 0:
                continue
            covered_keys.update(group["keys"])
            noun = place_word if count == 1 else place_word_plural
            label = group["pt"] if is_pt else group["en"]
            examples = group["pt_examples"] if is_pt else group["en_examples"]
            output_parts.append(f"- {group['emoji']} **{label}:** {count} {noun}")
            output_parts.append(f"    - {examples}")

        remaining_count = sum(
            count for key, count in normalized_counts.items()
            if key not in covered_keys and count > 0
        )
        if remaining_count:
            label = "Outras categorias especializadas" if is_pt else "Other specialist categories"
            output_parts.append(f"- 📌 **{label}:** {remaining_count} {place_word_plural}")

        total_label = "Total de locais" if is_pt else "Total places"
        tip = (
            "💡 **Dica:** Podes perguntar por uma categoria específica para receber locais concretos e verificados."
            if is_pt
            else "💡 **Tip:** Ask for a specific category to get concrete, verified places."
        )
        output_parts.append(f"\n📊 **{total_label}:** {len(places_data)}")
        output_parts.append(f"\n{tip}")

        return "\n".join(output_parts)

    except Exception as e:
        logger.error(f"Error in get_place_categories: {e}")
        return f"❌ Error getting place categories: {str(e)}"


@tool
def search_lisbon_knowledge(
    query: str,
    max_results: int = 5
) -> str:
    """
    Search across ALL Lisbon knowledge bases using semantic search.

    This is the most comprehensive search tool. It searches the PDF guide,
    places, and events databases simultaneously using AI-powered semantic search.

    Args:
        query (str): Natural language query. Examples:
            'What is the Lisboa Card?', 'Best viewpoints in Lisbon',
            'Traditional Portuguese restaurants', 'Public transport tips'.
        max_results (int): Maximum results per source (default: 5).

    Returns:
        str: Combined results from PDF guide, places, and events.

    Examples:
        - search_lisbon_knowledge("Lisboa Card benefits")
        - search_lisbon_knowledge("getting from airport to center")
        - search_lisbon_knowledge("best places to eat pasteis de nata")
    """
    try:
        query = str(query).strip() if query else "Lisbon tourism information"
        if not isinstance(max_results, int) or max_results <= 0:
            max_results = 5

        logger.info(f"search_lisbon_knowledge: query='{query}', max={max_results}")

        kb = _get_vector_store()

        if not kb:
            return "❌ Vector store not available. Try search_cultural_events or search_places_attractions instead."

        focus = _infer_lisbon_knowledge_focus(query)
        per_source_limit = max(1, min(4, max_results))
        candidate_limit = max(per_source_limit + 1, 4)

        try:
            pdf_results = kb.search_with_scores(
                query=query,
                k=candidate_limit,
                collections=[COLLECTION_PDF],
            )
            places_results = kb.search_with_scores(
                query=query,
                k=candidate_limit,
                collections=[COLLECTION_PLACES],
            )
            events_results = kb.search_with_scores(
                query=query,
                k=candidate_limit,
                collections=[COLLECTION_EVENTS],
            )
        except Exception as e:
            logger.error(f"search_lisbon_knowledge search error: {e}")
            return f"❌ Search failed: {str(e)}. Try search_cultural_events or search_places_attractions instead."

        if not pdf_results and not places_results and not events_results:
            return f"No results found for: '{query}'"

        output_parts = ["🔍 **Lisbon Knowledge Search Results:**\n"]
        output_parts.append(f"Query: \"{query}\"\n")

        ordered_sections = {
            "guide": [
                ("📚", "Guide / PDF Knowledge", pdf_results),
                ("🏛️", "Related Places", places_results),
                ("📅", "Related Events", events_results),
            ],
            "places": [
                ("🏛️", "Related Places", places_results),
                ("📚", "Guide / PDF Knowledge", pdf_results),
                ("📅", "Related Events", events_results),
            ],
            "events": [
                ("📅", "Related Events", events_results),
                ("🏛️", "Related Places", places_results),
                ("📚", "Guide / PDF Knowledge", pdf_results),
            ],
            "general": [
                ("📚", "Guide / PDF Knowledge", pdf_results),
                ("🏛️", "Related Places", places_results),
                ("📅", "Related Events", events_results),
            ],
        }[focus]

        shown_count = 0
        for icon, heading, scored_results in ordered_sections:
            if not scored_results:
                continue

            output_parts.append(f"\n{icon} **{heading}:**")
            for doc, _score in scored_results[:per_source_limit]:
                title = str(doc.metadata.get('title', 'Unknown')).strip()
                snippet = _extract_knowledge_doc_snippet(doc)
                if snippet and title and title.lower() not in snippet.lower():
                    output_parts.append(f"   • **{title}** — {snippet}")
                elif snippet:
                    output_parts.append(f"   • {snippet}")
                else:
                    output_parts.append(f"   • **{title}**")
                shown_count += 1

        output_parts.append(
            f"\n\n📊 **Result slices shown:** {shown_count} "
            f"({min(len(pdf_results), per_source_limit)} guide, {min(len(places_results), per_source_limit)} places, {min(len(events_results), per_source_limit)} events)"
        )

        return "\n".join(output_parts)

    except Exception as e:
        logger.error(f"Error in search_lisbon_knowledge: {e}")
        return f"❌ Error searching knowledge base: {str(e)}"


def search_guide_passages(query: str, max_results: int = 4) -> List[Dict[str, Any]]:
    """Return whole Lisboa Card guide passages for a request.

    ``search_lisbon_knowledge`` shows short snippets; an answer written from
    the guide needs each passage complete.

    Args:
        query: Natural language request.
        max_results: Number of passages to return.

    Returns:
        List[Dict[str, Any]]: ``text`` and ``page`` of each passage, best match
        first; empty when semantic search is unavailable.
    """
    kb = _get_vector_store()
    if not kb:
        return []
    try:
        results = kb.search_with_scores(query=str(query or "").strip(), k=max_results, collections=[COLLECTION_PDF])
    except Exception as exc:
        logger.warning("Lisboa Card guide search failed: %s", exc)
        return []
    return [
        {"text": " ".join(str(doc.page_content or "").split()), "page": doc.metadata.get("page")}
        for doc, _score in results
    ]


# ==========================================================================
# Test Block
# ==========================================================================
if __name__ == "__main__":
    print("\n" + "=" * 70)
    print("\033[1m🧪 COMPREHENSIVE TEST: VisitLisboa Semantic Search Tools\033[0m")
    print("=" * 70)

    test_results = {"passed": 0, "failed": 0, "total": 0}

    def run_test(test_name: str, test_func, *args, **kwargs):
        """Helper to run tests with error handling."""
        test_results["total"] += 1
        print(f"\n\033[1m{'─' * 70}\033[0m")
        print(f"\033[1;36m🔬 TEST {test_results['total']}: {test_name}\033[0m")
        print(f"{'─' * 70}")
        try:
            result = test_func(*args, **kwargs)
            print(result)
            test_results["passed"] += 1
            print("\n\033[1;32m✅ PASSED\033[0m")
            return result
        except Exception as e:
            print(f"\n\033[1;31m❌ FAILED: {str(e)}\033[0m")
            test_results["failed"] += 1
            return None

    # =========================================================================
    # CATEGORY DISCOVERY TESTS
    # =========================================================================
    # TEST 1: Get Event Categories
    run_test(
        "Get Event Categories",
        get_event_categories.invoke,
        {}
    )
    # TEST 2: Get Place Categories
    run_test(
        "Get Place Categories",
        get_place_categories.invoke,
        {}
    )

    # =========================================================================
    # EVENT SEARCH TESTS (with different date filters)
    # CRITICAL: Verifying TEMPORAL RELEVANCE - ephemeral events should rank first!
    # =========================================================================
    # TEST 3: Search Events - Semantic Query (Music)
    # .NOTE: Should find concerts/music events via token matching + synonyms
    run_test(
        "Search Events - Semantic Query (Music) [TESTS TOKEN MATCHING]",
        search_cultural_events.invoke,
        {"query": "music concerts", "max_results": 3}
    )

    # TEST 4: Search Events - By Category (Exhibitions)
    # .NOTE: Even exhibitions should be sorted by temporal relevance
    run_test(
        "Search Events - By Category (Exhibitions) [TESTS DURATION SORTING]",
        search_cultural_events.invoke,
        {"category": "Exhibitions", "max_results": 3}
    )

    # TEST 5: Search Events - This Week
    # .CRITICAL: Single-day events should appear BEFORE long exhibitions!
    run_test(
        "Search Events - This Week [TESTS TEMPORAL RELEVANCE]",
        search_cultural_events.invoke,
        {"date_filter": "this week", "max_results": 5}
    )

    # TEST 6: Search Events - This Weekend
    run_test(
        "Search Events - This Weekend [TESTS TEMPORAL RELEVANCE]",
        search_cultural_events.invoke,
        {"date_filter": "this weekend", "max_results": 5}
    )

    # TEST 7: Search Events - Next Month
    run_test(
        "Search Events - Next Month",
        search_cultural_events.invoke,
        {"date_filter": "next month", "max_results": 3}
    )

    # TEST 8: Search Events - Today
    # CRITICAL: Only TODAY events, single-day performances prioritized
    run_test(
        "Search Events - Today [CRITICAL: EPHEMERAL FIRST]",
        search_cultural_events.invoke,
        {"date_filter": "today", "max_results": 5}
    )

    # =========================================================================
    # PLACE SEARCH TESTS (including Dados Abertos fallback)
    # =========================================================================
    # TEST 9: Search Places - Semantic Query
    run_test(
        "Search Places - Semantic Query (Museums)",
        search_places_attractions.invoke,
        {"query": "historic museums art", "max_results": 3}
    )

    # TEST 10: Search Places - By Category
    run_test(
        "Search Places - By Category (Restaurants)",
        search_places_attractions.invoke,
        {"category": "Restaurant", "max_results": 3}
    )

    # TEST 11: Search Places - View Points
    run_test(
        "Search Places - View Points",
        search_places_attractions.invoke,
        {"query": "panoramic views sunset", "max_results": 3}
    )

    # TEST 12: HYBRID SEARCH - Hospital (VisitLisboa + Dados Abertos)
    # .NOTE: "hospital" keyword triggers hybrid mode, combining tourist data
    # with public infrastructure from Lisboa Aberta (GPS coords included)
    run_test(
        "HYBRID SEARCH - Hospital (VisitLisboa + Dados Abertos)",
        search_places_attractions.invoke,
        {"query": "hospital", "max_results": 5}
    )

    # TEST 13: HYBRID SEARCH - University/Education
    # .NOTE: "universidade" keyword triggers Dados Abertos for public institutions
    run_test(
        "HYBRID SEARCH - University (VisitLisboa + Dados Abertos)",
        search_places_attractions.invoke,
        {"query": "universidade", "max_results": 5}
    )

    # TEST 14: Tourist Query (NO hybrid, VisitLisboa only)
    # .NOTE: "tower belem" is a tourist query, should NOT trigger Dados Abertos
    run_test(
        "Tourist Query - Torre de Belém (VisitLisboa only)",
        search_places_attractions.invoke,
        {"query": "tower belem monument", "max_results": 3}
    )

    # =========================================================================
    # COMPREHENSIVE KNOWLEDGE SEARCH TESTS
    # =========================================================================
    # TEST 15: Search Knowledge - Lisboa Card Info
    run_test(
        "Search Knowledge - Lisboa Card Info",
        search_lisbon_knowledge.invoke,
        {"query": "Lisboa Card benefits", "max_results": 3}
    )

    # TEST 16: Search Knowledge - Transport Tips
    run_test(
        "Search Knowledge - Transport Tips",
        search_lisbon_knowledge.invoke,
        {"query": "public transport metro tram", "max_results": 3}
    )

    # TEST 17: Search Knowledge - Food & Gastronomy
    run_test(
        "Search Knowledge - Food & Gastronomy",
        search_lisbon_knowledge.invoke,
        {"query": "pasteis de nata traditional food", "max_results": 3}
    )

    # =========================================================================
    # EDGE CASES & ERROR HANDLING
    # =========================================================================

    # TEST 18: Edge Case - Empty Query
    run_test(
        "Edge Case - Empty Query (Events)",
        search_cultural_events.invoke,
        {"max_results": 3}
    )

    # TEST 19: Edge Case - Empty Query
    run_test(
        "Edge Case - Empty Query (Places)",
        search_places_attractions.invoke,
        {"max_results": 3}
    )

    # TEST 20: Edge Case - Invalid Date Format
    run_test(
        "Edge Case - Invalid Date Format",
        search_cultural_events.invoke,
        {"date_filter": "invalid_date_xyz", "max_results": 3}
    )

    # =========================================================================
    # TEST SUMMARY
    # =========================================================================

    print("\n" + "=" * 70)
    print("\033[1m📊 TEST SUMMARY\033[0m")
    print("=" * 70)
    print(f"\033[1;32m✅ Passed: {test_results['passed']}/{test_results['total']}\033[0m")
    print(f"\033[1;31m❌ Failed: {test_results['failed']}/{test_results['total']}\033[0m")

    if test_results['failed'] == 0:
        print("\n\033[1;32m🎉 ALL TESTS PASSED! System is working correctly.\033[0m")
    else:
        print("\n\033[1;33m⚠️  Some tests failed. Check errors above.\033[0m")

    print("=" * 70 + "\n")
