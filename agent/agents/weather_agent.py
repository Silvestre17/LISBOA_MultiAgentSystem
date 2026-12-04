# ==========================================================================
# Master Thesis - Weather Agent
#   - André Filipe Gomes Silvestre, 20240502
#
#   Specialized agent for weather-related queries using IPMA data.
#   Uses BaseAgent.execute_react_loop() for tool execution.
# ==========================================================================

import re
import unicodedata
import uuid
from datetime import datetime, timedelta
from typing import TYPE_CHECKING, Any, Optional

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langgraph.graph import END, StateGraph

if TYPE_CHECKING:
    from langgraph.graph.state import CompiledStateGraph

from agent.agents.base import BaseAgent
from agent.llm_factory import LLMConnection
from agent.prompts.weather import get_weather_prompt
from agent.utils.geographic_scope import (
    extract_aml_municipality_mentions,
    extract_outside_aml_mentions,
)
from agent.utils.langsmith_tracing import traceable
from agent.state import AgentState
from langgraph.prebuilt import ToolNode
from agent.utils.response_formatter import (
    finalize_worker_response,
    infer_response_language,
)

FORECAST_HORIZON_DAYS = 5
FORECAST_MAX_OFFSET = FORECAST_HORIZON_DAYS - 1

_WEEKDAYS_PT = {
    "Monday": "Segunda-feira",
    "Tuesday": "Terça-feira",
    "Wednesday": "Quarta-feira",
    "Thursday": "Quinta-feira",
    "Friday": "Sexta-feira",
    "Saturday": "Sábado",
    "Sunday": "Domingo",
}
_MONTHS_PT = {
    "Jan": "janeiro", "Feb": "fevereiro", "Mar": "março", "Apr": "abril", "May": "maio", "Jun": "junho",
    "Jul": "julho", "Aug": "agosto", "Sep": "setembro", "Oct": "outubro", "Nov": "novembro", "Dec": "dezembro",
}

# Conditions emitted by tools/ipma_api.py (lower-cased), in European Portuguese.
_CONDITIONS_PT = {
    "clear sky": "céu limpo",
    "partly cloudy": "céu parcialmente nublado",
    "sunny intervals": "períodos de céu limpo",
    "cloudy": "céu nublado",
    "cloudy (high cloud)": "céu nublado por nuvens altas",
    "showers/rain": "aguaceiros ou chuva",
    "light showers/rain": "aguaceiros ou chuva fracos",
    "heavy showers/rain": "aguaceiros ou chuva fortes",
    "rain/showers": "chuva ou aguaceiros",
    "light rain": "chuva fraca",
    "heavy rain/showers": "chuva ou aguaceiros fortes",
    "intermittent rain": "períodos de chuva",
    "intermittent light rain": "períodos de chuva fraca",
    "intermittent heavy rain": "períodos de chuva forte",
    "drizzle": "chuvisco",
    "mist": "neblina",
    "fog": "nevoeiro",
    "snow": "neve",
    "thunderstorms": "trovoada",
    "showers and thunderstorms": "aguaceiros e trovoada",
    "hail": "granizo",
    "frost": "geada",
    "rain and thunderstorms": "chuva e trovoada",
    "convective clouds": "nebulosidade convectiva",
    "snow showers": "aguaceiros de neve",
    "rain and snow": "chuva e neve",
}

# English warning labels emitted by tools/ipma_api.py, back to IPMA's own names.
_WARNING_TYPE_PT = {
    "precipitation": "Precipitação",
    "thunderstorm": "Trovoada",
    "rough sea": "Agitação marítima",
    "wind": "Vento",
    "fog": "Nevoeiro",
    "snow": "Neve",
    "cold weather": "Tempo frio",
    "hot weather": "Tempo quente",
}

_WEATHER_COUNT_WORDS = {
    "one": 1,
    "um": 1,
    "uma": 1,
    "two": 2,
    "dois": 2,
    "duas": 2,
    "three": 3,
    "tres": 3,
    "four": 4,
    "quatro": 4,
    "five": 5,
    "cinco": 5,
    "six": 6,
    "seis": 6,
    "seven": 7,
    "sete": 7,
    "eight": 8,
    "oito": 8,
    "nine": 9,
    "nove": 9,
    "ten": 10,
    "dez": 10,
}

_MONTH_NAME_TO_NUMBER = {
    "january": 1,
    "february": 2,
    "march": 3,
    "april": 4,
    "may": 5,
    "june": 6,
    "july": 7,
    "august": 8,
    "september": 9,
    "october": 10,
    "november": 11,
    "december": 12,
    "janeiro": 1,
    "fevereiro": 2,
    "marco": 3,
    "março": 3,
    "abril": 4,
    "maio": 5,
    "junho": 6,
    "julho": 7,
    "agosto": 8,
    "setembro": 9,
    "outubro": 10,
    "novembro": 11,
    "dezembro": 12,
}

_WEEKDAY_NAME_TO_INDEX = {
    "monday": 0,
    "segunda": 0,
    "segunda feira": 0,
    "tuesday": 1,
    "terca": 1,
    "terça": 1,
    "terca feira": 1,
    "terça feira": 1,
    "wednesday": 2,
    "quarta": 2,
    "quarta feira": 2,
    "thursday": 3,
    "quinta": 3,
    "quinta feira": 3,
    "friday": 4,
    "sexta": 4,
    "sexta feira": 4,
    "saturday": 5,
    "sabado": 5,
    "sábado": 5,
    "sunday": 6,
    "domingo": 6,
}

_WARNING_QUERY_TERMS = [
    "warning",
    "warnings",
    "aviso",
    "avisos",
    "alert",
    "alerts",
    "alerta",
    "alertas",
]


class WeatherAgent(BaseAgent):
    """
    Weather specialist agent using IPMA data.

    Tools:
        - get_weather_warnings
        - get_weather_forecast
        - get_current_weather_summary
        - get_portugal_weather_overview

    Notes:
        This worker is used for weather-specific retrieval. The optional
        `context` argument is injected by the orchestrator in multi-agent
        scenarios to preserve language and follow-up hints.
    """

    def __init__(self, connection: Optional[LLMConnection] = None):
        """Initializes the weather agent.

        Args:
            connection: Visitor endpoint for this session, or None for the
                server provider.
        """
        super().__init__("weather", connection)
        self.system_prompt = get_weather_prompt(language="en")
        self._system_prompt_dynamic = True

    def _get_runtime_system_prompt(self, language: str, *, safe_mode: bool = False) -> str:
        """Return the prompt for the requested language while preserving explicit test overrides."""
        if safe_mode:
            return get_weather_prompt(language=language, safe_mode=True)

        if not getattr(self, "_system_prompt_dynamic", False):
            override_prompt = getattr(self, "system_prompt", "")
            if override_prompt:
                return override_prompt

        prompt = get_weather_prompt(language=language)
        self.system_prompt = prompt
        return prompt

    @staticmethod
    def _infer_weather_query_language(user_message: str) -> str:
        """Adds a small PT-PT heuristic for short follow-ups where generic language inference is weak."""
        query = WeatherAgent._normalize_weather_query(user_message)
        english_markers = [
            "what",
            "how",
            "should",
            "wear",
            "weather",
            "forecast",
            "rain",
            "temperature",
            "wind",
            "walking",
            "today",
            "tomorrow",
            "tonight",
            "umbrella",
        ]
        portuguese_markers = [
            "amanhã",
            "amanha",
            "daqui",
            "semana",
            "previsão",
            "previsao",
            "avisos",
            "hoje",
            "tempo",
            "próxim",
            "proxim",
            "chuva",
            "vento",
            "temperatura",
            "vestir",
            "roupa",
            "casaco",
            "chapeu",
            "bone",
            "protetor",
            "protector",
            "guarda chuva",
            "devo",
            "levo",
            "levar",
        ]
        if any(marker in query for marker in english_markers) and not any(
            marker in query for marker in portuguese_markers
        ):
            return "en"
        pt_markers = [
            "amanhã",
            "amanha",
            "daqui",
            "semana",
            "previsão",
            "previsao",
            "avisos",
            "hoje",
            "tempo",
            "próxim",
            "proxim",
            "chuva",
            "vento",
            "temperatura",
            "casaco",
            "chapeu",
            "bone",
            "protetor",
            "protector",
            "guarda chuva",
            "devo",
            "levo",
            "levar",
        ]
        if any(marker in query for marker in pt_markers) or re.search(r"[ãõáéíóúç]", query):
            return "pt"
        return infer_response_language(user_query=user_message, default="en")

    @staticmethod
    def _is_content_filter_error(error: Exception) -> bool:
        """Returns whether an exception is an Azure content-filter false positive."""
        error_str = str(error).lower()
        return (
            "content_filter" in error_str
            or "responsibleaipolicyviolation" in error_str
            or "jailbreak" in error_str
        )

    @staticmethod
    def _build_messages(
        system_prompt: str,
        user_message: str,
        context: str = "",
        language: str | None = None,
    ) -> list:
        """Builds the message list for a weather invocation.

        Args:
            system_prompt: System prompt text.
            user_message: The user's query.
            context: Additional orchestrator context.
            language: Pre-resolved language code ('pt' or 'en'). When ``None``,
                the language is inferred from *user_message* as a fallback.
        """
        resolved_language = language or WeatherAgent._infer_weather_query_language(user_message)
        language_instruction = (
            "Respond ENTIRELY in Portuguese (PT-PT)."
            if resolved_language == "pt"
            else "Respond ENTIRELY in English."
        )

        messages = [
            SystemMessage(content=system_prompt),
            SystemMessage(content=language_instruction),
        ]

        if context:
            messages.append(SystemMessage(content=f"Context from other agents:\n{context}"))

        messages.append(HumanMessage(content=user_message))
        return messages

    def _get_tool_by_name(self, tool_name: str):
        """Returns a loaded tool by name, or None if not found."""
        for tool in self.tools:
            if getattr(tool, "name", "") == tool_name:
                return tool
        return None

    @staticmethod
    def _has_english_language_drift(response: str, language: str) -> bool:
        """Detects when an English weather answer still leaks obvious PT-PT content."""
        if language != "en" or not response:
            return False

        drift_patterns = [
            r"\bsegunda-feira\b",
            r"\bterça-feira\b",
            r"\bquarta-feira\b",
            r"\bquinta-feira\b",
            r"\bsexta-feira\b",
            r"\bsábado\b",
            r"\bdomingo\b",
            r"\bchuva\b",
            r"\baguaceiros\b",
            r"\bfraca\b",
            r"\bnoroeste\b",
            r"\bvista casaco\b",
            r"\bguarda-chuva\b",
        ]
        matches = sum(1 for pattern in drift_patterns if re.search(pattern, response, re.IGNORECASE))
        return matches >= 2

    @staticmethod
    def _is_current_weather_query(user_message: str) -> bool:
        """Detects simple current-weather queries that should use the summary tool directly."""
        query = (user_message or "").lower()
        asks_current_wind = bool(
            re.search(r"\b(?:wind|vento)\b", query)
            and re.search(r"\b(?:today|hoje|now|agora|current|atual)\b", query)
        )
        return bool(
            asks_current_wind
            or "right now" in query
            or "current weather summary" in query
            or "current temperature" in query
            or "agora" in query
            or "neste momento" in query
            or re.search(r"\b(weather|tempo)\b.*\b(today|hoje|now|agora)\b", query)
            or re.search(r"\b(today|hoje)\b.*\b(weather|tempo)\b", query)
        )

    @classmethod
    def _resolve_forecast_window(cls, user_message: str) -> Optional[dict[str, Any]]:
        """Resolve the smallest grounded forecast window implied by a query.

        Returns a dictionary containing ``day_offset`` and ``days`` for the
        IPMA forecast tool. The helper intentionally keeps the output window
        focused: tomorrow means only tomorrow, a named weekday means only that
        weekday, and weekend means the available Saturday/Sunday subset.
        """
        normalized = cls._normalize_weather_query(user_message)
        today = datetime.now().date()

        date_span = re.search(
            r"\b(\d{4}-\d{2}-\d{2})\s+(?:a|at[eé]|to|through)\s+(\d{4}-\d{2}-\d{2})\b",
            user_message,
            re.IGNORECASE,
        )
        if date_span:
            try:
                first, last = (datetime.strptime(value, "%Y-%m-%d").date() for value in date_span.groups())
            except ValueError:
                return None
            start_offset = (first - today).days
            if first <= last and 0 <= start_offset <= FORECAST_MAX_OFFSET:
                return {
                    "day_offset": start_offset,
                    "days": min((last - first).days + 1, FORECAST_HORIZON_DAYS - start_offset),
                    "label": "range",
                }

        explicit_date = cls._extract_explicit_forecast_date(user_message)
        if explicit_date is not None:
            day_offset = (explicit_date.date() - today).days
            if 0 <= day_offset <= FORECAST_MAX_OFFSET:
                return {"day_offset": day_offset, "days": 1, "label": "explicit_date"}
            return None

        if cls._has_tomorrow_reference(normalized):
            return {"day_offset": 1, "days": 1, "label": "tomorrow"}

        if any(term in normalized for term in ["tonight", "esta noite", "hoje a noite"]):
            return {"day_offset": 0, "days": 1, "label": "tonight"}

        # "Vai chover hoje?" asks for today's forecast as much as "tempo hoje".
        if any(term in normalized for term in ["today", "hoje", "agora"]) and re.search(
            r"\b(?:forecast|previsao|weather|tempo|detalhada|detailed|chover|chuva|rain|raining|"
            r"temperatura|temperature|vento|wind|sol|sunny|frio|calor|cold|hot|casaco|jacket|coat|"
            r"guarda[-\s]?chuva|umbrella)\b",
            normalized,
        ):
            return {"day_offset": 0, "days": 1, "label": "today"}

        if any(term in normalized for term in ["weekend", "fim de semana"]):
            return cls._resolve_weekend_forecast_window()

        weekday_offset = cls._extract_named_weekday_offset(user_message)
        if weekday_offset is not None and 0 <= weekday_offset <= FORECAST_MAX_OFFSET:
            return {"day_offset": weekday_offset, "days": 1, "label": "weekday"}

        explicit_days = re.search(r"\b([1-5])\s*(?:-|\s)?\s*(?:day|days|dia|dias)\b", normalized)
        if explicit_days:
            return {"day_offset": 0, "days": int(explicit_days.group(1)), "label": "range"}
        explicit_word_days = re.search(
            r"\b(one|two|three|four|five|um|uma|dois|duas|tres|quatro|cinco)\s+"
            r"(?:day|days|dia|dias)\b",
            normalized,
        )
        if explicit_word_days:
            return {
                "day_offset": 0,
                "days": _WEATHER_COUNT_WORDS[explicit_word_days.group(1)],
                "label": "range",
            }

        if any(term in normalized for term in ["week", "this week", "semana", "esta semana"]):
            return {"day_offset": 0, "days": FORECAST_HORIZON_DAYS, "label": "range"}

        if any(term in normalized for term in ["forecast", "previsao", "next days", "proximos dias"]):
            return {"day_offset": 0, "days": 3, "label": "range"}

        return None

    @staticmethod
    def _resolve_weekend_forecast_window() -> Optional[dict[str, Any]]:
        """Return the available Saturday/Sunday forecast subset within IPMA's horizon."""
        weekday = datetime.now().date().weekday()
        if weekday == 5:
            start_offset = 0
            desired_days = 2
        elif weekday == 6:
            start_offset = 0
            desired_days = 1
        else:
            start_offset = (5 - weekday) % 7
            desired_days = 2

        if start_offset > FORECAST_MAX_OFFSET:
            return None

        available_days = min(desired_days, FORECAST_HORIZON_DAYS - start_offset)
        if available_days <= 0:
            return None

        return {
            "day_offset": start_offset,
            "days": available_days,
            "label": "weekend",
            "partial": available_days < desired_days,
        }

    @classmethod
    def _extract_named_weekday_offset(cls, user_message: str) -> Optional[int]:
        """Return the next occurrence offset for a named weekday in PT or EN."""
        from tools.utils import without_estate_names

        normalized = cls._normalize_weather_query(without_estate_names(user_message))
        today_index = datetime.now().date().weekday()
        for weekday_name, target_index in sorted(_WEEKDAY_NAME_TO_INDEX.items(), key=lambda item: -len(item[0])):
            if not re.search(rf"\b{re.escape(cls._normalize_weather_query(weekday_name))}\b", normalized):
                continue
            offset = (target_index - today_index) % 7
            if re.search(rf"\bnext\s+{re.escape(cls._normalize_weather_query(weekday_name))}\b", normalized) and offset == 0:
                offset = 7
            return offset
        return None

    @staticmethod
    def _extract_explicit_forecast_date(user_message: str) -> Optional[datetime]:
        """Extracts an explicit forecast date from common numeric or month-name forms."""
        query = user_message or ""
        for pattern, fmt in (
            (r"\b(\d{4}-\d{2}-\d{2})\b", "%Y-%m-%d"),
            (r"\b(\d{2}/\d{2}/\d{4})\b", "%d/%m/%Y"),
        ):
            match = re.search(pattern, query)
            if not match:
                continue
            try:
                return datetime.strptime(match.group(1), fmt)
            except ValueError:
                continue

        normalized = WeatherAgent._normalize_weather_query(query)
        month_pattern = "|".join(re.escape(month) for month in sorted(_MONTH_NAME_TO_NUMBER, key=len, reverse=True))
        month_first = re.search(
            rf"\b({month_pattern})\s+(\d{{1,2}})(?:st|nd|rd|th)?\b(?:,?\s+(\d{{4}})\b)?",
            normalized,
        )
        day_first = re.search(
            rf"\b(\d{{1,2}})(?:st|nd|rd|th)?\s+(?:de\s+|of\s+)?({month_pattern})\b(?:(?:\s+de)?\s+(\d{{4}})\b)?",
            normalized,
        )
        today = datetime.now()
        for match, month_group, day_group, year_group in (
            (month_first, 1, 2, 3),
            (day_first, 2, 1, 3),
        ):
            if not match:
                continue
            month = _MONTH_NAME_TO_NUMBER.get(match.group(month_group))
            if not month:
                continue
            try:
                if match.group(year_group):
                    return datetime(int(match.group(year_group)), month, int(match.group(day_group)))
                # "26 de outubro" without a year is the next such day.
                candidate = datetime(today.year, month, int(match.group(day_group)))
                if candidate.date() < today.date():
                    candidate = candidate.replace(year=today.year + 1)
                return candidate
            except ValueError:
                continue
        return None

    @staticmethod
    def _normalize_weather_query(user_message: str) -> str:
        """Normalize weather query text for accent-insensitive capability checks."""
        normalized = unicodedata.normalize("NFKD", user_message or "")
        normalized = normalized.encode("ascii", "ignore").decode("ascii").lower()
        normalized = re.sub(r"\bguarda[-\s]?chuva\b", "guarda chuva", normalized)
        normalized = re.sub(r"\bs[\?\s]*bado\b", "sabado", normalized)
        normalized = re.sub(r"\bter\?a\b", "terca", normalized)
        return re.sub(r"\s+", " ", normalized).strip()

    @staticmethod
    def _has_tomorrow_reference(normalized_query: str) -> bool:
        """Return whether a normalized query refers to tomorrow, tolerating common typos."""
        tokens = re.findall(r"[a-z]+", normalized_query or "")
        if any(token in {"tomorrow", "amanha"} for token in tokens):
            return True
        for token in tokens:
            if token.startswith("aman") or token.startswith("amah"):
                if abs(len(token) - len("amanha")) <= 2:
                    return True
            if len(token) >= 5:
                mismatches = sum(1 for a, b in zip(token[:6], "amanha", strict=False) if a != b)
                if mismatches <= 2 and abs(len(token) - 6) <= 1:
                    return True
        return False

    @classmethod
    def _is_portugal_overview_query(cls, user_message: str) -> bool:
        """Return whether the user asks for a country-level Portugal weather overview."""
        normalized = cls._normalize_weather_query(user_message)
        return bool(
            "portugal-wide" in normalized
            or "portugal wide" in normalized
            or "portugal overview" in normalized
            or "country-wide" in normalized
            or "country wide" in normalized
            or re.search(r"\bportugal\b.*\b(weather|tempo|forecast|previsao|overview|resumo)\b", normalized)
            or re.search(r"\b(weather|tempo|forecast|previsao|overview|resumo)\b.*\bportugal\b", normalized)
        )

    @classmethod
    def _requested_warning_areas(cls, user_message: str) -> list[tuple[str, str]]:
        """Return IPMA warning areas explicitly requested by the user."""
        normalized = cls._normalize_weather_query(user_message)
        areas: list[tuple[str, str]] = []

        def add(code: str, label: str) -> None:
            if code not in {existing_code for existing_code, _ in areas}:
                areas.append((code, label))

        if re.search(r"\b(?:lisboa|lisbon)\b", normalized):
            add("LSB", "Lisboa")
        if re.search(r"\bsetubal\b", normalized):
            add("STB", "Setúbal")
        return areas

    @staticmethod
    def _warning_tool_result_status(tool_result: str) -> str:
        """Distinguish confirmed warnings, a clear status, and unavailable evidence."""
        if re.search(
            r"failed to fetch weather warnings|could not fetch weather warnings",
            tool_result or "", re.IGNORECASE,
        ):
            return "unavailable"
        if re.search(
            r"no active weather warnings|sem avisos meteorol|n[aã]o h[aá] avisos meteorol",
            tool_result or "", re.IGNORECASE,
        ):
            return "none"
        if WeatherAgent._warning_tool_result_has_active_warning(tool_result):
            return "active"
        return "unavailable"

    @staticmethod
    def _warning_tool_result_has_active_warning(tool_result: str) -> bool:
        """Return whether a warnings tool response contains active warning details."""
        normalized = unicodedata.normalize("NFKD", tool_result or "")
        normalized = normalized.encode("ascii", "ignore").decode("ascii").lower()
        if "no active weather warnings" in normalized or "sem avisos meteorologicos" in normalized:
            return False
        return bool(
            re.search(
                r"\b(?:yellow|orange|red|amarelo|laranja|vermelho|active weather warnings|avisos meteorologicos ativos)\b|[🟡🟠🔴]",
                tool_result or "",
                flags=re.IGNORECASE,
            )
        )

    @classmethod
    def _extract_unsupported_weather_location(cls, user_message: str) -> str | None:
        """Detect non-Lisbon city-specific weather requests that should not use Lisbon forecast data."""
        normalized = cls._normalize_weather_query(user_message)
        if cls._is_portugal_overview_query(user_message):
            return None

        unsupported_locations = {
            "porto": "Porto",
            "braga": "Braga",
            "coimbra": "Coimbra",
            "aveiro": "Aveiro",
            "faro": "Faro",
            "evora": "Évora",
            "madeira": "Madeira",
            "funchal": "Funchal",
            "acores": "Açores",
            "azores": "Açores",
            "ponta delgada": "Ponta Delgada",
            "sintra": "Sintra",
            "cascais": "Cascais",
            "oeiras": "Oeiras",
            "almada": "Almada",
            "setubal": "Setúbal",
            "setúbal": "Setúbal",
            "los angeles": "Los Angeles",
            "madrid": "Madrid",
            "barcelona": "Barcelona",
            "paris": "Paris",
            "londres": "Londres",
            "london": "London",
        }
        local_business_context = bool(
            re.search(
                r"\b(?:hotel|hotels|hoteis|hotéis|restaurante|restaurantes|restaurant|"
                r"restaurants|bar|bares|cafe|caf[eé]|terra[cç]o|esplanada|loja|lojas)\b",
                normalized,
                flags=re.IGNORECASE,
            )
        )
        explicit_weather_re = (
            r"\b(?:weather|tempo|forecast|previs[aã]o|rain|rains|raining|chuva|"
            r"chover|chove|chovendo|temperature|temperatura|wind|windy|vento|"
            r"ventando|nublado|cloudy|frio|cold|quente|warm|hot|sol|sunny)\b"
        )
        strong_weather_re = (
            r"\b(?:weather|tempo|forecast|previs[aã]o|rain|rains|raining|chuva|"
            r"chover|chove|chovendo|temperature|temperatura|wind|windy|vento|"
            r"ventando|nublado|cloudy)\b"
        )
        if not re.search(explicit_weather_re, normalized, flags=re.IGNORECASE):
            return None
        if local_business_context and not re.search(strong_weather_re, normalized, flags=re.IGNORECASE):
            return None

        raw_message = str(user_message or "")
        if re.search(r"\b(?:em|in|for|para)\s+(?:L\.?\s*A\.?)\b", raw_message):
            return "LA"

        for token, label in unsupported_locations.items():
            if re.search(rf"\b{re.escape(token)}\b", normalized):
                return label

        explicit_location_match = re.search(
            r"\b(?:em|in|for|para)\s+"
            r"(?P<location>[A-ZÁÉÍÓÚÂÊÔÃÕÇ][A-Za-zÁÉÍÓÚÂÊÔÃÕÇáéíóúâêôãõç'. -]{1,60})",
            raw_message,
        )
        if explicit_location_match:
            candidate = re.split(
                r"\b(?:hoje|amanh[ãa]|today|tomorrow|with|com|e|and|"
                r"nos?\s+pr[oó]xim[oa]s?|next|following|daqui|durante|during|"
                r"esta\s+semana|this\s+week|fim\s+de\s+semana|weekend)\b",
                explicit_location_match.group("location"),
                maxsplit=1,
                flags=re.IGNORECASE,
            )[0].strip(" .,:;?!")
            candidate_norm = cls._normalize_weather_query(candidate)
            allowed_locations = {
                "lisboa",
                "lisbon",
                "area metropolitana de lisboa",
                "aml",
                "portugal",
            }
            if candidate and candidate_norm not in allowed_locations:
                outside_mentions = extract_outside_aml_mentions(candidate)
                if outside_mentions:
                    return outside_mentions[0]

        return None

    @staticmethod
    def _prepend_regional_reference_note(response: str, location: str, language: str) -> str:
        """Say that a Lisbon forecast stands in for another AML municipality."""
        note = (
            f"ℹ️ **Nota:** a previsão e os avisos apresentados são de Lisboa. "
            f"Para dados específicos de {location}, consulta diretamente o IPMA."
            if language == "pt"
            else f"ℹ️ **Note:** the forecast and warnings shown are for Lisbon. "
            f"For data specific to {location}, check IPMA directly."
        )
        # A limitation, so it goes after the answer and before the source
        # footer; at the top it was taken for the direct answer.
        text = str(response or "").strip()
        footer = re.search(r"(?m)^\s*📌\s*\*\*(?:Fonte|Source)", text)
        if footer:
            return f"{text[:footer.start()].rstrip()}\n\n{note}\n\n{text[footer.start():].lstrip()}"
        return f"{text}\n\n{note}"

    @staticmethod
    def _build_unsupported_location_message(location: str, language: str) -> str:
        """Build a localized response for city-specific weather outside LISBOA's grounded scope."""
        aml_labels = extract_aml_municipality_mentions(location)
        aml_place = aml_labels[0] if aml_labels else ""
        if language == "pt":
            if aml_place:
                return (
                    "### 🌤️ **Cobertura Meteorológica na AML**\n\n"
                    f"⚠️ **{aml_place} está dentro da Área Metropolitana de Lisboa**, mas esta integração "
                    "meteorológica só confirma previsão IPMA de curto prazo e avisos para Lisboa. "
                    "Não vou extrapolar esses dados para outro município da AML.\n\n"
                    "💡 Para uma previsão municipal específica, confirma diretamente no IPMA."
                )
            return (
                "### 🌤️ **Âmbito Meteorológico**\n\n"
                f"⚠️ Não consigo fornecer uma previsão meteorológica específica para {location} neste sistema. "
                "O **LISBOA está focado em Lisboa/AML**, com previsões IPMA de curto prazo para Lisboa "
                "e, quando pedido, uma visão geral de Portugal. Para essa localidade, consulta diretamente o IPMA."
            )
        if aml_place:
            return (
                "### 🌤️ **AML Weather Coverage**\n\n"
                f"⚠️ **{aml_place} is inside the Lisbon Metropolitan Area**, but this weather integration "
                "only confirms short-range IPMA forecasts and warnings for Lisbon. "
                "I will not extrapolate those data to another AML municipality.\n\n"
                "💡 For a municipality-specific forecast, check IPMA directly."
            )
        return (
            "### 🌤️ **Weather Scope**\n\n"
            f"⚠️ I can't provide a city-specific forecast for {location} in this system. "
            "**LISBOA is focused on Lisbon/AML**, with short-range IPMA forecasts for Lisbon and, when requested, "
            "a Portugal-wide overview. For that location, check IPMA directly."
        )

    @classmethod
    def _is_climate_average_query(cls, user_message: str) -> bool:
        """Return whether the query asks for historical climate averages, not forecasts."""
        normalized = cls._normalize_weather_query(user_message)
        climate_terms = [
            "climate",
            "climatology",
            "climatological",
            "historical weather",
            "weather history",
            "clima",
            "climatologia",
            "historico meteorologico",
        ]
        average_terms = [
            "average",
            "mean",
            "typical",
            "usual",
            "normal",
            "media",
            "medio",
            "tipica",
            "tipico",
            "normalmente",
        ]
        month_or_season_terms = [
            "january",
            "february",
            "march",
            "april",
            "may",
            "june",
            "july",
            "august",
            "september",
            "october",
            "november",
            "december",
            "janeiro",
            "fevereiro",
            "marco",
            "abril",
            "maio",
            "junho",
            "julho",
            "agosto",
            "setembro",
            "outubro",
            "novembro",
            "dezembro",
            "summer",
            "winter",
            "spring",
            "autumn",
            "verao",
            "inverno",
            "primavera",
            "outono",
        ]
        short_range_anchor_terms = [
            "today",
            "tonight",
            "tomorrow",
            "this week",
            "this weekend",
            "now",
            "next few days",
            "hoje",
            "amanha",
            "amanhã",
            "esta noite",
            "esta semana",
            "este fim de semana",
            "este fim-de-semana",
            "agora",
            "proximos dias",
            "próximos dias",
        ]
        has_climate_term = any(term in normalized for term in climate_terms)
        has_average_term = any(term in normalized for term in average_terms)
        has_month_or_season = any(term in normalized for term in month_or_season_terms)
        has_short_range_anchor = any(term in normalized for term in short_range_anchor_terms)
        asks_temperature = bool(re.search(r"\b(temperature|temperatura|temp)\b", normalized))
        if has_climate_term:
            return True
        # "26 de outubro" names a day to forecast, not a month's climate.
        if cls._extract_explicit_forecast_date(user_message) is not None:
            return False
        if has_average_term and has_month_or_season and asks_temperature:
            return True
        if has_month_or_season and not has_short_range_anchor:
            return True
        return False

    @staticmethod
    def _build_climate_average_limit_message(language: str) -> str:
        """Builds a localized message for unsupported climatology-average requests."""
        timestamp = datetime.now().strftime("%H:%M")
        if language == "pt":
            return (
                "### 🌤️ **Âmbito Meteorológico**\n\n"
                "⚠️ Não tenho dados climatológicos ou médias históricas neste sistema. "
                "A cobertura meteorológica disponível é previsão IPMA de curto prazo para Lisboa, "
                "até 5 dias, e avisos atuais.\n\n"
                "📌 **Fonte:** [*IPMA*](https://www.ipma.pt) | **Atualizado:** "
                f"{timestamp}"
            )
        return (
            "### 🌤️ **Weather Scope**\n\n"
            "⚠️ I don't have climatology data or historical weather averages in this system. "
            "The available weather coverage is short-range IPMA forecasts for Lisbon, "
            "up to 5 days, plus current warnings.\n\n"
            "📌 **Source:** [*IPMA*](https://www.ipma.pt/en/) | **Updated:** "
            f"{timestamp}"
        )

    @classmethod
    def _is_unsupported_weather_data_query(cls, user_message: str) -> bool:
        """Return whether the user asks for a weather field unavailable in current tools."""
        normalized = cls._normalize_weather_query(user_message)
        unsupported_terms = [
            "uv index",
            "indice uv",
            "indice ultravioleta",
            "ultraviolet",
            "air quality",
            "qualidade do ar",
            "pollen",
            "polen",
            "humidity",
            "humidade",
        ]
        return any(term in normalized for term in unsupported_terms)

    @staticmethod
    def _build_unsupported_weather_data_message(language: str) -> str:
        """Build a concise localized response for unsupported weather fields."""
        if language == "pt":
            return (
                "### 🌤️ **Âmbito Meteorológico**\n\n"
                "⚠️ Não consigo confirmar esse indicador com as ferramentas meteorológicas disponíveis. "
                "Neste sistema, tenho acesso a previsões IPMA de curto prazo para Lisboa, avisos meteorológicos, "
                "temperatura, precipitação, condições e vento."
            )
        return (
            "### 🌤️ **Weather Scope**\n\n"
            "⚠️ I can't confirm that indicator with the available weather tools. "
            "In this system, I have access to short-range IPMA forecasts for Lisbon, weather warnings, "
            "temperature, rain, conditions, and wind."
        )

    @classmethod
    def _is_beyond_forecast_horizon_query(cls, user_message: str) -> bool:
        """Returns whether the query clearly asks for weather beyond IPMA's 5-day horizon."""
        query = cls._normalize_weather_query(user_message)

        if re.search(r"\b([6-9]|\d{2,})\s*(?:-|\s)?\s*(?:day|days|dia|dias)\b", query):
            return True
        word_days = re.search(
            r"\b(six|seven|eight|nine|ten|seis|sete|oito|nove|dez)\s+"
            r"(?:day|days|dia|dias)\b",
            query,
        )
        if word_days and _WEATHER_COUNT_WORDS.get(word_days.group(1), 0) > FORECAST_HORIZON_DAYS:
            return True

        beyond_horizon_patterns = [
            r"\bin\s+(?:a|one)\s+week\b",
            r"\ba\s+week\s+from\s+now\b",
            r"\bnext\s+week\b",
            r"\bdaqui\s+a\s+uma\s+semana\b",
            r"\bpr[oó]xima\s+semana\b",
            r"\bpr[oó]ximos?\s+7\s+dias\b",
        ]
        if any(re.search(pattern, query) for pattern in beyond_horizon_patterns):
            return True

        explicit_date = cls._extract_explicit_forecast_date(user_message)
        if explicit_date is not None:
            delta_days = (explicit_date.date() - datetime.now().date()).days
            if delta_days < 0 or delta_days > FORECAST_MAX_OFFSET:
                return True

        weekday_offset = cls._extract_named_weekday_offset(user_message)
        if weekday_offset is not None and weekday_offset > FORECAST_MAX_OFFSET:
            return True

        return False

    @staticmethod
    def _build_forecast_horizon_limit_message(language: str) -> str:
        """Builds a localized message when the user asks beyond the 5-day forecast horizon."""
        if language == "pt":
            return (
                "### 🌤️ **Previsão Meteorológica**\n\n"
                "✅ **Resposta direta:** só tenho previsão meteorológica fiável do IPMA para Lisboa para os próximos 5 dias, "
                "por isso não consigo confirmar o tempo para esse horizonte sem inventar dados."
            )
        return (
            "### 🌤️ **Weather Forecast**\n\n"
            "✅ **Direct answer:** I only have reliable IPMA weather forecast data for Lisbon for the next 5 days, "
            "so I can't confirm the weather for that time horizon without inventing data."
        )

    @classmethod
    def _is_specific_hour_query(cls, user_message: str) -> bool:
        """Return whether the user asks for weather at a specific clock hour/time window.

        IPMA only publishes DAILY-granularity forecasts for Lisbon, so an
        hour-specific request (e.g. "entre as 17h e as 18h") can still be answered
        at the day level but warrants an honest caveat that hour-by-hour precision
        is not available. Deliberately conservative: only explicit clock times
        trigger it (not vague "à tarde"/"de manhã"), to avoid over-firing on the
        normal daily-forecast flow.
        """
        normalized = cls._normalize_weather_query(user_message)
        # Full-day windows ("24 horas", "48h") describe a duration, not a specific hour.
        if re.search(r"\b(?:24|36|48|72)\s*h(?:oras?)?\b", normalized):
            return False
        hour_patterns = (
            r"\b\d{1,2}\s*h\d{2}\b",                                  # 17h30
            r"\b\d{1,2}h\b",                                          # 17h
            r"\b\d{1,2}:\d{2}\b",                                     # 17:00
            r"\b\d{1,2}\s*(?:am|pm)\b",                               # 5pm / 5 pm
            r"\b(?:as|pelas|por volta das|at|by|around)\s+\d{1,2}\s*(?:h|horas?|o'?clock)\b",  # às 17 horas
            r"\bentre as\s+\d{1,2}\b[^\n]{0,20}\b(?:e as|e)\s+\d{1,2}\b",   # entre as 17 e as 18
            r"\bbetween\s+\d{1,2}\b[^\n]{0,20}\b(?:and|to)\s+\d{1,2}\b",    # between 5 and 6
        )
        return any(re.search(pattern, normalized) for pattern in hour_patterns)

    @staticmethod
    def _build_hourly_granularity_caveat(language: str) -> str:
        """Honest caveat appended when an hour-specific request is answered at day level."""
        if language == "pt":
            return (
                "ℹ️ **Nota de granularidade:** o IPMA fornece previsão **diária** para Lisboa, "
                "não hora a hora, por isso não consigo garantir o tempo exatamente para esse intervalo. "
                "O resumo acima refere-se ao dia (temperaturas, precipitação e vento)."
            )
        return (
            "ℹ️ **Granularity note:** IPMA provides a **daily** forecast for Lisbon, not hour-by-hour, "
            "so I can't guarantee the weather precisely for that time window. "
            "The summary above refers to the whole day (temperatures, rain, and wind)."
        )

    def _append_hourly_caveat(self, response: str, user_message: str, language: str) -> str:
        """Append the daily-granularity caveat when the query targets a specific hour."""
        if not response or not self._is_specific_hour_query(user_message):
            return response
        markers = (
            ("granularidade", "a previsão do ipma é diária")
            if language == "pt" else ("granularity note", "ipma's forecast is daily")
        )
        if any(marker in response.lower() for marker in markers):
            return response
        caveat = self._build_hourly_granularity_caveat(language)
        return f"{response.rstrip()}\n\n{caveat}"

    @classmethod
    def _is_simple_forecast_query(cls, user_message: str) -> bool:
        """Detects standalone forecast/warnings queries that can skip free-form synthesis."""
        query = (user_message or "").lower()
        planning_terms = [
            "plan", "itinerary", "roteiro", "plano", "activity", "activities",
            "visit", "visitar", "museum", "museu", "restaurant", "restaurante",
        ]

        if any(term in query for term in planning_terms):
            return False

        return bool(
            cls._resolve_forecast_window(user_message)
            or any(term in query for term in _WARNING_QUERY_TERMS)
            or cls._is_weather_advice_query(user_message)
        )

    @classmethod
    def _is_weather_advice_query(cls, user_message: str) -> bool:
        """Return whether a weather query asks for practical advice based on forecast data."""
        normalized = cls._normalize_weather_query(user_message)
        advice_terms = [
            "jacket",
            "coat",
            "wear",
            "wearing",
            "clothes",
            "clothing",
            "walking",
            "walk outdoors",
            "outdoors",
            "casaco",
            "vestir",
            "roupa",
            "caminhar",
            "ar livre",
            "umbrella",
            "guarda chuva",
            "sailing",
            "sail",
            "vela",
            "boat",
            "barco",
            "safe",
            "seguro",
            "hat",
            "cap",
            "sunscreen",
            "sun cream",
            "sunblock",
            "chapeu",
            "bone",
            "protetor solar",
            "protector solar",
            "oculos de sol",
        ]
        return any(term in normalized for term in advice_terms)

    @classmethod
    def _is_planning_weather_context_query(cls, user_message: str) -> bool:
        """Return whether Weather was called only to supply context for a plan."""
        normalized = cls._normalize_weather_query(user_message)
        return bool(
            re.search(
                r"\b(?:plan|itinerary|roteiro|plano|planeia|cria|create|visit|visitar|tour|monument|monumento|museum|museu|restaurant|restaurante|gastronom)\b",
                normalized,
            )
        )

    def _run_direct_tool_fallback(
        self,
        user_message: str,
        *,
        force_forecast_days: Optional[int] = None,
        include_warnings: bool = False,
    ) -> str:
        """
        Runs a deterministic tool-only fallback when Azure blocks weather prompt
        attempts. This preserves real data access without relying on another
        model call.
        """
        language = self._infer_weather_query_language(user_message)
        if self._is_climate_average_query(user_message):
            return self._build_climate_average_limit_message(language)

        if self._is_beyond_forecast_horizon_query(user_message):
            return self._build_forecast_horizon_limit_message(language)

        unsupported_location = self._extract_unsupported_weather_location(user_message)
        if unsupported_location:
            return self._build_unsupported_location_message(unsupported_location, language)

        if self._is_unsupported_weather_data_query(user_message):
            if any(term in self._normalize_weather_query(user_message) for term in ["today", "hoje", "now", "agora"]):
                current_tool = self._get_tool_by_name("get_current_weather_summary")
                if current_tool:
                    self._invoke_tool(current_tool, {})
            return self._build_unsupported_weather_data_message(language)

        query = self._normalize_weather_query(user_message)
        wants_portugal_overview = self._is_portugal_overview_query(user_message)
        forecast_window = self._resolve_forecast_window(user_message)
        if force_forecast_days is not None:
            forecast_window = {"day_offset": 0, "days": force_forecast_days, "label": "range"}
        requested_forecast_days = forecast_window["days"] if forecast_window else None
        wants_warnings = include_warnings or any(term in query for term in _WARNING_QUERY_TERMS)
        wants_advice = self._is_weather_advice_query(user_message)
        wants_warnings = wants_warnings or any(term in query for term in ["sailing", "sail", "vela", "boat", "barco"])
        wants_forecast = requested_forecast_days is not None or wants_advice
        wants_warnings = wants_warnings or bool(
            wants_forecast and forecast_window and forecast_window.get("label") == "range"
        )
        wants_current = not wants_warnings and not wants_forecast and (
            any(term in query for term in ["today", "current", "now", "hoje", "agora"])
        ) or (
            any(term in query for term in ["weather", "tempo"]) and not wants_warnings and not wants_forecast
        )

        sections = []

        if wants_portugal_overview:
            overview_tool = self._get_tool_by_name("get_portugal_weather_overview")
            if overview_tool:
                sections.append(self._invoke_tool(overview_tool, {"day": 0}))
            if sections:
                return self._compose_direct_weather_response(
                    user_message=user_message,
                    sections=[str(section) for section in sections if section],
                    language=language,
                    forecast_window=forecast_window,
                )

        if wants_warnings:
            warnings_tool = self._get_tool_by_name("get_weather_warnings")
            requested_warning_areas = self._requested_warning_areas(user_message)
            if warnings_tool and len(requested_warning_areas) > 1:
                area_lines: list[str] = []
                has_any_active = False
                has_any_unavailable = False
                for area_code, area_label in requested_warning_areas:
                    tool_result = str(self._invoke_tool(warnings_tool, {"area": area_code}))
                    status = self._warning_tool_result_status(tool_result)
                    has_active = status == "active"
                    has_any_active = has_any_active or has_active
                    has_any_unavailable = has_any_unavailable or status == "unavailable"
                    if status == "unavailable":
                        area_lines.append(
                            f"- ⚠️ **{area_label}:** não foi possível confirmar os avisos meteorológicos."
                            if language == "pt" else
                            f"- ⚠️ **{area_label}:** weather warning status could not be confirmed."
                        )
                        continue
                    if language == "pt":
                        if has_active:
                            area_lines.append(f"- ⚠️ **{area_label}:** há avisos ativos; consulta o detalhe no IPMA.")
                        else:
                            area_lines.append(f"- ✅ **{area_label}:** sem avisos meteorológicos ativos neste momento.")
                    else:
                        if has_active:
                            area_lines.append(f"- ⚠️ **{area_label}:** active warnings are present; check IPMA for the detailed advisory.")
                        else:
                            area_lines.append(f"- ✅ **{area_label}:** no active weather warnings right now.")
                if language == "pt":
                    direct = (
                        "⚠️ **Resposta direta:** há pelo menos um aviso ativo nas áreas pedidas."
                        if has_any_active
                        else "⚠️ **Resposta direta:** não foi possível confirmar os avisos em todas as áreas pedidas."
                        if has_any_unavailable
                        else "✅ **Resposta direta:** não há avisos meteorológicos ativos nas áreas pedidas neste momento."
                    )
                    return "\n".join([
                        "### 🌤️ **Estado dos Avisos Meteorológicos**",
                        "",
                        direct,
                        "",
                        "---",
                        "",
                        *area_lines,
                    ]).strip()
                direct = (
                    "⚠️ **Direct answer:** at least one requested area has active warnings."
                    if has_any_active
                    else "⚠️ **Direct answer:** weather warnings could not be confirmed in every requested area."
                    if has_any_unavailable
                    else "✅ **Direct answer:** there are no active weather warnings in the requested areas right now."
                )
                return "\n".join([
                    "### 🌤️ **Weather Warning Status**",
                    "",
                    direct,
                    "",
                    "---",
                    "",
                    *area_lines,
                ]).strip()
            if warnings_tool:
                sections.append(self._invoke_tool(warnings_tool, {"area": "LSB"}))

        if wants_current:
            current_tool = self._get_tool_by_name("get_current_weather_summary")
            if current_tool:
                sections.append(self._invoke_tool(current_tool, {}))

        forecast_tool = self._get_tool_by_name("get_weather_forecast")
        if forecast_tool and wants_forecast and requested_forecast_days:
            sections.append(
                self._invoke_tool(
                    forecast_tool,
                    {
                        "days": requested_forecast_days,
                        "day_offset": int(forecast_window.get("day_offset", 0)) if forecast_window else 0,
                    },
                )
            )

        if not sections:
            current_tool = self._get_tool_by_name("get_current_weather_summary")
            if current_tool:
                sections.append(self._invoke_tool(current_tool, {}))

        if not sections:
            return "Unable to retrieve weather data at the moment."

        return self._compose_direct_weather_response(
            user_message=user_message,
            sections=[str(section) for section in sections if section],
            language=language,
            forecast_window=forecast_window,
        )

    @classmethod
    def _compose_direct_weather_response(
        cls,
        *,
        user_message: str,
        sections: list[str],
        language: str,
        forecast_window: Optional[dict[str, Any]] = None,
    ) -> str:
        """Prepend a query-specific answer before grounded weather details."""
        # The direct answer reads the full tool output (warning periods included);
        # the details shown drop warnings that end before the requested day.
        original_body = cls._strip_redundant_body_heading("\n\n---\n\n".join(section for section in sections if section).strip())
        sections = [cls._drop_warnings_ended_before_window(section, forecast_window, language) for section in sections]
        body = "\n\n---\n\n".join(section for section in sections if section).strip()
        body = cls._strip_redundant_body_heading(body)
        direct_answer = cls._build_direct_weather_answer(user_message, original_body, language, forecast_window)
        if language == "pt":
            replacements = {
                "❌ Failed to fetch weather warnings from IPMA.": "⚠️ Não foi possível obter os avisos do IPMA; o estado atual não está confirmado.",
                "⚠️ Could not fetch weather warnings.": "⚠️ Não foi possível obter os avisos do IPMA; o estado atual não está confirmado.",
                "❌ Failed to fetch weather forecast from IPMA.": "⚠️ Não foi possível obter a previsão do IPMA.",
                "❌ Could not fetch today's forecast.": "⚠️ Não foi possível obter a previsão do IPMA para hoje.",
                "Earlier forecast retrieved at ": "Previsão anterior obtida em ",
                "; a newer forecast could not be obtained.": "; não foi possível obter uma previsão mais recente.",
                "Current weather warnings must be confirmed separately.": "Os avisos meteorológicos atuais precisam de confirmação separada.",
                "Published weather warnings": "Avisos meteorológicos publicados",
                "warnings are published for upcoming periods.": "existem avisos publicados para períodos futuros.",
            }
        else:
            replacements = {
                "❌ Failed to fetch weather warnings from IPMA.": "⚠️ Could not obtain the IPMA weather warnings; their current status is not confirmed.",
                "⚠️ Could not fetch weather warnings.": "⚠️ Could not obtain the IPMA weather warnings; their current status is not confirmed.",
                "❌ Failed to fetch weather forecast from IPMA.": "⚠️ Could not obtain the IPMA forecast.",
                "❌ Could not fetch today's forecast.": "⚠️ Could not obtain today's IPMA forecast.",
            }
        for original, translated in replacements.items():
            body = body.replace(original, translated)
        title = cls._weather_title_for_query(
            user_message,
            language,
            tool_text=body,
            forecast_window=forecast_window,
        )
        if not direct_answer:
            return f"{title}\n\n{body}".strip()
        if not body:
            return f"{title}\n\n{direct_answer}".strip()
        if cls._is_redundant_clear_warning_body(user_message, direct_answer, body):
            return f"{title}\n\n{direct_answer}".strip()
        return f"{title}\n\n{direct_answer}\n\n---\n\n{body}".strip()

    @classmethod
    def _strip_redundant_body_heading(cls, body: str) -> str:
        """Drop the tool-emitted top heading that duplicates the H3 title.

        Tools such as ``get_weather_forecast`` emit a leading line like
        ``🌤️ Weather Forecast for Lisbon`` which, after PT translation,
        becomes ``🌤️ Previsão do Tempo para Lisboa``. The agent already
        prepends a canonical H3 title (``### 🌤️ **Previsão Meteorológica de
        Lisboa**``), so keeping the tool heading produces a duplicated
        sub-title. Remove it conservatively while preserving every other
        body line.
        """
        if not body:
            return body
        heading_re = re.compile(
            r"^\s*\**\s*🌤️?\s*\**\s*"
            r"(?:Weather Forecast for Lisbon|Previs[aã]o do Tempo para Lisboa|"
            r"Lisbon Weather Summary|Resumo Meteorol[oó]gico de Lisboa)"
            r"\s*\**\s*:?\s*$",
            re.IGNORECASE,
        )
        out_lines: list[str] = []
        for line in body.splitlines():
            if heading_re.match(line):
                continue
            out_lines.append(line)
        # Collapse leading blank lines created by the strip.
        while out_lines and not out_lines[0].strip():
            out_lines.pop(0)
        return "\n".join(out_lines).strip()

    @classmethod
    def _is_redundant_clear_warning_body(cls, user_message: str, direct_answer: str, body: str) -> bool:
        """Return whether a warning tool body only repeats the direct answer."""
        normalized_query = cls._normalize_weather_query(user_message)
        if not any(term in normalized_query for term in _WARNING_QUERY_TERMS):
            return False

        combined_direct = cls._normalize_weather_query(direct_answer)
        combined_body = cls._normalize_weather_query(body)
        if re.search(r"published weather warnings|avisos meteorologicos publicados|\bperiod\s*:|\bperiodo\s*:", combined_body):
            return False
        clear_warning_pattern = r"no active weather warnings|sem avisos meteorol|n[aã]o h[aá] avisos meteorol"
        direct_says_clear = bool(re.search(clear_warning_pattern, combined_direct))
        body_says_clear = bool(re.search(clear_warning_pattern, combined_body))
        body_has_forecast_details = bool(
            re.search(
                r"\b(?:forecast|previsao|temperature|temperatura|rain|chuva|wind|vento|precipitation|precipitacao)\b|°c",
                combined_body,
                flags=re.IGNORECASE,
            )
        )
        if body_has_forecast_details:
            return False
        body_has_active_details = bool(
            re.search(
                r"yellow|orange|red|amarelo|laranja|vermelho|rough sea|vento|chuva|wind|rain|agita",
                combined_body,
            )
        )
        return direct_says_clear and body_says_clear and not body_has_active_details

    @classmethod
    def _weather_title_for_query(
        cls,
        user_message: str,
        language: str,
        *,
        tool_text: str = "",
        forecast_window: Optional[dict[str, Any]] = None,
    ) -> str:
        """Build the canonical H3 weather title for the query intent."""
        normalized = cls._normalize_weather_query(user_message)
        asks_warnings = any(term in normalized for term in _WARNING_QUERY_TERMS)
        has_forecast_data = bool(forecast_window) or bool(
            re.search(
                r"\b(?:forecast|previs[aã]o|temperature|temperatura|rain|chuva|wind|vento|humidity|humidade)\b",
                tool_text,
                flags=re.IGNORECASE,
            )
        )
        has_clear_no_warning_status = bool(
            re.search(
                r"no active weather warnings|sem avisos meteorol|n[aã]o h[aá] avisos meteorol",
                tool_text,
                flags=re.IGNORECASE,
            )
        )
        has_active_warning_data = asks_warnings and not has_clear_no_warning_status and bool(
            re.search(
                r"(?:active weather warnings for|avisos meteorol[oó]gicos ativos|🟡|🟠|🔴|yellow|orange|red|amarelo|laranja|vermelho)",
                tool_text,
                flags=re.IGNORECASE,
            )
        )
        if cls._is_portugal_overview_query(user_message):
            title = "Visão Meteorológica de Portugal" if language == "pt" else "Portugal Weather Overview"
        elif has_forecast_data:
            title = "Previsão Meteorológica de Lisboa" if language == "pt" else "Lisbon Weather Forecast"
        elif asks_warnings and has_active_warning_data:
            title = "Avisos meteorológicos ativos" if language == "pt" else "Active Weather Warnings"
        elif asks_warnings:
            title = "Estado dos Avisos Meteorológicos" if language == "pt" else "Weather Warning Status"
        elif cls._is_current_weather_query(user_message):
            title = "Resumo Meteorológico de Lisboa" if language == "pt" else "Lisbon Weather Summary"
        else:
            title = "Previsão Meteorológica" if language == "pt" else "Weather Forecast"
        return f"### 🌤️ **{title}**"

    @classmethod
    def _build_direct_weather_answer(
        cls,
        user_message: str,
        tool_text: str,
        language: str,
        forecast_window: Optional[dict[str, Any]],
    ) -> str:
        """Build a concise first answer tailored to the user's weather question."""
        normalized = cls._normalize_weather_query(user_message)
        is_pt = language == "pt"
        asks_warnings = any(term in normalized for term in _WARNING_QUERY_TERMS)
        if asks_warnings and cls._warning_tool_result_status(tool_text) == "unavailable":
            return (
                "⚠️ **Resposta direta:** não foi possível confirmar se existem **avisos meteorológicos ativos** para Lisboa."
                if is_pt else
                "⚠️ **Direct answer:** I could not confirm whether **weather warnings are active** for Lisbon."
            )
        forecast_unavailable = bool(re.search(
            r"failed to fetch weather forecast|could not fetch today's forecast|"
            r"no forecast data available", tool_text, re.IGNORECASE,
        ))
        if not asks_warnings and forecast_unavailable:
            return (
                "⚠️ **Resposta direta:** não foi possível obter a previsão do IPMA para responder à tua pergunta."
                if is_pt else
                "⚠️ **Direct answer:** I could not obtain the IPMA forecast needed to answer your question."
            )
        if not asks_warnings and forecast_window and cls._is_specific_hour_query(user_message):
            return (
                "✅ **Resposta direta:** a previsão do IPMA é diária, por isso não consigo confirmar o tempo para as horas pedidas."
                if is_pt else
                "✅ **Direct answer:** IPMA's forecast is daily, so I can't confirm the weather for the requested hours."
            )
        if re.search(r"\b(?:temperatura|temperature)\b", normalized) and re.search(
            r"\b(?:agora|neste momento|at the moment|right now|current temperature)\b", normalized,
        ):
            return (
                "✅ **Resposta direta:** a temperatura instantânea pedida não está confirmada. Tenho a previsão diária para Lisboa."
                if is_pt else
                "✅ **Direct answer:** I can't confirm the current temperature. I have the daily forecast for Lisbon."
            )
        no_warnings = bool(
            re.search(
                r"no active weather warnings|sem avisos meteorol|n[aã]o h[aá] avisos meteorol",
                tool_text,
                re.IGNORECASE,
            )
        )

        if any(term in normalized for term in _WARNING_QUERY_TERMS):
            period_answer = cls._warning_answer_for_requested_period(
                tool_text,
                forecast_window,
                is_pt,
            )
            if "weekend" in normalized or "fim de semana" in normalized:
                coverage = cls._weekend_coverage_sentence(forecast_window, is_pt)
                warning_answer = period_answer or (
                    "✅ **Resposta direta:** não há **avisos meteorológicos ativos** para Lisboa neste momento."
                    if is_pt and no_warnings
                    else "✅ **Direct answer:** no, there are **no active weather warnings** for Lisbon right now."
                    if no_warnings
                    else "⚠️ **Resposta direta:** há avisos meteorológicos ativos para Lisboa."
                    if is_pt
                    else "⚠️ **Direct answer:** there are active weather warnings for Lisbon."
                )
                return f"{warning_answer}\n\n{coverage}".strip()
            if period_answer:
                return period_answer
            out_of_horizon_day = cls._named_day_outside_horizon_sentence(user_message, is_pt)
            if no_warnings:
                warning_answer = (
                    "✅ **Resposta direta:** não, não há **avisos meteorológicos ativos** para Lisboa neste momento."
                    if is_pt
                    else "✅ **Direct answer:** no, there are **no active weather warnings** for Lisbon right now."
                )
                return f"{warning_answer}\n\n{out_of_horizon_day}".strip()
            warning_answer = (
                "⚠️ **Resposta direta:** sim, há **avisos meteorológicos ativos** para Lisboa neste momento."
                if is_pt
                else "⚠️ **Direct answer:** yes, there are **active weather warnings** for Lisbon right now."
            )
            return f"{warning_answer}\n\n{out_of_horizon_day}".strip()

        asks_what_to_bring = bool(
            re.search(r"\b(?:jacket|coat|casaco|umbrella|guarda[- ]?chuva|wear|vestir|roupa|bring|levar)\b", normalized)
        )
        if ("tonight" in normalized or "esta noite" in normalized or "hoje a noite" in normalized) and not asks_what_to_bring:
            minimum = cls._extract_temperature_min(tool_text)
            if minimum:
                return (
                    f"🌙 Esta noite, Lisboa deverá descer até cerca de **{minimum}°C**."
                    if is_pt
                    else f"🌙 Tonight should get down to about **{minimum}°C** in Lisbon."
                )

        practical_advice_terms = [
            "suitable",
            "avoid",
            "good for",
            "wear",
            "wearing",
            "clothes",
            "clothing",
            "walking",
            "walk",
            "walk outdoors",
            "riverside",
            "outdoors",
            "outside",
            "queue",
            "waiting outside",
            "stand outside",
            "adequado",
            "evitar",
            "bom para",
            "vestir",
            "roupa",
            "caminhar",
            "passeio",
            "andar ao ar livre",
            "ar livre",
            "fila",
            "cá fora",
            "ca fora",
            "ficar fora",
            "umbrella",
            "guarda chuva",
            "jacket",
            "coat",
            "casaco",
            "hat",
            "cap",
            "sunscreen",
            "sun cream",
            "sunblock",
            "chapeu",
            "bone",
            "protetor solar",
            "protector solar",
            "oculos de sol",
        ]

        # Whole-word matching: "hat" must not fire inside "what", nor "cap" inside "capital".
        asks_practical_advice = any(
            re.search(rf"(?<![a-z]){re.escape(term)}(?![a-z])", normalized) for term in practical_advice_terms
        )
        if (
            ("rain" in normalized or "chuva" in normalized or "chover" in normalized)
            and not asks_practical_advice
        ):
            rain = cls._extract_rain_summary(tool_text)
            if rain:
                return cls._rain_direct_answer(rain, is_pt)

        if asks_practical_advice:
            minimum = cls._extract_temperature_min(tool_text)
            maximum = cls._extract_temperature_max(tool_text)
            rain = cls._extract_rain_summary(tool_text)
            wind = cls._extract_wind_summary(tool_text)
            min_temp = cls._temperature_to_float(minimum)
            max_temp = cls._temperature_to_float(maximum)
            asks_sun_protection = bool(
                re.search(
                    r"\b(?:hat|cap|sunscreen|sun cream|sunblock|chapeu|bone|protetor solar|protector solar|oculos de sol)\b",
                    normalized,
                )
            )
            asks_umbrella = bool(re.search(r"\b(?:umbrella|guarda[-\s]?chuva|impermeavel|rain shell)\b", normalized))
            asks_jacket = bool(re.search(r"\b(?:jacket|coat|casaco)\b", normalized))
            asks_rain = bool(re.search(r"\b(?:rain|raining|chuva|chover|precipitacao|precipitation)\b", normalized))
            # An explicit rain question gets its own sentence in the direct
            # answer; an umbrella answer already states the rain outlook.
            rain_answer = (
                f" {cls._rain_direct_answer(rain, is_pt)}" if rain and asks_rain and not asks_umbrella else ""
            )
            explicitly_requested_items = sum([asks_sun_protection, asks_umbrella, asks_jacket])
            if explicitly_requested_items > 1:
                probability = float(rain.get("probability", 0) or 0) if rain else 0.0
                warm_note = bool(max_temp is not None and max_temp >= 24)
                advice_lines: list[str] = []
                verdicts: list[str] = []
                if asks_jacket:
                    verdicts.append("leva um casaco leve" if is_pt else "bring a light jacket")
                    advice_lines.append(
                        (
                            f"- 🧥 **Casaco:** sim, leva um casaco leve{cls._jacket_reason(minimum, rain, is_pt)}."
                            if is_pt
                            else f"- 🧥 **Jacket:** yes, bring a light jacket{cls._jacket_reason(minimum, rain, is_pt)}."
                        )
                    )
                if asks_umbrella:
                    if probability < 25:
                        verdicts.append(
                            "o guarda-chuva não parece necessário" if is_pt else "an umbrella is probably not needed"
                        )
                        advice_lines.append(
                            "- ☂️ **Guarda-chuva:** não parece necessário; a chuva está pouco provável."
                            if is_pt
                            else "- ☂️ **Umbrella:** probably not needed; rain looks unlikely."
                        )
                    else:
                        verdicts.append("leva guarda-chuva" if is_pt else "bring an umbrella")
                        advice_lines.append(
                            "- ☂️ **Guarda-chuva:** leva um compacto ou impermeável, porque há possibilidade de chuva."
                            if is_pt
                            else "- ☂️ **Umbrella:** bring a compact umbrella or rain shell because rain is possible."
                        )
                if asks_sun_protection:
                    sun_item = (
                        "chapéu/boné e protetor solar"
                        if is_pt and ("protetor" in normalized or "protector" in normalized)
                        else "chapéu ou boné"
                        if is_pt
                        else "a hat/cap and sunscreen"
                        if re.search(r"\b(?:sunscreen|sun cream|sunblock)\b", normalized)
                        else "a hat or cap"
                    )
                    if is_pt:
                        sun_reason = (
                            f" porque a máxima prevista chega a **{maximum}°C**"
                            if warm_note and maximum
                            else " se fores estar ao ar livre durante muito tempo"
                        )
                    else:
                        sun_reason = (
                            f" because the forecast high reaches **{maximum}°C**"
                            if warm_note and maximum
                            else " if you will be outdoors for a long period"
                        )
                    verdicts.append(f"leva {sun_item}" if is_pt else f"bring {sun_item}")
                    advice_lines.append(
                        (
                            f"- 🧢 **Sol:** leva **{sun_item}**{sun_reason}."
                            if is_pt
                            else f"- 🧢 **Sun:** bring **{sun_item}**{sun_reason}."
                        )
                    )
                direct_line = (
                    f"✅ **Resposta direta:** {'; '.join(verdicts)}."
                    if is_pt
                    else f"✅ **Direct answer:** {'; '.join(verdicts)}."
                )
                return f"{direct_line}{rain_answer}\n\n" + "\n".join(advice_lines)
            if asks_sun_protection:
                warm_note = bool(max_temp is not None and max_temp >= 24)
                if is_pt:
                    item = "chapéu/boné e protetor solar" if "protetor" in normalized or "protector" in normalized else "chapéu ou boné"
                    reason = (
                        f", sobretudo nas horas de maior sol, porque a máxima prevista chega a **{maximum}°C**"
                        if warm_note and maximum
                        else " se fores estar ao ar livre durante muito tempo"
                    )
                    return f"✅ **Resposta direta:** sim, leva **{item}**{reason}."
                item = "a hat/cap and sunscreen" if re.search(r"\b(?:sunscreen|sun cream|sunblock)\b", normalized) else "a hat or cap"
                reason = (
                    f", especially around the sunniest hours, because the forecast high reaches **{maximum}°C**"
                    if warm_note and maximum
                    else " if you will be outdoors for a long period"
                )
                return f"✅ **Direct answer:** yes, bring **{item}**{reason}."
            if asks_umbrella:
                probability = float(rain.get("probability", 0) or 0) if rain else 0.0
                if is_pt:
                    if probability < 25:
                        return "✅ **Resposta direta:** não parece necessário levares guarda-chuva; a chuva está pouco provável."
                    return "✅ **Resposta direta:** leva um **guarda-chuva compacto** ou impermeável, porque há possibilidade de chuva."
                if probability < 25:
                    return "✅ **Direct answer:** you probably do not need an umbrella; rain looks unlikely."
                return "✅ **Direct answer:** bring a **compact umbrella** or rain shell because rain is possible."
            if asks_jacket:
                return f"{cls._jacket_answer(minimum, rain, is_pt)}{rain_answer}"
            # A wind layer is advice for a strong wind, or a moderate one on a cool day.
            wind_strength = cls._normalize_weather_query(wind or "")
            needs_wind_layer = bool(
                re.search(r"\b(?:strong|forte|very strong|muito forte)\b", wind_strength)
                or (re.search(r"\b(?:moderate|moderado)\b", wind_strength) and (max_temp is None or max_temp < 24))
            )
            rain_probability = float(rain.get("probability", 0) or 0) if rain else None
            if is_pt:
                advice_parts = []
                if min_temp is not None and min_temp <= 17:
                    advice_parts.append("leva **casaco leve**" + ("" if max_temp is not None and max_temp < 20 else " para o início e o fim do dia"))
                if max_temp is not None and max_temp >= 27:
                    advice_parts.append("leva água e proteção solar")
                if rain_probability is not None and rain_probability >= 35:
                    advice_parts.append("leva guarda-chuva compacto ou impermeável")
                if needs_wind_layer:
                    advice_parts.append("leva uma camada que corte o vento")
                if not advice_parts:
                    advice_parts.append("usa roupa confortável")
                conditions = [f"**{minimum}°C** a **{maximum}°C**"] if minimum and maximum else []
                if rain_probability is not None and rain_probability < 20:
                    conditions.append("sem chuva prevista")
                forecast_note = f" ({', '.join(conditions)})" if conditions else ""
                if any(term in normalized for term in ["fila", "ca fora", "cá fora", "ficar fora"]):
                    suitability = "Para esperar numa fila ao ar livre"
                else:
                    suitability = "Parece adequado para caminhar" if any(term in normalized for term in ["adequado", "bom para", "evitar", "passeio"]) else "Para caminhar ao ar livre"
                return f"✅ **Resposta direta:** 👟 {suitability}: {', '.join(advice_parts)}{forecast_note}.{rain_answer}"
            advice_parts = []
            if min_temp is not None and min_temp <= 17:
                advice_parts.append("wear a **light jacket**" + ("" if max_temp is not None and max_temp < 20 else " for the start and end of the day"))
            if max_temp is not None and max_temp >= 27:
                advice_parts.append("bring water and sun protection")
            if rain_probability is not None and rain_probability >= 35:
                advice_parts.append("carry a compact umbrella or rain shell")
            if needs_wind_layer:
                advice_parts.append("add a wind-resistant layer")
            if not advice_parts:
                advice_parts.append("wear comfortable clothes")
            conditions = [f"**{minimum}°C** to **{maximum}°C**"] if minimum and maximum else []
            if rain_probability is not None and rain_probability < 20:
                conditions.append("no rain expected")
            forecast_note = f" ({', '.join(conditions)})" if conditions else ""
            if any(term in normalized for term in ["queue", "waiting outside", "stand outside", "outside"]):
                suitability = "For queueing outside"
            else:
                suitability = "It looks suitable for a walk" if any(term in normalized for term in ["suitable", "good for", "avoid", "riverside"]) else "For walking outdoors"
            return f"✅ **Direct answer:** 👟 {suitability}: {', '.join(advice_parts)}{forecast_note}.{rain_answer}"

        if "wind" in normalized or "vento" in normalized:
            wind = cls._extract_wind_summary(tool_text)
            if wind:
                future_reference = (
                    "tomorrow" in normalized
                    or "amanha" in normalized
                    or "amanhã" in normalized
                    or "saturday" in normalized
                    or "sunday" in normalized
                    or "sabado" in normalized
                    or "sábado" in normalized
                    or "domingo" in normalized
                )
                time_label_pt = "Na data pedida" if future_reference else "Hoje"
                time_label_en = "For the requested day" if future_reference else "Today"
                return (
                    f"💨 {time_label_pt}, o vento em Lisboa está de **{wind}**."
                    if is_pt
                    else f"💨 {time_label_en}, Lisbon's wind is **{wind}**."
                )

        if any(term in normalized for term in ["jacket", "coat", "casaco"]):
            minimum = cls._extract_temperature_min(tool_text)
            rain = cls._extract_rain_summary(tool_text)
            return cls._jacket_answer(minimum, rain, is_pt)

        if any(term in normalized for term in ["sailing", "sail", "vela", "boat", "barco", "safe", "seguro"]):
            wind = cls._extract_wind_summary(tool_text)
            if is_pt:
                return (
                    "⛵ Não consigo certificar se é seguro velejar só com estes dados meteorológicos urbanos. "
                    f"Usa os avisos, a chuva e o vento{f' ({wind})' if wind else ''} apenas como contexto e confirma sempre a previsão marítima oficial antes de sair."
                )
            return (
                "⛵ I cannot certify sailing safety from these urban weather data alone. "
                f"Use warnings, rain, and wind{f' ({wind})' if wind else ''} only as context, and check the official marine forecast before departing."
            )

        if cls._is_portugal_overview_query(user_message):
            return (
                "🇵🇹 Aqui está uma visão geral meteorológica de Portugal com Lisboa destacada."
                if is_pt
                else "🇵🇹 Here is a bounded Portugal-wide weather overview, with Lisbon highlighted."
            )

        summary = cls._one_day_forecast_summary(tool_text, is_pt) or cls._multi_day_forecast_summary(tool_text, is_pt)
        if summary:
            return f"✅ **{'Resposta direta' if is_pt else 'Direct answer'}:** {summary}"
        return (
            "✅ **Resposta direta:** Aqui está a previsão meteorológica disponível para Lisboa."
            if is_pt
            else "✅ **Direct answer:** Here is the available weather information for Lisbon."
        )

    @classmethod
    def _one_day_forecast_summary(cls, tool_text: str, is_pt: bool) -> str:
        """Summarize a single-day forecast in one sentence (conditions, range, rain, wind)."""
        day_headings = re.findall(
            r"(?m)^\s*(?:#{2,4}\s+)?[^\w\s]+\s+(?:\*\*)?((?:Monday|Tuesday|Wednesday|Thursday|Friday|Saturday|Sunday)"
            r",\s+[A-Z][a-z]{2}\s+\d{1,2})",
            tool_text,
        )
        if len(day_headings) != 1:
            return ""
        minimum = cls._extract_temperature_min(tool_text)
        maximum = cls._extract_temperature_max(tool_text)
        if not (minimum and maximum):
            return ""
        # The condition line of a day is indented ("   🌤️ Clear sky" or
        # "   🌤️ Conditions: Clear sky"); the column-0 "🌤️ Weather Forecast for
        # Lisbon" is the title, not a condition.
        condition_match = re.search(
            r"(?m)^[ \t]+(?:-\s*)?🌤️[ \t]*(?:\*\*)?(?:(?:Conditions?|Condição|Condições)(?:\*\*)?:(?:\*\*)?[ \t]*)?([^\n]+)$",
            tool_text,
        )
        condition = condition_match.group(1).strip().rstrip(".").lower() if condition_match else ""
        if is_pt:
            # IPMA's descriptions come in English; a Portuguese answer keeps
            # only a condition it can name in Portuguese.
            condition = _CONDITIONS_PT.get(condition, "")
        day_label = day_headings[0].strip()
        if is_pt:
            weekday, month, day_number = re.match(r"(\w+),\s+(\w+)\s+(\d+)", day_label).groups()
            day_label = f"{_WEEKDAYS_PT.get(weekday, weekday)}, {int(day_number)} de {_MONTHS_PT.get(month, month)}"
        day_headings = [day_label]
        rain = cls._extract_rain_summary(tool_text)
        wind = cls._extract_wind_summary(tool_text)
        parts: list[str] = []
        if is_pt:
            parts.append(f"{day_headings[0].strip()}: {condition + ', ' if condition else ''}entre **{minimum}°C** e **{maximum}°C**")
            if rain:
                probability = rain["probability"]
                parts.append(
                    "sem chuva prevista" if probability < 20 else f"possibilidade de chuva ({probability:g}%)" if probability < 60 else f"chuva provável ({probability:g}%)"
                )
            if wind:
                parts.append(f"vento {cls._wind_phrase(wind, is_pt=True)}")
        else:
            parts.append(f"{day_headings[0].strip()}: {condition + ', ' if condition else ''}**{minimum}°C** to **{maximum}°C**")
            if rain:
                probability = rain["probability"]
                parts.append(
                    "no rain expected" if probability < 20 else f"rain possible ({probability:g}%)" if probability < 60 else f"rain likely ({probability:g}%)"
                )
            if wind:
                parts.append(f"{cls._wind_phrase(wind, is_pt=False)} wind")
        return ", ".join(parts) + "."

    @classmethod
    def _multi_day_forecast_summary(cls, tool_text: str, is_pt: bool) -> str:
        """Summarize a forecast of several days in one sentence (days, rain, range, wind).

        "De quinta a sábado: sem chuva prevista, entre 16,8°C e 35,2°C, vento
        norte moderado." Days with rain likely are named.
        """
        headings = list(
            re.finditer(
                r"(?m)^\s*(?:#{2,4}\s+)?[^\w\s]+\s+(?:\*\*)?((Monday|Tuesday|Wednesday|Thursday|Friday|Saturday|Sunday)"
                r",\s+[A-Z][a-z]{2}\s+\d{1,2})",
                tool_text,
            )
        )
        if len(headings) < 2:
            return ""
        days: list[dict[str, Any]] = []
        for index, heading in enumerate(headings):
            end = headings[index + 1].start() if index + 1 < len(headings) else len(tool_text)
            section = tool_text[heading.start():end]
            rain = cls._extract_rain_summary(section)
            days.append(
                {
                    "weekday": heading.group(2),
                    "low": cls._temperature_to_float(cls._extract_temperature_min(section)),
                    "high": cls._temperature_to_float(cls._extract_temperature_max(section)),
                    "rain": rain["probability"] if rain else None,
                    "wind": cls._extract_wind_summary(section),
                }
            )
        lows = [day["low"] for day in days if day["low"] is not None]
        highs = [day["high"] for day in days if day["high"] is not None]
        if not (lows and highs):
            return ""
        rainy = [day for day in days if (day["rain"] or 0) >= 40]
        dry = all(day["rain"] is not None and day["rain"] < 20 for day in days)
        winds = {day["wind"] for day in days if day["wind"]}
        wind = next(iter(winds)) if len(winds) == 1 else ""
        if is_pt:
            names = {weekday: _WEEKDAYS_PT.get(weekday, weekday).split("-")[0].lower() for weekday in (day["weekday"] for day in days)}
            span = f"De {names[days[0]['weekday']]} a {names[days[-1]['weekday']]}"
            if rainy:
                rain_text = "chuva provável " + " e ".join(
                    f"{'no' if day['weekday'] in {'Saturday', 'Sunday'} else 'na'} {names[day['weekday']]} ({day['rain']:g}%)"
                    for day in rainy
                )
            else:
                rain_text = "sem chuva prevista" if dry else "pouca probabilidade de chuva"
            parts = [f"{span}: {rain_text}", f"entre **{min(lows):g}°C** e **{max(highs):g}°C**"]
            if wind:
                parts.append(f"vento {cls._wind_phrase(wind, is_pt=True)}")
        else:
            span = f"{days[0]['weekday']} to {days[-1]['weekday']}"
            if rainy:
                rain_text = "rain likely on " + " and ".join(f"{day['weekday']} ({day['rain']:g}%)" for day in rainy)
            else:
                rain_text = "no rain expected" if dry else "a low chance of rain"
            parts = [f"{span}: {rain_text}", f"**{min(lows):g}°C** to **{max(highs):g}°C**"]
            if wind:
                parts.append(f"{cls._wind_phrase(wind, is_pt=False)} wind")
        return ", ".join(parts) + "."

    @staticmethod
    def _wind_phrase(wind: str, *, is_pt: bool) -> str:
        """Turn "North (Moderate)" into "moderate north" / "norte moderado"."""
        match = re.match(r"\s*([A-Za-z]+)\s*\(([^)]+)\)", wind or "")
        if not match:
            return wind.lower()
        direction, strength = match.group(1).lower(), match.group(2).lower()
        if not is_pt:
            return f"{strength} {direction}"
        directions = {
            "north": "norte", "south": "sul", "east": "leste", "west": "oeste",
            "northeast": "nordeste", "northwest": "noroeste", "southeast": "sudeste", "southwest": "sudoeste",
        }
        strengths = {"weak": "fraco", "moderate": "moderado", "strong": "forte", "very strong": "muito forte"}
        return f"{directions.get(direction, direction)} {strengths.get(strength, strength)}"

    @staticmethod
    def _active_warning_windows(tool_text: str) -> list[tuple[str, datetime, datetime]]:
        """Parse active warnings (type, start, end) from the warnings tool output."""
        month_numbers = {
            month: index
            for index, month in enumerate(
                ("jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"),
                start=1,
            )
        }
        now = datetime.now()

        def parse_point(value: str) -> Optional[datetime]:
            match = re.match(r"\s*([A-Za-z]{3})\w*\s+(\d{1,2}),\s*(\d{1,2}):(\d{2})", value)
            if not match or match.group(1).lower() not in month_numbers:
                return None
            month = month_numbers[match.group(1).lower()]
            year = now.year + (1 if month < now.month - 6 else 0)
            return datetime(year, month, int(match.group(2)), int(match.group(3)), int(match.group(4)))

        windows: list[tuple[str, datetime, datetime]] = []
        current_type = ""
        for line in str(tool_text or "").splitlines():
            type_match = re.match(r"^\s*-\s+[🟡🟠🔴]\s*\S*\s*\*\*([^*]+)\*\*", line)
            if type_match:
                current_type = type_match.group(1).strip()
                continue
            period_match = re.search(r"\*\*(?:Period|Período):\*\*\s*(.+?)\s*→\s*(.+)$", line)
            if period_match and current_type:
                start, end = parse_point(period_match.group(1)), parse_point(period_match.group(2))
                if start and end:
                    windows.append((current_type, start, end))
        return windows

    @classmethod
    def _drop_warnings_ended_before_window(
        cls,
        section: str,
        forecast_window: Optional[dict[str, Any]],
        language: str,
    ) -> str:
        """Replace a warnings list that ends before the requested day with one status line.

        A question about tomorrow should not show today's warning as if it
        applied; the line still says which warning ends and when.
        """
        if not forecast_window or not int(forecast_window.get("day_offset") or 0):
            return section
        windows = cls._active_warning_windows(section)
        if not windows:
            return section
        period_start = datetime.now().replace(hour=0, minute=0, second=0, microsecond=0) + timedelta(
            days=int(forecast_window.get("day_offset") or 0)
        )
        if any(end > period_start for _label, _start, end in windows):
            return section
        is_pt = language == "pt"
        ends = ", ".join(
            f"{_WARNING_TYPE_PT.get(label.lower(), label).lower()} até {end.strftime('%d/%m')} às {end.strftime('%H:%M')}"
            if is_pt
            else f"{label} until {end.strftime('%b %d, %H:%M')}"
            for label, _start, end in windows
        )
        return (
            f"✅ **Avisos:** sem avisos publicados para o período pedido (o aviso em vigor termina antes: {ends})."
            if is_pt
            else f"✅ **Warnings:** none published for the requested period (the current warning ends before it: {ends})."
        )

    @classmethod
    def _warning_answer_for_requested_period(
        cls,
        tool_text: str,
        forecast_window: Optional[dict[str, Any]],
        is_pt: bool,
    ) -> str:
        """Answer "any warnings for <day/weekend>?" against the warning periods.

        IPMA warnings carry start and end times, so a warning that ends before
        the requested day does not cover it. Returns an empty string when the
        question is about "now" or the periods cannot be read.
        """
        if not forecast_window or forecast_window.get("label") in {None, "today", "tonight"}:
            return ""
        windows = cls._active_warning_windows(tool_text)
        if not windows:
            return ""
        today = datetime.now().replace(hour=0, minute=0, second=0, microsecond=0)
        period_start = today + timedelta(days=int(forecast_window.get("day_offset") or 0))
        period_end = period_start + timedelta(days=max(1, int(forecast_window.get("days") or 1)))
        overlapping = [window for window in windows if window[1] < period_end and window[2] > period_start]
        horizon_note = (
            "O IPMA publica avisos com até 3 dias de antecedência; confirma perto da data."
            if is_pt
            else "IPMA issues warnings up to 3 days ahead; check again closer to the date."
        )

        def label_for(warning_type: str) -> str:
            if not is_pt:
                return warning_type
            return _WARNING_TYPE_PT.get(warning_type.lower(), warning_type).lower()

        if overlapping:
            labels = ", ".join(dict.fromkeys(label_for(window[0]) for window in overlapping))
            return (
                f"⚠️ Sim: há avisos que abrangem o período pedido ({labels})."
                if is_pt
                else f"⚠️ Yes: warnings cover the requested period ({labels})."
            )
        ends = ", ".join(
            f"{label_for(label)} até {end.strftime('%d/%m')} às {end.strftime('%H:%M')}"
            if is_pt
            else f"{label} until {end.strftime('%b %d, %H:%M')}"
            for label, _start, end in windows
        )
        return (
            f"✅ Não há avisos publicados para o período pedido. Os avisos em vigor terminam antes ({ends}). {horizon_note}"
            if is_pt
            else f"✅ No warnings are published for the requested period. The current warnings end before it ({ends}). {horizon_note}"
        )

    @staticmethod
    def _weekend_coverage_sentence(forecast_window: Optional[dict[str, Any]], is_pt: bool) -> str:
        """Explain weekend forecast coverage when Saturday/Sunday are partly outside the horizon."""
        if not forecast_window:
            return (
                "⚠️ A previsão para sábado/domingo ainda está fora do horizonte IPMA de 5 dias."
                if is_pt
                else "⚠️ The Saturday/Sunday forecast is still outside IPMA's 5-day horizon."
            )
        if forecast_window.get("partial"):
            return (
                "⚠️ O IPMA só cobre parte do fim de semana neste momento; o restante fica fora do horizonte de 5 dias."
                if is_pt
                else "⚠️ IPMA only covers part of the weekend right now; the rest is outside the 5-day horizon."
            )
        return (
            "✅ A previsão disponível cobre o fim de semana dentro do horizonte IPMA."
            if is_pt
            else "✅ The available forecast covers the weekend within IPMA's horizon."
        )

    @classmethod
    def _named_day_outside_horizon_sentence(cls, user_message: str, is_pt: bool) -> str:
        """Explain when a requested named day is outside IPMA's forecast horizon."""
        weekday_offset = cls._extract_named_weekday_offset(user_message)
        if weekday_offset is None or weekday_offset <= FORECAST_MAX_OFFSET:
            return ""
        return (
            "⚠️ O dia pedido ainda está fora do horizonte IPMA de 5 dias, por isso não consigo confirmar avisos específicos para essa data."
            if is_pt
            else "⚠️ The requested day is still outside IPMA's 5-day horizon, so I can't confirm date-specific warnings yet."
        )

    @staticmethod
    def _extract_temperature_min(tool_text: str) -> Optional[str]:
        """Extract the minimum temperature from a weather tool response."""
        match = re.search(r"(?:Temperature|Temperatura)?\D*(\d+(?:\.\d+)?)°C\s+(?:to|a)\s+\d+(?:\.\d+)?°C", tool_text, re.IGNORECASE)
        return match.group(1) if match else None

    @staticmethod
    def _extract_temperature_max(tool_text: str) -> Optional[str]:
        """Extract the maximum temperature from a weather tool response."""
        match = re.search(r"(?:Temperature|Temperatura)?\D*\d+(?:\.\d+)?°C\s+(?:to|a)\s+(\d+(?:\.\d+)?)°C", tool_text, re.IGNORECASE)
        return match.group(1) if match else None

    @staticmethod
    def _temperature_to_float(value: Optional[str]) -> Optional[float]:
        """Convert a weather temperature token to a float when possible."""
        if value is None:
            return None
        try:
            return float(str(value).replace(",", "."))
        except ValueError:
            return None

    @staticmethod
    def _extract_wind_summary(tool_text: str) -> Optional[str]:
        """Extract a compact wind summary from a weather tool response."""
        match = re.search(r"💨\s*(?:\*\*)?(?:Wind|Vento)(?:\*\*)?:\s*([^\n]+)", tool_text, re.IGNORECASE)
        if not match:
            return None
        return match.group(1).strip().rstrip(".")

    @staticmethod
    def _extract_rain_summary(tool_text: str) -> Optional[dict[str, Any]]:
        """Extract rain probability and qualitative wording from a weather response."""
        match = re.search(
            r"💧\s*(?:\*\*)?(?:Rain|Chuva|Rain probability|Probabilidade de chuva)(?:\*\*)?:\s*([^\n]*?)(\d+(?:\.\d+)?)%([^\n]*)",
            tool_text,
            re.IGNORECASE,
        )
        if not match:
            return None
        return {
            "label": re.sub(r"[()|]", " ", f"{match.group(1)} {match.group(3)}").strip(),
            "probability": float(match.group(2)),
        }

    @staticmethod
    def _rain_direct_answer(rain: dict[str, Any], is_pt: bool) -> str:
        """Build a direct rain answer from probability data."""
        probability = rain["probability"]
        if is_pt:
            if probability < 20:
                return f"☔ Não deverá chover em Lisboa; a probabilidade é **{probability:g}%**."
            if probability < 60:
                return f"☔ Pode chover em Lisboa; a probabilidade é **{probability:g}%**."
            return f"☔ Sim, a chuva é provável em Lisboa; a probabilidade é **{probability:g}%**."
        if probability < 20:
            return f"☔ Rain is unlikely in Lisbon; the probability is **{probability:g}%**."
        if probability < 60:
            return f"☔ Rain is possible in Lisbon; the probability is **{probability:g}%**."
        return f"☔ Yes, rain is likely in Lisbon; the probability is **{probability:g}%**."

    @classmethod
    def _jacket_answer(cls, minimum: Optional[str], rain: Optional[dict[str, Any]], is_pt: bool) -> str:
        """Answer "should I bring a jacket?" from the low and the rain chance.

        A 20 °C night needs no jacket; a 14 °C one or a likely shower does.
        """
        try:
            low = float(str(minimum).replace(",", ".")) if minimum else None
        except ValueError:
            low = None
        rainy = bool(rain and float(rain.get("probability", 0) or 0) >= 40)
        label = "✅ **Resposta direta:** 🧥 " if is_pt else "✅ **Direct answer:** 🧥 "
        if rainy or low is None or low < 16:
            text = (
                f"Sim, leva um **casaco leve**{cls._jacket_reason(minimum, rain, is_pt)}."
                if is_pt
                else f"Yes, bring a **light jacket**{cls._jacket_reason(minimum, rain, is_pt)}."
            )
        elif low < 19:
            text = (
                f"Uma **camada leve** dá jeito ao fim do dia, com mínima de cerca de {minimum}°C."
                if is_pt
                else f"A **light layer** is useful later in the day, with a low around {minimum}°C."
            )
        else:
            # "No rain" only when the forecast says so, not when it is unknown or 20-39%.
            dry = bool(rain) and float(rain.get("probability", 100) or 0) < 20
            text = (
                f"Não deverás precisar de casaco: a mínima fica em cerca de {minimum}°C"
                + (" e não se prevê chuva." if dry else ".")
                if is_pt
                else f"You should not need a jacket: the low stays around {minimum}°C"
                + (" and no rain is expected." if dry else ".")
            )
        return label + text

    @staticmethod
    def _jacket_reason(minimum: Optional[str], rain: Optional[dict[str, Any]], is_pt: bool) -> str:
        """Build a short jacket rationale from minimum temperature and rain probability."""
        reasons = []
        if minimum:
            reasons.append(f"mínima de cerca de {minimum}°C" if is_pt else f"a low around {minimum}°C")
        if rain and rain["probability"] >= 40:
            reasons.append("chuva possível" if is_pt else "possible rain")
        if not reasons:
            return ""
        return " porque há " + " e ".join(reasons) if is_pt else " because there is " + " and ".join(reasons)

    @staticmethod
    def _build_tool_call(name: str, args: dict) -> AIMessage:
        """Creates a deterministic tool call message for the subgraph."""
        return AIMessage(
            content="",
            tool_calls=[
                {
                    "name": name,
                    "args": args,
                    "id": f"auto_{uuid.uuid4().hex}",
                    "type": "tool_call",
                }
            ],
        )

    @staticmethod
    def _build_tool_calls(tool_specs: list[tuple[str, dict]]) -> AIMessage:
        """Create a deterministic multi-tool call message for the subgraph."""
        return AIMessage(
            content="",
            tool_calls=[
                {
                    "name": name,
                    "args": args,
                    "id": f"auto_{uuid.uuid4().hex}",
                    "type": "tool_call",
                }
                for name, args in tool_specs
            ],
        )

    @staticmethod
    def _build_language_instruction(language: str) -> str:
        """Builds a compact language instruction for subgraph LLM steps."""
        return (
            "Respond ENTIRELY in Portuguese (PT-PT)."
            if language == "pt"
            else "Respond ENTIRELY in English."
        )

    def _ensure_subgraph_messages(self, messages: list, language: str) -> list:
        """Ensures weather subgraph LLM calls receive system and language instructions."""
        updated_messages = list(messages)
        if not updated_messages or not isinstance(updated_messages[0], SystemMessage):
            updated_messages = [SystemMessage(content=self._get_runtime_system_prompt(language))] + updated_messages

        if not any(
            isinstance(message, SystemMessage)
            and "Respond ENTIRELY" in str(message.content)
            for message in updated_messages[:3]
        ):
            updated_messages = [
                updated_messages[0],
                SystemMessage(content=self._build_language_instruction(language)),
                *updated_messages[1:],
            ]

        return updated_messages

    @classmethod
    def _build_deterministic_subgraph_tool_call(cls, user_message: str) -> Optional[AIMessage]:
        """Routes obvious weather queries to their canonical tool in the subgraph."""
        query = user_message.lower().strip()

        if cls._is_portugal_overview_query(user_message):
            return cls._build_tool_call("get_portugal_weather_overview", {"day": 0})

        if any(term in query for term in _WARNING_QUERY_TERMS):
            return cls._build_tool_call("get_weather_warnings", {"area": "LSB"})

        forecast_window = cls._resolve_forecast_window(user_message)
        normalized = cls._normalize_weather_query(user_message)
        safety_terms = ["sailing", "sail", "vela", "boat", "barco", "safe", "seguro"]
        if forecast_window and any(term in normalized for term in safety_terms):
            forecast_args = {
                "days": int(forecast_window.get("days", 1)),
                "day_offset": int(forecast_window.get("day_offset", 0)),
            }
            return cls._build_tool_calls(
                [
                    ("get_weather_warnings", {"area": "LSB"}),
                    ("get_weather_forecast", forecast_args),
                ]
            )

        if forecast_window:
            return cls._build_tool_call(
                "get_weather_forecast",
                {
                    "days": int(forecast_window.get("days", 1)),
                    "day_offset": int(forecast_window.get("day_offset", 0)),
                },
            )

        if (
            "current weather summary" in query
            or "right now" in query
            or ("weather" in query and "today" in query)
            or (
                re.search(r"\b(?:wind|vento)\b", query)
                and re.search(r"\b(?:today|hoje|now|agora|current|atual)\b", query)
            )
        ):
            return cls._build_tool_call("get_current_weather_summary", {})

        return None

    @traceable(name="weather_agent", run_type="chain", tags=["sub-agent", "weather"])
    def invoke(
        self, user_message: str, context: str = "", verbose: bool = False
    ) -> str:
        """
        Processes a weather-related query.

        Args:
            user_message: The user's query.
            context: Additional context from other agents (optional).
            verbose: Whether involved tool calls should be printed.

        Returns:
            str: Weather information response.
        """
        # Extract explicit language preference from context if provided
        import re
        query_language = self._infer_weather_query_language(user_message)
        language_match = re.search(r"User language:\s*(en|pt)", context, re.IGNORECASE)
        context_language = language_match.group(1).lower() if language_match else ""
        weak_short_query = len(self._normalize_weather_query(user_message).split()) <= 4
        language = (
            context_language
            if context_language and weak_short_query
            else query_language or context_language or "en"
        )
        if self._is_climate_average_query(user_message):
            return finalize_worker_response(
                self._build_climate_average_limit_message(language),
                agent_name="weather",
                user_query=user_message,
                language=language,
            )

        if self._is_unsupported_weather_data_query(user_message):
            return finalize_worker_response(
                self._run_direct_tool_fallback(user_message),
                agent_name="weather",
                user_query=user_message,
                language=language,
            )

        if self._is_beyond_forecast_horizon_query(user_message):
            return finalize_worker_response(
                self._build_forecast_horizon_limit_message(language),
                agent_name="weather",
                user_query=user_message,
                language=language,
            )

        unsupported_location = self._extract_unsupported_weather_location(user_message)
        if unsupported_location and extract_aml_municipality_mentions(unsupported_location):
            # These tools use Lisbon's forecast and district warnings as the
            # regional reference for other AML municipalities.
            # Accent-insensitive: "Setubal" typed without the accent is "Setúbal".
            location_pattern = "".join(
                f"[{re.escape(char)}{re.escape(base)}]" if base and base != char.lower() else re.escape(char)
                for char in unsupported_location
                for base in [unicodedata.normalize("NFKD", char.lower()).encode("ascii", "ignore").decode("ascii")]
            )
            lisbon_message = re.sub(rf"\b{location_pattern}\b", "Lisboa", user_message, flags=re.IGNORECASE)
            # Only recurse when the place was replaced, or the same message
            # would be read again forever.
            if lisbon_message != user_message:
                response = self.invoke(lisbon_message, context, verbose)
                return self._prepend_regional_reference_note(response, unsupported_location, language)
        if unsupported_location:
            return finalize_worker_response(
                self._build_unsupported_location_message(unsupported_location, language),
                agent_name="weather",
                user_query=user_message,
                language=language,
            )

        if self._is_portugal_overview_query(user_message):
            response = self._run_direct_tool_fallback(user_message)
            return finalize_worker_response(
                response,
                agent_name="weather",
                user_query=user_message,
                language=language,
            )

        if self._is_planning_weather_context_query(user_message):
            context_query = user_message if self._resolve_forecast_window(user_message) else (
                "Qual é a previsão para Lisboa hoje? Existem avisos ativos?"
                if language == "pt"
                else "What is today's Lisbon weather forecast? Are there active warnings?"
            )
            response = self._run_direct_tool_fallback(context_query, include_warnings=True)
            return finalize_worker_response(
                response,
                agent_name="weather",
                user_query=context_query,
                language=language,
            )

        system_prompt = self._get_runtime_system_prompt(language)
        messages = self._build_messages(system_prompt, user_message, context, language=language)
        tool_enforcement_msg = (
            "You MUST use a tool (like get_current_weather_summary) to get real data. "
            "Do NOT answer from your knowledge base. Call the tool now."
        )

        if self._is_current_weather_query(user_message) or self._is_simple_forecast_query(user_message):
            response = self._run_direct_tool_fallback(user_message)
            response = self._append_hourly_caveat(response, user_message, language)
            return finalize_worker_response(
                response,
                agent_name="weather",
                user_query=user_message,
                language=language,
            )

        try:
            response = self.execute_react_loop(
                messages=messages,
                verbose=verbose,
                max_iterations=5,
                tool_enforcement_msg=tool_enforcement_msg,
            )
        except Exception as e:
            if not self._is_content_filter_error(e):
                raise

            if verbose:
                print("      [WEATHER] Retrying with safe prompt variant after content filter...")

            safe_messages = self._build_messages(
                self._get_runtime_system_prompt(language, safe_mode=True),
                user_message,
                context,
                language=language,
            )
            try:
                response = self.execute_react_loop(
                    messages=safe_messages,
                    verbose=verbose,
                    max_iterations=5,
                    tool_enforcement_msg=tool_enforcement_msg,
                )
            except Exception as safe_error:
                if not self._is_content_filter_error(safe_error):
                    raise

                if verbose:
                    print("      [WEATHER] Falling back to direct tool invocation after repeated content-filter blocks...")

                response = self._run_direct_tool_fallback(user_message)

        if self._has_english_language_drift(response, language):
            if verbose:
                print("      [WEATHER] Detected language drift in EN response, switching to deterministic tool output...")
            response = self._run_direct_tool_fallback(user_message)

        response = self._append_hourly_caveat(response, user_message, language)
        return finalize_worker_response(
            response,
            agent_name="weather",
            user_query=user_message,
            language=language,
        )

    def build_subgraph(self) -> "CompiledStateGraph":
        """
        Builds a LangGraph subgraph for this agent.

        Returns:
            CompiledStateGraph: Compiled subgraph for weather queries.
        """

        def agent_node(state: AgentState) -> dict:
            """Weather agent decision node."""
            messages = list(state["messages"])

            user_message = None
            for message in reversed(messages):
                if isinstance(message, HumanMessage) and message.content:
                    user_message = str(message.content)
                    break

            language = self._infer_weather_query_language(user_message or "")

            if user_message and self._is_climate_average_query(user_message):
                return {
                    "messages": [
                        AIMessage(
                            content=self._build_climate_average_limit_message(language)
                        )
                    ]
                }

            if user_message and self._is_unsupported_weather_data_query(user_message):
                return {
                    "messages": [
                        AIMessage(
                            content=self._build_unsupported_weather_data_message(language)
                        )
                    ]
                }

            if user_message and self._is_beyond_forecast_horizon_query(user_message):
                return {
                    "messages": [
                        AIMessage(
                            content=self._build_forecast_horizon_limit_message(language)
                        )
                    ]
                }

            last_message = messages[-1] if messages else None
            if isinstance(last_message, ToolMessage):
                response = self._safe_llm_invoke(
                    self.llm_with_tools,
                    self._ensure_subgraph_messages(messages, language),
                )
                return {"messages": [response]}

            if user_message:
                deterministic_call = self._build_deterministic_subgraph_tool_call(user_message)
                if deterministic_call is not None:
                    return {"messages": [deterministic_call]}

            response = self._safe_llm_invoke(
                self.llm_with_tools,
                self._ensure_subgraph_messages(messages, language),
            )
            return {"messages": [response]}

        def should_continue(state: AgentState) -> str:
            """Determines next step."""
            last_message = state["messages"][-1]
            if hasattr(last_message, "tool_calls") and last_message.tool_calls:
                return "tools"
            return "end"

        # Build graph
        workflow = StateGraph(AgentState)
        workflow.add_node("agent", agent_node)
        workflow.add_node("tools", ToolNode(self.tools))
        workflow.set_entry_point("agent")
        workflow.add_conditional_edges(
            "agent", should_continue, {"tools": "tools", "end": END}
        )
        workflow.add_edge("tools", "agent")

        return workflow.compile()


# ==========================================================================
# Test Block
# ==========================================================================
if __name__ == "__main__":
    print("\033[1m" + "=" * 60 + "\033[0m")
    print("\033[1m🧪 Weather Agent Test\033[0m")
    print("\033[1m" + "=" * 60 + "\033[0m")

    try:
        agent = WeatherAgent()
        print(f"\n\033[1m✅ Weather Agent initialized:\033[0m {agent.get_model_info()}")
        print(f"   Tools: {[t.name for t in agent.tools]}")

        print("\n\033[1m📝 Testing query:\033[0m 'What is the weather in Lisbon?'")
        response = agent.invoke("What is the weather in Lisbon?")
        print("\n\033[1m🤖 Response:\033[0m")
        print(response)

        print("\n\033[1;32m✅ Weather agent working!\033[0m")

    except Exception as e:
        print(f"\n\033[1;31m❌ Error:\033[0m {e}")
        import traceback

        traceback.print_exc()
