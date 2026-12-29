"""Declarative synthesis route catalog, standard-rate ranking, and staleness checks."""

from __future__ import annotations

import os
import tomllib
from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import date
from importlib import resources
from pathlib import Path
from typing import Any

from . import direction, voice_library

MAX_PRICE_AGE_DAYS = 90
MAX_PRIVACY_AGE_DAYS = 90


@dataclass(frozen=True)
class Promotion:
    price: float
    last_day: date
    observed_on: date
    input_price: float = 0.0

    def is_stale(self, today: date, max_age_days: int = MAX_PRICE_AGE_DAYS) -> bool:
        return (today - self.observed_on).days > max_age_days

    def is_active(self, today: date) -> bool:
        return today <= self.last_day and not self.is_stale(today)


@dataclass(frozen=True)
class PrivacyClaims:
    training_claim: str  # "none" | "allowed" | "unknown"
    retention_claim: str  # "zero" | "limited" | "retained" | "unknown"
    observed_on: date | None
    retention_days: int | None = None
    sources: tuple[str, ...] = ()
    requires_paid_tier: bool = False

    def is_stale(self, today: date, max_age_days: int = MAX_PRIVACY_AGE_DAYS) -> bool:
        if self.observed_on is None:
            return True
        return (today - self.observed_on).days > max_age_days

    def effective(self, today: date, max_age_days: int = MAX_PRIVACY_AGE_DAYS) -> PrivacyClaims:
        if self.is_stale(today, max_age_days):
            return PrivacyClaims(
                training_claim="unknown",
                retention_claim="unknown",
                observed_on=self.observed_on,
                retention_days=self.retention_days,
                sources=self.sources,
                requires_paid_tier=self.requires_paid_tier,
            )
        return self

    def as_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "training": self.training_claim,
            "retention": self.retention_claim,
        }
        if self.retention_days is not None:
            payload["retention_days"] = self.retention_days
        if self.observed_on is not None:
            payload["observed_on"] = self.observed_on.isoformat()
        if self.sources:
            payload["sources"] = list(self.sources)
        return payload


@dataclass(frozen=True)
class RouteSpec:
    route: str
    adapter: str
    provider: str
    model: str
    model_revision: str = ""
    base_url: str = ""
    auth_host: str = ""
    env_vars: tuple[str, ...] = ()
    transport: str = "none"
    output: str = "pcm"
    sample_rate: int = 24000
    max_chars: int = 4000
    chunk_chars: int = 1200
    first_chunk_chars: int = 300
    max_turns_per_request: int = 0  # speaker turns; 0 means no limit
    chars_per_second: float = 15.0
    price_unit: str = "none"  # "none" | "per_char" | "per_token" | "per_audio_second"
    standard_price: float = 0.0
    standard_input_price: float = 0.0
    batch_price: float | None = None
    batch_input_price: float | None = None
    text_tokens_per_char: float = 0.28
    audio_tokens_per_second: float = 32.0
    price_observed_on: date | None = None
    promotion: Promotion | None = None
    privacy: PrivacyClaims = field(
        default_factory=lambda: PrivacyClaims("unknown", "unknown", None)
    )
    free_tier_privacy: PrivacyClaims | None = None
    capabilities: tuple[str, ...] = ()
    voices_url: str = ""
    model_url: str = ""
    sample_audio_url: str = ""
    tags: tuple[str, ...] = ()
    default_voice: str = ""
    voices: tuple[str, ...] = ()
    voice_ids: tuple[tuple[str, str], ...] = ()
    voices_observed_on: date | None = None
    # Accent id to support level where listening settled it; others are inferred.
    accents: tuple[tuple[str, str], ...] = ()
    # Name of a bundled voice library the route accepts beyond ``voices``.
    voice_library: str = ""
    # Primary tags of every language the model speaks, empty where its voices or nothing say it.
    languages: tuple[str, ...] = ()

    def voice_id_map(self) -> dict[str, str]:
        """Return ``{voice_name: provider_voice_id}`` for routes that separate names and ids."""
        return dict(self.voice_ids)

    def resolve_voice_id(self, voice: str) -> str:
        """Map a catalog voice name (case-insensitively) to its provider id, or pass raw ids through."""
        cleaned = voice.strip()
        if not cleaned or not self.voice_ids:
            return cleaned
        mapping = self.voice_id_map()
        if cleaned in mapping:
            return mapping[cleaned]
        lowered = cleaned.lower()
        for name, vid in self.voice_ids:
            if name.lower() == lowered:
                return vid
        return cleaned

    @property
    def is_metered(self) -> bool:
        return self.price_unit != "none"

    @property
    def is_local(self) -> bool:
        return self.adapter in {"local_kokoro", "fixture"} and not self.base_url

    def is_price_stale(self, today: date, max_age_days: int = MAX_PRICE_AGE_DAYS) -> bool:
        if not self.is_metered:
            return False
        if self.price_observed_on is None:
            return True
        return (today - self.price_observed_on).days > max_age_days

    def promo_expired(self, today: date) -> bool:
        return self.promotion is not None and not self.promotion.is_active(today)

    def effective_rates(self, today: date, *, batch: bool = False) -> tuple[float, float, bool]:
        """Return ``(input_rate, output_or_unit_rate, using_promo)``."""
        if batch and self.batch_price is not None:
            return (
                self.batch_input_price if self.batch_input_price is not None else self.standard_input_price,
                self.batch_price,
                False,
            )
        if self.promotion is not None and self.promotion.is_active(today):
            return (self.promotion.input_price, self.promotion.price, True)
        return (self.standard_input_price, self.standard_price, False)

    def estimate_usd(
        self,
        chars: int,
        *,
        today: date | None = None,
        use_standard_only: bool = False,
        batch: bool = False,
    ) -> float:
        """Estimate USD cost for ``chars`` characters."""
        if not self.is_metered or chars <= 0:
            return 0.0
        now = date.today() if today is None else today
        if use_standard_only:
            in_rate, out_rate = self.standard_input_price, self.standard_price
        else:
            in_rate, out_rate, _ = self.effective_rates(now, batch=batch)
        if self.price_unit == "per_char":
            return chars * out_rate
        if self.price_unit == "per_audio_second":
            est_seconds = chars / max(self.chars_per_second, 1.0)
            return est_seconds * out_rate
        if self.price_unit == "per_token":
            in_tokens = chars * self.text_tokens_per_char
            est_seconds = chars / max(self.chars_per_second, 1.0)
            out_tokens = est_seconds * self.audio_tokens_per_second
            return in_tokens * in_rate + out_tokens * out_rate
        raise ValueError(f"unsupported price_unit: {self.price_unit}")

    def actual_usd(
        self,
        *,
        chars: int = 0,
        audio_seconds: float = 0.0,
        input_tokens: int = 0,
        output_tokens: int = 0,
        today: date | None = None,
        batch: bool = False,
    ) -> float:
        if not self.is_metered:
            return 0.0
        now = date.today() if today is None else today
        in_rate, out_rate, _ = self.effective_rates(now, batch=batch)
        if self.price_unit == "per_char":
            return max(0, chars) * out_rate
        if self.price_unit == "per_audio_second":
            return max(0.0, audio_seconds) * out_rate
        if self.price_unit == "per_token":
            if input_tokens > 0 or output_tokens > 0:
                return input_tokens * in_rate + output_tokens * out_rate
            return self.estimate_usd(chars, today=now, batch=batch)
        return 0.0

    def privacy_for_tier(self, declared_tier: str, today: date | None = None) -> PrivacyClaims:
        now = date.today() if today is None else today
        if self.is_local:
            return self.privacy.effective(now)
        if self.privacy.requires_paid_tier:
            if declared_tier == "free" and self.free_tier_privacy is not None:
                return self.free_tier_privacy.effective(now)
            if (
                declared_tier not in {"paid", "zdr_enterprise"}
                and not (self.provider in {"openai", "groq"} and declared_tier == "unknown")
            ):
                return PrivacyClaims(
                    training_claim="unknown",
                    retention_claim="unknown",
                    observed_on=self.privacy.observed_on,
                    sources=self.privacy.sources,
                    requires_paid_tier=True,
                )
        return self.privacy.effective(now)


def _parse_date(raw: object) -> date | None:
    if not raw:
        return None
    if isinstance(raw, date):
        return raw
    return date.fromisoformat(str(raw))


def _parse_privacy(raw: dict[str, Any] | None) -> PrivacyClaims:
    if not raw:
        return PrivacyClaims("unknown", "unknown", None)
    return PrivacyClaims(
        training_claim=str(raw.get("training_claim", "unknown")),
        retention_claim=str(raw.get("retention_claim", "unknown")),
        observed_on=_parse_date(raw.get("observed_on")),
        retention_days=int(raw["retention_days"]) if raw.get("retention_days") is not None else None,
        sources=tuple(str(s) for s in raw.get("sources", ())),
        requires_paid_tier=bool(raw.get("requires_paid_tier", False)),
    )


def _parse_accents(route_id: str, raw: object) -> tuple[tuple[str, str], ...]:
    if not isinstance(raw, Mapping):
        return ()
    for accent, support in raw.items():
        if support not in direction.SUPPORT_LEVELS:
            allowed = ", ".join(direction.SUPPORT_LEVELS)
            raise ValueError(
                f"{route_id}: accent {accent!r} support must be one of {allowed}, not {support!r}"
            )
    return tuple((str(k), str(v)) for k, v in raw.items())


def _parse_route(route_id: str, raw: dict[str, Any]) -> RouteSpec:
    promo_raw = raw.get("promotion")
    promotion = None
    if isinstance(promo_raw, dict):
        last_day = _parse_date(promo_raw.get("last_day"))
        obs = _parse_date(promo_raw.get("observed_on"))
        if last_day is not None and obs is not None:
            promotion = Promotion(
                price=float(promo_raw["price"]),
                input_price=float(promo_raw.get("input_price", 0.0)),
                last_day=last_day,
                observed_on=obs,
            )
    free_priv_raw = raw.get("free_tier_privacy")
    raw_voice_ids = raw.get("voice_ids")
    voice_ids: tuple[tuple[str, str], ...] = ()
    if isinstance(raw_voice_ids, Mapping):
        voice_ids = tuple((str(k), str(v)) for k, v in raw_voice_ids.items() if str(k).strip() and str(v).strip())
    return RouteSpec(
        route=route_id,
        adapter=str(raw["adapter"]),
        provider=str(raw["provider"]),
        model=str(raw["model"]),
        model_revision=str(raw.get("model_revision", "")),
        base_url=str(raw.get("base_url", "")),
        auth_host=str(raw.get("auth_host", "")),
        env_vars=tuple(str(v) for v in raw.get("env_vars", ())),
        transport=str(raw.get("transport", "none")),
        output=str(raw.get("output", "pcm")),
        sample_rate=int(raw.get("sample_rate", 24000)),
        max_chars=int(raw.get("max_chars", 4000)),
        chunk_chars=int(raw.get("chunk_chars", 1200)),
        first_chunk_chars=int(raw.get("first_chunk_chars", 300)),
        max_turns_per_request=int(raw.get("max_turns_per_request", 0)),
        chars_per_second=float(raw.get("chars_per_second", 15.0)),
        price_unit=str(raw.get("price_unit", "none")),
        standard_price=float(raw.get("standard_price", 0.0)),
        standard_input_price=float(raw.get("standard_input_price", 0.0)),
        batch_price=float(raw["batch_price"]) if raw.get("batch_price") is not None else None,
        batch_input_price=float(raw["batch_input_price"]) if raw.get("batch_input_price") is not None else None,
        text_tokens_per_char=float(raw.get("text_tokens_per_char", 0.28)),
        audio_tokens_per_second=float(raw.get("audio_tokens_per_second", 32.0)),
        price_observed_on=_parse_date(raw.get("price_observed_on")),
        promotion=promotion,
        privacy=_parse_privacy(raw.get("privacy")),
        free_tier_privacy=_parse_privacy(free_priv_raw) if isinstance(free_priv_raw, dict) else None,
        capabilities=tuple(str(c) for c in raw.get("capabilities", ())),
        voices_url=str(raw.get("voices_url", "")),
        model_url=str(raw.get("model_url", "")),
        sample_audio_url=str(raw.get("sample_audio_url", "")),
        tags=tuple(str(t) for t in raw.get("tags", ())),
        default_voice=str(raw.get("default_voice", "")),
        voices=tuple(str(v) for v in raw.get("voices", ())),
        voice_ids=voice_ids,
        voices_observed_on=_parse_date(raw.get("voices_observed_on")),
        accents=_parse_accents(route_id, raw.get("accents")),
        voice_library=str(raw.get("voice_library", "")),
        languages=tuple(str(tag) for tag in raw.get("languages", ())),
    )


def _canonical_voice_name(spec: RouteSpec, voice: str) -> str | None:
    if not spec.voices:
        return voice
    if spec.route == "local:kokoro" and "," in voice:
        parts = [part.strip() for part in voice.split(",") if part.strip()]
        return voice if (parts and all(part in spec.voices for part in parts)) else None
    if voice in spec.voices:
        return voice
    lowered = voice.lower()
    for name in spec.voices:
        if name.lower() == lowered:
            return name
    if spec.voice_ids:
        for name, vid in spec.voice_ids:
            if vid == voice:
                return name
    listed = voice_library.find(spec.voice_library, voice)
    return listed.id if listed is not None else None


def _voice_supported(spec: RouteSpec, voice: str) -> bool:
    return _canonical_voice_name(spec, voice) is not None


def route_family(spec_or_route: RouteSpec | str) -> str:
    """Map a catalog ``RouteSpec`` or route id to its canonical voice family key."""
    if isinstance(spec_or_route, RouteSpec):
        route_id = spec_or_route.route
        adapter = spec_or_route.adapter
        provider = spec_or_route.provider
        model = spec_or_route.model
    else:
        route_id = str(spec_or_route).strip()
        adapter = ""
        provider = route_id.split(":", 1)[0] if ":" in route_id else ""
        model = route_id.split(":", 1)[1] if ":" in route_id else route_id

    low_route = route_id.lower()
    low_model = model.lower()
    if adapter == "fixture" or provider == "fixture" or low_route.startswith("fixture:"):
        return "fixture"
    if adapter == "local_kokoro" or "kokoro" in low_route or "kokoro" in low_model:
        return "kokoro"
    if adapter == "gemini" or provider == "gemini" or "gemini" in low_route or "gemini" in low_model:
        return "gemini"
    if adapter == "elevenlabs" or provider == "elevenlabs" or "eleven" in low_route or "eleven" in low_model:
        return "elevenlabs"
    if provider == "openai":
        return "openai"
    if provider == "openrouter":
        if "qwen3" in low_route or "qwen3" in low_model:
            return "openrouter-qwen3"
        slug = low_route.split(":", 1)[1] if ":" in low_route else low_model
        slug = slug.split("/", 1)[-1].replace("_", "-")
        return f"openrouter-{slug}" if slug else "openrouter"
    return provider or "plain"


def saved_voice(spec: RouteSpec, speech_cfg: Mapping[str, Any]) -> tuple[str, str]:
    """Return ``(voice, "route" | "family")`` for a deliberate choice, or two empty strings.

    An exact route entry in ``speech.voices`` must name a voice the route has.
    A family entry is shared by routes whose rosters can differ, so a route
    without that voice inherits the next preference instead of failing.
    """
    voices = speech_cfg.get("voices")
    if not isinstance(voices, Mapping):
        return "", ""
    exact = str(voices.get(spec.route) or "").strip()
    if exact:
        canonical = _canonical_voice_name(spec, exact)
        if canonical is None:
            valid = ", ".join(spec.voices)
            raise ValueError(
                f"voice {exact!r} is not supported by route {spec.route!r}; "
                f"valid voices: {valid}"
            )
        return canonical, "route"
    shared = str(voices.get(route_family(spec)) or "").strip()
    canonical = _canonical_voice_name(spec, shared) if shared else None
    return (canonical, "family") if canonical else ("", "")


def asked_voice(spec: RouteSpec, speech_cfg: Mapping[str, Any]) -> str:
    """Return the voice named for this reading where ``spec`` has it, or empty.

    ``set_reading_voice`` leaves the same voice as the general one and as the
    entry of a route, which a sibling route honours too.
    """
    general = str(speech_cfg.get("gen_voice") or "").strip()
    family = route_family(spec)
    named = any(
        ":" in str(key) and route_family(str(key)) == family and str(voice or "").strip() == general
        for key, voice in dict(speech_cfg.get("voices") or {}).items()
    )
    return (_canonical_voice_name(spec, general) or "") if general and named else ""


def voice_preference(spec: RouteSpec, speech_cfg: Mapping[str, Any]) -> tuple[str, str]:
    """Resolve the default voice for ``spec`` and name the layer it came from.

    The order is exact route, voice family, ``speech.gen_voice`` where the
    route has that voice, then the catalog default. An empty entry counts as
    unset, so clearing one layer restores the next.
    """
    voice, origin = saved_voice(spec, speech_cfg)
    if voice:
        return voice, origin
    configured = str(speech_cfg.get("gen_voice") or "").strip()
    if configured:
        canonical = _canonical_voice_name(spec, configured)
        if canonical is not None:
            return canonical, "general"
    return spec.default_voice or (spec.voices[0] if spec.voices else configured), "catalog"


def resolve_route_voice(spec: RouteSpec, speech_cfg: Mapping[str, Any]) -> str:
    """Resolve and validate the default voice for ``spec``."""
    return voice_preference(spec, speech_cfg)[0]


def set_reading_voice(speech_cfg: dict[str, Any], route: str, voice: str) -> None:
    """Make ``voice`` the choice for one reading, over saved voices of its family.

    The reading keeps it on a sibling route too, so entries for the family and
    its other routes give way.
    """
    family = route_family(route)
    kept = {
        key: value
        for key, value in dict(speech_cfg.get("voices") or {}).items()
        if key != family and not (":" in str(key) and route_family(str(key)) == family)
    }
    speech_cfg["gen_voice"] = voice
    speech_cfg["voices"] = {**kept, route: voice}


def user_catalog_path() -> Path:
    root = Path(os.environ.get("XDG_CONFIG_HOME", Path.home() / ".config"))
    return root / "fari" / "catalog.toml"


def load_catalog(overlay_path: Path | None = None) -> dict[str, RouteSpec]:
    """Load the bundled catalog plus any optional user catalog overlay."""
    bundled_text = resources.files("fari.assets").joinpath("catalog.toml").read_text(encoding="utf-8")
    raw_routes: dict[str, dict[str, Any]] = dict(tomllib.loads(bundled_text).get("routes", {}))
    extra = user_catalog_path() if overlay_path is None else overlay_path
    if extra.exists():
        incoming = tomllib.loads(extra.read_text(encoding="utf-8")).get("routes", {})
        if isinstance(incoming, dict):
            for route_id, spec in incoming.items():
                if isinstance(spec, dict):
                    raw_routes[route_id] = spec
    return {route_id: _parse_route(route_id, spec) for route_id, spec in raw_routes.items()}


def get_route(route_id: str, catalog: dict[str, RouteSpec] | None = None) -> RouteSpec:
    routes = load_catalog() if catalog is None else catalog
    if route_id not in routes:
        raise ValueError(f"unknown synthesis route: {route_id}")
    return routes[route_id]


def rank_routes(
    routes: dict[str, RouteSpec] | None = None,
    *,
    include_fixtures: bool = False,
    tag: str | None = None,
    zdr_only: bool = False,
    today: date | None = None,
) -> list[RouteSpec]:
    """Rank routes strictly by standard rate (never promo rate or subjective tags)."""
    now = date.today() if today is None else today
    catalog = load_catalog() if routes is None else routes
    items: list[RouteSpec] = []
    for spec in catalog.values():
        if not include_fixtures and spec.provider == "fixture":
            continue
        if tag and tag not in spec.tags:
            continue
        if zdr_only:
            eff = spec.privacy.effective(now)
            if eff.training_claim != "none" or eff.retention_claim != "zero":
                continue
        items.append(spec)
    return sorted(
        items,
        key=lambda r: (
            0 if r.is_local else 1,
            round(r.estimate_usd(1000, today=now, use_standard_only=True), 10),
            r.route,
        ),
    )
