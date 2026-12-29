"""Unified privacy, cost ceiling, and audio plausibility guardrails.

Every off-machine request across synthesis, preparation, and OCR passes through
this policy layer. Built-in defaults stay local; configuration defaults forbid
training with ``zdr=False`` (OpenRouter still requests zero retention for
non-free models when training is forbidden), while ``PrivacyPolicy()`` keeps
``zdr=True`` for strict callers. Every off-machine run requires a bounded cost ceiling.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
import threading

from . import breaks
from .catalog import PrivacyClaims, RouteSpec

BUILTIN_PREVIEW_SENTENCES: tuple[str, ...] = (
    "The quick brown fox jumps over the lazy dog.",
    "The harbour was still at first light, and the ferry horn carried across the bay.",
    "Pack my box with five dozen liquor jugs while the clock strikes twelve.",
)

SUBSCRIPTION_CLI_BACKENDS = frozenset(
    {"claude", "codex", "gemini-cli", "luna", "pi", "antigravity", "agy", "opencode"}
)

DEFAULT_RETRY_HEADROOM = 1.5


class PolicyError(ValueError):
    """Raised when a route, prep backend, or key violates active privacy policy."""


class CostLimitError(ValueError):
    """Raised when estimated or actual spend exceeds the configured ceiling or balance."""

    def __init__(
        self,
        message: str = "",
        *,
        estimated_synth_usd: float | None = None,
        estimated_prep_usd: float | None = None,
        estimated_total_usd: float | None = None,
        required_ceiling_usd: float | None = None,
        max_cost_usd: float | None = None,
        retry_headroom: float | None = None,
        route: str | None = None,
    ) -> None:
        super().__init__(message)
        self.estimated_synth_usd = estimated_synth_usd
        self.estimated_prep_usd = estimated_prep_usd
        self.estimated_total_usd = estimated_total_usd
        self.required_ceiling_usd = required_ceiling_usd
        self.max_cost_usd = max_cost_usd
        self.retry_headroom = retry_headroom
        self.route = route


class PrepayExhaustedError(RuntimeError):
    """Raised on HTTP 402 or depleted prepay balance; never retried."""


class PlausibilityError(RuntimeError):
    """Raised when synthesized audio duration is implausible for the input text."""


@dataclass(frozen=True)
class PrivacyPolicy:
    zdr: bool = True
    allow_training: bool = False
    allow_batch_retention: bool = False
    allow_subscription_cli: bool = False
    public_preview: bool = False

    def policy_label(self) -> str:
        if self.public_preview:
            return "public-preview"
        if self.zdr:
            return "zdr"
        if self.allow_training:
            return "training-allowed"
        if self.allow_batch_retention:
            return "batch-retention"
        return "no-train"


def is_builtin_preview_text(text: str) -> bool:
    return text.strip() in BUILTIN_PREVIEW_SENTENCES


def check_privacy(
    *,
    stage: str,
    route_name: str,
    claims: PrivacyClaims,
    policy: PrivacyPolicy,
    is_local: bool = False,
    is_subscription_cli: bool = False,
    is_batch: bool = False,
    text_sample: str | None = None,
    today: date | None = None,
    tier_warning: str | None = None,
) -> str:
    """Validate privacy claims against ``policy`` and return the satisfied label."""
    if is_local:
        return "local"

    if policy.public_preview:
        if text_sample is None or not is_builtin_preview_text(text_sample):
            raise PolicyError(
                "--public-preview may only be used with a fixed built-in preview sentence; "
                "user-supplied text is always treated as private"
            )
        return "public-preview"

    now = date.today() if today is None else today
    if claims.is_stale(now):
        raise PolicyError(
            f"{stage} route {route_name!r} has stale privacy claims "
            f"(observed_on={claims.observed_on}); refresh catalog before sending text"
        )

    eff = claims.effective(now)
    if is_subscription_cli:
        if not policy.allow_subscription_cli:
            raise PolicyError(
                f"{stage} backend {route_name!r} is a subscription CLI whose training and retention "
                "terms cannot be verified; pass --allow-subscription-prep or switch to --prep none"
            )
        return "subscription-cli-opted-in"

    if tier_warning and (
        eff.training_claim == "unknown"
        or eff.requires_paid_tier
        or route_name.startswith(("openai:", "groq:", "prep:openai", "prep:groq"))
    ):
        raise PolicyError(f"{stage} route {route_name!r}: {tier_warning}")

    if eff.training_claim == "unknown":
        raise PolicyError(
            f"{stage} route {route_name!r} has unknown training policy; "
            "confirm key tier or choose a route with verified no-training claims"
        )

    if eff.training_claim != "none":
        if is_batch:
            raise PolicyError(
                f"batch {stage} route {route_name!r} does not guarantee no-training "
                f"(training_claim={eff.training_claim!r})"
            )
        if not policy.allow_training:
            raise PolicyError(
                f"{stage} route {route_name!r} permits provider training "
                f"(training_claim={eff.training_claim!r}); --no-zdr relaxes retention only — "
                "pass --allow-training explicitly to permit training"
            )

    if is_batch:
        if not policy.allow_batch_retention:
            raise PolicyError(
                f"batch {stage} route {route_name!r} stores inputs on the provider; "
                "pass --allow-batch-retention explicitly"
            )
        return "batch-retention"

    if policy.zdr:
        if eff.retention_claim != "zero":
            raise PolicyError(
                f"{stage} route {route_name!r} does not guarantee zero data retention "
                f"(retention_claim={eff.retention_claim!r}); pass --no-zdr to allow limited "
                "non-training retention or select a ZDR route"
            )
        return "zdr"

    if eff.retention_claim == "unknown":
        raise PolicyError(
            f"{stage} route {route_name!r} has unknown retention policy even with --no-zdr"
        )
    return "training-allowed" if eff.training_claim != "none" else "no-train"


class CostGuard:
    """Retry-inclusive pre-flight and between-chunk cost ceiling enforcer."""

    def __init__(
        self,
        *,
        route: RouteSpec,
        max_cost_usd: float,
        known_balance_usd: float | None = None,
        retry_headroom: float = DEFAULT_RETRY_HEADROOM,
        today: date | None = None,
        batch: bool = False,
        free_tier: bool = False,
    ) -> None:
        self.route = route
        self.max_cost_usd = max(0.0, float(max_cost_usd))
        self.known_balance_usd = known_balance_usd
        self.retry_headroom = max(1.0, float(retry_headroom))
        self.today = date.today() if today is None else today
        self.batch = batch
        self.free_tier = bool(free_tier)
        self._lock = threading.Lock()
        self.actual_synth_usd = 0.0
        self.reserved_synth_usd = 0.0
        self.actual_prep_usd = 0.0
        self.reserved_prep_usd = 0.0
        self.estimated_synth_usd = 0.0
        self.estimated_usd = 0.0

    @property
    def _synth_billed(self) -> bool:
        return self.route.is_metered and not self.free_tier

    @property
    def actual_usd(self) -> float:
        with self._lock:
            return self.actual_synth_usd + self.actual_prep_usd

    @actual_usd.setter
    def actual_usd(self, value: float) -> None:
        with self._lock:
            self.actual_synth_usd = max(0.0, float(value))
            self.actual_prep_usd = 0.0

    def check_preflight(self, total_chars: int, *, extra_usd: float = 0.0) -> float:
        extra = max(0.0, extra_usd)
        if not self._synth_billed and extra <= 0.0:
            self.estimated_synth_usd = 0.0
            self.estimated_usd = 0.0
            return 0.0
        if self._synth_billed and self.route.is_price_stale(self.today):
            raise CostLimitError(
                f"route {self.route.route!r} has stale pricing "
                f"(price_observed_on={self.route.price_observed_on}); refusing metered run"
            )
        synth_base = (
            self.route.estimate_usd(total_chars, today=self.today, batch=self.batch)
            if self._synth_billed
            else 0.0
        )
        base = synth_base + extra
        self.estimated_synth_usd = synth_base
        self.estimated_usd = base
        ceiling_need = base * self.retry_headroom
        if ceiling_need > self.max_cost_usd:
            if extra > 0.0 and synth_base > 0.0:
                msg = (
                    f"estimated cost ${base:.4f} "
                    f"(TTS ${synth_base:.4f}, prep ${extra:.4f}; "
                    f"with {self.retry_headroom:.1f}x retry headroom: ${ceiling_need:.4f}) "
                    f"exceeds ceiling ${self.max_cost_usd:.4f} for {self.route.route}"
                )
            else:
                msg = (
                    f"estimated cost ${base:.4f} (with {self.retry_headroom:.1f}x retry headroom: "
                    f"${ceiling_need:.4f}) exceeds ceiling ${self.max_cost_usd:.4f} for {self.route.route}"
                )
            raise CostLimitError(
                msg,
                estimated_synth_usd=round(synth_base, 6),
                estimated_prep_usd=round(extra, 6),
                estimated_total_usd=round(base, 6),
                required_ceiling_usd=round(ceiling_need, 6),
                max_cost_usd=round(self.max_cost_usd, 6),
                retry_headroom=round(self.retry_headroom, 6),
                route=self.route.route,
            )
        if self.known_balance_usd is not None and ceiling_need > self.known_balance_usd:
            raise PrepayExhaustedError(
                f"estimated cost ${ceiling_need:.4f} exceeds known prepay balance "
                f"${self.known_balance_usd:.4f} for {self.route.provider}"
            )
        return base

    def check_before_chunk(self, chunk_chars: int) -> None:
        if not self._synth_billed:
            return
        chunk_est = self.route.estimate_usd(chunk_chars, today=self.today, batch=self.batch)
        with self._lock:
            spent = (
                self.actual_synth_usd
                + self.reserved_synth_usd
                + self.actual_prep_usd
                + self.reserved_prep_usd
            )
            projected = spent + chunk_est
        if projected > self.max_cost_usd:
            raise CostLimitError(
                f"cumulative spend ${spent:.4f} + next chunk estimate ${chunk_est:.4f} "
                f"(${projected:.4f}) exceeds ceiling ${self.max_cost_usd:.4f}"
            )
        if self.known_balance_usd is not None and projected > self.known_balance_usd:
            raise PrepayExhaustedError(
                f"cumulative spend ${projected:.4f} exceeds known prepay balance "
                f"${self.known_balance_usd:.4f}"
            )

    def reserve_synth_chunk(self, chunk_chars: int) -> float:
        """Reserve estimated synth spend before issuing a metered chunk request."""
        if not self._synth_billed:
            return 0.0
        chunk_est = max(0.0, float(self.route.estimate_usd(chunk_chars, today=self.today, batch=self.batch)))
        with self._lock:
            spent = (
                self.actual_synth_usd
                + self.reserved_synth_usd
                + self.actual_prep_usd
                + self.reserved_prep_usd
            )
            projected = spent + chunk_est
            if projected > self.max_cost_usd:
                raise CostLimitError(
                    f"cumulative spend ${spent:.4f} + next chunk estimate ${chunk_est:.4f} "
                    f"(${projected:.4f}) exceeds ceiling ${self.max_cost_usd:.4f}"
                )
            if self.known_balance_usd is not None and projected > self.known_balance_usd:
                raise PrepayExhaustedError(
                    f"cumulative spend ${projected:.4f} exceeds known prepay balance "
                    f"${self.known_balance_usd:.4f}"
                )
            self.reserved_synth_usd += chunk_est
        return chunk_est

    def settle_synth_chunk(self, reserved_usd: float, actual_usd: float) -> None:
        """Release a synth reservation and record actual synth spend."""
        with self._lock:
            self.reserved_synth_usd = max(0.0, self.reserved_synth_usd - max(0.0, float(reserved_usd)))
            if self._synth_billed:
                self.actual_synth_usd += max(0.0, float(actual_usd))

    def release_synth_chunk(self, reserved_usd: float) -> None:
        """Release a synth reservation without recording spend."""
        with self._lock:
            self.reserved_synth_usd = max(0.0, self.reserved_synth_usd - max(0.0, float(reserved_usd)))

    def reserve_prep_chunk(self, chunk_est_usd: float) -> float:
        """Reserve estimated prep spend before sending a metered prep request."""
        est = max(0.0, float(chunk_est_usd))
        if est <= 0.0:
            return 0.0
        with self._lock:
            spent = (
                self.actual_synth_usd
                + self.reserved_synth_usd
                + self.actual_prep_usd
                + self.reserved_prep_usd
            )
            projected = spent + est
            if projected > self.max_cost_usd:
                raise CostLimitError(
                    f"cumulative spend ${spent:.4f} + prep chunk estimate ${est:.4f} "
                    f"(${projected:.4f}) exceeds ceiling ${self.max_cost_usd:.4f}"
                )
            if self.known_balance_usd is not None and projected > self.known_balance_usd:
                raise PrepayExhaustedError(
                    f"cumulative spend ${projected:.4f} exceeds known prepay balance "
                    f"${self.known_balance_usd:.4f}"
                )
            self.reserved_prep_usd += est
        return est

    def settle_prep_chunk(self, reserved_usd: float, actual_usd: float) -> None:
        """Release a prep reservation and record actual prep spend."""
        with self._lock:
            self.reserved_prep_usd = max(0.0, self.reserved_prep_usd - max(0.0, float(reserved_usd)))
            self.actual_prep_usd += max(0.0, float(actual_usd))

    def record_actual(self, usd: float) -> None:
        if not self._synth_billed:
            return
        with self._lock:
            self.actual_synth_usd += max(0.0, float(usd))


def check_audio_plausibility(text: str, audio_seconds: float, chars_per_second: float) -> None:
    """Reject empty or wildly mis-scaled cloud audio responses."""
    cleaned = text.strip()
    if not cleaned:
        return
    if audio_seconds <= 0.0:
        raise PlausibilityError("synthesizer returned empty audio for non-empty text")
    if len(cleaned) < 20:
        return
    expected = breaks.spoken_length(cleaned) / max(chars_per_second, 1.0)
    if audio_seconds < expected * 0.1:
        raise PlausibilityError(
            f"synthesized audio ({audio_seconds:.2f}s) is suspiciously short for "
            f"{len(cleaned)} chars (expected ~{expected:.2f}s)"
        )
    if audio_seconds > expected * 5.0 + 3.0:
        raise PlausibilityError(
            f"synthesized audio ({audio_seconds:.2f}s) is suspiciously long for "
            f"{len(cleaned)} chars (expected ~{expected:.2f}s)"
        )
