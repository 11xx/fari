"""Full per-take provenance records (``fari.provenance/1``) and audio metadata tags."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import hashlib
import json
from pathlib import Path
from typing import Any

from . import __version__ as FARI_VERSION
from . import catalog, library, prep, script

PROVENANCE_SCHEMA = "fari.provenance/1"
PROVENANCE_FILENAME = "provenance.json"

_PROVIDER_RIGHTS: dict[str, dict[str, Any]] = {
    "openai": {
        "license": "proprietary",
        "terms_url": "https://openai.com/policies/terms-of-use",
        "attribution_required": False,
        "note": (
            "Generated via OpenAI TTS API; subject to OpenAI terms of use and "
            "usage policies, including AI-disclosure obligations where applicable."
        ),
    },
    "gemini": {
        "license": "proprietary",
        "terms_url": "https://ai.google.dev/gemini-api/terms",
        "attribution_required": False,
        "note": (
            "Generated via Google Gemini API; subject to Google Gemini API terms "
            "of service and generative AI use policies."
        ),
    },
    "elevenlabs": {
        "license": "proprietary",
        "terms_url": "https://elevenlabs.io/terms-of-use",
        "attribution_required": False,
        "note": (
            "Generated via ElevenLabs API; subject to ElevenLabs terms of use, "
            "plan commercial-use rights, and prohibited-use policies."
        ),
    },
    "openrouter": {
        "license": "upstream-dependent",
        "terms_url": "https://openrouter.ai/terms",
        "attribution_required": False,
        "note": (
            "Generated via OpenRouter; subject to OpenRouter terms and the "
            "upstream model provider terms."
        ),
    },
    "fixture": {
        "license": "internal-test",
        "terms_url": "",
        "attribution_required": False,
        "note": "Synthetic fixture audio generated for automated testing.",
    },
}


def usage_rights_for_route(
    spec: catalog.RouteSpec | None,
    *,
    route: str = "",
    provider: str = "",
    model: str = "",
) -> dict[str, Any]:
    """Return provider usage-rights and attribution metadata for one route."""
    route_id = spec.route if spec is not None else route
    prov = (spec.provider if spec is not None else provider).strip().lower()
    model_id = (spec.model if spec is not None else model).strip().lower()
    model_url = spec.model_url if spec is not None else ""

    if prov == "fixture" or route_id.startswith("fixture:"):
        return dict(_PROVIDER_RIGHTS["fixture"])
    if route_id == "local:kokoro" or "kokoro" in model_id or (prov == "local" and "kokoro" in route_id):
        return {
            "license": "Apache-2.0",
            "terms_url": model_url or "https://huggingface.co/onnx-community/Kokoro-82M-v1.0-ONNX",
            "attribution_required": False,
            "note": (
                "Kokoro-82M weights are licensed under Apache-2.0; outputs are "
                "AI-generated speech."
            ),
        }
    if prov in _PROVIDER_RIGHTS:
        entry = dict(_PROVIDER_RIGHTS[prov])
        if prov == "openrouter" and model_url:
            entry["upstream_model_url"] = model_url
        elif model_url and not entry.get("terms_url"):
            entry["terms_url"] = model_url
        return entry
    return {
        "license": "unknown",
        "terms_url": model_url,
        "attribution_required": False,
        "note": (
            f"Generated via {prov or route_id or 'unknown provider'}; verify "
            "provider terms and AI-disclosure requirements."
        ),
    }


def _read_jsonl(path: Path | None) -> list[dict[str, Any]]:
    if path is None or not path.is_file():
        return []
    items: list[dict[str, Any]] = []
    try:
        with path.open(encoding="utf-8") as handle:
            for line in handle:
                stripped = line.strip()
                if not stripped:
                    continue
                obj = json.loads(stripped)
                if isinstance(obj, dict):
                    items.append(obj)
    except (OSError, json.JSONDecodeError, ValueError):
        return []
    return items


def _dedupe_routes(values: Sequence[str]) -> list[str]:
    out: list[str] = []
    seen: set[str] = set()
    for val in values:
        cleaned = str(val or "").strip()
        if cleaned and cleaned not in seen:
            seen.add(cleaned)
            out.append(cleaned)
    return out


def _source_summary(
    take: library.Take,
    timeline_entries: Sequence[Mapping[str, Any]],
    *,
    include_text: bool,
) -> dict[str, Any]:
    raw_text: str | None = None
    source_path = take.reading.source_path
    speech_path = take.speech_path
    if source_path.is_file():
        try:
            raw_text = source_path.read_text(encoding="utf-8")
        except OSError:
            raw_text = None
    elif speech_path is not None and speech_path.is_file():
        try:
            raw_text = speech_path.read_text(encoding="utf-8")
        except OSError:
            raw_text = None

    if raw_text is not None:
        source_sha256 = "sha256:" + hashlib.sha256(raw_text.encode("utf-8")).hexdigest()
        source_chars = len(raw_text)
    else:
        existing_digest = str(take.reading.source_digest or "")
        source_sha256 = existing_digest if existing_digest.startswith("sha256:") else ""
        source_chars = 0

    manifest_segs = take.manifest.get("segments")
    if timeline_entries:
        seg_count = len(timeline_entries)
    elif isinstance(manifest_segs, list):
        seg_count = len(manifest_segs)
    else:
        seg_count = 0

    audio_secs_raw = take.manifest.get("audio_seconds")
    if isinstance(audio_secs_raw, (int, float)) and not isinstance(audio_secs_raw, bool):
        audio_seconds = round(float(audio_secs_raw), 3)
    else:
        audio_seconds = 0.0

    changed_text: str | None = None
    if take.script_path is not None:
        try:
            changed_text = (take.script_path.parent / "changed.txt").read_text(encoding="utf-8")
        except OSError:
            changed_text = None

    summary: dict[str, Any] = {
        "source_kind": str(take.manifest.get("source", "")),
        "source_sha256": source_sha256,
        "source_chars": source_chars,
        "segment_count": seg_count,
        "audio_seconds": audio_seconds,
    }
    if changed_text is not None:
        summary["changed_sha256"] = "sha256:" + hashlib.sha256(changed_text.encode("utf-8")).hexdigest()
        summary["changed_chars"] = len(changed_text)
    if include_text and raw_text is not None:
        summary["text"] = raw_text
        if changed_text is not None:
            summary["changed_text"] = changed_text
    return summary


def _timing_summary(take: library.Take) -> dict[str, Any]:
    timing_entries = _read_jsonl(take.path / "timing.jsonl")
    sources: dict[str, int] = {}
    estimated_count = 0
    for entry in timing_entries:
        src = str(entry.get("source", "")).strip() or "unknown"
        sources[src] = sources.get(src, 0) + 1
        if entry.get("estimated") is True:
            estimated_count += 1
    return {
        "timing_sources": sources,
        "cue_count": len(timing_entries),
        "estimated_count": estimated_count,
    }


def _chars_cached(
    take: library.Take,
    timeline_entries: Sequence[Mapping[str, Any]],
) -> int:
    raw_segs = take.manifest.get("segments")
    if not isinstance(raw_segs, list):
        return 0
    cached_ids = {
        str(entry.get("id"))
        for entry in raw_segs
        if isinstance(entry, Mapping) and entry.get("cached") is True and entry.get("id")
    }
    if not cached_ids:
        return 0
    total = 0
    for entry in timeline_entries:
        seg_id = str(entry.get("segment_id", ""))
        if seg_id in cached_ids:
            text_val = entry.get("text")
            if isinstance(text_val, str):
                total += len(text_val)
    return total


def _resolve_cost_basis(
    spec: catalog.RouteSpec | None,
    *,
    prep_enabled: bool,
    prep_backend: str,
    synth_usd: float,
    prep_usd: float,
) -> str:
    if spec is not None and spec.is_metered:
        return "metered"
    if synth_usd > 0.0 or prep_usd > 0.0:
        return "metered"
    if prep_enabled and prep_backend in prep.BACKEND_SPECS:
        p_spec = prep.BACKEND_SPECS[prep_backend]
        if p_spec.cost_basis == "free":
            return "free"
        if p_spec.is_subscription_cli:
            return "subscription"
        if p_spec.cost_basis == "metered":
            return "metered"
    if spec is not None and spec.is_local:
        return "local"
    return "local"


def build_take_provenance(
    take: library.Take,
    *,
    route_catalog: dict[str, catalog.RouteSpec] | None = None,
    include_text: bool = False,
) -> dict[str, Any]:
    """Build a ``fari.provenance/1`` record for ``take`` without exposing private text."""
    loaded_catalog = catalog.load_catalog() if route_catalog is None else route_catalog
    manifest = take.manifest
    synth_meta = manifest.get("synthesizer") if isinstance(manifest.get("synthesizer"), Mapping) else {}
    settings = manifest.get("settings") if isinstance(manifest.get("settings"), Mapping) else {}
    prep_settings = settings.get("prep") if isinstance(settings.get("prep"), Mapping) else {}
    speech_settings = settings.get("speech") if isinstance(settings.get("speech"), Mapping) else {}
    routing_settings = settings.get("routing") if isinstance(settings.get("routing"), Mapping) else {}

    route_id = str(synth_meta.get("route") or speech_settings.get("route") or take.route or "")
    spec = loaded_catalog.get(route_id)

    raw_model = str(synth_meta.get("model") or (spec.model if spec is not None else ""))
    if "@" in raw_model:
        model_name, _, model_rev = raw_model.partition("@")
    else:
        model_name = raw_model
        model_rev = str(synth_meta.get("revision") or (spec.model_revision if spec is not None else ""))

    provider = str(synth_meta.get("provider") or (spec.provider if spec is not None else ""))
    engine_name = str(synth_meta.get("engine") or (spec.adapter if spec is not None else ""))
    voice = str(synth_meta.get("voice") or speech_settings.get("gen_voice") or "")
    sample_rate_raw = synth_meta.get("sample_rate")
    sample_rate = (
        int(sample_rate_raw)
        if isinstance(sample_rate_raw, int) and not isinstance(sample_rate_raw, bool)
        else (spec.sample_rate if spec is not None else 24000)
    )

    timeline_entries = _read_jsonl(take.timeline_path)
    raw_fallbacks = manifest.get("speech_fallbacks")
    fallbacks = [dict(fb) for fb in raw_fallbacks if isinstance(fb, Mapping)] if isinstance(raw_fallbacks, list) else []

    route_candidates: list[str] = [route_id]
    for entry in timeline_entries:
        if entry.get("route"):
            route_candidates.append(str(entry["route"]))
    for fb in fallbacks:
        if fb.get("from"):
            route_candidates.append(str(fb["from"]))
        if fb.get("to"):
            route_candidates.append(str(fb["to"]))
    routes_used = _dedupe_routes(route_candidates)

    prep_reports = manifest.get("preparation")
    prep_applied = ""
    prep_model = str(prep_settings.get("model") or "")
    if isinstance(prep_reports, list):
        for item in prep_reports:
            if isinstance(item, Mapping):
                if not prep_applied and item.get("applied_backend"):
                    prep_applied = str(item["applied_backend"])
                if not prep_model and item.get("model"):
                    prep_model = str(item["model"])
    prep_enabled = bool(prep_settings.get("enabled", False))
    prep_backend = prep_applied or (
        prep.resolve_backend(str(prep_settings.get("backend", "none"))) if prep_enabled else "none"
    )
    if not prep_backend:
        prep_backend = "none"

    raw_cast = manifest.get("cast")
    resolved_cast: dict[str, dict[str, str]] = {}
    if isinstance(raw_cast, Mapping):
        for speaker, info in raw_cast.items():
            if not isinstance(info, Mapping):
                continue
            item: dict[str, str] = {}
            for key in ("family", "voice", "accent"):
                val = info.get(key)
                if isinstance(val, str) and val.strip():
                    item[key] = val.strip()
            if item:
                resolved_cast[str(speaker)] = item

    usage_meta = manifest.get("usage") if isinstance(manifest.get("usage"), Mapping) else {}
    synth_usd = float(usage_meta.get("synth_usd", 0.0) or 0.0)
    prep_usd = float(usage_meta.get("prep_usd", 0.0) or 0.0)
    total_usd = float(usage_meta.get("total_usd", synth_usd + prep_usd) or 0.0)
    chars_rendered = int(usage_meta.get("chars", 0) or 0)
    chars_cached = _chars_cached(take, timeline_entries)

    if spec is not None:
        retention_claim = "zero" if spec.is_local else spec.privacy.retention_claim
        training_claim = "none" if spec.is_local else spec.privacy.training_claim
    else:
        retention_claim = "unknown"
        training_claim = "unknown"

    target_label = f"{provider}/{model_name}" if (provider and model_name) else (route_id or model_name or provider or "unknown")
    disclosure = f"AI-generated speech produced by fari {FARI_VERSION} using {target_label}"

    return {
        "schema": PROVENANCE_SCHEMA,
        "take_id": take.id,
        "reading_id": take.reading_id,
        "script_id": take.script_id,
        "created_at": take.created_at,
        "recorded_at": str(manifest.get("completed_at") or take.created_at),
        "fari_version": FARI_VERSION,
        "ai_generated": True,
        "disclosure": disclosure,
        **script.altered_fields(script.read_change_summary(take.script_path)),
        **({"language": str(manifest["language"])} if manifest.get("language") else {}),
        "synthesizer": {
            "route": route_id,
            "provider": provider,
            "engine": engine_name,
            "model": model_name,
            "revision": model_rev,
            "voice": voice,
            "sample_rate": sample_rate,
            "routes_used": routes_used,
            "fallbacks": fallbacks,
        },
        "preparation": {
            "enabled": prep_enabled,
            "backend": prep_backend,
            "model": prep_model,
            "entry": str(manifest.get("prep_entry") or prep_settings.get("entry") or ""),
            "expression": str(speech_settings.get("expression") or "directed"),
            "fallback_used": bool(manifest.get("prep_fallback_used", False)),
        },
        "cast": resolved_cast,
        "source": _source_summary(take, timeline_entries, include_text=include_text),
        "privacy": {
            "zdr": bool(routing_settings.get("zdr", False)),
            "training_policy": str(routing_settings.get("training", "forbid")),
            "retention_claim": retention_claim,
            "training_claim": training_claim,
        },
        "usage": {
            "synth_usd": round(synth_usd, 6),
            "prep_usd": round(prep_usd, 6),
            "total_usd": round(total_usd, 6),
            "cost_basis": _resolve_cost_basis(
                spec,
                prep_enabled=prep_enabled,
                prep_backend=prep_backend,
                synth_usd=synth_usd,
                prep_usd=prep_usd,
            ),
            "chars_rendered": chars_rendered,
            "chars_cached": chars_cached,
        },
        "usage_rights": usage_rights_for_route(
            spec,
            route=route_id,
            provider=provider,
            model=model_name,
        ),
        "timing": _timing_summary(take),
    }


def provenance_digest(doc: Mapping[str, Any]) -> str:
    """Return the canonical SHA-256 digest of a ``fari.provenance/1`` document."""
    encoded = json.dumps(doc, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return "sha256:" + hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def write_take_provenance(
    take: library.Take,
    *,
    route_catalog: dict[str, catalog.RouteSpec] | None = None,
    include_text: bool = False,
) -> tuple[Path, dict[str, Any]]:
    """Build and atomically write ``provenance.json`` into ``take.path``."""
    doc = build_take_provenance(
        take,
        route_catalog=route_catalog,
        include_text=include_text,
    )
    out_path = take.path / PROVENANCE_FILENAME
    library.write_json_atomic(out_path, doc)
    take.artifact("provenance", PROVENANCE_FILENAME)
    return out_path, doc


def export_metadata_tags(doc: Mapping[str, Any]) -> dict[str, str]:
    """Build flat container metadata tags suitable for ``ffmpeg -metadata key=value``."""
    synth = doc.get("synthesizer") if isinstance(doc.get("synthesizer"), Mapping) else {}
    rights = doc.get("usage_rights") if isinstance(doc.get("usage_rights"), Mapping) else {}
    fari_ver = str(doc.get("fari_version") or FARI_VERSION)
    return {
        "comment": str(doc.get("disclosure") or ""),
        "copyright": str(rights.get("note") or ""),
        "encoder": f"fari {fari_ver}",
        "ai_generated": "true" if doc.get("ai_generated", True) else "false",
        "fari_take_id": str(doc.get("take_id") or ""),
        "fari_provider": str(synth.get("provider") or ""),
        "fari_model": str(synth.get("model") or ""),
        "fari_voice": str(synth.get("voice") or ""),
        "fari_usage_rights": str(rights.get("note") or ""),
        "fari_provenance_sha256": provenance_digest(doc),
    }
