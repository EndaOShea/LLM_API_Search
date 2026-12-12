from __future__ import annotations

import re

from llm_api_search.providers.base import (
    Provider, ModelInfo, TextModelInfo, ImageModelInfo, AudioTTSModelInfo,
    AudioTranscriptionModelInfo, EmbeddingModelInfo, MusicModelInfo, VideoModelInfo, ModelType,
    ProviderInfo, RateLimit, SUPPORTED_LANGUAGES, ThinkingConfig, ThinkingMode,
    SamplingConstraint, SamplingStatus, SamplingWhen,
)
from llm_api_search.providers.anthropic import AnthropicProvider
from llm_api_search.providers.google import GeminiProvider
from llm_api_search.providers.openai import OpenAIProvider
from llm_api_search.providers.inception import InceptionProvider
from llm_api_search.providers.deepseek import DeepSeekProvider
from llm_api_search.providers.zai import ZaiProvider
from llm_api_search.providers.minimax import MiniMaxProvider
from llm_api_search.providers.kimi import KimiProvider
from llm_api_search.providers.qwen import QwenProvider
from llm_api_search.providers.mistral import MistralProvider

PROVIDERS: dict[str, type[Provider]] = {
    "anthropic": AnthropicProvider,
    "google": GeminiProvider,
    "openai": OpenAIProvider,
    "inception": InceptionProvider,
    "deepseek": DeepSeekProvider,
    "zai": ZaiProvider,
    "minimax": MiniMaxProvider,
    "kimi": KimiProvider,
    "qwen": QwenProvider,
    "mistral": MistralProvider,
}

# ---------------------------------------------------------------------------
# Model filtering — hide dated snapshots and legacy models from default output
# ---------------------------------------------------------------------------

# Matches date suffixes: -YYYY-MM-DD, -YYYYMMDD, -MM-YYYY
_DATE_SUFFIX_RE = re.compile(r"-(?:\d{4}-\d{2}-\d{2}|\d{8}|\d{2}-\d{4})$")

# Explicitly superseded / legacy models per provider.
# Dated snapshots are handled automatically by pattern matching (see filter_models).
LEGACY_MODELS: dict[str, set[str]] = {
    "openai": {
        # GPT-4 base (superseded by GPT-4o, then GPT-5.x)
        "gpt-4", "gpt-4-0125-preview", "gpt-4-0613", "gpt-4-1106-preview",
        "gpt-4-turbo", "gpt-4-turbo-preview",
        # GPT-4.1 family (superseded by GPT-5.x)
        "gpt-4.1", "gpt-4.1-mini", "gpt-4.1-nano",
        # Superseded reasoning model
        "o3-mini",
        # Legacy embedding
        "text-embedding-ada-002",
        # TTS dated snapshots (non-standard date format)
        "tts-1-1106", "tts-1-hd-1106",
        # GPT Image 1.x and 2 (superseded by gpt-image-2.5-flare/-sunburst).
        # As of 2026-09-15 the pricing page's standard table lists only 2.5;
        # gpt-image-2 is batch-only and the 1.x models appear only in the image
        # guide's legacy per-image pricing table.
        "gpt-image-1", "gpt-image-1-mini", "gpt-image-1.5",
        "gpt-image-2", "gpt-image-2-2026-04-21",
        # Shut down per developers.openai.com/api/docs/models/all (checked
        # 2026-12-12): they no longer accept requests. GPT-5 base/mini/nano/
        # pro and o3/o3-pro reached shutdown on 2026-12-11, replaced by
        # gpt-6.2-sol, gpt-6.1-terra and gpt-6-luna.
        "gpt-5", "gpt-5-mini", "gpt-5-nano", "gpt-5-pro",
        "gpt-5-chat-latest", "gpt-5.1-chat-latest", "gpt-5.2-chat-latest",
        "gpt-5.3-chat-latest",
        "gpt-5-codex", "gpt-5.1-codex", "gpt-5.1-codex-max", "gpt-5.1-codex-mini",
        "gpt-5.2-codex",
        "o3", "o3-pro", "o4-mini",
        "gpt-4o-search-preview", "gpt-4o-mini-search-preview",
        "gpt-4o-audio-preview", "gpt-4o-mini-audio-preview",
        "gpt-4o-realtime-preview", "gpt-4o-mini-realtime-preview",
        # No longer documented at all (its model page 404s and the full model
        # list omits it), so its pricing and limits can't be verified.
        "gpt-5-search-api",
        # Deprecated text models whose recommended replacement is in the
        # catalog (deprecations page, checked 2026-12-12): GPT-4o and GPT-4o
        # mini -> gpt-6-luna (shutdown 2027-01-14); gpt-5.4-nano -> gpt-6-luna
        # and gpt-5.1 / gpt-5.3-codex -> gpt-6.2-sol (shutdown 2027-04-01).
        # The deprecated audio models (tts-1, tts-1-hd, gpt-4o-mini-tts,
        # whisper-1, gpt-4o-*transcribe*) stay visible until their
        # replacements (gpt-realtime-2.1-mini, gpt-transcribe,
        # gpt-live-transcribe) are curated.
        "gpt-4o", "gpt-4o-mini", "gpt-5.1", "gpt-5.3-codex", "gpt-5.4-nano",
    },
    "anthropic": {
        # Claude 3.x (superseded by 4.x)
        "claude-3-haiku-20240307",
        "claude-3-5-haiku-20241022",
        # Claude 4.0 (superseded by 4.5, then 4.6)
        "claude-opus-4-20250514",
        "claude-sonnet-4-20250514",
        # Claude 4.1 (superseded by 4.5, then 4.6)
        "claude-opus-4-1-20250805",
        # Claude 4.5 (superseded by 4.6)
        "claude-sonnet-4-5-20250929",
        "claude-opus-4-5-20251101",
        "claude-opus-4-5-20251124",
    },
    "google": {
        # Versioned snapshots (non-date suffix format)
        "gemini-2.0-flash-001",
        "gemini-2.0-flash-lite-001",
        # Gemini 2.0 family: marked "(Shut down)" under "Previous models"
        # on ai.google.dev/gemini-api/docs/models.
        "gemini-2.0-flash",
        "gemini-2.0-flash-lite",
        # Specialized/niche
        "aqa",
        # Replaced by GA gemini-3.1-flash-lite; shuts down 2026-05-25
        "gemini-3.1-flash-lite-preview",
        # Google is refusing this model to new accounts as of 2026-09-03
        # (firsthand report, not yet reflected in ai.google.dev docs).
        # Superseded by gemini-3.1-flash-lite / gemini-3.5-flash-lite anyway.
        "gemini-2.5-flash-lite",
        # Everything below Gemini 3.1 is superseded and no longer used.
        # Gemini 2.5 generation
        "gemini-2.5-flash",
        "gemini-2.5-pro",
        "gemini-2.5-flash-image",
        "gemini-2.5-flash-lite-preview-09-2025",
        "gemini-2.5-flash-preview-tts",
        "gemini-2.5-pro-preview-tts",
        "gemini-2.5-computer-use-preview-10-2025",
        "gemini-2.5-flash-native-audio-latest",
        "gemini-2.5-flash-native-audio-preview-09-2025",
        "gemini-2.5-flash-native-audio-preview-12-2025",
        # Gemini 3.0 generation. "nano-banana-pro" is Google's marketing
        # alias for gemini-3-pro-image, so it retires with it.
        "gemini-3-pro-preview",
        "gemini-3-flash-preview",
        "gemini-3-pro-image",
        "gemini-3-pro-image-preview",
        "nano-banana-pro-preview",
        # Gemini Omni: the preview is marked shut down on the Gemini Omni
        # Flash model card, and 1.1 Flash is "previous generation" — its
        # requests route to gemini-omni-1.2-flash from 2026-12-03 and are
        # billed at 1.2 rates.
        "gemini-omni-flash-preview",
        "gemini-omni-1.1-flash",
        # Gemini 4 Argon is deprecated: from 2026-12-15 its requests route
        # to gemini-4-carbon and are billed at Carbon rates.
        "gemini-4-argon",
        # Google's pricing page calls both "previous-generation" and
        # recommends gemini-transcribe-1 / gemini-transcribe-live-1.
        "gemini-3.5-transcribe",
        "gemini-3.5-transcribe-live",
    },
    "inception": {
        "mercury", "mercury-coder",
    },
    "deepseek": {
        # Deprecated 2026-07-24; not shipped in static data, but listed
        # here so the filter is consistent if they ever resurface from
        # a live discovery call.
        "deepseek-chat", "deepseek-reasoner",
        # Retired 2026-09-10; the names still route to deepseek-flash
        # (DeepSeek-V4.1-Flash) at Flash pricing.
        "deepseek-v4-flash", "deepseek-v4-flash-vision-exp",
    },
    "zai": {
        # Superseded GLM generations (kept out of default listings; the
        # curated set carries glm-5.x + glm-4.6/4.5-air/4.5-flash).
        "glm-4.7", "glm-4.5", "glm-4.5v", "glm-4.6v",
    },
    "kimi": {
        # K2 series: listed under "Deprecated models" on
        # platform.kimi.ai/docs/models — closed to newly registered users
        # since 2026-10-31, retirement expected late December 2026.
        "kimi-k2.6", "kimi-k2.7-code", "kimi-k2.7-code-highspeed",
    },
    "qwen": {
        # Previous generation, still sold but superseded by 3.7.
        "qwen3-max", "qwen-plus", "qwen-flash",
    },
}


def filter_models(models: list[ModelInfo], provider: str) -> list[ModelInfo]:
    """Filter out dated snapshots and legacy models.

    Dated snapshots (e.g. ``gpt-4o-2024-05-13``) are removed when the
    non-dated alias (``gpt-4o``) also exists in the model list.  Models
    in ``LEGACY_MODELS`` are always removed.
    """
    all_ids = {m.model_id for m in models}
    legacy = LEGACY_MODELS.get(provider, set())
    result = []
    for m in models:
        if m.model_id in legacy:
            continue
        date_match = _DATE_SUFFIX_RE.search(m.model_id)
        if date_match:
            base_id = m.model_id[: date_match.start()]
            if base_id in all_ids:
                continue
        result.append(m)
    return result


# ---------------------------------------------------------------------------
# Rate limit lookup
# ---------------------------------------------------------------------------

def _resolve_entry(
    entry: dict[str, RateLimit],
    tier: str | None,
) -> RateLimit | dict[str, RateLimit] | None:
    """Return either a single ``RateLimit`` or the full tier dict.

    *entry* is a dict mapping tier names to ``RateLimit`` objects.
    Tier names are provider-specific (e.g. Anthropic uses ``"start"``/
    ``"build"``/``"scale"``, Inception uses ``"free"``/``"paid"``).

    When *tier* is given, the matching ``RateLimit`` is returned, or
    ``None`` if the model has no entry for that tier.
    When *tier* is ``None``, the full tier dict is returned.
    """
    if tier is not None:
        return entry.get(tier)
    return entry


def get_rate_limits(
    provider: str,
    model_id: str | None = None,
    tier: str | None = None,
) -> dict[str, RateLimit | dict[str, RateLimit]]:
    """Look up rate limits for a provider, optionally narrowed to a model.

    Args:
        provider: Provider key (e.g. ``"openai"``).
        model_id: Optional model ID.  If the exact ID isn't found, falls back
                  to the base alias by stripping date suffixes.
        tier: Optional tier name.  Tier names are provider-specific
              (e.g. ``"start"`` for Anthropic, ``"free"`` for OpenAI).
              When given, each value in the returned dict is a single
              ``RateLimit``.  When ``None``, the full tier dict is returned
              per model.

    Returns:
        A dict mapping model ID → ``RateLimit`` (when *tier* is given)
        or model ID → ``{tier_name: RateLimit, …}`` (when *tier* is
        ``None``).  If *model_id* is given, the dict contains at most
        one entry.

    Raises:
        KeyError: If *provider* is unknown.
    """
    from llm_api_search.providers.rate_limits import PROVIDER_RATE_LIMITS

    provider_lower = provider.lower()
    if provider_lower not in PROVIDER_RATE_LIMITS:
        raise KeyError(
            f"Unknown provider {provider!r}. "
            f"Available: {', '.join(PROVIDER_RATE_LIMITS)}"
        )

    limits = PROVIDER_RATE_LIMITS[provider_lower]

    if model_id is None:
        result = {}
        for mid, entry in limits.items():
            resolved = _resolve_entry(entry, tier)
            if resolved is not None:
                result[mid] = resolved
        return result

    # Exact match first.
    if model_id in limits:
        resolved = _resolve_entry(limits[model_id], tier)
        return {model_id: resolved} if resolved is not None else {}

    # Fall back to base alias by stripping date suffix.
    date_match = _DATE_SUFFIX_RE.search(model_id)
    if date_match:
        base_id = model_id[: date_match.start()]
        if base_id in limits:
            resolved = _resolve_entry(limits[base_id], tier)
            return {model_id: resolved} if resolved is not None else {}

    return {}


# ---------------------------------------------------------------------------
# Thinking config lookup
# ---------------------------------------------------------------------------

def get_thinking_config(
    provider: str,
    model_id: str | None = None,
) -> dict[str, "ThinkingConfig"]:
    """Look up thinking configuration for a provider, optionally for one model.

    A per-model miss returns the default ``ThinkingConfig()`` (supported=False,
    mode=NONE) — meaning "not thinking-capable" — rather than an empty dict, so
    callers always get a definitive answer.

    Args:
        provider: Provider key (e.g. ``"openai"``).
        model_id: Optional model ID. Exact match first, then base alias after
                  stripping a date suffix. On miss, returns the default config.

    Returns:
        When *model_id* is given: ``{model_id: ThinkingConfig}`` (always one entry).
        When omitted: the full stored per-model dict for the provider
        (capable models only).

    Raises:
        KeyError: If *provider* is unknown.
    """
    from llm_api_search.providers.thinking import PROVIDER_THINKING_CONFIGS

    provider_lower = provider.lower()
    if provider_lower not in PROVIDER_THINKING_CONFIGS:
        raise KeyError(
            f"Unknown provider {provider!r}. "
            f"Available: {', '.join(PROVIDER_THINKING_CONFIGS)}"
        )

    configs = PROVIDER_THINKING_CONFIGS[provider_lower]

    if model_id is None:
        return dict(configs)

    if model_id in configs:
        return {model_id: configs[model_id]}

    date_match = _DATE_SUFFIX_RE.search(model_id)
    if date_match:
        base_id = model_id[: date_match.start()]
        if base_id in configs:
            return {model_id: configs[base_id]}

    # Miss → definitive "not thinking-capable".
    return {model_id: ThinkingConfig()}


def thinking_config_to_dict(tc: "ThinkingConfig") -> dict:
    """Serialize a ThinkingConfig to a plain dict, omitting None/empty fields.

    Shared by the ``llm_get_thinking_config`` MCP tool and the
    ``catalog.json`` export so the two surfaces cannot drift.

    For non-capable models (the default config) the False booleans
    ``supports_dynamic``/``can_disable`` are also dropped to keep the output
    lean. For *capable* models they are kept, because ``can_disable=False``
    ("thinking cannot be turned off", e.g. gemini-3-pro-preview, o3) is a
    meaningful fact that callers need.

    ``sampling_params_allowed`` values are serialized with the same rules:
    str-Enum members become plain strings, None/empty fields are dropped.
    """
    import dataclasses

    out: dict = {}
    for k, v in dataclasses.asdict(tc).items():
        if v is None or v == [] or v == "" or v == {}:
            continue
        if (
            isinstance(v, bool)
            and v is False
            and k in ("supports_dynamic", "can_disable")
            and not tc.supported
        ):
            continue
        if k == "sampling_params_allowed":
            v = {
                param: {
                    ck: (cv.value if hasattr(cv, "value") else cv)
                    for ck, cv in constraint.items()
                    if cv is not None and cv != ""
                }
                for param, constraint in v.items()
            }
        out[k] = v.value if hasattr(v, "value") else v
    return out


__all__ = [
    "Provider",
    "ModelInfo",
    "TextModelInfo",
    "ImageModelInfo",
    "AudioTTSModelInfo",
    "AudioTranscriptionModelInfo",
    "EmbeddingModelInfo",
    "MusicModelInfo",
    "VideoModelInfo",
    "ModelType",
    "ProviderInfo",
    "SUPPORTED_LANGUAGES",
    "AnthropicProvider",
    "GeminiProvider",
    "OpenAIProvider",
    "InceptionProvider",
    "DeepSeekProvider",
    "ZaiProvider",
    "MiniMaxProvider",
    "KimiProvider",
    "QwenProvider",
    "PROVIDERS",
    "LEGACY_MODELS",
    "filter_models",
    "RateLimit",
    "get_rate_limits",
    "ThinkingConfig",
    "ThinkingMode",
    "SamplingConstraint",
    "SamplingStatus",
    "SamplingWhen",
    "get_thinking_config",
    "thinking_config_to_dict",
]
