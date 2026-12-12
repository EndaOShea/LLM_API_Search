"""OpenAI thinking (reasoning) configurations.

Source: https://developers.openai.com/api/docs/guides/reasoning
Verified: 2026-06-04; GPT-6.1/6.2/6.3 entries 2026-12-12 (model pages,
reasoning guide, and the Responses API reference, whose reasoning.effort
default is "medium").

Only reasoning models are listed; chat-latest / gpt-4* / gpt-4o* / audio /
realtime models are non-reasoning and default to ThinkingMode.NONE on lookup.
"""

from llm_api_search.providers.base import ThinkingConfig, ThinkingMode

_GPT5_NOTE = (
    "Valid effort values are model-dependent; newer models also accept "
    "'none' and 'xhigh'. Reasoning tokens are billed as output tokens."
)


def _gpt5() -> ThinkingConfig:
    return ThinkingConfig(
        supported=True, mode=ThinkingMode.EFFORT_LEVELS,
        parameter="reasoning.effort",
        levels=["minimal", "low", "medium", "high"],
        default_level="medium", can_disable=True,
        notes=_GPT5_NOTE,
    )


def _oseries() -> ThinkingConfig:
    return ThinkingConfig(
        supported=True, mode=ThinkingMode.EFFORT_LEVELS,
        parameter="reasoning.effort",
        levels=["low", "medium", "high"],
        default_level="medium", can_disable=False,
        notes="Always-on reasoning model. Reasoning tokens billed as output tokens.",
    )


# gpt-5.x reasoning models (excludes *-chat-latest, which are non-reasoning).
_GPT5_IDS = [
    "gpt-5", "gpt-5-codex", "gpt-5-mini", "gpt-5-nano", "gpt-5-pro", "gpt-5-search-api",
    "gpt-5.1", "gpt-5.1-codex", "gpt-5.1-codex-max", "gpt-5.1-codex-mini",
    "gpt-5.2", "gpt-5.2-codex", "gpt-5.2-pro",
    "gpt-5.3-codex",
    "gpt-5.4", "gpt-5.4-mini", "gpt-5.4-nano", "gpt-5.4-pro",
    "gpt-5.5", "gpt-5.5-pro",
    "gpt-5.6-sol", "gpt-5.6-terra", "gpt-5.6-luna",
]
_OSERIES_IDS = ["o3", "o3-pro", "o4-mini"]


def _gpt6() -> ThinkingConfig:
    """GPT-6 widens the effort ladder past ``high`` to ``xhigh`` and ``max``.

    Kept separate from ``_gpt5`` rather than folded in: the GPT-5.x models
    reject the two new levels, so sharing one config would advertise knobs
    that 400 on most of the catalog.
    """
    return ThinkingConfig(
        supported=True, mode=ThinkingMode.EFFORT_LEVELS,
        parameter="reasoning.effort",
        levels=["low", "medium", "high", "xhigh", "max"],
        default_level="medium", can_disable=False,
        notes="Always-on reasoning model. Reasoning tokens billed as output "
              "tokens. The model page does not document a way to disable "
              "reasoning, so can_disable follows the rest of the family.",
    )


_GPT6_IDS = ["gpt-6-astra"]


def _gpt6_disableable() -> ThinkingConfig:
    """GPT-6 Sol and Luna: same ladder as Astra plus ``none``.

    Their model pages list ``none`` among the reasoning.effort values where
    Astra's does not, so they get their own config rather than widening
    ``_gpt6`` and advertising a disable switch Astra doesn't document.
    """
    return ThinkingConfig(
        supported=True, mode=ThinkingMode.EFFORT_LEVELS,
        parameter="reasoning.effort",
        levels=["low", "medium", "high", "xhigh", "max"],
        default_level="medium", can_disable=True,
        notes="reasoning.effort accepts none, low, medium (default), high, "
              "xhigh, max; 'none' disables reasoning. Reasoning tokens billed "
              "as output tokens.",
    )


_GPT6_DISABLEABLE_IDS = ["gpt-6-sol", "gpt-6-luna", "gpt-6.1-terra"]


def _gpt6_rejects_none(notes: str) -> ThinkingConfig:
    """GPT-6.1 Sol and the 6.2/6.3 models: low-max ladder, ``none`` rejected.

    Unlike GPT-6 Astra, whose page is merely silent on disabling, these
    models' docs say outright that ``none`` is refused, so each carries its
    own note saying exactly what its page documents.
    """
    return ThinkingConfig(
        supported=True, mode=ThinkingMode.EFFORT_LEVELS,
        parameter="reasoning.effort",
        levels=["low", "medium", "high", "xhigh", "max"],
        default_level="medium", can_disable=False,
        notes=notes,
    )


_GPT6_REJECTS_NONE_NOTES = {
    "gpt-6.3-astra": (
        "reasoning.effort accepts low, medium, high, xhigh, max; 'none' is not "
        "offered. Default medium (API reference). Omit reasoning.effort to use "
        "persistent reasoning, which lets Astra work toward a goal for up to "
        "24h. No pro reasoning mode. Reasoning tokens billed as output tokens."
    ),
    "gpt-6.2-astra": (
        "The API rejects reasoning.effort 'none'. The model page lists no other "
        "levels; the low-max ladder is the GPT-6 family's, and OpenAI's 6.3 "
        "migration guide says 6.2 Astra's effort setting carries over "
        "unchanged. Default medium (API reference). Reasoning tokens billed as "
        "output tokens."
    ),
    "gpt-6.2-sol": (
        "The API rejects reasoning.effort 'none'. The model page lists no other "
        "levels; the low-max ladder is the GPT-6 family's. Default medium (API "
        "reference). Reasoning tokens billed as output tokens."
    ),
    "gpt-6.1-sol": (
        "reasoning.effort accepts low, medium (default), high, xhigh, max; "
        "'none' and 'minimal' are rejected. Reasoning tokens billed as output "
        "tokens."
    ),
}

THINKING_CONFIGS: dict[str, ThinkingConfig] = {
    **{mid: _gpt5() for mid in _GPT5_IDS},
    **{mid: _oseries() for mid in _OSERIES_IDS},
    **{mid: _gpt6() for mid in _GPT6_IDS},
    **{mid: _gpt6_disableable() for mid in _GPT6_DISABLEABLE_IDS},
    **{mid: _gpt6_rejects_none(n) for mid, n in _GPT6_REJECTS_NONE_NOTES.items()},
}
