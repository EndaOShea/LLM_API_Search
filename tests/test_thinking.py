"""Tests for per-model thinking configuration."""

import pytest

from llm_api_search.providers import PROVIDERS, get_thinking_config
from llm_api_search.providers.base import TextModelInfo, ThinkingConfig, ThinkingMode


def test_thinking_config_defaults_to_unsupported_none():
    tc = ThinkingConfig()
    assert tc.supported is False
    assert tc.mode is ThinkingMode.NONE
    assert tc.levels == []
    assert tc.parameter is None


def test_thinking_config_effort_levels():
    tc = ThinkingConfig(
        supported=True,
        mode=ThinkingMode.EFFORT_LEVELS,
        parameter="reasoning_effort",
        levels=["low", "medium", "high"],
        default_level="medium",
        can_disable=True,
    )
    assert tc.mode is ThinkingMode.EFFORT_LEVELS
    assert tc.default_level in tc.levels


def test_get_thinking_config_unknown_provider_raises():
    with pytest.raises(KeyError):
        get_thinking_config("nope")


def test_get_thinking_config_miss_returns_default_none():
    # A model with no entry must resolve to the default (supported=False, NONE),
    # never {} or KeyError.
    result = get_thinking_config("anthropic", "gpt-4o")
    assert "gpt-4o" in result
    assert result["gpt-4o"].supported is False
    assert result["gpt-4o"].mode is ThinkingMode.NONE


def test_get_thinking_config_all_for_provider_is_dict():
    result = get_thinking_config("anthropic")
    assert isinstance(result, dict)


def test_anthropic_opus_48_effort_levels():
    tc = get_thinking_config("anthropic", "claude-opus-4-8")["claude-opus-4-8"]
    assert tc.supported is True
    assert tc.mode is ThinkingMode.EFFORT_LEVELS
    assert tc.parameter == "output_config.effort"
    assert tc.levels == ["low", "medium", "high", "xhigh", "max"]
    assert tc.default_level == "high"


def test_anthropic_sonnet_46_has_no_xhigh():
    tc = get_thinking_config("anthropic", "claude-sonnet-4-6")["claude-sonnet-4-6"]
    assert "xhigh" not in tc.levels
    assert "max" in tc.levels


def test_anthropic_sonnet_5_effort_levels():
    tc = get_thinking_config("anthropic", "claude-sonnet-5")["claude-sonnet-5"]
    assert tc.supported is True
    assert tc.mode is ThinkingMode.EFFORT_LEVELS
    assert tc.parameter == "output_config.effort"
    assert tc.levels == ["low", "medium", "high", "xhigh", "max"]
    assert tc.default_level == "high"


def test_anthropic_always_on_models_cannot_disable():
    # Anthropic's thinking-troubleshooting table marks these "Always on":
    # thinking={type:'disabled'} returns a 400.
    for mid in ["claude-fable-5-2", "claude-fable-5-1", "claude-fable-5", "claude-opus-5-5"]:
        tc = get_thinking_config("anthropic", mid)[mid]
        assert tc.can_disable is False, mid


def test_openai_gpt5_effort():
    tc = get_thinking_config("openai", "gpt-5.5")["gpt-5.5"]
    assert tc.supported is True
    assert tc.mode is ThinkingMode.EFFORT_LEVELS
    assert tc.parameter == "reasoning.effort"
    assert "medium" in tc.levels
    assert tc.default_level == "medium"


def test_openai_chat_latest_is_not_thinking():
    tc = get_thinking_config("openai", "gpt-5.1-chat-latest")["gpt-5.1-chat-latest"]
    assert tc.supported is False
    assert tc.mode is ThinkingMode.NONE


def test_openai_gpt4o_is_not_thinking():
    tc = get_thinking_config("openai", "gpt-4o")["gpt-4o"]
    assert tc.supported is False


def test_google_25_flash_token_budget():
    tc = get_thinking_config("google", "gemini-2.5-flash")["gemini-2.5-flash"]
    assert tc.supported is True
    assert tc.mode is ThinkingMode.TOKEN_BUDGET
    assert tc.parameter == "thinkingBudget"
    assert tc.max_budget == 24576
    assert tc.supports_dynamic is True
    assert tc.can_disable is True


def test_google_25_pro_cannot_disable():
    tc = get_thinking_config("google", "gemini-2.5-pro")["gemini-2.5-pro"]
    assert tc.can_disable is False
    assert tc.min_budget == 128
    assert tc.max_budget == 32768


def test_google_3_pro_effort_levels():
    tc = get_thinking_config("google", "gemini-3-pro-preview")["gemini-3-pro-preview"]
    assert tc.mode is ThinkingMode.EFFORT_LEVELS
    assert tc.parameter == "thinkingLevel"
    assert tc.default_level == "high"


def test_google_flash_lite_defaults_to_minimal():
    # The thinking page lists both as "On (minimal)", unlike the larger Flash
    # models, which default to medium.
    for mid in ["gemini-3.5-flash-lite", "gemini-3.1-flash-lite"]:
        tc = get_thinking_config("google", mid)[mid]
        assert tc.default_level == "minimal", mid
        assert tc.levels == ["minimal", "low", "medium", "high"], mid


def test_google_gemma_is_not_thinking():
    tc = get_thinking_config("google", "gemma-3-27b-it")["gemma-3-27b-it"]
    assert tc.supported is False


def test_deepseek_effort_and_toggle():
    tc = get_thinking_config("deepseek", "deepseek-v4-pro")["deepseek-v4-pro"]
    assert tc.supported is True
    assert tc.mode is ThinkingMode.EFFORT_LEVELS
    assert tc.parameter == "reasoning_effort"
    assert tc.levels == ["low", "high", "max"]
    assert tc.can_disable is True


def test_inception_mercury_effort():
    tc = get_thinking_config("inception", "mercury-2")["mercury-2"]
    assert tc.supported is True
    assert tc.mode is ThinkingMode.EFFORT_LEVELS
    assert tc.parameter == "reasoning_effort"
    assert tc.levels == ["instant", "low", "medium", "high"]
    assert tc.default_level == "medium"


def test_zai_thinking_config():
    from llm_api_search.providers import get_thinking_config
    from llm_api_search.providers.base import ThinkingMode
    # glm-5.2 is the only GLM with graded reasoning_effort (z.ai docs: 5.2+).
    tc = get_thinking_config("zai", "glm-5.2")["glm-5.2"]
    assert tc.supported is True
    assert tc.mode == ThinkingMode.EFFORT_LEVELS
    assert tc.parameter == "reasoning_effort"
    assert tc.levels == ["high", "max"]
    assert tc.default_level == "max"
    assert tc.can_disable is True
    # Older thinking-capable GLMs expose only the on/off `thinking` toggle
    # (z.ai docs: `thinking` param is GLM-4.5+, reasoning_effort is 5.2+).
    tc46 = get_thinking_config("zai", "glm-4.6")["glm-4.6"]
    assert tc46.supported is True
    assert tc46.mode == ThinkingMode.TOGGLE
    assert tc46.parameter == "thinking"
    assert tc46.can_disable is True
    assert tc46.default_level is None
    # Non-thinking model resolves to the unsupported default.
    assert get_thinking_config("zai", "glm-4.5-flash")["glm-4.5-flash"].supported is False


def test_kimi_thinking_config():
    from llm_api_search.providers import get_thinking_config
    from llm_api_search.providers.base import ThinkingMode
    k3 = get_thinking_config("kimi", "kimi-k3")["kimi-k3"]
    assert k3.supported is True
    assert k3.mode is ThinkingMode.EFFORT_LEVELS
    assert k3.parameter == "reasoning_effort"
    assert k3.levels == ["low", "high", "max"]
    assert k3.default_level == "max"
    assert k3.can_disable is False
    k26 = get_thinking_config("kimi", "kimi-k2.6")["kimi-k2.6"]
    assert k26.supported is True
    assert k26.mode is ThinkingMode.TOGGLE
    assert k26.parameter == "thinking"
    assert k26.can_disable is True


def test_qwen_thinking_config():
    from llm_api_search.providers import get_thinking_config
    from llm_api_search.providers.base import ThinkingMode
    for mid in ("qwen3.7-max", "qwen3.7-plus"):
        tc = get_thinking_config("qwen", mid)[mid]
        assert tc.supported is True
        assert tc.mode is ThinkingMode.TOKEN_BUDGET
        assert tc.parameter == "thinking_budget"
        assert tc.can_disable is True
        assert tc.max_budget == 65_536
    tc = get_thinking_config("qwen", "qwen3.8-max")["qwen3.8-max"]
    assert tc.mode is ThinkingMode.TOKEN_BUDGET
    assert tc.max_budget == 262_144


# Models a human has confirmed are reasoning-capable. If one of these ever
# resolves to supported=False, its config was dropped/renamed — fail loudly.
_KNOWN_THINKING = {
    "anthropic": ["claude-fable-5-2", "claude-fable-5-1", "claude-fable-5", "claude-opus-5-6", "claude-opus-5-5", "claude-opus-5", "claude-opus-4-8", "claude-opus-4-7", "claude-opus-4-6", "claude-sonnet-5", "claude-sonnet-5-6", "claude-sonnet-5-5", "claude-sonnet-4-6", "claude-haiku-4-5-20251001", "claude-haiku-5-5"],
    "openai": ["gpt-5", "gpt-5.5", "gpt-5.4", "gpt-5.6-sol", "gpt-5.6-terra", "gpt-5.6-luna", "gpt-6-astra", "gpt-6-sol", "gpt-6-luna",
               "gpt-6.1-terra", "gpt-6.1-sol", "gpt-6.2-sol", "gpt-6.2-astra", "gpt-6.3-astra", "o3", "o4-mini"],
    "google": ["gemini-helium", "gemini-4-hydrogen", "gemini-4-neon", "gemini-4-carbon", "gemini-4-argon", "gemini-2.5-flash", "gemini-2.5-pro", "gemini-3-pro-preview", "gemini-3.5-flash", "gemini-3.6-flash", "gemini-3.7-flash", "gemini-3.5-flash-lite", "gemini-robotics-er-2-preview", "gemini-robotics-er-1.5-preview"],
    "deepseek": ["deepseek-flash", "deepseek-v4-pro", "deepseek-v4-flash", "deepseek-v4-flash-vision-exp"],
    "inception": ["mercury-3", "mercury-2.5", "mercury-2", "mercury-edit", "mercury-edit-2", "mercury-voice"],
    "zai": ["glm-5.4", "glm-5.3", "glm-5.3-flash", "glm-5.3-flashx", "glm-5.3-flashx-legal", "glm-5.2", "glm-5.1",
            "glm-5", "glm-4.6", "glm-4.5-air", "glm-5v-turbo", "glm-5-turbo"],
    "minimax": ["MiniMax-M3", "MiniMax-M2.7", "MiniMax-M2.7-highspeed"],
    "kimi": ["kimi-k3.1-pro", "kimi-k3.1-pro-highspeed", "kimi-k3", "kimi-k2.6", "kimi-k2.7-code",
             "kimi-k2.7-code-highspeed"],
    "qwen": ["qwen3.8-max", "qwen3.7-max", "qwen3.7-plus", "qwen3.5-plus", "qwen3.6-plus"],
    "mistral": ["mistral-medium-3-5-26-04", "mistral-small-2603"],
}


def test_every_text_model_resolves_to_a_config():
    """Default-NONE contract: every text model gets a definitive ThinkingConfig."""
    for key, cls in PROVIDERS.items():
        info = cls().get_static_info()
        for m in info.models:
            if not isinstance(m, TextModelInfo):
                continue
            result = get_thinking_config(key, m.model_id)
            assert m.model_id in result, f"{key}/{m.model_id}: no config returned"
            assert isinstance(result[m.model_id], ThinkingConfig)


def test_known_thinking_models_are_supported():
    for provider, ids in _KNOWN_THINKING.items():
        for mid in ids:
            tc = get_thinking_config(provider, mid)[mid]
            assert tc.supported is True, f"{provider}/{mid}: expected supported=True"
            assert tc.mode is not ThinkingMode.NONE


def test_stored_configs_have_valid_fields():
    from llm_api_search.providers.thinking import PROVIDER_THINKING_CONFIGS
    for provider, configs in PROVIDER_THINKING_CONFIGS.items():
        for mid, tc in configs.items():
            if tc.mode is ThinkingMode.EFFORT_LEVELS:
                assert tc.levels, f"{provider}/{mid}: effort mode needs levels"
                assert tc.default_level in tc.levels, (
                    f"{provider}/{mid}: default_level {tc.default_level!r} not in levels"
                )
            elif tc.mode is ThinkingMode.TOKEN_BUDGET:
                assert tc.max_budget is not None, f"{provider}/{mid}: budget mode needs max_budget"


def test_mcp_thinking_tool_serializes_and_omits_empty():
    from mcp_servers.llm_api_search import llm_get_thinking_config
    result = llm_get_thinking_config("anthropic", "claude-opus-4-8")
    entry = result["claude-opus-4-8"]
    assert entry["supported"] is True
    assert entry["mode"] == "effort_levels"
    assert entry["levels"] == ["low", "medium", "high", "xhigh", "max"]
    # None / empty fields are omitted
    assert "min_budget" not in entry


def test_mcp_thinking_tool_non_thinking_model():
    from mcp_servers.llm_api_search import llm_get_thinking_config
    result = llm_get_thinking_config("openai", "gpt-4o")
    assert result["gpt-4o"]["supported"] is False
    assert result["gpt-4o"]["mode"] == "none"


def test_mcp_thinking_tool_keeps_can_disable_false_for_capable_models():
    # "thinking cannot be turned off" is a meaningful fact for always-on
    # models, so can_disable=False must survive serialization when supported.
    from mcp_servers.llm_api_search import llm_get_thinking_config
    for provider, mid in [("google", "gemini-3-pro-preview"), ("openai", "o3")]:
        entry = llm_get_thinking_config(provider, mid)[mid]
        assert entry["supported"] is True
        assert entry["can_disable"] is False


def test_no_orphan_thinking_config_keys():
    # Every key in the registry must be a real static model id (catches typos
    # and renames that would otherwise sit dead with no failure).
    from llm_api_search.providers.thinking import PROVIDER_THINKING_CONFIGS
    for provider, configs in PROVIDER_THINKING_CONFIGS.items():
        static_ids = {m.model_id for m in PROVIDERS[provider]().get_static_info().models}
        for mid in configs:
            assert mid in static_ids, f"{provider}/{mid}: not a known static model id"


def test_sampling_constraint_dataclass_shape():
    from llm_api_search.providers.base import (
        SamplingConstraint, SamplingStatus, SamplingWhen, ThinkingConfig,
    )

    # Defaults: unconditional, no numeric fields.
    c = SamplingConstraint(status=SamplingStatus.FORBIDDEN)
    assert c.when is SamplingWhen.ALWAYS
    assert c.value is None and c.min is None and c.max is None
    assert c.notes == ""

    # str-Enums serialize to plain strings (same idiom as ThinkingMode).
    assert SamplingStatus.DEFAULT_ONLY.value == "default_only"
    assert SamplingWhen.THINKING_ENABLED.value == "thinking_enabled"

    # ThinkingConfig grows the field, empty by default so all existing
    # registry entries stay valid unchanged.
    assert ThinkingConfig().sampling_params_allowed == {}


def test_thinking_config_to_dict_serializes_sampling_constraints():
    from llm_api_search.providers import thinking_config_to_dict
    from llm_api_search.providers.base import (
        SamplingConstraint, SamplingStatus, SamplingWhen,
        ThinkingConfig, ThinkingMode,
    )

    tc = ThinkingConfig(
        supported=True, mode=ThinkingMode.EFFORT_LEVELS,
        parameter="output_config.effort", levels=["low", "high"],
        default_level="high", can_disable=True,
        sampling_params_allowed={
            "temperature": SamplingConstraint(status=SamplingStatus.DEFAULT_ONLY),
            "top_p": SamplingConstraint(
                status=SamplingStatus.RANGE, min=0.95, max=1.0,
                when=SamplingWhen.THINKING_ENABLED,
            ),
        },
    )
    d = thinking_config_to_dict(tc)

    # Enums coerced to plain strings; None fields dropped inside constraints.
    assert d["sampling_params_allowed"]["temperature"] == {
        "status": "default_only", "when": "always",
    }
    assert d["sampling_params_allowed"]["top_p"] == {
        "status": "range", "when": "thinking_enabled", "min": 0.95, "max": 1.0,
    }

    # Enum values must be coerced to plain `str`, not left as str-Enum members.
    # str-Enum equality with plain strings is True even without coercion, so the
    # dict-equality assertions above cannot alone catch enum leakage.
    for constraint in d["sampling_params_allowed"].values():
        for key in ("status", "when"):
            if key in constraint:
                assert type(constraint[key]) is str, (
                    f"{key} did not serialize to plain str: {constraint[key]!r} "
                    f"({type(constraint[key])!r})"
                )

    # Models with no constraints: the empty dict is dropped entirely,
    # like every other None/empty field.
    bare = ThinkingConfig(supported=True, mode=ThinkingMode.TOKEN_BUDGET,
                          parameter="thinkingBudget", max_budget=1000)
    assert "sampling_params_allowed" not in thinking_config_to_dict(bare)


def test_mcp_serializer_is_the_library_serializer():
    # One serializer, two surfaces: the MCP module must not keep its own copy.
    from llm_api_search.providers import thinking_config_to_dict
    from mcp_servers.llm_api_search import _tc_to_dict
    assert _tc_to_dict is thinking_config_to_dict


def test_anthropic_sampling_constraint_generation_split():
    """Newest models lock sampling ALWAYS; 4.6-era only while thinking.

    Source: platform.claude.com/docs/en/build-with-claude/thinking
    ("Sampling parameters"), verified 2026-08-04.
    """
    from llm_api_search.providers.base import SamplingStatus, SamplingWhen
    from llm_api_search.providers.thinking.anthropic import THINKING_CONFIGS

    always_locked = [
        "claude-fable-5-2", "claude-fable-5", "claude-opus-5-6", "claude-opus-5-5", "claude-opus-5", "claude-opus-4-8",
        "claude-opus-4-7", "claude-sonnet-5-6", "claude-sonnet-5-5", "claude-sonnet-5",
    ]
    for mid in always_locked:
        sp = THINKING_CONFIGS[mid].sampling_params_allowed
        for param in ("temperature", "top_p", "top_k"):
            assert sp[param].status is SamplingStatus.DEFAULT_ONLY, (mid, param)
            assert sp[param].when is SamplingWhen.ALWAYS, (mid, param)

    for mid in ["claude-opus-4-6", "claude-sonnet-4-6"]:
        sp = THINKING_CONFIGS[mid].sampling_params_allowed
        assert sp["temperature"].status is SamplingStatus.FORBIDDEN
        assert sp["temperature"].when is SamplingWhen.THINKING_ENABLED
        assert sp["top_k"].status is SamplingStatus.FORBIDDEN
        assert sp["top_k"].when is SamplingWhen.THINKING_ENABLED
        assert sp["top_p"].status is SamplingStatus.RANGE
        assert sp["top_p"].min == 0.95 and sp["top_p"].max == 1.0
        assert sp["top_p"].when is SamplingWhen.THINKING_ENABLED


# Providers whose official docs currently publish no thinking-time sampling
# constraints (or where we have not yet completed sourced research). A
# provider leaves this set the moment its constraints are authored — the
# coverage test below then enforces them for every reasoning model. Never
# author guessed values to clear an entry; that violates the
# official-sources rule (see the 2026-08-04 design spec).
_SAMPLING_EXEMPT_PROVIDERS = {
    "openai",     # reasoning guide + API ref silent on sampling restrictions (checked 2026-08-04)
    "google",     # not yet researched
    "deepseek",   # not yet researched
    "inception",  # not yet researched
    "zai",        # not yet researched
    "minimax",    # not yet researched
    "kimi",       # not yet researched
    "qwen",       # not yet researched
    "mistral",    # not yet researched
}


def test_sampling_exempt_providers_are_real_provider_keys():
    """A renamed/dropped provider key must not sit dead in the exemption set."""
    unknown = _SAMPLING_EXEMPT_PROVIDERS - set(PROVIDERS)
    assert not unknown, (
        f"_SAMPLING_EXEMPT_PROVIDERS contains unknown provider key(s): {sorted(unknown)} "
        f"— not present in PROVIDERS: {sorted(PROVIDERS)}"
    )


def test_supported_models_have_sampling_constraints_or_exemption():
    """Forcing function: a reasoning model can't ship without constraint data.

    Every supported=True config must either carry sampling_params_allowed
    or belong to an explicitly exempted provider.
    """
    from llm_api_search.providers.thinking import PROVIDER_THINKING_CONFIGS

    for provider, configs in PROVIDER_THINKING_CONFIGS.items():
        if provider in _SAMPLING_EXEMPT_PROVIDERS:
            continue
        for mid, tc in configs.items():
            if not tc.supported:
                continue
            assert tc.sampling_params_allowed, (
                f"{provider}/{mid}: supported=True but no sampling_params_allowed — "
                f"author it from official docs or add the provider to "
                f"_SAMPLING_EXEMPT_PROVIDERS in this file"
            )


def test_sampling_constraints_use_valid_vocabulary():
    """Every stored constraint is well-formed, wherever it is authored."""
    from llm_api_search.providers.base import SamplingConstraint, SamplingStatus, SamplingWhen
    from llm_api_search.providers.thinking import PROVIDER_THINKING_CONFIGS

    _VALID_PARAM_NAMES = {
        "temperature", "top_p", "top_k", "frequency_penalty",
        "presence_penalty", "min_p", "repetition_penalty",
    }

    for provider, configs in PROVIDER_THINKING_CONFIGS.items():
        for mid, tc in configs.items():
            for param, c in tc.sampling_params_allowed.items():
                ctx = f"{provider}/{mid}/{param}"
                assert param in _VALID_PARAM_NAMES, (
                    f"{provider}/{mid}: unrecognized sampling parameter key {param!r}"
                )
                assert isinstance(c, SamplingConstraint), ctx
                assert isinstance(c.status, SamplingStatus), ctx
                assert isinstance(c.when, SamplingWhen), ctx
                if c.status is SamplingStatus.RANGE:
                    assert c.min is not None and c.max is not None, (
                        f"{ctx}: RANGE requires min and max")
                    assert c.min <= c.max, ctx
                if c.status is SamplingStatus.UNSUPPORTED:
                    assert c.value is None and c.min is None and c.max is None, (
                        f"{ctx}: UNSUPPORTED must carry no numeric fields")
