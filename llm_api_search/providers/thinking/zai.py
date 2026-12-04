"""Z.ai (GLM) thinking configurations.

Sources:
  https://docs.z.ai/guides/overview/concept-param  (parameter support ranges)
  https://docs.z.ai/guides/capabilities/thinking     (reasoning_effort values)
  https://docs.z.ai/guides/overview/migrate-to-glm-new  (GLM-5.4)
Verified: 2026-07-01 (glm-5-turbo re-verified 2026-08-04; glm-5.4 2026-12-04)

GLM exposes two distinct thinking controls with different model ranges:

  * ``thinking={type: "enabled"|"disabled"}`` — on/off toggle, GLM-4.5 and above.
  * ``reasoning_effort`` — graded effort (none..max, default max), GLM-5.2 and
    above ONLY. Internally low/medium collapse to high and xhigh collapses to
    max, so only "high" and "max" are natively distinct.

GLM-5.4, GLM-5.3 and GLM-5.3-Flash also take ``reasoning_effort`` but narrow
it to ``low``/``high``/``max`` (default ``max``) and force thinking on —
"thinking.type only supports enabled; thinking cannot be disabled". The
thinking page names all three together for both rules.

So glm-5.2, glm-5.4 and the glm-5.3 family expose graded ``reasoning_effort``; the older
thinking-capable GLM models expose only the enable/disable toggle.
"""

from llm_api_search.providers.base import ThinkingConfig, ThinkingMode

# GLM-5.2 and above: graded reasoning_effort.
_GLM_EFFORT = ThinkingConfig(
    supported=True, mode=ThinkingMode.EFFORT_LEVELS,
    parameter="reasoning_effort",
    levels=["high", "max"], default_level="max", can_disable=True,
    notes="Graded reasoning_effort (GLM-5.2+). Allowed values: none, minimal, "
          "low, medium, high, xhigh, max (default max). Internally low/medium "
          "map to high and xhigh maps to max; none/minimal skip thinking. "
          "Disable via thinking={type:'disabled'}.",
)

# GLM-5.4 and the GLM-5.3 family: graded reasoning_effort, narrowed levels,
# thinking forced on.
_GLM_53_EFFORT = ThinkingConfig(
    supported=True, mode=ThinkingMode.EFFORT_LEVELS,
    parameter="reasoning_effort",
    levels=["low", "high", "max"], default_level="max", can_disable=False,
    notes="Graded reasoning_effort, but only low/high/max are accepted on the "
          "GLM-5.4 and the GLM-5.3 family (GLM-5.2's minimal/medium/xhigh/"
          "none are not). "
          "Thinking is always on: thinking.type only supports 'enabled'.",
)

# GLM-4.5+ thinking-capable models without graded effort: on/off toggle only.
_GLM_TOGGLE = ThinkingConfig(
    supported=True, mode=ThinkingMode.TOGGLE,
    parameter="thinking", can_disable=True,
    notes="Thinking on/off only via thinking={type:'enabled'|'disabled'} "
          "(GLM-4.5+). Graded reasoning_effort is GLM-5.2+ and not available "
          "on this model.",
)

THINKING_CONFIGS: dict[str, ThinkingConfig] = {
    # The thinking page groups GLM-5.4 with GLM-5.3/5.3-Flash: forced thinking
    # (thinking.type 'disabled' errors) and reasoning_effort max/high/low only.
    "glm-5.4": _GLM_53_EFFORT,
    "glm-5.3": _GLM_53_EFFORT,
    "glm-5.3-flash": _GLM_53_EFFORT,
    # Shares the GLM-5.3-Flash model page (docs.z.ai/guides/vlm/glm-5.3-flash),
    # including "thinking.type only supports enabled"; concept-param does not
    # name FlashX separately, so the Flash config is applied as-is.
    "glm-5.3-flashx": _GLM_53_EFFORT,
    # Legal-domain FlashX variant; same shared model page (its Legal section
    # recommends reasoning_effort: max and names no separate thinking rules).
    "glm-5.3-flashx-legal": _GLM_53_EFFORT,
    "glm-5.2": _GLM_EFFORT,
    "glm-5.1": _GLM_TOGGLE,
    "glm-5": _GLM_TOGGLE,
    "glm-4.6": _GLM_TOGGLE,
    "glm-4.5-air": _GLM_TOGGLE,
    # Named verbatim in the Deep Thinking supported list ("GLM-5.2 GLM-5.1
    # GLM-5 GLM-5-Turbo GLM-5V-Turbo GLM-4.5 GLM-4.6 GLM-4.7 series") and in
    # its auto-decide group. The -flash variants (glm-4.5-flash,
    # glm-4.6v-flash) are deliberately absent — that page does not list them.
    "glm-5-turbo": _GLM_TOGGLE,
    "glm-5v-turbo": _GLM_TOGGLE,
}
