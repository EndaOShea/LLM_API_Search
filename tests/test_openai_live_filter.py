"""OpenAI's live /v1/models filter must keep every numbered GPT generation.

``OpenAIProvider.fetch_live_models()`` used to keep only IDs starting with a
hard-coded tuple (``"gpt-5"``, ``"gpt-4"``, ...). Every ``gpt-6*`` model was
dropped before ``update_models.py`` ever saw it, so the weekly update never
auto-added GPT-6 Astra/Sol/Luna or the 6.1-6.3 releases; each was found and
added by hand. The filter now matches ``gpt-<digit>`` by pattern.

These tests stub ``urllib.request.urlopen``; none of them touch the network.
"""

import json
import urllib.request

from llm_api_search.providers import PROVIDERS
from llm_api_search.providers.openai import _is_tracked_live_id


class _FakeResponse:
    def __init__(self, payload: dict):
        self._payload = json.dumps(payload).encode()

    def read(self) -> bytes:
        return self._payload

    def __enter__(self) -> "_FakeResponse":
        return self

    def __exit__(self, *exc) -> bool:
        return False


def test_numbered_gpt_generations_are_tracked():
    for mid in ("gpt-4o", "gpt-5.5", "gpt-6-astra", "gpt-6.3-astra", "gpt-7"):
        assert _is_tracked_live_id(mid), mid


def test_other_tracked_families_still_match():
    for mid in ("o3", "o4-mini", "gpt-image-2.6-flare", "tts-1", "whisper-1",
                "text-embedding-3-small"):
        assert _is_tracked_live_id(mid), mid


def test_untracked_ids_are_ignored():
    for mid in ("dall-e-3", "babbage-002", "omni-moderation-latest", "gpt-realtime-2.1"):
        assert not _is_tracked_live_id(mid), mid


def test_specialized_configurations_are_ignored():
    """Healthcare/Legal configurations, Cyber and Rosalind have no model pages,
    specs or rate limits; tracking them only produced half-empty weekly stubs
    (seven ``*-healthcare`` IDs in the 2026-12-18 update)."""
    for mid in ("gpt-6.3-astra-healthcare", "gpt-6-luna-healthcare",
                "gpt-6.2-astra-law", "gpt-6-cyber", "gpt-5.6-cyber",
                "gpt-5.5-cyber-preview", "gpt-6-rosalind", "gpt-rosalind-research"):
        assert not _is_tracked_live_id(mid), mid


def test_live_fetch_keeps_gpt6_models(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    payload = {"data": [
        {"id": "gpt-6.3-astra"}, {"id": "gpt-6.1-terra"}, {"id": "gpt-5.5"},
        {"id": "dall-e-3"}, {"id": "gpt-6.3-astra-healthcare"},
    ]}
    monkeypatch.setattr(urllib.request, "urlopen",
                        lambda req, timeout=None: _FakeResponse(payload))

    provider = PROVIDERS["openai"]()
    ids = {m.model_id for m in provider.fetch_live_models().models}

    assert provider.live_fetch_error is None
    assert {"gpt-6.3-astra", "gpt-6.1-terra", "gpt-5.5"} <= ids
    assert "dall-e-3" not in ids
    assert "gpt-6.3-astra-healthcare" not in ids
