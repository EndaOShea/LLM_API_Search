# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What This Is

An MCP server and Python library that discovers LLM API versions, models, pricing, and rate limits for Anthropic, Google, OpenAI, Inception Labs (Mercury), DeepSeek, Z.ai (GLM), MiniMax, Kimi (Moonshot AI), Qwen (Alibaba Model Studio), and Mistral (La Plateforme), and generates connection snippets in Python, TypeScript, JavaScript, Java, and C++. Covers all model types: text/chat, image generation, audio TTS, audio transcription, embeddings, music generation, and video generation. Also includes specialized Google models for computer use, native audio (Live API), deep research, and robotics.

Hosted at `https://llm-mcp.cora-branch.com/`. Deployed via Docker + nginx on VPS.

## Commands

```bash
# Install
pip install -e .            # core library only
pip install -e ".[mcp]"     # with MCP server support
pip install -e ".[all]"     # with all provider SDKs + MCP

# Tests
pytest tests/ -v            # all tests
pytest tests/test_discovery.py -v                    # discovery tests
pytest tests/test_discovery.py::test_name -v         # single test

# Run MCP server
python mcp_server.py                    # stdio mode (single server)
python mcp_server.py --http --port 8080 # HTTP mode (composite server)

# Update static model data from live APIs (requires API keys)
# One key per provider: ANTHROPIC_API_KEY, OPENAI_API_KEY, GEMINI_API_KEY,
# INCEPTION_API_KEY, DEEPSEEK_API_KEY, ZAI_API_KEY, MINIMAX_API_KEY,
# MOONSHOT_API_KEY (kimi), DASHSCOPE_API_KEY (qwen), MISTRAL_API_KEY.
# A provider whose key is absent is skipped; one whose fetch *fails* is
# reported (see "Live-fetch failure signal") rather than silently skipped.
ANTHROPIC_API_KEY=... OPENAI_API_KEY=... GEMINI_API_KEY=... python scripts/update_models.py
python scripts/update_models.py openai  # single provider
```

## Architecture

### Two-layer design

1. **Python library** (`llm_api_search/`): Core discovery and selection logic, no MCP dependency.
2. **MCP server layer** (`mcp_server.py` + `mcp_servers/`): Thin wrapper exposing the library as MCP tools.

### Provider system

Each provider in `llm_api_search/providers/` extends `Provider` (ABC in `base.py`) and must implement:
- `get_static_info()` — returns `ProviderInfo` from a hardcoded `_STATIC_MODELS` list
- `fetch_live_models()` — calls the provider's API, falls back to static on failure
- `get_connection_snippet(model_id, language)` — returns code snippets for 5 languages

`Provider` also has an optional `unrecognized_live_model_ids()` method (base default returns an empty set) — see the new-model discovery signal under "Static model data" — plus a `live_fetch_error` attribute and `_note_fetch_failure()` helper, used by the live-fetch failure signal below.

The `PROVIDERS` dict in `providers/__init__.py` maps string keys ("anthropic", "google", "openai", "inception", "deepseek", "zai", "minimax", "kimi", "qwen", "mistral") to provider classes. The Google provider key is `"google"`, not `"gemini"`. Google's Live API transcription models (`audio_transcription` type with `live` in the ID) accept only WebSocket streams, so `get_connection_snippet()` routes them to `_live_transcribe_snippet()`: a Live session with `input_audio_transcription`, raw 16 kHz PCM streamed in 100 ms chunks, then `audio_stream_end`. Java uses the Gen AI SDK's `client.async.live`, and C++ uses libcurl's WebSocket API. `test_google_live_transcription_snippets_stream_over_live_api` pins this. The non-live transcription models still get the `generateContent` text snippet. The Inception Labs provider key is `"inception"`. The Z.ai (GLM) provider key is `"zai"`; its API is OpenAI-compatible, so its connection snippets use the `openai` SDK with `base_url="https://api.z.ai/api/paas/v4"`. DeepSeek's API is OpenAI-compatible, so its connection snippets use the `openai` SDK with `base_url="https://api.deepseek.com"`. The MiniMax provider key is `"minimax"`; its chat API is OpenAI-compatible, so its text snippets use the `openai` SDK with `base_url="https://api.minimax.io/v1"`, while its image (`image-01`), video (Hailuo), TTS (`speech-*`), and music (`Music-*`) snippets use MiniMax's REST endpoints. MiniMax exposes no `/models` listing endpoint, so `fetch_live_models()` is curated-only (no auto-discovery of new IDs). The Kimi provider key is `"kimi"`; its API is OpenAI-compatible, so its connection snippets use the `openai` SDK with `base_url="https://api.moonshot.ai/v1"`. The Qwen provider key is `"qwen"`; its API is OpenAI-compatible via DashScope's compatible-mode endpoint, so its connection snippets use the `openai` SDK with `base_url="https://dashscope-intl.aliyuncs.com/compatible-mode/v1"`. Both cover frontier text models only (no image/video/audio/embedding models curated for either). The Mistral provider key is `"mistral"`; its chat, embeddings, and transcription endpoints are OpenAI-shaped, so those snippets use the `openai` SDK with `base_url="https://api.mistral.ai/v1"`, while Voxtral TTS (`voxtral-tts-*`, `/v1/audio/speech`) uses a REST snippet since its voice-cloning params don't map to OpenAI's `audio.speech` schema. Mistral curates 4 text models (Medium 3.5, Small 4, Large 3, Codestral), plus `mistral-embed` (embedding) and the two Voxtral audio models (TTS + transcription) — no OCR or moderation models, since those model classes have no home in the `ModelType` enum.

### Model type system

`ModelInfo` is a base dataclass with subclasses for each model type: `TextModelInfo`, `ImageModelInfo`, `AudioTTSModelInfo`, `AudioTranscriptionModelInfo`, `EmbeddingModelInfo`, `MusicModelInfo`, `VideoModelInfo`. Each subclass has type-specific fields (e.g., `cost_per_image` for images, `dimensions` for embeddings). `VideoModelInfo` carries `cost_per_second` (e.g. Google Veo) or `cost_per_video` (e.g. Z.ai CogVideoX-3 and MiniMax Hailuo, which bill per generated clip); the pricing-completeness test accepts either. The `ModelType` enum (`text`, `image`, `audio_tts`, `audio_transcription`, `embedding`, `music`, `video`) is set automatically via `field(default=..., init=False)` on each subclass. `TextModelInfo` has boolean capability flags: `supports_vision`, `supports_tool_use`, `supports_image_generation`, `supports_computer_use`.

### Static model data

Each provider file contains a `_STATIC_MODELS` list of model subclass instances at the top. Text models must come first, and `models[0]` is the provider's default: it must be the model the provider's own docs recommend starting with (an explicit "start with"/"we recommend" statement beats quickstart sample code). `select_provider()` and every `get_connection_snippet()` fallback both read `_STATIC_MODELS[0]`, so reordering the list is the only way to change a default; `test_snippet_default_matches_selector_default` keeps the two in step. The `scripts/update_models.py` script rewrites this block by regex-replacing it with live API data while preserving existing pricing. New models get `pricing=None` and need manual review.

The regenerated order is **deterministic**, driven by the existing curated order via `_merge_models()` in `update_models.py`: curated models keep their position (so `models[0]` and the text-first rule stay stable, and a model the live API drops one week keeps its slot), and genuinely-new live models are appended at the end. This makes re-runs idempotent and stops the live-API response order from leaking into the file (which previously caused no-op reorder PRs and could silently change the default model). Ordering is covered by `tests/test_update_models_ordering.py`.

A new model also inherits whatever the live API actually published about it. `_rebuild()` copies every non-`None` field off the live model when there is no curated counterpart, and `GeminiProvider.fetch_live_models()` maps `/v1beta/models`' `inputTokenLimit`/`outputTokenLimit` onto `context_window`/`max_output_tokens`. Both layers are needed: the fetcher used to read only `name`/`displayName`/`description`, and `_rebuild()` used to build new models from those three fields alone, so every auto-added Gemini model landed with `context_window=None` even though the API had just answered the question. Because the leaks compose, fixing either one alone changes nothing observable — `tests/test_live_token_limits.py` therefore pins each layer separately plus the end-to-end path, and asserts the propagation stays scoped to *new* models so a live response can never revert hand-corrected limits, pricing, or descriptions. Pricing is still never inferred: providers don't serve it, so new entries keep `pricing=None` for a human to fill from the official rate card. The `supports_*` flags need the same check but fail more quietly: they default to `False`, not `None`, and the Anthropic fetcher reads only the ID, display name and description, so an unfilled flag looks like a real "unsupported". For Claude models take `supports_computer_use` from the supported-model list on Anthropic's computer use tool page and add the ID to `_ANTHROPIC_COMPUTER_USE` in `tests/test_discovery.py`; 15 models sat wrongly at `False` until 2026-12-25.

Formatting is the other axis of the same problem. `_serialize_model()` renders strings with `repr()`, whose quote choice depends on the value's *content* — `'...'` normally, `"..."` only when the string contains an apostrophe and no double-quote. A hand-authored description in a different quote style is therefore rewritten on the next run, and since `update-models.yml` gates its PR on `git diff --quiet llm_api_search/providers/`, that pure reformatting is reported as model drift (this produced PR #41, which changed no model data). `tests/test_static_block_canonical.py` enforces the invariant that closes it: **regenerating a provider's `_STATIC_MODELS` block from its own curated data must be a no-op**, so a non-canonical hand-edit fails at PR time rather than surfacing as fake drift a week later. To fix a failure, run `python scripts/update_models.py <provider>` (no API key needed — it falls back to static) and commit the reformatting. The same file also asserts `_PROVIDER_FILES` stays in sync with `PROVIDERS`, since a provider missing from that map is skipped by the weekly update entirely.

### Weekly update trigger

`update-models.yml` has **no cron**, only `workflow_dispatch`. It is started every Friday at 07:00 UTC by a Claude Code routine (`trig_017zEANuGUrDpGZ4G6WQWqvP`). The routine starts the workflow with a `repository_dispatch` event (`POST /repos/EndaOShea/LLM_API_Search/dispatches`, `event_type=update-models`), waits for it to finish, then fills pricing, specs, rate limits and thinking configs on the resulting `auto/update-models` PR and marks it ready for review (it never merges). The GitHub cron was dropped because it ran up to 8h late and sometimes never fired. A cron alongside the routine would also be unsafe: each run regenerates the branch from scratch, so a late scheduled run would wipe the routine's fill commits. For the same reason the routine skips the dispatch while an `auto/update-models` PR is still open. Inside routine sessions GitHub GraphQL is blocked, so `gh pr ...` commands fail and the routine prompt uses `gh api repos/...` (REST) throughout. It uses `repository_dispatch` rather than `workflow_dispatch` because the routine's GitHub App token lacks Actions: write (the workflow-dispatch endpoint returns 403 "Resource not accessible by integration"), while `repository_dispatch` only needs Contents: write. To run an update by hand, use `gh workflow run update-models.yml`.

### New-model discovery signal

Most providers' `fetch_live_models()` returns *every* live ID, so the weekly update auto-adds anything new (with `pricing=None`). DeepSeek is the exception: its `fetch_live_models()` deliberately intersects live IDs with `_STATIC_MODELS` to keep runtime discovery curated-only — the live list is used only to drop models DeepSeek no longer serves, and generic aliases such as `deepseek-chat`/`deepseek-reasoner` are ignored via `_KNOWN_LIVE_ALIASES`. That makes a genuinely-new DeepSeek model invisible to the auto-add path. To close that gap, `Provider.unrecognized_live_model_ids()` (base default empty; overridden in `deepseek.py`) returns live IDs that are neither curated nor a known alias (`_KNOWN_LIVE_ALIASES`). It is **report-only** — `fetch_live_models()` is unchanged, so runtime stays curated-only. `update_models.py` calls it per provider and surfaces any hits to stdout, `$GITHUB_STEP_SUMMARY`, a `::warning::` annotation, and `model_update_notes.md` (gitignored); the `update-models.yml` workflow folds that note into the auto-update PR body. A human then adds the model manually.

An ID that must never be auto-added goes in `_EXCLUDED_MODELS` in `scripts/update_models.py`. That covers alternate names as well as retired IDs: Google's live API lists `gemini-4-helium` beside `gemini-helium`, but only the latter is documented and priced (the docs redirect the former's page to it), so the alternate name is excluded rather than given an unpublished price. Exclusion is silent, so record the reason next to the entry.

OpenAI's `fetch_live_models()` is full auto-discovery but keeps only tracked families, via `_is_tracked_live_id()` in `openai.py`: numbered GPT generations match the `gpt-\d` pattern, plus the `o3`/`o4`/`gpt-image-`/`tts-`/`whisper-`/`text-embedding-` prefixes. It used to be a hard-coded prefix tuple starting `("gpt-5", "gpt-4", ...)`, which silently dropped every `gpt-6*` ID, so GPT-6 Astra/Sol/Luna and the 6.1–6.3 releases never reached the weekly update and were all added by hand. `tests/test_openai_live_filter.py` pins the pattern. The newer audio families (`gpt-realtime-*`, `gpt-audio-*`, `gpt-live-*`, `gpt-transcribe`) are deliberately untracked: the catalog has no curated entries for them yet. So are the vertical / trusted-access configurations from the rate card's "Specialized models" table (`*-healthcare`, `*-law`, `*-cyber*`, `*rosalind*`, via `_LIVE_SPECIALIZED_RE`): they have rate-card prices but no model pages, specs or rate limits, so they could only ever land as half-empty stubs. Seven `*-healthcare` IDs did exactly that in the 2026-12-18 update, once the `gpt-\d` fix let them through.

Qwen has a related but distinct problem: DashScope's live `/models` catalog spans hundreds of non-frontier Qwen variants (sizes, VL, audio, coder, older generations), so `fetch_live_models()` is also curated-only, and its `unrecognized_live_model_ids()` override is pattern-filtered — it only flags live IDs shaped like a new frontier generation (`qwen{N}.{M}-max`/`-plus`, via a regex in `qwen.py`) rather than diffing the entire catalog, so the weekly signal doesn't drown in noise. Kimi's catalog is small and versioned, so it uses the same full-auto-discovery `fetch_live_models()` pattern as Z.ai, with no `unrecognized_live_model_ids()` override needed. Mistral has the same shape as Qwen: its live `/v1/models` mixes every model type (text, embed, audio, OCR, moderation) and every legacy version, so `fetch_live_models()` is curated-only and its `unrecognized_live_model_ids()` override is filtered to genuinely-new **frontier text** releases. A family-prefix match is *not* sufficient there — Mistral keeps every legacy snapshot and a moving `-latest` alias per family online indefinitely, so prefix matching alone flagged 14 IDs in one week, none of them a new model. The hardened rule in `mistral.py` compares **release stamps**: `_release_stamp()` parses the trailing `YYMM` from either ID shape Mistral uses (`mistral-small-2603` or the split `mistral-medium-3-5-26-04`), and an ID is flagged only when its stamp is strictly newer than the newest curated stamp in the same family (`_family_of()`). That silences aliases and bare version names (no stamp), superseded snapshots (older stamp), non-chat classes (`codestral-embed`, via `_NON_TEXT_MARKERS`), and alternate spellings of a curated model — `mistral-medium-2604` and the curated `mistral-medium-3-5-26-04` both parse to 2604, so the former is correctly treated as already known. Recall is preserved: a genuinely new `mistral-medium-2707` still fires. Covered by `tests/test_mistral_discovery.py`, which pins the exact 14-ID July 2026 noise set to zero.

### Live-fetch failure signal

Every provider's `fetch_live_models()` catches API errors and falls back to static data. That is correct at runtime, but it used to be *silent*: a failed fetch and a genuinely quiet week both left the merged list equal to the curated one, so `update_models.py` printed `N models total (no new models)` either way. A permanently broken API key was indistinguishable from nothing changing upstream — which is how `claude-opus-5` stayed missing from the Anthropic catalog for weeks.

`Provider.live_fetch_error` (base default `None`) closes that gap. Each provider's `except` block calls `self._note_fetch_failure(exc)`; Anthropic additionally sets it when a 200 response carries zero models. It is **report-only** — `fetch_live_models()` still returns the static fallback, so runtime behaviour is unchanged. `update_provider()` returns it as a third tuple element, and `update_models.py` surfaces it to stdout, `$GITHUB_STEP_SUMMARY`, a `::warning::` annotation, and `model_update_notes.md` — the same four channels as the unrecognized-ID signal, rendered as a separate section. A missing API key is a skip, not a failure, so CI without secrets stays quiet. Covered by `tests/test_live_fetch_signal.py`.

Anthropic's `fetch_live_models()` also paginates: `/v1/models` defaults to 20 results per page and returns `has_more`/`last_id`, so the fetch asks for `limit=1000` and follows the `after_id` cursor, bounded by `_MAX_MODEL_PAGES`. Without this, a catalog that outgrows one page would silently truncate and hide newly released models.

### Composite MCP server

`mcp_server.py` auto-discovers all modules in `mcp_servers/` that export `mcp` (FastMCP instance), `MOUNT_PATH`, and `DESCRIPTION`. Each gets mounted as a sub-app on its own HTTP path. In stdio mode, only the first discovered server runs.

In HTTP mode, the outer Starlette app also serves three non-MCP routes:
- `/` — index page listing registered MCP servers and connect commands.
- `/health` — `check_health()` in `mcp_server.py` returns 200 + JSON if every provider's `get_static_info()` succeeds and yields a non-empty model list; 503 otherwise. The deploy workflow polls this to gate the rebuild as healthy.
- `/stats` — request counts (total, today, last_7d, by_path) computed by `summarize_usage()` from the JSONL log.

### Usage tracking

`UsageLoggingMiddleware` in `usage_middleware.py` is registered on the Starlette app and appends one JSONL record `{ts, path}` per MCP request (paths ending in `/mcp` only — index/health/stats are excluded). No client identification. The log file lives at `/var/log/llm-mcp/usage.jsonl` inside the container; `docker-compose.yml` bind-mounts `./logs:/var/log/llm-mcp` so the data persists across rebuilds. On the VPS the host path is `/home/root/apps/LLM_API_Search/logs/`.

### Deployment

Production runs at `https://llm-mcp.cora-branch.com/` on a VPS with the repo at `/home/root/apps/LLM_API_Search`. `docker-compose.yml` publishes the container to `127.0.0.1:8082` only — the host nginx vhost terminates TLS and reverse-proxies to it, so nothing binds `0.0.0.0` — and defines a `/health` container healthcheck (via the Python stdlib, since the `python:slim` image has no `curl`). The `.github/workflows/deploy.yml` action fires on `workflow_run` after CI succeeds on `main` (gated by `github.event.workflow_run.conclusion == 'success'`). The VPS firewalls off public SSH, so the cloud runner first joins the tailnet as an ephemeral `tag:ci` Tailscale node, then SSHes in, runs `git reset --hard origin/main && docker compose up -d --build && docker image prune -f`, and polls the public `/health` for up to 30s. Required GH secrets: `TS_OAUTH_CLIENT_ID`, `TS_OAUTH_SECRET` (Tailscale), `VPS_HOST`, `VPS_USER`, `VPS_SSH_KEY`, `VPS_REPO_PATH` (plus optional `VPS_SSH_PORT`). Manual re-runs available via `workflow_dispatch`.

### Model filtering

MCP tools filter out dated snapshots and legacy models by default. `filter_models()` in `providers/__init__.py` uses two mechanisms: pattern-based date suffix matching (`-YYYY-MM-DD`, `-YYYYMMDD`, `-MM-YYYY`) to remove snapshots when a non-dated alias exists, and an explicit `LEGACY_MODELS` dict for superseded, deprecated or shut-down models (e.g., `gpt-4`, `gpt-4.1`, `claude-3-haiku-20240307`). For OpenAI, `developers.openai.com/api/docs/models/all` labels every model Active, Deprecated or Shut down; shut-down models, and deprecated text models whose recommended replacement is curated, belong in `LEGACY_MODELS`. All MCP tools accept `include_all=True` to bypass filtering.

### Rate limits

Per-model rate limit data lives in `providers/rate_limits/` with one module per provider. Each exports a `RATE_LIMITS` dict mapping model ID → `{tier_name: RateLimit, …}`. Tier names are provider-specific: Anthropic uses `"start"`, `"build"`, `"scale"` (renamed from the older `"tier-1"`..`"tier-4"` scheme; a fourth `"Custom"` tier is negotiated per-account and publishes no fixed numbers, so it isn't modeled), Google uses `"free"`, `"tier-1"`, `"tier-2"`, `"tier-3"`, OpenAI uses `"build"`, `"launch"`, `"grow"` (renamed from the older numbered `"tier-1"` scheme in 2026-12; a few audio and embedding models also publish a `"free"` tier, recorded only where the model page gives numbers; the separate "Long Context" tables some models publish for >272K-input requests are not modeled — every entry comes from the model page's Standard/default table, pinned by `test_openai_uses_build_launch_grow_tiers`), Inception uses `"free"`, `"paid"` (its Enterprise tier is negotiated and not modeled), and MiniMax publishes flat per-model RPM/TPM limits under a single `"default"` tier. Kimi publishes account-wide spend tiers named `"tier0"`..`"tier5"` (the same tier dict applies to every model — the limit is per-account, not per-model), and Qwen publishes flat per-model RPM/TPM under a single `"default"` tier (Singapore/international region), like MiniMax. DeepSeek, Z.ai (GLM), and Mistral publish no numeric per-model rate limits (DeepSeek's are dynamic by server load; Z.ai's are plan/concurrency-based; Mistral's are per-workspace and vary by billed-usage tier, viewable only in the account's Admin Panel), so their `RATE_LIMITS` dicts are empty by design — their model IDs are listed in `_RATE_LIMIT_COVERAGE_EXEMPT` in `tests/test_rate_limits.py`. The `RateLimit` dataclass has fields: `requests_per_minute`, `tokens_per_minute`, `input_tokens_per_minute`, `output_tokens_per_minute`, `requests_per_day`, `tokens_per_day`, `images_per_minute`, `batch_queue_limit`. Anthropic uses separate `input_tokens_per_minute`/`output_tokens_per_minute`; others use combined `tokens_per_minute`. The `get_rate_limits(provider, model_id?, tier?)` function in `providers/__init__.py` handles lookup with date-suffix fallback for snapshots and gracefully skips models that lack the requested tier. The `llm_get_rate_limits` MCP tool exposes this.

### Thinking configuration

Per-model reasoning/thinking control lives in `providers/thinking/`, one module per provider, each exporting a `THINKING_CONFIGS` dict mapping model ID → `ThinkingConfig`. Only thinking-capable models are listed; a lookup miss returns a default `ThinkingConfig(supported=False, mode=ThinkingMode.NONE)` meaning "not thinking-capable", so the tool always gives a definitive answer (no need to hand-author entries for the ~70 non-reasoning text models like Gemma, audio, or `gpt-4o`). The `ThinkingMode` enum is `effort_levels` (named levels — Anthropic `output_config.effort`, OpenAI `reasoning.effort`, Gemini 3/4 `thinkingLevel`, DeepSeek/Mercury `reasoning_effort`, Z.ai GLM-5.2+ `reasoning_effort` — GLM-5.4 and the GLM-5.3 family narrow it to `low`/`high`/`max` with thinking forced on), `token_budget` (Gemini 2.5 `thinkingBudget`; Anthropic legacy), `toggle` (Z.ai's older GLMs — `thinking` enable/disable only, since graded `reasoning_effort` is GLM-5.2+; MiniMax — `thinking={type:'adaptive'|'disabled'}`, adaptive by default), or `none`. Kimi's K3 series (`kimi-k3.1-pro`, `kimi-k3.1-pro-highspeed`, `kimi-k3`) uses `effort_levels` (`reasoning_effort=low|high|max`, always on); `kimi-k2.6` uses `toggle` (`thinking={type:'enabled'|'disabled'}`, enabled by default, can be disabled), and the `kimi-k2.7-code`/`-highspeed` pair is an always-on `toggle` (only `type:'enabled'` is accepted; `disabled` errors). Qwen's models use `token_budget` (`thinking_budget`, `enable_thinking` to disable) — note the `max_budget` recorded for Qwen is inferred from `max_output_tokens` since Alibaba's API docs don't publish an exact thinking-budget ceiling (see `providers/thinking/qwen.py` docstring). Mistral's Medium 3.5 and Small 4 use `effort_levels` (`reasoning_effort`, level `high`; `none` disables) — Magistral, Mistral's former dedicated reasoning model, is deprecated and its reasoning is folded into these hybrid models. `ThinkingConfig` carries `parameter` (the verbatim knob), `levels`/`default_level` (effort modes), `min_budget`/`max_budget`/`supports_dynamic` (budget modes), `can_disable`, and `notes`. The `get_thinking_config(provider, model_id?)` function in `providers/__init__.py` handles lookup with the same date-suffix fallback as rate limits; the `llm_get_thinking_config` MCP tool exposes it. Coverage is enforced by `tests/test_thinking.py`: every text model must resolve to a config, and a curated `_KNOWN_THINKING` allowlist of reasoning models must stay `supported=True` (the forcing function — a renamed/dropped reasoning model silently defaults to NONE and fails the test).

`ThinkingConfig` also carries `sampling_params_allowed` — per-parameter `SamplingConstraint` rules (`status`: allowed/range/default_only/forbidden/unsupported; `when`: always/thinking_enabled) describing which sampling params (`temperature`, `top_p`, `top_k`) the API restricts, from official docs only. Anthropic splits by generation: the newest models (Fable 5.x, Opus 5.6/5.5, Opus 5, Opus 4.8/4.7, Sonnet 5.6/5.5, Sonnet 5) lock all three unconditionally (`default_only`/`always`); the 4.6 pair restricts only while thinking (temperature/top_k forbidden, top_p range 0.95–1). Providers with no sourced data sit in `_SAMPLING_EXEMPT_PROVIDERS` in `tests/test_thinking.py` (never guess values to clear an entry); a coverage test forces every non-exempt reasoning model to carry constraints. The shared serializer `thinking_config_to_dict` lives in `providers/__init__.py` and feeds both the `llm_get_thinking_config` MCP tool and `catalog.json`, whose text-model entries each carry a `thinking` block (non-capable models get an explicit `{"supported": false, "mode": "none"}`).

### Discovery flow

`discover()` uses `ThreadPoolExecutor` to query all providers in parallel. `discover_provider()` instantiates the provider class and calls either `fetch_live_models()` or `get_static_info()` based on the `live` flag. Live discovery requires provider API keys in the environment.

## Adding a New Provider

1. Create `llm_api_search/providers/newprovider.py` with a class extending `Provider`
2. Include `_STATIC_MODELS` list with model subclass entries (text models first, must have pricing)
3. Implement `get_connection_snippet()` for all 5 languages in `SUPPORTED_LANGUAGES`, dispatching by model type via `_get_model_type()` helper
4. Register it in `providers/__init__.py` in the `PROVIDERS` dict
5. Add its source path to `_PROVIDER_FILES` in `scripts/update_models.py`
6. Create `providers/rate_limits/newprovider.py` with a `RATE_LIMITS` dict and register it in `providers/rate_limits/__init__.py`
7. Create `providers/thinking/newprovider.py` with a `THINKING_CONFIGS` dict (thinking-capable models only) and register it in `providers/thinking/__init__.py`; add any reasoning models to `_KNOWN_THINKING` in `tests/test_thinking.py`
8. Add any superseded models to `LEGACY_MODELS` in `providers/__init__.py`
9. Tests in `test_discovery.py` iterate all providers automatically — new providers are covered
10. If the provider's `fetch_live_models()` is curated (won't auto-surface new live IDs, like DeepSeek), also override `unrecognized_live_model_ids()` so new models still get flagged — see "New-model discovery signal"

## Adding a New MCP Server

Drop a Python file in `mcp_servers/` with a `mcp` (FastMCP instance), `MOUNT_PATH`, and `DESCRIPTION`. It will be auto-discovered and mounted.

## Key Conventions

- All tests use `live=False` to avoid network calls — static data must be complete
- Connection snippets must contain the model ID and language-appropriate syntax (e.g., `require()` for JS, `import` for TS)
- The `llm_get_connection_snippet` MCP tool returns all 5 languages when no language is specified, a single snippet when a valid language is given, or a message with supported languages and a GitHub issue link for unsupported ones
- Every static model must have non-None type-appropriate pricing (e.g., `input_cost_per_mtok`/`output_cost_per_mtok` for text, `cost_per_image` for image, `cost_per_mchars` (or input/output token costs) for audio TTS, `cost_per_second` **or** `cost_per_video` for video, `cost_per_second` for music, `cost_per_minute` for transcription)
- The pricing test also asserts a text model's output price is at least its input price (catches a transposed pair). A model whose rate card bills input only — Inception's `mercury-decide`, served solely at `/v1/decisions` with its own snippet — is listed in `_OUTPUT_UNBILLED` in `tests/test_discovery.py` and carries `output_cost_per_mtok=0.0`
- Provider live API calls use `urllib.request` (stdlib only), not third-party HTTP libraries
