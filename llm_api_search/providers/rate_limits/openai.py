"""OpenAI rate limits — published API limits per model.

Source: each model's page, https://developers.openai.com/api/docs/models/<model-id>
Verified: 2026-12-12

OpenAI's usage tiers are named Build, Launch and Grow (they replaced the old
numbered Tier 1-5 scheme). A few audio and embedding pages also publish a Free
tier; it is recorded only where the page gives numbers. Values are the
"Standard" (or unlabelled default) table. Some models also publish a separate
"Long Context" table for requests over 272K input tokens (gpt-5.4, gpt-5.5,
gpt-5.2-pro, gpt-5.4-pro); those lower limits are not modeled here.
"""

from llm_api_search.providers.base import RateLimit

RATE_LIMITS: dict[str, dict[str, RateLimit]] = {
    # --- GPT-6.x family ---
    "gpt-6.3-astra": {
        "build": RateLimit(requests_per_minute=5_000, tokens_per_minute=1_000_000),
        "launch": RateLimit(requests_per_minute=10_000, tokens_per_minute=4_000_000),
        "grow": RateLimit(requests_per_minute=15_000, tokens_per_minute=40_000_000),
    },
    "gpt-6.2-astra": {
        "build": RateLimit(requests_per_minute=5_000, tokens_per_minute=1_000_000),
        "launch": RateLimit(requests_per_minute=10_000, tokens_per_minute=4_000_000),
        "grow": RateLimit(requests_per_minute=15_000, tokens_per_minute=40_000_000),
    },
    "gpt-6.2-sol": {
        "build": RateLimit(requests_per_minute=5_000, tokens_per_minute=1_000_000),
        "launch": RateLimit(requests_per_minute=10_000, tokens_per_minute=4_000_000),
        "grow": RateLimit(requests_per_minute=15_000, tokens_per_minute=40_000_000),
    },
    "gpt-6.1-sol": {
        "build": RateLimit(requests_per_minute=5_000, tokens_per_minute=1_000_000),
        "launch": RateLimit(requests_per_minute=10_000, tokens_per_minute=4_000_000),
        "grow": RateLimit(requests_per_minute=15_000, tokens_per_minute=40_000_000),
    },
    "gpt-6.1-terra": {
        "build": RateLimit(requests_per_minute=5_000, tokens_per_minute=1_000_000, batch_queue_limit=3_000_000),
        "launch": RateLimit(requests_per_minute=10_000, tokens_per_minute=4_000_000, batch_queue_limit=200_000_000),
        "grow": RateLimit(requests_per_minute=15_000, tokens_per_minute=40_000_000, batch_queue_limit=15_000_000_000),
    },
    "gpt-6-astra": {
        "build": RateLimit(requests_per_minute=5_000, tokens_per_minute=1_000_000, batch_queue_limit=3_000_000),
        "launch": RateLimit(requests_per_minute=10_000, tokens_per_minute=4_000_000, batch_queue_limit=200_000_000),
        "grow": RateLimit(requests_per_minute=15_000, tokens_per_minute=40_000_000, batch_queue_limit=15_000_000_000),
    },
    "gpt-6-sol": {
        "build": RateLimit(requests_per_minute=5_000, tokens_per_minute=1_000_000, batch_queue_limit=3_000_000),
        "launch": RateLimit(requests_per_minute=10_000, tokens_per_minute=4_000_000, batch_queue_limit=200_000_000),
        "grow": RateLimit(requests_per_minute=15_000, tokens_per_minute=40_000_000, batch_queue_limit=15_000_000_000),
    },
    "gpt-6-luna": {
        "build": RateLimit(requests_per_minute=5_000, tokens_per_minute=2_000_000, batch_queue_limit=20_000_000),
        "launch": RateLimit(requests_per_minute=10_000, tokens_per_minute=10_000_000, batch_queue_limit=1_000_000_000),
        "grow": RateLimit(requests_per_minute=30_000, tokens_per_minute=180_000_000, batch_queue_limit=15_000_000_000),
    },
    # --- GPT-5.6 family ---
    "gpt-5.6-sol": {
        "build": RateLimit(requests_per_minute=5_000, tokens_per_minute=1_000_000, batch_queue_limit=3_000_000),
        "launch": RateLimit(requests_per_minute=10_000, tokens_per_minute=4_000_000, batch_queue_limit=200_000_000),
        "grow": RateLimit(requests_per_minute=15_000, tokens_per_minute=40_000_000, batch_queue_limit=15_000_000_000),
    },
    "gpt-5.6-terra": {
        "build": RateLimit(requests_per_minute=5_000, tokens_per_minute=1_000_000, batch_queue_limit=3_000_000),
        "launch": RateLimit(requests_per_minute=10_000, tokens_per_minute=4_000_000, batch_queue_limit=200_000_000),
        "grow": RateLimit(requests_per_minute=15_000, tokens_per_minute=40_000_000, batch_queue_limit=15_000_000_000),
    },
    "gpt-5.6-luna": {
        "build": RateLimit(requests_per_minute=5_000, tokens_per_minute=2_000_000, batch_queue_limit=20_000_000),
        "launch": RateLimit(requests_per_minute=10_000, tokens_per_minute=10_000_000, batch_queue_limit=1_000_000_000),
        "grow": RateLimit(requests_per_minute=30_000, tokens_per_minute=180_000_000, batch_queue_limit=15_000_000_000),
    },
    # --- GPT-5.x base, pro, mini/nano and chat-latest ---
    "gpt-5": {
        "build": RateLimit(requests_per_minute=5_000, tokens_per_minute=1_000_000, batch_queue_limit=3_000_000),
        "launch": RateLimit(requests_per_minute=10_000, tokens_per_minute=4_000_000, batch_queue_limit=200_000_000),
        "grow": RateLimit(requests_per_minute=15_000, tokens_per_minute=40_000_000, batch_queue_limit=15_000_000_000),
    },
    "gpt-5.1": {
        "build": RateLimit(requests_per_minute=5_000, tokens_per_minute=1_000_000, batch_queue_limit=3_000_000),
        "launch": RateLimit(requests_per_minute=10_000, tokens_per_minute=4_000_000, batch_queue_limit=200_000_000),
        "grow": RateLimit(requests_per_minute=15_000, tokens_per_minute=40_000_000, batch_queue_limit=15_000_000_000),
    },
    "gpt-5.2": {
        "build": RateLimit(requests_per_minute=5_000, tokens_per_minute=1_000_000, batch_queue_limit=3_000_000),
        "launch": RateLimit(requests_per_minute=10_000, tokens_per_minute=4_000_000, batch_queue_limit=200_000_000),
        "grow": RateLimit(requests_per_minute=15_000, tokens_per_minute=40_000_000, batch_queue_limit=15_000_000_000),
    },
    "gpt-5.4": {
        "build": RateLimit(requests_per_minute=5_000, tokens_per_minute=1_000_000, batch_queue_limit=3_000_000),
        "launch": RateLimit(requests_per_minute=10_000, tokens_per_minute=4_000_000, batch_queue_limit=200_000_000),
        "grow": RateLimit(requests_per_minute=15_000, tokens_per_minute=40_000_000, batch_queue_limit=15_000_000_000),
    },
    "gpt-5.5": {
        "build": RateLimit(requests_per_minute=5_000, tokens_per_minute=1_000_000, batch_queue_limit=3_000_000),
        "launch": RateLimit(requests_per_minute=10_000, tokens_per_minute=4_000_000, batch_queue_limit=200_000_000),
        "grow": RateLimit(requests_per_minute=15_000, tokens_per_minute=40_000_000, batch_queue_limit=15_000_000_000),
    },
    "gpt-5-pro": {
        "build": RateLimit(requests_per_minute=5_000, tokens_per_minute=450_000, batch_queue_limit=1_350_000),
        "launch": RateLimit(requests_per_minute=10_000, tokens_per_minute=2_000_000, batch_queue_limit=200_000_000),
        "grow": RateLimit(requests_per_minute=10_000, tokens_per_minute=30_000_000, batch_queue_limit=5_000_000_000),
    },
    "gpt-5.2-pro": {
        "build": RateLimit(requests_per_minute=5_000, tokens_per_minute=450_000, batch_queue_limit=1_350_000),
        "launch": RateLimit(requests_per_minute=10_000, tokens_per_minute=2_000_000, batch_queue_limit=200_000_000),
        "grow": RateLimit(requests_per_minute=10_000, tokens_per_minute=30_000_000, batch_queue_limit=5_000_000_000),
    },
    "gpt-5.4-pro": {
        "build": RateLimit(requests_per_minute=500, tokens_per_minute=100_000, batch_queue_limit=1_350_000),
        "launch": RateLimit(requests_per_minute=1_000, tokens_per_minute=400_000, batch_queue_limit=200_000_000),
        "grow": RateLimit(requests_per_minute=1_500, tokens_per_minute=4_000_000, batch_queue_limit=15_000_000_000),
    },
    "gpt-5.5-pro": {
        "build": RateLimit(requests_per_minute=500, tokens_per_minute=200_000, batch_queue_limit=1_000_000),
        "launch": RateLimit(requests_per_minute=1_000, tokens_per_minute=1_000_000, batch_queue_limit=20_000_000),
        "grow": RateLimit(requests_per_minute=2_000, tokens_per_minute=4_000_000, batch_queue_limit=1_500_000_000),
    },
    "gpt-5-mini": {
        "build": RateLimit(requests_per_minute=5_000, tokens_per_minute=2_000_000, batch_queue_limit=20_000_000),
        "launch": RateLimit(requests_per_minute=10_000, tokens_per_minute=10_000_000, batch_queue_limit=1_000_000_000),
        "grow": RateLimit(requests_per_minute=30_000, tokens_per_minute=180_000_000, batch_queue_limit=15_000_000_000),
    },
    "gpt-5-nano": {
        "build": RateLimit(requests_per_minute=5_000, tokens_per_minute=2_000_000, batch_queue_limit=20_000_000),
        "launch": RateLimit(requests_per_minute=10_000, tokens_per_minute=10_000_000, batch_queue_limit=1_000_000_000),
        "grow": RateLimit(requests_per_minute=30_000, tokens_per_minute=180_000_000, batch_queue_limit=15_000_000_000),
    },
    "gpt-5.4-mini": {
        "build": RateLimit(requests_per_minute=5_000, tokens_per_minute=2_000_000, batch_queue_limit=20_000_000),
        "launch": RateLimit(requests_per_minute=10_000, tokens_per_minute=10_000_000, batch_queue_limit=1_000_000_000),
        "grow": RateLimit(requests_per_minute=30_000, tokens_per_minute=180_000_000, batch_queue_limit=15_000_000_000),
    },
    "gpt-5.4-nano": {
        "build": RateLimit(requests_per_minute=5_000, tokens_per_minute=2_000_000, batch_queue_limit=20_000_000),
        "launch": RateLimit(requests_per_minute=10_000, tokens_per_minute=10_000_000, batch_queue_limit=1_000_000_000),
        "grow": RateLimit(requests_per_minute=30_000, tokens_per_minute=180_000_000, batch_queue_limit=15_000_000_000),
    },
    "gpt-5-chat-latest": {
        "build": RateLimit(requests_per_minute=5_000, tokens_per_minute=450_000, batch_queue_limit=1_350_000),
        "launch": RateLimit(requests_per_minute=10_000, tokens_per_minute=2_000_000, batch_queue_limit=200_000_000),
        "grow": RateLimit(requests_per_minute=15_000, tokens_per_minute=40_000_000, batch_queue_limit=15_000_000_000),
    },
    "gpt-5.1-chat-latest": {
        "build": RateLimit(requests_per_minute=5_000, tokens_per_minute=450_000, batch_queue_limit=1_350_000),
        "launch": RateLimit(requests_per_minute=10_000, tokens_per_minute=2_000_000, batch_queue_limit=200_000_000),
        "grow": RateLimit(requests_per_minute=15_000, tokens_per_minute=40_000_000, batch_queue_limit=15_000_000_000),
    },
    "gpt-5.2-chat-latest": {
        "build": RateLimit(requests_per_minute=5_000, tokens_per_minute=450_000, batch_queue_limit=1_350_000),
        "launch": RateLimit(requests_per_minute=10_000, tokens_per_minute=2_000_000, batch_queue_limit=200_000_000),
        "grow": RateLimit(requests_per_minute=15_000, tokens_per_minute=40_000_000, batch_queue_limit=15_000_000_000),
    },
    "gpt-5.3-chat-latest": {
        "build": RateLimit(requests_per_minute=5_000, tokens_per_minute=450_000, batch_queue_limit=1_350_000),
        "launch": RateLimit(requests_per_minute=10_000, tokens_per_minute=2_000_000, batch_queue_limit=200_000_000),
        "grow": RateLimit(requests_per_minute=15_000, tokens_per_minute=40_000_000, batch_queue_limit=15_000_000_000),
    },
    # --- Codex ---
    "gpt-5-codex": {
        "build": RateLimit(requests_per_minute=5_000, tokens_per_minute=1_000_000, batch_queue_limit=3_000_000),
        "launch": RateLimit(requests_per_minute=10_000, tokens_per_minute=4_000_000, batch_queue_limit=200_000_000),
        "grow": RateLimit(requests_per_minute=15_000, tokens_per_minute=10_000_000, batch_queue_limit=15_000_000_000),
    },
    "gpt-5.1-codex": {
        "build": RateLimit(requests_per_minute=5_000, tokens_per_minute=1_000_000, batch_queue_limit=3_000_000),
        "launch": RateLimit(requests_per_minute=10_000, tokens_per_minute=4_000_000, batch_queue_limit=200_000_000),
        "grow": RateLimit(requests_per_minute=15_000, tokens_per_minute=40_000_000, batch_queue_limit=15_000_000_000),
    },
    "gpt-5.1-codex-max": {
        "build": RateLimit(requests_per_minute=5_000, tokens_per_minute=1_000_000, batch_queue_limit=3_000_000),
        "launch": RateLimit(requests_per_minute=10_000, tokens_per_minute=4_000_000, batch_queue_limit=200_000_000),
        "grow": RateLimit(requests_per_minute=15_000, tokens_per_minute=40_000_000, batch_queue_limit=15_000_000_000),
    },
    "gpt-5.1-codex-mini": {
        "build": RateLimit(requests_per_minute=5_000, tokens_per_minute=2_000_000, batch_queue_limit=20_000_000),
        "launch": RateLimit(requests_per_minute=10_000, tokens_per_minute=10_000_000, batch_queue_limit=1_000_000_000),
        "grow": RateLimit(requests_per_minute=30_000, tokens_per_minute=180_000_000, batch_queue_limit=15_000_000_000),
    },
    "gpt-5.2-codex": {
        "build": RateLimit(requests_per_minute=5_000, tokens_per_minute=1_000_000, batch_queue_limit=3_000_000),
        "launch": RateLimit(requests_per_minute=10_000, tokens_per_minute=4_000_000, batch_queue_limit=200_000_000),
        "grow": RateLimit(requests_per_minute=15_000, tokens_per_minute=40_000_000, batch_queue_limit=15_000_000_000),
    },
    "gpt-5.3-codex": {
        "build": RateLimit(requests_per_minute=5_000, tokens_per_minute=1_000_000, batch_queue_limit=3_000_000),
        "launch": RateLimit(requests_per_minute=10_000, tokens_per_minute=4_000_000, batch_queue_limit=200_000_000),
        "grow": RateLimit(requests_per_minute=15_000, tokens_per_minute=40_000_000, batch_queue_limit=15_000_000_000),
    },
    # --- o-series ---
    "o3": {
        "build": RateLimit(requests_per_minute=5_000, tokens_per_minute=450_000, batch_queue_limit=1_350_000),
        "launch": RateLimit(requests_per_minute=10_000, tokens_per_minute=2_000_000, batch_queue_limit=200_000_000),
        "grow": RateLimit(requests_per_minute=10_000, tokens_per_minute=30_000_000, batch_queue_limit=5_000_000_000),
    },
    "o3-pro": {
        "build": RateLimit(requests_per_minute=5_000, tokens_per_minute=450_000, batch_queue_limit=1_350_000),
        "launch": RateLimit(requests_per_minute=10_000, tokens_per_minute=2_000_000, batch_queue_limit=200_000_000),
        "grow": RateLimit(requests_per_minute=10_000, tokens_per_minute=30_000_000, batch_queue_limit=5_000_000_000),
    },
    "o4-mini": {
        "build": RateLimit(requests_per_minute=2_000, tokens_per_minute=2_000_000, batch_queue_limit=2_000_000),
        "launch": RateLimit(requests_per_minute=10_000, tokens_per_minute=10_000_000, batch_queue_limit=1_000_000_000),
        "grow": RateLimit(requests_per_minute=30_000, tokens_per_minute=150_000_000, batch_queue_limit=15_000_000_000),
    },
    # --- GPT-4o family ---
    "gpt-4o": {
        "build": RateLimit(requests_per_minute=5_000, tokens_per_minute=450_000, batch_queue_limit=1_350_000),
        "launch": RateLimit(requests_per_minute=10_000, tokens_per_minute=2_000_000, batch_queue_limit=200_000_000),
        "grow": RateLimit(requests_per_minute=10_000, tokens_per_minute=30_000_000, batch_queue_limit=5_000_000_000),
    },
    "gpt-4o-audio-preview": {
        "build": RateLimit(requests_per_minute=5_000, tokens_per_minute=450_000, batch_queue_limit=1_350_000),
        "launch": RateLimit(requests_per_minute=10_000, tokens_per_minute=2_000_000, batch_queue_limit=2_000_000),
        "grow": RateLimit(requests_per_minute=10_000, tokens_per_minute=30_000_000, batch_queue_limit=5_000_000_000),
    },
    "gpt-4o-realtime-preview": {
        "build": RateLimit(requests_per_minute=400, tokens_per_minute=200_000),
        "launch": RateLimit(requests_per_minute=10_000, tokens_per_minute=4_000_000),
        "grow": RateLimit(requests_per_minute=20_000, tokens_per_minute=15_000_000),
    },
    "gpt-4o-search-preview": {
        "build": RateLimit(requests_per_minute=500, tokens_per_minute=45_000),
        "launch": RateLimit(requests_per_minute=1_000, tokens_per_minute=200_000),
        "grow": RateLimit(requests_per_minute=1_000, tokens_per_minute=3_000_000),
    },
    "gpt-4o-mini": {
        "build": RateLimit(requests_per_minute=5_000, tokens_per_minute=2_000_000, batch_queue_limit=20_000_000),
        "launch": RateLimit(requests_per_minute=10_000, tokens_per_minute=10_000_000, batch_queue_limit=1_000_000_000),
        "grow": RateLimit(requests_per_minute=30_000, tokens_per_minute=150_000_000, batch_queue_limit=15_000_000_000),
    },
    "gpt-4o-mini-audio-preview": {
        "free": RateLimit(requests_per_minute=3, tokens_per_minute=40_000, requests_per_day=200),
        "build": RateLimit(requests_per_minute=5_000, tokens_per_minute=2_000_000, batch_queue_limit=20_000_000),
        "launch": RateLimit(requests_per_minute=10_000, tokens_per_minute=10_000_000, batch_queue_limit=1_000_000_000),
        "grow": RateLimit(requests_per_minute=30_000, tokens_per_minute=150_000_000, batch_queue_limit=15_000_000_000),
    },
    "gpt-4o-mini-realtime-preview": {
        "build": RateLimit(requests_per_minute=400, tokens_per_minute=200_000),
        "launch": RateLimit(requests_per_minute=10_000, tokens_per_minute=4_000_000),
        "grow": RateLimit(requests_per_minute=20_000, tokens_per_minute=15_000_000),
    },
    "gpt-4o-mini-search-preview": {
        "free": RateLimit(requests_per_minute=3, tokens_per_minute=40_000, requests_per_day=200),
        "build": RateLimit(requests_per_minute=5_000, tokens_per_minute=2_000_000, batch_queue_limit=20_000_000),
        "launch": RateLimit(requests_per_minute=10_000, tokens_per_minute=10_000_000, batch_queue_limit=1_000_000_000),
        "grow": RateLimit(requests_per_minute=30_000, tokens_per_minute=150_000_000, batch_queue_limit=15_000_000_000),
    },
    # --- Image models (TPM and images per minute) ---
    "gpt-image-1": {
        "build": RateLimit(tokens_per_minute=250_000, images_per_minute=20),
        "launch": RateLimit(tokens_per_minute=3_000_000, images_per_minute=150),
        "grow": RateLimit(tokens_per_minute=8_000_000, images_per_minute=250),
    },
    "gpt-image-1-mini": {
        "build": RateLimit(tokens_per_minute=250_000, images_per_minute=20),
        "launch": RateLimit(tokens_per_minute=3_000_000, images_per_minute=150),
        "grow": RateLimit(tokens_per_minute=8_000_000, images_per_minute=250),
    },
    "gpt-image-1.5": {
        "build": RateLimit(tokens_per_minute=250_000, images_per_minute=20),
        "launch": RateLimit(tokens_per_minute=3_000_000, images_per_minute=150),
        "grow": RateLimit(tokens_per_minute=8_000_000, images_per_minute=250),
    },
    "gpt-image-2": {
        "build": RateLimit(tokens_per_minute=250_000, images_per_minute=20),
        "launch": RateLimit(tokens_per_minute=3_000_000, images_per_minute=150),
        "grow": RateLimit(tokens_per_minute=8_000_000, images_per_minute=250),
    },
    "gpt-image-2.5-flare": {
        "build": RateLimit(tokens_per_minute=250_000, images_per_minute=20),
        "launch": RateLimit(tokens_per_minute=3_000_000, images_per_minute=150),
        "grow": RateLimit(tokens_per_minute=8_000_000, images_per_minute=250),
    },
    "gpt-image-2.5-sunburst": {
        "build": RateLimit(tokens_per_minute=250_000, images_per_minute=20),
        "launch": RateLimit(tokens_per_minute=3_000_000, images_per_minute=150),
        "grow": RateLimit(tokens_per_minute=8_000_000, images_per_minute=250),
    },
    # --- TTS ---
    "gpt-4o-mini-tts": {
        "build": RateLimit(requests_per_minute=2_000, tokens_per_minute=150_000),
        "launch": RateLimit(requests_per_minute=10_000, tokens_per_minute=2_000_000),
        "grow": RateLimit(requests_per_minute=10_000, tokens_per_minute=8_000_000),
    },
    "tts-1": {
        "free": RateLimit(requests_per_minute=3, requests_per_day=200),
        "build": RateLimit(requests_per_minute=2_500),
        "launch": RateLimit(requests_per_minute=7_500),
        "grow": RateLimit(requests_per_minute=10_000),
    },
    "tts-1-hd": {
        "build": RateLimit(requests_per_minute=2_500),
        "launch": RateLimit(requests_per_minute=7_500),
        "grow": RateLimit(requests_per_minute=10_000),
    },
    # --- Transcription ---
    "gpt-4o-transcribe": {
        "build": RateLimit(requests_per_minute=2_000, tokens_per_minute=100_000),
        "launch": RateLimit(requests_per_minute=10_000, tokens_per_minute=2_000_000),
        "grow": RateLimit(requests_per_minute=10_000, tokens_per_minute=6_000_000),
    },
    "gpt-4o-mini-transcribe": {
        "build": RateLimit(requests_per_minute=2_000, tokens_per_minute=150_000),
        "launch": RateLimit(requests_per_minute=10_000, tokens_per_minute=2_000_000),
        "grow": RateLimit(requests_per_minute=10_000, tokens_per_minute=8_000_000),
    },
    "gpt-4o-transcribe-diarize": {
        "build": RateLimit(requests_per_minute=5_000, tokens_per_minute=100_000),
        "launch": RateLimit(requests_per_minute=10_000, tokens_per_minute=2_000_000),
        "grow": RateLimit(requests_per_minute=10_000, tokens_per_minute=6_000_000),
    },
    "whisper-1": {
        "free": RateLimit(requests_per_minute=3, requests_per_day=200),
        "build": RateLimit(requests_per_minute=2_500),
        "launch": RateLimit(requests_per_minute=7_500),
        "grow": RateLimit(requests_per_minute=10_000),
    },
    # --- Embeddings ---
    "text-embedding-3-large": {
        "free": RateLimit(requests_per_minute=100, tokens_per_minute=40_000, requests_per_day=2_000),
        "build": RateLimit(requests_per_minute=5_000, tokens_per_minute=1_000_000, batch_queue_limit=20_000_000),
        "launch": RateLimit(requests_per_minute=10_000, tokens_per_minute=5_000_000, batch_queue_limit=500_000_000),
        "grow": RateLimit(requests_per_minute=10_000, tokens_per_minute=10_000_000, batch_queue_limit=4_000_000_000),
    },
    "text-embedding-3-small": {
        "free": RateLimit(requests_per_minute=100, tokens_per_minute=40_000, requests_per_day=2_000),
        "build": RateLimit(requests_per_minute=5_000, tokens_per_minute=1_000_000, batch_queue_limit=20_000_000),
        "launch": RateLimit(requests_per_minute=10_000, tokens_per_minute=5_000_000, batch_queue_limit=500_000_000),
        "grow": RateLimit(requests_per_minute=10_000, tokens_per_minute=10_000_000, batch_queue_limit=4_000_000_000),
    },
}
