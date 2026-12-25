"""Google Gemini API provider."""

from __future__ import annotations

import json
import os
import urllib.request
import urllib.error

from llm_api_search.providers.base import (
    ModelInfo, ModelType, TextModelInfo, ImageModelInfo, AudioTTSModelInfo,
    AudioTranscriptionModelInfo, EmbeddingModelInfo, MusicModelInfo,
    VideoModelInfo, Provider, ProviderInfo,
)

_STATIC_MODELS = [
    TextModelInfo(
        model_id='gemini-4-hydrogen',
        display_name='Gemini 4 Hydrogen',
        description='Fast, efficient Gemini 4 model for everyday coding and agentic workflows; the model used throughout the quickstart. Text/image/video/audio/PDF input, text output. Thinking via thinkingLevel (low/medium/high/xhigh, default high). 65,536 output tokens by default; long decode raises this to 1,048,576. Implicit caching only. Available on the free tier.',
        context_window=1_048_576,
        max_output_tokens=65_536,
        supports_vision=True,
        supports_tool_use=True,
        supports_image_generation=False,
        supports_computer_use=True,
        input_cost_per_mtok=1.5,
        output_cost_per_mtok=7.5,
    ),
    TextModelInfo(
        model_id='gemini-3.8-flash',
        display_name='Gemini 3.8 Flash',
        description='Most intelligent Flash model, for long-horizon software engineering, autonomous agents, and complex enterprise workflows. Text/image/video/audio/PDF input. Thinking via thinkingLevel (low/medium/high; minimal errors).',
        context_window=1_048_576,
        max_output_tokens=65_536,
        supports_vision=True,
        supports_tool_use=True,
        supports_image_generation=False,
        supports_computer_use=True,
        input_cost_per_mtok=0.75,  # introductory; $1.50 from 2027-01-01
        output_cost_per_mtok=3.75,  # introductory; $7.50 from 2027-01-01
    ),
    TextModelInfo(
        model_id='gemini-4-argon',
        display_name='Gemini 4 Argon',
        description='Flagship reasoning model and first of the Gemini 4 family, for complex software engineering, deep math and science, and autonomous multi-step agents. Text/image/video/audio/PDF input, text output. Thinking via thinkingLevel (low/medium/high). 65,536 output tokens by default; long decode raises this to 1,048,576. Computer use is in preview. Implicit caching only. Not on the free tier. Deprecated: from 2026-12-15 requests route to Gemini 4 Carbon and are billed at Carbon rates.',
        context_window=1_048_576,
        max_output_tokens=65_536,
        supports_vision=True,
        supports_tool_use=True,
        supports_image_generation=False,
        supports_computer_use=True,
        input_cost_per_mtok=4.0,  # introductory $2.00 ended 2026-11-30; batch $2.00
        output_cost_per_mtok=20.0,  # introductory $10.00 ended 2026-11-30; batch $10.00
    ),
    TextModelInfo(
        model_id='gemini-4-carbon',
        display_name='Gemini 4 Carbon',
        description='Most capable Gemini reasoning model, for complex software engineering, multimodal knowledge work, scientific reasoning, and cybersecurity defense. Text/image/video/audio/PDF input, text output. Thinking via thinkingLevel (low/medium/high). 65,536 output tokens by default; long decode raises this to 1,048,576. Implicit caching only. Not on the free tier.',
        context_window=1_048_576,
        max_output_tokens=65_536,
        supports_vision=True,
        supports_tool_use=True,
        supports_image_generation=False,
        supports_computer_use=True,
        input_cost_per_mtok=4.0,  # introductory $2.00 ended 2026-11-30; batch $2.00
        output_cost_per_mtok=20.0,  # introductory $10.00 ended 2026-11-30; batch $10.00
    ),
    TextModelInfo(
        model_id='gemini-4-neon',
        display_name='Gemini 4 Neon',
        description='Frontier-level intelligence with fast end-to-end task completion for complex software engineering, knowledge work, and science workflows. Text/image/video/audio/PDF input, text output. Thinking via thinkingLevel (low/medium/high/xhigh, default high). 65,536 output tokens by default; long decode raises this to 1,048,576. Implicit caching only.',
        context_window=1_048_576,
        max_output_tokens=65_536,
        supports_vision=True,
        supports_tool_use=True,
        supports_image_generation=False,
        supports_computer_use=True,
        input_cost_per_mtok=3.0,
        output_cost_per_mtok=15.0,
    ),
    TextModelInfo(
        model_id='gemini-3.7-flash',
        display_name='Gemini 3.7 Flash',
        description='Latest and most capable Flash model, built for complex coding, agentic workflows, and reliable multi-step execution. Text/image/video/audio/PDF input. Thinking via thinkingLevel (low/medium/high; minimal errors).',
        context_window=1_048_576,
        max_output_tokens=65_536,
        supports_vision=True,
        supports_tool_use=True,
        supports_image_generation=False,
        supports_computer_use=True,
        input_cost_per_mtok=0.75,  # introductory; $1.50 from 2027-01-01
        output_cost_per_mtok=3.75,  # introductory; $7.50 from 2027-01-01
    ),
    TextModelInfo(
        model_id='gemini-2.5-flash',
        display_name='Gemini 2.5 Flash',
        description='Stable version of Gemini 2.5 Flash, our mid-size multimodal model that supports up to 1 million tokens, released in June of 2025.',
        context_window=1_000_000,
        max_output_tokens=65_536,
        supports_vision=True,
        supports_tool_use=True,
        supports_image_generation=False,
        supports_computer_use=False,
        input_cost_per_mtok=0.3,
        output_cost_per_mtok=2.5,
    ),
    TextModelInfo(
        model_id='gemini-2.5-pro',
        display_name='Gemini 2.5 Pro',
        description='Stable release (June 17th, 2025) of Gemini 2.5 Pro',
        context_window=1_000_000,
        max_output_tokens=65_536,
        supports_vision=True,
        supports_tool_use=True,
        supports_image_generation=False,
        supports_computer_use=False,
        input_cost_per_mtok=1.25,
        output_cost_per_mtok=10.0,
    ),
    TextModelInfo(
        model_id='gemini-2.0-flash',
        display_name='Gemini 2.0 Flash',
        description='Gemini 2.0 Flash',
        context_window=1_000_000,
        max_output_tokens=8_192,
        supports_vision=True,
        supports_tool_use=True,
        supports_image_generation=False,
        supports_computer_use=False,
        input_cost_per_mtok=0.1,
        output_cost_per_mtok=0.4,
    ),
    TextModelInfo(
        model_id='gemini-2.0-flash-001',
        display_name='Gemini 2.0 Flash 001',
        description='Stable version of Gemini 2.0 Flash, our fast and versatile multimodal model for scaling across diverse tasks, released in January of 2025.',
        context_window=1_000_000,
        max_output_tokens=8_192,
        supports_vision=True,
        supports_tool_use=True,
        supports_image_generation=False,
        supports_computer_use=False,
        input_cost_per_mtok=0.1,
        output_cost_per_mtok=0.4,
    ),
    TextModelInfo(
        model_id='gemini-2.0-flash-lite-001',
        display_name='Gemini 2.0 Flash-Lite 001',
        description='Stable version of Gemini 2.0 Flash-Lite',
        context_window=1_000_000,
        max_output_tokens=8_192,
        supports_vision=True,
        supports_tool_use=True,
        supports_image_generation=False,
        supports_computer_use=False,
        input_cost_per_mtok=0.075,
        output_cost_per_mtok=0.3,
    ),
    TextModelInfo(
        model_id='gemini-2.0-flash-lite',
        display_name='Gemini 2.0 Flash-Lite',
        description='Gemini 2.0 Flash-Lite',
        context_window=1_000_000,
        max_output_tokens=8_192,
        supports_vision=True,
        supports_tool_use=True,
        supports_image_generation=False,
        supports_computer_use=False,
        input_cost_per_mtok=0.075,
        output_cost_per_mtok=0.3,
    ),
    AudioTTSModelInfo(
        model_id='gemini-2.5-flash-preview-tts',
        display_name='Gemini 2.5 Flash Preview TTS',
        description='Gemini 2.5 Flash Preview TTS',
        supported_voices=['Zephyr', 'Puck', 'Charon', 'Kore', 'Fenrir', 'Leda', 'Orus', 'Aoede', 'Callirrhoe', 'Autonoe', 'Enceladus', 'Iapetus', 'Umbriel', 'Algieba', 'Despina', 'Erinome', 'Algenib', 'Rasalgethi', 'Laomedeia', 'Achernar', 'Alnilam', 'Schedar', 'Gacrux', 'Pulcherrima', 'Achird', 'Zubenelgenubi', 'Vindemiatrix', 'Sadachbia', 'Sadaltager', 'Sulafat'],
        supported_output_formats=['wav'],
        cost_per_mchars=None,
        input_cost_per_mtok=0.5,
        output_cost_per_mtok=10.0,
    ),
    AudioTTSModelInfo(
        model_id='gemini-2.5-pro-preview-tts',
        display_name='Gemini 2.5 Pro Preview TTS',
        description='Gemini 2.5 Pro Preview TTS',
        supported_voices=['Zephyr', 'Puck', 'Charon', 'Kore', 'Fenrir', 'Leda', 'Orus', 'Aoede', 'Callirrhoe', 'Autonoe', 'Enceladus', 'Iapetus', 'Umbriel', 'Algieba', 'Despina', 'Erinome', 'Algenib', 'Rasalgethi', 'Laomedeia', 'Achernar', 'Alnilam', 'Schedar', 'Gacrux', 'Pulcherrima', 'Achird', 'Zubenelgenubi', 'Vindemiatrix', 'Sadachbia', 'Sadaltager', 'Sulafat'],
        supported_output_formats=['wav'],
        cost_per_mchars=None,
        input_cost_per_mtok=1.0,
        output_cost_per_mtok=20.0,
    ),
    TextModelInfo(
        model_id='gemma-4-26b-a4b-it',
        display_name='Gemma 4 26B A4B IT',
        description='Gemma 4 26B A4B IT',
        context_window=None,
        max_output_tokens=None,
        supports_vision=False,
        supports_tool_use=False,
        supports_image_generation=False,
        supports_computer_use=False,
        input_cost_per_mtok=0.0,
        output_cost_per_mtok=0.0,
    ),
    TextModelInfo(
        model_id='gemma-4-31b-it',
        display_name='Gemma 4 31B IT',
        description='Gemma 4 31B IT',
        context_window=None,
        max_output_tokens=None,
        supports_vision=False,
        supports_tool_use=False,
        supports_image_generation=False,
        supports_computer_use=False,
        input_cost_per_mtok=0.0,
        output_cost_per_mtok=0.0,
    ),
    TextModelInfo(
        model_id='gemini-flash-latest',
        display_name='Gemini Flash Latest',
        description='Latest release of Gemini Flash',
        context_window=1_000_000,
        max_output_tokens=65_536,
        supports_vision=True,
        supports_tool_use=True,
        supports_image_generation=False,
        supports_computer_use=False,
        input_cost_per_mtok=0.3,
        output_cost_per_mtok=2.5,
    ),
    TextModelInfo(
        model_id='gemini-flash-lite-latest',
        display_name='Gemini Flash-Lite Latest',
        description='Latest release of Gemini Flash-Lite',
        context_window=1_000_000,
        max_output_tokens=65_536,
        supports_vision=True,
        supports_tool_use=True,
        supports_image_generation=False,
        supports_computer_use=False,
        input_cost_per_mtok=0.1,
        output_cost_per_mtok=0.4,
    ),
    TextModelInfo(
        model_id='gemini-pro-latest',
        display_name='Gemini Pro Latest',
        description='Latest release of Gemini Pro',
        context_window=1_000_000,
        max_output_tokens=65_536,
        supports_vision=True,
        supports_tool_use=True,
        supports_image_generation=False,
        supports_computer_use=False,
        input_cost_per_mtok=1.25,
        output_cost_per_mtok=10.0,
    ),
    TextModelInfo(
        model_id='gemini-2.5-flash-lite',
        display_name='Gemini 2.5 Flash-Lite',
        description='Stable version of Gemini 2.5 Flash-Lite, released in July of 2025',
        context_window=1_000_000,
        max_output_tokens=65_536,
        supports_vision=True,
        supports_tool_use=True,
        supports_image_generation=False,
        supports_computer_use=False,
        input_cost_per_mtok=0.1,
        output_cost_per_mtok=0.4,
    ),
    ImageModelInfo(
        model_id='gemini-2.5-flash-image',
        display_name='Nano Banana',
        description='Gemini 2.5 Flash Preview Image',
        supported_sizes=['1024x1024'],
        supported_qualities=['standard'],
        max_images_per_request=1,
        cost_per_image=0.039,
    ),
    TextModelInfo(
        model_id='gemini-3-pro-preview',
        display_name='Gemini 3 Pro Preview',
        description='Gemini 3 Pro Preview',
        context_window=1_000_000,
        max_output_tokens=65_536,
        supports_vision=True,
        supports_tool_use=True,
        supports_image_generation=False,
        supports_computer_use=True,
        input_cost_per_mtok=2.0,
        output_cost_per_mtok=12.0,
    ),
    TextModelInfo(
        model_id='gemini-3-flash-preview',
        display_name='Gemini 3 Flash Preview',
        description='Gemini 3 Flash Preview',
        context_window=1_000_000,
        max_output_tokens=65_536,
        supports_vision=True,
        supports_tool_use=True,
        supports_image_generation=False,
        supports_computer_use=True,
        input_cost_per_mtok=0.5,
        output_cost_per_mtok=3.0,
    ),
    TextModelInfo(
        model_id='gemini-3.1-pro-preview',
        display_name='Gemini 3.1 Pro Preview',
        description='Gemini 3.1 Pro Preview',
        context_window=1_000_000,
        max_output_tokens=65_536,
        supports_vision=True,
        supports_tool_use=True,
        supports_image_generation=False,
        supports_computer_use=True,
        input_cost_per_mtok=2.0,
        output_cost_per_mtok=12.0,
    ),
    TextModelInfo(
        model_id='gemini-3.1-pro-preview-customtools',
        display_name='Gemini 3.1 Pro Preview Custom Tools',
        description='Gemini 3.1 Pro Preview optimized for custom tool usage',
        context_window=1_000_000,
        max_output_tokens=65_536,
        supports_vision=True,
        supports_tool_use=True,
        supports_image_generation=False,
        supports_computer_use=True,
        input_cost_per_mtok=2.0,
        output_cost_per_mtok=12.0,
    ),
    TextModelInfo(
        model_id='gemini-3.1-flash-lite-preview',
        display_name='Gemini 3.1 Flash Lite Preview',
        description='Gemini 3.1 Flash Lite Preview',
        context_window=1_000_000,
        max_output_tokens=65_536,
        supports_vision=True,
        supports_tool_use=True,
        supports_image_generation=False,
        supports_computer_use=False,
        input_cost_per_mtok=0.25,
        output_cost_per_mtok=1.5,
    ),
    TextModelInfo(
        model_id='gemini-3.1-flash-lite',
        display_name='Gemini 3.1 Flash Lite',
        description='Most cost-efficient Gemini, optimized for high-volume agentic tasks, translation, and simple data processing.',
        context_window=1_000_000,
        max_output_tokens=65_536,
        supports_vision=True,
        supports_tool_use=True,
        supports_image_generation=False,
        supports_computer_use=False,
        input_cost_per_mtok=0.25,
        output_cost_per_mtok=1.5,
    ),
    ImageModelInfo(
        model_id='gemini-3-pro-image-preview',
        display_name='Nano Banana Pro',
        description='Gemini 3 Pro Image Preview',
        supported_sizes=['1024x1024'],
        supported_qualities=['standard'],
        max_images_per_request=1,
        cost_per_image=0.134,  # 1K standard tier; 2K $0.134, 4K $0.24
    ),
    ImageModelInfo(
        model_id='gemini-3-pro-image',
        display_name='Nano Banana Pro',
        description='Gemini 3 Pro Image',
        supported_sizes=['1024x1024'],
        supported_qualities=['standard'],
        max_images_per_request=1,
        cost_per_image=0.134,  # 1K standard tier; 2K $0.134, 4K $0.24
    ),
    TextModelInfo(
        model_id='nano-banana-pro-preview',
        display_name='Nano Banana Pro',
        description='Gemini 3 Pro Image Preview',
        context_window=1_000_000,
        max_output_tokens=65_536,
        supports_vision=True,
        supports_tool_use=True,
        supports_image_generation=True,
        supports_computer_use=False,
        input_cost_per_mtok=2.0,
        output_cost_per_mtok=12.0,
    ),
    ImageModelInfo(
        model_id='gemini-3.1-flash-image-preview',
        display_name='Nano Banana 2',
        description='Gemini 3.1 Flash Image Preview.',
        supported_sizes=['1024x1024'],
        supported_qualities=['standard'],
        max_images_per_request=1,
        cost_per_image=0.067,  # 1K standard tier; 0.5K $0.045, 2K $0.101, 4K $0.151
    ),
    ImageModelInfo(
        model_id='gemini-3.1-flash-image',
        display_name='Nano Banana 2',
        description='Gemini 3.1 Flash Image.',
        supported_sizes=['1024x1024'],
        supported_qualities=['standard'],
        max_images_per_request=1,
        cost_per_image=0.067,  # 1K standard tier; 0.5K $0.045, 2K $0.101, 4K $0.151
    ),
    TextModelInfo(
        model_id='gemini-3.5-flash',
        display_name='Gemini 3.5 Flash',
        description='Most intelligent Flash model built for speed, combining frontier intelligence with superior search and grounding.',
        context_window=1_048_576,
        max_output_tokens=65_536,
        supports_vision=True,
        supports_tool_use=True,
        supports_image_generation=False,
        supports_computer_use=False,
        input_cost_per_mtok=1.5,
        output_cost_per_mtok=9.0,
    ),
    MusicModelInfo(
        model_id='lyria-3-clip-preview',
        display_name='Lyria 3 Clip Preview',
        description='Lyria 3 30s model Preview',
        cost_per_second=None,  # Google bills this line per song, not per second
        cost_per_song=0.04,
    ),
    MusicModelInfo(
        model_id='lyria-3-pro-preview',
        display_name='Lyria 3 Pro Preview',
        description='Lyria 3 Pro Preview',
        cost_per_second=None,  # Google bills this line per song, not per second
        cost_per_song=0.08,
    ),
    AudioTTSModelInfo(
        model_id='gemini-3.1-flash-tts-preview',
        display_name='Gemini 3.1 Flash TTS Preview',
        description='Gemini 3.1 Flash TTS Preview',
        supported_voices=['Zephyr', 'Puck', 'Charon', 'Kore', 'Fenrir', 'Leda', 'Orus', 'Aoede', 'Callirrhoe', 'Autonoe', 'Enceladus', 'Iapetus', 'Umbriel', 'Algieba', 'Despina', 'Erinome', 'Algenib', 'Rasalgethi', 'Laomedeia', 'Achernar', 'Alnilam', 'Schedar', 'Gacrux', 'Pulcherrima', 'Achird', 'Zubenelgenubi', 'Vindemiatrix', 'Sadachbia', 'Sadaltager', 'Sulafat'],
        supported_output_formats=['wav'],
        cost_per_mchars=None,
        input_cost_per_mtok=1.0,
        output_cost_per_mtok=20.0,
    ),
    TextModelInfo(
        model_id='gemini-robotics-er-1.5-preview',
        display_name='Gemini Robotics-ER 1.5 Preview',
        description='Gemini Robotics-ER 1.5 Preview',
        context_window=1_000_000,
        max_output_tokens=65_536,
        supports_vision=True,
        supports_tool_use=True,
        supports_image_generation=False,
        supports_computer_use=False,
        input_cost_per_mtok=1.25,
        output_cost_per_mtok=10.0,
    ),
    TextModelInfo(
        model_id='gemini-robotics-er-1.6-preview',
        display_name='Gemini Robotics-ER 1.6 Preview',
        description='Embodied reasoning thinking model for robotics: understands physical spaces and plans multi-step tasks for robotic agents, with instrument reading and improved spatial and physical reasoning. Text/image/video/audio input.',
        context_window=None,  # not published
        max_output_tokens=None,  # not published
        supports_vision=True,
        supports_tool_use=True,
        supports_image_generation=False,
        supports_computer_use=False,
        input_cost_per_mtok=1.0,  # text/image/video; $2.00 audio
        output_cost_per_mtok=5.0,
    ),
    TextModelInfo(
        model_id='gemini-2.5-computer-use-preview-10-2025',
        display_name='Gemini 2.5 Computer Use Preview 10-2025',
        description='Gemini 2.5 Computer Use Preview 10-2025',
        context_window=1_000_000,
        max_output_tokens=65_536,
        supports_vision=True,
        supports_tool_use=True,
        supports_image_generation=False,
        supports_computer_use=True,
        input_cost_per_mtok=1.25,
        output_cost_per_mtok=10.0,
    ),
    TextModelInfo(
        model_id='antigravity-preview-05-2026',
        display_name='Antigravity Agent Preview',
        description='Preview release of Antigravity Agent (05-2026)',
        context_window=None,
        max_output_tokens=None,
        supports_vision=False,
        supports_tool_use=False,
        supports_image_generation=False,
        supports_computer_use=False,
        input_cost_per_mtok=1.5,
        output_cost_per_mtok=9.0,
    ),
    TextModelInfo(
        model_id='deep-research-max-preview-04-2026',
        display_name='Deep Research Max Preview (Apr-21-2026)',
        description='Preview release (April 21st, 2026) of Deep Research Max',
        context_window=None,
        max_output_tokens=None,
        supports_vision=False,
        supports_tool_use=False,
        supports_image_generation=False,
        supports_computer_use=False,
        input_cost_per_mtok=None,  # TODO: add pricing
        output_cost_per_mtok=None,  # TODO: add pricing
    ),
    TextModelInfo(
        model_id='deep-research-preview-04-2026',
        display_name='Deep Research Preview (Apr-21-2026)',
        description='Preview release (April 21th, 2026) of Deep Research',
        context_window=None,
        max_output_tokens=None,
        supports_vision=False,
        supports_tool_use=False,
        supports_image_generation=False,
        supports_computer_use=False,
        input_cost_per_mtok=None,  # TODO: add pricing
        output_cost_per_mtok=None,  # TODO: add pricing
    ),
    TextModelInfo(
        model_id='deep-research-pro-preview-12-2025',
        display_name='Deep Research Pro Preview (Dec-12-2025)',
        description='Preview release (December 12th, 2025) of Deep Research Pro',
        context_window=1_000_000,
        max_output_tokens=65_536,
        supports_vision=False,
        supports_tool_use=True,
        supports_image_generation=False,
        supports_computer_use=False,
        input_cost_per_mtok=2.5,
        output_cost_per_mtok=15.0,
    ),
    EmbeddingModelInfo(
        model_id='gemini-embedding-001',
        display_name='Gemini Embedding 001',
        description='Obtain a distributed representation of a text.',
        dimensions=3_072,
        max_input_tokens=2_048,
        supports_multimodal=False,
        input_cost_per_mtok=0.15,
    ),
    EmbeddingModelInfo(
        model_id='gemini-embedding-2-preview',
        display_name='Gemini Embedding 2 Preview',
        description='Obtain a distributed representation of multimodal content.',
        dimensions=3_072,
        max_input_tokens=8_192,
        supports_multimodal=True,
        input_cost_per_mtok=0.2,
    ),
    EmbeddingModelInfo(
        model_id='gemini-embedding-2',
        display_name='Gemini Embedding 2',
        description='Multimodal embedding model mapping text, images, video, audio, and PDFs into a unified embedding space.',
        dimensions=3_072,
        max_input_tokens=8_192,
        supports_multimodal=True,
        input_cost_per_mtok=0.2,
    ),
    TextModelInfo(
        model_id='aqa',
        display_name='Model that performs Attributed Question Answering.',
        description='Model trained to return answers to questions that are grounded in provided sources, along with estimating answerable probability.',
        context_window=7_168,
        max_output_tokens=1_024,
        supports_vision=False,
        supports_tool_use=False,
        supports_image_generation=False,
        supports_computer_use=False,
        input_cost_per_mtok=0.0,
        output_cost_per_mtok=0.0,
    ),
    ImageModelInfo(
        model_id='imagen-4.0-generate-001',
        display_name='Imagen 4',
        description='Vertex served Imagen 4.0 model',
        supported_sizes=['1024x1024', '2048x2048'],
        supported_qualities=['standard'],
        max_images_per_request=4,
        cost_per_image=0.04,
    ),
    ImageModelInfo(
        model_id='imagen-4.0-ultra-generate-001',
        display_name='Imagen 4 Ultra',
        description='Vertex served Imagen 4.0 ultra model',
        supported_sizes=['1024x1024', '2048x2048'],
        supported_qualities=['standard'],
        max_images_per_request=4,
        cost_per_image=0.06,
    ),
    ImageModelInfo(
        model_id='imagen-4.0-fast-generate-001',
        display_name='Imagen 4 Fast',
        description='Vertex served Imagen 4.0 Fast model',
        supported_sizes=['1024x1024'],
        supported_qualities=['standard'],
        max_images_per_request=4,
        cost_per_image=0.02,
    ),
    VideoModelInfo(
        model_id='veo-2.0-generate-001',
        display_name='Veo 2',
        description='Vertex served Veo 2 model. Access to this model requires billing to be enabled on the associated Google Cloud Platform account. Please visit https://console.cloud.google.com/billing to enable it.',
        supported_resolutions=['720p', '1080p'],
        supports_audio=False,
        cost_per_second=0.35,
        cost_per_video=None,
    ),
    VideoModelInfo(
        model_id='veo-3.0-generate-001',
        display_name='Veo 3',
        description='Veo 3',
        supported_resolutions=['720p', '1080p'],
        supports_audio=True,
        cost_per_second=0.5,
        cost_per_video=None,
    ),
    VideoModelInfo(
        model_id='veo-3.0-fast-generate-001',
        display_name='Veo 3 fast',
        description='Veo 3 fast',
        supported_resolutions=['720p', '1080p'],
        supports_audio=True,
        cost_per_second=0.25,
        cost_per_video=None,
    ),
    VideoModelInfo(
        model_id='veo-3.1-generate-preview',
        display_name='Veo 3.1',
        description='Veo 3.1',
        supported_resolutions=['720p', '1080p'],
        supports_audio=True,
        cost_per_second=0.5,
        cost_per_video=None,
    ),
    VideoModelInfo(
        model_id='veo-3.1-fast-generate-preview',
        display_name='Veo 3.1 fast',
        description='Veo 3.1 fast',
        supported_resolutions=['720p', '1080p'],
        supports_audio=True,
        cost_per_second=0.25,
        cost_per_video=None,
    ),
    VideoModelInfo(
        model_id='veo-3.1-lite-generate-preview',
        display_name='Veo 3.1 lite',
        description='Veo 3.1 lite',
        supported_resolutions=[],
        supports_audio=False,
        cost_per_second=None,  # TODO: add pricing
        cost_per_video=None,  # TODO: add pricing
    ),
    TextModelInfo(
        model_id='gemini-2.5-flash-native-audio-latest',
        display_name='Gemini 2.5 Flash Native Audio Latest',
        description='Latest release of Gemini 2.5 Flash Native Audio',
        context_window=1_000_000,
        max_output_tokens=65_536,
        supports_vision=True,
        supports_tool_use=True,
        supports_image_generation=False,
        supports_computer_use=False,
        input_cost_per_mtok=0.3,
        output_cost_per_mtok=2.5,
    ),
    TextModelInfo(
        model_id='gemini-2.5-flash-native-audio-preview-09-2025',
        display_name='Gemini 2.5 Flash Native Audio Preview 09-2025',
        description='Gemini 2.5 Flash Native Audio Preview 09-2025',
        context_window=1_000_000,
        max_output_tokens=65_536,
        supports_vision=True,
        supports_tool_use=True,
        supports_image_generation=False,
        supports_computer_use=False,
        input_cost_per_mtok=0.3,
        output_cost_per_mtok=2.5,
    ),
    TextModelInfo(
        model_id='gemini-2.5-flash-native-audio-preview-12-2025',
        display_name='Gemini 2.5 Flash Native Audio Preview 12-2025',
        description='Gemini 2.5 Flash Native Audio Preview 12-2025',
        context_window=1_000_000,
        max_output_tokens=65_536,
        supports_vision=True,
        supports_tool_use=True,
        supports_image_generation=False,
        supports_computer_use=False,
        input_cost_per_mtok=0.3,
        output_cost_per_mtok=2.5,
    ),
    TextModelInfo(
        model_id='gemini-3.1-flash-live-preview',
        display_name='Gemini 3.1 Flash Live Preview',
        description='Low-latency audio-to-audio Live API model for real-time dialogue and voice-first applications, with acoustic nuance detection, numeric precision, and multimodal awareness. Supports grounding with Google Search.',
        context_window=None,  # not published for the Live API endpoint
        max_output_tokens=None,  # not published for the Live API endpoint
        supports_vision=True,
        supports_tool_use=True,
        supports_image_generation=False,
        supports_computer_use=False,
        input_cost_per_mtok=0.75,  # text; $3.00 audio, $1.00 image/video
        output_cost_per_mtok=4.5,  # text; $12.00 audio
    ),
    TextModelInfo(
        model_id='gemma-3-1b-it',
        display_name='Gemma 3 1B',
        description='Gemma 3 1B instruction-tuned open model',
        context_window=32_768,
        max_output_tokens=8_192,
        supports_vision=False,
        supports_tool_use=False,
        supports_image_generation=False,
        supports_computer_use=False,
        input_cost_per_mtok=0.0,
        output_cost_per_mtok=0.0,
    ),
    TextModelInfo(
        model_id='gemma-3-4b-it',
        display_name='Gemma 3 4B',
        description='Gemma 3 4B instruction-tuned open model with vision support',
        context_window=131_072,
        max_output_tokens=8_192,
        supports_vision=True,
        supports_tool_use=False,
        supports_image_generation=False,
        supports_computer_use=False,
        input_cost_per_mtok=0.0,
        output_cost_per_mtok=0.0,
    ),
    TextModelInfo(
        model_id='gemma-3-12b-it',
        display_name='Gemma 3 12B',
        description='Gemma 3 12B instruction-tuned open model with vision support',
        context_window=131_072,
        max_output_tokens=8_192,
        supports_vision=True,
        supports_tool_use=False,
        supports_image_generation=False,
        supports_computer_use=False,
        input_cost_per_mtok=0.0,
        output_cost_per_mtok=0.0,
    ),
    TextModelInfo(
        model_id='gemma-3-27b-it',
        display_name='Gemma 3 27B',
        description='Gemma 3 27B instruction-tuned open model with vision and tool use support',
        context_window=131_072,
        max_output_tokens=8_192,
        supports_vision=True,
        supports_tool_use=True,
        supports_image_generation=False,
        supports_computer_use=False,
        input_cost_per_mtok=0.0,
        output_cost_per_mtok=0.0,
    ),
    TextModelInfo(
        model_id='gemma-3n-e4b-it',
        display_name='Gemma 3n E4B',
        description='Gemma 3n E4B instruction-tuned open model optimized for on-device efficiency',
        context_window=131_072,
        max_output_tokens=8_192,
        supports_vision=False,
        supports_tool_use=False,
        supports_image_generation=False,
        supports_computer_use=False,
        input_cost_per_mtok=0.0,
        output_cost_per_mtok=0.0,
    ),
    TextModelInfo(
        model_id='gemma-3n-e2b-it',
        display_name='Gemma 3n E2B',
        description='Gemma 3n E2B instruction-tuned open model optimized for on-device efficiency',
        context_window=131_072,
        max_output_tokens=8_192,
        supports_vision=False,
        supports_tool_use=False,
        supports_image_generation=False,
        supports_computer_use=False,
        input_cost_per_mtok=0.0,
        output_cost_per_mtok=0.0,
    ),
    TextModelInfo(
        model_id='gemini-2.5-flash-lite-preview-09-2025',
        display_name='Gemini 2.5 Flash-Lite Preview Sep 2025',
        description='Preview release (September 25th, 2025) of Gemini 2.5 Flash-Lite',
        context_window=1_000_000,
        max_output_tokens=65_536,
        supports_vision=True,
        supports_tool_use=True,
        supports_image_generation=False,
        supports_computer_use=False,
        input_cost_per_mtok=0.1,
        output_cost_per_mtok=0.4,
    ),
    EmbeddingModelInfo(
        model_id='multimodalembedding',
        display_name='Multimodal Embedding',
        description='Embeddings for text ($0.0002/1K chars), image ($0.0001/image), and video ($0.0005-$0.002/sec)',
        dimensions=1_408,
        max_input_tokens=None,
        supports_multimodal=True,
        input_cost_per_mtok=0.8,
    ),
    EmbeddingModelInfo(
        model_id='multilingual-e5-small',
        display_name='Multilingual E5 Small',
        description='Open-source multilingual text embedding model (small)',
        dimensions=384,
        max_input_tokens=512,
        supports_multimodal=False,
        input_cost_per_mtok=0.015,
    ),
    EmbeddingModelInfo(
        model_id='multilingual-e5-large',
        display_name='Multilingual E5 Large',
        description='Open-source multilingual text embedding model (large)',
        dimensions=1_024,
        max_input_tokens=512,
        supports_multimodal=False,
        input_cost_per_mtok=0.025,
    ),
    MusicModelInfo(
        model_id='lyria-4',
        display_name='Lyria 4',
        description='Music generation and editing model: 48 kHz stereo songs (~45 s to 5 min, MP3 or WAV) with a song plan and lyrics. Accepts instrumental audio references; supports multi-turn and single-stem edits. Paid tier only, billed per request including each edit turn. Requires API version v1beta.',
        cost_per_second=None,  # Google bills this line per song, not per second
        cost_per_song=0.1,
    ),
    MusicModelInfo(
        model_id='lyria-3.5',
        display_name='Lyria 3.5',
        description='Music Generation model',
        cost_per_second=None,  # Google bills this line per song, not per second
        cost_per_song=0.08,
    ),
    MusicModelInfo(
        model_id='lyria-2',
        display_name='Lyria 2',
        description='High-quality instrumental music generation from text prompts',
        cost_per_second=0.002,
        cost_per_song=None,
    ),
    VideoModelInfo(
        model_id='veo-3.1',
        display_name='Veo 3.1',
        description='High-quality video generation with optional synchronized audio',
        supported_resolutions=['720p', '1080p', '4k'],
        supports_audio=True,
        cost_per_second=0.4,
        cost_per_video=None,
    ),
    VideoModelInfo(
        model_id='veo-3.1-fast',
        display_name='Veo 3.1 Fast',
        description='Faster video generation with optional synchronized audio',
        supported_resolutions=['720p', '1080p', '4k'],
        supports_audio=True,
        cost_per_second=0.15,
        cost_per_video=None,
    ),
    VideoModelInfo(
        model_id='veo-3',
        display_name='Veo 3',
        description='Video generation with synchronized speech and sound effects',
        supported_resolutions=['720p', '1080p'],
        supports_audio=True,
        cost_per_second=0.4,
        cost_per_video=None,
    ),
    VideoModelInfo(
        model_id='veo-3-fast',
        display_name='Veo 3 Fast',
        description='Faster video generation with synchronized audio',
        supported_resolutions=['720p', '1080p'],
        supports_audio=True,
        cost_per_second=0.15,
        cost_per_video=None,
    ),
    VideoModelInfo(
        model_id='veo-2',
        display_name='Veo 2',
        description='Video generation with advanced controls and frame interpolation',
        supported_resolutions=['720p'],
        supports_audio=False,
        cost_per_second=0.5,
        cost_per_video=None,
    ),
    ImageModelInfo(
        model_id='gemini-3.1-flash-lite-image',
        display_name='Nano Banana 2 Lite',
        description='Gemini 3.1 Flash Lite Image.',
        supported_sizes=[],
        supported_qualities=[],
        max_images_per_request=None,
        cost_per_image=0.0336,
    ),
    TextModelInfo(
        model_id='gemini-omni-flash-preview',
        display_name='Gemini Omni Flash Preview',
        description='Fast conversational video generation and editing: turns text and images into video and refines results through natural language. Paid tier only. Billed per token rather than per clip, so it is curated as a text model; video output is 5,792 tokens per second of 720p (~$0.10/sec). Shut down per the Gemini Omni Flash model card (November 2026); use gemini-omni-1.2-flash.',
        context_window=None,  # not published
        max_output_tokens=None,  # not published
        supports_vision=True,
        supports_tool_use=False,
        supports_image_generation=False,
        supports_computer_use=False,
        input_cost_per_mtok=1.5,  # text/image/video/audio
        output_cost_per_mtok=9.0,  # text; $17.50 video (~$0.10/sec of 720p)
    ),
    TextModelInfo(
        model_id='gemini-3.5-flash-lite',
        display_name='Gemini 3.5 Flash Lite',
        description='Fastest, most cost-effective 3.5 model for high-throughput execution, with frontier-class performance at a fraction of the cost.',
        context_window=1_048_576,
        max_output_tokens=65_536,
        supports_vision=True,
        supports_tool_use=True,
        supports_image_generation=False,
        supports_computer_use=False,
        input_cost_per_mtok=0.3,
        output_cost_per_mtok=2.5,
    ),
    TextModelInfo(
        model_id='gemini-3.6-flash',
        display_name='Gemini 3.6 Flash',
        description='Latest Flash model, balancing speed with intelligence for strong performance on agentic and multimodal tasks.',
        context_window=1_048_576,
        max_output_tokens=65_536,
        supports_vision=True,
        supports_tool_use=True,
        supports_image_generation=False,
        supports_computer_use=False,
        input_cost_per_mtok=1.5,
        output_cost_per_mtok=7.5,
    ),
    TextModelInfo(
        model_id='gemini-robotics-er-2-preview',
        display_name='Gemini Robotics-ER 2 Preview',
        description='Embodied Reasoning 2: vision-language model for robotics — advanced spatial reasoning, video progress understanding, multi-robot collaboration, and agentic orchestration of robot tool calls. Text/image/video/audio input. Thinking via thinkingLevel.',
        context_window=131_072,
        max_output_tokens=65_536,
        supports_vision=True,
        supports_tool_use=True,
        supports_image_generation=False,
        supports_computer_use=False,
        input_cost_per_mtok=2.0,
        output_cost_per_mtok=10.0,
    ),
    TextModelInfo(
        model_id='gemini-robotics-er-2-streaming-preview',
        display_name='Gemini Robotics-ER 2 Streaming Preview',
        description='Embodied Reasoning 2 endpoint optimized for real-time text streaming over the Live API: bidirectional WebSocket sessions with blocking function calling, for reactive robot agents. Text/image/video/audio input, text output. Not available on ER 1.6 or the standard ER 2 endpoint.',
        context_window=None,  # not published for the Live API endpoint
        max_output_tokens=None,  # not published for the Live API endpoint
        supports_vision=True,
        supports_tool_use=True,
        supports_image_generation=False,
        supports_computer_use=False,
        input_cost_per_mtok=2.0,
        output_cost_per_mtok=10.0,
    ),
    TextModelInfo(
        model_id='gemini-3.5-live-translate-preview',
        display_name='Gemini 3.5 Live Translate Preview',
        description='Low-latency real-time speech-to-speech translation across 70+ languages over the Live API. Continuous stream processing rather than turn-based; audio input only, and no tool use or system instructions. Configured via target_language_code.',
        context_window=None,  # not published for the Live API endpoint
        max_output_tokens=None,  # not published for the Live API endpoint
        supports_vision=False,
        supports_tool_use=False,  # Live Translate supports translation only
        supports_image_generation=False,
        supports_computer_use=False,
        input_cost_per_mtok=3.5,  # audio; ~$0.0053/min at 25 tokens/sec
        output_cost_per_mtok=21.0,  # audio; ~$0.0315/min at 25 tokens/sec
    ),
    VideoModelInfo(
        model_id='gemini-omni-1.1-flash',
        display_name='Gemini Omni 1.1 Flash',
        description='Previous-generation video generation and conversational video editing model, superseded by gemini-omni-1.2-flash: from 2026-12-03 its requests route to 1.2 automatically and are billed at 1.2 rates. Paid tier only. Billed on total output token consumption at 5,792 tokens per second of 720p video ($17.50/Mtok video output), giving the effective per-second rate recorded here; text output is billed separately at $9.00/Mtok and all input at $1.50/Mtok. Native audio output is not documented for this model (its model card lists video-only output), so supports_audio is recorded conservatively as False.',
        supported_resolutions=['720p'],
        supports_audio=False,
        cost_per_second=0.1,
        cost_per_video=None,
    ),
    AudioTranscriptionModelInfo(
        model_id='gemini-3.5-transcribe',
        display_name='Gemini 3.5 Transcribe',
        description="Speech-to-text model with automatic language detection, speaker diarization, word-level timestamps, and custom vocabulary biasing. Paid tier is $2.00/Mtok audio input and $12.00/Mtok text output; the per-minute rate recorded here is Google's blended estimate at 25 audio tokens/sec in and 175 text tokens/min out. Free of charge on the free tier.",
        supported_input_formats=[],
        max_file_size_mb=None,
        cost_per_minute=0.005,
    ),
    AudioTranscriptionModelInfo(
        model_id='gemini-3.5-transcribe-live',
        display_name='Gemini 3.5 Transcribe Live',
        description="Low-latency, real-time speech-to-text for bidirectional streaming audio over WebSockets. Paid tier is $3.50/Mtok audio input and $21.00/Mtok text output; the per-minute rate recorded here is Google's blended estimate at 25 audio tokens/sec in and 175 text tokens/min out. Free of charge on the free tier.",
        supported_input_formats=[],
        max_file_size_mb=None,
        cost_per_minute=0.009,
    ),
    TextModelInfo(
        model_id='antigravity-preview-09-2026',
        display_name='Antigravity Agent Preview',
        description='Preview release of Antigravity Agent (09-2026)',
        context_window=131_072,
        max_output_tokens=65_536,
        supports_vision=False,
        supports_tool_use=False,
        supports_image_generation=False,
        supports_computer_use=False,
        input_cost_per_mtok=None,  # TODO: add pricing
        output_cost_per_mtok=None,  # TODO: add pricing
    ),
    AudioTTSModelInfo(
        model_id='gemini-3.8-flash-tts',
        display_name='Gemini 3.8 Flash TTS',
        description='Gemini 3.8 Flash TTS',
        supported_voices=['Zephyr', 'Puck', 'Charon', 'Kore', 'Fenrir', 'Leda', 'Orus', 'Aoede', 'Callirrhoe', 'Autonoe', 'Enceladus', 'Iapetus', 'Umbriel', 'Algieba', 'Despina', 'Erinome', 'Algenib', 'Rasalgethi', 'Laomedeia', 'Achernar', 'Alnilam', 'Schedar', 'Gacrux', 'Pulcherrima', 'Achird', 'Zubenelgenubi', 'Vindemiatrix', 'Sadachbia', 'Sadaltager', 'Sulafat'],
        supported_output_formats=['wav'],
        cost_per_mchars=None,
        input_cost_per_mtok=0.5,  # introductory; $1.00 from 2027-01-01
        output_cost_per_mtok=9.0,  # introductory; $18.00 from 2027-01-01
    ),
    AudioTTSModelInfo(
        model_id='gemini-3.8-flash-lite-tts',
        display_name='Gemini 3.8 Flash Lite TTS',
        description='Gemini 3.8 Flash Lite TTS',
        supported_voices=['Zephyr', 'Puck', 'Charon', 'Kore', 'Fenrir', 'Leda', 'Orus', 'Aoede', 'Callirrhoe', 'Autonoe', 'Enceladus', 'Iapetus', 'Umbriel', 'Algieba', 'Despina', 'Erinome', 'Algenib', 'Rasalgethi', 'Laomedeia', 'Achernar', 'Alnilam', 'Schedar', 'Gacrux', 'Pulcherrima', 'Achird', 'Zubenelgenubi', 'Vindemiatrix', 'Sadachbia', 'Sadaltager', 'Sulafat'],
        supported_output_formats=['wav'],
        cost_per_mchars=None,
        input_cost_per_mtok=0.5,  # introductory; $1.00 from 2027-01-01
        output_cost_per_mtok=6.0,  # introductory; $12.00 from 2027-01-01
    ),
    TextModelInfo(
        model_id='antigravity-preview-latest',
        display_name='Antigravity Agent Preview Latest',
        description='Latest preview release of Antigravity Agent',
        context_window=1_048_576,
        max_output_tokens=65_536,
        supports_vision=False,
        supports_tool_use=False,
        supports_image_generation=False,
        supports_computer_use=False,
        input_cost_per_mtok=None,  # TODO: add pricing
        output_cost_per_mtok=None,  # TODO: add pricing
    ),
    ImageModelInfo(
        model_id='gemini-nano-banana-2.1',
        display_name='Nano Banana 2.1',
        description='Update to Nano Banana 2 (Gemini 3.1 Flash Image) for high-efficiency image generation and conversational editing, with better visual quality, multi-turn character consistency, text rendering, and search-grounded generation at 1K, 2K, and 4K. Paid tier only. Billed per token: $1.50/Mtok input, $7.50/Mtok text and thinking output, $30/Mtok image output (1,120 tokens per 1K image).',
        supported_sizes=[],
        supported_qualities=[],
        max_images_per_request=None,
        cost_per_image=0.0336,  # 1K standard tier; 2K $0.0504, 4K $0.113
    ),
    ImageModelInfo(
        model_id='gemini-nano-banana-3',
        display_name='Nano Banana 3',
        description='Image generation and conversational editing model with native alpha transparency (RGBA PNG), layer decomposition into 3-6 full-canvas raster layers, object segmentation, layered SVG output, hard binary-mask editing, direct upscaling, search-grounded generation, and configurable thinking (minimal, medium default, high) at 1K, 2K, 4K, and 8K. Paid tier only. Billed per token: $1.50/Mtok input, $7.50/Mtok text and thinking output, $30/Mtok image output.',
        supported_sizes=[],
        supported_qualities=[],
        max_images_per_request=None,
        cost_per_image=0.0336,  # 1K standard tier; 2K $0.0504, 4K $0.113, 8K $0.3402
    ),
    VideoModelInfo(
        model_id='gemini-omni-1.2-flash',
        display_name='Gemini Omni 1.2 Flash',
        description='Video generation and conversational video editing with native synchronized audio, GA on the paid tier only (stable, November 2026). Text, image, and video input; 3-15 s clips at 24 fps in 16:9 or 9:16 (first/last-frame interpolation and per-turn extension 3-10 s, extensions up to 30 s total); up to 3 videos per prompt. Billed on output tokens at 5,792 tokens per second of 720p video ($12.00/Mtok video output, about $0.07/s, the rate recorded here); 360p is 1,931 tokens/s (~$0.023/s), upscaled 1080p 8,688 tokens/s (~$0.104/s) and upscaled 4K 17,376 tokens/s (~$0.209/s). Text output $9.00/Mtok; all input $1.50/Mtok. Replaces Gemini Omni 1.1 Flash, whose requests route here from 2026-12-03.',
        supported_resolutions=['360p', '720p', '1080p', '4k'],
        supports_audio=True,
        cost_per_second=0.07,
        cost_per_video=None,
    ),
    AudioTranscriptionModelInfo(
        model_id='gemini-transcribe-1',
        display_name='Gemini Transcribe 1',
        description="Speech-to-text model for pre-recorded audio up to 8 hours per request, with automatic language detection and code-switching across up to 93 languages, word-level timestamps, speaker diarization (up to 8 speakers, on recordings up to 15 minutes), custom vocabulary biasing (up to 1,000 terms), and Smart transcription with voice editing. Drop-in upgrade from Gemini 3.5 Transcribe. Paid tier is $1.25/Mtok audio input and $7.50/Mtok text output; the per-minute rate recorded here is Google's blended estimate at 25 audio tokens/sec in and 175 text tokens/min out. Free of charge on the free tier.",
        supported_input_formats=[],
        max_file_size_mb=None,
        cost_per_minute=0.0032,
    ),
    AudioTranscriptionModelInfo(
        model_id='gemini-transcribe-live-1',
        display_name='Gemini Transcribe Live 1',
        description="Real-time streaming speech-to-text over the Gemini Live API, with interim and finalized transcripts, automatic language detection and code-switching across 88 languages, raw 16-bit PCM input at 8 kHz or 16 kHz (telephony audio included), background noise filtering, custom vocabulary biasing (up to 1,000 terms), and Smart transcription with multi-turn voice editing. Sessions last up to 10 minutes; reconnect for longer streams. Drop-in upgrade from Gemini 3.5 Transcribe Live. Paid tier is $2.50/Mtok audio input and $15.00/Mtok text output; the per-minute rate recorded here is Google's blended estimate at 25 audio tokens/sec in and 175 text tokens/min out. Free of charge on the free tier.",
        supported_input_formats=[],
        max_file_size_mb=None,
        cost_per_minute=0.0064,
    ),
    TextModelInfo(
        model_id='gemini-helium',
        display_name='Gemini Helium',
        description='Gemini Helium',
        context_window=1_048_576,
        max_output_tokens=65_536,
        supports_vision=False,
        supports_tool_use=False,
        supports_image_generation=False,
        supports_computer_use=False,
        input_cost_per_mtok=None,  # TODO: add pricing
        output_cost_per_mtok=None,  # TODO: add pricing
    ),
    TextModelInfo(
        model_id='gemini-4-helium',
        display_name='Gemini 4 Helium',
        description='Gemini 4 Helium',
        context_window=1_048_576,
        max_output_tokens=65_536,
        supports_vision=False,
        supports_tool_use=False,
        supports_image_generation=False,
        supports_computer_use=False,
        input_cost_per_mtok=None,  # TODO: add pricing
        output_cost_per_mtok=None,  # TODO: add pricing
    ),
]


class GeminiProvider(Provider):
    """Google Gemini provider."""

    def get_static_info(self) -> ProviderInfo:
        return ProviderInfo(
            name="Google (Gemini)",
            api_base_url="https://generativelanguage.googleapis.com",
            api_version="v1beta",
            auth_env_var="GEMINI_API_KEY",
            auth_header="x-goog-api-key",
            sdk_packages={
                "python": "google-genai",
                "typescript": "@google/genai",
                "javascript": "@google/genai",
                "java": "com.google.genai:google-genai",
            },
            sdk_installs={
                "python": "pip install google-genai",
                "typescript": "npm install @google/genai",
                "javascript": "npm install @google/genai",
                "java": "Maven/Gradle: com.google.genai:google-genai",
                "cpp": "No official SDK — use REST API via libcurl",
            },
            models=list(_STATIC_MODELS),
            documentation_url="https://ai.google.dev/gemini-api/docs",
            rate_limits_url="https://ai.google.dev/gemini-api/docs/rate-limits",
        )

    @staticmethod
    def _model_class_for_id(model_id: str):
        if model_id.startswith("imagen-"):
            return ImageModelInfo
        elif ("image" in model_id or "nano-banana" in model_id) and model_id.startswith("gemini-"):
            return ImageModelInfo
        elif model_id.startswith("gemini-embedding") or model_id.startswith("text-embedding"):
            return EmbeddingModelInfo
        elif "tts" in model_id:
            return AudioTTSModelInfo
        elif "transcribe" in model_id:
            return AudioTranscriptionModelInfo
        elif model_id.startswith("gemini-omni-"):
            return VideoModelInfo
        elif model_id.startswith("lyria"):
            return MusicModelInfo
        elif model_id.startswith("veo-"):
            return VideoModelInfo
        return TextModelInfo

    def fetch_live_models(self) -> ProviderInfo:
        """Fetch models from the Gemini API, fall back to static."""
        info = self.get_static_info()
        api_key = os.environ.get("GEMINI_API_KEY")
        if not api_key:
            return info

        try:
            url = (
                f"{info.api_base_url}/{info.api_version}/models"
                f"?key={api_key}"
            )
            req = urllib.request.Request(url)
            with urllib.request.urlopen(req, timeout=10) as resp:
                data = json.loads(resp.read())

            live_models: list[ModelInfo] = []
            for m in data.get("models", []):
                model_id = m.get("name", "").removeprefix("models/")
                if not model_id:
                    continue
                model_cls = self._model_class_for_id(model_id)
                kwargs = {
                    "model_id": model_id,
                    "display_name": m.get("displayName", model_id),
                    "description": m.get("description", ""),
                }
                # /v1beta/models publishes token limits; carry them through so
                # auto-added models don't land with context_window=None. Only
                # TextModelInfo has these fields, and the API omits them for
                # some endpoints (Live API, robotics), so both are guarded.
                if model_cls is TextModelInfo:
                    for api_key_name, field in (
                        ("inputTokenLimit", "context_window"),
                        ("outputTokenLimit", "max_output_tokens"),
                    ):
                        value = m.get(api_key_name)
                        if isinstance(value, int) and value > 0:
                            kwargs[field] = value
                live_models.append(model_cls(**kwargs))
            if live_models:
                info.models = live_models
        except (urllib.error.URLError, json.JSONDecodeError, KeyError, OSError) as exc:
            self._note_fetch_failure(exc)  # report-only; fall back to static

        return info

    def _get_model_type(self, model_id: str) -> ModelType:
        for m in _STATIC_MODELS:
            if m.model_id == model_id:
                return m.model_type
        return ModelType.TEXT

    def get_connection_snippet(
        self, model_id: str | None = None, language: str = "python"
    ) -> str:
        model = model_id or _STATIC_MODELS[0].model_id
        mtype = self._get_model_type(model)
        if mtype == ModelType.IMAGE:
            if model.startswith("gemini-"):
                return self._gemini_image_snippet(model, language)
            return self._image_snippet(model, language)
        elif mtype == ModelType.AUDIO_TTS:
            return self._tts_snippet(model, language)
        elif mtype == ModelType.EMBEDDING:
            return self._embedding_snippet(model, language)
        elif mtype == ModelType.MUSIC:
            return self._music_snippet(model, language)
        elif mtype == ModelType.VIDEO:
            return self._video_snippet(model, language)
        elif mtype == ModelType.AUDIO_TRANSCRIPTION and "live" in model:
            return self._live_transcribe_snippet(model, language)
        if "native-audio" in model:
            return self._live_audio_snippet(model, language)
        if "deep-research" in model:
            return self._deep_research_snippet(model, language)
        if "robotics" in model:
            return self._robotics_snippet(model, language)
        return self._text_snippet(model, language)

    def _text_snippet(self, model: str, language: str) -> str:
        snippets = {
            "python": (
                'from google import genai\n\n'
                'client = genai.Client()  # uses GEMINI_API_KEY env var\n\n'
                'response = client.models.generate_content(\n'
                f'    model="{model}",\n'
                '    contents="Hello!",\n'
                ')\n'
                'print(response.text)\n'
            ),
            "typescript": (
                'import { GoogleGenAI } from "@google/genai";\n\n'
                'const ai = new GoogleGenAI({ apiKey: process.env.GEMINI_API_KEY! });\n\n'
                'const response = await ai.models.generateContent({\n'
                f'  model: "{model}",\n'
                '  contents: "Hello!",\n'
                '});\n'
                'console.log(response.text);\n'
            ),
            "javascript": (
                'const { GoogleGenAI } = require("@google/genai");\n\n'
                'const ai = new GoogleGenAI({ apiKey: process.env.GEMINI_API_KEY });\n\n'
                'const response = await ai.models.generateContent({\n'
                f'  model: "{model}",\n'
                '  contents: "Hello!",\n'
                '});\n'
                'console.log(response.text);\n'
            ),
            "java": (
                'import com.google.genai.Client;\n'
                'import com.google.genai.types.GenerateContentResponse;\n\n'
                '// Uses GEMINI_API_KEY env var\n'
                'Client client = Client.builder().build();\n\n'
                'GenerateContentResponse response = client.models.generateContent(\n'
                f'    "{model}",\n'
                '    "Hello!"\n'
                ');\n'
                'System.out.println(response.text());\n'
            ),
            "cpp": (
                '#include <iostream>\n'
                '#include <string>\n'
                '#include <curl/curl.h>\n'
                '#include <nlohmann/json.hpp>\n\n'
                'using json = nlohmann::json;\n\n'
                'static size_t WriteCallback(void* contents, size_t size,\n'
                '                            size_t nmemb, std::string* out) {\n'
                '    out->append((char*)contents, size * nmemb);\n'
                '    return size * nmemb;\n'
                '}\n\n'
                'int main() {\n'
                '    const char* api_key = std::getenv("GEMINI_API_KEY");\n'
                '    CURL* curl = curl_easy_init();\n\n'
                '    json body = {\n'
                '        {"contents", {{{"parts", {{{"text", "Hello!"}}}}}}}}\n'
                '    };\n\n'
                '    std::string url =\n'
                '        "https://generativelanguage.googleapis.com/v1beta/models/"\n'
                f'        "{model}:generateContent?key=" + std::string(api_key);\n\n'
                '    struct curl_slist* headers = nullptr;\n'
                '    headers = curl_slist_append(headers, "Content-Type: application/json");\n\n'
                '    std::string response;\n'
                '    std::string payload = body.dump();\n'
                '    curl_easy_setopt(curl, CURLOPT_URL, url.c_str());\n'
                '    curl_easy_setopt(curl, CURLOPT_HTTPHEADER, headers);\n'
                '    curl_easy_setopt(curl, CURLOPT_POSTFIELDS, payload.c_str());\n'
                '    curl_easy_setopt(curl, CURLOPT_WRITEFUNCTION, WriteCallback);\n'
                '    curl_easy_setopt(curl, CURLOPT_WRITEDATA, &response);\n\n'
                '    curl_easy_perform(curl);\n'
                '    curl_easy_cleanup(curl);\n'
                '    curl_slist_free_all(headers);\n\n'
                '    auto result = json::parse(response);\n'
                '    std::cout << result["candidates"][0]["content"]["parts"][0]["text"]\n'
                '              .get<std::string>() << std::endl;\n'
                '    return 0;\n'
                '}\n'
            ),
        }
        return snippets.get(language, snippets["python"])

    def _live_audio_snippet(self, model: str, language: str) -> str:
        snippets = {
            "python": (
                'import asyncio\n'
                'from google import genai\n'
                'from google.genai import types\n\n'
                'client = genai.Client()  # uses GEMINI_API_KEY env var\n\n'
                'async def main():\n'
                '    async with client.aio.live.connect(\n'
                f'        model="{model}",\n'
                '        config=types.LiveConnectConfig(\n'
                '            response_modalities=["AUDIO"],\n'
                '        ),\n'
                '    ) as session:\n'
                '        await session.send("Hello, how are you?", end_of_turn=True)\n\n'
                '        async for response in session.receive():\n'
                '            if response.data:\n'
                '                # response.data contains raw audio bytes\n'
                '                print(f"Received {len(response.data)} audio bytes")\n\n'
                'asyncio.run(main())\n'
            ),
            "typescript": (
                'import { GoogleGenAI } from "@google/genai";\n\n'
                'const ai = new GoogleGenAI({ apiKey: process.env.GEMINI_API_KEY! });\n\n'
                'const session = await ai.live.connect({\n'
                f'  model: "{model}",\n'
                '  config: { responseModalities: ["AUDIO"] },\n'
                '});\n\n'
                'session.send("Hello, how are you?", { endOfTurn: true });\n\n'
                'for await (const response of session) {\n'
                '  if (response.data) {\n'
                '    console.log(`Received ${response.data.length} audio bytes`);\n'
                '  }\n'
                '}\n'
                'session.close();\n'
            ),
            "javascript": (
                'const { GoogleGenAI } = require("@google/genai");\n\n'
                'const ai = new GoogleGenAI({ apiKey: process.env.GEMINI_API_KEY });\n\n'
                'const session = await ai.live.connect({\n'
                f'  model: "{model}",\n'
                '  config: { responseModalities: ["AUDIO"] },\n'
                '});\n\n'
                'session.send("Hello, how are you?", { endOfTurn: true });\n\n'
                'for await (const response of session) {\n'
                '  if (response.data) {\n'
                '    console.log(`Received ${response.data.length} audio bytes`);\n'
                '  }\n'
                '}\n'
                'session.close();\n'
            ),
            "java": (
                'import com.google.genai.Client;\n'
                'import com.google.genai.types.LiveConnectConfig;\n'
                'import com.google.genai.types.LiveSession;\n\n'
                '// Uses GEMINI_API_KEY env var\n'
                'Client client = Client.builder().build();\n\n'
                'LiveSession session = client.live.connect(\n'
                f'    "{model}",\n'
                '    LiveConnectConfig.builder()\n'
                '        .responseModalities(java.util.List.of("AUDIO"))\n'
                '        .build()\n'
                ');\n\n'
                'session.send("Hello, how are you?");\n'
                'System.out.println("Audio session established");\n'
                'session.close();\n'
            ),
            "cpp": (
                '#include <iostream>\n'
                '#include <string>\n'
                '#include <curl/curl.h>\n'
                '#include <nlohmann/json.hpp>\n\n'
                'using json = nlohmann::json;\n\n'
                '// The Live API uses WebSockets for real-time streaming.\n'
                '// For C++ you need a WebSocket library (e.g., libwebsockets, Boost.Beast).\n'
                '// Below is a simplified outline.\n\n'
                'int main() {\n'
                '    const char* api_key = std::getenv("GEMINI_API_KEY");\n\n'
                '    // WebSocket URL for the Live API\n'
                '    std::string ws_url =\n'
                '        "wss://generativelanguage.googleapis.com/ws/google.ai.generativelanguage"\n'
                f'        ".v1beta.GenerativeService.BidiGenerateContent?key=" +\n'
                '        std::string(api_key);\n\n'
                '    // Setup message to send after WebSocket connection\n'
                '    json setup = {\n'
                '        {"setup", {\n'
                f'            {{"model", "models/{model}"}},\n'
                '            {"generationConfig", {{"responseModalities", {"AUDIO"}}}}\n'
                '        }}\n'
                '    };\n\n'
                '    std::cout << "Connect to: " << ws_url << std::endl;\n'
                '    std::cout << "Send setup: " << setup.dump(2) << std::endl;\n'
                '    return 0;\n'
                '}\n'
            ),
        }
        return snippets.get(language, snippets["python"])

    def _live_transcribe_snippet(self, model: str, language: str) -> str:
        """Streaming speech-to-text over the Live API (``-live`` transcription models).

        Follows Google's Live transcription guide: TEXT response modality plus
        ``input_audio_transcription``, raw 16-bit PCM streamed in 100 ms chunks,
        and ``audio_stream_end`` to finalize the last turn. Python, TypeScript and
        JavaScript use the Gen AI SDK, as does Java; C++ speaks the documented
        WebSocket protocol directly through libcurl's WebSocket API.
        """
        snippets = {
            "python": (
                'import asyncio\n'
                'from google import genai\n'
                'from google.genai import types\n\n'
                '# Uses GEMINI_API_KEY env var\n'
                'client = genai.Client(http_options={"api_version": "v1beta"})\n\n'
                'CHUNK_BYTES = 3200  # 100 ms of 16 kHz, 16-bit mono PCM\n\n'
                'config = types.LiveConnectConfig(\n'
                '    response_modalities=["TEXT"],\n'
                '    input_audio_transcription=types.AudioTranscriptionConfig(\n'
                '        language_codes=[],  # automatic language detection\n'
                '    ),\n'
                ')\n\n'
                'async def stream_audio(session, path):\n'
                '    # Raw 16-bit little-endian PCM, 16 kHz, mono\n'
                '    with open(path, "rb") as f:\n'
                '        while chunk := f.read(CHUNK_BYTES):\n'
                '            await session.send_realtime_input(\n'
                '                audio=types.Blob(data=chunk, mime_type="audio/pcm;rate=16000")\n'
                '            )\n'
                '            await asyncio.sleep(0.1)  # stream in real time\n'
                '    # Finalizes the current turn so the last transcript arrives promptly\n'
                '    await session.send_realtime_input(audio_stream_end=True)\n\n'
                'async def print_transcripts(session):\n'
                '    while True:  # receive() ends after each turn, so keep reading\n'
                '        async for response in session.receive():\n'
                '            content = response.server_content\n'
                '            if not content:\n'
                '                continue\n'
                '            if content.interim_input_transcription:\n'
                '                print("[Interim]", content.interim_input_transcription.text)\n'
                '            if content.input_transcription:\n'
                '                print("[Final]", content.input_transcription.text)\n\n'
                'async def main():\n'
                '    async with client.aio.live.connect(\n'
                f'        model="{model}", config=config\n'
                '    ) as session:\n'
                '        receiver = asyncio.create_task(print_transcripts(session))\n'
                '        await stream_audio(session, "audio.pcm")\n'
                '        await asyncio.sleep(5)  # let the last transcript arrive\n'
                '        receiver.cancel()\n\n'
                'asyncio.run(main())\n'
            ),
            "typescript": (
                'import { GoogleGenAI, Modality } from "@google/genai";\n'
                'import { readFileSync } from "node:fs";\n\n'
                'const ai = new GoogleGenAI({\n'
                '  apiKey: process.env.GEMINI_API_KEY!,\n'
                '  httpOptions: { apiVersion: "v1beta" },\n'
                '});\n\n'
                'const CHUNK_BYTES = 3200; // 100 ms of 16 kHz, 16-bit mono PCM\n'
                'const sleep = (ms: number) => new Promise((resolve) => setTimeout(resolve, ms));\n\n'
                'const session = await ai.live.connect({\n'
                f'  model: "{model}",\n'
                '  config: {\n'
                '    responseModalities: [Modality.TEXT],\n'
                '    inputAudioTranscription: { languageCodes: [] }, // automatic language detection\n'
                '  },\n'
                '  callbacks: {\n'
                '    onmessage: (message) => {\n'
                '      const content = message.serverContent;\n'
                '      if (content?.interimInputTranscription) {\n'
                '        console.log("[Interim]", content.interimInputTranscription.text);\n'
                '      }\n'
                '      if (content?.inputTranscription) {\n'
                '        console.log("[Final]", content.inputTranscription.text);\n'
                '      }\n'
                '    },\n'
                '    onerror: (e) => console.error("Error:", e.message),\n'
                '  },\n'
                '});\n\n'
                '// Raw 16-bit little-endian PCM, 16 kHz, mono, streamed in real time\n'
                'const audio = readFileSync("audio.pcm");\n'
                'for (let i = 0; i < audio.length; i += CHUNK_BYTES) {\n'
                '  session.sendRealtimeInput({\n'
                '    audio: {\n'
                '      data: audio.subarray(i, i + CHUNK_BYTES).toString("base64"),\n'
                '      mimeType: "audio/pcm;rate=16000",\n'
                '    },\n'
                '  });\n'
                '  await sleep(100);\n'
                '}\n\n'
                '// Finalizes the current turn so the last transcript arrives promptly\n'
                'session.sendRealtimeInput({ audioStreamEnd: true });\n'
                'await sleep(5000); // let the last transcript arrive\n'
                'session.close();\n'
            ),
            "javascript": (
                'const { GoogleGenAI, Modality } = require("@google/genai");\n'
                'const { readFileSync } = require("node:fs");\n\n'
                'const ai = new GoogleGenAI({\n'
                '  apiKey: process.env.GEMINI_API_KEY,\n'
                '  httpOptions: { apiVersion: "v1beta" },\n'
                '});\n\n'
                'const CHUNK_BYTES = 3200; // 100 ms of 16 kHz, 16-bit mono PCM\n'
                'const sleep = (ms) => new Promise((resolve) => setTimeout(resolve, ms));\n\n'
                'async function main() {\n'
                '  const session = await ai.live.connect({\n'
                f'    model: "{model}",\n'
                '    config: {\n'
                '      responseModalities: [Modality.TEXT],\n'
                '      inputAudioTranscription: { languageCodes: [] }, // automatic language detection\n'
                '    },\n'
                '    callbacks: {\n'
                '      onmessage: (message) => {\n'
                '        const content = message.serverContent;\n'
                '        if (content?.interimInputTranscription) {\n'
                '          console.log("[Interim]", content.interimInputTranscription.text);\n'
                '        }\n'
                '        if (content?.inputTranscription) {\n'
                '          console.log("[Final]", content.inputTranscription.text);\n'
                '        }\n'
                '      },\n'
                '      onerror: (e) => console.error("Error:", e.message),\n'
                '    },\n'
                '  });\n\n'
                '  // Raw 16-bit little-endian PCM, 16 kHz, mono, streamed in real time\n'
                '  const audio = readFileSync("audio.pcm");\n'
                '  for (let i = 0; i < audio.length; i += CHUNK_BYTES) {\n'
                '    session.sendRealtimeInput({\n'
                '      audio: {\n'
                '        data: audio.subarray(i, i + CHUNK_BYTES).toString("base64"),\n'
                '        mimeType: "audio/pcm;rate=16000",\n'
                '      },\n'
                '    });\n'
                '    await sleep(100);\n'
                '  }\n\n'
                '  // Finalizes the current turn so the last transcript arrives promptly\n'
                '  session.sendRealtimeInput({ audioStreamEnd: true });\n'
                '  await sleep(5000); // let the last transcript arrive\n'
                '  session.close();\n'
                '}\n\n'
                'main();\n'
            ),
            "java": (
                'import com.google.genai.AsyncSession;\n'
                'import com.google.genai.Client;\n'
                'import com.google.genai.types.AudioTranscriptionConfig;\n'
                'import com.google.genai.types.Blob;\n'
                'import com.google.genai.types.HttpOptions;\n'
                'import com.google.genai.types.LiveConnectConfig;\n'
                'import com.google.genai.types.LiveSendRealtimeInputParameters;\n'
                'import com.google.genai.types.Modality;\n'
                'import java.nio.file.Files;\n'
                'import java.nio.file.Path;\n'
                'import java.util.Arrays;\n\n'
                'public class LiveTranscribe {\n'
                '    static final int CHUNK_BYTES = 3200; // 100 ms of 16 kHz, 16-bit mono PCM\n\n'
                '    public static void main(String[] args) throws Exception {\n'
                '        // Uses GEMINI_API_KEY env var\n'
                '        Client client = Client.builder()\n'
                '            .httpOptions(HttpOptions.builder().apiVersion("v1beta").build())\n'
                '            .build();\n\n'
                '        LiveConnectConfig config = LiveConnectConfig.builder()\n'
                '            .responseModalities(Modality.Known.TEXT)\n'
                '            // Automatic language detection\n'
                '            .inputAudioTranscription(AudioTranscriptionConfig.builder().build())\n'
                '            .build();\n\n'
                '        AsyncSession session =\n'
                f'            client.async.live.connect("{model}", config).get();\n\n'
                '        session.receive(message -> message.serverContent().ifPresent(content -> {\n'
                '            content.interimInputTranscription().flatMap(t -> t.text())\n'
                '                .ifPresent(text -> System.out.println("[Interim] " + text));\n'
                '            content.inputTranscription().flatMap(t -> t.text())\n'
                '                .ifPresent(text -> System.out.println("[Final] " + text));\n'
                '        }));\n\n'
                '        // Raw 16-bit little-endian PCM, 16 kHz, mono, streamed in real time\n'
                '        byte[] audio = Files.readAllBytes(Path.of("audio.pcm"));\n'
                '        for (int i = 0; i < audio.length; i += CHUNK_BYTES) {\n'
                '            byte[] chunk = Arrays.copyOfRange(audio, i, Math.min(i + CHUNK_BYTES, audio.length));\n'
                '            session.sendRealtimeInput(LiveSendRealtimeInputParameters.builder()\n'
                '                .audio(Blob.builder().data(chunk).mimeType("audio/pcm;rate=16000").build())\n'
                '                .build()).get();\n'
                '            Thread.sleep(100);\n'
                '        }\n\n'
                '        // Finalizes the current turn so the last transcript arrives promptly\n'
                '        session.sendRealtimeInput(LiveSendRealtimeInputParameters.builder()\n'
                '            .audioStreamEnd(true)\n'
                '            .build()).get();\n'
                '        Thread.sleep(5000); // let the last transcript arrive\n'
                '        session.close().get();\n'
                '    }\n'
                '}\n'
            ),
            "cpp": (
                '#include <chrono>\n'
                '#include <cstdlib>\n'
                '#include <fstream>\n'
                '#include <iostream>\n'
                '#include <string>\n'
                '#include <thread>\n'
                '#include <vector>\n'
                '#include <curl/curl.h>\n'
                '#include <nlohmann/json.hpp>\n\n'
                '// Streams raw 16-bit PCM to the Live API over a WebSocket and prints the\n'
                '// transcripts. Needs libcurl 7.86+ with WebSocket support (on by default\n'
                '// since 8.11).\n'
                'using json = nlohmann::json;\n\n'
                'static std::string base64(const char* data, size_t len) {\n'
                '    static const char* table =\n'
                '        "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";\n'
                '    std::string out;\n'
                '    for (size_t i = 0; i < len; i += 3) {\n'
                '        unsigned n = (unsigned char)data[i] << 16;\n'
                '        if (i + 1 < len) n |= (unsigned char)data[i + 1] << 8;\n'
                '        if (i + 2 < len) n |= (unsigned char)data[i + 2];\n'
                '        out += table[(n >> 18) & 63];\n'
                '        out += table[(n >> 12) & 63];\n'
                "        out += i + 1 < len ? table[(n >> 6) & 63] : '=';\n"
                "        out += i + 2 < len ? table[n & 63] : '=';\n"
                '    }\n'
                '    return out;\n'
                '}\n\n'
                'static void ws_send(CURL* curl, const std::string& payload, unsigned int flags) {\n'
                '    const char* buf = payload.data();\n'
                '    size_t left = payload.size();\n'
                '    while (left > 0) {\n'
                '        size_t sent = 0;\n'
                '        CURLcode rc = curl_ws_send(curl, buf, left, &sent, 0, flags);\n'
                '        if (rc == CURLE_AGAIN) {\n'
                '            std::this_thread::sleep_for(std::chrono::milliseconds(10));\n'
                '        } else if (rc != CURLE_OK) {\n'
                '            return;  // connection lost\n'
                '        } else {\n'
                '            buf += sent;\n'
                '            left -= sent;\n'
                '        }\n'
                '    }\n'
                '}\n\n'
                'static std::string partial;  // a message that spans several frames\n\n'
                '// Returns every complete JSON message that has arrived, without blocking.\n'
                'static std::vector<json> ws_receive(CURL* curl, bool& closed) {\n'
                '    std::vector<json> messages;\n'
                '    char buf[8192];\n'
                '    for (;;) {\n'
                '        size_t n = 0;\n'
                '        const struct curl_ws_frame* meta = nullptr;\n'
                '        CURLcode rc = curl_ws_recv(curl, buf, sizeof(buf), &n, &meta);\n'
                '        if (rc == CURLE_AGAIN) break;  // nothing more for now\n'
                '        if (rc != CURLE_OK || (meta->flags & CURLWS_CLOSE)) {\n'
                '            closed = true;\n'
                '            break;\n'
                '        }\n'
                '        if (meta->flags & (CURLWS_PING | CURLWS_PONG)) continue;\n'
                '        partial.append(buf, n);\n'
                '        if (meta->bytesleft == 0 && !(meta->flags & CURLWS_CONT)) {\n'
                '            messages.push_back(json::parse(partial));\n'
                '            partial.clear();\n'
                '        }\n'
                '    }\n'
                '    return messages;\n'
                '}\n\n'
                'static void print_transcripts(const std::vector<json>& messages) {\n'
                '    for (const auto& msg : messages) {\n'
                '        json content = msg.value("serverContent", json::object());\n'
                '        if (content.contains("interimInputTranscription"))\n'
                '            std::cout << "[Interim] "\n'
                '                      << content["interimInputTranscription"].value("text", "")\n'
                '                      << std::endl;\n'
                '        if (content.contains("inputTranscription"))\n'
                '            std::cout << "[Final] "\n'
                '                      << content["inputTranscription"].value("text", "")\n'
                '                      << std::endl;\n'
                '    }\n'
                '}\n\n'
                'int main() {\n'
                '    const char* api_key = std::getenv("GEMINI_API_KEY");\n'
                '    std::string url =\n'
                '        "wss://generativelanguage.googleapis.com/ws/google.ai.generativelanguage"\n'
                '        ".v1beta.GenerativeService.BidiGenerateContent?key=" + std::string(api_key);\n\n'
                '    CURL* curl = curl_easy_init();\n'
                '    curl_easy_setopt(curl, CURLOPT_URL, url.c_str());\n'
                '    curl_easy_setopt(curl, CURLOPT_CONNECT_ONLY, 2L);  // WebSocket upgrade\n'
                '    if (curl_easy_perform(curl) != CURLE_OK) {\n'
                '        std::cerr << "WebSocket connection failed" << std::endl;\n'
                '        return 1;\n'
                '    }\n\n'
                '    // 1. The setup message must come first; wait for setupComplete\n'
                '    json setup = {\n'
                '        {"setup", {\n'
                f'            {{"model", "models/{model}"}},\n'
                '            {"generationConfig", {{"responseModalities", json::array({"TEXT"})}}},\n'
                '            {"inputAudioTranscription", json::object()},  // automatic language detection\n'
                '        }},\n'
                '    };\n'
                '    ws_send(curl, setup.dump(), CURLWS_TEXT);\n'
                '    bool closed = false, ready = false;\n'
                '    while (!ready && !closed) {\n'
                '        for (const auto& msg : ws_receive(curl, closed))\n'
                '            ready = ready || msg.contains("setupComplete");\n'
                '        std::this_thread::sleep_for(std::chrono::milliseconds(50));\n'
                '    }\n\n'
                '    // 2. Stream raw 16-bit little-endian PCM (16 kHz, mono) in 100 ms chunks\n'
                '    std::ifstream file("audio.pcm", std::ios::binary);\n'
                '    std::vector<char> chunk(3200);\n'
                '    while (!closed) {\n'
                '        file.read(chunk.data(), chunk.size());\n'
                '        std::streamsize n = file.gcount();\n'
                '        if (n <= 0) break;\n'
                '        json audio = {\n'
                '            {"realtimeInput", {\n'
                '                {"audio", {\n'
                '                    {"data", base64(chunk.data(), static_cast<size_t>(n))},\n'
                '                    {"mimeType", "audio/pcm;rate=16000"},\n'
                '                }},\n'
                '            }},\n'
                '        };\n'
                '        ws_send(curl, audio.dump(), CURLWS_TEXT);\n'
                '        print_transcripts(ws_receive(curl, closed));\n'
                '        std::this_thread::sleep_for(std::chrono::milliseconds(100));\n'
                '    }\n\n'
                '    // 3. End the stream, collect the last transcript, then close with code 1000\n'
                '    json stream_end = {{"realtimeInput", {{"audioStreamEnd", true}}}};\n'
                '    ws_send(curl, stream_end.dump(), CURLWS_TEXT);\n'
                '    for (int i = 0; i < 50 && !closed; ++i) {\n'
                '        print_transcripts(ws_receive(curl, closed));\n'
                '        std::this_thread::sleep_for(std::chrono::milliseconds(100));\n'
                '    }\n'
                '    ws_send(curl, std::string("\\x03\\xe8", 2), CURLWS_CLOSE);\n'
                '    curl_easy_cleanup(curl);\n'
                '    return 0;\n'
                '}\n'
            ),
        }
        return snippets.get(language, snippets["python"])

    def _deep_research_snippet(self, model: str, language: str) -> str:
        snippets = {
            "python": (
                'import time\n'
                'from google import genai\n'
                'from google.genai import types\n\n'
                'client = genai.Client()  # uses GEMINI_API_KEY env var\n\n'
                'response = client.models.generate_content(\n'
                f'    model="{model}",\n'
                '    contents="Research the impact of quantum computing on cryptography",\n'
                '    config=types.GenerateContentConfig(\n'
                '        tools=[types.Tool(google_search=types.GoogleSearch())],\n'
                '    ),\n'
                ')\n\n'
                '# Deep research may return a long-running operation\n'
                'if hasattr(response, "operation") and response.operation:\n'
                '    while not response.operation.done:\n'
                '        time.sleep(10)\n'
                '        response = client.operations.get(response.operation)\n\n'
                'print(response.text)\n'
            ),
            "typescript": (
                'import { GoogleGenAI } from "@google/genai";\n\n'
                'const ai = new GoogleGenAI({ apiKey: process.env.GEMINI_API_KEY! });\n\n'
                'let response = await ai.models.generateContent({\n'
                f'  model: "{model}",\n'
                '  contents: "Research the impact of quantum computing on cryptography",\n'
                '  config: {\n'
                '    tools: [{ googleSearch: {} }],\n'
                '  },\n'
                '});\n\n'
                '// Deep research may return a long-running operation\n'
                'if (response.operation && !response.operation.done) {\n'
                '  while (!response.operation.done) {\n'
                '    await new Promise(r => setTimeout(r, 10000));\n'
                '    response = await ai.operations.get(response.operation);\n'
                '  }\n'
                '}\n\n'
                'console.log(response.text);\n'
            ),
            "javascript": (
                'const { GoogleGenAI } = require("@google/genai");\n\n'
                'const ai = new GoogleGenAI({ apiKey: process.env.GEMINI_API_KEY });\n\n'
                'let response = await ai.models.generateContent({\n'
                f'  model: "{model}",\n'
                '  contents: "Research the impact of quantum computing on cryptography",\n'
                '  config: {\n'
                '    tools: [{ googleSearch: {} }],\n'
                '  },\n'
                '});\n\n'
                '// Deep research may return a long-running operation\n'
                'if (response.operation && !response.operation.done) {\n'
                '  while (!response.operation.done) {\n'
                '    await new Promise(r => setTimeout(r, 10000));\n'
                '    response = await ai.operations.get(response.operation);\n'
                '  }\n'
                '}\n\n'
                'console.log(response.text);\n'
            ),
            "java": (
                'import com.google.genai.Client;\n'
                'import com.google.genai.types.GenerateContentConfig;\n'
                'import com.google.genai.types.GenerateContentResponse;\n'
                'import com.google.genai.types.Tool;\n'
                'import com.google.genai.types.GoogleSearch;\n\n'
                '// Uses GEMINI_API_KEY env var\n'
                'Client client = Client.builder().build();\n\n'
                'GenerateContentResponse response = client.models.generateContent(\n'
                f'    "{model}",\n'
                '    "Research the impact of quantum computing on cryptography",\n'
                '    GenerateContentConfig.builder()\n'
                '        .tools(java.util.List.of(\n'
                '            Tool.builder().googleSearch(GoogleSearch.builder().build()).build()))\n'
                '        .build()\n'
                ');\n\n'
                'System.out.println(response.text());\n'
            ),
            "cpp": (
                '#include <iostream>\n'
                '#include <string>\n'
                '#include <curl/curl.h>\n'
                '#include <nlohmann/json.hpp>\n\n'
                'using json = nlohmann::json;\n\n'
                'static size_t WriteCallback(void* contents, size_t size,\n'
                '                            size_t nmemb, std::string* out) {\n'
                '    out->append((char*)contents, size * nmemb);\n'
                '    return size * nmemb;\n'
                '}\n\n'
                'int main() {\n'
                '    const char* api_key = std::getenv("GEMINI_API_KEY");\n'
                '    CURL* curl = curl_easy_init();\n\n'
                '    json body = {\n'
                '        {"contents", {{{"parts", {{{"text",\n'
                '            "Research the impact of quantum computing on cryptography"}}}}}}},\n'
                '        {"tools", {{{"googleSearch", json::object()}}}}\n'
                '    };\n\n'
                '    std::string url =\n'
                '        "https://generativelanguage.googleapis.com/v1beta/models/"\n'
                f'        "{model}:generateContent?key=" + std::string(api_key);\n\n'
                '    struct curl_slist* headers = nullptr;\n'
                '    headers = curl_slist_append(headers, "Content-Type: application/json");\n\n'
                '    std::string response;\n'
                '    std::string payload = body.dump();\n'
                '    curl_easy_setopt(curl, CURLOPT_URL, url.c_str());\n'
                '    curl_easy_setopt(curl, CURLOPT_HTTPHEADER, headers);\n'
                '    curl_easy_setopt(curl, CURLOPT_POSTFIELDS, payload.c_str());\n'
                '    curl_easy_setopt(curl, CURLOPT_WRITEFUNCTION, WriteCallback);\n'
                '    curl_easy_setopt(curl, CURLOPT_WRITEDATA, &response);\n\n'
                '    curl_easy_perform(curl);\n'
                '    curl_easy_cleanup(curl);\n'
                '    curl_slist_free_all(headers);\n\n'
                '    auto result = json::parse(response);\n'
                '    std::cout << result["candidates"][0]["content"]["parts"][0]["text"]\n'
                '              .get<std::string>() << std::endl;\n'
                '    return 0;\n'
                '}\n'
            ),
        }
        return snippets.get(language, snippets["python"])

    def _robotics_snippet(self, model: str, language: str) -> str:
        snippets = {
            "python": (
                'from google import genai\n'
                'from google.genai import types\n\n'
                'client = genai.Client()  # uses GEMINI_API_KEY env var\n\n'
                '# Load a camera frame\n'
                'with open("camera_frame.jpg", "rb") as f:\n'
                '    image_data = f.read()\n\n'
                'response = client.models.generate_content(\n'
                f'    model="{model}",\n'
                '    contents=[\n'
                '        types.Part.from_bytes(data=image_data, mime_type="image/jpeg"),\n'
                '        "Pick up the red block and place it on the blue plate.",\n'
                '    ],\n'
                ')\n'
                'print(response.text)  # action plan / spatial reasoning output\n'
            ),
            "typescript": (
                'import { GoogleGenAI } from "@google/genai";\n'
                'import { readFileSync } from "fs";\n\n'
                'const ai = new GoogleGenAI({ apiKey: process.env.GEMINI_API_KEY! });\n\n'
                'const imageData = readFileSync("camera_frame.jpg");\n\n'
                'const response = await ai.models.generateContent({\n'
                f'  model: "{model}",\n'
                '  contents: [\n'
                '    { inlineData: { data: imageData.toString("base64"), mimeType: "image/jpeg" } },\n'
                '    { text: "Pick up the red block and place it on the blue plate." },\n'
                '  ],\n'
                '});\n'
                'console.log(response.text);\n'
            ),
            "javascript": (
                'const { GoogleGenAI } = require("@google/genai");\n'
                'const { readFileSync } = require("fs");\n\n'
                'const ai = new GoogleGenAI({ apiKey: process.env.GEMINI_API_KEY });\n\n'
                'const imageData = readFileSync("camera_frame.jpg");\n\n'
                'const response = await ai.models.generateContent({\n'
                f'  model: "{model}",\n'
                '  contents: [\n'
                '    { inlineData: { data: imageData.toString("base64"), mimeType: "image/jpeg" } },\n'
                '    { text: "Pick up the red block and place it on the blue plate." },\n'
                '  ],\n'
                '});\n'
                'console.log(response.text);\n'
            ),
            "java": (
                'import com.google.genai.Client;\n'
                'import com.google.genai.types.GenerateContentResponse;\n'
                'import com.google.genai.types.Content;\n'
                'import com.google.genai.types.Part;\n'
                'import java.nio.file.Files;\n'
                'import java.nio.file.Path;\n\n'
                '// Uses GEMINI_API_KEY env var\n'
                'Client client = Client.builder().build();\n\n'
                'byte[] imageBytes = Files.readAllBytes(Path.of("camera_frame.jpg"));\n\n'
                'GenerateContentResponse response = client.models.generateContent(\n'
                f'    "{model}",\n'
                '    Content.builder().parts(java.util.List.of(\n'
                '        Part.builder().inlineData(imageBytes, "image/jpeg").build(),\n'
                '        Part.builder().text(\n'
                '            "Pick up the red block and place it on the blue plate.").build()\n'
                '    )).build()\n'
                ');\n'
                'System.out.println(response.text());\n'
            ),
            "cpp": (
                '#include <iostream>\n'
                '#include <string>\n'
                '#include <fstream>\n'
                '#include <sstream>\n'
                '#include <curl/curl.h>\n'
                '#include <nlohmann/json.hpp>\n\n'
                'using json = nlohmann::json;\n\n'
                'static size_t WriteCallback(void* contents, size_t size,\n'
                '                            size_t nmemb, std::string* out) {\n'
                '    out->append((char*)contents, size * nmemb);\n'
                '    return size * nmemb;\n'
                '}\n\n'
                'std::string base64_encode(const std::string& data);\n'
                '// (use a base64 library such as boost::beast::detail::base64)\n\n'
                'int main() {\n'
                '    const char* api_key = std::getenv("GEMINI_API_KEY");\n'
                '    CURL* curl = curl_easy_init();\n\n'
                '    // Read camera frame\n'
                '    std::ifstream file("camera_frame.jpg", std::ios::binary);\n'
                '    std::ostringstream oss;\n'
                '    oss << file.rdbuf();\n'
                '    std::string image_b64 = base64_encode(oss.str());\n\n'
                '    json body = {\n'
                '        {"contents", {{{"parts", {\n'
                '            {{\"inlineData\", {{\"mimeType\", \"image/jpeg\"},\n'
                '                              {\"data\", image_b64}}}},\n'
                '            {{\"text\", \"Pick up the red block and place it on the blue plate.\"}}\n'
                '        }}}}}\n'
                '    };\n\n'
                '    std::string url =\n'
                '        "https://generativelanguage.googleapis.com/v1beta/models/"\n'
                f'        "{model}:generateContent?key=" + std::string(api_key);\n\n'
                '    struct curl_slist* headers = nullptr;\n'
                '    headers = curl_slist_append(headers, "Content-Type: application/json");\n\n'
                '    std::string response;\n'
                '    std::string payload = body.dump();\n'
                '    curl_easy_setopt(curl, CURLOPT_URL, url.c_str());\n'
                '    curl_easy_setopt(curl, CURLOPT_HTTPHEADER, headers);\n'
                '    curl_easy_setopt(curl, CURLOPT_POSTFIELDS, payload.c_str());\n'
                '    curl_easy_setopt(curl, CURLOPT_WRITEFUNCTION, WriteCallback);\n'
                '    curl_easy_setopt(curl, CURLOPT_WRITEDATA, &response);\n\n'
                '    curl_easy_perform(curl);\n'
                '    curl_easy_cleanup(curl);\n'
                '    curl_slist_free_all(headers);\n\n'
                '    auto result = json::parse(response);\n'
                '    std::cout << result["candidates"][0]["content"]["parts"][0]["text"]\n'
                '              .get<std::string>() << std::endl;\n'
                '    return 0;\n'
                '}\n'
            ),
        }
        return snippets.get(language, snippets["python"])

    def _image_snippet(self, model: str, language: str) -> str:
        snippets = {
            "python": (
                'from google import genai\n'
                'from google.genai import types\n\n'
                'client = genai.Client()  # uses GEMINI_API_KEY env var\n\n'
                'response = client.models.generate_images(\n'
                f'    model="{model}",\n'
                '    prompt="A white siamese cat",\n'
                '    config=types.GenerateImagesConfig(number_of_images=1),\n'
                ')\n'
                'response.generated_images[0].image.save("output.png")\n'
            ),
            "typescript": (
                'import { GoogleGenAI } from "@google/genai";\n\n'
                'const ai = new GoogleGenAI({ apiKey: process.env.GEMINI_API_KEY! });\n\n'
                'const response = await ai.models.generateImages({\n'
                f'  model: "{model}",\n'
                '  prompt: "A white siamese cat",\n'
                '  config: { numberOfImages: 1 },\n'
                '});\n'
                'console.log(response.generatedImages[0]);\n'
            ),
            "javascript": (
                'const { GoogleGenAI } = require("@google/genai");\n\n'
                'const ai = new GoogleGenAI({ apiKey: process.env.GEMINI_API_KEY });\n\n'
                'const response = await ai.models.generateImages({\n'
                f'  model: "{model}",\n'
                '  prompt: "A white siamese cat",\n'
                '  config: { numberOfImages: 1 },\n'
                '});\n'
                'console.log(response.generatedImages[0]);\n'
            ),
            "java": (
                'import com.google.genai.Client;\n'
                'import com.google.genai.types.GenerateImagesConfig;\n'
                'import com.google.genai.types.GenerateImagesResponse;\n\n'
                '// Uses GEMINI_API_KEY env var\n'
                'Client client = Client.builder().build();\n\n'
                'GenerateImagesResponse response = client.models.generateImages(\n'
                f'    "{model}",\n'
                '    "A white siamese cat",\n'
                '    GenerateImagesConfig.builder().numberOfImages(1).build()\n'
                ');\n'
                'System.out.println(response.generatedImages().get(0));\n'
            ),
            "cpp": (
                '#include <iostream>\n'
                '#include <string>\n'
                '#include <fstream>\n'
                '#include <curl/curl.h>\n'
                '#include <nlohmann/json.hpp>\n\n'
                'using json = nlohmann::json;\n\n'
                'static size_t WriteCallback(void* contents, size_t size,\n'
                '                            size_t nmemb, std::string* out) {\n'
                '    out->append((char*)contents, size * nmemb);\n'
                '    return size * nmemb;\n'
                '}\n\n'
                'int main() {\n'
                '    const char* api_key = std::getenv("GEMINI_API_KEY");\n'
                '    CURL* curl = curl_easy_init();\n\n'
                '    json body = {\n'
                '        {"instances", {{{"prompt", "A white siamese cat"}}}},\n'
                '        {"parameters", {{"sampleCount", 1}}}\n'
                '    };\n\n'
                '    std::string url =\n'
                '        "https://generativelanguage.googleapis.com/v1beta/models/"\n'
                f'        "{model}:predict?key=" + std::string(api_key);\n\n'
                '    struct curl_slist* headers = nullptr;\n'
                '    headers = curl_slist_append(headers, "Content-Type: application/json");\n\n'
                '    std::string response;\n'
                '    std::string payload = body.dump();\n'
                '    curl_easy_setopt(curl, CURLOPT_URL, url.c_str());\n'
                '    curl_easy_setopt(curl, CURLOPT_HTTPHEADER, headers);\n'
                '    curl_easy_setopt(curl, CURLOPT_POSTFIELDS, payload.c_str());\n'
                '    curl_easy_setopt(curl, CURLOPT_WRITEFUNCTION, WriteCallback);\n'
                '    curl_easy_setopt(curl, CURLOPT_WRITEDATA, &response);\n\n'
                '    curl_easy_perform(curl);\n'
                '    curl_easy_cleanup(curl);\n'
                '    curl_slist_free_all(headers);\n\n'
                '    auto result = json::parse(response);\n'
                '    std::cout << "Image generated successfully" << std::endl;\n'
                '    return 0;\n'
                '}\n'
            ),
        }
        return snippets.get(language, snippets["python"])

    def _gemini_image_snippet(self, model: str, language: str) -> str:
        snippets = {
            "python": (
                'from google import genai\n'
                'from google.genai import types\n\n'
                'client = genai.Client()  # uses GEMINI_API_KEY env var\n\n'
                'response = client.models.generate_content(\n'
                f'    model="{model}",\n'
                '    contents="A white siamese cat",\n'
                '    config=types.GenerateContentConfig(\n'
                '        response_modalities=["IMAGE"],\n'
                '    ),\n'
                ')\n\n'
                'image = response.candidates[0].content.parts[0].inline_data\n'
                'with open("output.png", "wb") as f:\n'
                '    f.write(image.data)\n'
            ),
            "typescript": (
                'import { GoogleGenAI } from "@google/genai";\n\n'
                'const ai = new GoogleGenAI({ apiKey: process.env.GEMINI_API_KEY! });\n\n'
                'const response = await ai.models.generateContent({\n'
                f'  model: "{model}",\n'
                '  contents: "A white siamese cat",\n'
                '  config: { responseModalities: ["IMAGE"] },\n'
                '});\n\n'
                'const imageData = response.candidates![0].content!.parts![0].inlineData!.data;\n'
                'console.log("Image generated, length:", imageData.length);\n'
            ),
            "javascript": (
                'const { GoogleGenAI } = require("@google/genai");\n\n'
                'const ai = new GoogleGenAI({ apiKey: process.env.GEMINI_API_KEY });\n\n'
                'const response = await ai.models.generateContent({\n'
                f'  model: "{model}",\n'
                '  contents: "A white siamese cat",\n'
                '  config: { responseModalities: ["IMAGE"] },\n'
                '});\n\n'
                'const imageData = response.candidates[0].content.parts[0].inlineData.data;\n'
                'console.log("Image generated, length:", imageData.length);\n'
            ),
            "java": (
                'import com.google.genai.Client;\n'
                'import com.google.genai.types.GenerateContentConfig;\n'
                'import com.google.genai.types.GenerateContentResponse;\n\n'
                '// Uses GEMINI_API_KEY env var\n'
                'Client client = Client.builder().build();\n\n'
                'GenerateContentResponse response = client.models.generateContent(\n'
                f'    "{model}",\n'
                '    "A white siamese cat",\n'
                '    GenerateContentConfig.builder()\n'
                '        .responseModalities(java.util.List.of("IMAGE"))\n'
                '        .build()\n'
                ');\n'
                'System.out.println("Image generated successfully");\n'
            ),
            "cpp": (
                '#include <iostream>\n'
                '#include <string>\n'
                '#include <fstream>\n'
                '#include <curl/curl.h>\n'
                '#include <nlohmann/json.hpp>\n\n'
                'using json = nlohmann::json;\n\n'
                'static size_t WriteCallback(void* contents, size_t size,\n'
                '                            size_t nmemb, std::string* out) {\n'
                '    out->append((char*)contents, size * nmemb);\n'
                '    return size * nmemb;\n'
                '}\n\n'
                'int main() {\n'
                '    const char* api_key = std::getenv("GEMINI_API_KEY");\n'
                '    CURL* curl = curl_easy_init();\n\n'
                '    json body = {\n'
                '        {"contents", {{{"parts", {{{"text", "A white siamese cat"}}}}}}},\n'
                '        {"generationConfig", {{"responseModalities", {"IMAGE"}}}}\n'
                '    };\n\n'
                '    std::string url =\n'
                '        "https://generativelanguage.googleapis.com/v1beta/models/"\n'
                f'        "{model}:generateContent?key=" + std::string(api_key);\n\n'
                '    struct curl_slist* headers = nullptr;\n'
                '    headers = curl_slist_append(headers, "Content-Type: application/json");\n\n'
                '    std::string response;\n'
                '    std::string payload = body.dump();\n'
                '    curl_easy_setopt(curl, CURLOPT_URL, url.c_str());\n'
                '    curl_easy_setopt(curl, CURLOPT_HTTPHEADER, headers);\n'
                '    curl_easy_setopt(curl, CURLOPT_POSTFIELDS, payload.c_str());\n'
                '    curl_easy_setopt(curl, CURLOPT_WRITEFUNCTION, WriteCallback);\n'
                '    curl_easy_setopt(curl, CURLOPT_WRITEDATA, &response);\n\n'
                '    curl_easy_perform(curl);\n'
                '    curl_easy_cleanup(curl);\n'
                '    curl_slist_free_all(headers);\n\n'
                '    auto result = json::parse(response);\n'
                '    std::cout << "Image generated successfully" << std::endl;\n'
                '    return 0;\n'
                '}\n'
            ),
        }
        return snippets.get(language, snippets["python"])

    def _tts_snippet(self, model: str, language: str) -> str:
        snippets = {
            "python": (
                'from google import genai\n'
                'from google.genai import types\n\n'
                'client = genai.Client()  # uses GEMINI_API_KEY env var\n\n'
                'response = client.models.generate_content(\n'
                f'    model="{model}",\n'
                '    contents="Hello, world!",\n'
                '    config=types.GenerateContentConfig(\n'
                '        response_modalities=["AUDIO"],\n'
                '        speech_config=types.SpeechConfig(\n'
                '            voice_config=types.VoiceConfig(\n'
                '                prebuilt_voice_config=types.PrebuiltVoiceConfig(voice_name="Kore")\n'
                '            )\n'
                '        ),\n'
                '    ),\n'
                ')\n'
                'with open("output.wav", "wb") as f:\n'
                '    f.write(response.candidates[0].content.parts[0].inline_data.data)\n'
            ),
            "typescript": (
                'import { GoogleGenAI } from "@google/genai";\n\n'
                'const ai = new GoogleGenAI({ apiKey: process.env.GEMINI_API_KEY! });\n\n'
                'const response = await ai.models.generateContent({\n'
                f'  model: "{model}",\n'
                '  contents: "Hello, world!",\n'
                '  config: {\n'
                '    responseModalities: ["AUDIO"],\n'
                '    speechConfig: {\n'
                '      voiceConfig: {\n'
                '        prebuiltVoiceConfig: { voiceName: "Kore" },\n'
                '      },\n'
                '    },\n'
                '  },\n'
                '});\n'
                'const audioData = response.candidates[0].content.parts[0].inlineData.data;\n'
                'console.log("Audio generated, length:", audioData.length);\n'
            ),
            "javascript": (
                'const { GoogleGenAI } = require("@google/genai");\n\n'
                'const ai = new GoogleGenAI({ apiKey: process.env.GEMINI_API_KEY });\n\n'
                'const response = await ai.models.generateContent({\n'
                f'  model: "{model}",\n'
                '  contents: "Hello, world!",\n'
                '  config: {\n'
                '    responseModalities: ["AUDIO"],\n'
                '    speechConfig: {\n'
                '      voiceConfig: {\n'
                '        prebuiltVoiceConfig: { voiceName: "Kore" },\n'
                '      },\n'
                '    },\n'
                '  },\n'
                '});\n'
                'const audioData = response.candidates[0].content.parts[0].inlineData.data;\n'
                'console.log("Audio generated, length:", audioData.length);\n'
            ),
            "java": (
                'import com.google.genai.Client;\n'
                'import com.google.genai.types.GenerateContentConfig;\n'
                'import com.google.genai.types.GenerateContentResponse;\n'
                'import com.google.genai.types.SpeechConfig;\n'
                'import com.google.genai.types.VoiceConfig;\n'
                'import com.google.genai.types.PrebuiltVoiceConfig;\n\n'
                '// Uses GEMINI_API_KEY env var\n'
                'Client client = Client.builder().build();\n\n'
                'GenerateContentResponse response = client.models.generateContent(\n'
                f'    "{model}",\n'
                '    "Hello, world!",\n'
                '    GenerateContentConfig.builder()\n'
                '        .responseModalities(java.util.List.of("AUDIO"))\n'
                '        .speechConfig(SpeechConfig.builder()\n'
                '            .voiceConfig(VoiceConfig.builder()\n'
                '                .prebuiltVoiceConfig(PrebuiltVoiceConfig.builder()\n'
                '                    .voiceName("Kore").build()).build()).build())\n'
                '        .build()\n'
                ');\n'
                'System.out.println("Audio generated successfully");\n'
            ),
            "cpp": (
                '#include <iostream>\n'
                '#include <string>\n'
                '#include <fstream>\n'
                '#include <curl/curl.h>\n'
                '#include <nlohmann/json.hpp>\n\n'
                'using json = nlohmann::json;\n\n'
                'static size_t WriteCallback(void* contents, size_t size,\n'
                '                            size_t nmemb, std::string* out) {\n'
                '    out->append((char*)contents, size * nmemb);\n'
                '    return size * nmemb;\n'
                '}\n\n'
                'int main() {\n'
                '    const char* api_key = std::getenv("GEMINI_API_KEY");\n'
                '    CURL* curl = curl_easy_init();\n\n'
                '    json body = {\n'
                '        {"contents", {{{"parts", {{{"text", "Hello, world!"}}}}}}}},\n'
                '        {"generationConfig", {\n'
                '            {"responseModalities", {"AUDIO"}},\n'
                '            {"speechConfig", {{"voiceConfig", {{"prebuiltVoiceConfig",\n'
                '                {{"voiceName", "Kore"}}}}}}}\n'
                '        }}\n'
                '    };\n\n'
                '    std::string url =\n'
                '        "https://generativelanguage.googleapis.com/v1beta/models/"\n'
                f'        "{model}:generateContent?key=" + std::string(api_key);\n\n'
                '    struct curl_slist* headers = nullptr;\n'
                '    headers = curl_slist_append(headers, "Content-Type: application/json");\n\n'
                '    std::string response;\n'
                '    std::string payload = body.dump();\n'
                '    curl_easy_setopt(curl, CURLOPT_URL, url.c_str());\n'
                '    curl_easy_setopt(curl, CURLOPT_HTTPHEADER, headers);\n'
                '    curl_easy_setopt(curl, CURLOPT_POSTFIELDS, payload.c_str());\n'
                '    curl_easy_setopt(curl, CURLOPT_WRITEFUNCTION, WriteCallback);\n'
                '    curl_easy_setopt(curl, CURLOPT_WRITEDATA, &response);\n\n'
                '    curl_easy_perform(curl);\n'
                '    curl_easy_cleanup(curl);\n'
                '    curl_slist_free_all(headers);\n\n'
                '    auto result = json::parse(response);\n'
                '    std::cout << "Audio speech generated successfully" << std::endl;\n'
                '    return 0;\n'
                '}\n'
            ),
        }
        return snippets.get(language, snippets["python"])

    def _embedding_snippet(self, model: str, language: str) -> str:
        snippets = {
            "python": (
                'from google import genai\n\n'
                'client = genai.Client()  # uses GEMINI_API_KEY env var\n\n'
                'response = client.models.embed_content(\n'
                f'    model="{model}",\n'
                '    contents="Hello, world!",\n'
                ')\n'
                'print(response.embeddings[0].values[:5])\n'
            ),
            "typescript": (
                'import { GoogleGenAI } from "@google/genai";\n\n'
                'const ai = new GoogleGenAI({ apiKey: process.env.GEMINI_API_KEY! });\n\n'
                'const response = await ai.models.embedContent({\n'
                f'  model: "{model}",\n'
                '  contents: "Hello, world!",\n'
                '});\n'
                'console.log(response.embeddings[0].values.slice(0, 5));\n'
            ),
            "javascript": (
                'const { GoogleGenAI } = require("@google/genai");\n\n'
                'const ai = new GoogleGenAI({ apiKey: process.env.GEMINI_API_KEY });\n\n'
                'const response = await ai.models.embedContent({\n'
                f'  model: "{model}",\n'
                '  contents: "Hello, world!",\n'
                '});\n'
                'console.log(response.embeddings[0].values.slice(0, 5));\n'
            ),
            "java": (
                'import com.google.genai.Client;\n'
                'import com.google.genai.types.EmbedContentResponse;\n\n'
                '// Uses GEMINI_API_KEY env var\n'
                'Client client = Client.builder().build();\n\n'
                'EmbedContentResponse response = client.models.embedContent(\n'
                f'    "{model}",\n'
                '    "Hello, world!"\n'
                ');\n'
                'System.out.println(response.embeddings().get(0).values());\n'
            ),
            "cpp": (
                '#include <iostream>\n'
                '#include <string>\n'
                '#include <curl/curl.h>\n'
                '#include <nlohmann/json.hpp>\n\n'
                'using json = nlohmann::json;\n\n'
                'static size_t WriteCallback(void* contents, size_t size,\n'
                '                            size_t nmemb, std::string* out) {\n'
                '    out->append((char*)contents, size * nmemb);\n'
                '    return size * nmemb;\n'
                '}\n\n'
                'int main() {\n'
                '    const char* api_key = std::getenv("GEMINI_API_KEY");\n'
                '    CURL* curl = curl_easy_init();\n\n'
                '    json body = {\n'
                '        {"content", {{"parts", {{{"text", "Hello, world!"}}}}}}\n'
                '    };\n\n'
                '    std::string url =\n'
                '        "https://generativelanguage.googleapis.com/v1beta/models/"\n'
                f'        "{model}:embedContent?key=" + std::string(api_key);\n\n'
                '    struct curl_slist* headers = nullptr;\n'
                '    headers = curl_slist_append(headers, "Content-Type: application/json");\n\n'
                '    std::string response;\n'
                '    std::string payload = body.dump();\n'
                '    curl_easy_setopt(curl, CURLOPT_URL, url.c_str());\n'
                '    curl_easy_setopt(curl, CURLOPT_HTTPHEADER, headers);\n'
                '    curl_easy_setopt(curl, CURLOPT_POSTFIELDS, payload.c_str());\n'
                '    curl_easy_setopt(curl, CURLOPT_WRITEFUNCTION, WriteCallback);\n'
                '    curl_easy_setopt(curl, CURLOPT_WRITEDATA, &response);\n\n'
                '    curl_easy_perform(curl);\n'
                '    curl_easy_cleanup(curl);\n'
                '    curl_slist_free_all(headers);\n\n'
                '    auto result = json::parse(response);\n'
                '    std::cout << "Embedding: " << result["embedding"]["values"][0]\n'
                '              << std::endl;\n'
                '    return 0;\n'
                '}\n'
            ),
        }
        return snippets.get(language, snippets["python"])

    def _music_snippet(self, model: str, language: str) -> str:
        snippets = {
            "python": (
                'from google import genai\n'
                'from google.genai import types\n\n'
                'client = genai.Client()  # uses GEMINI_API_KEY env var\n\n'
                'response = client.models.generate_content(\n'
                f'    model="{model}",\n'
                '    contents="A mellow jazz piano piece with soft drums",\n'
                '    config=types.GenerateContentConfig(\n'
                '        response_modalities=["AUDIO"],\n'
                '    ),\n'
                ')\n\n'
                'with open("output.wav", "wb") as f:\n'
                '    f.write(response.candidates[0].content.parts[0].inline_data.data)\n'
            ),
            "typescript": (
                'import { GoogleGenAI } from "@google/genai";\n\n'
                'const ai = new GoogleGenAI({ apiKey: process.env.GEMINI_API_KEY! });\n\n'
                'const response = await ai.models.generateContent({\n'
                f'  model: "{model}",\n'
                '  contents: "A mellow jazz piano piece with soft drums",\n'
                '  config: { responseModalities: ["AUDIO"] },\n'
                '});\n\n'
                'const audioData = response.candidates![0].content!.parts![0].inlineData!.data;\n'
                'console.log("Audio generated, length:", audioData.length);\n'
            ),
            "javascript": (
                'const { GoogleGenAI } = require("@google/genai");\n\n'
                'const ai = new GoogleGenAI({ apiKey: process.env.GEMINI_API_KEY });\n\n'
                'const response = await ai.models.generateContent({\n'
                f'  model: "{model}",\n'
                '  contents: "A mellow jazz piano piece with soft drums",\n'
                '  config: { responseModalities: ["AUDIO"] },\n'
                '});\n\n'
                'const audioData = response.candidates[0].content.parts[0].inlineData.data;\n'
                'console.log("Audio generated, length:", audioData.length);\n'
            ),
            "java": (
                'import com.google.genai.Client;\n'
                'import com.google.genai.types.GenerateContentConfig;\n'
                'import com.google.genai.types.GenerateContentResponse;\n\n'
                '// Uses GEMINI_API_KEY env var\n'
                'Client client = Client.builder().build();\n\n'
                'GenerateContentResponse response = client.models.generateContent(\n'
                f'    "{model}",\n'
                '    "A mellow jazz piano piece with soft drums",\n'
                '    GenerateContentConfig.builder()\n'
                '        .responseModalities(java.util.List.of("AUDIO"))\n'
                '        .build()\n'
                ');\n'
                'System.out.println("Audio generated");\n'
            ),
            "cpp": (
                '#include <iostream>\n'
                '#include <string>\n'
                '#include <curl/curl.h>\n'
                '#include <nlohmann/json.hpp>\n\n'
                'using json = nlohmann::json;\n\n'
                'static size_t WriteCallback(void* contents, size_t size,\n'
                '                            size_t nmemb, std::string* out) {\n'
                '    out->append((char*)contents, size * nmemb);\n'
                '    return size * nmemb;\n'
                '}\n\n'
                'int main() {\n'
                '    const char* api_key = std::getenv("GEMINI_API_KEY");\n'
                '    CURL* curl = curl_easy_init();\n\n'
                '    json body = {\n'
                '        {"contents", {{{"parts", {{{"text",\n'
                '            "A mellow jazz piano piece with soft drums"}}}}}}}},\n'
                '        {"generationConfig", {{"responseModalities", {"AUDIO"}}}}\n'
                '    };\n\n'
                '    std::string url =\n'
                '        "https://generativelanguage.googleapis.com/v1beta/models/"\n'
                f'        "{model}:generateContent?key=" + std::string(api_key);\n\n'
                '    struct curl_slist* headers = nullptr;\n'
                '    headers = curl_slist_append(headers, "Content-Type: application/json");\n\n'
                '    std::string response;\n'
                '    std::string payload = body.dump();\n'
                '    curl_easy_setopt(curl, CURLOPT_URL, url.c_str());\n'
                '    curl_easy_setopt(curl, CURLOPT_HTTPHEADER, headers);\n'
                '    curl_easy_setopt(curl, CURLOPT_POSTFIELDS, payload.c_str());\n'
                '    curl_easy_setopt(curl, CURLOPT_WRITEFUNCTION, WriteCallback);\n'
                '    curl_easy_setopt(curl, CURLOPT_WRITEDATA, &response);\n\n'
                '    curl_easy_perform(curl);\n'
                '    curl_easy_cleanup(curl);\n'
                '    curl_slist_free_all(headers);\n\n'
                '    auto result = json::parse(response);\n'
                '    std::cout << "Generated audio response" << std::endl;\n'
                '    return 0;\n'
                '}\n'
            ),
        }
        return snippets.get(language, snippets["python"])

    def _video_snippet(self, model: str, language: str) -> str:
        snippets = {
            "python": (
                'from google import genai\n'
                'from google.genai import types\n\n'
                'client = genai.Client()  # uses GEMINI_API_KEY env var\n\n'
                'operation = client.models.generate_videos(\n'
                f'    model="{model}",\n'
                '    prompt="A cinematic drone shot over a mountain lake at sunrise",\n'
                '    config=types.GenerateVideosConfig(aspect_ratio="16:9"),\n'
                ')\n\n'
                '# Poll until complete\n'
                'import time\n'
                'while not operation.done:\n'
                '    time.sleep(10)\n'
                '    operation = client.operations.get(operation)\n\n'
                'video = operation.result.generated_videos[0]\n'
                'client.files.download(file=video.video, download_path="output.mp4")\n'
            ),
            "typescript": (
                'import { GoogleGenAI } from "@google/genai";\n\n'
                'const ai = new GoogleGenAI({ apiKey: process.env.GEMINI_API_KEY! });\n\n'
                'let operation = await ai.models.generateVideos({\n'
                f'  model: "{model}",\n'
                '  prompt: "A cinematic drone shot over a mountain lake at sunrise",\n'
                '  config: { aspectRatio: "16:9" },\n'
                '});\n\n'
                '// Poll until complete\n'
                'while (!operation.done) {\n'
                '  await new Promise(r => setTimeout(r, 10000));\n'
                '  operation = await ai.operations.get(operation);\n'
                '}\n\n'
                'const video = operation.result!.generatedVideos![0];\n'
                'console.log("Video generated:", video.video);\n'
            ),
            "javascript": (
                'const { GoogleGenAI } = require("@google/genai");\n\n'
                'const ai = new GoogleGenAI({ apiKey: process.env.GEMINI_API_KEY });\n\n'
                'let operation = await ai.models.generateVideos({\n'
                f'  model: "{model}",\n'
                '  prompt: "A cinematic drone shot over a mountain lake at sunrise",\n'
                '  config: { aspectRatio: "16:9" },\n'
                '});\n\n'
                '// Poll until complete\n'
                'while (!operation.done) {\n'
                '  await new Promise(r => setTimeout(r, 10000));\n'
                '  operation = await ai.operations.get(operation);\n'
                '}\n\n'
                'const video = operation.result.generatedVideos[0];\n'
                'console.log("Video generated:", video.video);\n'
            ),
            "java": (
                'import com.google.genai.Client;\n'
                'import com.google.genai.types.GenerateVideosConfig;\n'
                'import com.google.genai.types.Operation;\n\n'
                '// Uses GEMINI_API_KEY env var\n'
                'Client client = Client.builder().build();\n\n'
                'Operation operation = client.models.generateVideos(\n'
                f'    "{model}",\n'
                '    "A cinematic drone shot over a mountain lake at sunrise",\n'
                '    GenerateVideosConfig.builder().aspectRatio("16:9").build()\n'
                ');\n\n'
                '// Poll until complete\n'
                'while (!operation.done()) {\n'
                '    Thread.sleep(10000);\n'
                '    operation = client.operations.get(operation);\n'
                '}\n'
                'System.out.println("Video: " + operation.result().generatedVideos().get(0));\n'
            ),
            "cpp": (
                '#include <iostream>\n'
                '#include <string>\n'
                '#include <curl/curl.h>\n'
                '#include <nlohmann/json.hpp>\n\n'
                'using json = nlohmann::json;\n\n'
                'static size_t WriteCallback(void* contents, size_t size,\n'
                '                            size_t nmemb, std::string* out) {\n'
                '    out->append((char*)contents, size * nmemb);\n'
                '    return size * nmemb;\n'
                '}\n\n'
                'int main() {\n'
                '    const char* api_key = std::getenv("GEMINI_API_KEY");\n'
                '    CURL* curl = curl_easy_init();\n\n'
                '    json body = {\n'
                f'        {{"model", "{model}"}},\n'
                '        {"prompt", "A cinematic drone shot over a mountain lake"},\n'
                '        {"config", {{"aspectRatio", "16:9"}}}\n'
                '    };\n\n'
                '    std::string url =\n'
                '        "https://generativelanguage.googleapis.com/v1beta/models/"\n'
                f'        "{model}:generateVideos?key=" + std::string(api_key);\n\n'
                '    struct curl_slist* headers = nullptr;\n'
                '    headers = curl_slist_append(headers, "Content-Type: application/json");\n\n'
                '    std::string response;\n'
                '    std::string payload = body.dump();\n'
                '    curl_easy_setopt(curl, CURLOPT_URL, url.c_str());\n'
                '    curl_easy_setopt(curl, CURLOPT_HTTPHEADER, headers);\n'
                '    curl_easy_setopt(curl, CURLOPT_POSTFIELDS, payload.c_str());\n'
                '    curl_easy_setopt(curl, CURLOPT_WRITEFUNCTION, WriteCallback);\n'
                '    curl_easy_setopt(curl, CURLOPT_WRITEDATA, &response);\n\n'
                '    curl_easy_perform(curl);\n'
                '    curl_easy_cleanup(curl);\n'
                '    curl_slist_free_all(headers);\n\n'
                '    auto result = json::parse(response);\n'
                '    std::cout << "Operation: " << result.dump(2) << std::endl;\n'
                '    return 0;\n'
                '}\n'
            ),
        }
        return snippets.get(language, snippets["python"])
