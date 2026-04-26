"""tts-openai-compat — drop-in OpenAI-compatible /v1/audio/speech server for any TTS engine.

Lets you point existing OpenAI SDK code at your own TTS service:

    from openai import OpenAI
    client = OpenAI(api_key='...', base_url='http://localhost:8000/v1')
    audio = client.audio.speech.create(model='tts-1', voice='alloy', input='Hello.')

Pluggable Backend interface — implement `synthesize(text, voice, speed, ...)` and
the rest is wire-compatible with the OpenAI Python/JS SDKs out of the box.

Apache-2.0. Extracted from TTS.ai's production OpenAI-compat shim.
"""
from .backend import Backend, SynthesizeRequest, SynthesizeResponse
from .server import OpenAICompatServer, create_app, build_voice_map

__version__ = '0.1.0'
__all__ = [
    'Backend',
    'SynthesizeRequest',
    'SynthesizeResponse',
    'OpenAICompatServer',
    'create_app',
    'build_voice_map',
]
