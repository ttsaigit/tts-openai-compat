"""FastAPI app that exposes /v1/audio/speech — wire-compatible with the
OpenAI Python/JS SDKs.

    from openai import OpenAI
    client = OpenAI(api_key='whatever', base_url='http://localhost:8000/v1')
    audio = client.audio.speech.create(model='tts-1', voice='alloy', input='Hello.')

Build the app:

    from tts_openai_compat import OpenAICompatServer
    app = OpenAICompatServer(backend=MyBackend()).asgi_app()

Or use create_app() if you want to mount under an existing FastAPI / Starlette
application.
"""
from __future__ import annotations

import logging
from typing import Callable, Dict, Optional

from .backend import Backend, SynthesizeRequest, SynthesizeResponse

try:
    from fastapi import FastAPI, HTTPException, Header
    from fastapi.responses import Response
    from pydantic import BaseModel, Field
except ImportError as e:
    raise ImportError(
        "FastAPI + pydantic required. `pip install tts-openai-compat[server]`."
    ) from e


logger = logging.getLogger(__name__)


# OpenAI's response_format → MIME type. Anything not in this dict falls back to
# audio/mpeg with a logged warning so the client still gets bytes.
_CONTENT_TYPES = {
    'mp3': 'audio/mpeg',
    'wav': 'audio/wav',
    'flac': 'audio/flac',
    'ogg': 'audio/ogg',
    'opus': 'audio/ogg',  # OpenAI emits Opus inside Ogg
    'aac': 'audio/aac',
    'pcm': 'audio/pcm',
}


# Default mapping from OpenAI's model names to backend model ids.
# Override via the `model_map` arg to OpenAICompatServer.
DEFAULT_MODEL_MAP: Dict[str, str] = {
    'tts-1': 'kokoro',
    'tts-1-hd': 'kokoro',
    'gpt-4o-mini-tts': 'qwen3-tts',  # Qwen3 supports the `instructions` field
}


# Default mapping from OpenAI's six voice names to a generic backend voice id.
# Override via `voice_map` since the right names depend on your backend's
# voice catalog. The defaults here use TTS.ai's Kokoro voices.
DEFAULT_VOICE_MAP: Dict[str, str] = {
    'alloy':   'af_bella',
    'echo':    'am_michael',
    'fable':   'bm_george',
    'onyx':    'am_adam',
    'nova':    'af_sarah',
    'shimmer': 'af_nicole',
}


def build_voice_map(backend_voices: Dict[str, str]) -> Dict[str, str]:
    """Helper — pass {alloy: my_voice_a, echo: my_voice_b, ...} to override the
    defaults. Any of the six OpenAI names you don't supply fall back to the
    DEFAULT_VOICE_MAP entry. Unknown OpenAI voice names are passed through to
    the backend unchanged so callers can reference backend voices directly."""
    out = dict(DEFAULT_VOICE_MAP)
    out.update(backend_voices)
    return out


class _SpeechRequest(BaseModel):
    """OpenAI-shaped request body — mirrors the public OpenAI Python SDK."""
    model: str = Field(default='tts-1', description='OpenAI model id')
    input: str = Field(..., min_length=1, max_length=10_000_000, description='Text to synthesize')
    voice: str = Field(default='alloy')
    response_format: str = Field(default='mp3')
    speed: float = Field(default=1.0, ge=0.25, le=4.0)
    # gpt-4o-mini-tts only — pass-through for backends that honor it
    instructions: Optional[str] = None


class OpenAICompatServer:
    """Wire-compatible OpenAI /v1/audio/speech reference server.

    Constructor args:

      backend       : your Backend implementation (required)
      voice_map     : OpenAI voice name → backend voice id (defaults to TTS.ai Kokoro)
      model_map     : OpenAI model name → backend model id
      api_key       : if set, requests must carry `Authorization: Bearer <api_key>`
      api_key_check : custom validation callable: (key: str | None) -> bool;
                      mutually exclusive with api_key. Useful for proxying multi-key auth.

    Use `.asgi_app()` to get a FastAPI instance you can run with uvicorn or
    mount inside another ASGI app.
    """

    def __init__(
        self,
        backend: Backend,
        voice_map: Optional[Dict[str, str]] = None,
        model_map: Optional[Dict[str, str]] = None,
        api_key: Optional[str] = None,
        api_key_check: Optional[Callable[[Optional[str]], bool]] = None,
    ):
        if api_key and api_key_check:
            raise ValueError("Pass either api_key or api_key_check, not both.")
        self.backend = backend
        self.voice_map = voice_map or dict(DEFAULT_VOICE_MAP)
        self.model_map = model_map or dict(DEFAULT_MODEL_MAP)
        self.api_key = api_key
        self.api_key_check = api_key_check

    def asgi_app(self) -> FastAPI:
        return create_app(self)


def create_app(server: OpenAICompatServer) -> FastAPI:
    """Build the FastAPI ASGI app. Separate from the class so callers can
    mount /v1/audio/speech under an existing app instead of wrapping."""
    app = FastAPI(
        title='tts-openai-compat',
        description='OpenAI-compatible /v1/audio/speech proxy',
        version='0.1.0',
    )

    @app.post('/v1/audio/speech')
    async def speech(req: _SpeechRequest, authorization: Optional[str] = Header(default=None)):
        _check_auth(server, authorization)
        backend_voice = server.voice_map.get(req.voice, req.voice)
        backend_model = server.model_map.get(req.model, req.model)

        if req.response_format not in _CONTENT_TYPES:
            logger.warning(
                "Unrecognized response_format %r — defaulting to audio/mpeg.",
                req.response_format,
            )

        request = SynthesizeRequest(
            text=req.input,
            voice=backend_voice,
            backend_model=backend_model,
            response_format=req.response_format,
            speed=req.speed,
            instructions=req.instructions,
        )
        try:
            response: SynthesizeResponse = await server.backend.synthesize(request)
        except HTTPException:
            raise
        except Exception as exc:
            logger.exception("Backend synthesize failed")
            raise HTTPException(status_code=502, detail=str(exc))

        content_type = response.content_type or _CONTENT_TYPES.get(req.response_format, 'audio/mpeg')
        return Response(content=response.audio_bytes, media_type=content_type)

    @app.get('/v1/models')
    async def models():
        """Stubbed model list — OpenAI SDKs don't strictly require this for TTS,
        but some clients hit it on init. Returns the configured TTS models only."""
        return {
            'object': 'list',
            'data': [
                {'id': name, 'object': 'model', 'owned_by': 'tts-openai-compat'}
                for name in sorted(set(server.model_map.keys()))
            ],
        }

    @app.on_event('shutdown')
    async def _shutdown():
        try:
            await server.backend.close()
        except Exception:
            logger.exception("Backend.close() raised")

    return app


def _check_auth(server: OpenAICompatServer, authorization: Optional[str]) -> None:
    """Reject if the configured auth check fails. Otherwise no-op."""
    if not server.api_key and not server.api_key_check:
        return
    token = None
    if authorization and authorization.lower().startswith('bearer '):
        token = authorization.split(None, 1)[1].strip()
    if server.api_key_check is not None:
        if not server.api_key_check(token):
            raise HTTPException(status_code=401, detail='Invalid API key.')
        return
    if token != server.api_key:
        raise HTTPException(status_code=401, detail='Invalid API key.')
