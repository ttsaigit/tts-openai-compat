"""Backend interface — implement this to plug your TTS engine into the
OpenAI-compatible server."""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Optional


@dataclass
class SynthesizeRequest:
    """Normalized TTS request — what the OpenAI request shape gets translated to.

    Backends should treat unknown fields as ignorable; new fields may be added
    in a backwards-compatible way (caller-side `**vars(request)` will keep
    working if you stick to dataclass fields).
    """
    text: str
    voice: str                          # backend voice id (already mapped from OpenAI voice name)
    backend_model: str                  # backend model id (already mapped from OpenAI model name)
    response_format: str = 'mp3'        # mp3 (default OpenAI), wav, flac, ogg, opus, aac, pcm
    speed: float = 1.0                  # OpenAI accepts 0.25..4.0
    language: Optional[str] = None      # ISO; OpenAI doesn't expose this but backends may need it
    instructions: Optional[str] = None  # OpenAI gpt-4o-mini-tts adds this; pass-through for backends that honor it
    extra: dict = field(default_factory=dict)  # backend-specific knobs


@dataclass
class SynthesizeResponse:
    """Backend's reply. `audio_bytes` is the raw audio in the requested
    response_format. Set `content_type` if it differs from the default
    audio/mpeg / audio/wav / etc."""
    audio_bytes: bytes
    content_type: str = 'audio/mpeg'


class Backend(ABC):
    """Implement this to plug your TTS engine into the OpenAI-compatible server."""

    @abstractmethod
    async def synthesize(self, request: SynthesizeRequest) -> SynthesizeResponse:
        """Synthesize speech from a normalized request. Return audio bytes."""
        raise NotImplementedError

    async def close(self) -> None:
        """Optional cleanup hook called on app shutdown. Subclasses with
        network clients (httpx, aiohttp, gRPC) should override."""
        pass
