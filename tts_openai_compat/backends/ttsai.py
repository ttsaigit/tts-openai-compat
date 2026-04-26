"""TTSAiBackend — proxies to api.tts.ai. Useful when you want to expose
an OpenAI-compatible /v1/audio/speech surface but use TTS.ai as the engine.

Submits TTS jobs via /v1/tts/, polls /v1/speech/results/ until completion,
fetches the result_url, returns the audio bytes.
"""
from __future__ import annotations

import asyncio
import time
from typing import Optional

from ..backend import Backend, SynthesizeRequest, SynthesizeResponse


class TTSAiBackend(Backend):
    def __init__(
        self,
        api_key: str,
        base_url: str = 'https://api.tts.ai',
        poll_interval: float = 1.0,
        poll_timeout: float = 600.0,
        timeout: float = 180.0,
    ):
        try:
            import httpx
        except ImportError as e:
            raise ImportError(
                "httpx required. `pip install tts-openai-compat[ttsai]`."
            ) from e
        self._httpx = httpx
        self.api_key = api_key
        self.base_url = base_url.rstrip('/')
        self.poll_interval = poll_interval
        self.poll_timeout = poll_timeout
        self._client = httpx.AsyncClient(timeout=timeout)

    async def synthesize(self, request: SynthesizeRequest) -> SynthesizeResponse:
        body = {
            'text': request.text,
            'voice': request.voice,
            'model': request.backend_model,
            'format': request.response_format,
            'speed': request.speed,
        }
        if request.language:
            body['language'] = request.language
        if request.instructions:
            body['instructions'] = request.instructions
        body.update(request.extra)

        headers = {
            'Authorization': f'Bearer {self.api_key}',
            'Accept': 'application/json',
        }

        # Submit
        resp = await self._client.post(f'{self.base_url}/v1/tts/', json=body, headers=headers)
        resp.raise_for_status()
        data = resp.json()
        # Some shortcuts (server-side cache hit) return result inline
        if data.get('status') == 'completed' and data.get('result_url'):
            return await self._fetch(data['result_url'], request.response_format)
        uuid = data.get('uuid')
        if not uuid:
            raise RuntimeError(f'TTS.ai response missing uuid: {data}')

        # Poll
        deadline = time.monotonic() + self.poll_timeout
        while time.monotonic() < deadline:
            await asyncio.sleep(self.poll_interval)
            r = await self._client.get(
                f'{self.base_url}/v1/speech/results/',
                params={'uuid': uuid},
                headers=headers,
            )
            r.raise_for_status()
            poll = r.json()
            status = poll.get('status', '')
            if status == 'completed' and poll.get('result_url'):
                return await self._fetch(poll['result_url'], request.response_format)
            if status == 'failed':
                raise RuntimeError(f"TTS.ai job {uuid} failed: {poll.get('message', poll.get('error', 'unknown error'))}")

        raise TimeoutError(f'TTS.ai job {uuid} did not complete within {self.poll_timeout}s')

    async def _fetch(self, url: str, response_format: str) -> SynthesizeResponse:
        r = await self._client.get(url)
        r.raise_for_status()
        # Trust the server's content-type; fall back to format-derived MIME.
        content_type = r.headers.get('content-type') or _content_type_for(response_format)
        return SynthesizeResponse(audio_bytes=r.content, content_type=content_type)

    async def close(self) -> None:
        await self._client.aclose()


def _content_type_for(fmt: str) -> str:
    return {
        'mp3': 'audio/mpeg', 'wav': 'audio/wav', 'flac': 'audio/flac',
        'ogg': 'audio/ogg', 'opus': 'audio/ogg', 'aac': 'audio/aac', 'pcm': 'audio/pcm',
    }.get(fmt, 'audio/mpeg')
