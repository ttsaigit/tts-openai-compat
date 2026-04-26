"""Tests for the FastAPI app + voice/model mapping. Uses a stub Backend
that records the SynthesizeRequest it received so we can assert the
OpenAI-shape → backend-shape translation."""
import pytest

pytest.importorskip('fastapi')
from fastapi.testclient import TestClient  # noqa: E402

from tts_openai_compat import (  # noqa: E402
    Backend,
    SynthesizeRequest,
    SynthesizeResponse,
    OpenAICompatServer,
    build_voice_map,
)


class StubBackend(Backend):
    """Records the most recent SynthesizeRequest and returns deterministic bytes."""

    def __init__(self, audio: bytes = b'AUDIO', content_type: str = 'audio/mpeg', raise_exc: Exception = None):
        self.last: SynthesizeRequest | None = None
        self.audio = audio
        self.content_type = content_type
        self.raise_exc = raise_exc

    async def synthesize(self, request: SynthesizeRequest) -> SynthesizeResponse:
        self.last = request
        if self.raise_exc:
            raise self.raise_exc
        return SynthesizeResponse(audio_bytes=self.audio, content_type=self.content_type)


def _client(backend: Backend = None, **kwargs) -> TestClient:
    server = OpenAICompatServer(backend or StubBackend(), **kwargs)
    return TestClient(server.asgi_app())


def test_basic_speech_request_returns_audio():
    backend = StubBackend(audio=b'hello-bytes')
    client = _client(backend)
    r = client.post('/v1/audio/speech', json={
        'model': 'tts-1', 'voice': 'alloy', 'input': 'Hello world.'
    })
    assert r.status_code == 200
    assert r.content == b'hello-bytes'
    assert r.headers['content-type'].startswith('audio/mpeg')


def test_voice_and_model_get_mapped_to_backend_ids():
    backend = StubBackend()
    client = _client(backend)
    r = client.post('/v1/audio/speech', json={
        'model': 'tts-1', 'voice': 'alloy', 'input': 'Hi.', 'response_format': 'wav'
    })
    assert r.status_code == 200
    assert backend.last.voice == 'af_bella'         # default mapping
    assert backend.last.backend_model == 'kokoro'
    assert backend.last.response_format == 'wav'
    assert backend.last.text == 'Hi.'
    assert backend.last.speed == 1.0


def test_unknown_voice_passes_through():
    """Backends might want to expose their own voices directly — pass-through
    so callers can use OpenAI SDKs against backend voice ids."""
    backend = StubBackend()
    client = _client(backend)
    r = client.post('/v1/audio/speech', json={
        'model': 'tts-1', 'voice': 'my_custom_voice_42', 'input': 'Hi.'
    })
    assert r.status_code == 200
    assert backend.last.voice == 'my_custom_voice_42'


def test_voice_map_override():
    backend = StubBackend()
    custom_map = build_voice_map({'alloy': 'my_alloy_voice'})
    client = _client(backend, voice_map=custom_map)
    r = client.post('/v1/audio/speech', json={
        'model': 'tts-1', 'voice': 'alloy', 'input': 'Hi.'
    })
    assert r.status_code == 200
    assert backend.last.voice == 'my_alloy_voice'


def test_instructions_passes_through_for_gpt_4o_mini_tts():
    backend = StubBackend()
    client = _client(backend)
    r = client.post('/v1/audio/speech', json={
        'model': 'gpt-4o-mini-tts', 'voice': 'alloy', 'input': 'Hi.',
        'instructions': 'say it sarcastically',
    })
    assert r.status_code == 200
    assert backend.last.instructions == 'say it sarcastically'
    assert backend.last.backend_model == 'qwen3-tts'  # default model_map


def test_speed_clamping_via_pydantic_validator():
    """OpenAI accepts 0.25..4.0 — the request body validator should reject
    values outside that range."""
    client = _client()
    r = client.post('/v1/audio/speech', json={
        'model': 'tts-1', 'voice': 'alloy', 'input': 'Hi.', 'speed': 5.0
    })
    assert r.status_code == 422


def test_empty_input_rejected():
    client = _client()
    r = client.post('/v1/audio/speech', json={
        'model': 'tts-1', 'voice': 'alloy', 'input': ''
    })
    assert r.status_code == 422


def test_backend_error_returns_502():
    backend = StubBackend(raise_exc=RuntimeError("upstream is broken"))
    client = _client(backend)
    r = client.post('/v1/audio/speech', json={
        'model': 'tts-1', 'voice': 'alloy', 'input': 'Hi.'
    })
    assert r.status_code == 502
    assert 'upstream is broken' in r.json()['detail']


def test_api_key_required_when_configured():
    client = _client(api_key='secret-token')
    r = client.post('/v1/audio/speech', json={
        'model': 'tts-1', 'voice': 'alloy', 'input': 'Hi.'
    })
    assert r.status_code == 401

    r = client.post('/v1/audio/speech',
                    json={'model': 'tts-1', 'voice': 'alloy', 'input': 'Hi.'},
                    headers={'Authorization': 'Bearer secret-token'})
    assert r.status_code == 200


def test_api_key_check_callable():
    seen = []
    def check(token):
        seen.append(token)
        return token == 'right'
    client = _client(api_key_check=check)
    r = client.post('/v1/audio/speech',
                    json={'model': 'tts-1', 'voice': 'alloy', 'input': 'Hi.'},
                    headers={'Authorization': 'Bearer wrong'})
    assert r.status_code == 401
    r = client.post('/v1/audio/speech',
                    json={'model': 'tts-1', 'voice': 'alloy', 'input': 'Hi.'},
                    headers={'Authorization': 'Bearer right'})
    assert r.status_code == 200


def test_models_list_endpoint():
    client = _client()
    r = client.get('/v1/models')
    assert r.status_code == 200
    body = r.json()
    assert body['object'] == 'list'
    ids = {m['id'] for m in body['data']}
    assert 'tts-1' in ids
    assert 'gpt-4o-mini-tts' in ids


def test_unknown_response_format_still_returns_audio():
    backend = StubBackend(content_type='audio/mpeg')
    client = _client(backend)
    r = client.post('/v1/audio/speech', json={
        'model': 'tts-1', 'voice': 'alloy', 'input': 'Hi.', 'response_format': 'weird'
    })
    assert r.status_code == 200
    assert r.content == b'AUDIO'


def test_disallowed_construction_with_both_auth_modes():
    with pytest.raises(ValueError):
        OpenAICompatServer(StubBackend(), api_key='x', api_key_check=lambda _: True)


def test_constructing_voice_map_keeps_unset_defaults():
    m = build_voice_map({'alloy': 'custom-alloy'})
    assert m['alloy'] == 'custom-alloy'
    # Other OpenAI voices keep the default fallback
    assert m['echo'] == 'am_michael'
    assert m['nova'] == 'af_sarah'
