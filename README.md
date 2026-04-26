# tts-openai-compat

**Drop-in OpenAI-compatible `/v1/audio/speech` server** for any TTS engine. Wire-compatible with the OpenAI Python / JS / Go / Ruby / community SDKs — your existing OpenAI code works against your own TTS service unchanged.

```python
from openai import OpenAI

client = OpenAI(api_key='whatever', base_url='http://localhost:8000/v1')
audio = client.audio.speech.create(
    model='tts-1', voice='alloy', input='Hello world.',
)
audio.stream_to_file('hello.mp3')
```

## Why

OpenAI's `/v1/audio/speech` is the de-facto API shape for TTS — most third-party tools, agent frameworks, and integrations speak it natively. If your TTS engine only exposes a custom REST API, you lose access to that ecosystem. This is the smallest possible adapter that fronts any backend with the OpenAI shape.

## Install

```bash
pip install tts-openai-compat[server]            # FastAPI server only
pip install tts-openai-compat[server,ttsai]      # also bundle the TTS.ai backend
pip install tts-openai-compat[all]               # everything
```

## 30-second setup with TTS.ai as the backend

```python
# server.py
from tts_openai_compat import OpenAICompatServer
from tts_openai_compat.backends import TTSAiBackend
import os

backend = TTSAiBackend(api_key=os.environ['TTSAI_API_KEY'])
server = OpenAICompatServer(backend=backend, api_key='my-shared-secret')
app = server.asgi_app()
```

```bash
uvicorn server:app --host 0.0.0.0 --port 8000
```

Now any OpenAI SDK pointed at `http://your-host:8000/v1` synthesises through TTS.ai.

## Custom backend (any TTS engine)

```python
from tts_openai_compat import Backend, SynthesizeRequest, SynthesizeResponse, OpenAICompatServer

class MyKokoroBackend(Backend):
    async def synthesize(self, request: SynthesizeRequest) -> SynthesizeResponse:
        # `request.text`, `request.voice`, `request.backend_model`, `request.speed`,
        # `request.response_format`, `request.instructions` are already mapped from
        # the OpenAI shape via voice_map / model_map.
        wav_bytes = await my_kokoro_engine.synth(request.text, request.voice, request.speed)
        return SynthesizeResponse(audio_bytes=wav_bytes, content_type='audio/wav')

server = OpenAICompatServer(MyKokoroBackend())
app = server.asgi_app()
```

## Voice + model mapping

OpenAI ships six voice names (`alloy`, `echo`, `fable`, `onyx`, `nova`, `shimmer`) and three model names (`tts-1`, `tts-1-hd`, `gpt-4o-mini-tts`). Map them to your backend's voice / model ids:

```python
from tts_openai_compat import OpenAICompatServer, build_voice_map

server = OpenAICompatServer(
    backend=backend,
    voice_map=build_voice_map({
        'alloy':   'my_voice_a',
        'echo':    'my_voice_b',
        # any of the six OpenAI names you don't override fall back to defaults
    }),
    model_map={
        'tts-1':           'kokoro',
        'tts-1-hd':        'chatterbox',
        'gpt-4o-mini-tts': 'qwen3-tts',  # supports `instructions`
    },
)
```

Unknown OpenAI voice / model names are passed through to the backend unchanged so callers can reference your backend's own ids directly.

## Auth

Two modes (mutually exclusive):

```python
# Single shared key
OpenAICompatServer(backend, api_key='secret-token')

# Multi-tenant — your validator decides
def check(token: str | None) -> bool:
    return token in load_active_keys()
OpenAICompatServer(backend, api_key_check=check)
```

Or omit both for unauthenticated dev mode.

## API surface

| endpoint | method | OpenAI parity |
|---|---|---|
| `/v1/audio/speech` | POST | full |
| `/v1/models` | GET | minimal stub — lists configured TTS models |

The OpenAI request body is fully validated by Pydantic — `speed` is clamped 0.25..4.0, `input` is required and ≤10M chars. `instructions` is forwarded for backends that honor it (e.g. `gpt-4o-mini-tts` style style cues).

## License

Apache-2.0. See `LICENSE`.

## Origin

Distilled from [TTS.ai](https://tts.ai)'s production OpenAI-compat shim (`/v1/audio/speech` mounted at `tts.ai`). The internal version routes directly to the GPU dispatcher; this open extract abstracts the backend so anyone can wire their own engine.
