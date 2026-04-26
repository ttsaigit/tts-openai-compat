"""Bundled Backend implementations.

* TTSAiBackend — proxies to api.tts.ai using the existing REST contract.
                 Useful when you want to expose an OpenAI-compatible
                 surface but use TTS.ai as the engine.

Other backends ship as separate optional implementations to keep the
core dependency-light. Implement Backend yourself for custom engines.
"""
from .ttsai import TTSAiBackend

__all__ = ['TTSAiBackend']
