"""NVIDIA Riva STT and TTS builders (Pipecat 1.17.0 `pipecat.services.nvidia`).

Includes `ResilientNvidiaSTTService` and `ResilientNvidiaTTSService`, which enforce
explicit stream/request timeouts and classify gRPC/HTTP errors as permanent so Pipecat's
`ServiceSwitcherStrategyFailover` switches immediately instead of looping or suffering
silent turns.
"""

from __future__ import annotations

import asyncio
from collections.abc import AsyncGenerator

import grpc
import riva.client.proto.riva_tts_pb2 as rtts
from loguru import logger
from pipecat.frames.frames import ErrorFrame, Frame, TTSAudioRawFrame
from pipecat.services.nvidia.stt import AudioChunkIterator, NvidiaSTTService
from pipecat.services.nvidia.tts import NvidiaTTSService, _SynthesisStreamState
from pipecat.transcriptions.language import Language
from pipecat.utils.errors import ErrorCategory

from voice_gateway.config import Secrets, STTProviderSpec, TTSProviderSpec
from voice_gateway.providers.failover import classify_provider_error

DEFAULT_NVIDIA_STT_TIMEOUT_S = 30.0
DEFAULT_NVIDIA_TTS_TIMEOUT_S = 15.0


def _parse_language(code: str | None) -> Language:
    if not code:
        return Language.EN_US
    try:
        return Language(code)
    except ValueError:
        logger.warning(
            f"Unrecognized NVIDIA Riva language code {code!r}; "
            f"falling back to {Language.EN_US.value}"
        )
        return Language.EN_US


class ResilientNvidiaSTTService(NvidiaSTTService):
    """NvidiaSTTService with failover-ready error classification and bounded reconnects."""

    def __init__(
        self,
        *,
        stream_timeout_s: float = DEFAULT_NVIDIA_STT_TIMEOUT_S,
        max_consecutive_reconnects: int = 2,
        **kwargs,
    ) -> None:
        super().__init__(**kwargs)
        self._stream_timeout_s = max(0.1, stream_timeout_s)
        self._max_consecutive_reconnects = max(0, max_consecutive_reconnects)
        self._consecutive_drops = 0

    async def _handle_response(self, response, *, speaker_diarization: bool = False):
        self._consecutive_drops = 0
        await super()._handle_response(response, speaker_diarization=speaker_diarization)

    async def _do_reconnect(self):
        await asyncio.wait_for(super()._do_reconnect(), timeout=self._stream_timeout_s)

    async def _reconnect(self):
        try:
            await super()._reconnect()
        except TimeoutError as exc:
            await self.push_error(
                error_msg=f"{self} reconnect timed out after {self._stream_timeout_s}s",
                exception=exc,
                category=ErrorCategory.CONNECTIVITY,
                force_treat_as_permanent=True,
            )

    async def _handle_stream_drop(self, iterator: AudioChunkIterator, reason: str):
        await self._handle_stream_drop_with_exc(iterator, reason, None)

    async def _handle_stream_drop_with_exc(
        self,
        iterator: AudioChunkIterator,
        reason: str,
        exc: BaseException | None,
    ) -> None:
        if iterator.closed or iterator is not self._audio_iterator:
            return

        category, should_failover, _is_timeout = classify_provider_error(exc, reason)
        if should_failover:
            logger.error(f"{self} permanent/failover stream error: {reason}")
            await self.push_error(
                error_msg=f"{self} stream error: {reason}",
                exception=exc if isinstance(exc, Exception) else None,
                category=category,
                force_treat_as_permanent=True,
            )
            return

        self._consecutive_drops += 1
        if self._consecutive_drops > self._max_consecutive_reconnects:
            logger.error(
                f"{self} exceeded max consecutive reconnects "
                f"({self._max_consecutive_reconnects}): {reason}"
            )
            await self.push_error(
                error_msg=f"{self} stream repeatedly dropped: {reason}",
                exception=exc if isinstance(exc, Exception) else None,
                category=ErrorCategory.CONNECTIVITY,
                force_treat_as_permanent=True,
            )
            return

        logger.warning(
            f"{self} stream dropped ({self._consecutive_drops}/"
            f"{self._max_consecutive_reconnects}): {reason}"
        )
        await self._request_reconnect()

    def _response_handler(self, iterator: AudioChunkIterator, config):
        drop_reason: str | None = None
        drop_exc: BaseException | None = None
        try:
            asr_service = self._asr_service
            assert asr_service is not None, "ASR service not initialized"
            speaker_diarization = bool(
                config and config.config.diarization_config.enable_speaker_diarization
            )
            responses = asr_service.streaming_response_generator(
                audio_chunks=iterator,
                streaming_config=config,
            )
            for response in responses:
                if not response.results:
                    continue
                asyncio.run_coroutine_threadsafe(
                    self._handle_response(
                        response,
                        speaker_diarization=speaker_diarization,
                    ),
                    self.get_event_loop(),
                )
            drop_reason = "server closed the gRPC stream"
        except grpc.RpcError as e:
            drop_exc = e
            status = e.code().name if hasattr(e, "code") else "UNKNOWN"
            details = e.details() if hasattr(e, "details") else str(e)
            drop_reason = f"gRPC {status}: {details}"
        except Exception as e:
            drop_exc = e
            drop_reason = str(e)
            logger.error(f"{self} unexpected streaming error: {e}")

        if drop_reason:
            asyncio.run_coroutine_threadsafe(
                self._handle_stream_drop_with_exc(iterator, drop_reason, drop_exc),
                self.get_event_loop(),
            )


class ResilientNvidiaTTSService(NvidiaTTSService):
    """NvidiaTTSService with explicit RPC/stream timeouts and immediate failover errors."""

    def __init__(
        self,
        *,
        request_timeout_s: float = DEFAULT_NVIDIA_TTS_TIMEOUT_S,
        setup_timeout_s: float | None = None,
        **kwargs,
    ) -> None:
        super().__init__(**kwargs)
        self._request_timeout_s = max(0.1, request_timeout_s)
        self._setup_timeout_s = (
            max(0.1, setup_timeout_s)
            if setup_timeout_s is not None
            else min(5.0, self._request_timeout_s)
        )
        self._startup_config_error: Exception | None = None
        self._config_loaded: bool = False

    async def setup(self, setup) -> None:
        """Initialize client without blocking pipeline StartFrame on GetRivaSynthesisConfig."""
        await super(NvidiaTTSService, self).setup(setup)
        self._initialize_client()
        self._config = None
        self._config_loaded = False
        self._load_zero_shot_audio_prompt()
        logger.debug(
            f"Initialized {self} with model: {self._settings.model} (lazy synthesis config)"
        )

    async def _create_synthesis_config(self):
        """Fetch synthesis config with a bounded timeout; defer failures to run_tts failover."""
        if not self._service:
            self._startup_config_error = RuntimeError("TTS service not initialized")
            return None
        try:
            config = await asyncio.wait_for(
                asyncio.to_thread(
                    self._service.stub.GetRivaSynthesisConfig,
                    rtts.RivaSynthesisConfigRequest(),  # pyright: ignore[reportAttributeAccessIssue]
                    metadata=self._service.auth.get_auth_metadata(),
                    timeout=self._setup_timeout_s,
                ),
                timeout=self._setup_timeout_s + 1.0,
            )
            self._startup_config_error = None
            return config
        except Exception as exc:
            self._startup_config_error = exc
            logger.warning(
                f"{self} synthesis config fetch failed in setup ({exc}); "
                f"will trigger failover on synthesis"
            )
            return None

    def _synthesis_handler(self, state: _SynthesisStreamState):
        assert self._service is not None, "TTS service not initialized"

        event_loop = self.get_event_loop()
        base_req = self._build_base_request()

        def request_generator():
            while True:
                if state.stop_event.is_set():
                    break
                text = state.text_queue.get()
                if text is None or state.stop_event.is_set():
                    break
                base_req.text = text
                yield base_req

        try:
            call = self._service.stub.SynthesizeOnline(
                request_generator(),
                metadata=self._service.auth.get_auth_metadata(),
                timeout=self._request_timeout_s,
            )
            state.rpc_call = call

            for resp in call:
                if state.stop_event.is_set():
                    break
                asyncio.run_coroutine_threadsafe(state.response_queue.put(resp), event_loop)
        except Exception as e:
            if not state.stop_event.is_set():
                logger.error(f"{self} gRPC synthesis stream error: {e}")
                asyncio.run_coroutine_threadsafe(state.response_queue.put(e), event_loop)
        finally:
            state.rpc_call = None
            asyncio.run_coroutine_threadsafe(state.response_queue.put(None), event_loop)

    async def _process_responses(self, state: _SynthesisStreamState):
        """Consume gRPC responses with timeout and failover-ready permanent error reporting."""
        while True:
            try:
                item = await asyncio.wait_for(
                    state.response_queue.get(), timeout=self._request_timeout_s
                )
            except TimeoutError as exc:
                if self._stream_state is state and not state.stop_event.is_set():
                    state.stop_event.set()
                    self._cancel_stream_call(state)
                    if self.audio_context_available(state.context_id):
                        await self.remove_audio_context(state.context_id)
                    await self.push_error(
                        error_msg=f"{self} synthesis timed out after {self._request_timeout_s}s",
                        exception=exc,
                        category=ErrorCategory.CONNECTIVITY,
                        force_treat_as_permanent=True,
                    )
                break

            if item is None:
                if self.audio_context_available(state.context_id):
                    await self.remove_audio_context(state.context_id)
                break
            if isinstance(item, Exception):
                if self._stream_state is state and not state.stop_event.is_set():
                    category, should_failover, _is_timeout = classify_provider_error(
                        item, str(item)
                    )
                    if self.audio_context_available(state.context_id):
                        await self.remove_audio_context(state.context_id)
                    await self.push_error(
                        error_msg=f"{self} synthesis error: {item}",
                        exception=item,
                        category=category,
                        force_treat_as_permanent=should_failover or True,
                    )
                break

            if self._stream_state is not state:
                continue

            await self.stop_ttfb_metrics()
            frame = TTSAudioRawFrame(
                audio=item.audio,
                sample_rate=self.sample_rate,
                num_channels=1,
                context_id=state.context_id,
            )
            await self.append_to_audio_context(state.context_id, frame)

        if self._stream_state is state and not state.stop_event.is_set():
            self._stream_state = None

    async def run_tts(self, text: str, context_id: str) -> AsyncGenerator[Frame | None, None]:
        if not self._config_loaded and self._startup_config_error is None:
            self._config = await self._create_synthesis_config()
            self._config_loaded = True
        if self._startup_config_error is not None:
            exc = self._startup_config_error
            category, _should_failover, _is_timeout = classify_provider_error(exc, str(exc))
            await self.push_error(
                error_msg=f"{self} startup config unavailable: {exc}",
                exception=exc,
                category=category,
                force_treat_as_permanent=True,
            )
            return
        gen = super().run_tts(text, context_id)
        try:
            while True:
                try:
                    frame = await asyncio.wait_for(gen.__anext__(), timeout=self._request_timeout_s)
                except StopAsyncIteration:
                    break
                except TimeoutError as exc:
                    await self.push_error(
                        error_msg=f"{self} TTS request timed out after {self._request_timeout_s}s",
                        exception=exc,
                        category=ErrorCategory.CONNECTIVITY,
                        force_treat_as_permanent=True,
                    )
                    return
                if isinstance(frame, ErrorFrame):
                    category, should_failover, _is_timeout = classify_provider_error(
                        frame.exception, frame.error
                    )
                    if should_failover:
                        await self.push_error(
                            error_msg=frame.error,
                            exception=frame.exception,
                            category=category,
                            force_treat_as_permanent=True,
                        )
                        return
                yield frame
        except Exception as exc:
            category, should_failover, _is_timeout = classify_provider_error(exc, str(exc))
            await self.push_error(
                error_msg=f"{self} TTS error: {exc}",
                exception=exc,
                category=category,
                force_treat_as_permanent=should_failover or True,
            )
        finally:
            await gen.aclose()


def build_nvidia_stt(spec: STTProviderSpec, secrets: Secrets) -> NvidiaSTTService:
    api_key = secrets.nvidia_api_key.get_secret_value() if secrets.nvidia_api_key else None
    if spec.nvidia_use_ssl and not api_key:
        raise ValueError(
            "NVIDIA_API_KEY must be set in environment / .env for NVIDIA cloud STT "
            "(or set nvidia_use_ssl=false for a local Riva server)"
        )

    lang = _parse_language(spec.languages[0] if spec.languages else "en-US")
    settings_kwargs: dict = {
        "language": lang,
        "interim_results": True,
        "automatic_punctuation": True,
    }
    if spec.vocabulary:
        settings_kwargs["boosted_lm_words"] = list(spec.vocabulary)

    return ResilientNvidiaSTTService(
        api_key=api_key,
        server=spec.nvidia_server,
        use_ssl=spec.nvidia_use_ssl,
        model_function_map={
            "function_id": spec.nvidia_function_id,
            "model_name": spec.model,
        },
        sample_rate=16000,
        settings=NvidiaSTTService.Settings(**settings_kwargs),
    )


def build_nvidia_tts(spec: TTSProviderSpec, secrets: Secrets) -> NvidiaTTSService:
    api_key = secrets.nvidia_api_key.get_secret_value() if secrets.nvidia_api_key else None
    if spec.nvidia_use_ssl and not api_key:
        raise ValueError(
            "NVIDIA_API_KEY must be set in environment / .env for NVIDIA cloud TTS "
            "(or set nvidia_use_ssl=false for a local Riva server)"
        )

    lang = _parse_language(spec.language)
    return ResilientNvidiaTTSService(
        api_key=api_key,
        server=spec.nvidia_server,
        use_ssl=spec.nvidia_use_ssl,
        sample_rate=spec.sample_rate,
        model_function_map={
            "function_id": spec.nvidia_function_id,
            "model_name": spec.model,
        },
        settings=NvidiaTTSService.Settings(
            voice=spec.voice,
            language=lang,
        ),
    )
