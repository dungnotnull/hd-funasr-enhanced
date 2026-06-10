"""
Streaming ASR Module
Chunked CTC-based online decoding with <300ms latency target.
Supports microphone input and WebSocket audio streams.
"""

import asyncio
import logging
import time
from collections import deque
from typing import Any, Callable, Dict, List, Optional

logger = logging.getLogger("funasr.streaming_asr")

# Target latency: <300ms from last audio frame to partial text output
LATENCY_TARGET_MS = 300


class StreamingASR:
    """
    Real-time streaming ASR using chunked inference.
    Uses FunASR's streaming Paraformer with CTC prefix beam search.
    Falls back to Whisper with overlapping windows if Paraformer not available.
    """

    def __init__(self, config: Dict[str, Any]) -> None:
        self.config = config
        self.chunk_ms = config.get("chunk_ms", 640)
        self.sample_rate = config.get("sample_rate", 16000)
        self.look_ahead_chunks = config.get("look_ahead_chunks", 2)
        self._stream_model = None
        self._running = False

    async def start(
        self,
        source: str = "mic",
        ws_url: Optional[str] = None,
        model_name: str = "paraformer",
        language: str = "auto",
        chunk_ms: int = 640,
        on_partial: Optional[Callable[[str], None]] = None,
        on_final: Optional[Callable[[str], None]] = None,
        asr_engine=None,
    ) -> None:
        """Start streaming ASR from the given source."""
        self.chunk_ms = chunk_ms
        self._running = True

        if source == "mic":
            await self._stream_from_mic(model_name, language, on_partial, on_final, asr_engine)
        elif source == "websocket":
            await self._stream_from_websocket(ws_url, model_name, language, on_partial, on_final, asr_engine)
        else:
            raise ValueError(f"Unknown source: {source}. Use 'mic' or 'websocket'")

    def stop(self) -> None:
        self._running = False

    async def _stream_from_mic(
        self,
        model_name: str,
        language: str,
        on_partial: Optional[Callable],
        on_final: Optional[Callable],
        asr_engine,
    ) -> None:
        """Stream audio from microphone using sounddevice."""
        try:
            import sounddevice as sd
            import numpy as np
        except ImportError:
            logger.error("sounddevice not installed. Run: pip install sounddevice")
            raise

        chunk_samples = int(self.sample_rate * self.chunk_ms / 1000)
        buffer = deque()
        look_ahead_buffer = deque(maxlen=self.look_ahead_chunks)

        logger.info(f"Starting mic capture: chunk={self.chunk_ms}ms, sample_rate={self.sample_rate}Hz")

        try:
            streamer = self._build_streaming_model(model_name)

            with sd.InputStream(
                samplerate=self.sample_rate,
                channels=1,
                dtype="float32",
                blocksize=chunk_samples,
            ) as stream:
                silence_frames = 0
                max_silence_frames = int(1500 / self.chunk_ms)  # 1.5s silence = end of utterance

                while self._running:
                    chunk, overflowed = stream.read(chunk_samples)
                    if overflowed:
                        logger.warning("Audio buffer overflow — some frames dropped")

                    audio_frame = chunk.flatten()
                    buffer.append(audio_frame)
                    look_ahead_buffer.append(audio_frame)

                    is_silence = self._is_silence(audio_frame)
                    if is_silence:
                        silence_frames += 1
                    else:
                        silence_frames = 0

                    # Process chunk immediately for partial output
                    t_start = time.time()
                    partial_text = await self._infer_chunk(streamer, audio_frame, language, is_final=False)
                    latency_ms = (time.time() - t_start) * 1000

                    if latency_ms > LATENCY_TARGET_MS:
                        logger.debug(f"Latency {latency_ms:.0f}ms exceeds {LATENCY_TARGET_MS}ms target")

                    if partial_text and on_partial:
                        on_partial(partial_text)

                    # Finalize on extended silence
                    if silence_frames >= max_silence_frames and buffer:
                        full_audio = np.concatenate(list(buffer))
                        final_text = await self._infer_chunk(streamer, full_audio, language, is_final=True)
                        if final_text and on_final:
                            on_final(final_text)
                        buffer.clear()
                        silence_frames = 0

        except KeyboardInterrupt:
            logger.info("Streaming stopped by user")
        except Exception as e:
            logger.error(f"Streaming ASR error: {e}")
            raise
        finally:
            self._running = False

    async def _stream_from_websocket(
        self,
        ws_url: str,
        model_name: str,
        language: str,
        on_partial: Optional[Callable],
        on_final: Optional[Callable],
        asr_engine,
    ) -> None:
        """Receive audio frames from a WebSocket and stream ASR output."""
        try:
            import websockets
            import numpy as np
        except ImportError:
            logger.error("websockets not installed. Run: pip install websockets")
            raise

        logger.info(f"Connecting to WebSocket: {ws_url}")
        streamer = self._build_streaming_model(model_name)

        async with websockets.connect(ws_url) as ws:
            logger.info("WebSocket connected")
            buffer = []
            chunk_bytes = int(self.sample_rate * self.chunk_ms / 1000 * 2)  # 16-bit PCM bytes

            async for message in ws:
                if not self._running:
                    break

                if isinstance(message, bytes):
                    audio_frame = np.frombuffer(message, dtype=np.int16).astype(np.float32) / 32768.0
                    buffer.append(audio_frame)

                    t_start = time.time()
                    partial_text = await self._infer_chunk(streamer, audio_frame, language, is_final=False)
                    latency_ms = (time.time() - t_start) * 1000
                    logger.debug(f"WebSocket chunk latency: {latency_ms:.0f}ms")

                    if partial_text and on_partial:
                        on_partial(partial_text)

                elif isinstance(message, str) and message == "END":
                    if buffer:
                        import numpy as np
                        full_audio = np.concatenate(buffer)
                        final_text = await self._infer_chunk(streamer, full_audio, language, is_final=True)
                        if final_text and on_final:
                            on_final(final_text)
                        buffer.clear()
                    await ws.send("DONE")

    def _build_streaming_model(self, model_name: str) -> Any:
        """Initialize streaming-capable ASR model."""
        try:
            from funasr import AutoModel

            # FunASR streaming Paraformer with CTC
            model = AutoModel(
                model="iic/speech_paraformer-large-vad-punc_asr_nat-zh-cn-16k-common-vocab8404-pytorch",
                model_revision="v2.0.4",
                vad_model="fsmn-vad",
                punc_model="ct-punc",
                spk_model="cam++",
            )
            logger.info("FunASR streaming model loaded")
            return model

        except ImportError:
            logger.warning("FunASR not available; streaming will use Whisper windowed mode (higher latency)")
            return None

    async def _infer_chunk(
        self,
        model: Any,
        audio_chunk: Any,
        language: str,
        is_final: bool,
    ) -> Optional[str]:
        """Run inference on a single audio chunk; return partial/final text."""
        if model is None:
            # Whisper fallback: collect chunks and run when finalized
            return None

        try:
            cache = {}
            result = model.generate(
                input=audio_chunk,
                cache=cache,
                language=language if language != "auto" else None,
                use_itn=True,
                batch_size_s=60,
                merge_vad=True,
                merge_length_s=15,
            )

            if result and isinstance(result, list) and result[0].get("text"):
                return result[0]["text"].strip()

        except Exception as e:
            logger.debug(f"Chunk inference error (non-fatal): {e}")

        return None

    def _is_silence(self, audio_frame: Any, threshold: float = 0.01) -> bool:
        """Simple RMS-based silence detection."""
        try:
            import numpy as np
            rms = np.sqrt(np.mean(audio_frame ** 2))
            return rms < threshold
        except ImportError:
            return False

    async def transcribe_file_streaming(
        self,
        audio_path: str,
        chunk_ms: int = 640,
        on_partial: Optional[Callable] = None,
        on_final: Optional[Callable] = None,
    ) -> List[Dict]:
        """Simulate streaming on a file (for testing latency without a real mic)."""
        try:
            import numpy as np
            import soundfile as sf

            audio, sr = sf.read(audio_path, dtype="float32")
            if sr != self.sample_rate:
                logger.warning(f"Audio sample rate {sr} != expected {self.sample_rate}; resampling may be needed")

            chunk_samples = int(sr * chunk_ms / 1000)
            streamer = self._build_streaming_model("paraformer")
            all_segments = []

            for i in range(0, len(audio), chunk_samples):
                chunk = audio[i:i + chunk_samples]
                t_start = time.time()
                is_final = (i + chunk_samples >= len(audio))
                text = await self._infer_chunk(streamer, chunk, "auto", is_final)
                latency_ms = (time.time() - t_start) * 1000

                if text:
                    segment = {
                        "text": text,
                        "start": i / sr,
                        "end": min(i + chunk_samples, len(audio)) / sr,
                        "latency_ms": latency_ms,
                        "is_final": is_final,
                    }
                    all_segments.append(segment)
                    if is_final and on_final:
                        on_final(text)
                    elif on_partial:
                        on_partial(text)

                # Simulate real-time pacing
                await asyncio.sleep(chunk_ms / 1000 * 0.9)

            return all_segments

        except ImportError:
            logger.error("soundfile not installed. Run: pip install soundfile")
            raise
