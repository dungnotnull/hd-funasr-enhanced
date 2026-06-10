"""
funasr-enhanced — Core Orchestrator
Coordinates ASR engine, diarization, transcript processing, and memory management.
"""

import asyncio
import logging
import time
import uuid
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

logger = logging.getLogger("funasr.orchestrator")


class ASROrchestrator:
    """Main orchestration loop: routes audio through ASR → diarization → processing → export."""

    def __init__(self, config: Dict[str, Any]) -> None:
        self.config = config
        self.asr_engine = None
        self.streaming_asr = None
        self.diarization_engine = None
        self.transcript_processor = None
        self.memory_manager = None
        self._initialized = False

    async def initialize(self) -> None:
        """Lazy-initialize all modules to avoid blocking startup."""
        if self._initialized:
            return

        from agent.modules.asr_engine import ASREngine
        from agent.modules.streaming_asr import StreamingASR
        from agent.modules.diarization_engine import DiarizationEngine
        from agent.modules.transcript_processor import TranscriptProcessor
        from agent.memory.memory_manager import MemoryManager

        self.memory_manager = MemoryManager(self.config.get("memory", {}))
        await self.memory_manager.initialize()

        self.asr_engine = ASREngine(self.config.get("asr", {}), self.memory_manager)
        self.streaming_asr = StreamingASR(self.config.get("streaming", {}))
        self.diarization_engine = DiarizationEngine(self.config.get("diarization", {}))
        self.transcript_processor = TranscriptProcessor(
            self.config.get("processing", {}), self.memory_manager
        )

        self._initialized = True
        logger.info("Orchestrator initialized with all modules")

    async def transcribe(
        self,
        audio_path: str,
        model: str = "paraformer",
        language: str = "auto",
        domain: Optional[str] = None,
        glossary: Optional[Dict] = None,
        diarize: bool = True,
        num_speakers: Optional[int] = None,
        output_formats: List[str] = None,
        output_dir: str = "./output",
        skip_llm: bool = False,
    ) -> Dict[str, Any]:
        """Full batch transcription pipeline."""
        session_id = str(uuid.uuid4())[:8]
        start_time = time.time()
        output_formats = output_formats or ["srt", "json"]

        logger.info(f"[{session_id}] Starting transcription: {audio_path} | model={model} | diarize={diarize}")

        # Quality gate 1: validate input
        audio_file = Path(audio_path)
        if not audio_file.exists():
            raise FileNotFoundError(f"Audio file not found: {audio_path}")

        # Step 1: ASR inference
        logger.info(f"[{session_id}] Step 1/4: ASR inference ({model})")
        segments = await self.asr_engine.transcribe(
            audio_path=str(audio_file),
            model_name=model,
            language=language,
        )

        # Quality gate 2: ASR produced output
        if not segments:
            logger.warning(f"[{session_id}] ASR returned empty transcript — falling back to alternative model")
            fallback_model = "whisper" if model == "paraformer" else "paraformer"
            segments = await self.asr_engine.transcribe(audio_path=str(audio_file), model_name=fallback_model, language=language)

        # Step 2: Speaker diarization
        diarized_segments = segments
        num_speakers_detected = 1
        if diarize:
            logger.info(f"[{session_id}] Step 2/4: Speaker diarization")
            try:
                diarized_segments, num_speakers_detected = await self.diarization_engine.diarize(
                    audio_path=str(audio_file),
                    asr_segments=segments,
                    num_speakers=num_speakers,
                    session_id=session_id,
                )
            except Exception as e:
                logger.warning(f"[{session_id}] Diarization failed ({e}); proceeding with single-speaker transcript")
                diarized_segments = segments
                num_speakers_detected = 1

        # Step 3: Transcript post-processing
        logger.info(f"[{session_id}] Step 3/4: Transcript post-processing")
        processed = await self.transcript_processor.process(
            segments=diarized_segments,
            domain=domain,
            glossary=glossary,
            skip_llm=skip_llm,
        )

        # Quality gate 3: correction token change rate
        if not skip_llm and processed.get("correction_applied"):
            change_rate = processed.get("token_change_rate", 0)
            if change_rate > 0.15:
                logger.warning(f"[{session_id}] LLM correction changed {change_rate:.1%} of tokens (>15% threshold) — using uncorrected")
                processed["corrected_segments"] = diarized_segments

        # Step 4: Export
        logger.info(f"[{session_id}] Step 4/4: Exporting to {output_formats}")
        output_path = Path(output_dir) / session_id
        output_path.mkdir(parents=True, exist_ok=True)

        export_paths = await self.transcript_processor.export(
            processed=processed,
            output_dir=str(output_path),
            formats=output_formats,
            session_id=session_id,
        )

        # Generate meeting summary if diarized
        summary_path = None
        if diarize and not skip_llm and "md" in output_formats:
            try:
                summary = await self.generate_summary(processed["corrected_segments"])
                summary_path = str(output_path / f"{session_id}_summary.md")
                Path(summary_path).write_text(summary, encoding="utf-8")
            except Exception as e:
                logger.warning(f"[{session_id}] Summary generation failed: {e}")

        # Persist session to memory
        duration = time.time() - start_time
        session_data = {
            "session_id": session_id,
            "audio_path": str(audio_path),
            "model": model,
            "language": language,
            "domain": domain,
            "duration_seconds": audio_file.stat().st_size / (16000 * 2),  # estimate from file size
            "processing_time": duration,
            "num_speakers": num_speakers_detected,
            "output_dir": str(output_path),
            "export_paths": export_paths,
        }
        await self.memory_manager.save_session(session_data)

        logger.info(f"[{session_id}] Complete in {duration:.1f}s")
        return {
            **session_data,
            "summary_path": summary_path,
            "estimated_wer": None,  # set during benchmark mode
        }

    async def stream(
        self,
        source: str = "mic",
        ws_url: Optional[str] = None,
        model: str = "paraformer",
        language: str = "auto",
        chunk_ms: int = 640,
        on_partial: Optional[Callable[[str], None]] = None,
        on_final: Optional[Callable[[str], None]] = None,
    ) -> None:
        """Real-time streaming ASR from microphone or WebSocket."""
        await self.streaming_asr.start(
            source=source,
            ws_url=ws_url,
            model_name=model,
            language=language,
            chunk_ms=chunk_ms,
            on_partial=on_partial,
            on_final=on_final,
            asr_engine=self.asr_engine,
        )

    async def benchmark(
        self,
        test_set_dir: str,
        models: List[str] = None,
    ) -> Dict[str, Any]:
        """WER benchmark across multiple models on a test set."""
        models = models or ["paraformer", "whisper"]
        test_dir = Path(test_set_dir)
        results = {}

        audio_files = list(test_dir.glob("*.wav")) + list(test_dir.glob("*.mp3"))
        if not audio_files:
            raise ValueError(f"No audio files found in {test_set_dir}")

        for model in models:
            logger.info(f"Benchmarking model: {model} on {len(audio_files)} files")
            wer_scores = []
            rtf_scores = []

            for audio_path in audio_files:
                ref_path = audio_path.with_suffix(".txt")
                if not ref_path.exists():
                    continue

                reference = ref_path.read_text(encoding="utf-8").strip()
                t0 = time.time()
                segments = await self.asr_engine.transcribe(str(audio_path), model_name=model, language="auto")
                inference_time = time.time() - t0

                hypothesis = " ".join(s["text"] for s in segments)
                wer = self._compute_wer(reference, hypothesis)
                audio_duration = self._estimate_duration(audio_path)
                rtf = inference_time / max(audio_duration, 0.001)

                wer_scores.append(wer)
                rtf_scores.append(rtf)
                logger.debug(f"  {audio_path.name}: WER={wer:.2%} RTF={rtf:.3f}")

            results[model] = {
                "wer": sum(wer_scores) / len(wer_scores) if wer_scores else 0,
                "rtf": sum(rtf_scores) / len(rtf_scores) if rtf_scores else 0,
                "num_files": len(wer_scores),
            }

        return results

    async def generate_summary(self, transcript_data: Any) -> str:
        """Generate meeting summary via LLM API."""
        from tools.llm_client import LLMClient

        llm = LLMClient()
        if isinstance(transcript_data, list):
            transcript_text = "\n".join(
                f"[{seg.get('speaker_id', 'SPEAKER')}] {seg.get('text', '')}"
                for seg in transcript_data
            )
        else:
            transcript_text = str(transcript_data)

        prompt = f"""You are a professional meeting scribe.
Given the speaker-attributed transcript below, produce a structured summary.

Transcript:
{transcript_text[:8000]}

Output format:
## Executive Summary
(2-3 sentences)

## Key Points by Speaker
- [SPEAKER_00]: ...

## Action Items
| Owner | Task | Deadline |
|-------|------|----------|

## Decisions Made
- ...
"""
        return await llm.complete(prompt, max_tokens=1500)

    def _compute_wer(self, reference: str, hypothesis: str) -> float:
        """Compute Word Error Rate using edit distance."""
        ref_words = reference.lower().split()
        hyp_words = hypothesis.lower().split()

        if not ref_words:
            return 0.0

        # DP edit distance
        d = [[0] * (len(hyp_words) + 1) for _ in range(len(ref_words) + 1)]
        for i in range(len(ref_words) + 1):
            d[i][0] = i
        for j in range(len(hyp_words) + 1):
            d[0][j] = j

        for i in range(1, len(ref_words) + 1):
            for j in range(1, len(hyp_words) + 1):
                cost = 0 if ref_words[i - 1] == hyp_words[j - 1] else 1
                d[i][j] = min(d[i - 1][j] + 1, d[i][j - 1] + 1, d[i - 1][j - 1] + cost)

        return d[len(ref_words)][len(hyp_words)] / len(ref_words)

    def _estimate_duration(self, audio_path: Path) -> float:
        """Estimate audio duration in seconds from file size (rough estimate for WAV)."""
        try:
            size_bytes = audio_path.stat().st_size
            return size_bytes / (16000 * 2)  # 16kHz mono 16-bit
        except Exception:
            return 1.0
