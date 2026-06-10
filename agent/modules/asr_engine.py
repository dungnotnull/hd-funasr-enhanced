"""
ASR Engine Module
Handles Paraformer (FunASR) and Whisper-v3 inference with model switching.
Quality gate: WER ≤ 5% (Whisper, LibriSpeech test-clean).
"""

import logging
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

logger = logging.getLogger("funasr.asr_engine")

# Segment schema: {text, start, end, confidence, language}
Segment = Dict[str, Any]


class ASREngine:
    """
    Wraps FunASR Paraformer and OpenAI Whisper-v3.
    Model is lazy-loaded on first use to reduce startup time.
    """

    SUPPORTED_MODELS = {
        "paraformer": "iic/speech_paraformer-large-vad-punc_asr_nat-zh-cn-16k-common-vocab8404-pytorch",
        "paraformer-en": "iic/speech_paraformer-large-vad-punc-spk_asr_nat-en-16k-common-vocab10020",
        "whisper": "openai/whisper-large-v3",
        "whisper-turbo": "openai/whisper-large-v3-turbo",
        "seamless": "facebook/seamless-m4t-v2-large",
    }

    def __init__(self, config: Dict[str, Any], memory_manager=None) -> None:
        self.config = config
        self.memory_manager = memory_manager
        self._loaded_models: Dict[str, Any] = {}
        self._default_model = config.get("default_model", "paraformer")
        self._device = config.get("device", "cuda")
        self._batch_size = config.get("batch_size", 1)

    async def transcribe(
        self,
        audio_path: str,
        model_name: str = "paraformer",
        language: str = "auto",
        task: str = "transcribe",
    ) -> List[Segment]:
        """Run ASR inference on an audio file; return list of timestamped segments."""
        model_name = model_name or self._default_model
        t0 = time.time()

        logger.info(f"Loading model: {model_name} | audio: {audio_path}")

        if model_name.startswith("paraformer"):
            segments = await self._transcribe_paraformer(audio_path, model_name, language)
        elif model_name.startswith("whisper"):
            segments = await self._transcribe_whisper(audio_path, model_name, language, task)
        elif model_name == "seamless":
            segments = await self._transcribe_seamless(audio_path, language, task)
        else:
            raise ValueError(f"Unknown model: {model_name}. Supported: {list(self.SUPPORTED_MODELS)}")

        elapsed = time.time() - t0
        total_text = " ".join(s["text"] for s in segments)
        logger.info(f"ASR complete: {len(segments)} segments, {len(total_text.split())} words in {elapsed:.1f}s")
        return segments

    async def _transcribe_paraformer(
        self, audio_path: str, model_name: str, language: str
    ) -> List[Segment]:
        """Transcribe using FunASR Paraformer."""
        try:
            from funasr import AutoModel

            model_key = "paraformer-en" if "en" in model_name else "paraformer"
            model_id = self.SUPPORTED_MODELS[model_key]

            if model_key not in self._loaded_models:
                logger.info(f"Loading Paraformer from: {model_id}")
                self._loaded_models[model_key] = AutoModel(
                    model=model_id,
                    device=self._device,
                )

            model = self._loaded_models[model_key]
            result = model.generate(
                input=audio_path,
                batch_size_s=300,
                language=language if language != "auto" else None,
                use_itn=True,
            )

            return self._parse_funasr_result(result)

        except ImportError:
            logger.warning("FunASR not installed; falling back to Whisper")
            return await self._transcribe_whisper(audio_path, "whisper", language, "transcribe")
        except Exception as e:
            logger.error(f"Paraformer inference failed: {e}")
            raise

    async def _transcribe_whisper(
        self, audio_path: str, model_name: str, language: str, task: str
    ) -> List[Segment]:
        """Transcribe using OpenAI Whisper-v3 via HuggingFace Transformers pipeline."""
        try:
            import torch
            from transformers import pipeline

            model_id = self.SUPPORTED_MODELS.get(model_name, self.SUPPORTED_MODELS["whisper"])

            if model_name not in self._loaded_models:
                logger.info(f"Loading Whisper from HuggingFace: {model_id}")
                device_id = 0 if (self._device == "cuda" and torch.cuda.is_available()) else -1
                self._loaded_models[model_name] = pipeline(
                    "automatic-speech-recognition",
                    model=model_id,
                    device=device_id,
                    chunk_length_s=30,
                    stride_length_s=[6, 0],
                    return_timestamps=True,
                )

            pipe = self._loaded_models[model_name]
            generate_kwargs = {"task": task}
            if language != "auto":
                generate_kwargs["language"] = language

            result = pipe(audio_path, generate_kwargs=generate_kwargs)
            return self._parse_whisper_result(result)

        except ImportError:
            logger.error("transformers not installed. Run: pip install transformers")
            raise
        except Exception as e:
            logger.error(f"Whisper inference failed: {e}")
            raise

    async def _transcribe_seamless(
        self, audio_path: str, language: str, task: str
    ) -> List[Segment]:
        """Transcribe using SeamlessM4T-v2 for multilingual ASR+translation."""
        try:
            import torch
            from transformers import AutoProcessor, SeamlessM4Tv2Model
            import torchaudio

            model_id = self.SUPPORTED_MODELS["seamless"]
            if "seamless" not in self._loaded_models:
                logger.info(f"Loading SeamlessM4T from: {model_id}")
                processor = AutoProcessor.from_pretrained(model_id)
                model = SeamlessM4Tv2Model.from_pretrained(model_id)
                if self._device == "cuda" and torch.cuda.is_available():
                    model = model.cuda()
                self._loaded_models["seamless"] = (processor, model)

            processor, model = self._loaded_models["seamless"]
            waveform, sample_rate = torchaudio.load(audio_path)
            if sample_rate != 16000:
                waveform = torchaudio.transforms.Resample(sample_rate, 16000)(waveform)

            audio_inputs = processor(audios=waveform.squeeze().numpy(), return_tensors="pt", sampling_rate=16000)
            if self._device == "cuda" and torch.cuda.is_available():
                audio_inputs = {k: v.cuda() for k, v in audio_inputs.items()}

            src_lang = language if language != "auto" else "eng"
            output_tokens = model.generate(**audio_inputs, tgt_lang=src_lang, generate_speech=False)
            text = processor.decode(output_tokens[0], skip_special_tokens=True)

            return [{"text": text, "start": 0.0, "end": -1.0, "confidence": 1.0, "language": src_lang}]

        except Exception as e:
            logger.error(f"SeamlessM4T inference failed: {e}")
            raise

    def _parse_funasr_result(self, result: Any) -> List[Segment]:
        """Convert FunASR output format to unified segment schema."""
        segments = []
        if isinstance(result, list):
            for item in result:
                if isinstance(item, dict):
                    text = item.get("text", "")
                    # FunASR returns timestamp info in some modes
                    timestamp = item.get("timestamp", [[0, 0]])
                    start = timestamp[0][0] / 1000.0 if timestamp else 0.0
                    end = timestamp[-1][1] / 1000.0 if timestamp else -1.0
                    segments.append({
                        "text": text.strip(),
                        "start": start,
                        "end": end,
                        "confidence": 1.0,
                        "language": item.get("language", "zh"),
                        "speaker_id": None,
                    })
        elif isinstance(result, dict):
            text = result.get("text", "")
            segments.append({
                "text": text.strip(),
                "start": 0.0,
                "end": -1.0,
                "confidence": 1.0,
                "language": "zh",
                "speaker_id": None,
            })
        return segments

    def _parse_whisper_result(self, result: Any) -> List[Segment]:
        """Convert Whisper pipeline output to unified segment schema."""
        segments = []
        if isinstance(result, dict):
            chunks = result.get("chunks", [])
            if chunks:
                for chunk in chunks:
                    ts = chunk.get("timestamp", (0.0, 0.0))
                    segments.append({
                        "text": chunk.get("text", "").strip(),
                        "start": ts[0] if ts[0] is not None else 0.0,
                        "end": ts[1] if ts[1] is not None else -1.0,
                        "confidence": 1.0,
                        "language": result.get("language", "en"),
                        "speaker_id": None,
                    })
            else:
                # No chunking; single segment
                segments.append({
                    "text": result.get("text", "").strip(),
                    "start": 0.0,
                    "end": -1.0,
                    "confidence": 1.0,
                    "language": "en",
                    "speaker_id": None,
                })
        return segments

    def unload_model(self, model_name: str) -> None:
        """Free GPU memory for a loaded model."""
        if model_name in self._loaded_models:
            del self._loaded_models[model_name]
            try:
                import torch
                torch.cuda.empty_cache()
            except ImportError:
                pass
            logger.info(f"Unloaded model: {model_name}")

    def get_loaded_models(self) -> List[str]:
        return list(self._loaded_models.keys())
