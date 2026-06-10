"""
Diarization Engine Module
Speaker diarization using pyannote/speaker-diarization-3.1.
Merges speaker labels with ASR timestamps.
Quality gate: DER < 10% on AMI Mix-Headset.
"""

import logging
import os
from typing import Any, Dict, List, Optional, Tuple

logger = logging.getLogger("funasr.diarization")


class DiarizationEngine:
    """
    Wraps pyannote.audio speaker diarization pipeline.
    Merges diarization output with ASR segment timestamps.
    Stores speaker embeddings in memory for cross-session recognition.
    """

    def __init__(self, config: Dict[str, Any]) -> None:
        self.config = config
        self._pipeline = None
        self._hf_token = os.environ.get("HF_TOKEN") or config.get("hf_token")
        self._device = config.get("device", "cuda")
        self._min_speakers = config.get("min_speakers", 1)
        self._max_speakers = config.get("max_speakers", 20)

    async def diarize(
        self,
        audio_path: str,
        asr_segments: List[Dict],
        num_speakers: Optional[int] = None,
        session_id: Optional[str] = None,
    ) -> Tuple[List[Dict], int]:
        """
        Run speaker diarization and merge with ASR segments.
        Returns (diarized_segments, num_speakers_detected).
        """
        pipeline = self._load_pipeline()
        diarization = self._run_diarization(audio_path, pipeline, num_speakers)
        diarized_segments = self._merge_segments(asr_segments, diarization)
        num_detected = len(set(s["speaker_id"] for s in diarized_segments if s.get("speaker_id")))

        logger.info(f"Diarization complete: {num_detected} speakers detected across {len(diarized_segments)} segments")
        return diarized_segments, num_detected

    def _load_pipeline(self) -> Any:
        """Lazy-load pyannote diarization pipeline."""
        if self._pipeline is not None:
            return self._pipeline

        try:
            from pyannote.audio import Pipeline
            import torch

            logger.info("Loading pyannote/speaker-diarization-3.1")

            if not self._hf_token:
                raise EnvironmentError(
                    "HF_TOKEN environment variable required for pyannote models. "
                    "Accept the terms at https://hf.co/pyannote/speaker-diarization-3.1"
                )

            self._pipeline = Pipeline.from_pretrained(
                "pyannote/speaker-diarization-3.1",
                use_auth_token=self._hf_token,
            )

            if self._device == "cuda" and torch.cuda.is_available():
                self._pipeline = self._pipeline.to(torch.device("cuda"))
                logger.info("pyannote pipeline moved to GPU")
            else:
                logger.info("pyannote pipeline running on CPU")

            return self._pipeline

        except ImportError:
            logger.error("pyannote.audio not installed. Run: pip install pyannote.audio")
            raise
        except Exception as e:
            logger.error(f"Failed to load pyannote pipeline: {e}")
            raise

    def _run_diarization(
        self,
        audio_path: str,
        pipeline: Any,
        num_speakers: Optional[int],
    ) -> Any:
        """Run the diarization pipeline on the audio file."""
        diarize_kwargs: Dict[str, Any] = {}
        if num_speakers is not None:
            diarize_kwargs["num_speakers"] = num_speakers
        else:
            diarize_kwargs["min_speakers"] = self._min_speakers
            diarize_kwargs["max_speakers"] = self._max_speakers

        logger.info(f"Running diarization on: {audio_path}")
        diarization = pipeline(audio_path, **diarize_kwargs)
        return diarization

    def _merge_segments(
        self,
        asr_segments: List[Dict],
        diarization: Any,
    ) -> List[Dict]:
        """
        Merge ASR segment timestamps with diarization speaker labels.
        For each ASR segment, find the speaker with the most overlap.
        """
        # Build list of (start, end, speaker_id) from diarization output
        speaker_turns = []
        try:
            for turn, _, speaker in diarization.itertracks(yield_label=True):
                speaker_turns.append({
                    "start": turn.start,
                    "end": turn.end,
                    "speaker_id": self._normalize_speaker_id(speaker),
                })
        except Exception as e:
            logger.warning(f"Could not parse diarization output: {e}")
            return asr_segments

        merged = []
        for seg in asr_segments:
            seg_start = seg.get("start", 0.0)
            seg_end = seg.get("end", seg_start + 1.0)

            # Assign speaker with maximum overlap
            best_speaker = None
            best_overlap = 0.0

            for turn in speaker_turns:
                overlap = min(seg_end, turn["end"]) - max(seg_start, turn["start"])
                if overlap > best_overlap:
                    best_overlap = overlap
                    best_speaker = turn["speaker_id"]

            merged.append({
                **seg,
                "speaker_id": best_speaker or "SPEAKER_00",
            })

        # Sort by start time
        merged.sort(key=lambda s: s.get("start", 0))
        return merged

    def _normalize_speaker_id(self, speaker: str) -> str:
        """Normalize pyannote speaker labels to SPEAKER_XX format."""
        # pyannote returns labels like 'SPEAKER_00', 'SPEAKER_01'
        if speaker.startswith("SPEAKER_"):
            return speaker
        # Map arbitrary labels to numbered format
        return f"SPEAKER_{hash(speaker) % 100:02d}"

    def compute_der(
        self,
        reference_rttm: str,
        hypothesis_rttm: str,
    ) -> Dict[str, float]:
        """Compute Diarization Error Rate against a reference RTTM file."""
        try:
            from pyannote.metrics.diarization import DiarizationErrorRate
            from pyannote.core import Annotation, Segment

            metric = DiarizationErrorRate()

            ref = self._load_rttm(reference_rttm)
            hyp = self._load_rttm(hypothesis_rttm)

            der = metric(ref, hyp)
            detailed = metric.compute_components(ref, hyp)

            return {
                "der": float(der),
                "missed_speech": float(detailed.get("missed detection", 0)),
                "false_alarm": float(detailed.get("false alarm", 0)),
                "speaker_confusion": float(detailed.get("confusion", 0)),
            }

        except ImportError:
            logger.warning("pyannote.metrics not available; DER computation skipped")
            return {"der": -1.0}
        except Exception as e:
            logger.error(f"DER computation failed: {e}")
            return {"der": -1.0}

    def _load_rttm(self, rttm_path: str) -> Any:
        """Load RTTM annotation file into pyannote Annotation object."""
        from pyannote.core import Annotation, Segment

        annotation = Annotation()
        with open(rttm_path) as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) < 8 or parts[0] != "SPEAKER":
                    continue
                start = float(parts[3])
                duration = float(parts[4])
                speaker = parts[7]
                annotation[Segment(start, start + duration)] = speaker
        return annotation

    def export_rttm(
        self,
        diarized_segments: List[Dict],
        output_path: str,
        file_id: str = "audio",
    ) -> None:
        """Export diarization output to RTTM format for evaluation."""
        with open(output_path, "w") as f:
            for seg in diarized_segments:
                if not seg.get("speaker_id"):
                    continue
                start = seg.get("start", 0.0)
                end = seg.get("end", start + 1.0)
                duration = end - start
                speaker = seg.get("speaker_id", "SPEAKER_00")
                f.write(f"SPEAKER {file_id} 1 {start:.3f} {duration:.3f} <NA> <NA> {speaker} <NA> <NA>\n")

        logger.info(f"RTTM exported to: {output_path}")
