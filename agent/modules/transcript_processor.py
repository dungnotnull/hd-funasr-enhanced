"""
Transcript Processor Module
Punctuation restoration, LLM domain correction, and multi-format export.
Quality gate: LLM correction reduces domain WER ≥20%; token change rate <15%.
"""

import json
import logging
import re
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

logger = logging.getLogger("funasr.transcript_processor")


class TranscriptProcessor:
    """
    Post-processing pipeline:
    1. Punctuation restoration (oliverguhr/fullstop-punctuation-multilang-large)
    2. LLM domain-specific correction (Claude API)
    3. Multi-format export (SRT, JSON, TXT, Markdown)
    """

    def __init__(self, config: Dict[str, Any], memory_manager=None) -> None:
        self.config = config
        self.memory_manager = memory_manager
        self._punct_model = None
        self._llm_client = None

    async def process(
        self,
        segments: List[Dict],
        domain: Optional[str] = None,
        glossary: Optional[Dict] = None,
        skip_llm: bool = False,
    ) -> Dict[str, Any]:
        """
        Full post-processing pipeline.
        Returns dict with corrected_segments, token_change_rate, correction_applied.
        """
        # Step 1: Punctuation restoration
        punctuated = await self._restore_punctuation(segments)

        # Step 2: LLM domain correction
        correction_applied = False
        token_change_rate = 0.0
        corrected = punctuated

        if not skip_llm and domain:
            try:
                corrected, token_change_rate = await self._apply_llm_correction(
                    punctuated, domain, glossary
                )
                correction_applied = True
            except Exception as e:
                logger.warning(f"LLM correction failed ({e}); using punctuated output")

        return {
            "corrected_segments": corrected,
            "correction_applied": correction_applied,
            "token_change_rate": token_change_rate,
            "domain": domain,
        }

    async def export(
        self,
        processed: Dict,
        output_dir: str,
        formats: List[str],
        session_id: str,
    ) -> Dict[str, str]:
        """Export transcript to requested formats. Returns {format: file_path}."""
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        segments = processed["corrected_segments"]
        paths = {}

        if "srt" in formats:
            srt_path = str(output_path / f"{session_id}.srt")
            self._export_srt(segments, srt_path)
            paths["srt"] = srt_path

        if "json" in formats:
            json_path = str(output_path / f"{session_id}.json")
            self._export_json(segments, json_path, processed)
            paths["json"] = json_path

        if "txt" in formats:
            txt_path = str(output_path / f"{session_id}.txt")
            self._export_txt(segments, txt_path)
            paths["txt"] = txt_path

        if "md" in formats:
            md_path = str(output_path / f"{session_id}.md")
            self._export_markdown(segments, md_path, session_id)
            paths["md"] = md_path

        logger.info(f"Exported transcript: {list(paths.keys())} → {output_dir}")
        return paths

    async def _restore_punctuation(self, segments: List[Dict]) -> List[Dict]:
        """Apply punctuation restoration using oliverguhr fullstop model."""
        try:
            from deepmultilingualpunctuation import PunctuationModel

            if self._punct_model is None:
                logger.info("Loading oliverguhr/fullstop-punctuation-multilang-large")
                self._punct_model = PunctuationModel(
                    model="oliverguhr/fullstop-punctuation-multilang-large"
                )

            restored = []
            for seg in segments:
                text = seg.get("text", "").strip()
                if not text:
                    restored.append(seg)
                    continue

                try:
                    punctuated_text = self._punct_model.restore_punctuation(text)
                    restored.append({**seg, "text": punctuated_text})
                except Exception as e:
                    logger.debug(f"Punctuation model error on segment (using original): {e}")
                    restored.append(seg)

            return restored

        except ImportError:
            logger.warning("deepmultilingualpunctuation not installed; skipping punctuation restoration")
            return segments
        except Exception as e:
            logger.warning(f"Punctuation restoration failed ({e}); using original segments")
            return segments

    async def _apply_llm_correction(
        self,
        segments: List[Dict],
        domain: str,
        glossary: Optional[Dict],
    ) -> tuple:
        """Apply LLM-based domain correction. Returns (corrected_segments, token_change_rate)."""
        from tools.llm_client import LLMClient

        if self._llm_client is None:
            self._llm_client = LLMClient()

        glossary_str = json.dumps(glossary, ensure_ascii=False, indent=2) if glossary else "{}"

        # Format transcript for LLM
        transcript_lines = []
        for seg in segments:
            speaker = seg.get("speaker_id", "SPEAKER")
            text = seg.get("text", "")
            transcript_lines.append(f"[{speaker}] {text}")

        transcript_text = "\n".join(transcript_lines)

        prompt = f"""You are a professional {domain} transcription editor.
Correct ONLY terminology errors from domain-specific vocabulary.
Do NOT paraphrase, restructure sentences, or change the speaker labels.
Preserve all [SPEAKER_XX] labels exactly as written.

Domain: {domain}
Glossary (correct forms): {glossary_str}

Transcript to correct:
{transcript_text[:6000]}

Return ONLY the corrected transcript with the same [SPEAKER_XX] format. No commentary."""

        corrected_text = await self._llm_client.complete(prompt, max_tokens=2000)

        # Parse corrected text back to segments
        corrected_segments = self._parse_llm_output(corrected_text, segments)
        token_change_rate = self._compute_token_change_rate(segments, corrected_segments)

        logger.info(f"LLM correction applied. Token change rate: {token_change_rate:.1%}")
        return corrected_segments, token_change_rate

    def _parse_llm_output(
        self,
        llm_output: str,
        original_segments: List[Dict],
    ) -> List[Dict]:
        """Parse LLM corrected text back to segment format."""
        lines = llm_output.strip().split("\n")
        corrected = []

        for i, line in enumerate(lines):
            line = line.strip()
            if not line:
                continue

            # Try to match [SPEAKER_XX] prefix
            match = re.match(r"^\[([A-Z_0-9]+)\]\s+(.*)", line)
            if match and i < len(original_segments):
                speaker_id = match.group(1)
                text = match.group(2).strip()
                corrected.append({
                    **original_segments[i],
                    "text": text,
                    "speaker_id": speaker_id,
                })
            elif i < len(original_segments):
                # No speaker prefix; use original speaker info
                corrected.append({**original_segments[i], "text": line})

        # If parsing fails, fall back to original segments
        if len(corrected) < len(original_segments) * 0.5:
            logger.warning("LLM output parsing produced too few segments; using original")
            return original_segments

        return corrected

    def _compute_token_change_rate(
        self,
        original: List[Dict],
        corrected: List[Dict],
    ) -> float:
        """Compute fraction of tokens changed by LLM correction."""
        orig_tokens = " ".join(s.get("text", "") for s in original).split()
        corr_tokens = " ".join(s.get("text", "") for s in corrected).split()

        if not orig_tokens:
            return 0.0

        changes = sum(1 for a, b in zip(orig_tokens, corr_tokens) if a != b)
        changes += abs(len(orig_tokens) - len(corr_tokens))
        return changes / max(len(orig_tokens), 1)

    def _export_srt(self, segments: List[Dict], path: str) -> None:
        """Export to SubRip (SRT) subtitle format."""
        lines = []
        for i, seg in enumerate(segments, 1):
            start = seg.get("start", 0.0)
            end = seg.get("end", start + 2.0)
            speaker = seg.get("speaker_id", "")
            text = seg.get("text", "").strip()

            prefix = f"[{speaker}] " if speaker else ""
            lines.append(str(i))
            lines.append(f"{self._format_srt_time(start)} --> {self._format_srt_time(end)}")
            lines.append(f"{prefix}{text}")
            lines.append("")

        Path(path).write_text("\n".join(lines), encoding="utf-8")
        logger.debug(f"SRT exported: {path}")

    def _export_json(self, segments: List[Dict], path: str, metadata: Dict) -> None:
        """Export to JSON with full segment metadata."""
        output = {
            "metadata": {
                "domain": metadata.get("domain"),
                "correction_applied": metadata.get("correction_applied"),
                "token_change_rate": metadata.get("token_change_rate"),
                "segment_count": len(segments),
            },
            "segments": segments,
        }
        Path(path).write_text(json.dumps(output, ensure_ascii=False, indent=2), encoding="utf-8")
        logger.debug(f"JSON exported: {path}")

    def _export_txt(self, segments: List[Dict], path: str) -> None:
        """Export to plain text, speaker-attributed."""
        lines = []
        current_speaker = None
        for seg in segments:
            speaker = seg.get("speaker_id")
            text = seg.get("text", "").strip()
            if not text:
                continue
            if speaker and speaker != current_speaker:
                lines.append(f"\n[{speaker}]")
                current_speaker = speaker
            lines.append(text)
        Path(path).write_text("\n".join(lines).strip(), encoding="utf-8")
        logger.debug(f"TXT exported: {path}")

    def _export_markdown(self, segments: List[Dict], path: str, session_id: str) -> None:
        """Export to Markdown meeting format."""
        lines = [f"# Transcript — Session {session_id}\n"]
        current_speaker = None

        for seg in segments:
            speaker = seg.get("speaker_id", "SPEAKER")
            text = seg.get("text", "").strip()
            start = seg.get("start", 0.0)
            if not text:
                continue

            if speaker != current_speaker:
                timestamp = self._format_readable_time(start)
                lines.append(f"\n**{speaker}** _{timestamp}_")
                current_speaker = speaker

            lines.append(f"> {text}")

        Path(path).write_text("\n".join(lines), encoding="utf-8")
        logger.debug(f"Markdown exported: {path}")

    def _format_srt_time(self, seconds: float) -> str:
        """Format seconds to SRT timestamp HH:MM:SS,mmm."""
        if seconds < 0:
            seconds = 0
        h = int(seconds // 3600)
        m = int((seconds % 3600) // 60)
        s = int(seconds % 60)
        ms = int((seconds % 1) * 1000)
        return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"

    def _format_readable_time(self, seconds: float) -> str:
        """Format seconds to readable MM:SS."""
        if seconds < 0:
            return "00:00"
        m = int(seconds // 60)
        s = int(seconds % 60)
        return f"{m:02d}:{s:02d}"
