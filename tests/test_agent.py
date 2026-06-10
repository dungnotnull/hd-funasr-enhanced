"""
funasr-enhanced — Automated Test Suite
Unit and integration tests for all agent modules.
"""

import asyncio
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

# Add project root to sys.path
sys.path.insert(0, str(Path(__file__).parent.parent))


# ─── Helpers ─────────────────────────────────────────────────

def run_async(coro):
    """Helper to run async coroutines in sync test methods."""
    return asyncio.get_event_loop().run_until_complete(coro)


def make_segments(n=3):
    """Generate dummy ASR segment list."""
    return [
        {
            "text": f"Segment {i} text content here.",
            "start": float(i * 5),
            "end": float(i * 5 + 4.5),
            "confidence": 0.95,
            "language": "en",
            "speaker_id": f"SPEAKER_0{i % 2}",
        }
        for i in range(n)
    ]


# ─── ASR Engine Tests ─────────────────────────────────────────

class TestASREngine(unittest.TestCase):

    def setUp(self):
        from agent.modules.asr_engine import ASREngine
        self.engine = ASREngine(config={"device": "cpu", "default_model": "paraformer"})

    def test_parse_funasr_result_list(self):
        result = [{"text": "hello world", "timestamp": [[0, 500], [500, 1000]]}]
        segments = self.engine._parse_funasr_result(result)
        self.assertEqual(len(segments), 1)
        self.assertEqual(segments[0]["text"], "hello world")
        self.assertAlmostEqual(segments[0]["start"], 0.0)
        self.assertAlmostEqual(segments[0]["end"], 1.0)

    def test_parse_funasr_result_dict(self):
        result = {"text": "test text"}
        segments = self.engine._parse_funasr_result(result)
        self.assertEqual(len(segments), 1)
        self.assertEqual(segments[0]["text"], "test text")

    def test_parse_funasr_result_empty(self):
        segments = self.engine._parse_funasr_result([])
        self.assertEqual(segments, [])

    def test_parse_whisper_result_with_chunks(self):
        result = {
            "text": "hello world",
            "language": "en",
            "chunks": [
                {"text": "hello", "timestamp": (0.0, 1.0)},
                {"text": "world", "timestamp": (1.0, 2.0)},
            ],
        }
        segments = self.engine._parse_whisper_result(result)
        self.assertEqual(len(segments), 2)
        self.assertEqual(segments[0]["text"], "hello")
        self.assertEqual(segments[1]["text"], "world")

    def test_parse_whisper_result_no_chunks(self):
        result = {"text": "full transcript here", "language": "en"}
        segments = self.engine._parse_whisper_result(result)
        self.assertEqual(len(segments), 1)
        self.assertEqual(segments[0]["text"], "full transcript here")

    def test_get_loaded_models_initially_empty(self):
        self.assertEqual(self.engine.get_loaded_models(), [])

    def test_supported_models_contains_whisper(self):
        self.assertIn("whisper", self.engine.SUPPORTED_MODELS)
        self.assertIn("paraformer", self.engine.SUPPORTED_MODELS)
        self.assertIn("seamless", self.engine.SUPPORTED_MODELS)


# ─── Diarization Engine Tests ─────────────────────────────────

class TestDiarizationEngine(unittest.TestCase):

    def setUp(self):
        from agent.modules.diarization_engine import DiarizationEngine
        self.engine = DiarizationEngine(config={"device": "cpu"})

    def test_normalize_speaker_id_standard(self):
        result = self.engine._normalize_speaker_id("SPEAKER_00")
        self.assertEqual(result, "SPEAKER_00")

    def test_normalize_speaker_id_arbitrary(self):
        result = self.engine._normalize_speaker_id("spk_a1b2c3")
        self.assertTrue(result.startswith("SPEAKER_"))

    def test_merge_segments_empty_diarization(self):
        asr_segments = make_segments(3)
        mock_diarization = MagicMock()
        mock_diarization.itertracks.return_value = []
        merged = self.engine._merge_segments(asr_segments, mock_diarization)
        # When diarization is empty, all get SPEAKER_00
        self.assertEqual(len(merged), 3)

    def test_merge_segments_assigns_correct_speaker(self):
        asr_segments = [
            {"text": "hello", "start": 0.0, "end": 2.0, "confidence": 1.0, "language": "en"},
            {"text": "world", "start": 5.0, "end": 7.0, "confidence": 1.0, "language": "en"},
        ]

        class FakeTurn:
            def __init__(self, start, end):
                self.start = start
                self.end = end

        def fake_itertracks(yield_label=False):
            return [(FakeTurn(0.0, 3.0), None, "SPEAKER_00"),
                    (FakeTurn(4.5, 8.0), None, "SPEAKER_01")]

        mock_diarization = MagicMock()
        mock_diarization.itertracks.side_effect = fake_itertracks

        merged = self.engine._merge_segments(asr_segments, mock_diarization)
        self.assertEqual(merged[0]["speaker_id"], "SPEAKER_00")
        self.assertEqual(merged[1]["speaker_id"], "SPEAKER_01")

    def test_export_rttm(self):
        segments = make_segments(2)
        with tempfile.NamedTemporaryFile(mode="w", suffix=".rttm", delete=False) as f:
            rttm_path = f.name

        try:
            self.engine.export_rttm(segments, rttm_path, "test_audio")
            content = Path(rttm_path).read_text()
            self.assertIn("SPEAKER", content)
            self.assertIn("test_audio", content)
        finally:
            os.unlink(rttm_path)


# ─── Transcript Processor Tests ──────────────────────────────

class TestTranscriptProcessor(unittest.TestCase):

    def setUp(self):
        from agent.modules.transcript_processor import TranscriptProcessor
        self.processor = TranscriptProcessor(config={})
        self.segments = make_segments(4)

    def test_format_srt_time_zero(self):
        result = self.processor._format_srt_time(0.0)
        self.assertEqual(result, "00:00:00,000")

    def test_format_srt_time_one_hour(self):
        result = self.processor._format_srt_time(3661.5)
        self.assertEqual(result, "01:01:01,500")

    def test_format_readable_time(self):
        self.assertEqual(self.processor._format_readable_time(65.0), "01:05")
        self.assertEqual(self.processor._format_readable_time(0.0), "00:00")

    def test_compute_token_change_rate_identical(self):
        segs = make_segments(2)
        rate = self.processor._compute_token_change_rate(segs, segs)
        self.assertEqual(rate, 0.0)

    def test_compute_token_change_rate_all_different(self):
        orig = [{"text": "hello world"}]
        corr = [{"text": "goodbye earth"}]
        rate = self.processor._compute_token_change_rate(orig, corr)
        self.assertGreater(rate, 0.0)

    def test_export_srt(self):
        with tempfile.NamedTemporaryFile(mode="w", suffix=".srt", delete=False) as f:
            srt_path = f.name
        try:
            self.processor._export_srt(self.segments, srt_path)
            content = Path(srt_path).read_text(encoding="utf-8")
            self.assertIn("-->", content)
            self.assertIn("SPEAKER", content)
        finally:
            os.unlink(srt_path)

    def test_export_json(self):
        with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as f:
            json_path = f.name
        metadata = {"domain": "technical", "correction_applied": False, "token_change_rate": 0.0}
        try:
            self.processor._export_json(self.segments, json_path, metadata)
            with open(json_path) as f:
                data = json.load(f)
            self.assertIn("segments", data)
            self.assertIn("metadata", data)
            self.assertEqual(len(data["segments"]), 4)
        finally:
            os.unlink(json_path)

    def test_export_txt(self):
        with tempfile.NamedTemporaryFile(mode="w", suffix=".txt", delete=False) as f:
            txt_path = f.name
        try:
            self.processor._export_txt(self.segments, txt_path)
            content = Path(txt_path).read_text(encoding="utf-8")
            self.assertIn("Segment", content)
        finally:
            os.unlink(txt_path)

    def test_export_markdown(self):
        with tempfile.NamedTemporaryFile(mode="w", suffix=".md", delete=False) as f:
            md_path = f.name
        try:
            self.processor._export_markdown(self.segments, md_path, "test123")
            content = Path(md_path).read_text(encoding="utf-8")
            self.assertIn("# Transcript", content)
            self.assertIn("SPEAKER", content)
        finally:
            os.unlink(md_path)

    def test_parse_llm_output_with_speaker_prefix(self):
        llm_output = "[SPEAKER_00] Hello, my name is John.\n[SPEAKER_01] Nice to meet you."
        orig = [{"text": "hello", "start": 0.0, "end": 1.0, "speaker_id": "SPEAKER_00", "confidence": 1.0, "language": "en"},
                {"text": "nice meet you", "start": 1.5, "end": 3.0, "speaker_id": "SPEAKER_01", "confidence": 1.0, "language": "en"}]
        result = self.processor._parse_llm_output(llm_output, orig)
        self.assertEqual(result[0]["text"], "Hello, my name is John.")
        self.assertEqual(result[1]["speaker_id"], "SPEAKER_01")


# ─── Memory Manager Tests ────────────────────────────────────

class TestMemoryManager(unittest.TestCase):

    def setUp(self):
        with tempfile.TemporaryDirectory() as d:
            self.temp_dir = d
        self.db_path = Path(tempfile.mktemp(suffix=".db"))
        from agent.memory.memory_manager import MemoryManager
        self.manager = MemoryManager(config={"db_path": str(self.db_path)})

    def tearDown(self):
        self.manager.close()
        if self.db_path.exists():
            self.db_path.unlink()

    def test_initialize(self):
        run_async(self.manager.initialize())
        self.assertTrue(self.db_path.exists())

    def test_save_and_get_session(self):
        run_async(self.manager.initialize())
        session = {
            "session_id": "abc123",
            "audio_path": "/tmp/test.wav",
            "model": "whisper",
            "language": "en",
            "domain": "medical",
            "num_speakers": 2,
            "duration_seconds": 120.0,
            "processing_time": 15.0,
            "output_dir": "/tmp/output",
            "export_paths": {"srt": "/tmp/output/abc123.srt"},
        }
        run_async(self.manager.save_session(session))
        retrieved = run_async(self.manager.get_session("abc123"))
        self.assertIsNotNone(retrieved)
        self.assertEqual(retrieved["id"], "abc123")
        self.assertEqual(retrieved["model"], "whisper")

    def test_save_and_get_glossary(self):
        run_async(self.manager.initialize())
        glossary = {"myocardial infarction": "myocardial infarction", "MI": "MI"}
        run_async(self.manager.save_glossary("medical", glossary))
        retrieved = run_async(self.manager.get_glossary("medical"))
        self.assertIn("MI", retrieved)

    def test_list_sessions_empty(self):
        run_async(self.manager.initialize())
        sessions = run_async(self.manager.list_sessions())
        self.assertEqual(sessions, [])


# ─── LLM Client Tests ────────────────────────────────────────

class TestLLMClient(unittest.TestCase):

    def setUp(self):
        from tools.llm_client import LLMClient
        self.client = LLMClient()

    def test_provider_order_default(self):
        order = self.client._get_provider_order()
        self.assertEqual(order[0], "claude")
        self.assertIn("openai", order)
        self.assertIn("ollama", order)

    def test_provider_order_override(self):
        order = self.client._get_provider_order("openai")
        self.assertEqual(order[0], "openai")

    def test_available_providers_structure(self):
        avail = self.client.available_providers()
        self.assertIn("claude", avail)
        self.assertIn("openai", avail)
        self.assertIn("ollama", avail)
        self.assertTrue(avail["ollama"])  # Always True

    @patch.dict(os.environ, {"ANTHROPIC_API_KEY": ""})
    def test_claude_unavailable_without_key(self):
        avail = self.client.available_providers()
        self.assertFalse(avail["claude"])

    @patch.dict(os.environ, {"ANTHROPIC_API_KEY": "sk-test-key"})
    def test_claude_available_with_key(self):
        avail = self.client.available_providers()
        self.assertTrue(avail["claude"])


# ─── HF Model Manager Tests ──────────────────────────────────

class TestHFModelManager(unittest.TestCase):

    def setUp(self):
        from tools.hf_model_manager import HFModelManager
        self.manager = HFModelManager(config={"device": "cpu"})

    def test_list_available_contains_whisper(self):
        available = self.manager.list_available()
        self.assertIn("whisper-large-v3", available)
        self.assertIn("speaker-diarization", available)
        self.assertIn("punctuation", available)
        self.assertIn("text-embedding", available)

    def test_list_loaded_initially_empty(self):
        self.assertEqual(self.manager.list_loaded(), [])

    def test_model_info_whisper(self):
        info = self.manager.model_info("whisper-large-v3")
        self.assertEqual(info["model_id"], "openai/whisper-large-v3")
        self.assertFalse(info["loaded"])

    def test_model_info_unknown_raises(self):
        with self.assertRaises(ValueError):
            self.manager.model_info("nonexistent_model")

    def test_get_unknown_model_raises(self):
        with self.assertRaises(ValueError):
            self.manager.get("nonexistent_key")

    def test_compute_similarity(self):
        import numpy as np
        a = np.array([1.0, 0.0, 0.0])
        b = np.array([1.0, 0.0, 0.0])
        sim = self.manager.compute_similarity(a, b)
        self.assertAlmostEqual(sim, 1.0, places=5)

    def test_compute_similarity_orthogonal(self):
        import numpy as np
        a = np.array([1.0, 0.0, 0.0])
        b = np.array([0.0, 1.0, 0.0])
        sim = self.manager.compute_similarity(a, b)
        self.assertAlmostEqual(sim, 0.0, places=5)

    def test_gpu_memory_no_crash(self):
        result = self.manager.gpu_memory_usage()
        self.assertIsInstance(result, dict)


# ─── Orchestrator Integration Test ────────────────────────────

class TestOrchestratorIntegration(unittest.TestCase):

    def setUp(self):
        from agent.orchestrator import ASROrchestrator
        self.config = {
            "asr": {"device": "cpu", "default_model": "paraformer"},
            "streaming": {"chunk_ms": 640, "sample_rate": 16000},
            "diarization": {"device": "cpu"},
            "processing": {},
            "memory": {"db_path": tempfile.mktemp(suffix=".db")},
        }
        self.orchestrator = ASROrchestrator(self.config)

    def test_compute_wer_identical(self):
        wer = self.orchestrator._compute_wer("hello world", "hello world")
        self.assertEqual(wer, 0.0)

    def test_compute_wer_completely_wrong(self):
        wer = self.orchestrator._compute_wer("hello world", "foo bar baz")
        self.assertGreater(wer, 0.5)

    def test_compute_wer_empty_reference(self):
        wer = self.orchestrator._compute_wer("", "hypothesis")
        self.assertEqual(wer, 0.0)

    def test_estimate_duration_nonexistent_file(self):
        import tempfile
        dummy = Path(tempfile.mktemp())
        duration = self.orchestrator._estimate_duration(dummy)
        self.assertGreaterEqual(duration, 0.0)


# ─── Knowledge Updater Tests ──────────────────────────────────

class TestKnowledgeUpdater(unittest.TestCase):

    def test_score_relevance_high(self):
        from tools.knowledge_updater import score_relevance
        text = "automatic speech recognition ASR Whisper speaker diarization streaming"
        score = score_relevance(text)
        self.assertGreater(score, 0.2)

    def test_score_relevance_irrelevant(self):
        from tools.knowledge_updater import score_relevance
        score = score_relevance("quantum computing blockchain cryptocurrency")
        self.assertLess(score, 0.05)

    def test_compute_recency_weight_recent(self):
        from tools.knowledge_updater import compute_recency_weight
        from datetime import datetime, timedelta
        recent = datetime.utcnow() - timedelta(days=5)
        self.assertEqual(compute_recency_weight(recent), 1.0)

    def test_compute_recency_weight_old(self):
        from tools.knowledge_updater import compute_recency_weight
        from datetime import datetime, timedelta
        old = datetime.utcnow() - timedelta(days=200)
        self.assertEqual(compute_recency_weight(old), 0.1)

    def test_extract_key_finding(self):
        from tools.knowledge_updater import extract_key_finding
        abstract = "We propose a new method. It achieves 95% accuracy. Results show improvement."
        finding = extract_key_finding(abstract)
        self.assertIn("We propose", finding)

    def test_clean_text_removes_whitespace(self):
        from tools.knowledge_updater import clean_text
        result = clean_text("  hello   world  ")
        self.assertEqual(result, "hello world")

    def test_parse_arxiv_xml_no_entries(self):
        from tools.knowledge_updater import parse_arxiv_xml
        from datetime import datetime, timedelta
        cutoff = datetime.utcnow() - timedelta(days=7)
        result = parse_arxiv_xml("<feed></feed>", cutoff)
        self.assertEqual(result, [])

    def test_seen_hashes_roundtrip(self):
        from tools.knowledge_updater import load_seen_hashes, save_seen_hashes
        import tempfile, os
        # Patch STATE_PATH for test isolation
        original = __import__("tools.knowledge_updater", fromlist=["STATE_PATH"]).STATE_PATH
        test_state = Path(tempfile.mktemp(suffix=".json"))
        try:
            import tools.knowledge_updater as ku
            ku.STATE_PATH = test_state
            ku.save_seen_hashes({"hash1", "hash2"})
            loaded = ku.load_seen_hashes()
            self.assertIn("hash1", loaded)
            self.assertIn("hash2", loaded)
        finally:
            ku.STATE_PATH = original
            if test_state.exists():
                test_state.unlink()


if __name__ == "__main__":
    unittest.main(verbosity=2)
