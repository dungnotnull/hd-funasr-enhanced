# funasr-enhanced — Project Technical Specification

## Executive Summary

**funasr-enhanced** is a production-grade Industrial ASR Agent that forks FunASR v1.1.4, adds streaming inference (<300ms latency), multi-speaker diarization, punctuation restoration, and Claude-powered domain-specific transcript correction. The agent is self-improving: a daily ArXiv crawler ingests the latest ASR research into SECOND-KNOWLEDGE-BRAIN.md, enabling continuous capability updates.

**Fork baseline:** FunASR v1.1.4 (Paraformer-zh, Paraformer-en, SenseVoice)
**Improvement delta:** Whisper-v3 backbone option + streaming CTC + pyannote diarization + LLM correction layer

---

## Problem Statement

FunASR excels at batch ASR but lacks three production-critical capabilities:
1. **Streaming inference** — batch-only design imposes 2–5 second latency per utterance; live applications need <300ms
2. **Speaker diarization** — transcripts from multi-speaker audio contain no speaker attribution, making meeting transcripts unusable without post-processing
3. **Domain correction** — medical, legal, and technical terminology is frequently hallucinated or misrecognized by base ASR models

**Domain context:** Enterprise meeting transcription, medical dictation, call center quality assurance, multilingual conference streaming.

---

## Target Users & Use Cases

| User | Trigger | Agent Action |
|------|---------|-------------|
| Enterprise meeting host | Upload MP4/WAV recording | Transcribe → diarize → format as speaker-attributed SRT + summary |
| Medical professional | Real-time dictation via microphone | Stream ASR at <300ms → apply medical glossary correction → export SOAP note |
| Call center analyst | Batch process 1000 call recordings | Parallel ASR → anomaly flag (silence, frustration keywords) → CSV quality report |
| Research team | Multilingual conference recording | Whisper-v3 multilingual ASR → seamless-m4t-v2 translation → bilingual transcript |
| Developer | Custom domain glossary file | LLM learns domain terms → correction applied to all future transcripts in session |

---

## Agent Architecture

```
Audio Input (file / microphone / WebSocket stream)
        ↓
        ├── File Mode: load_audio() → split into chunks → asr_engine
        └── Stream Mode: mic_capture() → ring_buffer → streaming_asr (online CTC)
        ↓
┌─────────────────────────────────────────────────────────────────┐
│  Orchestrator (agent/orchestrator.py)                           │
│                                                                 │
│  Step 1: ASR Engine (asr_engine.py)                            │
│    - Model: Paraformer-en (default) OR Whisper-large-v3        │
│    - Output: raw transcript with timestamps                     │
│                                                                 │
│  Step 2: Streaming ASR (streaming_asr.py) [stream mode only]   │
│    - Chunked inference: 640ms audio frames                     │
│    - CTC streaming decoder with look-ahead buffer              │
│    - Latency target: <300ms from audio frame to partial text   │
│                                                                 │
│  Step 3: Diarization (diarization_engine.py)                   │
│    - pyannote/speaker-diarization-3.1                          │
│    - Merge speaker labels with ASR timestamps                  │
│    - Output: {speaker_id, start, end, text} per segment        │
│                                                                 │
│  Step 4: Transcript Processor (transcript_processor.py)         │
│    - Punctuation: oliverguhr/fullstop-punctuation-multilang    │
│    - LLM correction: domain glossary injection → Claude API    │
│    - Export: SRT, JSON, TXT, Markdown meeting summary          │
│                                                                 │
│  Memory: memory_manager.py                                     │
│    - Session state: speaker profiles, correction patterns      │
│    - SQLite + FAISS speaker embeddings                         │
└─────────────────────────────────────────────────────────────────┘
        ↓              ↓                   ↓
   Claude API     HuggingFace Models   ModelScope APIs
  (correction,   (Whisper, pyannote,   (Paraformer
   summary)       punctuation, BGE)     models)
        ↓
  Output: SRT + JSON + Markdown Summary
```

---

## Full Module Catalog

### `agent/modules/asr_engine.py`
- **Responsibility:** Core ASR inference; model selection (Paraformer vs Whisper)
- **Inputs:** audio file path or numpy array; config (model_name, language, task)
- **Outputs:** list of `{text, start, end, confidence}` segments
- **Tools Called:** `hf_model_manager.py` (Whisper), FunASR Python API (Paraformer)
- **Quality Gate:** WER < 5% on LibriSpeech test-clean for English; WER < 8% for Chinese

### `agent/modules/streaming_asr.py`
- **Responsibility:** Real-time chunked inference with CTC streaming decoder
- **Inputs:** audio stream (WebSocket or microphone buffer); chunk_size=640ms
- **Outputs:** partial transcripts streamed via callback; final transcript on silence
- **Quality Gate:** end-to-end latency < 300ms from last audio frame to partial text output

### `agent/modules/diarization_engine.py`
- **Responsibility:** Speaker diarization and speaker profile management
- **Inputs:** audio file path; num_speakers (optional, auto-detected if not given)
- **Outputs:** list of `{speaker_id, start, end}` segments merged with ASR output
- **Tools Called:** `hf_model_manager.py` (pyannote); `memory_manager.py` (speaker embeddings)
- **Quality Gate:** DER < 10% on AMI corpus

### `agent/modules/transcript_processor.py`
- **Responsibility:** Post-processing pipeline: punctuation, domain correction, export
- **Inputs:** raw transcript segments + speaker labels; domain glossary (optional)
- **Outputs:** formatted SRT, JSON, TXT, and Markdown meeting summary
- **Tools Called:** `hf_model_manager.py` (punctuation model); `llm_client.py` (Claude correction)
- **Quality Gate:** All exported formats valid; LLM correction does not alter >15% of tokens

---

## HuggingFace Model Selection

| Model | Task | Benchmark | Reason Chosen |
|-------|------|-----------|--------------|
| `openai/whisper-large-v3` | ASR | WER 2.7% LibriSpeech test-clean | Best open multilingual ASR; supports 99 languages; outperforms Paraformer on En |
| `pyannote/speaker-diarization-3.1` | Diarization | DER 8.2% AMI Mix-Headset | Best DER on public benchmarks; supports up to 20 speakers; ONNX export |
| `oliverguhr/fullstop-punctuation-multilang-large` | Punctuation | F1 97.3% EN | Multilingual (EN/DE/FR/IT); fast inference; transformer-based; best in class |
| `BAAI/bge-large-en-v1.5` | Speaker/Semantic Embedding | MTEB #4 | General-purpose embeddings for speaker profile search and session context |
| `facebook/seamless-m4t-v2-large` | Multilingual ASR+Translation | BLEU 31.2 (average) | Unified multilingual model; eliminates two-step ASR+translate pipeline |

---

## LLM API Integration Spec

**Provider Chain:** Claude (`claude-opus-4-8`) → OpenAI (`gpt-4o`) → Ollama (`llama3`)

### Prompt Templates

**Domain Correction Prompt:**
```
You are a professional medical/legal/technical transcription editor.
Given the raw ASR transcript and domain glossary, correct all terminology errors.
Preserve speaker labels and timestamps exactly. Output only the corrected transcript.

Domain: {domain}
Glossary: {glossary_json}
Raw Transcript:
{transcript}
```

**Meeting Summary Prompt:**
```
You are a professional meeting scribe.
Given the speaker-attributed transcript below, produce:
1. Executive Summary (3 sentences)
2. Key Discussion Points (bullet list per speaker)
3. Action Items (owner, deadline if mentioned)
4. Decisions Made

Transcript:
{diarized_transcript}
```

**Token Budget:** ~4,000 tokens input + ~1,000 tokens output per correction call.

---

## E2E Execution Flow

```
1. CLI invocation: python agent/main.py transcribe --input audio.wav --model whisper --domain medical
2. orchestrator.py: validate inputs → select ASR model → determine pipeline mode (batch/stream)
3. asr_engine.py: load Whisper-v3 → run inference → return segments with timestamps
4. diarization_engine.py: load pyannote-3.1 → run diarization → merge speaker labels
5. transcript_processor.py:
   a. oliverguhr punctuation restoration → punctuated_transcript
   b. LLM correction: inject medical glossary → Claude API → corrected_transcript
   c. Export: SRT + JSON + Markdown summary
6. memory_manager.py: store session metadata, speaker embeddings, correction patterns
7. Output: print summary + save files to ./output/{session_id}/
```

**Error Handling:**
- ASR failure → fall back from Whisper to Paraformer → log warning
- LLM API timeout → skip correction, output uncorrected transcript with warning flag
- Diarization failure → proceed with single-speaker transcript, log DER=N/A
- OOM (GPU) → auto-reduce batch size by 50%; retry; fail gracefully if CPU-only

---

## SECOND-KNOWLEDGE-BRAIN.md Integration

The agent's knowledge base is updated daily (fast-moving domain) via `tools/knowledge_updater.py`:
- **Sources:** ArXiv cs.CL + cs.SD + eess.AS, Interspeech, ICASSP, Papers with Code ASR leaderboard
- **Crawl pipeline:** fetch → parse abstract + key findings → score by recency × relevance → append to SECOND-KNOWLEDGE-BRAIN.md → deduplicate by URL/DOI hash
- **Output:** New papers inform LLM prompt refinement and HuggingFace model selection

---

## Quality Gates

1. **WER gate:** Whisper-v3 WER ≤ 5% on LibriSpeech test-clean; Paraformer WER ≤ 8% on AISHELL-2
2. **Latency gate:** Streaming ASR end-to-end latency < 300ms on RTX 3080+ GPU
3. **DER gate:** pyannote DER ≤ 10% on AMI Mix-Headset; speaker count auto-detection within ±1
4. **Correction gate:** LLM correction reduces domain-specific WER by ≥20% vs uncorrected; token change rate < 15%
5. **Export gate:** All output formats (SRT, JSON, TXT) pass schema validation before delivery

---

## Test Scenarios

See `tests/test-scenarios.md` for 5 detailed end-to-end scenarios.

---

## Key Design Decisions

1. **Paraformer-first, Whisper-optional:** Keep FunASR Paraformer as default for Chinese/multilingual (lower compute, faster); Whisper-v3 is opt-in via `--model whisper` for English where it excels
2. **pyannote over ECAPA-TDNN:** pyannote-3.1 integrates segmentation + embedding + clustering in one pipeline; eliminates custom integration code
3. **CTC streaming over attention streaming:** CTC decoding supports chunk-level output naturally; attention models need lookahead which increases latency
4. **SQLite for session state:** Lightweight, no external dependency; speaker embeddings stored as BLOB; FAISS index rebuilt on load
5. **Daily crawl for ASR domain:** ASR moves faster than most domains (Whisper-v3 → v4 expected); daily updates ensure model recommendations stay current
