# funasr-enhanced — Industrial-Grade ASR Agent (FunASR Fork)

**Tagline:** Self-improving speech recognition agent with Whisper-v3, streaming ASR, speaker diarization, and LLM transcript correction.

**Current Build Phase:** Phase 0 — Research & Architecture

---

## Problem Statement

Production ASR pipelines suffer from three critical gaps: (1) rigid batch-only inference with 2–5 second latency unsuitable for live transcription; (2) no speaker attribution, making multi-person meeting transcripts unusable; (3) domain-specific terminology errors (medical, legal, technical) that hallmark vanilla ASR outputs. FunASR is one of the strongest open-source ASR platforms (ModelScope ecosystem, Paraformer architecture), but it lacks streaming-first design, integrated diarization, and LLM correction. This agent forks FunASR, adds all three capabilities, and continuously improves through weekly research paper ingestion.

**Upstream:** https://github.com/modelscope/FunASR | **Pinned Tag:** v1.1.4

---

## Agent Architecture

```
Audio Input (file / mic / stream)
        ↓
┌─────────────────────────────────────────────────────────┐
│  Orchestrator (agent/orchestrator.py)                   │
│  ┌──────────────┐  ┌─────────────────┐  ┌───────────┐  │
│  │  ASR Engine  │→ │  Diarization    │→ │ Processor │  │
│  │  (Paraformer │  │  (pyannote-3.1) │  │  (LLM     │  │
│  │   /Whisper)  │  └─────────────────┘  │  correct) │  │
│  └──────────────┘         ↕             └───────────┘  │
│       ↕              ┌──────────────────────────────┐   │
│  ┌────────────────┐  │  Streaming ASR Module        │   │
│  │ Memory/Session │  │  (chunked CTC, <300ms)       │   │
│  └────────────────┘  └──────────────────────────────┘   │
└─────────────────────────────────────────────────────────┘
        ↓              ↓              ↓
   LLM API       HuggingFace    External APIs
  (Claude)      (Whisper/pyannote)  (ModelScope)
        ↓
  Transcript (JSON + SRT + TXT)
```

**Step-by-step flow:**
1. `asr_engine.py` — selects Paraformer (default) or Whisper-v3 based on config; runs inference
2. `streaming_asr.py` — chunked CTC streaming with <300ms latency for live audio
3. `diarization_engine.py` — pyannote speaker diarization; merges speaker labels into transcript
4. `transcript_processor.py` — punctuation restoration, LLM domain correction, formatting
5. `memory_manager.py` — stores session history, speaker embeddings, correction patterns

---

## Module Catalog

| Module | File | Description |
|--------|------|-------------|
| ASR Engine | `agent/modules/asr_engine.py` | Paraformer + Whisper-v3 inference, WER benchmarking, model switching |
| Streaming ASR | `agent/modules/streaming_asr.py` | Chunked audio streaming, CTC-based online decoding, <300ms latency |
| Diarization Engine | `agent/modules/diarization_engine.py` | pyannote-3.1 speaker diarization, speaker embedding, label merging |
| Transcript Processor | `agent/modules/transcript_processor.py` | Punctuation restoration, LLM domain correction, export to SRT/JSON/TXT |

---

## HuggingFace Models

| Model ID | Task | Why Chosen |
|----------|------|-----------|
| `openai/whisper-large-v3` | Speech Recognition | SOTA WER on CommonVoice/LibriSpeech; multilingual (99 langs) |
| `pyannote/speaker-diarization-3.1` | Speaker Diarization | Best DER on AMI/AISHELL benchmark; ONNX export support |
| `oliverguhr/fullstop-punctuation-multilang-large` | Punctuation Restoration | 97%+ F1 on German/English; runs on CPU; multilingual |
| `BAAI/bge-large-en-v1.5` | Speaker Embedding / Semantic Search | MTEB leaderboard top-5; speaker profile matching |
| `facebook/seamless-m4t-v2-large` | Cross-lingual Translation ASR | Unified multilingual ASR + translation in one model |

---

## LLM API Integration

**Provider Priority:** Claude (`claude-opus-4-8`) → OpenAI (`gpt-4o`) → Ollama (`llama3`)

**Use Cases Within This Agent:**
- Domain-specific transcript correction: inject domain glossary → LLM fixes terminology errors
- Meeting summary generation: speaker-attributed transcript → structured summary with action items
- Research synthesis: new ASR papers → prioritized improvement recommendations
- Quality explanation: LLM explains WER regression causes in plain language

---

## Knowledge Crawl Sources

| Source | Categories / URLs | Frequency |
|--------|------------------|-----------|
| ArXiv | cs.CL, cs.SD, eess.AS | Daily (fast-moving domain) |
| Interspeech | proceedings.interspeech.org | Weekly |
| ICASSP | IEEE ICASSP proceedings | Weekly |
| Papers with Code | ASR leaderboard (LibriSpeech, CommonVoice) | Weekly |
| ModelScope Blog | modelscope.cn/blogs | Weekly |

---

## Supporting Tools

- `tools/knowledge_updater.py` — ArXiv cs.CL/cs.SD/eess.AS daily crawl → SECOND-KNOWLEDGE-BRAIN.md
- `tools/llm_client.py` — Claude/GPT/Ollama unified client with streaming support
- `tools/hf_model_manager.py` — Lazy-load Whisper, pyannote, punctuation, BGE models

---

## Active Development Tasks

- [ ] Pin FunASR at v1.1.4; run baseline WER benchmark (LibriSpeech test-clean)
- [ ] Implement asr_engine.py with Paraformer/Whisper toggle
- [ ] Implement streaming_asr.py with <300ms chunked CTC
- [ ] Integrate pyannote-3.1 in diarization_engine.py
- [ ] Implement transcript_processor.py with punctuation + LLM correction
- [ ] Wire orchestrator.py with all modules
- [ ] Implement knowledge_updater.py daily ArXiv crawl
- [ ] Docker Compose: agent + GPU passthrough
- [ ] Run all 5 test scenarios
- [ ] Update progression.json → move folder 6 to completed
