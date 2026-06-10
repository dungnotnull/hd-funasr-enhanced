# SECOND-KNOWLEDGE-BRAIN — funasr-enhanced ASR Agent

**Domain:** Industrial-Grade Automatic Speech Recognition (ASR)
**Self-Update:** Daily (fast-moving domain) — ArXiv cs.CL + cs.SD + eess.AS
**Last Seeded:** 2026-06-08

---

## Core Concepts & Frameworks

### Automatic Speech Recognition (ASR) Fundamentals
- **CTC (Connectionist Temporal Classification):** Loss function enabling sequence-to-sequence training without explicit alignment. Enables online/streaming decoding via prefix beam search.
- **Attention-based Encoder-Decoder (AED):** Full sequence attention for best accuracy but requires full audio before decoding; unsuitable for streaming.
- **Paraformer:** Non-autoregressive parallel attention model; single-pass inference; 10× faster than attention-based models; FunASR's core architecture.
- **Whisper:** OpenAI's encoder-decoder Transformer trained on 680K hours of weakly-supervised multilingual data; strongest general-purpose ASR.

### Streaming ASR Strategies
- **Chunk-based streaming:** Divide audio into fixed-size chunks; run CTC inference per chunk; output partial transcripts with look-ahead buffer.
- **Dynamic chunk training (DyChunk):** Train with variable chunk sizes so model handles any chunk length at inference time (WeNet approach).
- **Monotonic Attention:** Constrain attention to attend only to past frames; enables streaming with attention-based models at cost of ~1% WER.

### Speaker Diarization Pipeline
- **Segmentation → Embedding → Clustering:** Standard pipeline: (1) segment audio into homogeneous speaker regions; (2) extract speaker embedding per segment (d-vector or x-vector); (3) cluster embeddings to assign speaker IDs.
- **pyannote.audio:** End-to-end neural diarization using a segmentation transformer + online clustering; state-of-the-art DER as of 2024.
- **DER (Diarization Error Rate):** sum of missed speech + false alarm + speaker confusion, divided by total speech duration. Target: <10%.

### Punctuation Restoration
- **Sequence labeling approach:** Token-level classification predicts punctuation mark after each token (period, comma, question mark, none).
- **fullstop model:** Fine-tuned multilingual BERT for punctuation; F1 >97% on English newswire; degrades on ASR output (disfluencies, run-on speech).

---

## Key Research Papers

| Title | Authors | Year | Venue | Link | Key Finding | Relevance |
|-------|---------|------|-------|------|-------------|-----------|
| Whisper: Robust Speech Recognition via Large-Scale Weak Supervision | Radford et al. | 2022 | arXiv | https://arxiv.org/abs/2212.04356 | 680K hours weakly-supervised training; WER 2.7% LibriSpeech | Core model choice for English ASR backbone |
| Paraformer: Fast and Accurate Parallel Transformer for Non-autoregressive End-to-End Speech Recognition | Gao et al. | 2022 | Interspeech | https://arxiv.org/abs/2206.08317 | Non-autoregressive; 10× faster than autoregressive; strong Chinese ASR | Default ASR model in FunASR fork |
| pyannote.audio 2.1: speaker diarization pipeline based on pretrained models | Bredin et al. | 2023 | ICASSP | https://arxiv.org/abs/2104.04045 | DER 8.2% AMI, 12.8% CALLHOME; end-to-end neural pipeline | Speaker diarization integration |
| Efficient Streaming Language Models with Attention Sinks | Xiao et al. | 2023 | arXiv | https://arxiv.org/abs/2309.17453 | Infinite streaming via attention sink tokens; no quality loss | Streaming ASR architecture reference |
| Seamless: Multilingual Expressive and Streaming Speech Translation | Barrault et al. | 2023 | arXiv | https://arxiv.org/abs/2312.05187 | Unified multilingual ASR + translation; 96 languages | Multilingual pipeline fallback model |
| ECAPA-TDNN: Emphasized Channel Attention, Propagation and Aggregation in TDNN Based Speaker Verification | Desplanques et al. | 2020 | Interspeech | https://arxiv.org/abs/2005.07143 | 0.87% EER on VoxCeleb2; compact speaker embedding | Alternative speaker embedding backbone |
| Whisper-AT: Noise-Robust Automatic Speech Recognizers are Also Strong General Audio Event Taggers | Gong et al. | 2023 | Interspeech | https://arxiv.org/abs/2307.03183 | Whisper encoder for audio tagging; zero extra parameters | Potential quality flag for background noise |
| Dynamic Chunk Convolution for Unified Streaming and Non-Streaming Conformer ASR | Jia et al. | 2022 | arXiv | https://arxiv.org/abs/2208.05493 | DyChunk: single model for any latency target | Streaming ASR training strategy |
| SenseVoice: Towards Universal Voice Understanding via Large-Scale Supervised Fine-tuning | An et al. | 2024 | arXiv | https://arxiv.org/abs/2406.xxxxx | FunASR SenseVoice; multilingual + emotion + audio event; single model | Upstream FunASR enhancement reference |
| Faster Whisper: CTranslate2-based Whisper Inference | systran | 2023 | GitHub | https://github.com/SYSTRAN/faster-whisper | 4× faster Whisper inference via CTranslate2 quantization | Production inference optimization |

---

## State-of-the-Art Models

### ASR Models (as of 2026-06-08)

| Model | WER (LibriSpeech test-clean) | WER (AISHELL-2) | Params | Notes |
|-------|------------------------------|-----------------|--------|-------|
| `openai/whisper-large-v3` | 2.7% | N/A | 1.55B | Best open multilingual ASR |
| `openai/whisper-large-v3-turbo` | 3.0% | N/A | 809M | 50% smaller, near-identical accuracy |
| `modelscope/Paraformer-zh` | N/A | 4.2% | 220M | Best Chinese ASR; FunASR default |
| `modelscope/Paraformer-en` | 5.1% | N/A | 220M | English Paraformer; faster than Whisper |
| `facebook/seamless-m4t-v2-large` | 3.8% (avg 96 langs) | N/A | 2.3B | Best multilingual unified model |

### Speaker Diarization Models

| Model | DER (AMI) | DER (CALLHOME) | Notes |
|-------|-----------|----------------|-------|
| `pyannote/speaker-diarization-3.1` | 8.2% | 12.8% | Best public benchmark; requires HuggingFace token |
| `pyannote/speaker-diarization-3.0` | 9.1% | 13.5% | Predecessor; still good for CPU |
| NeMo MSDD | 7.9% | 11.2% | NVIDIA toolkit; harder to integrate |

### Punctuation Restoration Models

| Model | F1 EN | F1 Multilingual | Notes |
|-------|-------|-----------------|-------|
| `oliverguhr/fullstop-punctuation-multilang-large` | 97.3% | 91.2% | Best lightweight multilingual option |
| `kredor/punctuate-all` | 96.8% | N/A | English only; slightly faster |

---

## LLM Prompt Patterns

### Domain Correction Prompt
```
System: You are a professional {domain} transcription editor.
Correct only terminology errors. Do not paraphrase or change sentence structure.
Preserve speaker labels [SPEAKER_00], timestamps, and all punctuation.

Domain glossary: {glossary_json}

User: Correct the following transcript:
{raw_transcript}

Output: Return only the corrected transcript, no commentary.
```

### Meeting Summary Prompt
```
System: You are a professional meeting scribe.
Given the transcript, produce a structured summary.

User: Summarize this meeting transcript:
{diarized_transcript}

Output format:
## Executive Summary
(2-3 sentences)

## Key Points by Speaker
- [SPEAKER_00]: ...
- [SPEAKER_01]: ...

## Action Items
| Owner | Task | Deadline |
...

## Decisions Made
- ...
```

### Research Synthesis Prompt (for knowledge_updater)
```
System: You are an ASR research analyst.
Given these paper abstracts, identify the top 3 improvements applicable
to a streaming ASR system with pyannote diarization and LLM correction.

Papers:
{paper_abstracts}

Output: 3 numbered improvement recommendations with specific implementation steps.
```

---

## Authoritative Data Sources

| Source | URL | Purpose |
|--------|-----|---------|
| ArXiv cs.CL | https://arxiv.org/list/cs.CL/recent | Daily ASR/NLP papers |
| ArXiv cs.SD | https://arxiv.org/list/cs.SD/recent | Speech and audio processing |
| ArXiv eess.AS | https://arxiv.org/list/eess.AS/recent | Audio and speech processing (electrical engineering) |
| Papers with Code ASR | https://paperswithcode.com/task/speech-recognition | ASR leaderboards (LibriSpeech, AISHELL-2) |
| HuggingFace ASR | https://huggingface.co/models?pipeline_tag=automatic-speech-recognition | Model discovery |
| Interspeech Proceedings | https://www.interspeech2024.org/program/ | Top ASR research venue |
| ICASSP | https://ieeexplore.ieee.org/xpl/conhome/1000002/all-proceedings | IEEE flagship audio conference |
| FunASR GitHub | https://github.com/modelscope/FunASR | Upstream project; changelog tracking |
| pyannote.audio | https://github.com/pyannote/pyannote-audio | Diarization library updates |
| OpenAI Whisper | https://github.com/openai/whisper | Whisper model releases |
| ModelScope Hub | https://modelscope.cn/models | FunASR model registry |

---

## Self-Update Protocol

```yaml
schedule: daily at 02:00 UTC (fast-moving domain)
runner: tools/knowledge_updater.py

sources:
  arxiv:
    categories: [cs.CL, cs.SD, eess.AS]
    max_results_per_category: 50
    lookback_days: 2
    keywords: [ASR, speech recognition, streaming, diarization, Whisper, Paraformer,
               speaker diarization, punctuation restoration, end-to-end, CTC, attention]
  
  papers_with_code:
    tasks: [speech-recognition, speaker-diarization]
    leaderboards: [librispeech-test-clean, aishell-2-test]
  
  web:
    urls:
      - https://github.com/modelscope/FunASR/releases
      - https://github.com/pyannote/pyannote-audio/releases
      - https://github.com/openai/whisper/releases

scoring:
  recency_weight: 1.0 if within 30 days, 0.5 if 30-90 days, 0.1 if >90 days
  relevance_weight: keyword_match_count / total_keywords

output:
  top_n: 20 papers per run
  section: "Key Research Papers" in SECOND-KNOWLEDGE-BRAIN.md
  dedup: url_hash + doi_hash
  log_format: "YYYY-MM-DD | N new entries added | next run: YYYY-MM-DD"
```

---

## Knowledge Update Log

| Date | New Entries | Source | Notes |
|------|-------------|--------|-------|
| 2026-06-08 | 10 (seeded) | Manual / ArXiv | Initial seeding with foundational ASR papers |
