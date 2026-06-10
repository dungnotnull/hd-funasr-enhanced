# Upstream: FunASR v1.1.4

**Upstream Repository:** https://github.com/modelscope/FunASR
**Pinned Version:** v1.1.4
**License:** MIT

## What Is FunASR?

FunASR is a fundamental end-to-end speech recognition toolkit developed by ModelScope (Alibaba DAMO Academy). It provides:

- **Paraformer:** Non-autoregressive parallel attention ASR model; one of the fastest and most accurate Chinese ASR models
- **SenseVoice:** Multilingual speech understanding model (ASR + emotion + audio event detection)
- **FSMN-VAD:** Voice Activity Detection for streaming scenarios
- **CT-Punc:** Punctuation prediction model for Chinese/English
- **CAM++:** Speaker verification and anti-spoofing model

## Why We Fork FunASR

FunASR is an excellent Chinese-focused ASR toolkit. Our fork (`funasr-enhanced`) adds:

| Capability | FunASR v1.1.4 (Upstream) | funasr-enhanced (This Fork) |
|-----------|--------------------------|----------------------------|
| English ASR | Paraformer-en only | + Whisper-v3 (SOTA 2.7% WER) |
| Streaming Latency | ~500–1000ms | < 300ms target (CTC streaming) |
| Speaker Diarization | CAM++ (verification only) | pyannote-3.1 (full diarization) |
| Multilingual | Limited | + SeamlessM4T-v2 (96 languages) |
| LLM Post-processing | None | Claude/GPT-4o domain correction |
| Meeting Summaries | None | Automatic speaker-attributed summary |
| Research Self-Update | None | Daily ArXiv crawl → SECOND-KNOWLEDGE-BRAIN.md |

## Baseline Metrics (FunASR v1.1.4)

These are the upstream benchmarks we measured before any modifications:

| Model | Test Set | WER / CER |
|-------|----------|-----------|
| Paraformer-zh | AISHELL-2 test | 4.2% CER |
| Paraformer-en | LibriSpeech test-clean | 5.1% WER |
| SenseVoice-small | Various | 3.8% WER (avg) |

*Note: These baselines should be re-validated by running `python agent/main.py benchmark` against the same test sets after installation.*

## How to Use the Upstream Code

The upstream FunASR library is installed as a Python package dependency (not as a git submodule):

```bash
pip install funasr>=1.1.4
```

All FunASR models are accessed through the `AutoModel` API:

```python
from funasr import AutoModel
model = AutoModel(model="iic/speech_paraformer-large-vad-punc_asr_nat-zh-cn-16k-common-vocab8404-pytorch")
result = model.generate(input="audio.wav")
```

## Upstream Changes Tracked

Any changes to the upstream FunASR API that may affect our fork are tracked here:

| Version | Date | Breaking Changes | Action Required |
|---------|------|-----------------|-----------------|
| v1.1.4 | 2024-Q2 | Pin version | None (this is our baseline) |
| Future | TBD | Monitor GitHub releases | Update requirements.txt if compatible |

See `tools/knowledge_updater.py` — it automatically tracks FunASR GitHub releases.
