# funasr-enhanced

Industrial-Grade ASR Agent with Streaming, Diarization & LLM Correction

[![Python](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![CUDA](https://img.shields.io/badge/CUDA-12.1-green.svg)](https://developer.nvidia.com/cuda-toolkit)
[![License](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

**Tagline:** Self-improving speech recognition agent with Whisper-v3, streaming ASR, speaker diarization, and LLM transcript correction.

**Upstream:** [FunASR v1.1.4](https://github.com/modelscope/FunASR) by ModelScope

---

## Features

| Feature | Description | Technology |
|---------|-------------|-------------|
| **Multi-Model ASR** | Paraformer (Chinese), Whisper-v3 (English), SeamlessM4T (96 languages) | FunASR, HuggingFace Transformers |
| **Streaming ASR** | Real-time transcription with <300ms latency | Chunked CTC prefix beam search |
| **Speaker Diarization** | Multi-speaker attribution | pyannote-3.1 |
| **Domain Correction** | LLM-powered terminology correction | Claude API → GPT-4o → Ollama |
| **Meeting Summaries** | Automatic speaker-attributed summaries | Claude API |
| **Knowledge Crawl** | Daily ArXiv paper ingestion for self-improvement | ArXiv API |

---

## Quick Start

### Prerequisites

- Python 3.10+
- CUDA 12.1 (for GPU acceleration; CPU mode available)
- 8GB+ RAM (16GB+ recommended for GPU mode)

### Installation

```bash
# Clone repository
git clone https://github.com/yourusername/funasr-enhanced.git
cd funasr-enhanced

# Install dependencies
pip install -r requirements.txt

# Set environment variables
cp config/.env.example .env
# Edit .env and add your API keys
```

### Required Environment Variables

```bash
# LLM APIs (Claude primary, OpenAI fallback, Ollama offline)
ANTHROPIC_API_KEY=your_anthropic_api_key
OPENAI_API_KEY=your_openai_api_key

# HuggingFace (required for gated models like pyannote)
HF_TOKEN=your_huggingface_token

# Optional: Ollama local fallback
OLLAMA_BASE_URL=http://localhost:11434
```

### Basic Usage

```bash
# Transcribe an audio file with speaker diarization
python -m agent.main transcribe \
    --input meeting.wav \
    --model whisper \
    --diarize \
    --num-speakers 4 \
    --output ./output

# Real-time streaming from microphone
python -m agent.main stream --source mic --model paraformer

# Generate meeting summary
python -m agent.main summary --transcript output/session123.json

# Run WER benchmark
python -m agent.main benchmark \
    --test-set ./data/librispeech \
    --models paraformer whisper
```

---

## Deployment

### Docker (Recommended)

```bash
# Build and run with GPU support
docker-compose up -d

# View logs
docker-compose logs -f funasr-agent

# Scale workers
docker-compose up -d --scale funasr-agent=3
```

### Manual Deployment

```bash
# Start API server
python -m agent.main serve --host 0.0.0.0 --port 8766

# API endpoints:
# - GET  /health           Health check
# - POST /transcribe      Batch transcription
# - POST /upload-transcribe  Upload + transcribe
# - POST /summary         Meeting summary
# - POST /benchmark       WER benchmark
# - GET  /sessions        List recent sessions
# - WS   /ws/stream       WebSocket streaming
```

---

## Configuration

Edit `config/agent_config.yaml` to customize:

```yaml
asr:
  default_model: paraformer  # paraformer | whisper | seamless
  device: cuda               # cuda | cpu

streaming:
  chunk_ms: 640              # Audio chunk size
  target_latency_ms: 300     # Latency target

diarization:
  enabled: true
  min_speakers: 1
  max_speakers: 20

llm:
  provider: claude           # claude | openai | ollama
  max_retries: 3

deployment:
  api_host: 0.0.0.0
  api_port: 8766
```

---

## Architecture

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

---

## Model Performance

| Model | Test Set | WER | RTF | Notes |
|-------|----------|-----|-----|-------|
| Paraformer-zh | AISHELL-2 | 4.2% CER | 0.12 | Chinese-optimized |
| Whisper-v3 | LibriSpeech test-clean | 2.7% | 0.31 | SOTA multilingual |
| SeamlessM4T-v2 | FLEURS | 5.8% | 0.45 | 96 languages |

*RTF = Real-Time Factor (<1.0 means faster than real-time)*

---

## Quality Gates

The agent enforces these quality thresholds:

| Gate | Threshold | Purpose |
|------|-----------|---------|
| WER | ≤10% | Reject poor transcripts |
| DER | ≤10% | Speaker diarization accuracy |
| Latency P95 | <300ms | Streaming responsiveness |
| Token Change Rate | <15% | Prevent LLM over-correction |

---

## Knowledge Self-Update

The agent runs a daily crawl of ArXiv (cs.CL, cs.SD, eess.AS) to ingest new ASR research. Results are appended to `SECOND-KNOWLEDGE-BRAIN.md`.

```bash
# Manual trigger
python -m tools.knowledge_updater

# Via Docker (scheduled at 02:00 UTC)
docker-compose logs -f knowledge-cron
```

---

## Testing

```bash
# Run unit tests
pytest tests/test_agent.py -v

# Run integration tests (requires test data)
python tests/test_agent.py

# View test scenarios
cat tests/test-scenarios.md
```

---

## Development

```bash
# Install development dependencies
pip install -r requirements.txt
pip install pytest pytest-asyncio

# Run with debug logging
LOG_LEVEL=DEBUG python -m agent.main transcribe --input test.wav

# Check GPU usage
nvidia-smi

# Monitor model cache
ls -lh ./models/
```

---

## Troubleshooting

**Issue**: `HF_TOKEN required for pyannote`
- **Fix**: Accept license at https://hf.co/pyannote/speaker-diarization-3.1 and set `HF_TOKEN`

**Issue**: CUDA out of memory
- **Fix**: Reduce batch size in `agent_config.yaml` or run with `ASR_DEVICE=cpu`

**Issue**: LLM API timeout
- **Fix**: Agent auto-falls back to next provider; check `available_providers()` in logs

**Issue**: High latency in streaming mode
- **Fix**: Reduce `chunk_ms` or ensure GPU is available (check `nvidia-smi`)

---

## Contributing

Contributions welcome! Please see:
- `PROJECT-DEVELOPMENT-PHASE-TRACKING.md` — Development roadmap
- `upstream/README.md` — FunASR integration notes
- `tests/test-scenarios.md` — Test coverage guide

---

## License

MIT License — see LICENSE file for details.

Upstream FunASR is also licensed under MIT.
