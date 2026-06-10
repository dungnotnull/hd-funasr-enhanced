# funasr-enhanced — Test Scenarios

## Scenario 1: English Meeting Transcription with Speaker Diarization

**Trigger:** User uploads a 45-minute English meeting recording with 4 participants.

**Input:**
- File: `meeting_eng_4speakers.wav` (WAV, 16kHz, mono)
- Model: Whisper-v3
- Diarization: enabled
- Domain: None (general)
- Output: SRT + JSON

**Expected Agent Actions:**
1. Load Whisper-v3 via `hf_model_manager.py`
2. Run ASR → 847 segments with timestamps
3. Load `pyannote/speaker-diarization-3.1` → detect 4 speakers (SPEAKER_00–03)
4. Merge speaker labels with ASR timestamps
5. Apply oliverguhr punctuation restoration
6. Export SRT with speaker labels; JSON with full metadata

**Expected Output:**
- `{session_id}.srt` — speaker-attributed subtitles
- `{session_id}.json` — structured segments with speaker_id, start, end, text
- Console: `4 speakers detected | WER estimated: N/A | Duration: 45.2m`

**Success Criteria:**
- SRT file valid (parseable by VLC/ffmpeg)
- Speaker attribution covers >95% of segments
- Processing time < 3× real-time (i.e., <135 minutes for 45 min audio)
- No Python exceptions raised

---

## Scenario 2: Chinese Medical Dictation with LLM Correction

**Trigger:** Medical professional dictates in Chinese; uploads WAV file.

**Input:**
- File: `medical_dictation_zh.wav` (WAV, 16kHz, mono, 8 minutes)
- Model: Paraformer (default for Chinese)
- Diarization: disabled (single speaker)
- Domain: medical
- Glossary: `config/glossaries/medical.json` (includes: 肺栓塞, 皮质醇, 胰岛素抵抗)
- Output: TXT + JSON

**Expected Agent Actions:**
1. Load Paraformer-zh via FunASR API
2. Run batch ASR → Chinese segments
3. Apply oliverguhr punctuation (or Chinese-specific punctuation)
4. Inject medical glossary into Claude API prompt
5. LLM correction: fix domain terminology errors
6. Verify token change rate < 15%
7. Export corrected TXT and JSON

**Expected Output:**
- `{session_id}.txt` — corrected Chinese medical transcript
- Token change rate ≤ 0.12 (12%)
- Medical terms in output match glossary entries

**Success Criteria:**
- Domain-specific WER reduced ≥20% vs uncorrected baseline
- No hallucinated medical terms not in the original audio
- LLM fallback to GPT-4o if Claude API unavailable

---

## Scenario 3: Real-Time Streaming ASR (Microphone)

**Trigger:** Developer runs `python agent/main.py stream --source mic --model paraformer`

**Input:**
- Real-time microphone audio at 16kHz
- Chunk size: 640ms
- Model: Paraformer (streaming)

**Expected Agent Actions:**
1. Open sounddevice microphone input stream
2. For each 640ms chunk:
   - Compute RMS → silence/speech detection
   - Run chunked CTC inference → partial text
   - Stream partial text to stdout
3. On silence (>1.5s): finalize utterance, print final text
4. Ctrl+C → graceful shutdown

**Expected Output:**
- Console: `[PARTIAL] Hello, my name...`
- Console: `[FINAL] Hello, my name is John and I'm calling about the meeting today.`
- Measured end-to-end latency < 300ms (P95)

**Success Criteria:**
- Streaming runs without audio buffer overflow on 5-minute test
- Partial text updated within 300ms of audio chunk arrival
- Final text accuracy comparable to batch mode (within 2% WER)

---

## Scenario 4: WER Benchmark Across Models

**Trigger:** `python agent/main.py benchmark --test-set ./data/librispeech_testclean --models paraformer whisper`

**Input:**
- Test set: LibriSpeech test-clean subset (100 files, reference transcripts included)
- Models: Paraformer-en, Whisper-v3

**Expected Agent Actions:**
1. Iterate over all WAV files in test set
2. For each file and each model:
   - Run ASR inference
   - Compute WER vs reference transcript using edit distance
3. Compute mean WER and mean RTF per model
4. Save results to `benchmark_results.json`
5. Print summary table

**Expected Output:**
```json
{
  "paraformer": {"wer": 0.051, "rtf": 0.18, "num_files": 100},
  "whisper":    {"wer": 0.027, "rtf": 0.31, "num_files": 100}
}
```

**Success Criteria:**
- Whisper WER ≤ 5% (target: 2.7%)
- Paraformer WER ≤ 8%
- Both models complete benchmark without crashing
- RTF < 1.0 (faster than real-time on GPU)

---

## Scenario 5: Multilingual Conference Recording

**Trigger:** User uploads a 2-hour conference recording with English, Mandarin, and Spanish segments.

**Input:**
- File: `conference_multilingual.wav`
- Model: seamless (SeamlessM4T-v2)
- Diarization: enabled, num_speakers=8
- Language: auto-detect
- Output: SRT + JSON + MD (meeting summary)

**Expected Agent Actions:**
1. Load SeamlessM4T-v2-large
2. Auto-detect language per segment
3. Run multilingual ASR (English, Mandarin, Spanish)
4. Run pyannote diarization → assign 8 speaker IDs
5. Apply punctuation restoration
6. Generate meeting summary via Claude API (speaker-attributed)
7. Export SRT, JSON, and Markdown summary

**Expected Output:**
- SRT file with language-tagged segments
- JSON with `language` field per segment
- `{session_id}_summary.md` — meeting summary with action items

**Success Criteria:**
- Language detection correct for ≥90% of segments
- All 8 speakers assigned unique IDs
- Meeting summary includes at least 3 action items extracted from transcript
- Total processing time < 6× real-time for 2-hour audio

---

## Scenario 6: Knowledge Updater Daily Crawl

**Trigger:** Docker cron container runs `python tools/knowledge_updater.py 20 2` at 02:00 UTC.

**Expected Agent Actions:**
1. Fetch ArXiv cs.CL, cs.SD, eess.AS (last 2 days)
2. Fetch GitHub releases for FunASR, pyannote, Whisper
3. Score papers by recency × relevance
4. Deduplicate against previously seen hashes
5. Append top-20 papers to SECOND-KNOWLEDGE-BRAIN.md
6. Save updated state to `data/crawler_state.json`

**Expected Output:**
- Console: `Knowledge Updater: 15 new entries added`
- SECOND-KNOWLEDGE-BRAIN.md: new rows in Auto-Crawled Papers section
- `data/crawler_state.json`: updated with new seen_hashes

**Success Criteria:**
- No duplicate papers added in consecutive runs
- Crawl completes in < 2 minutes
- At least 5 papers added per run (assuming active ArXiv)
- SECOND-KNOWLEDGE-BRAIN.md update log has correct ISO timestamp

---

## Scenario 7: LLM Provider Fallback

**Trigger:** ANTHROPIC_API_KEY is invalid; OPENAI_API_KEY is valid.

**Input:**
- File: `sample_audio.wav`
- Domain: technical
- LLM correction enabled

**Expected Agent Actions:**
1. ASR runs normally (no LLM dependency)
2. transcript_processor.py attempts LLM correction
3. Claude API call → `401 Unauthorized` exception
4. LLM client falls back to OpenAI GPT-4o
5. Correction applied using GPT-4o
6. Warning logged: `Provider claude failed; using openai`

**Success Criteria:**
- Transcript exported successfully
- `correction_applied: true` in JSON metadata
- Log contains provider fallback warning
- No crash; graceful degradation confirmed
