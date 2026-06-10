#!/usr/bin/env python3
"""
funasr-enhanced — Industrial ASR Agent
Entry point: CLI with transcribe / stream / benchmark / summary / serve subcommands.
"""

import argparse
import asyncio
import json
import logging
import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from agent.orchestrator import ASROrchestrator
from config.settings import load_config

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("funasr-enhanced")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="funasr-enhanced",
        description="Industrial ASR Agent — streaming transcription, diarization, LLM correction",
    )
    parser.add_argument("--config", default="config/agent_config.yaml", help="Path to config file")
    parser.add_argument("--verbose", "-v", action="store_true", help="Enable debug logging")

    subparsers = parser.add_subparsers(dest="command", required=True)

    # transcribe subcommand
    t = subparsers.add_parser("transcribe", help="Transcribe an audio file")
    t.add_argument("--input", "-i", required=True, help="Path to audio file (WAV/MP3/M4A/FLAC)")
    t.add_argument("--model", choices=["paraformer", "whisper", "seamless"], default="paraformer",
                   help="ASR model to use")
    t.add_argument("--language", "-l", default="auto", help="Language code (e.g. en, zh, auto)")
    t.add_argument("--domain", default=None, help="Domain for LLM correction (medical/legal/technical)")
    t.add_argument("--glossary", default=None, help="Path to domain glossary JSON file")
    t.add_argument("--diarize", action="store_true", help="Enable speaker diarization")
    t.add_argument("--num-speakers", type=int, default=None, help="Known number of speakers")
    t.add_argument("--output", "-o", default="./output", help="Output directory")
    t.add_argument("--format", nargs="+", choices=["srt", "json", "txt", "md"], default=["srt", "json"],
                   help="Output formats")
    t.add_argument("--no-llm", action="store_true", help="Skip LLM correction step")

    # stream subcommand
    s = subparsers.add_parser("stream", help="Real-time streaming ASR from microphone or WebSocket")
    s.add_argument("--source", choices=["mic", "websocket"], default="mic", help="Audio source")
    s.add_argument("--ws-url", default=None, help="WebSocket URL for audio stream")
    s.add_argument("--model", choices=["paraformer", "whisper"], default="paraformer")
    s.add_argument("--language", "-l", default="auto")
    s.add_argument("--chunk-ms", type=int, default=640, help="Audio chunk size in milliseconds")

    # benchmark subcommand
    b = subparsers.add_parser("benchmark", help="Benchmark ASR models on test sets")
    b.add_argument("--test-set", required=True, help="Path to test set directory (audio + transcripts)")
    b.add_argument("--models", nargs="+", default=["paraformer", "whisper"],
                   help="Models to benchmark")
    b.add_argument("--output", "-o", default="./benchmark_results.json")

    # summary subcommand
    sm = subparsers.add_parser("summary", help="Generate meeting summary from transcript file")
    sm.add_argument("--transcript", required=True, help="Path to JSON transcript file")
    sm.add_argument("--output", "-o", default=None, help="Output markdown file")

    # serve subcommand (REST API + WebSocket)
    srv = subparsers.add_parser("serve", help="Start REST API server")
    srv.add_argument("--host", default="0.0.0.0")
    srv.add_argument("--port", type=int, default=8766)
    srv.add_argument("--workers", type=int, default=1)

    return parser


async def cmd_transcribe(args, orchestrator: ASROrchestrator) -> None:
    glossary = None
    if args.glossary:
        with open(args.glossary) as f:
            glossary = json.load(f)

    result = await orchestrator.transcribe(
        audio_path=args.input,
        model=args.model,
        language=args.language,
        domain=args.domain,
        glossary=glossary,
        diarize=args.diarize,
        num_speakers=args.num_speakers,
        output_formats=args.format,
        output_dir=args.output,
        skip_llm=args.no_llm,
    )

    print(f"\n[OK] Transcript saved to: {result['output_dir']}")
    print(f"     Session ID : {result['session_id']}")
    print(f"     Duration   : {result['duration_seconds']:.1f}s")
    print(f"     Speakers   : {result.get('num_speakers', 'N/A')}")
    print(f"     WER (est.) : {result.get('estimated_wer', 'N/A')}")
    if result.get("summary_path"):
        print(f"     Summary    : {result['summary_path']}")


async def cmd_stream(args, orchestrator: ASROrchestrator) -> None:
    print("[STREAM] Starting real-time streaming ASR. Press Ctrl+C to stop.")
    await orchestrator.stream(
        source=args.source,
        ws_url=args.ws_url,
        model=args.model,
        language=args.language,
        chunk_ms=args.chunk_ms,
        on_partial=lambda text: print(f"\r[PARTIAL] {text}", end="", flush=True),
        on_final=lambda text: print(f"\n[FINAL] {text}"),
    )


async def cmd_benchmark(args, orchestrator: ASROrchestrator) -> None:
    print(f"[BENCHMARK] Running WER benchmark on: {args.test_set}")
    results = await orchestrator.benchmark(
        test_set_dir=args.test_set,
        models=args.models,
    )
    with open(args.output, "w") as f:
        json.dump(results, f, indent=2)
    print(f"[OK] Results saved to: {args.output}")
    for model, metrics in results.items():
        print(f"  {model}: WER={metrics['wer']:.2%}  RTF={metrics['rtf']:.3f}")


async def cmd_summary(args, orchestrator: ASROrchestrator) -> None:
    with open(args.transcript) as f:
        transcript = json.load(f)
    summary = await orchestrator.generate_summary(transcript)
    output_path = args.output or args.transcript.replace(".json", "_summary.md")
    Path(output_path).write_text(summary, encoding="utf-8")
    print(f"[OK] Summary saved to: {output_path}")


async def cmd_serve(args, orchestrator: ASROrchestrator) -> None:
    try:
        from agent.api_server import create_app
        import uvicorn

        app = create_app(orchestrator)
        config = uvicorn.Config(
            app, host=args.host, port=args.port, workers=args.workers, log_level="info"
        )
        server = uvicorn.Server(config)
        print(f"[SERVE] ASR API running at http://{args.host}:{args.port}")
        await server.serve()
    except ImportError:
        logger.error("FastAPI/uvicorn not installed. Run: pip install fastapi uvicorn")
        sys.exit(1)


async def main_async() -> None:
    parser = build_parser()
    args = parser.parse_args()

    if args.verbose:
        logging.getLogger().setLevel(logging.DEBUG)

    config = load_config(args.config)
    orchestrator = ASROrchestrator(config)
    await orchestrator.initialize()

    command_map = {
        "transcribe": cmd_transcribe,
        "stream": cmd_stream,
        "benchmark": cmd_benchmark,
        "summary": cmd_summary,
        "serve": cmd_serve,
    }

    handler = command_map.get(args.command)
    if handler:
        await handler(args, orchestrator)
    else:
        parser.print_help()


def main() -> None:
    try:
        asyncio.run(main_async())
    except KeyboardInterrupt:
        print("\n[STOPPED]")
    except Exception as e:
        logger.error(f"Fatal error: {e}", exc_info=True)
        sys.exit(1)


if __name__ == "__main__":
    main()
