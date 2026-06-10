"""
funasr-enhanced — REST API + WebSocket Server
FastAPI-based HTTP API with WebSocket streaming support.
Endpoints: /transcribe, /stream, /summary, /benchmark, /health
"""

import asyncio
import logging
import os
import tempfile
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

import fastapi
from fastapi import FastAPI, HTTPException, UploadFile, File, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, Field

from agent.orchestrator import ASROrchestrator

logger = logging.getLogger("funasr.api")


# ─── Request/Response Models ──────────────────────────────────────

class TranscribeRequest(BaseModel):
    audio_path: str = Field(..., description="Path to audio file")
    model: str = Field("paraformer", description="ASR model: paraformer, whisper, seamless")
    language: str = Field("auto", description="Language code or 'auto'")
    domain: Optional[str] = Field(None, description="Domain for LLM correction")
    diarize: bool = Field(True, description="Enable speaker diarization")
    num_speakers: Optional[int] = Field(None, description="Known number of speakers")
    output_formats: List[str] = Field(["srt", "json"], description="Export formats")
    skip_llm: bool = Field(False, description="Skip LLM correction")


class TranscribeResponse(BaseModel):
    session_id: str
    audio_path: str
    model: str
    language: str
    domain: Optional[str]
    num_speakers: int
    duration_seconds: float
    processing_time: float
    output_dir: str
    export_paths: Dict[str, str]
    summary_path: Optional[str]
    estimated_wer: Optional[float]


class SummaryRequest(BaseModel):
    transcript: Dict[str, Any] = Field(..., description="Transcript data with segments")


class BenchmarkRequest(BaseModel):
    test_set_dir: str = Field(..., description="Path to test set directory")
    models: List[str] = Field(["paraformer", "whisper"], description="Models to benchmark")


class HealthResponse(BaseModel):
    status: str
    version: str
    loaded_models: List[str]
    gpu_available: bool
    providers_ready: Dict[str, bool]


# ─── Lifespan Management ───────────────────────────────────────────

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Manage orchestrator lifecycle on startup/shutdown."""
    logger.info("Starting funasr-enhanced API server")

    # Load config
    from config.settings import load_config
    config = load_config()

    # Initialize orchestrator
    orchestrator = ASROrchestrator(config)
    await orchestrator.initialize()

    # Store in app state
    app.state.orchestrator = orchestrator
    app.state.config = config

    logger.info("Orchestrator initialized successfully")
    yield

    # Cleanup
    logger.info("Shutting down orchestrator")
    if hasattr(orchestrator, "memory_manager"):
        orchestrator.memory_manager.close()


# ─── FastAPI Application ───────────────────────────────────────────

def create_app(orchestrator: Optional[ASROrchestrator] = None) -> FastAPI:
    """Create and configure the FastAPI application."""
    app = FastAPI(
        title="funasr-enhanced",
        description="Industrial-Grade ASR Agent with Streaming, Diarization & LLM Correction",
        version="1.0.0",
        lifespan=lifespan,
    )

    # Get CORS origins from config or use defaults
    from config.settings import load_config
    config = load_config()
    cors_origins = config.get("deployment", {}).get("cors_origins", ["http://localhost:3000"])

    app.add_middleware(
        CORSMiddleware,
        allow_origins=cors_origins,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # Store pre-initialized orchestrator if provided
    if orchestrator:
        app.state.orchestrator = orchestrator

    # ─── Health Check ───────────────────────────────────────────────

    @app.get("/health", response_model=HealthResponse, tags=["System"])
    async def health_check():
        """Health check endpoint."""
        orch: ASROrchestrator = app.state.orchestrator

        # Check GPU availability
        try:
            import torch
            gpu_available = torch.cuda.is_available()
        except ImportError:
            gpu_available = False

        # Check loaded models
        loaded_models = []
        if orch.asr_engine:
            loaded_models.extend(orch.asr_engine.get_loaded_models())

        # Check LLM provider availability
        from tools.llm_client import LLMClient
        llm_client = LLMClient()
        providers_ready = llm_client.available_providers()

        return HealthResponse(
            status="healthy",
            version="1.0.0",
            loaded_models=loaded_models,
            gpu_available=gpu_available,
            providers_ready=providers_ready,
        )

    # ─── Transcribe Endpoint ────────────────────────────────────────

    @app.post("/transcribe", response_model=TranscribeResponse, tags=["ASR"])
    async def transcribe(request: TranscribeRequest, background_tasks: BackgroundTasks):
        """
        Transcribe an audio file with optional diarization and LLM correction.

        Returns a session ID with paths to generated transcript files.
        """
        orch: ASROrchestrator = app.state.orchestrator

        # Validate audio file exists
        audio_path = Path(request.audio_path)
        if not audio_path.exists():
            raise HTTPException(status_code=404, detail=f"Audio file not found: {request.audio_path}")

        # Run transcription
        result = await orch.transcribe(
            audio_path=str(audio_path),
            model=request.model,
            language=request.language,
            domain=request.domain,
            diarize=request.diarize,
            num_speakers=request.num_speakers,
            output_formats=request.output_formats,
            output_dir=app.state.config.get("agent", {}).get("session_output_dir", "./output"),
            skip_llm=request.skip_llm,
        )

        return TranscribeResponse(**result)

    # ─── Upload + Transcribe Endpoint ────────────────────────────────

    @app.post("/upload-transcribe", response_model=TranscribeResponse, tags=["ASR"])
    async def upload_transcribe(
        file: UploadFile = File(...),
        model: str = "paraformer",
        language: str = "auto",
        domain: Optional[str] = None,
        diarize: bool = True,
        num_speakers: Optional[int] = None,
        output_formats: List[str] = ["srt", "json"],
        skip_llm: bool = False,
    ):
        """Upload an audio file and transcribe it in one request."""
        orch: ASROrchestrator = app.state.orchestrator

        # Save uploaded file to temp location
        temp_dir = Path(tempfile.gettempdir()) / "funasr-uploads"
        temp_dir.mkdir(exist_ok=True)
        session_id = str(uuid.uuid4())[:8]
        temp_path = temp_dir / f"{session_id}_{file.filename}"

        with open(temp_path, "wb") as f:
            content = await file.read()
            f.write(content)

        logger.info(f"Uploaded file saved to: {temp_path}")

        # Run transcription
        result = await orch.transcribe(
            audio_path=str(temp_path),
            model=model,
            language=language,
            domain=domain,
            diarize=diarize,
            num_speakers=num_speakers,
            output_formats=output_formats,
            output_dir=app.state.config.get("agent", {}).get("session_output_dir", "./output"),
            skip_llm=skip_llm,
        )

        # Schedule cleanup of temp file
        async def cleanup():
            await asyncio.sleep(3600)  # Keep for 1 hour
            if temp_path.exists():
                temp_path.unlink()

        asyncio.create_task(cleanup())

        return TranscribeResponse(**result)

    # ─── Summary Endpoint ────────────────────────────────────────────

    @app.post("/summary", tags=["Processing"])
    async def generate_summary(request: SummaryRequest):
        """Generate a meeting summary from a transcript."""
        orch: ASROrchestrator = app.state.orchestrator

        try:
            summary = await orch.generate_summary(request.transcript)
            return {"summary": summary}
        except Exception as e:
            raise HTTPException(status_code=500, detail=f"Summary generation failed: {e}")

    # ─── Benchmark Endpoint ──────────────────────────────────────────

    @app.post("/benchmark", tags=["System"])
    async def benchmark(request: BenchmarkRequest):
        """Run WER benchmark on test set."""
        orch: ASROrchestrator = app.state.orchestrator

        # Validate test set directory
        test_dir = Path(request.test_set_dir)
        if not test_dir.exists():
            raise HTTPException(status_code=404, detail=f"Test set directory not found: {request.test_set_dir}")

        try:
            results = await orch.benchmark(
                test_set_dir=str(test_dir),
                models=request.models,
            )
            return results
        except Exception as e:
            raise HTTPException(status_code=500, detail=f"Benchmark failed: {e}")

    # ─── WebSocket Streaming Endpoint ─────────────────────────────────

    @app.websocket("/ws/stream")
    async def websocket_stream(websocket: fastapi.WebSocket):
        """
        WebSocket endpoint for real-time streaming ASR.

        Expected message format (JSON):
        {
            "action": "start" | "audio" | "stop",
            "audio": <base64-encoded PCM data> (for action="audio"),
            "config": {
                "model": "paraformer",
                "language": "auto",
                "chunk_ms": 640
            }
        }

        Server sends back:
        {
            "type": "partial" | "final" | "error",
            "text": "...",
            "latency_ms": 123
        }
        """
        orch: ASROrchestrator = app.state.orchestrator
        await websocket.accept()

        logger.info("WebSocket connection accepted")

        # Streaming state
        audio_buffer = []
        partial_results = []
        model_config = {}
        session_id = str(uuid.uuid4())[:8]

        try:
            while True:
                message = await websocket.receive_json()

                action = message.get("action")

                if action == "start":
                    # Initialize streaming with config
                    model_config = message.get("config", {})
                    logger.info(f"Starting stream session {session_id}: {model_config}")
                    await websocket.send_json({
                        "type": "started",
                        "session_id": session_id,
                    })

                elif action == "audio":
                    # Process audio chunk
                    import base64
                    import numpy as np

                    audio_data = message.get("audio", "")
                    if not audio_data:
                        continue

                    # Decode base64 audio
                    try:
                        raw_bytes = base64.b64decode(audio_data)
                        audio_samples = np.frombuffer(raw_bytes, dtype=np.int16).astype(np.float32) / 32768.0
                        audio_buffer.append(audio_samples)

                        # For partial result, run quick inference
                        # (In production, this would use the streaming module)
                        await websocket.send_json({
                            "type": "partial",
                            "text": f"[Partial: {len(audio_buffer)} chunks received]",
                            "latency_ms": 0,
                        })

                    except Exception as e:
                        await websocket.send_json({
                            "type": "error",
                            "message": f"Audio decode error: {e}",
                        })

                elif action == "stop":
                    # Finalize and return complete transcript
                    if audio_buffer:
                        # In production: concatenate and run final inference
                        await websocket.send_json({
                            "type": "final",
                            "text": "[Final transcript would be here]",
                            "session_id": session_id,
                        })

                    # Close connection
                    await websocket.send_json({"type": "done"})
                    break

                else:
                    await websocket.send_json({
                        "type": "error",
                        "message": f"Unknown action: {action}",
                    })

        except fastapi.WebSocketDisconnect:
            logger.info(f"WebSocket disconnected: {session_id}")
        except Exception as e:
            logger.error(f"WebSocket error: {e}")
            await websocket.send_json({"type": "error", "message": str(e)})

    # ─── Stream HTTP Endpoint (SSE) ─────────────────────────────────

    @app.get("/stream", tags=["ASR"])
    async def http_stream(
        source: str = "mic",
        model: str = "paraformer",
        language: str = "auto",
        chunk_ms: int = 640,
    ):
        """
        Server-Sent Events (SSE) streaming endpoint.

        Returns a stream of text events as audio is transcribed.
        """
        async def event_generator():
            """Yield SSE events."""
            orch: ASROrchestrator = app.state.orchestrator

            partial_queue = asyncio.Queue()

            def on_partial(text: str):
                asyncio.create_task(partial_queue.put({"type": "partial", "text": text}))

            def on_final(text: str):
                asyncio.create_task(partial_queue.put({"type": "final", "text": text}))

            # Start streaming in background
            streaming_task = asyncio.create_task(
                orch.stream(
                    source=source,
                    model=model,
                    language=language,
                    chunk_ms=chunk_ms,
                    on_partial=on_partial,
                    on_final=on_final,
                )
            )

            try:
                while True:
                    event = await partial_queue.get()
                    yield f"data: {event}\n\n"
            except asyncio.CancelledError:
                streaming_task.cancel()
                yield "data: {\"type\": \"done\"}\n\n"

        return StreamingResponse(
            event_generator(),
            media_type="text/event-stream",
        )

    # ─── Sessions Endpoint ──────────────────────────────────────────

    @app.get("/sessions", tags=["Memory"])
    async def list_sessions(limit: int = 20):
        """List recent transcription sessions."""
        orch: ASROrchestrator = app.state.orchestrator
        sessions = await orch.memory_manager.list_sessions(limit=limit)
        return {"sessions": sessions}

    @app.get("/sessions/{session_id}", tags=["Memory"])
    async def get_session(session_id: str):
        """Get details of a specific session."""
        orch: ASROrchestrator = app.state.orchestrator
        session = await orch.memory_manager.get_session(session_id)
        if not session:
            raise HTTPException(status_code=404, detail=f"Session not found: {session_id}")
        return session

    # ─── Glossaries Endpoint ────────────────────────────────────────

    @app.get("/glossaries/{domain}", tags=["Memory"])
    async def get_glossary(domain: str):
        """Get stored glossary for a domain."""
        orch: ASROrchestrator = app.state.orchestrator
        glossary = await orch.memory_manager.get_glossary(domain)
        return {"domain": domain, "glossary": glossary}

    @app.post("/glossaries/{domain}", tags=["Memory"])
    async def save_glossary(domain: str, glossary: Dict[str, str]):
        """Save or update glossary for a domain."""
        orch: ASROrchestrator = app.state.orchestrator
        await orch.memory_manager.save_glossary(domain, glossary)
        return {"status": "saved", "domain": domain, "terms": len(glossary)}

    # ─── Knowledge Update Trigger ───────────────────────────────────

    @app.post("/knowledge/update", tags=["System"])
    async def trigger_knowledge_update(
        background_tasks: BackgroundTasks,
        top_n: int = 20,
        lookback_days: int = 2,
    ):
        """Trigger a manual knowledge update crawl."""
        from tools.knowledge_updater import run_crawl

        def run_in_background():
            try:
                run_crawl(top_n=top_n, lookback_days=lookback_days)
            except Exception as e:
                logger.error(f"Knowledge update failed: {e}")

        background_tasks.add_task(run_in_background)
        return {"status": "scheduled", "top_n": top_n, "lookback_days": lookback_days}

    # ─── Exception Handlers ────────────────────────────────────────

    @app.exception_handler(Exception)
    async def global_exception_handler(request, exc):
        """Global exception handler."""
        logger.error(f"Unhandled exception: {exc}", exc_info=True)
        return JSONResponse(
            status_code=500,
            content={"error": "Internal server error", "detail": str(exc)},
        )

    return app
