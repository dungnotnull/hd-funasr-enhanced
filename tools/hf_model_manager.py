"""
HuggingFace Model Manager — funasr-enhanced
Lazy-loading registry for all 5 required HuggingFace models.
Models are downloaded on first use and cached locally.
"""

import logging
import os
from pathlib import Path
from typing import Any, Dict, Optional

logger = logging.getLogger("funasr.hf_model_manager")

MODEL_REGISTRY = {
    "whisper-large-v3": {
        "model_id": "openai/whisper-large-v3",
        "task": "automatic-speech-recognition",
        "description": "OpenAI Whisper large-v3 — SOTA multilingual ASR (WER 2.7% LibriSpeech test-clean)",
        "pipeline_type": "asr",
        "requires_gpu": True,
    },
    "whisper-turbo": {
        "model_id": "openai/whisper-large-v3-turbo",
        "task": "automatic-speech-recognition",
        "description": "Whisper large-v3-turbo — 50% smaller, near-identical accuracy to v3",
        "pipeline_type": "asr",
        "requires_gpu": False,
    },
    "speaker-diarization": {
        "model_id": "pyannote/speaker-diarization-3.1",
        "task": "speaker-diarization",
        "description": "pyannote speaker diarization 3.1 — DER 8.2% AMI Mix-Headset",
        "pipeline_type": "pyannote",
        "requires_token": True,
        "requires_gpu": False,
    },
    "punctuation": {
        "model_id": "oliverguhr/fullstop-punctuation-multilang-large",
        "task": "token-classification",
        "description": "Multilingual punctuation restoration — F1 97.3% English",
        "pipeline_type": "punctuation",
        "requires_gpu": False,
    },
    "text-embedding": {
        "model_id": "BAAI/bge-large-en-v1.5",
        "task": "feature-extraction",
        "description": "BGE large embeddings — MTEB top-5; used for speaker and semantic search",
        "pipeline_type": "embedding",
        "requires_gpu": False,
    },
    "seamless-m4t": {
        "model_id": "facebook/seamless-m4t-v2-large",
        "task": "automatic-speech-recognition",
        "description": "SeamlessM4T-v2 — unified multilingual ASR + translation (96 languages)",
        "pipeline_type": "seamless",
        "requires_gpu": True,
    },
}

CACHE_DIR = Path(os.environ.get("HF_CACHE_DIR", "./models"))


class HFModelManager:
    """
    Manages HuggingFace model lifecycle:
    - Lazy-load on first use
    - Cache locally in ./models/
    - Track GPU memory usage
    - Support ONNX export for deployment
    """

    def __init__(self, config: Optional[Dict] = None) -> None:
        self.config = config or {}
        self._loaded: Dict[str, Any] = {}
        self._hf_token = os.environ.get("HF_TOKEN") or self.config.get("hf_token")
        self._device = self.config.get("device", "auto")
        CACHE_DIR.mkdir(parents=True, exist_ok=True)

    def get(self, model_key: str) -> Any:
        """Get a model by registry key. Loads on first access."""
        if model_key not in MODEL_REGISTRY:
            available = ", ".join(MODEL_REGISTRY.keys())
            raise ValueError(f"Unknown model key: {model_key}. Available: {available}")

        if model_key not in self._loaded:
            self._loaded[model_key] = self._load_model(model_key)

        return self._loaded[model_key]

    def _load_model(self, model_key: str) -> Any:
        """Load model based on its pipeline_type."""
        spec = MODEL_REGISTRY[model_key]
        model_id = spec["model_id"]
        pipeline_type = spec["pipeline_type"]

        logger.info(f"Loading {model_key}: {model_id}")

        if spec.get("requires_token") and not self._hf_token:
            raise EnvironmentError(
                f"Model {model_id} requires HF_TOKEN. "
                "Set the HF_TOKEN environment variable and accept the model's license."
            )

        if pipeline_type == "asr":
            return self._load_asr_pipeline(model_id)
        elif pipeline_type == "pyannote":
            return self._load_pyannote(model_id)
        elif pipeline_type == "punctuation":
            return self._load_punctuation_model(model_id)
        elif pipeline_type == "embedding":
            return self._load_embedding_model(model_id)
        elif pipeline_type == "seamless":
            return self._load_seamless(model_id)
        else:
            raise ValueError(f"Unknown pipeline type: {pipeline_type}")

    def _load_asr_pipeline(self, model_id: str) -> Any:
        """Load Whisper ASR pipeline."""
        import torch
        from transformers import pipeline

        device_id = self._resolve_device_id()
        return pipeline(
            "automatic-speech-recognition",
            model=model_id,
            cache_dir=str(CACHE_DIR),
            device=device_id,
            chunk_length_s=30,
            stride_length_s=[6, 0],
            return_timestamps=True,
            token=self._hf_token,
        )

    def _load_pyannote(self, model_id: str) -> Any:
        """Load pyannote speaker diarization pipeline."""
        import torch
        from pyannote.audio import Pipeline

        pipeline = Pipeline.from_pretrained(
            model_id,
            use_auth_token=self._hf_token,
            cache_dir=str(CACHE_DIR),
        )

        import torch
        if self._device != "cpu" and torch.cuda.is_available():
            pipeline = pipeline.to(torch.device("cuda"))

        return pipeline

    def _load_punctuation_model(self, model_id: str) -> Any:
        """Load fullstop punctuation model."""
        try:
            from deepmultilingualpunctuation import PunctuationModel
            return PunctuationModel(model=model_id)
        except ImportError:
            logger.warning("deepmultilingualpunctuation not installed; trying transformers pipeline")
            from transformers import pipeline
            return pipeline(
                "token-classification",
                model=model_id,
                cache_dir=str(CACHE_DIR),
                aggregation_strategy="simple",
            )

    def _load_embedding_model(self, model_id: str) -> Any:
        """Load BGE embedding model via sentence-transformers."""
        try:
            from sentence_transformers import SentenceTransformer
            return SentenceTransformer(model_id, cache_folder=str(CACHE_DIR))
        except ImportError:
            logger.warning("sentence-transformers not installed; using transformers directly")
            from transformers import AutoTokenizer, AutoModel
            tokenizer = AutoTokenizer.from_pretrained(model_id, cache_dir=str(CACHE_DIR))
            model = AutoModel.from_pretrained(model_id, cache_dir=str(CACHE_DIR))
            return (tokenizer, model)

    def _load_seamless(self, model_id: str) -> Any:
        """Load SeamlessM4T-v2 for multilingual ASR + translation."""
        from transformers import AutoProcessor, SeamlessM4Tv2Model
        import torch

        processor = AutoProcessor.from_pretrained(model_id, cache_dir=str(CACHE_DIR))
        model = SeamlessM4Tv2Model.from_pretrained(model_id, cache_dir=str(CACHE_DIR))

        if self._device != "cpu" and torch.cuda.is_available():
            model = model.cuda()

        return (processor, model)

    def _resolve_device_id(self) -> int:
        """Resolve device to an integer ID for transformers pipeline."""
        import torch
        if self._device == "cpu":
            return -1
        if self._device == "auto" or self._device == "cuda":
            return 0 if torch.cuda.is_available() else -1
        if isinstance(self._device, int):
            return self._device
        return -1

    def unload(self, model_key: str) -> None:
        """Free memory for a loaded model."""
        if model_key in self._loaded:
            del self._loaded[model_key]
            try:
                import torch
                torch.cuda.empty_cache()
            except ImportError:
                pass
            logger.info(f"Unloaded: {model_key}")

    def unload_all(self) -> None:
        """Free all loaded models."""
        for key in list(self._loaded.keys()):
            self.unload(key)

    def list_loaded(self) -> list:
        return list(self._loaded.keys())

    def list_available(self) -> list:
        return list(MODEL_REGISTRY.keys())

    def model_info(self, model_key: str) -> Dict:
        """Return model metadata from registry."""
        if model_key not in MODEL_REGISTRY:
            raise ValueError(f"Unknown model: {model_key}")
        return {**MODEL_REGISTRY[model_key], "loaded": model_key in self._loaded}

    def embed_text(self, texts: list) -> Any:
        """Encode texts to embeddings using BGE model."""
        model = self.get("text-embedding")
        if hasattr(model, "encode"):
            return model.encode(texts, normalize_embeddings=True)
        # Fallback: transformers model
        tokenizer, encoder = model
        import torch
        inputs = tokenizer(texts, padding=True, truncation=True, return_tensors="pt")
        with torch.no_grad():
            outputs = encoder(**inputs)
        return outputs.last_hidden_state[:, 0, :].numpy()

    def compute_similarity(self, emb1: Any, emb2: Any) -> float:
        """Compute cosine similarity between two embeddings."""
        try:
            import numpy as np
            a = np.array(emb1).flatten()
            b = np.array(emb2).flatten()
            return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-8))
        except Exception:
            return 0.0

    def gpu_memory_usage(self) -> Dict[str, float]:
        """Return current GPU memory usage in GB."""
        try:
            import torch
            if not torch.cuda.is_available():
                return {}
            return {
                f"gpu_{i}": torch.cuda.memory_allocated(i) / 1e9
                for i in range(torch.cuda.device_count())
            }
        except ImportError:
            return {}
