"""
Memory Manager
Persistent session state: SQLite for metadata, FAISS for speaker embeddings.
"""

import json
import logging
import sqlite3
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

logger = logging.getLogger("funasr.memory")


class MemoryManager:
    """
    Manages persistent memory for the ASR agent:
    - SQLite: session metadata, correction patterns, domain glossaries
    - FAISS: speaker embedding index for cross-session speaker recognition
    """

    def __init__(self, config: Dict[str, Any]) -> None:
        self.config = config
        db_path = config.get("db_path", "./data/funasr_memory.db")
        self.db_path = Path(db_path)
        self.embedding_dim = config.get("embedding_dim", 256)
        self._conn: Optional[sqlite3.Connection] = None
        self._faiss_index = None
        self._speaker_id_map: Dict[int, str] = {}  # faiss_idx → speaker_id

    async def initialize(self) -> None:
        """Create database schema and FAISS index on startup."""
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._create_schema()
        self._init_faiss()
        logger.info(f"Memory initialized: {self.db_path}")

    def _create_schema(self) -> None:
        cursor = self._conn.cursor()
        cursor.executescript("""
            CREATE TABLE IF NOT EXISTS sessions (
                id TEXT PRIMARY KEY,
                audio_path TEXT,
                model TEXT,
                language TEXT,
                domain TEXT,
                num_speakers INTEGER,
                duration_seconds REAL,
                processing_time REAL,
                created_at REAL,
                output_dir TEXT,
                metadata_json TEXT
            );

            CREATE TABLE IF NOT EXISTS correction_patterns (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                domain TEXT,
                original_text TEXT,
                corrected_text TEXT,
                frequency INTEGER DEFAULT 1,
                created_at REAL
            );

            CREATE TABLE IF NOT EXISTS domain_glossaries (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                domain TEXT,
                term TEXT,
                correct_form TEXT,
                created_at REAL,
                UNIQUE(domain, term)
            );

            CREATE TABLE IF NOT EXISTS speaker_profiles (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                speaker_id TEXT,
                session_id TEXT,
                faiss_index INTEGER,
                created_at REAL
            );
        """)
        self._conn.commit()

    def _init_faiss(self) -> None:
        """Initialize FAISS index for speaker embeddings."""
        try:
            import faiss
            self._faiss_index = faiss.IndexFlatL2(self.embedding_dim)
            logger.info(f"FAISS index initialized (dim={self.embedding_dim})")
        except ImportError:
            logger.warning("FAISS not installed; speaker embedding search disabled")
            self._faiss_index = None

    async def save_session(self, session_data: Dict[str, Any]) -> None:
        """Persist session metadata to SQLite."""
        if self._conn is None:
            return

        cursor = self._conn.cursor()
        cursor.execute("""
            INSERT OR REPLACE INTO sessions
            (id, audio_path, model, language, domain, num_speakers,
             duration_seconds, processing_time, created_at, output_dir, metadata_json)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            session_data.get("session_id"),
            session_data.get("audio_path"),
            session_data.get("model"),
            session_data.get("language"),
            session_data.get("domain"),
            session_data.get("num_speakers"),
            session_data.get("duration_seconds"),
            session_data.get("processing_time"),
            time.time(),
            session_data.get("output_dir"),
            json.dumps(session_data.get("export_paths", {})),
        ))
        self._conn.commit()
        logger.debug(f"Session saved: {session_data.get('session_id')}")

    async def get_session(self, session_id: str) -> Optional[Dict]:
        """Retrieve session metadata by ID."""
        if self._conn is None:
            return None

        cursor = self._conn.cursor()
        row = cursor.execute(
            "SELECT * FROM sessions WHERE id = ?", (session_id,)
        ).fetchone()

        return dict(row) if row else None

    async def list_sessions(self, limit: int = 20) -> List[Dict]:
        """List recent sessions."""
        if self._conn is None:
            return []

        cursor = self._conn.cursor()
        rows = cursor.execute(
            "SELECT * FROM sessions ORDER BY created_at DESC LIMIT ?", (limit,)
        ).fetchall()
        return [dict(r) for r in rows]

    async def save_correction_pattern(
        self,
        domain: str,
        original: str,
        corrected: str,
    ) -> None:
        """Record a successful LLM correction pattern for future learning."""
        if self._conn is None:
            return

        cursor = self._conn.cursor()
        cursor.execute("""
            INSERT INTO correction_patterns (domain, original_text, corrected_text, frequency, created_at)
            VALUES (?, ?, ?, 1, ?)
            ON CONFLICT DO UPDATE SET frequency = frequency + 1
        """, (domain, original, corrected, time.time()))
        self._conn.commit()

    async def get_correction_patterns(self, domain: str, limit: int = 50) -> List[Dict]:
        """Get top correction patterns for a domain to guide future LLM prompts."""
        if self._conn is None:
            return []

        cursor = self._conn.cursor()
        rows = cursor.execute("""
            SELECT original_text, corrected_text, frequency
            FROM correction_patterns
            WHERE domain = ?
            ORDER BY frequency DESC
            LIMIT ?
        """, (domain, limit)).fetchall()
        return [dict(r) for r in rows]

    async def save_glossary(self, domain: str, glossary: Dict[str, str]) -> None:
        """Persist domain glossary terms to SQLite."""
        if self._conn is None:
            return

        cursor = self._conn.cursor()
        for term, correct_form in glossary.items():
            cursor.execute("""
                INSERT OR REPLACE INTO domain_glossaries (domain, term, correct_form, created_at)
                VALUES (?, ?, ?, ?)
            """, (domain, term, correct_form, time.time()))
        self._conn.commit()

    async def get_glossary(self, domain: str) -> Dict[str, str]:
        """Retrieve stored glossary for a domain."""
        if self._conn is None:
            return {}

        cursor = self._conn.cursor()
        rows = cursor.execute(
            "SELECT term, correct_form FROM domain_glossaries WHERE domain = ?", (domain,)
        ).fetchall()
        return {r["term"]: r["correct_form"] for r in rows}

    async def add_speaker_embedding(
        self,
        speaker_id: str,
        session_id: str,
        embedding: Any,
    ) -> int:
        """Add speaker embedding to FAISS index; return FAISS index position."""
        if self._faiss_index is None:
            return -1

        import numpy as np

        emb = np.array(embedding, dtype=np.float32).reshape(1, -1)
        if emb.shape[1] != self.embedding_dim:
            logger.warning(f"Embedding dim mismatch: {emb.shape[1]} vs {self.embedding_dim}")
            return -1

        idx = self._faiss_index.ntotal
        self._faiss_index.add(emb)
        self._speaker_id_map[idx] = speaker_id

        # Persist to SQLite
        cursor = self._conn.cursor()
        cursor.execute("""
            INSERT INTO speaker_profiles (speaker_id, session_id, faiss_index, created_at)
            VALUES (?, ?, ?, ?)
        """, (speaker_id, session_id, idx, time.time()))
        self._conn.commit()

        return idx

    async def find_similar_speaker(
        self,
        embedding: Any,
        top_k: int = 3,
        threshold: float = 0.5,
    ) -> Optional[str]:
        """Search FAISS for closest speaker embedding; return speaker_id if within threshold."""
        if self._faiss_index is None or self._faiss_index.ntotal == 0:
            return None

        import numpy as np

        emb = np.array(embedding, dtype=np.float32).reshape(1, -1)
        distances, indices = self._faiss_index.search(emb, min(top_k, self._faiss_index.ntotal))

        if distances[0][0] < threshold:
            faiss_idx = int(indices[0][0])
            return self._speaker_id_map.get(faiss_idx)

        return None

    def close(self) -> None:
        """Clean up database connection."""
        if self._conn:
            self._conn.close()
            self._conn = None

    def __del__(self):
        self.close()
