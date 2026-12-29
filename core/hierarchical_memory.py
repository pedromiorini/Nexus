"""Hierarchical SQLite memory with optional FAISS semantic retrieval.

The class remains re-exported by ``core.constitutional_brain`` for legacy callers.
"""
# NEXUS_EXTRACTED_CORE_MODULE
import math
import sqlite3
import sys
import threading
import time
import weakref
from dataclasses import dataclass
from typing import Dict, List, Optional
import numpy as np

__all__ = [
    "HAS_SEMANTIC_MEMORY",
    "MemoryEntry",
    "RealHierarchicalMemory",
    "SentenceTransformer",
    "_escape_like_literal",
    "faiss",
    "np",
]

# ═══ SEMANTIC MEMORY DEPENDENCIES (v3.5 UPGRADE) ═══
try:
    from sentence_transformers import SentenceTransformer
    import faiss
    HAS_SEMANTIC_MEMORY = True
    print("✅ FAISS + SentenceTransformers loaded successfully")
except ImportError:
    SentenceTransformer = None
    faiss = None
    HAS_SEMANTIC_MEMORY = False
    print("⚠️  FAISS/SentenceTransformers not available - using keyword fallback")
# ═══════════════════════════════════════════════════

# ═══════════════════════════════════════════════════════════════════════════
# MÓDULO 1: HIERARCHICAL MEMORY (POST1+14)
# ═══════════════════════════════════════════════════════════════════════════

@dataclass
class MemoryEntry:
    """Entry na memória hierárquica"""
    id: int
    content: str
    timestamp: float
    importance: float
    access_count: int
    memory_type: str  # short_term, long_term

class RealHierarchicalMemory:
    """
    POST1: Hierarchical Memory - v3.5 HYBRID DENSE

    Combina persistência SQL + busca semântica FAISS + keyword fallback.
    Multiplica capacidade de retrieval com embeddings reais.
    """

    _KEYWORD_SEARCH_SQL = """
        SELECT id, content, importance, memory_type, access_count
        FROM memories
        WHERE content LIKE ? ESCAPE '\\'
        ORDER BY importance DESC, access_count DESC
        LIMIT ?
    """

    def __init__(self, db_path: str = ":memory:", model_name: str = 'all-MiniLM-L6-v2'):
        self.db_path = db_path
        self.conn = sqlite3.connect(db_path, check_same_thread=False)
        self._finalizer = weakref.finalize(self, self.conn.close)
        self.db_lock = threading.Lock()  # FIXED v3.65: Thread safety for SQLite
        self._create_tables()

        # Semantic memory components
        self.encoder = None
        self.index = None
        self.embedding_dim = 384  # Dimensão do all-MiniLM-L6-v2
        self.fallback_mode = True  # Default: keyword fallback
        self.id_to_index = {}  # Map memory_id → FAISS index
        self.index_to_id = []  # Map FAISS index → memory_id

        # Tentar carregar FAISS + SentenceTransformers
        if _active_dependency("HAS_SEMANTIC_MEMORY"):
            try:
                print(f"🔧 Loading SentenceTransformer model: {model_name}...")
                self.encoder = _active_dependency("SentenceTransformer")(model_name)
                self.index = _active_dependency("faiss").IndexFlatL2(self.embedding_dim)
                self.fallback_mode = False
                self._load_existing_embeddings()
                print("✅ POST1 Semantic Memory ACTIVE - FAISS index ready")
            except Exception as e:
                print(f"⚠️  FAISS initialization failed: {e}")
                print("⚠️  Falling back to keyword matching")
        else:
            print("⚠️  POST1 - Keyword fallback mode (install sentence-transformers + faiss for semantic search)")

    def close(self) -> None:
        """Fecha a conexão SQLite (idempotente); evita ResourceWarning no Python >= 3.13."""
        with self.db_lock:
            self._finalizer()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, traceback):
        self.close()

    def _create_tables(self):
        cursor = self.conn.cursor()
        cursor.executescript("""
            CREATE TABLE IF NOT EXISTS memories (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                content TEXT NOT NULL,
                timestamp REAL NOT NULL,
                importance REAL DEFAULT 0.5,
                access_count INTEGER DEFAULT 0,
                memory_type TEXT DEFAULT 'short_term',
                created_at REAL NOT NULL
            );
            CREATE TABLE IF NOT EXISTS embeddings (
                memory_id INTEGER PRIMARY KEY,
                embedding BLOB NOT NULL,
                FOREIGN KEY (memory_id) REFERENCES memories(id)
            );
            CREATE INDEX IF NOT EXISTS idx_type ON memories(memory_type);
            CREATE INDEX IF NOT EXISTS idx_importance ON memories(importance DESC);
        """)
        self.conn.commit()

    def _load_existing_embeddings(self):
        """Carregar embeddings existentes do banco para o índice FAISS"""
        if self.fallback_mode:
            return

        cursor = self.conn.cursor()
        cursor.execute("SELECT memory_id, embedding FROM embeddings ORDER BY memory_id")
        rows = cursor.fetchall()
        if rows:
            embeddings = []
            for mem_id, emb_blob in rows:
                emb = _active_dependency("np").frombuffer(emb_blob, dtype=_active_dependency("np").float32)
                embeddings.append(emb)
                self.index_to_id.append(mem_id)
                self.id_to_index[mem_id] = len(self.index_to_id) - 1

            embeddings_array = _active_dependency("np").array(embeddings).astype('float32')
            self.index.add(embeddings_array)
            print(f"📚 Loaded {len(rows)} existing embeddings into FAISS index")

    def store(self, content: str, memory_type: str = "short_term",
             importance: float = 0.5, metadata: Optional[Dict] = None) -> int:
        """Armazenar memória com embedding opcional"""
        if isinstance(importance, bool) or not isinstance(importance, (int, float)):
            raise ValueError("importance deve ser um número finito em [0, 1]")
        if not math.isfinite(importance) or importance < 0 or importance > 1:
            raise ValueError("importance deve ser um número finito em [0, 1]")
        # FIXED v3.67: Thread-safe with lock
        with self.db_lock:
            cursor = self.conn.cursor()
            ts = time.time()
            cursor.execute("""
                INSERT INTO memories (content, timestamp, importance, memory_type, created_at)
                VALUES (?, ?, ?, ?, ?)
            """, (content, ts, importance, memory_type, ts))
            memory_id = cursor.lastrowid
            # Criar embedding se modo semântico ativo
            if not self.fallback_mode and self.encoder:
                try:
                    emb = self.encoder.encode([content])[0].astype('float32')
                    cursor.execute(
                        "INSERT INTO embeddings (memory_id, embedding) VALUES (?, ?)",
                        (memory_id, emb.tobytes())
                    )
                    # Adicionar ao índice FAISS
                    self.index.add(emb.reshape(1, -1))
                    self.index_to_id.append(memory_id)
                    self.id_to_index[memory_id] = len(self.index_to_id) - 1
                except Exception as e:
                    print(f"⚠️  Failed to create embedding for memory {memory_id}: {e}")
            self.conn.commit()
            return memory_id

    def retrieve(self, query: str, limit: int = 5) -> List[Dict]:
        """
        Recuperar memórias via busca semântica (FAISS) ou keyword fallback.
        Retorna: List[Dict] com similarity, importance, etc.
        """
        # FIXED v3.68: Thread-safe with lock
        if isinstance(limit, bool) or not isinstance(limit, int):
            raise TypeError("limit must be an integer")
        if limit < 0:
            raise ValueError("limit must be non-negative")
        if limit == 0:
            return []
        with self.db_lock:
            # MODO SEMÂNTICO (FAISS)
            if not self.fallback_mode and self.encoder and self.index.ntotal > 0:
                try:
                    query_emb = self.encoder.encode([query])[0].astype('float32')
                    distances, indices = self.index.search(query_emb.reshape(1, -1), min(limit, self.index.ntotal))

                    results = []
                    cursor = self.conn.cursor()

                    for idx, dist in zip(indices[0], distances[0]):
                        if idx == -1:  # FAISS retorna -1 para índices inválidos
                            continue

                        memory_id = self.index_to_id[idx]
                        cursor.execute("""
                            SELECT id, content, importance, memory_type, access_count
                            FROM memories WHERE id = ?
                        """, (memory_id,))
                        row = cursor.fetchone()

                        if row:
                            # Converter distância L2 em similaridade [0, 1]
                            similarity = float(1.0 / (1.0 + dist))
                            results.append({
                                "id": row[0],
                                "content": row[1],
                                "importance": row[2],
                                "memory_type": row[3],
                                "similarity": similarity,
                                "access_count": row[4]
                            })

                            # Update access count
                            cursor.execute(
                                "UPDATE memories SET access_count = access_count + 1 WHERE id = ?",
                                (row[0],)
                            )

                    self.conn.commit()
                    return results

                except Exception as e:
                    print(f"⚠️  FAISS search failed: {e}, falling back to keyword")
                    # Continua para fallback

            # MODO FALLBACK (KEYWORD MATCHING)
            cursor = self.conn.cursor()
            keywords = query.lower().split()

            if not keywords:
                # Query vazia: retornar memórias mais importantes
                cursor.execute("""
                    SELECT id, content, importance, memory_type, access_count
                    FROM memories
                    ORDER BY importance DESC, access_count DESC
                    LIMIT ?
                """, (limit,))
                rows = cursor.fetchall()
            else:
                # Executa uma consulta estática por palavra e une os resultados
                # em memória. Conteúdo e limite continuam vinculados por
                # parâmetros, sem montar SQL com entrada variável.
                rows_by_id = {}
                for keyword in keywords:
                    cursor.execute(self._KEYWORD_SEARCH_SQL, (f"%{_escape_like_literal(keyword)}%", limit))
                    for row in cursor.fetchall():
                        rows_by_id[row[0]] = row
                rows = sorted(
                    rows_by_id.values(),
                    key=lambda row: (-row[2], -row[4]),
                )[:limit]

            results = []
            for row in rows:
                results.append({
                    "id": row[0],
                    "content": row[1],
                    "importance": row[2],
                    "memory_type": row[3],
                    "similarity": 0.5,  # Fixed similarity em fallback
                    "access_count": row[4]
                })

            # Update access count
            for r in results:
                cursor.execute(
                    "UPDATE memories SET access_count = access_count + 1 WHERE id = ?",
                    (r["id"],)
                )
            self.conn.commit()

            return results

    def get_memory_by_id(self, memory_id: int) -> Optional[MemoryEntry]:
        """Recuperar memória específica por ID"""
        # FIXED v3.68: Thread-safe with lock
        with self.db_lock:
            cursor = self.conn.cursor()
            cursor.execute("""
                SELECT id, content, timestamp, importance, access_count, memory_type
                FROM memories WHERE id = ?
            """, (memory_id,))
            row = cursor.fetchone()
            if row:
                return MemoryEntry(
                    id=row[0], content=row[1], timestamp=row[2],
                    importance=row[3], access_count=row[4], memory_type=row[5]
                )
            return None

    def get_statistics(self) -> Dict:
        """Estatísticas do sistema de memória"""
        # FIXED v3.68: Thread-safe with lock
        with self.db_lock:
            cursor = self.conn.cursor()
            cursor.execute("SELECT COUNT(*) FROM memories")
            total = cursor.fetchone()[0]

            cursor.execute("SELECT COUNT(*) FROM memories WHERE memory_type='long_term'")
            long_term = cursor.fetchone()[0]

            return {
                "total_memories": total,
                "long_term_memories": long_term,
                "short_term_memories": total - long_term,
                "semantic_mode": not self.fallback_mode,
                "faiss_index_size": self.index.ntotal if (self.index and not self.fallback_mode) else 0
            }


def _active_dependency(name: str):
    """Resolve legacy module globals so existing monkeypatches still apply."""
    legacy = sys.modules.get("core.constitutional_brain")
    if legacy is not None:
        return getattr(legacy, name)
    return globals()[name]


def _escape_like_literal(value: str) -> str:
    """Escape SQL LIKE wildcards so keyword search treats input literally."""
    return value.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")

# The legacy facade reexports these objects; reflection and new pickles use this module.
