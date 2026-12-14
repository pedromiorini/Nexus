"""POST29: log constitucional append-only com encadeamento verificável."""
import hashlib
import json
import sqlite3
import threading
import time
import weakref
from dataclasses import dataclass
from typing import Any, Dict

# NEXUS_EXTRACTED_CORE_MODULE
# MÓDULO 3: IMMUTABLE LOG (POST29)
# ═══════════════════════════════════════════════════════════════════════════

@dataclass
class LogEntry:
    sequence: int
    event_type: str
    event_data: Dict
    timestamp: float
    content_hash: str
    previous_hash: str

class RealImmutableLog:
    """POST29: log constitucional append-only com encadeamento verificável.

    Os triggers bloqueiam UPDATE/DELETE por conexões comuns; ``verify_chain``
    detecta adulteração e remoção de entradas. Truncamento do fim ou reescrita
    de toda a cadeia por quem controla o arquivo exigem ancorar ``head`` fora
    deste banco; o hash-chain, sozinho, não é uma assinatura de não repúdio.
    """

    GENESIS_HASH = "0" * 64

    def __init__(self, db_path: str = ":memory:"):
        self.db_path = db_path
        self.conn = sqlite3.connect(db_path, check_same_thread=False)
        self.db_lock = threading.RLock()
        self._finalizer = weakref.finalize(self, sqlite3.Connection.close, self.conn)
        self.conn.execute("PRAGMA busy_timeout = 5000")
        self._create_tables()
        report = self.verify_chain()
        if not report["ok"]:
            self.close()
            raise ValueError(
                f"cadeia do log inválida na sequência {report['first_invalid_sequence']}: {report['reason']}"
            )
        self.current_hash = report["head"]

    def _create_tables(self):
        with self.db_lock:
            self.conn.executescript("""
                CREATE TABLE IF NOT EXISTS log_entries (
                    sequence INTEGER PRIMARY KEY AUTOINCREMENT,
                    event_type TEXT NOT NULL,
                    event_data TEXT NOT NULL,
                    timestamp REAL NOT NULL,
                    content_hash TEXT NOT NULL,
                    previous_hash TEXT NOT NULL
                );
                CREATE TRIGGER IF NOT EXISTS log_entries_no_update
                BEFORE UPDATE ON log_entries
                BEGIN
                    SELECT RAISE(ABORT, 'log_entries is append-only');
                END;
                CREATE TRIGGER IF NOT EXISTS log_entries_no_delete
                BEFORE DELETE ON log_entries
                BEGIN
                    SELECT RAISE(ABORT, 'log_entries is append-only');
                END;
            """)
            self.conn.commit()

    def _load_head(self) -> str:
        row = self.conn.execute(
            "SELECT content_hash FROM log_entries ORDER BY sequence DESC LIMIT 1"
        ).fetchone()
        return row[0] if row else self.GENESIS_HASH

    def close(self) -> None:
        """Fecha a conexão SQLite (idempotente); evita ResourceWarning no Python >= 3.13."""
        with self.db_lock:
            self._finalizer()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, traceback):
        self.close()

    def log_event(self, event_type: str, event_data: Dict) -> str:
        """Registra evento em uma transação serializada e retorna seu SHA-256."""
        data_str = json.dumps(event_data, sort_keys=True, allow_nan=False)
        with self.db_lock:
            try:
                # BEGIN IMMEDIATE serializa escritores de outras conexões; o
                # hash anterior sempre vem do banco, não de cache local.
                self.conn.execute("BEGIN IMMEDIATE")
                previous_hash = self._load_head()
                ts = time.time()
                content = f"{event_type}|{data_str}|{ts}|{previous_hash}"
                content_hash = hashlib.sha256(content.encode()).hexdigest()
                self.conn.execute("""
                    INSERT INTO log_entries
                        (event_type, event_data, timestamp, content_hash, previous_hash)
                    VALUES (?, ?, ?, ?, ?)
                """, (event_type, data_str, ts, content_hash, previous_hash))
                self.conn.commit()
            except Exception:
                self.conn.rollback()
                raise
            self.current_hash = content_hash
            return content_hash

    def verify_chain(self) -> Dict[str, Any]:
        """Recalcula toda a cadeia e devolve o diagnóstico (não lança em caso de adulteração)."""
        with self.db_lock:
            rows = self.conn.execute(
                "SELECT sequence, event_type, event_data, timestamp, content_hash, previous_hash "
                "FROM log_entries ORDER BY sequence ASC"
            ).fetchall()
        expected_previous = self.GENESIS_HASH
        for sequence, event_type, event_data, timestamp, content_hash, previous_hash in rows:
            if previous_hash != expected_previous:
                return {"ok": False, "entries": len(rows), "head": expected_previous,
                        "first_invalid_sequence": sequence,
                        "reason": "previous_hash não confere com a entrada anterior (remoção ou reordenação)"}
            recomputed = hashlib.sha256(
                f"{event_type}|{event_data}|{timestamp}|{previous_hash}".encode()
            ).hexdigest()
            if recomputed != content_hash:
                return {"ok": False, "entries": len(rows), "head": expected_previous,
                        "first_invalid_sequence": sequence,
                        "reason": "content_hash não confere com o conteúdo (adulteração)"}
            expected_previous = content_hash
        return {"ok": True, "entries": len(rows), "head": expected_previous,
                "first_invalid_sequence": None, "reason": "ok"}
