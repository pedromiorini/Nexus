import pickle
import sqlite3
import tempfile
import unittest
from unittest import mock

import core.constitutional_brain as legacy
import core.hierarchical_memory as extracted


class HierarchicalMemoryExtractionContractTests(unittest.TestCase):
    def test_legacy_public_symbols_are_identical_to_extracted_exports(self):
        for name in ("MemoryEntry", "RealHierarchicalMemory", "_escape_like_literal"):
            with self.subTest(name=name):
                self.assertIs(getattr(legacy, name), getattr(extracted, name))

    def test_extracted_metadata_and_new_pickle_round_trip_are_resolvable(self):
        import inspect

        entry = extracted.MemoryEntry(
            id=7,
            content="remembered",
            timestamp=12.5,
            importance=0.8,
            access_count=2,
            memory_type="long_term",
        )
        self.assertEqual(extracted.MemoryEntry.__module__, extracted.__name__)
        self.assertIs(inspect.getmodule(extracted.MemoryEntry), extracted)
        self.assertEqual(extracted.RealHierarchicalMemory.__module__, extracted.__name__)
        self.assertIs(inspect.getmodule(extracted.RealHierarchicalMemory), extracted)
        self.assertEqual(
            extracted.RealHierarchicalMemory.retrieve.__module__, extracted.__name__
        )
        self.assertIs(
            inspect.getmodule(extracted.RealHierarchicalMemory.retrieve), extracted
        )
        restored = pickle.loads(pickle.dumps(entry))
        self.assertIs(type(restored), legacy.MemoryEntry)
        self.assertEqual(restored, entry)

        original_module = extracted.MemoryEntry.__module__
        extracted.MemoryEntry.__module__ = legacy.__name__
        try:
            old_path_pickle = pickle.dumps(entry, protocol=4)
        finally:
            extracted.MemoryEntry.__module__ = original_module
        restored_old = pickle.loads(old_path_pickle)
        self.assertIs(type(restored_old), legacy.MemoryEntry)
        self.assertEqual(restored_old, entry)

    def test_direct_import_metadata_resolves_without_loading_legacy_facade(self):
        import os
        import subprocess
        import sys
        from pathlib import Path

        root = Path(__file__).resolve().parent
        script = (
            "import inspect, sys\n"
            "import core.hierarchical_memory as extracted\n"
            "assert 'core.constitutional_brain' not in sys.modules\n"
            "for obj in (extracted.MemoryEntry, extracted.RealHierarchicalMemory, "
            "extracted.RealHierarchicalMemory.retrieve):\n"
            "    assert obj.__module__ == extracted.__name__\n"
            "    assert inspect.getmodule(obj) is extracted\n"
        )
        result = subprocess.run(
            [sys.executable, "-c", script],
            cwd=root,
            env=dict(os.environ, PYTHONPATH=str(root)),
            capture_output=True,
            text=True,
            check=False,
            timeout=60,
        )
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_optional_dependency_globals_remain_available_on_legacy_module(self):
        for name in ("HAS_SEMANTIC_MEMORY", "SentenceTransformer", "faiss", "np"):
            with self.subTest(name=name):
                self.assertIs(getattr(legacy, name), getattr(extracted, name))

    def test_legacy_optional_dependency_globals_still_control_fallback(self):
        with mock.patch.object(legacy, "HAS_SEMANTIC_MEMORY", False):
            memory = legacy.RealHierarchicalMemory(":memory:")
        self.addCleanup(memory.close)
        self.assertTrue(memory.fallback_mode)
        memory.store("literal keyword")
        self.assertEqual(
            [item["content"] for item in memory.retrieve("keyword")],
            ["literal keyword"],
        )

    def test_legacy_transformer_global_still_controls_semantic_initialization_failure(self):
        transformer = mock.Mock(side_effect=RuntimeError("model load failed"))
        with mock.patch.object(legacy, "HAS_SEMANTIC_MEMORY", True), mock.patch.object(
            legacy, "SentenceTransformer", transformer
        ):
            memory = legacy.RealHierarchicalMemory(":memory:")
        self.addCleanup(memory.close)
        self.assertTrue(memory.fallback_mode)
        self.assertIsNone(memory.encoder)
        transformer.assert_called_once()

    def test_legacy_semantic_globals_still_initialize_backend(self):
        encoder = mock.Mock()
        transformer = mock.Mock(return_value=encoder)
        index = mock.Mock()
        index.ntotal = 0
        faiss = mock.Mock()
        faiss.IndexFlatL2.return_value = index
        with mock.patch.object(legacy, "HAS_SEMANTIC_MEMORY", True), mock.patch.object(
            legacy, "SentenceTransformer", transformer
        ), mock.patch.object(legacy, "faiss", faiss):
            memory = legacy.RealHierarchicalMemory(":memory:")
        self.addCleanup(memory.close)
        self.assertFalse(memory.fallback_mode)
        self.assertIs(memory.encoder, encoder)
        self.assertIs(memory.index, index)

    def test_legacy_numpy_global_controls_loading_existing_embeddings(self):
        with tempfile.TemporaryDirectory() as directory:
            db_path = f"{directory}/memory.sqlite3"
            with sqlite3.connect(db_path) as connection:
                connection.executescript(
                    """
                    CREATE TABLE memories (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        content TEXT NOT NULL,
                        timestamp REAL NOT NULL,
                        importance REAL DEFAULT 0.5,
                        access_count INTEGER DEFAULT 0,
                        memory_type TEXT DEFAULT 'short_term',
                        created_at REAL NOT NULL
                    );
                    CREATE TABLE embeddings (
                        memory_id INTEGER PRIMARY KEY,
                        embedding BLOB NOT NULL,
                        FOREIGN KEY (memory_id) REFERENCES memories(id)
                    );
                    INSERT INTO memories VALUES (1, 'historic', 1.0, 0.5, 0, 'short_term', 1.0);
                    INSERT INTO embeddings VALUES (1, X'6F6C642D766563746F72');
                    """
                )

            numpy = mock.Mock()
            numpy.float32 = mock.sentinel.float32
            vector = mock.sentinel.vector
            embedding_batch = mock.Mock()
            embedding_batch.astype.return_value = mock.sentinel.embedding_batch
            numpy.frombuffer.return_value = vector
            numpy.array.return_value = embedding_batch

            encoder = mock.Mock()
            transformer = mock.Mock(return_value=encoder)
            index = mock.Mock()
            faiss = mock.Mock()
            faiss.IndexFlatL2.return_value = index

            with mock.patch.object(legacy, "HAS_SEMANTIC_MEMORY", True), mock.patch.object(
                legacy, "SentenceTransformer", transformer
            ), mock.patch.object(legacy, "faiss", faiss), mock.patch.object(legacy, "np", numpy):
                with legacy.RealHierarchicalMemory(db_path) as memory:
                    self.assertFalse(memory.fallback_mode)

            numpy.frombuffer.assert_called_once_with(b"old-vector", dtype=mock.sentinel.float32)
            numpy.array.assert_called_once_with([vector])
            embedding_batch.astype.assert_called_once_with("float32")
            index.add.assert_called_once_with(mock.sentinel.embedding_batch)

    def test_zero_limit_skips_sqlite_and_semantic_backends(self):
        for semantic_mode in (False, True):
            with self.subTest(semantic_mode=semantic_mode):
                memory = legacy.RealHierarchicalMemory(":memory:")
                self.addCleanup(memory.close)
                memory.conn = mock.Mock()
                memory.encoder = mock.Mock()
                memory.index = mock.Mock()
                memory.fallback_mode = not semantic_mode

                for query in ("", "alpha"):
                    with self.subTest(query=query):
                        self.assertEqual(memory.retrieve(query, limit=0), [])

                memory.conn.cursor.assert_not_called()
                memory.conn.commit.assert_not_called()
                memory.encoder.encode.assert_not_called()
                memory.index.search.assert_not_called()


if __name__ == "__main__":
    unittest.main()
