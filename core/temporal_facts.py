"""Livro-razão de fatos temporais (bi-temporal enxuto). Somente biblioteca padrão.

Modelo: cada fato tem tempo de validade [valid_from, valid_to) e tempo de registro
(recorded_at). Nada é apagado: invalidar é anexar um evento ``close`` a um log
encadeado por SHA-256 (adulteração detectável). O estado atual é uma projeção do
log; ``known_at`` reconstrói o que o sistema acreditava em um instante passado.
Predicados funcionais (um valor por vez, ex.: "mora_em") substituem o valor
anterior; os demais são multivalorados e apenas acumulam.

Limites: a substituição é determinística ("o mais recente vence"), sem arbitragem
por confiança; a cadeia de hash detecta edição e remoção no meio, mas truncamento
final só é detectado com ``expected_head`` guardado fora do arquivo; as consultas
com ``known_at`` reconstroem a projeção (O(eventos)). Metadados aceitam até 128
contêineres JSON aninhados; profundidade maior é rejeitada antes de mutar o ledger
para preservar exportação e restauração de snapshots.
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
import sqlite3
import threading
import time
from contextlib import contextmanager
from dataclasses import dataclass, field, replace
from typing import Any, Callable, Dict, Iterable, List, Optional, Tuple, Union

SCHEMA = "nexus.temporal_facts.v1"
GENESIS = "0" * 64
_SQLITE_SCHEMA = "nexus.temporal_facts.sqlite.v1"
_MAX_METADATA_DEPTH = 128
_FACT_KEYS = frozenset({"fact_id", "subject", "predicate", "object", "valid_from", "valid_to",
                        "recorded_at", "confidence", "source", "superseded_by", "metadata"})


_EVENT_KEYS = {
    "assert": frozenset({"seq", "prev", "hash", "kind", "recorded_at", "fact"}),
    "close": frozenset({"seq", "prev", "hash", "kind", "recorded_at", "fact_id", "valid_to",
                        "superseded_by"}),
    "corroborate": frozenset({"seq", "prev", "hash", "kind", "recorded_at", "fact_id", "source"}),
}


@dataclass(frozen=True)
class TemporalFact:
    fact_id: str
    subject: str
    predicate: str
    object: str
    valid_from: float
    valid_to: Optional[float]  # None = sem fim conhecido; intervalo semiaberto
    recorded_at: float
    confidence: float
    source: str
    superseded_by: Optional[str] = None
    closed_at: Optional[float] = None  # recorded_at do evento que fixou valid_to
    corroborated_by: Tuple[str, ...] = ()
    metadata: Dict[str, Any] = field(default_factory=dict)


def _contains_container_subclass(value: Any) -> bool:
    value_type = type(value)
    if issubclass(value_type, dict):
        if value_type is not dict:
            return True
        return any(_contains_container_subclass(child) for child in dict.copy(value).values())
    if issubclass(value_type, list):
        if value_type is not list:
            return True
        return any(_contains_container_subclass(child) for child in list.copy(value))
    if issubclass(value_type, tuple):
        if value_type is not tuple:
            return True
        return any(_contains_container_subclass(child) for child in tuple.__iter__(value))
    return False


def _to_builtin_json_containers(value: Any) -> Any:
    """Copy JSON containers without dispatching to subclass iteration methods."""
    value_type = type(value)
    if issubclass(value_type, dict):
        return {key: _to_builtin_json_containers(child)
                for key, child in dict.copy(value).items()}
    if issubclass(value_type, list):
        return [_to_builtin_json_containers(child) for child in list.copy(value)]
    if issubclass(value_type, tuple):
        return tuple(_to_builtin_json_containers(child) for child in tuple.__iter__(value))
    return value


def _digest(event: Dict[str, Any]) -> str:
    event_values = dict.copy(event)
    fact = event_values.get("fact")
    if isinstance(fact, dict):
        fact_values = dict.copy(fact)
        metadata = fact_values.get("metadata")
        if _contains_container_subclass(metadata):
            fact_values["metadata"] = _to_builtin_json_containers(metadata)
        event_values["fact"] = fact_values
    body = json.dumps({k: v for k, v in event_values.items() if k != "hash"},
                      sort_keys=True, allow_nan=False, separators=(",", ":"))
    return hashlib.sha256(body.encode("utf-8")).hexdigest()


def _reject_constant(name: str) -> Any:
    raise ValueError(f"constante JSON não permitida: {name}")


def _number(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} deve ser um número finito")
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"{name} deve ser um número finito")
    return number


def _text(value: Any, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} deve ser uma string não vazia")
    return value


def _json_value(value: Any, depth: int = 0) -> Any:
    """Return detached JSON data, rejecting lossy, non-finite, or too-deep payloads."""
    if value is None or type(value) in (str, bool, int):
        return value
    if type(value) is float:
        if not math.isfinite(value):
            raise ValueError("metadata deve conter somente números finitos")
        return value
    if type(value) not in (list, dict):
        raise ValueError("metadata deve conter somente valores JSON")
    if depth >= _MAX_METADATA_DEPTH:
        raise ValueError(
            f"metadata excede a profundidade suportada (máximo {_MAX_METADATA_DEPTH})"
        )
    if type(value) is list:
        return [_json_value(item, depth + 1) for item in value]
    if not all(type(key) is str for key in value):
        raise ValueError("chaves de metadata devem ser strings")
    return {key: _json_value(item, depth + 1) for key, item in value.items()}


def _check_metadata_depth(value: Any, depth: int = 0) -> None:
    """Check depth using built-in shallow copies, not subclass iteration methods."""
    value_type = type(value)
    if issubclass(value_type, dict):
        children = dict.copy(value).values()
    elif issubclass(value_type, list):
        children = list.copy(value)
    elif issubclass(value_type, tuple):
        children = tuple.__iter__(value)
    else:
        return
    if depth >= _MAX_METADATA_DEPTH:
        raise ValueError(
            f"metadata excede a profundidade suportada (máximo {_MAX_METADATA_DEPTH})"
        )
    for child in children:
        _check_metadata_depth(child, depth + 1)


class TemporalFactStore:
    def __init__(self, *, functional_predicates: Iterable[str] = (),
                 clock: Callable[[], float] = time.time,
                 db_path: Optional[str] = None) -> None:
        self._functional = frozenset(functional_predicates)
        self._clock = clock
        self._lock = threading.RLock()
        self._facts: Dict[str, TemporalFact] = {}
        self._index: Dict[Tuple[str, str], List[str]] = {}
        self._events: List[Dict[str, Any]] = []
        self._head = GENESIS
        self._seq = 0
        self._last_recorded = -math.inf
        self._db_path = db_path
        self._conn: Optional[sqlite3.Connection] = None
        self._db_lock = threading.RLock()
        if db_path is not None:
            self._conn = sqlite3.connect(db_path, check_same_thread=False)
            try:
                self._conn.execute("PRAGMA busy_timeout = 5000")
                self._create_sqlite_schema()
                with self._db_lock:
                    self._conn.execute("BEGIN IMMEDIATE")
                    try:
                        functional_json = json.dumps(
                            sorted(self._functional), sort_keys=True, allow_nan=False,
                            separators=(",", ":"))
                        self._conn.execute(
                            "INSERT OR IGNORE INTO temporal_fact_state "
                            "(singleton, store_schema, functional_predicates, expected_head) "
                            "VALUES (1, ?, ?, ?)",
                            (_SQLITE_SCHEMA, functional_json, GENESIS),
                        )
                        self._reload_sqlite_state()
                        self._conn.commit()
                    except BaseException:
                        self._conn.rollback()
                        raise
            except BaseException:
                self._conn.close()
                self._conn = None
                raise

    def _create_sqlite_schema(self) -> None:
        if self._conn is None:
            raise sqlite3.ProgrammingError("conexão SQLite temporal fechada")
        self._conn.executescript("""
            CREATE TABLE IF NOT EXISTS temporal_fact_events (
                seq INTEGER PRIMARY KEY,
                kind TEXT NOT NULL,
                previous_hash TEXT NOT NULL,
                content_hash TEXT NOT NULL,
                event_json TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS temporal_fact_state (
                singleton INTEGER PRIMARY KEY CHECK (singleton = 1),
                store_schema TEXT NOT NULL,
                functional_predicates TEXT NOT NULL,
                expected_head TEXT NOT NULL
            );
            CREATE TRIGGER IF NOT EXISTS temporal_fact_events_no_update
            BEFORE UPDATE ON temporal_fact_events
            BEGIN
                SELECT RAISE(ABORT, 'temporal_fact_events is append-only');
            END;
            CREATE TRIGGER IF NOT EXISTS temporal_fact_events_no_delete
            BEFORE DELETE ON temporal_fact_events
            BEGIN
                SELECT RAISE(ABORT, 'temporal_fact_events is append-only');
            END;
        """)

    def _reload_sqlite_state(self) -> None:
        if self._conn is None:
            raise sqlite3.ProgrammingError("conexão SQLite temporal fechada")
        state = self._conn.execute(
            "SELECT store_schema, functional_predicates, expected_head "
            "FROM temporal_fact_state WHERE singleton = 1"
        ).fetchone()
        if state is None:
            raise ValueError("estado SQLite temporal ausente")
        store_schema, functional_json, expected_head = state
        if store_schema != _SQLITE_SCHEMA:
            raise ValueError("schema SQLite temporal incompatível")
        try:
            stored_functional = json.loads(functional_json, parse_constant=_reject_constant)
        except (TypeError, ValueError, RecursionError) as exc:
            raise ValueError("functional_predicates SQLite inválido") from exc
        if stored_functional != sorted(self._functional):
            raise ValueError("functional_predicates divergem do banco SQLite temporal")

        rows = self._conn.execute(
            "SELECT seq, kind, previous_hash, content_hash, event_json "
            "FROM temporal_fact_events ORDER BY seq ASC"
        ).fetchall()
        events: List[Dict[str, Any]] = []
        for expected_seq, row in enumerate(rows, 1):
            seq, kind, previous_hash, content_hash, event_json = row
            try:
                event = json.loads(event_json, parse_constant=_reject_constant)
            except (TypeError, ValueError, RecursionError) as exc:
                raise ValueError(f"evento SQLite temporal {expected_seq} inválido") from exc
            if (not isinstance(event, dict) or seq != expected_seq
                    or event.get("seq") != seq or event.get("kind") != kind
                    or event.get("prev") != previous_hash
                    or event.get("hash") != content_hash):
                raise ValueError(f"linha SQLite temporal {expected_seq} inconsistente")
            events.append(event)

        snapshot = {"schema": SCHEMA, "functional_predicates": stored_functional,
                    "head": expected_head, "events": events}
        try:
            restored = type(self).from_snapshot(
                snapshot, clock=self._clock, expected_head=expected_head)
        except (TypeError, ValueError, RecursionError) as exc:
            raise ValueError(f"cadeia SQLite temporal inválida: {exc}") from exc
        self._facts = restored._facts
        self._index = restored._index
        self._events = restored._events
        self._head = restored._head
        self._seq = restored._seq
        self._last_recorded = restored._last_recorded

    @staticmethod
    def _covers(fact: TemporalFact, t: float) -> bool:
        return fact.valid_from <= t and (fact.valid_to is None or t < fact.valid_to)

    def _now(self) -> float:
        now = max(_number(self._clock(), "clock"), self._last_recorded)
        self._last_recorded = now
        return now

    @contextmanager
    def _transaction(self):
        """Operação composta tudo-ou-nada: qualquer exceção desfaz eventos já anexados.

        Chamar somente com ``self._lock`` adquirido. Cópias rasas da projeção custam
        O(fatos + índice) por escrita; fatos são substituídos, nunca editados aqui.
        A reversão não chama replay/deepcopy, que podem ter causado a falha original.
        """
        checkpoint = self._state_checkpoint()
        try:
            yield
        except BaseException:
            self._restore_checkpoint(checkpoint)
            raise

    def _state_checkpoint(self):
        return (len(self._events), self._head, self._seq, self._last_recorded,
                self._facts.copy(), {key: list(ids) for key, ids in self._index.items()})

    def _restore_checkpoint(self, checkpoint) -> None:
        count, head, seq, last_recorded, facts, index = checkpoint
        del self._events[count:]
        self._head, self._seq, self._last_recorded = head, seq, last_recorded
        self._facts, self._index = facts, index

    @contextmanager
    def _write_transaction(self):
        if self._db_path is None:
            with self._transaction():
                yield
            return
        if self._conn is None:
            raise sqlite3.ProgrammingError("conexão SQLite temporal fechada")
        with self._db_lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                self._reload_sqlite_state()
                checkpoint = self._state_checkpoint()
                try:
                    yield
                    self._conn.execute(
                        "UPDATE temporal_fact_state SET expected_head = ? WHERE singleton = 1",
                        (self._head,),
                    )
                    self._conn.commit()
                except BaseException:
                    self._conn.rollback()
                    self._restore_checkpoint(checkpoint)
                    raise
            except BaseException:
                if self._conn.in_transaction:
                    self._conn.rollback()
                raise

    # ── log → projeção ───────────────────────────────────────────────────
    def _apply(self, event: Dict[str, Any]) -> None:
        kind = event["kind"]
        if kind == "assert":
            fact = TemporalFact(**copy.deepcopy(event["fact"]))
            self._facts[fact.fact_id] = fact
            self._index.setdefault((fact.subject, fact.predicate), []).append(fact.fact_id)
        elif kind == "close":
            old = self._facts[event["fact_id"]]
            self._facts[old.fact_id] = replace(old, valid_to=event["valid_to"],
                                               superseded_by=event["superseded_by"],
                                               closed_at=event["recorded_at"])
        elif kind == "corroborate":
            old = self._facts[event["fact_id"]]
            self._facts[old.fact_id] = replace(
                old, corroborated_by=old.corroborated_by + (event["source"],))
        else:  # pragma: no cover - log só é escrito/validado por este módulo
            raise ValueError("evento desconhecido")

    def _emit(self, event: Dict[str, Any]) -> None:
        event["seq"] = len(self._events) + 1
        event["prev"] = self._head
        event["hash"] = _digest(event)
        stored = copy.deepcopy(event)  # pode falhar: antes de qualquer mutação do log
        if self._conn is not None:
            event_json = json.dumps(stored, sort_keys=True, allow_nan=False,
                                    separators=(",", ":"))
            self._conn.execute(
                "INSERT INTO temporal_fact_events "
                "(seq, kind, previous_hash, content_hash, event_json) "
                "VALUES (?, ?, ?, ?, ?)",
                (stored["seq"], stored["kind"], stored["prev"], stored["hash"], event_json),
            )
        self._events.append(stored)
        self._head = event["hash"]
        self._apply(event)

    def _project(self, known_at: float) -> Dict[str, TemporalFact]:
        tmp = TemporalFactStore(functional_predicates=self._functional, clock=self._clock)
        for event in self._events:
            if event["recorded_at"] <= known_at:
                tmp._apply(event)
        return tmp._facts

    def _versions(self, subject: str, predicate: str) -> List[TemporalFact]:
        return [self._facts[i] for i in self._index.get((subject, predicate), ())]

    # ── escrita ──────────────────────────────────────────────────────────
    def assert_fact(self, subject: str, predicate: str, obj: str, *,
                    valid_from: Optional[float] = None, confidence: float = 0.9,
                    source: str = "observation",
                    metadata: Optional[Dict[str, Any]] = None) -> TemporalFact:
        _text(subject, "subject"), _text(predicate, "predicate"), _text(obj, "object")
        _text(source, "source")
        conf = _number(confidence, "confidence")
        if not 0.0 <= conf <= 1.0:
            raise ValueError("confidence deve estar em [0, 1]")
        if metadata is not None and not isinstance(metadata, dict):
            raise ValueError("metadata deve ser dict")
        try:
            metadata_value = _json_value(metadata) if metadata is not None else {}
        except RecursionError as exc:
            raise ValueError("metadata excede a profundidade suportada") from exc
        requested_valid_from = None if valid_from is None else _number(valid_from, "valid_from")
        with self._lock, self._write_transaction():
            now = self._now()
            vf = now if requested_valid_from is None else requested_valid_from
            same = self._versions(subject, predicate)
            for fact in same:  # reafirmação: idempotente; fonte nova vira corroboração
                if fact.object == obj and self._covers(fact, vf):
                    if source not in (fact.source,) + fact.corroborated_by:
                        self._emit({"kind": "corroborate", "fact_id": fact.fact_id,
                                    "source": source, "recorded_at": now})
                    return copy.deepcopy(self._facts[fact.fact_id])
            new_to: Optional[float] = None
            prev: Optional[TemporalFact] = None
            if predicate in self._functional:
                later: Optional[TemporalFact] = None
                for fact in same:
                    if self._covers(fact, vf):
                        prev = fact
                    elif fact.valid_from > vf and (later is None or fact.valid_from < later.valid_from):
                        later = fact
                new_to = prev.valid_to if prev else (later.valid_from if later else None)
            self._seq += 1
            fact_id = f"tf-{self._seq:06d}"
            if prev is not None:
                self._emit({"kind": "close", "fact_id": prev.fact_id, "valid_to": vf,
                            "superseded_by": fact_id, "recorded_at": now})
            self._emit({"kind": "assert", "recorded_at": now, "fact": {
                "fact_id": fact_id, "subject": subject, "predicate": predicate,
                "object": obj, "valid_from": vf, "valid_to": new_to, "recorded_at": now,
                "confidence": conf, "source": source, "superseded_by": None,
                "metadata": metadata_value}})
            return copy.deepcopy(self._facts[fact_id])

    def retract(self, subject: str, predicate: str, obj: Optional[str] = None, *,
                valid_to: Optional[float] = None) -> List[TemporalFact]:
        """Encerra fatos válidos em ``valid_to`` (padrão: agora) sem substituí-los."""
        _text(subject, "subject"), _text(predicate, "predicate")
        if obj is not None:
            _text(obj, "object")
        requested_valid_to = None if valid_to is None else _number(valid_to, "valid_to")
        with self._lock, self._write_transaction():
            now = self._now()
            vt = now if requested_valid_to is None else requested_valid_to
            closed: List[TemporalFact] = []
            for fact in self._versions(subject, predicate):
                if (obj is None or fact.object == obj) and self._covers(fact, vt):
                    self._emit({"kind": "close", "fact_id": fact.fact_id, "valid_to": vt,
                                "superseded_by": None, "recorded_at": now})
                    closed.append(self._facts[fact.fact_id])
            return copy.deepcopy(closed)

    # ── leitura ──────────────────────────────────────────────────────────
    def facts_as_of(self, valid_at: float, *, known_at: Optional[float] = None,
                    subject: Optional[str] = None,
                    predicate: Optional[str] = None) -> List[TemporalFact]:
        t = _number(valid_at, "valid_at")
        with self._lock:
            source = self._facts if known_at is None else self._project(_number(known_at, "known_at"))
            hits = [f for f in source.values() if self._covers(f, t)
                    and (subject is None or f.subject == subject)
                    and (predicate is None or f.predicate == predicate)]
            return copy.deepcopy(sorted(hits, key=lambda f: (f.valid_from, f.fact_id)))

    def get_current_facts(self, subject: Optional[str] = None,
                          predicate: Optional[str] = None) -> List[TemporalFact]:
        with self._lock:
            return self.facts_as_of(self._now(), subject=subject, predicate=predicate)

    def history(self, subject: str, predicate: str) -> List[TemporalFact]:
        with self._lock:
            hits = sorted(self._versions(subject, predicate), key=lambda f: (f.valid_from, f.fact_id))
            return copy.deepcopy(hits)

    @property
    def head_hash(self) -> str:
        with self._lock:
            return self._head

    def refresh(self) -> None:
        """Recarrega e valida eventos persistidos desde a última leitura."""
        if self._db_path is None:
            raise RuntimeError("refresh requer um TemporalFactStore persistente")
        with self._lock, self._db_lock:
            if self._conn is None:
                raise sqlite3.ProgrammingError("conexão SQLite temporal fechada")
            self._conn.execute("BEGIN")
            checkpoint = self._state_checkpoint()
            try:
                self._reload_sqlite_state()
                self._conn.commit()
            except BaseException:
                self._conn.rollback()
                self._restore_checkpoint(checkpoint)
                raise

    def close(self) -> None:
        """Fecha a conexão persistente; leituras da projeção carregada seguem disponíveis."""
        if self._db_path is None:
            return
        with self._lock, self._db_lock:
            if self._conn is not None:
                self._conn.close()
                self._conn = None

    def __enter__(self) -> "TemporalFactStore":
        return self

    def __exit__(self, exc_type, exc, traceback) -> None:
        self.close()

    def check_invariants(self) -> List[str]:
        """Violações de consistência: janelas invertidas ou sobrepostas em predicados funcionais."""
        with self._lock:
            problems: List[str] = []
            for (subject, predicate), ids in self._index.items():
                facts = [self._facts[i] for i in ids]
                for f in facts:
                    if f.valid_to is not None and f.valid_to < f.valid_from:
                        problems.append(f"{f.fact_id}: valid_to anterior a valid_from")
                if predicate not in self._functional:
                    continue
                live = sorted((f for f in facts if f.valid_to != f.valid_from),
                              key=lambda f: (f.valid_from, f.fact_id))
                for a, b in zip(live, live[1:]):
                    if a.valid_to is None or a.valid_to > b.valid_from:
                        problems.append(f"{a.fact_id}/{b.fact_id}: janelas sobrepostas em "
                                        f"({subject}, {predicate})")
            return problems

    # ── snapshot encadeado ───────────────────────────────────────────────
    def export_snapshot(self, as_json: bool = False) -> Union[Dict[str, Any], str]:
        if type(as_json) is not bool:
            raise TypeError("as_json deve ser bool")
        with self._lock:
            snap = {"schema": SCHEMA, "functional_predicates": sorted(self._functional),
                    "head": self._head, "events": copy.deepcopy(self._events)}
        return json.dumps(snap, sort_keys=True, allow_nan=False) if as_json else snap

    @classmethod
    def from_snapshot(cls, snapshot: Union[Dict[str, Any], str], *,
                      clock: Callable[[], float] = time.time,
                      expected_head: Optional[str] = None) -> "TemporalFactStore":
        """Valida todo o payload (schema, cadeia, tipos, referências, invariantes) antes de devolver."""
        if isinstance(snapshot, str):
            try:
                snapshot = json.loads(snapshot, parse_constant=_reject_constant)
            except (ValueError, RecursionError) as exc:
                raise ValueError("snapshot JSON inválido") from exc
        if not isinstance(snapshot, dict):
            raise ValueError("schema incompatível")
        snapshot = dict.copy(snapshot)
        if snapshot.get("schema") != SCHEMA:
            raise ValueError("schema incompatível")
        funcs, events = snapshot.get("functional_predicates"), snapshot.get("events")
        if isinstance(funcs, list) and type(funcs) is not list:
            funcs = list.copy(funcs)
        if isinstance(events, list) and type(events) is not list:
            events = list.copy(events)
        if not isinstance(funcs, list) or not all(isinstance(x, str) for x in funcs):
            raise ValueError("functional_predicates inválido")
        if not isinstance(events, list):
            raise ValueError("events inválido")
        store = cls(functional_predicates=funcs, clock=clock)
        for n, raw in enumerate(events, 1):
            if not isinstance(raw, dict):
                raise ValueError(f"evento {n} inválido")
            raw_values = dict.copy(raw)
            fact = raw_values.get("fact")
            if isinstance(fact, dict):
                fact_values = dict.copy(fact)
                if "metadata" in fact_values:
                    metadata = fact_values["metadata"]
                    _check_metadata_depth(metadata)
                    if _contains_container_subclass(metadata):
                        fact_values["metadata"] = _to_builtin_json_containers(metadata)
                raw_values["fact"] = fact_values
            raw = raw_values
            try:
                chain_ok = raw.get("seq") == n and raw.get("prev") == store._head \
                    and raw.get("hash") == _digest(raw)
            except (TypeError, ValueError, RecursionError) as exc:
                raise ValueError(f"evento {n} não serializável") from exc
            if not chain_ok:
                raise ValueError(f"cadeia de hash inválida no evento {n}")
            recorded = _number(raw.get("recorded_at"), "recorded_at")
            if recorded < store._last_recorded:
                raise ValueError(f"recorded_at regride no evento {n}")
            if recorded > store._last_recorded:
                historical_problems = store.check_invariants()
                if historical_problems:
                    raise ValueError(
                        "invariantes violadas em corte histórico: "
                        + "; ".join(historical_problems[:3])
                    )
            kind = raw.get("kind")
            if type(kind) is not str or kind not in _EVENT_KEYS:
                raise ValueError(f"tipo de evento desconhecido no evento {n}")
            if set(raw) != _EVENT_KEYS[kind]:
                raise ValueError(f"campos do evento {n} inválidos para o tipo {kind!r}")
            if kind == "assert":
                fact = raw.get("fact")
                if not isinstance(fact, dict) or set(fact) != _FACT_KEYS:
                    raise ValueError(f"fato inválido no evento {n}")
                for name in ("subject", "predicate", "object", "source"):
                    _text(fact[name], name)
                vf = _number(fact["valid_from"], "valid_from")
                if fact["valid_to"] is not None and _number(fact["valid_to"], "valid_to") < vf:
                    raise ValueError(f"janela invertida no evento {n}")
                if not 0.0 <= _number(fact["confidence"], "confidence") <= 1.0:
                    raise ValueError(f"confidence fora de [0, 1] no evento {n}")
                if _number(fact["recorded_at"], "recorded_at") != recorded:
                    raise ValueError(f"recorded_at divergente no evento {n}")
                if not isinstance(fact["metadata"], dict):
                    raise ValueError(f"metadata inválido no evento {n}")
                _check_metadata_depth(fact["metadata"])
                expected_id = f"tf-{store._seq + 1:06d}"
                if fact["fact_id"] != expected_id or fact["superseded_by"] is not None:
                    raise ValueError(f"fact_id ou superseded_by inválido no evento {n}")
                store._seq += 1
            elif kind in ("close", "corroborate"):
                if raw.get("fact_id") not in store._facts:
                    raise ValueError(f"referência inexistente no evento {n}")
                if kind == "close":
                    _number(raw.get("valid_to"), "valid_to")
                    target = raw.get("superseded_by")
                    if target is not None and not isinstance(target, str):
                        raise ValueError(f"superseded_by inválido no evento {n}")
                else:
                    source = raw.get("source")
                    _text(source, "source")
                    fact = store._facts[raw["fact_id"]]
                    if source == fact.source or source in fact.corroborated_by:
                        raise ValueError(f"corroboração duplicada no evento {n}")
            else:
                raise ValueError(f"tipo de evento desconhecido no evento {n}")
            try:
                stored = copy.deepcopy(raw)
                store._apply(stored)
            except RecursionError as exc:
                raise ValueError(f"evento {n} excede a capacidade de cópia/replay") from exc
            store._events.append(stored)
            store._head = raw["hash"]
            store._last_recorded = recorded
        for event in store._events:
            target_id = event.get("superseded_by") if event["kind"] == "close" else None
            if target_id is None:
                continue
            prior = store._facts[event["fact_id"]]
            successor = store._facts.get(target_id)
            if (successor is None or prior.predicate not in store._functional
                    or prior.subject != successor.subject
                    or prior.predicate != successor.predicate
                    or successor.valid_from != event["valid_to"]
                    or successor.recorded_at != event["recorded_at"]):
                raise ValueError("superseded_by não referencia o sucessor correspondente")
        if expected_head is not None and store._head != expected_head:
            raise ValueError("head divergente: possível truncamento")
        if snapshot.get("head") != store._head:
            raise ValueError("head do snapshot inconsistente com a cadeia")
        problems = store.check_invariants()
        if problems:
            raise ValueError("invariantes violadas: " + "; ".join(problems[:3]))
        return store
