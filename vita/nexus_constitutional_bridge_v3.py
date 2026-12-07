import json
import math
import os
import sqlite3
import threading
import time
import weakref
import numpy as np
from typing import Dict, List, Optional, Any

class NexusConstitutionalBridge:
    RECOVERY_SCHEMA = "nexus.recovery.diagnostics.v1"
    SUPPORTED_RECOVERY_SCHEMA_VERSIONS = (1,)
    """
    Nexus Constitutional Bridge v3.0 (Fase 50 - Plenitude Eterna)
    
    Adapta a saída da NexusFederation (Vita v6.9) para o CompleteNexusBrain (Constitutional v3.94).
    Incorpora métricas avançadas de Inteligência Coletiva (CIS), Sucesso Referencial (SCI) 
    e Meta-Cognição (MCS).
    """
    def __init__(self, audit_db_path: Optional[str] = None):
        self.query_count = 0
        self.integration_history: List[dict] = []
        self.reprocessing_telemetry: List[dict] = []
        self.audit_db_path = audit_db_path or os.environ.get("NEXUS_AUDIT_DB", "nexus_audit.sqlite3")
        self._audit_db = sqlite3.connect(self.audit_db_path, check_same_thread=False)
        self._audit_db_finalizer = weakref.finalize(self, self._audit_db.close)
        self._audit_db_lock = threading.RLock()
        with self._audit_db_lock:
            self._audit_db.execute("PRAGMA busy_timeout = 5000")
            self._audit_db.execute("CREATE TABLE IF NOT EXISTS policy_audit (id INTEGER PRIMARY KEY AUTOINCREMENT, event_type TEXT NOT NULL, timestamp REAL NOT NULL, payload TEXT NOT NULL)")
            self._audit_db.commit()
        self.reprocessing_thresholds = {
            "failure_rate": 0.50,
            "discard_rate": 0.10,
            "avg_latency_ms": 1000.0,
        }

    def close(self) -> None:
        """Fecha a conexão de auditoria (idempotente); evita ResourceWarning no Python >= 3.13."""
        with self._audit_db_lock:
            self._audit_db_finalizer()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, traceback):
        self.close()

    def record_reprocessing_telemetry(self, metrics: Dict[str, Any]) -> Dict[str, Any]:
        """Registra métricas do fluxo adiado e produz alertas operacionais determinísticos."""
        snapshot = dict(metrics)
        attempts = self._require_nonnegative_int(snapshot.get("attempts", 0), "attempts")
        failed = self._require_nonnegative_int(snapshot.get("failed", 0), "failed")
        discarded = self._require_nonnegative_int(snapshot.get("discarded", 0), "discarded")
        total_latency = self._require_nonnegative_latency(snapshot.get("total_latency_ms", 0.0))
        avg_latency = total_latency / attempts if attempts else 0.0
        failure_rate = failed / attempts if attempts else 0.0
        discard_rate = discarded / attempts if attempts else 0.0
        alerts = []
        if attempts and failure_rate >= self.reprocessing_thresholds["failure_rate"]:
            alerts.append("reprocessing_failure_rate_high")
        if attempts and discard_rate >= self.reprocessing_thresholds["discard_rate"]:
            alerts.append("reprocessing_discard_rate_high")
        if avg_latency >= self.reprocessing_thresholds["avg_latency_ms"]:
            alerts.append("reprocessing_latency_high")
        record = {
            **snapshot,
            "avg_latency_ms": avg_latency,
            "failure_rate": failure_rate,
            "discard_rate": discard_rate,
            "alerts": alerts,
            "status": "alert" if alerts else "nominal",
        }
        with self._audit_db_lock:
            self._write_audit_event("telemetry", record)
            self.reprocessing_telemetry.append(record)
            del self.reprocessing_telemetry[:-128]
        return record

    def record_policy_transition(self, previous_state: str, new_state: str, reason: str, policy: Dict[str, Any]) -> Dict[str, Any]:
        """Persiste uma transição de política para auditoria longitudinal."""
        event = {
            "previous_state": previous_state,
            "new_state": new_state,
            "reason": reason,
            "policy": dict(policy),
        }
        self._write_audit_event("policy_transition", event)
        return event

    def _write_audit_event(self, event_type: str, payload: Dict[str, Any]) -> None:
        with self._audit_db_lock:
            self._audit_db.execute(
                "INSERT INTO policy_audit (event_type, timestamp, payload) VALUES (?, ?, ?)",
                (event_type, time.time(), json.dumps(payload, sort_keys=True, allow_nan=False)),
            )
            self._audit_db.commit()

    @staticmethod
    def _require_positive_int(value: Any, name: str) -> int:
        """Rejeita bool e tipos que não são inteiros antes da consulta."""
        if isinstance(value, bool) or not isinstance(value, int):
            raise TypeError(f"{name} deve ser inteiro")
        normalized = int.__index__(value)
        if normalized < 1:
            raise ValueError(f"{name} deve ser positivo")
        if normalized > (1 << 63) - 1:
            raise ValueError(f"{name} exceeds SQLite INTEGER maximum")
        return normalized

    @staticmethod
    def _require_optional_positive_window(value: Any) -> Optional[float]:
        """None representa ausência; janelas presentes devem ser números finitos positivos."""
        if value is None:
            return None
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise TypeError("window_seconds deve ser número real")
        normalized = int.__index__(value) if isinstance(value, int) else float.__float__(value)
        try:
            finite = math.isfinite(normalized)
        except OverflowError:
            finite = False
        if not finite or normalized <= 0:
            raise ValueError("window_seconds deve ser positivo e finito")
        return normalized

    @staticmethod
    def _require_nonnegative_int(value: Any, name: str) -> int:
        """Rejeita bool e tipos que não são inteiros antes da taxa."""
        if isinstance(value, bool) or not isinstance(value, int):
            raise TypeError(f"{name} deve ser inteiro")
        normalized = int.__index__(value)
        if normalized < 0:
            raise ValueError(f"{name} deve ser não negativo")
        return normalized

    @staticmethod
    def _require_nonnegative_latency(value: Any) -> float:
        """Rejeita bool e não numéricos; infinito, NaN e negativo não viram latência."""
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise TypeError("total_latency_ms deve ser número real")
        if isinstance(value, int):
            normalized = int.__index__(value)
        else:
            normalized = float.__float__(value)
        try:
            as_float = float(normalized)
            finite = math.isfinite(as_float)
        except OverflowError:
            finite = False
            as_float = None
        if not finite or as_float < 0:
            raise ValueError("total_latency_ms must be finite and nonnegative")
        return as_float

    def get_policy_audit(self, limit: int = 128) -> List[Dict[str, Any]]:
        """Retorna eventos recentes de auditoria em ordem cronológica."""
        limit = self._require_positive_int(limit, "limit")
        with self._audit_db_lock:
            rows = self._audit_db.execute(
                "SELECT event_type, timestamp, payload FROM policy_audit ORDER BY id DESC LIMIT ?", (limit,)
            ).fetchall()
        return [{"event_type": event_type, "timestamp": timestamp, "payload": json.loads(payload)} for event_type, timestamp, payload in reversed(rows)]

    def get_recovery_analysis(self, limit: int = 128, window_seconds: Optional[float] = None) -> Dict[str, Any]:
        """Calcula recuperação em uma janela opcional e classifica a severidade dos eventos."""
        window_seconds = self._require_optional_positive_window(window_seconds)
        events = self.get_policy_audit(limit)
        if window_seconds is not None:
            cutoff = time.time() - window_seconds
            events = [event for event in events if event["timestamp"] >= cutoff]
        paused_at = None
        pause_durations = []
        pauses = recoveries = critical_events = 0
        severity_counts = {"info": 0, "warning": 0, "critical": 0}
        latest_state = "active"
        for event in events:
            payload = event["payload"]
            severity = "info"
            if event["event_type"] == "policy_transition":
                previous = payload.get("previous_state")
                current = payload.get("new_state")
                latest_state = current or latest_state
                reason = payload.get("reason", "")
                if current == "paused" and previous != "paused":
                    pauses += 1
                    paused_at = event["timestamp"]
                    critical_events += 1
                    severity = "critical"
                elif current == "active" and previous == "paused":
                    recoveries += 1
                    if paused_at is not None:
                        pause_durations.append(max(0.0, event["timestamp"] - paused_at))
                    paused_at = None
                elif current == "degraded" or "latency" in reason:
                    severity = "warning"
            elif event["event_type"] == "telemetry":
                alerts = payload.get("alerts", [])
                if any(alert in alerts for alert in ("reprocessing_failure_rate_high", "reprocessing_discard_rate_high")):
                    critical_events += 1
                    severity = "critical"
                elif "reprocessing_latency_high" in alerts:
                    severity = "warning"
            severity_counts[severity] += 1
        if severity_counts["critical"]:
            overall_severity = "critical"
        elif severity_counts["warning"]:
            overall_severity = "warning"
        else:
            overall_severity = "info"
        return {
            "events_analyzed": len(events),
            "window_seconds": window_seconds,
            "latest_state": latest_state,
            "pauses": pauses,
            "recoveries": recoveries,
            "recovery_rate": recoveries / pauses if pauses else 0.0,
            "critical_events": critical_events,
            "severity": overall_severity,
            "severity_counts": severity_counts,
            "avg_pause_seconds": sum(pause_durations) / len(pause_durations) if pause_durations else 0.0,
            "total_pause_seconds": sum(pause_durations),
            "open_pause": paused_at is not None,
        }

    def export_recovery_diagnostics(self, limit: int = 128, window_seconds: Optional[float] = None, as_json: bool = False):
        """Exporta um snapshot versionado para consumidores externos de observabilidade."""
        if type(as_json) is not bool:
            raise TypeError("as_json deve ser bool")
        payload = {
            "schema": self.RECOVERY_SCHEMA,
            "generated_at": time.time(),
            "source": "NexusConstitutionalBridge",
            "diagnostics": self.get_recovery_analysis(limit=limit, window_seconds=window_seconds),
            "events": self.get_policy_audit(limit=limit),
        }
        return json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False) if as_json else payload

    @staticmethod
    def _is_finite_number(value: Any) -> bool:
        if type(value) not in (int, float):
            return False
        try:
            return math.isfinite(value)
        except OverflowError:
            return False

    @staticmethod
    def _reject_json_constant(value: str) -> None:
        raise ValueError(f"non-standard JSON constant: {value}")

    def validate_recovery_diagnostics(self, payload: Any) -> Dict[str, Any]:
        """Valida estrutura, tipos essenciais e compatibilidade do schema exportado."""
        errors = []
        if isinstance(payload, str):
            try:
                payload = json.loads(payload, parse_constant=self._reject_json_constant)
            except (json.JSONDecodeError, ValueError):
                return {"valid": False, "compatible": False, "errors": ["invalid_json"]}
        if not isinstance(payload, dict):
            return {"valid": False, "compatible": False, "errors": ["payload_must_be_object"]}
        schema = payload.get("schema")
        compatible = schema == self.RECOVERY_SCHEMA
        if not compatible:
            errors.append("unsupported_schema")
        for field in ("schema", "generated_at", "source", "diagnostics", "events"):
            if field not in payload:
                errors.append(f"missing_{field}")
        if "generated_at" in payload and not self._is_finite_number(payload["generated_at"]):
            errors.append("invalid_generated_at")
        source = payload.get("source")
        if "source" in payload and (not isinstance(source, str) or not source.strip()):
            errors.append("invalid_source")
        diagnostics = payload.get("diagnostics")
        if not isinstance(diagnostics, dict):
            errors.append("diagnostics_must_be_object")
        else:
            for field in ("severity", "severity_counts", "events_analyzed", "recovery_rate"):
                if field not in diagnostics:
                    errors.append(f"missing_diagnostics_{field}")
            severity = diagnostics.get("severity")
            if not isinstance(severity, str) or severity not in {"info", "warning", "critical"}:
                errors.append("invalid_severity")
            severity_counts = diagnostics.get("severity_counts")
            required_severities = {"info", "warning", "critical"}
            if (
                not isinstance(severity_counts, dict)
                or not required_severities.issubset(severity_counts)
                or any(
                    not isinstance(name, str) or type(count) is not int or count < 0
                    for name, count in severity_counts.items()
                )
            ):
                errors.append("invalid_severity_counts")
            events_analyzed = diagnostics.get("events_analyzed")
            if "events_analyzed" in diagnostics and (type(events_analyzed) is not int or events_analyzed < 0):
                errors.append("invalid_events_analyzed")
            recovery_rate = diagnostics.get("recovery_rate")
            if "recovery_rate" in diagnostics and (
                not self._is_finite_number(recovery_rate) or recovery_rate < 0
            ):
                errors.append("invalid_recovery_rate")
            for field in ("pauses", "recoveries", "critical_events"):
                value = diagnostics.get(field)
                if field in diagnostics and (type(value) is not int or value < 0):
                    errors.append(f"invalid_{field}")
            for field in ("avg_pause_seconds", "total_pause_seconds"):
                value = diagnostics.get(field)
                if field in diagnostics and (not self._is_finite_number(value) or value < 0):
                    errors.append(f"invalid_{field}")
            if "window_seconds" in diagnostics and diagnostics["window_seconds"] is not None:
                value = diagnostics["window_seconds"]
                if not self._is_finite_number(value) or value <= 0:
                    errors.append("invalid_window_seconds")
            if "open_pause" in diagnostics and type(diagnostics["open_pause"]) is not bool:
                errors.append("invalid_open_pause")
            if "latest_state" in diagnostics and not isinstance(diagnostics["latest_state"], str):
                errors.append("invalid_latest_state")
        events = payload.get("events")
        if not isinstance(events, list):
            errors.append("events_must_be_array")
        else:
            for event in events:
                if (
                    not isinstance(event, dict)
                    or not isinstance(event.get("event_type"), str)
                    or not self._is_finite_number(event.get("timestamp"))
                    or not isinstance(event.get("payload"), dict)
                ):
                    errors.append("invalid_event")
                    break
        return {"valid": not errors, "compatible": compatible, "schema": schema, "errors": errors}

    def get_brain_state(self, fed: Any, uci_global: float) -> dict:

        """Compatível com CompleteNexusBrain.get_status()."""
        self.query_count += 1
        all_inst = fed._all_instances()

        # Valores padrão (Fase 50 defaults)
        avg_fit = 0.0; avg_acc = 0.0; avg_mcs = 0.0
        total_ltm = 0; total_coll = 0; avg_creat = 0.0; avg_anomaly = 0.0
        avg_rd_u_var = 0.0; avg_rd_u_mean = 0.0; lang_alignment = 0.0
        gw_active = False; shared_symbols = 0; stm_total = 0; sleep_cycles = 0
        rounds = fed._round; converged = fed.converged; resonating = False
        rule_emerged = False; novelty_boosts = 0; arch_mutations = 0
        planning_active = False; cis_score = 0.0; sci_score = 0.0; h0_rejected = False

        if all_inst:
            avg_fit = float(np.mean([inst.fitness for inst in all_inst]))
            avg_acc = float(np.mean([inst.predictor.recent_accuracy for inst in all_inst]))
            avg_mcs = float(np.mean([inst.meta_cognition for inst in all_inst]))
            total_ltm = sum(inst.ltm.size for inst in all_inst)
            total_coll = sum(len(inst.ltm.collective_episodes()) for inst in all_inst)
            avg_creat = float(np.mean([inst.creative_engine.creativity_score for inst in all_inst]))
            avg_anomaly = float(np.mean([inst.anomaly_detector.anomaly_count for inst in all_inst]))
            avg_rd_u_var = float(np.mean([float(inst.rd_u.var()) for inst in all_inst]))
            avg_rd_u_mean = float(np.mean([float(inst.rd_u.mean()) for inst in all_inst]))
            
            if hasattr(fed, 'lang_monitor') and fed.lang_monitor.alignment_history:
                lang_alignment = float(fed.lang_monitor.alignment_history[-1])
            gw_active = fed.gw.gw_colony >= 0
            shared_symbols = sum(inst.creative_engine.promoted_count for inst in all_inst)
            stm_total = sum(inst.stm.size for inst in all_inst)
            sleep_cycles = sum(inst.sleep_count for inst in all_inst)
            resonating = fed.resonance.resonating if hasattr(fed.resonance, 'resonating') else False
            rule_emerged = fed.rule_emergence.emerged if hasattr(fed.rule_emergence, 'emerged') else False
            novelty_boosts = sum(inst.novelty.boost_count for inst in all_inst)
            arch_mutations = sum(len(inst.arch_mut.mutation_history) for inst in all_inst)
            planning_active = any(inst.planner.plan_count > 0 for inst in all_inst)
            
            # Métricas de Alta Performance (Fase 50)
            # CIS (Collective Intelligence Score)
            if hasattr(fed, 'lang_monitor'):
                cis_score = (avg_mcs + lang_alignment + (1.0 if rule_emerged else 0.0)) / 3.0
            
            # SCI (Social Cohesion Index / Referential Success)
            sci_score = float(np.mean([inst.ref_monitor.recent_success_rate for inst in all_inst])) if hasattr(all_inst[0], 'ref_monitor') else 0.0
            h0_rejected = any(inst.ref_monitor.rejects_H0 for inst in all_inst) if hasattr(all_inst[0], 'ref_monitor') else False

        state = {
            "module": "NexusVita",
            "version": "6.9",
            "phase": 50,
            "emotions": {
                "valence": float(np.clip(avg_fit * 2 - 1, -1, 1)),
                "arousal": float(np.clip(avg_mcs * 10, 0, 1)),
                "curiosity": float(np.clip(avg_creat, 0, 1)),
                "surprise": float(avg_anomaly / max(rounds * 12, 1)),
                "collective_resonance": resonating
            },
            "cognition": {
                "uci": uci_global,
                "cis": cis_score,
                "sci": sci_score,
                "h0_rejected": h0_rejected,
                "predictive_acc": avg_acc,
                "meta_cognition": avg_mcs,
                "planning_active": planning_active,
            },
            "embodiment": {
                "pattern_variance": avg_rd_u_var,
                "avg_u": avg_rd_u_mean,
            },
            "social": {
                "n_instances": len(all_inst),
                "lang_alignment": lang_alignment,
                "shared_symbols": shared_symbols,
                "gw_active": gw_active
            },
            "memory": {
                "stm_total": stm_total,
                "ltm_total": total_ltm,
                "collective": total_coll,
                "sleep_cycles": sleep_cycles
            },
            "meta": {
                "rounds": rounds,
                "converged": converged,
                "rule_emerged": rule_emerged,
                "novelty_boosts": novelty_boosts,
                "arch_mutations": arch_mutations
            }
        }
        self.integration_history.append({"round": rounds, "uci": uci_global, "cis": cis_score})
        return state

    def generate_narrative(self, brain_state: dict) -> str:
        em = brain_state["emotions"]; cog = brain_state["cognition"]
        soc = brain_state["social"]; meta = brain_state["meta"]
        
        status = "SUPERINTELIGÊNCIA EMERGENTE" if cog["cis"] > 0.7 else "INTELIGÊNCIA COLETIVA PLENA" if cog["cis"] > 0.6 else "ESTÁVEL"
        
        return (
            f"🧬 NEXUS VITA v6.9 [FASE 50: PLENITUDE ETERNA]\n"
            f"   Status: {status} (CIS={cog['cis']:.3f})\n"
            f"   Consciência: UCI={cog['uci']:.4f} | MCS={cog['meta_cognition']:.3f}\n"
            f"   Emergência: SCI={cog['sci']:.3f} | H0 Rejeitada: {'SIM' if cog['h0_rejected'] else 'NÃO'}\n"
            f"   Social: Alinhamento={soc['lang_alignment']:.3f} | Símbolos={soc['shared_symbols']}\n"
            f"   Meta: Rounds={meta['rounds']} | Ressonância: {'SIM' if em['collective_resonance'] else 'NÃO'}"
        )
