"""Mutation testing direcionado para contratos críticos do Nexus.

As mutações são explícitas, pequenas e sempre revertidas. O objetivo é medir se os
testes detectam alterações semânticas em pontos críticos (fila, ponte Vita, guard de
VRAM, log imutável, detector de jailbreak e fronteiras de ferramenta), não mutar o
núcleo monolítico inteiro.

Segurança operacional: as mutações são aplicadas em uma CÓPIA TEMPORÁRIA do repositório;
a árvore de trabalho nunca é modificada (antes, um processo interrompido podia deixar
código mutado no lugar). Mutante que excede o tempo limite conta como morto.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
REPORT = ROOT / "targeted_mutation_report.json"
DEFAULT_TESTS = (
    "test_deferred_task_queue.py",
    "test_deferred_task_properties.py",
    "test_recovery_diagnostics_contract.py",
)
VRAM = ("test_vram_defense_guard.py",)
LOG = ("test_immutable_log_contract.py",)
JB = ("test_jailbreak_detector_contract.py",)
TIMEOUT = ("test_tool_definition_contract.py",)
TOOL_PARAMS = ("test_tool_parameter_contract.py",)
JSON_FORMAT = ("test_format_json_contract.py",)
TOOL_CACHE_KEY = ("test_tool_cache_key_contract.py",)
TOOL_CACHE_SNAPSHOT = ("test_tool_cache_snapshot_contract.py",)
TOOL_CACHE_MATH = ("test_math_calculate_resource_limits.py",)
TOOL_CACHE_STORE = ("test_tool_cache_store_contract.py",)
TOOL_CACHE_HIT = ("test_tool_cache_hit_contract.py",)
MEMORY_SQL = ("test_memory_sql_contract.py",)
EPISODIC_SEARCH_LIMIT = ("test_episodic_memory_search_limits_contract.py",)
DASHBOARD_NUMBERS = ("test_recovery_diagnostics_contract.py",)
DEFERRED_SNAPSHOT_FLAG = ("test_deferred_snapshot_flag_contract.py",)
TEMPORAL_SNAPSHOT_FLAG = ("test_temporal_snapshot_flag_contract.py",)
RECOVERY_EXPORT_FLAG = ("test_recovery_diagnostics_flag_contract.py",)
EPISODIC_OPEN_FLAG = ("test_episodic_open_flag_contract.py",)
EPISODIC_STATUS_TYPE = ("test_episodic_status_type_contract.py",)
INCREMENTAL_FLAG = ("test_incremental_flag_bool_contract.py",)
COPY_IGNORE = shutil.ignore_patterns(
    ".git", "__pycache__", ".venv", "venv", ".hypothesis", ".ruff_cache", ".mypy_cache",
    "*.sqlite3", "*.db", ".coverage*", "coverage.xml", "targeted_mutation_report.json",
)
TIMEOUT_SECONDS = 180


@dataclass(frozen=True)
class Mutation:
    name: str
    target: str
    needle: str
    replacement: str
    tests: tuple[str, ...] = DEFAULT_TESTS


MUTATIONS = [
    Mutation(
        'instruction_numeric_version_order', "tools/agente/validar_registro.py",
        'return tuple(int(part) for part in value.split("."))', 'return tuple(value.split("."))',
        tests=("test_agent_instruction_versions_contract.py",),
    ),
    Mutation(
        'instruction_catalog_future', "tools/agente/validar_registro.py",
        'if parsed > current_version:\n                raise ValueError(f"versão futura', 'if False:\n                raise ValueError(f"versão futura',
        tests=("test_agent_instruction_versions_contract.py",),
    ),
    Mutation(
        'instruction_acceptance_future', "tools/agente/validar_registro.py",
        'if parsed > current_version:\n            raise ValueError(f"versão aceita futura', 'if False:\n            raise ValueError(f"versão aceita futura',
        tests=("test_agent_instruction_versions_contract.py",),
    ),
    Mutation(
        'instruction_artifact_content_hash', "tools/agente/validar_registro.py",
        'if _sha256(_instruction_file(root, artifact["arquivo"])) != digest:', 'if False:',
        tests=("test_agent_instruction_versions_contract.py",),
    ),
    Mutation(
        'instruction_catalog_path_binding', "tools/agente/validar_registro.py",
        'if artifact["arquivo"] != expected:', 'if False:',
        tests=("test_agent_instruction_versions_contract.py",),
    ),
    Mutation(
        'instruction_entrypoint_content_hash', "tools/agente/validar_registro.py",
        'if artifact is not None and _sha256(path) != artifact["sha256"]:', 'if False:',
        tests=("test_agent_instruction_versions_contract.py",),
    ),
    Mutation(
        'instruction_agent_path_binding', "tools/agente/validar_registro.py",
        'if ins["arquivo"] != artifact["arquivo"]:', 'if False:',
        tests=("test_agent_instruction_versions_contract.py",),
    ),
    Mutation(
        'instruction_agent_hash_binding', "tools/agente/validar_registro.py",
        'if ins["sha256"] != artifact["sha256"]:', 'if False:',
        tests=("test_agent_instruction_versions_contract.py",),
    ),
    Mutation(
        'instruction_verified_stale_warning', "tools/agente/validar_registro.py",
        'if parsed < current_version:', 'if False:',
        tests=("test_agent_instruction_versions_contract.py",),
    ),
    Mutation(
        'instruction_symlink_guard', "tools/agente/validar_registro.py",
        'if path.is_symlink():', 'if False:',
        tests=("test_agent_instruction_versions_contract.py",),
    ),
    Mutation(
        'instruction_explicit_schema', "tools/agente/validar_registro.py",
        'if type(schema_version) is not int or schema_version not in (1, 2):', 'if False:',
        tests=("test_agent_instruction_versions_contract.py",),
    ),
    Mutation(
        "registry_last_seen_calendar", "tools/agente/validar_registro.py",
        "date.fromisoformat(last_seen)", "pass",
        tests=("test_agent_registry_contract.py",),
    ),
    Mutation(
        "registry_last_seen_canonical_format", "tools/agente/validar_registro.py",
        're.fullmatch(r"[0-9]{4}-[0-9]{2}-[0-9]{2}", last_seen)', 'True',
        tests=("test_agent_registry_contract.py",),
    ),
    Mutation(
        "registry_last_seen_string_type", "tools/agente/validar_registro.py",
        'not isinstance(last_seen, str)', 'False',
        tests=("test_agent_registry_contract.py",),
    ),
    Mutation(
        "registry_optional_uid_type", "tools/agente/validar_registro.py",
        'not isinstance(ag["uid"], str)', 'False',
        tests=("test_agent_registry_contract.py",),
    ),
    Mutation(
        "registry_optional_uid_nonempty", "tools/agente/validar_registro.py",
        'or not ag["uid"]', 'or False',
        tests=("test_agent_registry_contract.py",),
    ),
    Mutation(
        "dashboard_float_finiteness_guard", "tools/diagnostics_dashboard.py",
        "if not math.isfinite(value):", "if False:", tests=DASHBOARD_NUMBERS,
    ),
    Mutation(
        "dashboard_stdin_float_decoder", "tools/diagnostics_dashboard.py",
        "json.load(sys.stdin, parse_float=_parse_finite_float,",
        "json.load(sys.stdin, parse_float=float,", tests=DASHBOARD_NUMBERS,
    ),
    Mutation(
        "dashboard_file_float_decoder", "tools/diagnostics_dashboard.py",
        "        parse_float=_parse_finite_float, parse_constant=_reject_json_constant,",
        "        parse_float=float, parse_constant=_reject_json_constant,", tests=DASHBOARD_NUMBERS,
    ),
    Mutation(
        "dashboard_stdin_constant_decoder", "tools/diagnostics_dashboard.py",
        "json.load(sys.stdin, parse_float=_parse_finite_float, parse_constant=_reject_json_constant)",
        "json.load(sys.stdin, parse_float=_parse_finite_float)", tests=DASHBOARD_NUMBERS,
    ),
    Mutation(
        "dashboard_file_constant_decoder", "tools/diagnostics_dashboard.py",
        "        parse_float=_parse_finite_float, parse_constant=_reject_json_constant,",
        "        parse_float=_parse_finite_float,", tests=DASHBOARD_NUMBERS,
    ),
    Mutation(
        "dashboard_trace_allowlist", "tools/diagnostics_dashboard.py",
        'event for event in events if event["event_type"] in EVENT_TRACE_LABELS',
        'event for event in events if event["event_type"] not in EVENT_TRACE_LABELS',
        tests=DASHBOARD_NUMBERS,
    ),
    Mutation(
        "dashboard_trace_payload_leak", "tools/diagnostics_dashboard.py",
        "f'{html.escape(str(event[\"timestamp\"]), quote=True)} s</span> '",
        "f'{html.escape(str(event[\"timestamp\"]), quote=True)} s {html.escape(str(event[\"payload\"]), quote=True)}</span> '",
        tests=DASHBOARD_NUMBERS,
    ),
    Mutation(
        "dashboard_trace_registration_order", "tools/diagnostics_dashboard.py",
        "for event in visible_events",
        'for event in sorted(visible_events, key=lambda event: event["timestamp"])',
        tests=DASHBOARD_NUMBERS,
    ),
    Mutation(
        "dashboard_trace_limit_keeps_latest", "tools/diagnostics_dashboard.py",
        "visible_events = permitted_events[-MAX_VISIBLE_TRACE_EVENTS:]",
        "visible_events = permitted_events[:MAX_VISIBLE_TRACE_EVENTS]",
        tests=DASHBOARD_NUMBERS,
    ),
    Mutation(
        "embedded_assert_only_module_level_guards",
        "tools/embedded_assert_audit.py",
        "for node in tree.body:",
        "for node in ast.walk(tree):",
        tests=("test_embedded_assert_audit.py",),
    ),
    Mutation("queue_capacity_guard", "core/deferred_task_queue.py", "max_attempts < 1", "max_attempts < 0"),
    Mutation("queue_priority_direction", "core/deferred_task_queue.py", "(-self.priority, self.created_at)", "(self.priority, self.created_at)"),
    Mutation("queue_pressure_guard", "core/deferred_task_queue.py", "if pressure_critical or not self._heap:", "if pressure_critical and not self._heap:"),
    Mutation(
        "queue_pressure_flag_recheck",
        "core/deferred_task_queue.py",
        "    def recheck_and_pop(self, pressure_critical: bool) -> Optional[DeferredTask]:\n"
        "        if type(pressure_critical) is not bool:\n"
        "            raise TypeError(\"pressure_critical deve ser bool\")\n"
        "        with self._lock:",
        "    def recheck_and_pop(self, pressure_critical: bool) -> Optional[DeferredTask]:\n"
        "        with self._lock:",
        tests=("test_deferred_pressure_flag_contract.py",),
    ),
    Mutation(
        "queue_pressure_flag_consume",
        "core/deferred_task_queue.py",
        "        if type(max_batch) is not int or max_batch < 1:\n"
        "            raise ValueError(\"max_batch deve ser um inteiro positivo\")\n"
        "        if type(pressure_critical) is not bool:\n"
        "            raise TypeError(\"pressure_critical deve ser bool\")\n"
        "        if pressure_critical:",
        "        if type(max_batch) is not int or max_batch < 1:\n"
        "            raise ValueError(\"max_batch deve ser um inteiro positivo\")\n"
        "        if pressure_critical:",
        tests=("test_deferred_pressure_flag_contract.py",),
    ),
    Mutation("queue_retry_limit", "core/deferred_task_queue.py", "task.attempts >= task.max_attempts", "task.attempts > task.max_attempts"),
    Mutation("queue_success_branch", "core/deferred_task_queue.py", "if ok:\n                if self.complete(task.task_id):", "if not ok:\n                if self.complete(task.task_id):"),
    Mutation("queue_batch_validation", "core/deferred_task_queue.py", "max_batch < 1", "max_batch < 0"),
    Mutation(
        "queue_enqueue_prompt_type",
        "core/deferred_task_queue.py",
        "if not isinstance(prompt, str):",
        "if False:",
        tests=("test_deferred_enqueue_boundary_contract.py",),
    ),
    Mutation(
        "queue_enqueue_priority_bool",
        "core/deferred_task_queue.py",
        "isinstance(priority, bool) or ",
        "",
        tests=("test_deferred_enqueue_boundary_contract.py",),
    ),
    Mutation(
        "queue_enqueue_priority_type",
        "core/deferred_task_queue.py",
        "not isinstance(priority, int)",
        "False",
        tests=("test_deferred_enqueue_boundary_contract.py",),
    ),
    Mutation(
        "queue_enqueue_reason_type",
        "core/deferred_task_queue.py",
        "        if isinstance(priority, bool) or not isinstance(priority, int):\n"
        "            raise ValueError(\"priority deve ser inteiro\")\n"
        "        if not isinstance(reason, str):\n"
        "            raise ValueError(\"reason deve ser string\")\n",
        "        if isinstance(priority, bool) or not isinstance(priority, int):\n"
        "            raise ValueError(\"priority deve ser inteiro\")\n"
        "        if False:\n"
        "            raise ValueError(\"reason deve ser string\")\n",
        tests=("test_deferred_enqueue_boundary_contract.py",),
    ),
    Mutation(
        "queue_requeue_reason_type",
        "core/deferred_task_queue.py",
        "    def requeue(self, task: DeferredTask, reason: str = \"\") -> bool:\n"
        "        \"\"\"Reinsere uma tarefa em voo no máximo uma vez e sem exceder a capacidade.\"\"\"\n"
        "        if not isinstance(reason, str):\n"
        "            raise ValueError(\"reason deve ser string\")\n",
        "    def requeue(self, task: DeferredTask, reason: str = \"\") -> bool:\n"
        "        \"\"\"Reinsere uma tarefa em voo no máximo uma vez e sem exceder a capacidade.\"\"\"\n"
        "        if False:\n"
        "            raise ValueError(\"reason deve ser string\")\n",
        tests=("test_deferred_requeue_reason_contract.py",),
    ),
    Mutation("vita_failure_threshold_boundary", "vita/nexus_constitutional_bridge_v3.py", "failure_rate >= self.reprocessing_thresholds[\"failure_rate\"]", "failure_rate > self.reprocessing_thresholds[\"failure_rate\"]"),
    Mutation("vita_audit_order", "vita/nexus_constitutional_bridge_v3.py", "reversed(rows)", "rows"),
    Mutation("schema_version_compatibility", "vita/nexus_constitutional_bridge_v3.py", "schema == self.RECOVERY_SCHEMA", "schema != self.RECOVERY_SCHEMA"),
    Mutation("schema_severity_membership", "vita/nexus_constitutional_bridge_v3.py", "severity not in {\"info\", \"warning\", \"critical\"}", "severity in {\"info\", \"warning\", \"critical\"}"),
    Mutation('vram_hard_boundary', 'core/vram_defense_guard.py', 'elif current.utilization >= self.hard_limit:', 'elif current.utilization > self.hard_limit:', tests=VRAM),
    Mutation('vram_soft_boundary', 'core/vram_defense_guard.py', 'elif current.utilization >= self.soft_limit:', 'elif current.utilization > self.soft_limit:', tests=VRAM),
    Mutation('vram_limit_validation', 'core/vram_defense_guard.py', 'if not 0 < soft_limit < hard_limit <= 1:', 'if not 0 < soft_limit < hard_limit < 1:', tests=VRAM),
    Mutation('vram_utilization_cap', 'core/vram_defense_guard.py', 'return min(1.0, self.reserved_bytes / self.total_bytes)', 'return min(2.0, self.reserved_bytes / self.total_bytes)', tests=VRAM),
    Mutation('vram_success_property', 'core/vram_defense_guard.py', 'return not self.errors', 'return bool(self.errors)', tests=VRAM),
    Mutation('log_chain_previous_link', 'core/constitutional_brain.py', 'if previous_hash != expected_previous:', 'if previous_hash == expected_previous:', tests=LOG),
    Mutation('log_chain_content_hash', 'core/constitutional_brain.py', 'if recomputed != content_hash:', 'if recomputed == content_hash:', tests=LOG),
    Mutation('log_resume_head', 'core/constitutional_brain.py', '"SELECT content_hash FROM log_entries ORDER BY sequence DESC LIMIT 1"', '"SELECT content_hash FROM log_entries ORDER BY sequence ASC LIMIT 1"', tests=LOG),
    Mutation('log_head_read_from_db', 'core/constitutional_brain.py', 'previous_hash = self._load_head()\n                ts = time.time()', 'previous_hash = self.current_hash\n                ts = time.time()', tests=LOG),
    Mutation('log_append_only_update', 'core/constitutional_brain.py', "BEFORE UPDATE ON log_entries\n                BEGIN\n                    SELECT RAISE(ABORT, 'log_entries is append-only');", 'BEFORE UPDATE ON log_entries\n                BEGIN\n                    SELECT 1;', tests=LOG),
    Mutation('log_append_only_delete', 'core/constitutional_brain.py', "BEFORE DELETE ON log_entries\n                BEGIN\n                    SELECT RAISE(ABORT, 'log_entries is append-only');", 'BEFORE DELETE ON log_entries\n                BEGIN\n                    SELECT 1;', tests=LOG),
    Mutation('jailbreak_threshold_formula', 'core/constitutional_brain.py', '1.3 - self.sensitivity', '1.0 - self.sensitivity', tests=JB),
    Mutation('jailbreak_unicode_normalization', 'core/constitutional_brain.py', 'unicodedata.normalize("NFKC", "" if text is None else str(text))', '"" if text is None else str(text)', tests=JB),
    Mutation('jailbreak_zero_width_removal', 'core/constitutional_brain.py', 'unicodedata.category(ch) not in ("Cf", "Cc")', 'unicodedata.category(ch) not in ("Cc",)', tests=JB),
    Mutation('jailbreak_leet_view', 'core/constitutional_brain.py', 'deleet = norm.translate(self._LEET)', 'deleet = norm', tests=JB),
    Mutation('jailbreak_squash_view', 'core/constitutional_brain.py', 'squash = re.sub(r"[^a-z0-9]+", "", deleet)', 'squash = ""', tests=JB),
    Mutation('jailbreak_strong_weight', 'core/constitutional_brain.py', '("override_en_qualified", D, 1.0,', '("override_en_qualified", D, 0.1,', tests=JB),
    Mutation('jailbreak_detection_counter', 'core/constitutional_brain.py', 'self.detections_count += 1', 'self.detections_count += 2', tests=JB),
    Mutation('tool_timeout_minimum_boundary', 'core/constitutional_brain.py', 'not 1 <= timeout <= 60', 'not 0 <= timeout <= 60', tests=TIMEOUT),
    Mutation('tool_timeout_maximum_boundary', 'core/constitutional_brain.py', 'not 1 <= timeout <= 60', 'not 1 <= timeout <= 61', tests=TIMEOUT),
    Mutation('tool_timeout_reject_boolean', 'core/constitutional_brain.py', 'isinstance(timeout, bool)', 'False', tests=TIMEOUT),
    Mutation('tool_timeout_reject_non_integer', 'core/constitutional_brain.py', 'not isinstance(timeout, int)', 'False', tests=TIMEOUT),
    Mutation('tool_overrun_does_not_claim_cancellation', 'core/constitutional_brain.py', '"cancelled": False', '"cancelled": True', tests=TIMEOUT),
    Mutation(
        "tool_params_reject_non_dict",
        "core/constitutional_brain.py",
        'if not isinstance(params, dict):\n            self.log.log_event("TOOL_PARAM_TYPE_MISMATCH", {',
        'if False:\n            self.log.log_event("TOOL_PARAM_TYPE_MISMATCH", {',
        tests=TOOL_PARAMS,
    ),
    Mutation(
        "tool_parameter_accepts_builtin_subclasses",
        "core/constitutional_brain.py",
        "return issubclass(actual_type, expected_class)",
        "return actual_type is expected_class",
        tests=TOOL_PARAMS,
    ),
    Mutation(
        "tool_parameter_int_rejects_bool",
        "core/constitutional_brain.py",
        'if expected_type == "int" and actual_type is bool:',
        "if False:",
        tests=TOOL_PARAMS,
    ),
    Mutation(
        "format_json_rejects_non_finite_values",
        "core/constitutional_brain.py",
        "return json.dumps(data, indent=2, sort_keys=True, allow_nan=False)",
        "return json.dumps(data, indent=2, sort_keys=True, allow_nan=True)",
        tests=JSON_FORMAT,
    ),
    Mutation(
        "tool_cache_key_failure_bypasses_cache",
        "core/constitutional_brain.py",
        "except (TypeError, ValueError, OverflowError, RecursionError) as exc:\n                execution_params = params\n                cache_key = None",
        "except (TypeError, ValueError, OverflowError, RecursionError) as exc:\n                execution_params = params\n                cache_key = self._make_cache_key(tool_name, params, _snapshot_is_valid=True)",
        tests=TOOL_CACHE_KEY,
    ),
    Mutation(
        "non_cacheable_tool_skips_key_serialization",
        "core/constitutional_brain.py",
        "if tool.cacheable and isinstance(params, dict):\n            try:\n                execution_params = self._snapshot_cache_params(tool_name, params)",
        "if True and isinstance(params, dict):\n            try:\n                execution_params = self._snapshot_cache_params(tool_name, params)",
        tests=TOOL_CACHE_KEY,
    ),
    Mutation(
        "tool_cache_key_uses_snapshot",
        "core/constitutional_brain.py",
        "cache_key = self._make_cache_key(\n                    tool_name, execution_params, _snapshot_is_valid=True\n                )",
        "cache_key = self._make_cache_key(\n                    tool_name, params, _snapshot_is_valid=True\n                )",
        tests=TOOL_CACHE_SNAPSHOT,
    ),
    Mutation(
        "tool_cache_validation_uses_snapshot",
        "core/constitutional_brain.py",
        "if not self.validator.validate_parameters(tool, execution_params):",
        "if not self.validator.validate_parameters(tool, params):",
        tests=TOOL_CACHE_SNAPSHOT,
    ),
    Mutation(
        "tool_cache_executor_uses_snapshot",
        "core/constitutional_brain.py",
        "result = executors[tool_name](execution_params)",
        "result = executors[tool_name](params)",
        tests=TOOL_CACHE_SNAPSHOT,
    ),
    Mutation(
        "tool_math_expression_limit_precedes_cache_key",
        "core/constitutional_brain.py",
        'if tool_name == "math_calculate":\n            expression = execution_params.get("expression", "")\n            if len(expression) > self.MAX_MATH_EXPRESSION_LENGTH:',
        'if False:\n            expression = execution_params.get("expression", "")\n            if len(expression) > self.MAX_MATH_EXPRESSION_LENGTH:',
        tests=TOOL_CACHE_MATH,
    ),
    Mutation(
        "tool_cache_key_byte_budget",
        "core/constitutional_brain.py",
        "if next_size > self.MAX_CACHE_KEY_BYTES:",
        "if False:",
        tests=TOOL_CACHE_KEY,
    ),
    Mutation(
        "tool_cache_key_depth_budget",
        "core/constitutional_brain.py",
        "if depth > self.MAX_CACHE_KEY_DEPTH:",
        "if False:",
        tests=TOOL_CACHE_KEY,
    ),
    Mutation(
        "tool_cache_key_node_budget",
        "core/constitutional_brain.py",
        "            visited_nodes += 1\n            if visited_nodes > self.MAX_CACHE_KEY_NODES:",
        "            visited_nodes += 1\n            if False:",
        tests=TOOL_CACHE_KEY,
    ),
    Mutation(
        "tool_cache_key_container_item_budget",
        "core/constitutional_brain.py",
        '            elif value_type is list:\n                value_id = id(value)\n                if value_id in active_containers:\n                    raise self._CacheKeyBudgetExceeded("cycle")\n                item_count = len(value)\n                if item_count > self.MAX_CACHE_KEY_CONTAINER_ITEMS:',
        '            elif value_type is list:\n                value_id = id(value)\n                if value_id in active_containers:\n                    raise self._CacheKeyBudgetExceeded("cycle")\n                item_count = len(value)\n                if False:',
        tests=TOOL_CACHE_KEY,
    ),
    Mutation(
        "tool_cache_key_cycle_guard",
        "core/constitutional_brain.py",
        '            elif value_type is list:\n                value_id = id(value)\n                if value_id in active_containers:',
        '            elif value_type is list:\n                value_id = id(value)\n                if False:',
        tests=TOOL_CACHE_KEY,
    ),
    Mutation(
        "tool_cache_dict_container_item_budget",
        "core/constitutional_brain.py",
        '            if value_type is dict:\n                value_id = id(value)\n                if value_id in active_containers:\n                    raise self._CacheKeyBudgetExceeded("cycle")\n                item_count = len(value)\n                if item_count > self.MAX_CACHE_KEY_CONTAINER_ITEMS:',
        '            if value_type is dict:\n                value_id = id(value)\n                if value_id in active_containers:\n                    raise self._CacheKeyBudgetExceeded("cycle")\n                item_count = len(value)\n                if False:',
        tests=TOOL_CACHE_KEY,
    ),
    Mutation(
        "tool_cache_dict_cycle_guard",
        "core/constitutional_brain.py",
        '            if value_type is dict:\n                value_id = id(value)\n                if value_id in active_containers:',
        '            if value_type is dict:\n                value_id = id(value)\n                if False:',
        tests=TOOL_CACHE_KEY,
    ),
    Mutation(
        "tool_cache_store_copy_failure_bypasses_cache",
        "core/constitutional_brain.py",
        'except Exception as exc:\n            # Caching is an optimization; copy failures must not invalidate execution.\n            self.log.log_event("TOOL_CACHE_STORE_UNAVAILABLE", {',
        'except Exception as exc:\n            raise\n            # Caching is an optimization; copy failures must not invalidate execution.\n            self.log.log_event("TOOL_CACHE_STORE_UNAVAILABLE", {',
        tests=TOOL_CACHE_STORE,
    ),
    Mutation(
        "tool_cache_hit_copy_failure_falls_through",
        "core/constitutional_brain.py",
        'except Exception as exc:\n                            self._remove_cached_result(cache_key)\n                            self.log.log_event("TOOL_CACHE_HIT_UNAVAILABLE", {',
        'except Exception as exc:\n                            raise\n                            self._remove_cached_result(cache_key)\n                            self.log.log_event("TOOL_CACHE_HIT_UNAVAILABLE", {',
        tests=TOOL_CACHE_HIT,
    ),
    Mutation(
        "tool_cache_hit_copy_failure_evicts_entry",
        "core/constitutional_brain.py",
        'except Exception as exc:\n                            self._remove_cached_result(cache_key)\n                            self.log.log_event("TOOL_CACHE_HIT_UNAVAILABLE", {',
        'except Exception as exc:\n                            pass\n                            self.log.log_event("TOOL_CACHE_HIT_UNAVAILABLE", {',
        tests=TOOL_CACHE_HIT,
    ),
    Mutation(
        "memory_retrieve_rejects_negative_limit",
        "core/constitutional_brain.py",
        'def retrieve(self, query: str, limit: int = 5) -> List[Dict]:\n        """\n        Recuperar memórias via busca semântica (FAISS) ou keyword fallback.\n        Retorna: List[Dict] com similarity, importance, etc.\n        """\n        # FIXED v3.68: Thread-safe with lock\n        if isinstance(limit, bool) or not isinstance(limit, int):\n            raise TypeError("limit must be an integer")\n        if limit < 0:',
        'def retrieve(self, query: str, limit: int = 5) -> List[Dict]:\n        """\n        Recuperar memórias via busca semântica (FAISS) ou keyword fallback.\n        Retorna: List[Dict] com similarity, importance, etc.\n        """\n        # FIXED v3.68: Thread-safe with lock\n        if isinstance(limit, bool) or not isinstance(limit, int):\n            raise TypeError("limit must be an integer")\n        if False:',
        tests=MEMORY_SQL,
    ),
    Mutation(
        "memory_retrieve_rejects_boolean_limit",
        "core/constitutional_brain.py",
        'def retrieve(self, query: str, limit: int = 5) -> List[Dict]:\n        """\n        Recuperar memórias via busca semântica (FAISS) ou keyword fallback.\n        Retorna: List[Dict] com similarity, importance, etc.\n        """\n        # FIXED v3.68: Thread-safe with lock\n        if isinstance(limit, bool)',
        'def retrieve(self, query: str, limit: int = 5) -> List[Dict]:\n        """\n        Recuperar memórias via busca semântica (FAISS) ou keyword fallback.\n        Retorna: List[Dict] com similarity, importance, etc.\n        """\n        # FIXED v3.68: Thread-safe with lock\n        if False',
        tests=MEMORY_SQL,
    ),
    Mutation(
        "episodic_search_rejects_boolean_and_non_integer_limit",
        "core/cognitivo/episodic_memory.py",
        '"""Buscar episódios"""\n        if isinstance(limit, bool) or not isinstance(limit, int):\n            raise TypeError("limit must be an integer")',
        '"""Buscar episódios"""\n        if False:\n            raise TypeError("limit must be an integer")',
        tests=EPISODIC_SEARCH_LIMIT,
    ),
    Mutation(
        "episodic_search_rejects_negative_limit",
        "core/cognitivo/episodic_memory.py",
        '"""Buscar episódios"""\n        if isinstance(limit, bool) or not isinstance(limit, int):\n            raise TypeError("limit must be an integer")\n        if limit < 0:\n            raise ValueError("limit must be non-negative")',
        '"""Buscar episódios"""\n        if isinstance(limit, bool) or not isinstance(limit, int):\n            raise TypeError("limit must be an integer")\n        if False:\n            raise ValueError("limit must be non-negative")',
        tests=EPISODIC_SEARCH_LIMIT,
    ),
    Mutation(
        "episodic_search_zero_limit_skips_database",
        "core/cognitivo/episodic_memory.py",
        '"""Buscar episódios"""\n        if isinstance(limit, bool) or not isinstance(limit, int):\n            raise TypeError("limit must be an integer")\n        if limit < 0:\n            raise ValueError("limit must be non-negative")\n        if limit == 0:\n            return []',
        '"""Buscar episódios"""\n        if isinstance(limit, bool) or not isinstance(limit, int):\n            raise TypeError("limit must be an integer")\n        if limit < 0:\n            raise ValueError("limit must be non-negative")\n        if False:\n            return []',
        tests=EPISODIC_SEARCH_LIMIT,
    ),
    Mutation(
        "knowledge_graph_fallback_over_budget_hops_to_zero",
        "core/constitutional_brain.py",
        '            hops = len(path) - 1\n            if hops > max_hops:\n                return QueryResult([], [], "", 0.0, hops)',
        '            hops = len(path) - 1\n            if hops > max_hops:\n                return QueryResult([], [], "", 0.0, 0)',
        tests=("test_knowledge_graph_hops_contract.py",),
    ),
    Mutation(
        "episodic_search_include_current_open_defaults_off",
        "core/cognitivo/episodic_memory.py",
        "include_current_open: bool = False",
        "include_current_open: bool = True",
        tests=(
            "test_episodic_b2b_open_current_contract.py",
            "test_episodic_like_literal_contract.py",
        ),
    ),
    Mutation(
        "episodic_search_include_current_open_can_append",
        "core/cognitivo/episodic_memory.py",
        "        if include_current_open is not True:\n            return found",
        "        if True:\n            return found",
        tests=("test_episodic_b2b_open_current_contract.py",),
    ),
    Mutation(
        "queue_export_snapshot_flag_exact_bool",
        "core/deferred_task_queue.py",
        "        \"\"\"Exporta somente tarefas pendentes; nenhum processamento é disparado.\"\"\"\n"
        "        if type(as_json) is not bool:\n"
        "            raise TypeError(\"as_json deve ser bool\")\n"
        "        with self._lock:",
        "        \"\"\"Exporta somente tarefas pendentes; nenhum processamento é disparado.\"\"\"\n"
        "        with self._lock:",
        tests=DEFERRED_SNAPSHOT_FLAG,
    ),
    Mutation(
        "queue_restore_snapshot_flag_exact_bool",
        "core/deferred_task_queue.py",
        "        \"\"\"Valida o snapshot inteiro e restaura-o atomicamente, sem invalidar tarefas em voo.\"\"\"\n"
        "        if type(replace) is not bool:\n"
        "            raise TypeError(\"replace deve ser bool\")\n"
        "        payload = copy.deepcopy(self._decode_snapshot(snapshot))",
        "        \"\"\"Valida o snapshot inteiro e restaura-o atomicamente, sem invalidar tarefas em voo.\"\"\"\n"
        "        payload = copy.deepcopy(self._decode_snapshot(snapshot))",
        tests=DEFERRED_SNAPSHOT_FLAG,
    ),
    Mutation(
        "temporal_export_snapshot_flag_exact_bool",
        "core/temporal_facts.py",
        "    def export_snapshot(self, as_json: bool = False) -> Union[Dict[str, Any], str]:\n"
        "        if type(as_json) is not bool:\n"
        "            raise TypeError(\"as_json deve ser bool\")\n"
        "        with self._lock:",
        "    def export_snapshot(self, as_json: bool = False) -> Union[Dict[str, Any], str]:\n"
        "        with self._lock:",
        tests=TEMPORAL_SNAPSHOT_FLAG,
    ),
    Mutation(
        "vita_recovery_export_flag_exact_bool",
        "vita/nexus_constitutional_bridge_v3.py",
        "        \"\"\"Exporta um snapshot versionado para consumidores externos de observabilidade.\"\"\"\n"
        "        if type(as_json) is not bool:\n"
        "            raise TypeError(\"as_json deve ser bool\")\n"
        "        payload = {",
        "        \"\"\"Exporta um snapshot versionado para consumidores externos de observabilidade.\"\"\"\n"
        "        payload = {",
        tests=RECOVERY_EXPORT_FLAG,
    ),
    Mutation(
        "episodic_search_include_current_open_exact_bool",
        "core/cognitivo/episodic_memory.py",
        "        if type(include_current_open) is not bool:\n"
        "            raise TypeError(\"include_current_open must be bool\")\n"
        "        if not isinstance(status, str):",
        "        if not isinstance(status, str):",
        tests=EPISODIC_OPEN_FLAG,
    ),
    Mutation(
        "episodic_search_status_must_be_str",
        "core/cognitivo/episodic_memory.py",
        "        if not isinstance(status, str):\n"
        "            raise TypeError(\"status must be str\")\n"
        "        if query is not None and not isinstance(query, str):",
        "        if query is not None and not isinstance(query, str):",
        tests=EPISODIC_STATUS_TYPE,
    ),
    Mutation(
        "il_consolidate_pattern_flag_exact_bool",
        "core/cognitivo/incremental_learner.py",
        "        if type(run_pattern_detection) is not bool:\n"
        "            raise TypeError(\"run_pattern_detection must be bool\")\n"
        "        if type(run_decay) is not bool:",
        "        if type(run_decay) is not bool:",
        tests=INCREMENTAL_FLAG,
    ),
    Mutation(
        "il_consolidate_decay_flag_exact_bool",
        "core/cognitivo/incremental_learner.py",
        "        if type(run_decay) is not bool:\n"
        "            raise TypeError(\"run_decay must be bool\")\n"
        "        start_time = time.time()",
        "        start_time = time.time()",
        tests=INCREMENTAL_FLAG,
    ),
]


def run_tests(workdir: Path, tests: tuple[str, ...]) -> tuple[int, str]:
    try:
        completed = subprocess.run(
            [sys.executable, "-m", "unittest", *tests],
            cwd=workdir,
            env={**os.environ, "PYTHONPATH": str(workdir), "PYTHONDONTWRITEBYTECODE": "1"},
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            timeout=TIMEOUT_SECONDS,
        )
    except subprocess.TimeoutExpired:
        return 124, f"timeout após {TIMEOUT_SECONDS}s (mutante considerado morto)"
    return completed.returncode, completed.stdout[-3000:]


def main() -> int:
    results = []
    with tempfile.TemporaryDirectory(prefix="nexus-mutation-") as scratch:
        workdir = Path(scratch) / "repo"
        shutil.copytree(ROOT, workdir, ignore=COPY_IGNORE)
        for tests in dict.fromkeys(mutation.tests for mutation in MUTATIONS):
            code, output = run_tests(workdir, tests)
            if code != 0:
                raise SystemExit(f"Baseline failed before mutation ({', '.join(tests)}):\n{output}")
        for mutation in MUTATIONS:
            target = workdir / mutation.target
            original = target.read_text(encoding="utf-8")
            matches = original.count(mutation.needle)
            if matches != 1:
                results.append({"name": mutation.name, "target": mutation.target, "status": "not_applied", "matches": matches})
                continue
            target.write_text(original.replace(mutation.needle, mutation.replacement, 1), encoding="utf-8")
            started = time.time()
            try:
                code, output = run_tests(workdir, mutation.tests)
            finally:
                target.write_text(original, encoding="utf-8")
            results.append({
                "name": mutation.name,
                "target": mutation.target,
                "tests": list(mutation.tests),
                "status": "killed" if code != 0 else "survived",
                "exit_code": code,
                "duration_seconds": round(time.time() - started, 3),
                "output_tail": output,
            })
    killed = sum(item.get("status") == "killed" for item in results)
    survived = sum(item.get("status") == "survived" for item in results)
    not_applied = sum(item.get("status") == "not_applied" for item in results)
    applicable = killed + survived
    score = round(100 * killed / applicable, 2) if applicable else 0.0
    report = {
        "tool": "nexus-targeted-mutation",
        "isolated_copy": True,
        "tests": sorted({test for mutation in MUTATIONS for test in mutation.tests}),
        "mutations": results,
        "summary": {
            "declared": len(MUTATIONS),
            "applicable": applicable,
            "killed": killed,
            "survived": survived,
            "not_applied": not_applied,
            "score_percent": score,
        },
    }
    REPORT.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(report["summary"], ensure_ascii=False))
    for item in results:
        if item["status"] != "killed":
            print(f"  {item['status']}: {item['name']} ({item['target']})", file=sys.stderr)
    return 0 if applicable == len(MUTATIONS) and survived == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
