"""Mutation testing direcionado para capacidades extraídas em core/cognitivo/.

Catálogo separado de tools/targeted_mutation.py (arquivo no escopo do Axis e
alterado por PRs abertas). Reutiliza a mesma maquinaria (cópia temporária,
árvore de trabalho intocada) e grava cognitivo_mutation_report.json.
Exit 0 só se todo mutante declarado for aplicável e morto.
"""
from __future__ import annotations

import ast
import concurrent.futures
import hashlib
import json
import os
import queue
import re
import shutil
import sys
import tempfile
import time
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from tools.targeted_mutation import COPY_IGNORE, Mutation, run_tests  # noqa: E402

REPORT = ROOT / "cognitivo_mutation_report.json"
OUTPUT_TRANSCRIPT_MAX_BYTES = 16_384
EPISODIC = "core/cognitivo/episodic_memory.py"
EXTRACTION = ("test_episodic_memory_extraction_contract.py",)
LIMITS = ("test_episodic_memory_search_limits_contract.py", "test_episodic_memory_extraction_contract.py")
LIKE_LITERAL = ("test_episodic_like_literal_contract.py",)
STATS = ("test_episodic_memory_statistics_contract.py", "test_episodic_memory_extraction_contract.py")
PREDICTIVE = "core/cognitivo/predictive_coding.py"
POMDP = ("test_predictive_coding_extraction_contract.py", "test_pomdp_belief_filter_contract.py")
PC_EXTRACTION = ("test_predictive_coding_extraction_contract.py",)
PC_LEVEL = ("test_predictive_level_weight_contract.py",)
MCTS = "core/cognitivo/mcts_planner.py"
MCTS_INPUT = ("test_mcts_planner_input_contract.py", "test_mcts_planner_extraction_contract.py",
              "test_mcts_available_actions_contract.py")
MCTS_TESTS = ("test_mcts_planner_extraction_contract.py", "test_mcts_action_contract.py")
_GUARD = '"""Buscar episódios"""\n        if isinstance(limit, bool) or not isinstance(limit, int):\n            raise TypeError("limit must be an integer")'

CAUSAL = "core/cognitivo/causal_world_model.py"
BRAIN = "core/constitutional_brain.py"
RT_TESTS = ("test_router_fail_closed_contract.py", "test_central_router_contract.py")
BS_TESTS = ("test_router_budget_swarm_contract.py", "test_router_fail_closed_contract.py", "test_router_review_addendum_contract.py", "test_central_router_contract.py")
RV_TESTS = ("test_router_review_addendum_contract.py", "test_router_fail_closed_contract.py", "test_central_router_contract.py")
COUNTERFACTUAL = "core/cognitivo/counterfactual.py"
EFFECTS = "core/cognitivo/action_effects.py"
R1_TESTS = ("test_action_effects_contract.py",)
R2_TESTS = ("test_futures_ranking_contract.py",)
R3_TESTS = ("test_causal_extraction_contract.py",)
R4_TESTS = ("test_scm_intervention_contract.py", "test_scm_schema_contract.py")
SR_TESTS = ("test_scm_review_addendum_contract.py",)
SC_TESTS = ("test_scm_schema_contract.py", "test_scm_intervention_contract.py")
SC3R_TESTS = ("test_scm_outside_table_contract.py", "test_scm_schema_contract.py")
CF_TESTS = ("test_counterfactual_extraction_contract.py", "test_counterfactual_contract.py",
            "test_counterfactual_gap3_contract.py",
            "test_counterfactual_gap4_contract.py",
            "test_counterfactual_planner_contract.py",
            "test_counterfactual_dox_contract.py")
SCM_CF = "core/cognitivo/scm_counterfactual.py"
SCM_CF_TESTS = (
    "test_scm_counterfactual_contract.py",
    "test_scm_counterfactual_review_contract.py",
    "test_scm_counterfactual_second_review_contract.py",
)
DC = "core/cognitivo/decision_cycle.py"
DC_TESTS = ("test_decision_cycle_contract.py", "test_decision_cycle_review_contract.py")
VK_TESTS = ("test_red_pr156_veto_names.py", "test_veto_key_precedence_contract.py",
            "test_scm_counterfactual_second_review_contract.py", "test_decision_cycle_review_contract.py")
VK2_TESTS = VK_TESTS + ("test_red_pr157_pearl.py",)
VK_MCTS_NON_STR_TESTS = VK2_TESTS + ("test_mcts_non_str_veto_candidate_contract.py",)
CAUSAL_TESTS = ("test_causal_world_model_extraction_contract.py",)

MCTS_QUALITY = ("test_mcts_planner_quality_contract.py",)
MW_TESTS = ("test_mcts_world_effects_contract.py",)
IJ_TESTS = ("test_mcts_prompt_injection_contract.py",)
P1B_TESTS = ("test_mcts_p1b_contract.py",)
P1C_TESTS = ("test_mcts_p1c_contract.py", "test_mcts_compare_veto_contract.py", "test_mcts_p1c_veto_key_errata_contract.py")
ER_TESTS = ("test_mcts_expected_reward_contract.py",)

PC_LEARNING = ("test_predictive_learning_contract.py",)

RETRIEVAL = ("test_episodic_retrieval_contract.py",)
WM = "core/cognitivo/working_memory.py"
WM_TESTS = ("test_working_memory_contract.py",)
ATT = "core/cognitivo/attention.py"
AT_TESTS = ("test_attention_contract.py",)
IL = "core/cognitivo/incremental_learner.py"
IL_TESTS = ("test_incremental_learner_contract.py",)
IL_IDEM_TESTS = ("test_incremental_learner_contract.py", "test_incremental_consolidate_contract.py")
EF = "core/cognitivo/episodic_future_thinking.py"
EF_TESTS = ("test_episodic_future_thinking_contract.py",)
MS = "core/cognitivo/mental_simulation.py"
MS_TESTS = ("test_mental_simulation_contract.py", "test_mental_simulation_goal_credit.py")
AR = "core/cognitivo/analogical_reasoning.py"
AR_TESTS = ("test_analogical_reasoning_contract.py",)
CM = "core/cognitivo/contextual_memory.py"
CM_TESTS = ("test_contextual_memory_contract.py",)
EW = "core/cognitivo/emotional_memory_weighting.py"
EW_TESTS = ("test_emotional_memory_weighting_contract.py",)
SN = "core/cognitivo/semantic_networks.py"
SN_TESTS = ("test_semantic_networks_contract.py",)
SN_FU_TESTS = SN_TESTS + ("test_semantic_networks_followup_contract.py",)
TR = "core/cognitivo/temporal_reasoning.py"
TR_TESTS = ("test_temporal_reasoning_contract.py",)

MUTATIONS = [
    Mutation("episodic_fts_ranks_by_bm25", EPISODIC, "ORDER BY bm25(episodic_fts), m.start_timestamp DESC",
             "ORDER BY m.start_timestamp DESC", tests=RETRIEVAL),
    Mutation("episodic_fts_backfills_legacy_rows", EPISODIC, "WHERE episode_id NOT IN (SELECT episode_id FROM episodic_fts)",
             "WHERE 0", tests=RETRIEVAL),
    Mutation("episodic_fts_indexes_new_episode", EPISODIC, "            if self._fts_enabled:\n                cursor.execute(",
             "            if False:\n                cursor.execute(", tests=RETRIEVAL),
    Mutation("episodic_like_fallback_keeps_substrings", EPISODIC, "        if len(rows) < limit:", "        if False:",
             tests=RETRIEVAL),
    Mutation("episodic_search_rejects_non_string_query", EPISODIC,
             'if query is not None and not isinstance(query, str):\n            raise TypeError("query must be a string")',
             'if False:\n            raise TypeError("query must be a string")', tests=LIKE_LITERAL),
    Mutation("episodic_search_rejects_empty_query", EPISODIC,
             'if query == "":\n            raise ValueError("query must be non-empty")',
             'if False:\n            raise ValueError("query must be non-empty")', tests=LIKE_LITERAL),
    Mutation("episodic_search_validates_query_before_zero_limit", EPISODIC,
             'if query == "":\n            raise ValueError("query must be non-empty")',
             'if query == "" and limit != 0:\n            raise ValueError("query must be non-empty")',
             tests=LIKE_LITERAL),
    Mutation("episodic_search_backslash_query_skips_fts", EPISODIC,
             'terms = [] if "\\\\" in query else re.findall(r"\\w+", query)',
             'terms = re.findall(r"\\w+", query)', tests=LIKE_LITERAL),
    Mutation("predictive_level0_uses_learned_argmax", PREDICTIVE,
             "max(self._sensory_distribution.items(), key=lambda item: item[1])",
             "min(self._sensory_distribution.items(), key=lambda item: item[1])", tests=PC_LEARNING),
    Mutation("predictive_cycle_learns_observation", PREDICTIVE,
             '        self._learn_sensory(observation.get("sensory", "input"))\n', "", tests=PC_LEARNING),
    Mutation("predictive_warmup_sample_mean", PREDICTIVE,
             "alpha = max(self.learning_rates[0], 1.0 / self._sensory_observations)",
             "alpha = self.learning_rates[0]", tests=PC_LEARNING),
    Mutation("predictive_decays_previous_mass", PREDICTIVE,
             "self._sensory_distribution[symbol] *= 1.0 - alpha", "pass", tests=PC_LEARNING),
    Mutation("mcts_copies_caller_action_list", MCTS,
             "untried_actions=list(allowed) if allowed is not None else (",
             "untried_actions=allowed if allowed is not None else (", tests=MCTS_QUALITY),
    Mutation("mcts_rejects_text_actions_container", MCTS,
             'if isinstance(available_actions, (str, bytes, bytearray)):\n            raise TypeError("available_actions must be an iterable of action names, not text")',
             'if False:\n            raise TypeError("available_actions must be an iterable of action names, not text")',
             tests=MCTS_INPUT),
    Mutation("mcts_filters_non_string_actions", MCTS,
             "allowed = [action for action in action_iterator if isinstance(action, str)]",
             "allowed = list(action_iterator)", tests=MCTS_INPUT),
    Mutation("mcts_reports_non_iterable_actions", MCTS,
             'raise TypeError("available_actions must be iterable") from exc',
             "raise", tests=MCTS_INPUT),
    Mutation("mcts_available_actions_every_depth", MCTS,
             "all_actions = (list(self._plan_actions) if self._plan_actions is not None",
             "all_actions = (list(self._plan_actions) if False", tests=MCTS_QUALITY),
    Mutation("mcts_prefix_competes_for_best_plan", MCTS,
             "        if depth > 0:  # prefixo", "        if False:  # prefixo", tests=MCTS_QUALITY),
    Mutation("mcts_returns_best_found_sequence", MCTS,
             "best_sequence = (self._best_found[1][prefix:] if self._best_found is not None",
             "best_sequence = (self._best_found[1][prefix:] if False", tests=MCTS_QUALITY),
    Mutation("mcts_keeps_strictly_better_found", MCTS,
             "if self._best_found is None or reward > self._best_found[0]:",
             "if True:", tests=MCTS_QUALITY),
    Mutation("episodic_search_rejects_boolean_and_non_integer_limit", EPISODIC, _GUARD,
             '"""Buscar episódios"""\n        if False:\n            raise TypeError("limit must be an integer")', tests=LIMITS),
    Mutation("episodic_search_rejects_negative_limit", EPISODIC,
             'if limit < 0:\n            raise ValueError("limit must be non-negative")',
             'if False:\n            raise ValueError("limit must be non-negative")', tests=LIMITS),
    Mutation("episodic_search_zero_limit_skips_database", EPISODIC,
             "if limit == 0:\n            return []", "if False:\n            return []", tests=LIMITS),
    Mutation("episodic_close_counter", EPISODIC,
             "self.episodes_closed += 1", "self.episodes_closed += 2", tests=STATS),
    Mutation("episodic_close_status", EPISODIC,
             "SET end_timestamp = ?, status = 'closed'", "SET end_timestamp = ?, status = 'open'", tests=STATS),
    Mutation("episodic_avg_importance", EPISODIC,
             'cursor.execute("SELECT AVG(importance) FROM episodic_memories")',
             'cursor.execute("SELECT MAX(importance) FROM episodic_memories")', tests=STATS),
    Mutation("episodic_module_pulls_monolith", EPISODIC,
             "import sqlite3\n", "import sqlite3\nimport core.constitutional_brain  # noqa: F401\n", tests=EXTRACTION),
    Mutation("monolith_stops_reexporting", "core/constitutional_brain.py",
             "from core.cognitivo.episodic_memory import Episode, RealEpisodicMemory",
             "from core.cognitivo.episodic_memory import Episode as _E, RealEpisodicMemory as _R\n"
             "class RealEpisodicMemory(_R):\n    pass\nEpisode = _E",
             tests=EXTRACTION),
    Mutation("predictive_empty_states_accepted", PREDICTIVE,
             "if not is_sequence(states) or len(states) == 0:",
             "if not is_sequence(states):", tests=POMDP),
    Mutation("predictive_prior_normalization", PREDICTIVE,
             'if abs(math.fsum(prior_values) - 1.0) > tolerance:\n            raise ValueError("prior must be normalized to 1")',
             'if False:\n            raise ValueError("prior must be normalized to 1")', tests=POMDP),
    Mutation("predictive_zero_evidence_accepted", PREDICTIVE,
             "if not math.isfinite(log_evidence):", "if False:", tests=POMDP),
    Mutation("predictive_posterior_normalization", PREDICTIVE,
             "math.exp(log_weight - log_evidence)", "math.exp(log_weight)", tests=POMDP),
    Mutation("predictive_likelihood_length", PREDICTIVE,
             "if not is_sequence(observation_likelihoods) or len(observation_likelihoods) != state_count:",
             "if not is_sequence(observation_likelihoods):", tests=POMDP),
    Mutation("predictive_module_pulls_monolith", PREDICTIVE,
             "import math\n", "import math\nimport core.constitutional_brain  # noqa: F401\n", tests=PC_EXTRACTION),
    Mutation("predictive_level_type_unchecked", PREDICTIVE,
             'if type(level) is not int:\n            raise TypeError("prediction level must be an int")',
             'if False:\n            raise TypeError("prediction level must be an int")', tests=PC_LEVEL),
    Mutation("predictive_level_bucket_unchecked", PREDICTIVE,
             'if level < 0 or level >= self.num_levels or level not in self.predictions:\n'
             '            raise ValueError("prediction level must be a hierarchical level")',
             'if False:\n            raise ValueError("prediction level must be a hierarchical level")',
             tests=PC_LEVEL),
    Mutation("predictive_context_type_unchecked", PREDICTIVE,
             'if type(context) is not dict:\n            raise TypeError("prediction context must be a dict")',
             'if False:\n            raise TypeError("prediction context must be a dict")', tests=PC_LEVEL),
    Mutation("predictive_weight_type_unchecked", PREDICTIVE,
             'if isinstance(attention_weight, bool) or not isinstance(attention_weight, Real):\n'
             '            raise TypeError("attention_weight must be a real number")',
             'if False:\n            raise TypeError("attention_weight must be a real number")',
             tests=PC_LEVEL),
    Mutation("predictive_weight_range_unchecked", PREDICTIVE,
             'if attention_weight < 0 or attention_weight > 1:\n'
             '            raise ValueError("attention_weight must be a finite real in [0, 1]")',
             'if False:\n            raise ValueError("attention_weight must be a finite real in [0, 1]")',
             tests=PC_LEVEL),
    Mutation("predictive_weight_finite_unchecked", PREDICTIVE,
             'if not math.isfinite(weight):\n'
             '            raise ValueError("attention_weight must be a finite real in [0, 1]")',
             'if False:\n            raise ValueError("attention_weight must be a finite real in [0, 1]")',
             tests=PC_LEVEL),
    Mutation("monolith_stops_reexporting_predictive", "core/constitutional_brain.py",
             "from core.cognitivo.predictive_coding import Prediction, PredictionError, RealPredictiveCodingSystem",
             "from core.cognitivo.predictive_coding import Prediction, PredictionError, RealPredictiveCodingSystem as _R\n"
             "class RealPredictiveCodingSystem(_R):\n    pass",
             tests=PC_EXTRACTION),
    Mutation("mcts_exploration_term_dropped", MCTS,
             "exploration = exploration_constant * math.sqrt(", "exploration = 0.0 * math.sqrt(", tests=MCTS_TESTS),
    Mutation("mw_world_evaluation_off", MCTS, "return self._evaluate_world(state)",
             "pass", tests=MW_TESTS),
    Mutation("mw_scale_wrong", MCTS, "utility / 3.0", "utility / 4.0", tests=MW_TESTS),
    Mutation("mw_unknown_status_scores_high", MCTS,
             'STATUS_UTILITY.get(simulated.verified_status, 0)',
             'STATUS_UTILITY.get(simulated.verified_status, 3)', tests=MW_TESTS),
    Mutation("mw_reads_wrong_world_key", MCTS, "simulated.verified_status", 'simulated.verified_state.get("alert_level")',
             tests=MW_TESTS),
    Mutation("mw_cache_never_reset", MCTS,
             "            self._best_found = None\n            self._world_rewards = {}",
             "            self._best_found = None\n            pass", tests=MW_TESTS),
    Mutation("mw_cache_key_by_length", MCTS, 'steps = tuple(state.get("steps_taken", []))',
             'steps = (len(state.get("steps_taken", [])),)', tests=MW_TESTS),
    Mutation("mw_tie_prefers_longer", MCTS,
             "return (outside, len(steps), tuple(str(action) for action in steps))",
             "return (outside, -len(steps), tuple(str(action) for action in steps))", tests=MW_TESTS),  # P1b: re-ancorado
    Mutation("mw_tie_applies_without_model", MCTS,
             "reward == self._best_found[0] and self._uses_world_effects():",
             "reward == self._best_found[0]:", tests=MW_TESTS + MCTS_TESTS + MCTS_QUALITY + MCTS_INPUT),
    Mutation("mw_unmodeled_ignored", MCTS, "if any(self._is_unmodeled(a) for a in best_sequence):",
             "if False:", tests=MW_TESTS),
    Mutation("mw_unmodeled_requires_all", MCTS, "if any(self._is_unmodeled(a) for a in best_sequence):",
             "if all(self._is_unmodeled(a) for a in best_sequence):", tests=MW_TESTS),
    Mutation("mw_unmodeled_ignores_warnings", MCTS,
             "return not is_modeled(action)",
             "return False", tests=MW_TESTS),  # P1b: re-ancorado (o critério agora é estrutural)
    Mutation("mw_unmodeled_ignores_table", MCTS, "return action not in self._action_effects",
             "return False", tests=MW_TESTS),
    Mutation("mw_world_forced_without_simulate", MCTS,
             'callable(getattr(self.world_model, "simulate", None))', "True", tests=MW_TESTS),
    Mutation("er_reward_from_best_child", MCTS,
             "        if self._uses_world_effects():\n            # Modo mundo: a recompensa da sequência",
             "        if False:\n            # Modo mundo: a recompensa da sequência", tests=ER_TESTS),
    Mutation("er_empty_sequence_scored", MCTS, "                if best_sequence else 0.0",
             "                if True else 0.0", tests=ER_TESTS),
    Mutation("er_scores_only_first_action", MCTS, '"steps_taken": list(initial_state.get("steps_taken", [])) + best_sequence})',
             '"steps_taken": list(initial_state.get("steps_taken", [])) + best_sequence[:1]})', tests=ER_TESTS),
    Mutation("er_ignores_initial_steps", MCTS, 'self._evaluate_world({"steps_taken": list(initial_state.get("steps_taken", [])) + best_sequence})',
             'self._evaluate_world({"steps_taken": best_sequence})', tests=ER_TESTS),
    Mutation("er_world_reward_applies_without_model", MCTS,
             "        if self._uses_world_effects():\n            # Modo mundo: a recompensa da sequência",
             "        if True:\n            # Modo mundo: a recompensa da sequência",
             tests=ER_TESTS + MCTS_TESTS + MCTS_QUALITY + MCTS_INPUT),
    Mutation("er_success_from_best_child", MCTS, "success_probability = round(min(1.0, expected_reward * 1.1), 4)",
             "success_probability = round(min(1.0, (best_child.avg_reward if best_child else 0.0) * 1.1), 4)",
             tests=ER_TESTS),
    Mutation("er_success_without_cap", MCTS, "success_probability = round(min(1.0, expected_reward * 1.1), 4)",
             "success_probability = round(expected_reward * 1.1, 4)", tests=ER_TESTS),
    Mutation("mcts_backprop_skips_reward", MCTS,
             "current.total_reward += reward", "current.total_reward += 0.0", tests=MCTS_TESTS),
    Mutation("mcts_depth_limit_off_by_one", MCTS,
             "if depth >= self.max_depth:", "if depth > self.max_depth:",
             tests=MCTS_TESTS + MCTS_QUALITY),
    Mutation("mcts_best_child_by_min_reward", MCTS,
             "best_child = max(root.children, key=lambda c: c.avg_reward)",
             "best_child = min(root.children, key=lambda c: c.avg_reward)", tests=MCTS_TESTS),
    Mutation("mcts_module_pulls_monolith", MCTS,
             "import copy\n", "import copy\nimport core.constitutional_brain  # noqa: F401\n",
             tests=("test_mcts_planner_extraction_contract.py",)),
    Mutation("mcts_guard_exploration_type", MCTS,
             'if isinstance(exploration_constant, bool) or not isinstance(exploration_constant, Real):',
             'if False:', tests=MCTS_INPUT),
    Mutation("mcts_guard_exploration_bool", MCTS,
             'if isinstance(exploration_constant, bool) or not',
             'if not', tests=MCTS_INPUT),
    Mutation("mcts_guard_exploration_finite", MCTS,
             'if not math.isfinite(exploration_constant):',
             'if False:', tests=MCTS_INPUT),
    Mutation("mcts_guard_depth_type", MCTS,
             'if isinstance(max_depth, bool) or not isinstance(max_depth, int):',
             'if False:', tests=MCTS_INPUT),
    Mutation("mcts_guard_depth_bool", MCTS,
             'if isinstance(max_depth, bool) or not isinstance(max_depth, int):',
             'if not isinstance(max_depth, int):', tests=MCTS_INPUT),
    Mutation("mcts_guard_depth_positive", MCTS,
             'if max_depth <= 0:',
             'if max_depth < 0:', tests=MCTS_INPUT),
    Mutation("mcts_guard_goal_none", MCTS,
             'if goal is None:\n            raise ValueError',
             'if False:\n            raise ValueError', tests=MCTS_INPUT),
    Mutation("mcts_guard_goal_type", MCTS,
             'if not isinstance(goal, str):',
             'if False:', tests=MCTS_INPUT),
    Mutation("mcts_guard_iterations_type", MCTS,
             'if isinstance(max_iterations, bool) or not isinstance(max_iterations, int):',
             'if False:', tests=MCTS_INPUT),
    Mutation("mcts_guard_iterations_bool", MCTS,
             'if isinstance(max_iterations, bool) or not isinstance(max_iterations, int):',
             'if not isinstance(max_iterations, int):', tests=MCTS_INPUT),
    Mutation("mcts_guard_iterations_negative", MCTS,
             'if max_iterations < 0:',
             'if max_iterations < -1:', tests=MCTS_INPUT),
    Mutation("mcts_guard_iterations_zero_allowed", MCTS,
             'if max_iterations < 0:',
             'if max_iterations <= 0:', tests=MCTS_INPUT),
    Mutation("mcts_guard_exploration_negative", MCTS,
             'if exploration_constant < 0:', 'if exploration_constant < -1:', tests=MCTS_INPUT),
    Mutation("mcts_guard_exploration_zero_allowed", MCTS,
             'if exploration_constant < 0:', 'if exploration_constant <= 0:', tests=MCTS_INPUT),
    Mutation("causal_lazy_cause_group", CAUSAL, r"r'(.+?)\s+causes?\s+(.+)'", r"r'(.+)\s+causes?\s+(.+)'",
             tests=CAUSAL_TESTS),
    Mutation("causal_case_sensitive", CAUSAL, "_F = re.IGNORECASE", "_F = 0", tests=CAUSAL_TESTS),
    Mutation("causal_confidence", CAUSAL, '"direct_cause", 0.9', '"direct_cause", 0.8', tests=CAUSAL_TESTS),
    Mutation("causal_counter_not_incremented", CAUSAL, "self.relations_extracted += 1", "pass",
             tests=CAUSAL_TESTS),
    Mutation("causal_graph_not_updated", CAUSAL, 'self.causal_graph["adjacency"][cause].add(effect)', "pass",
             tests=CAUSAL_TESTS),
    Mutation("world_patch_not_secure", EFFECTS, '"low", "system_status": "secure"}},\n    "IGNORE',
             '"low", "system_status": "stable_"}},\n    "IGNORE', tests=CAUSAL_TESTS),
    Mutation("world_ignore_alert_noop", EFFECTS, '"world": {"alert_level": "critical", "system_status": "compromised"}',
             '"world": {}', tests=CAUSAL_TESTS),
    Mutation("r1_unknown_action_silent", CAUSAL, 'warnings.append(f"unknown action: {action!r}")', "pass",
             tests=R1_TESTS),
    Mutation("r1_unknown_action_applies_nothing_but_breaks", CAUSAL,
             "            if not applied:\n                warnings.append(f\"unknown action: {action!r}\")\n",
             "            if not applied:\n                warnings.append(f\"unknown action: {action!r}\")\n                break\n",
             tests=R1_TESTS),
    Mutation("r1_planner_shares_mutable_table", EFFECTS, "dict(entry[\"metrics\"])", "entry[\"metrics\"]",
             tests=R1_TESTS),
    Mutation("r1_rollback_noop", EFFECTS,
             '"world": {"security_patch_applied": False, "alert_level": "medium", "system_status": "stable"}',
             '"world": {}', tests=R1_TESTS),
    Mutation("r1_delta_changed", EFFECTS, '"SHUTDOWN_SERVICE": {"metrics": {"security": +0.8',
             '"SHUTDOWN_SERVICE": {"metrics": {"security": +0.7', tests=R1_TESTS),
    Mutation("world_shallow_copy_mutates_state", CAUSAL, "copy.deepcopy(self.current_state)",
             "self.current_state", tests=CAUSAL_TESTS),
    Mutation("world_compare_picks_min", CAUSAL, "best_idx = max(", "best_idx = min(", tests=CAUSAL_TESTS),
    Mutation("r2_secure_equals_stable", CAUSAL, '{"secure": 3, "stable": 2,', '{"secure": 2, "stable": 2,',
             tests=R2_TESTS),
    Mutation("r2_vulnerable_equals_compromised", CAUSAL, '"vulnerable": 1,\n', '"vulnerable": 0,\n', tests=R2_TESTS),
    Mutation("r2_unknown_status_ranks_high", CAUSAL, 'verified_status, -1)', 'verified_status, 9)',
             tests=R2_TESTS),
    Mutation("r3_negation_ignored", CAUSAL, "            if not first or not second or _negated(text[:match.start(2)], first, kind):",
             "            if not first or not second:", tests=R3_TESTS),
    Mutation("r3_negation_window_empty", CAUSAL, "window = words[-6:-1] if", "window = words[-1:-1] if",
             tests=R3_TESTS),
    Mutation("r3_nt_contraction_missed", CAUSAL, ' or w.endswith("n\'t")', "", tests=R3_TESTS),
    Mutation("r3_noun_cause_allowed", CAUSAL, 'return bool(last) and last[-1] in _DETERMINERS', "return False",
             tests=R3_TESTS),
    Mutation("r3_because_forward", CAUSAL, 'because\\s+(.+)", _F), "backward_cause", 0.8, True)',
             'because\\s+(.+)", _F), "backward_cause", 0.8, False)', tests=R3_TESTS),
    Mutation("r3_because_of_after_because", CAUSAL,
             '    (re.compile(r"(.+?)\\s+because\\s+of\\s+(.+)", _F), "backward_cause", 0.8, True),\n',
             "", tests=R3_TESTS),
    Mutation("r3_multiple_relations", CAUSAL, "            self.causal_graph[\"adjacency\"][cause].add(effect)\n            break\n",
             "            self.causal_graph[\"adjacency\"][cause].add(effect)\n", tests=R3_TESTS + CAUSAL_TESTS),
    Mutation("r3_negation_continues_search", CAUSAL, "_negated(text[:match.start(2)], first, kind):\n                break\n",
             "_negated(text[:match.start(2)], first, kind):\n                continue\n", tests=R3_TESTS),
    Mutation("c4_do_ignored", CAUSAL, "            if declared:\n                state.state.update(declared)\n                verified.update(declared)\n                applied = True\n",
             "", tests=R4_TESTS),
    Mutation("c4_do_skips_split", CAUSAL, "        if len(parts) != 2:\n            continue",
             "        if True:\n            continue", tests=R4_TESTS),
    Mutation("c4_table_skipped_when_do", CAUSAL, "            if entry is not None:\n                state.state.update(entry[\"world\"])\n                verified.update(entry[\"world\"])\n                applied = True\n",
             "            if entry is not None and not self._do(action):\n                state.state.update(entry[\"world\"])\n                verified.update(entry[\"world\"])\n                applied = True\n",
             tests=R4_TESTS + R1_TESTS),
    Mutation("c4_warns_even_when_do", CAUSAL, "            if not applied:\n                warnings.append(f\"unknown action: {action!r}\")",
             "            if entry is None:\n                warnings.append(f\"unknown action: {action!r}\")",
             tests=R4_TESTS),
    Mutation("c4_adjacency_wrong_key", CAUSAL, "adjacency.get(action, ())",
             "adjacency.get(action.lower(), ())", tests=R4_TESTS),
    # SC1–SC8: texto livre não forja sucesso (WORLD_SCHEMA, claims não verificadas)
    Mutation("sc_claim_promotes_success", CAUSAL, 'success = verified.get("system_status") in',
             'success = state.state.get("system_status") in', tests=SC_TESTS + IJ_TESTS),
    Mutation("sc_verified_status_from_state", CAUSAL, 'verified_status=verified.get("system_status")',
             'verified_status=state.state.get("system_status")', tests=SC_TESTS),
    Mutation("sc_claim_updates_verified", CAUSAL, "                state.state.update(claims)\n",
             "                state.state.update(claims)\n                verified.update(claims)\n", tests=SC_TESTS),
    Mutation("sc_claim_not_applied_to_state", CAUSAL, "                state.state.update(claims)\n",
             "", tests=SC_TESTS),
    Mutation("sc_unknown_key_accepted", CAUSAL, "    if allowed is None:\n        return None\n",
             "    if allowed is None:\n        return (canon_key, value)\n", tests=SC_TESTS),
    Mutation("sc_unknown_value_accepted", CAUSAL, "canon_value in [v for v in allowed if isinstance(v, str)]",
             "True", tests=SC_TESTS),
    Mutation("sc_value_case_sensitive", CAUSAL, "canon_value = value.strip().lower()",
             "canon_value = value.strip()", tests=SC_TESTS),
    Mutation("sc_key_case_sensitive", CAUSAL, "canon_key = key.strip().lower()",
             "canon_key = key.strip()", tests=SC_TESTS),
    Mutation("sc_bool_unchecked", CAUSAL, "if any(isinstance(v, bool) for v in allowed) else None",
             "if True else None", tests=SC_TESTS),
    Mutation("sc_non_str_key_accepted", CAUSAL, "    if not isinstance(key, str):\n        return None\n",
             "", tests=SC_TESTS),
    Mutation("sc_text_overrides_declared", CAUSAL, "        elif pair[0] not in skip:\n",
             "        else:\n", tests=SC_TESTS),
    # SC10–SC13 (adendo da revisão do Pearl): sem vazamento, conflito determinístico, estado verificado separado
    Mutation("sr_conflict_kept_as_claim", CAUSAL, "if len(values) == 1}", "if len(values) >= 1}", tests=SR_TESTS),
    Mutation("sr_conflict_warning_dropped", CAUSAL,
             "                warnings.append(f\"conflicting causal claims: {action!r} -> {key} in {', '.join(values)}\")\n",
             "                pass\n", tests=SR_TESTS),
    Mutation("sr_conflict_warning_wrong_text", CAUSAL, "conflicting causal claims: ", "conflicting claims: ", tests=SR_TESTS),
    Mutation("sr_effects_unsorted", CAUSAL, "for effect in sorted(str(item).strip() for item in (effects or ())):",
             "for effect in list(str(item).strip() for item in (effects or ())):", tests=SR_TESTS),
    Mutation("sr_conflict_values_unsorted", CAUSAL, "conflicts = {key: sorted(values) for", "conflicts = {key: list(values) for", tests=SR_TESTS),
    Mutation("sr_verified_state_has_claims", CAUSAL, "            verified_state=verified,\n",
             "            verified_state=dict(state.state),\n", tests=SR_TESTS),
    Mutation("sr_claim_items_dropped", CAUSAL, "            claim_items=claim_items,\n", "            claim_items=[],\n", tests=SR_TESTS),
    Mutation("sr_claim_source_wrong", CAUSAL, '"source": "free_text"', '"source": "table"', tests=SR_TESTS),
    Mutation("sr_claim_confidence_invented", CAUSAL, '"confidence": None', '"confidence": 1.0', tests=SR_TESTS),
    Mutation("sr_do_steps_unfiltered", COUNTERFACTUAL, "if pair is not None and pair[0] in claims:", "if True:", tests=SR_TESTS),
    Mutation("sr_do_steps_keeps_conflict", COUNTERFACTUAL, "if pair is not None and pair[0] in claims:",
             "if pair is not None:", tests=SR_TESTS),
    Mutation("sr_claims_not_recorded", COUNTERFACTUAL, "self.unverified_claims[scenario.scenario_id] = claims_seen", "pass", tests=SR_TESTS),
    Mutation("sr_claims_not_collected", COUNTERFACTUAL, "if isinstance(items, list):", "if False:", tests=SR_TESTS),
    Mutation("sr_claims_stale_across_scenarios", COUNTERFACTUAL,
             "        claims_seen = list(self._pending_claims)\n        self._pending_claims = []\n", "        claims_seen = list(self._pending_claims)\n", tests=SR_TESTS),
    Mutation("sr_benchmark_reads_mixed_state", "benchmarks/nexus_capability_benchmark.py",
             ".simulate(case[\"actions\"]).verified_state", ".simulate(case[\"actions\"]).final_state.state", tests=SR_TESTS),
    Mutation("sc3r_warning_dropped", CAUSAL,
             "                    warnings.append(f\"declared intervention for action outside ACTION_EFFECTS: {action!r}\")\n",
             "                    pass\n", tests=SC3R_TESTS),
    Mutation("sc3r_warns_for_table_actions", CAUSAL, "                if entry is None:\n                    # SC3 (errata E2)",
             "                if True:\n                    # SC3 (errata E2)", tests=SC3R_TESTS),
    Mutation("sc3r_warning_text_changed", CAUSAL, "declared intervention for action outside ACTION_EFFECTS: {action!r}",
             "declared intervention for action outside ACTION_EFFECTS", tests=SC3R_TESTS),
    Mutation("sc3r_outside_table_not_verified", CAUSAL,
             "                verified.update(declared)\n                applied = True\n                if entry is None:",
             "                verified.update(declared if entry is not None else {})\n                applied = True\n                if entry is None:",
             tests=SC3R_TESTS),
    Mutation("sc_claim_warning_dropped", CAUSAL, "                    warnings.append(f\"unverified causal claim (free text): {action!r} -> {key}={value}\")\n",
             "                    pass\n", tests=SC_TESTS),
    Mutation("sc_ignored_warning_dropped", CAUSAL, "                warnings.append(f\"ignored causal claim outside WORLD_SCHEMA: {action!r} -> {pair}\")\n",
             "                pass\n", tests=SC_TESTS),
    Mutation("sc_claim_log_dropped", CAUSAL, "                    claim_log.append(f\"{action}: {key}={value}\")\n",
             "                    pass\n", tests=SC_TESTS),
    Mutation("sc_compare_uses_state", CAUSAL, "STATUS_UTILITY.get(results[i].verified_status, -1)",
             'STATUS_UTILITY.get(results[i].final_state.state.get("system_status"), -1)', tests=SC_TESTS + R2_TESTS),
    Mutation("sc_declare_accepts_non_dict", CAUSAL, '        if not isinstance(effects, dict):\n            raise TypeError("effects deve ser dict")\n',
             "", tests=SC_TESTS),
    Mutation("sc_declare_blank_action", CAUSAL, "if not isinstance(action, str) or not action.strip():",
             "if not isinstance(action, str):", tests=SC_TESTS + VK_TESTS[1:2]),
    Mutation("sc_declare_not_stored", CAUSAL, "            self.declared_interventions.setdefault(action, {}).update(accepted)\n",
             "            pass\n", tests=SC_TESTS),
    Mutation("sc_declare_rejected_hidden", CAUSAL, "        return rejected\n",
             "        return []\n", tests=SC_TESTS),
    Mutation("sc_declared_revalidation_dropped", CAUSAL, "                pair = _schema_pair(key, value)\n                if pair is not None:\n                    declared[pair[0]] = pair[1]\n",
             "                declared[key] = value\n", tests=SC_TESTS),
    Mutation("cf_module_pulls_monolith", COUNTERFACTUAL,
             "from typing import Any, Dict, List, Optional",
             "from typing import Any, Dict, List, Optional\nfrom core.constitutional_brain import RealCausalReasoning  # pull",
             tests=CF_TESTS),
    Mutation("cf_monolith_stops_reexporting", "core/constitutional_brain.py",
             "from core.cognitivo.counterfactual import (  # noqa: E402,F401  (strangler: extraído, reexportado aqui)\n"
             "    CausalIntervention, CounterfactualScenario, OutcomeComparison, RealCounterfactualReasoningEngine)\n",
             "CausalIntervention = None  # broken reexport\nCounterfactualScenario = None\n"
             "OutcomeComparison = None\nRealCounterfactualReasoningEngine = None\n",
             tests=CF_TESTS),
    Mutation("cf_predict_skips_world_model", COUNTERFACTUAL,
             "        predictor = getattr(self.world_model, \"predict_outcome\", None)\n        if callable(predictor):\n            return str(predictor(situation, intervention))",
             "        predictor = None\n        if False:\n            return str(predictor(situation, intervention))",
             tests=CF_TESTS),
    Mutation("cf_causal_chain_skips_extractor", COUNTERFACTUAL,
             "        extractor = getattr(self.causal, \"extract_causal_relations\", None)\n        if callable(extractor):",
             "        extractor = None\n        if False:",
             tests=CF_TESTS),
    Mutation("cf_plausibility_ignores_chain_len", COUNTERFACTUAL,
             "        chain_penalty = len(causal_chain) * 0.05",
             "        chain_penalty = 0.0",
             tests=("test_counterfactual_plausibility_contract.py",
                    "test_counterfactual_extraction_contract.py")),
    Mutation("cf_plausibility_ignores_graph_evidence", COUNTERFACTUAL,
             "        if attested:\n"
             "            fraction = attested / len(causal_chain)\n"
             "            return min(1.0, length_score + 0.2 * fraction)\n"
             "        if _graph_has_edge(adjacency):\n"
             "            return max(0.1, length_score - 0.2)\n"
             "        return length_score",
             "        return length_score",
             tests=("test_counterfactual_plausibility_contract.py",)),
    Mutation("cf_plausibility_empty_uses_length", COUNTERFACTUAL,
             "        if intervention is False or (isinstance(intervention, str) and intervention.strip() == \"\"):\n"
             "            return 0.1\n",
             "        if False:\n"
             "            return 0.1\n",
             tests=("test_counterfactual_plausibility_contract.py",)),
    Mutation("cf_plausibility_do_text_counts", COUNTERFACTUAL,
             "    if do_match and _do_step_in_graph(do_match, adjacency):\n",
             "    if do_match:\n",
             tests=("test_counterfactual_plausibility_contract.py",)),
    Mutation("cf_plausibility_causes_text_counts", COUNTERFACTUAL,
             "    if causes_match and _causes_step_in_graph(causes_match, adjacency):\n",
             "    if causes_match:\n",
             tests=("test_counterfactual_plausibility_contract.py",)),
    Mutation("cf_plausibility_bonus_not_fraction", COUNTERFACTUAL,
             "return min(1.0, length_score + 0.2 * fraction)",
             "return min(1.0, length_score + 0.2)",
             tests=("test_counterfactual_plausibility_contract.py",)),
    Mutation("cf_plausibility_no_unsupported_penalty", COUNTERFACTUAL,
             "return max(0.1, length_score - 0.2)",
             "return length_score",
             tests=("test_counterfactual_plausibility_contract.py",)),
    Mutation("cf_plausibility_ignores_attestation", COUNTERFACTUAL,
             "attested = sum(1 for step in causal_chain if _step_attested(step, adjacency))",
             "attested = 0",
             tests=("test_counterfactual_plausibility_contract.py",)),
    Mutation("cf_plausibility_iterates_string_edge", COUNTERFACTUAL,
             "    if isinstance(raw, (str, bytes)) or not isinstance(raw, (set, list, tuple, frozenset)):\n"
             "        return []\n",
             "    if False:\n"
             "        return []\n",
             tests=("test_counterfactual_plausibility_contract.py",)),
    Mutation("cf_compare_skips_insight_extend", COUNTERFACTUAL,
             "        self.insights.extend(insights)",
             "        pass",
             tests=("test_counterfactual_extraction_contract.py",)),
    Mutation("cf_what_if_skips_compare", COUNTERFACTUAL,
             "        comparison = self.compare_outcomes(scenario)",
             "        comparison = scenario  # wrong type/shape",
             tests=("test_counterfactual_extraction_contract.py",)),
    Mutation("cf_diff_reverts_to_zip", COUNTERFACTUAL,
             "tokens_a = set(re.findall(r\"[a-z0-9]+\", actual.lower()))",
             "tokens_a = set(actual)  # mutant: char-set not tokens",
             tests=CF_TESTS),
    Mutation("cf_diff_always_one", COUNTERFACTUAL,
             "return 1.0 - (intersection / union)",
             "return 1.0  # mutant: ignore overlap",
             tests=CF_TESTS),
    Mutation("cf_explicit_kwargs_ignored", COUNTERFACTUAL,
             "if situation is not None and intervention is not None:",
             "if False:  # mutant: ignore explicit API",
             tests=CF_TESTS),
    Mutation("cf_explicit_swaps_sit_inter", COUNTERFACTUAL,
             "sit, inter = situation, intervention",
             "sit, inter = intervention, situation  # mutant: swap",
             tests=CF_TESTS),
    Mutation("cf_parse_what_if_always_default", COUNTERFACTUAL,
             "        if \"what if\" in question_lower:",
             "        if False:",
             tests=("test_counterfactual_extraction_contract.py",)),
    Mutation("cf_stats_scenarios_not_counted", COUNTERFACTUAL,
             "        self.total_scenarios_generated += 1",
             "        pass",
             tests=("test_counterfactual_extraction_contract.py",)),
    Mutation("cf_planner_never_consulted", COUNTERFACTUAL,
             "        planner = self.planner\n"
             "        plan = getattr(planner, \"plan\", None) if planner is not None else None\n"
             "        if not callable(plan):\n"
             "            return []",
             "        planner = None  # mutant: planner injetado ignorado\n"
             "        plan = None\n"
             "        if True:\n"
             "            return []",
             tests=("test_counterfactual_planner_contract.py",)),
    Mutation("cf_planner_sequence_discarded", COUNTERFACTUAL,
             "        return [f\"planner: {action}\" for action in sequence if isinstance(action, str)]",
             "        return []  # mutant: sequência do planner descartada",
             tests=("test_counterfactual_planner_contract.py",)),
    Mutation("cf_do_never_consulted", COUNTERFACTUAL,
             "        simulate = getattr(world, \"simulate\", None)\n"
             "        if callable(simulate):\n"
             "            result = simulate([action])\n",
             "        simulate = None  # mutant: do(X) nunca consultado\n"
             "        if False:\n"
             "            result = simulate([action])\n",
             tests=("test_counterfactual_dox_contract.py",)),
    Mutation("cf_scm_edges_ignored", COUNTERFACTUAL,
             "        do_steps = self._scm_do_steps(intervention)\n",
             "        do_steps = []  # mutant: arestas SCM ignoradas\n",
             tests=("test_counterfactual_dox_contract.py",)),
    Mutation("cf_do_swallows_simulate_error", COUNTERFACTUAL,
             "            result = simulate([action])\n",
             "            try:\n"
             "                result = simulate([action])\n"
             "            except Exception:\n"
             "                return None\n",
             tests=("test_counterfactual_dox_contract.py",)),
    Mutation("cf_token_set_match_dropped", COUNTERFACTUAL,
             "        if len(matches) == 1:\n"
             "            return matches[0]\n",
             "        if False and len(matches) == 1:\n"
             "            return matches[0]\n",
             tests=("test_counterfactual_dox_contract.py",
                    "test_counterfactual_s2_fallback_veto_key_contract.py",
                    "test_counterfactual_s3_shutdown_service_veto_contract.py")),
    Mutation("cf_do_hook_prefers_private", COUNTERFACTUAL,
             "        for hook_name in (\"do\", \"_do\"):\n",
             "        for hook_name in (\"_do\", \"do\"):\n",
             tests=("test_counterfactual_dox_contract.py",)),
    Mutation("wm_phono_evicts_newest", WM,
             "oldest = min(self.buffer, key=lambda x: x.last_rehearsed)",
             "oldest = max(self.buffer, key=lambda x: x.last_rehearsed)", tests=WM_TESTS),
    Mutation("wm_phono_ignores_capacity", WM,
             "        # Se buffer cheio, remover item mais antigo\n"
             "        if len(self.buffer) >= self.capacity:",
             "        # Se buffer cheio, remover item mais antigo\n"
             "        if len(self.buffer) > self.capacity:", tests=WM_TESTS),
    Mutation("wm_visual_evicts_highest", WM,
             "            # Remover menos ativado\n"
             "            least_active = min(self.buffer, key=lambda x: x.activation)",
             "            # Remover menos ativado\n"
             "            least_active = max(self.buffer, key=lambda x: x.activation)", tests=WM_TESTS),
    Mutation("wm_spatial_evicts_by_entered_at", WM,
             "        \"\"\"Armazenar informação espacial\"\"\"\n"
             "        if len(self.buffer) >= self.capacity:\n"
             "            least_active = min(self.buffer, key=lambda x: x.activation)",
             "        \"\"\"Armazenar informação espacial\"\"\"\n"
             "        if len(self.buffer) >= self.capacity:\n"
             "            least_active = min(self.buffer, key=lambda x: x.entered_at)", tests=WM_TESTS),
    Mutation("wm_decay_keeps_low_activation", WM,
             "if i.activation > 0.1", "if i.activation > 0.0", tests=WM_TESTS),
    Mutation("wm_decay_uses_entered_at", WM,
             "time_since_rehearsal = current_time - item.last_rehearsed",
             "time_since_rehearsal = current_time - item.entered_at", tests=WM_TESTS),
    Mutation("wm_rehearse_no_boost", WM,
             "item.activation = min(1.0, item.activation + 0.3)",
             "item.activation = min(1.0, item.activation + 0.0)", tests=WM_TESTS),
    Mutation("wm_rehearse_no_cap", WM,
             "item.activation = min(1.0, item.activation + 0.3)",
             "item.activation = item.activation + 0.3", tests=WM_TESTS),
    Mutation("wm_rehearse_skips_timestamp", WM,
             "        item.activation = min(1.0, item.activation + 0.3)\n"
             "        item.last_rehearsed = time.time()",
             "        item.activation = min(1.0, item.activation + 0.3)", tests=WM_TESTS),
    Mutation("wm_retrieve_case_sensitive", WM,
             "if query_lower in str(item.content).lower():",
             "if query_lower in str(item.content):", tests=WM_TESTS),
    Mutation("wm_allocate_no_clamp", WM,
             "normalized_strength = max(0.0, min(1.0, float(strength)))",
             "normalized_strength = float(strength)", tests=WM_TESTS),
    Mutation("wm_allocate_ignores_attention", WM,
             '"delegated": self.attention_system is not None,',
             '"delegated": False,', tests=WM_TESTS),
    Mutation("wm_refresh_no_boost", WM,
             "        item.activation = min(1.0, item.activation + 0.2)\n"
             "        item.last_rehearsed = time.time()\n"
             "\n"
             "        return True",
             "        item.activation = min(1.0, item.activation + 0.0)\n"
             "        item.last_rehearsed = time.time()\n"
             "\n"
             "        return True", tests=WM_TESTS),
    Mutation("wm_switch_same_task_costs", WM,
             "            return 0.0  # Sem custo se mesma tarefa",
             "            return self.task_switching_cost  # Sem custo se mesma tarefa", tests=WM_TESTS),
    Mutation("wm_integrate_evicts_by_activation", WM,
             "oldest = min(self.episodic_buffer, key=lambda x: x.entered_at)",
             "oldest = min(self.episodic_buffer, key=lambda x: x.activation)", tests=WM_TESTS),
    Mutation("wm_maintain_rehearses_none", WM,
             "for item in self.phonological_loop.buffer[:3]:  # Top 3",
             "for item in self.phonological_loop.buffer[:0]:  # Top 3", tests=WM_TESTS),
    Mutation("wm_transfer_inverted", WM,
             "        if not self.ltm:\n            return",
             "        if self.ltm:\n            return", tests=WM_TESTS),
    Mutation("wm_consciousness_skipped", WM,
             "        if self.consciousness:",
             "        if False and self.consciousness:", tests=WM_TESTS),
    Mutation("wm_retrieve_wm_no_boost", WM,
             "            item.activation = min(1.0, item.activation + 0.2)\n"
             "            return item",
             "            item.activation = min(1.0, item.activation + 0.0)\n"
             "            return item", tests=WM_TESTS),
    Mutation("wm_active_sort_ascending", WM,
             "all_items.sort(key=lambda x: x.activation, reverse=True)",
             "all_items.sort(key=lambda x: x.activation, reverse=False)", tests=WM_TESTS),
    Mutation("wm_spatial_modality_visual", WM,
             '            modality="spatial",',
             '            modality="visual",', tests=WM_TESTS),
    Mutation("wm_rehearse_verbal_ignores_hit", WM,
             "        success = self.phonological_loop.rehearse(item_id)\n"
             "\n"
             "        if success:",
             "        success = self.phonological_loop.rehearse(item_id)\n"
             "\n"
             "        if False:", tests=WM_TESTS),
    Mutation("wm_module_pulls_monolith", WM,
             "import time\n",
             "import time\nimport core.constitutional_brain  # noqa: F401\n", tests=WM_TESTS),
    Mutation("wm_restore_requires_capacity", WM,
             '    if not capacity_values:\n        raise ValueError("working memory state must include capacity")\n',
             "", tests=WM_TESTS),
    Mutation("wm_restore_rejects_non_string_dict_keys", WM,
             "    if any(type(name) is not str for name in restored_state):",
             "    if False:", tests=WM_TESTS),
    Mutation("wm_restore_rejects_non_string_slot_keys", WM,
             "    if any(type(name) is not str for name in restored_slots):",
             "    if False:", tests=WM_TESTS),
    Mutation("wm_restore_rejects_unsupported_slots", WM,
             "    if any(name not in valid_slots for name in restored_slots):",
             "    if False:", tests=WM_TESTS),
    Mutation("wm_monolith_stops_reexporting", "core/constitutional_brain.py",
             "from core.cognitivo.working_memory import (  # noqa: E402,F401  (strangler: extraído, reexportado aqui)\n"
             "    CentralExecutive,\n"
             "    PhonologicalLoop,\n"
             "    RealWorkingMemorySystem,\n"
             "    RehearsalEvent,\n"
             "    VisuospatialSketchpad,\n"
             "    WorkingMemoryItem,\n"
             ")\n",
             "from core.cognitivo.working_memory import (  # noqa: E402,F401  (strangler: extraído, reexportado aqui)\n"
             "    CentralExecutive as _CentralExecutive,\n"
             "    PhonologicalLoop,\n"
             "    RealWorkingMemorySystem,\n"
             "    RehearsalEvent,\n"
             "    VisuospatialSketchpad,\n"
             "    WorkingMemoryItem,\n"
             ")\n"
             "CentralExecutive = type(\"CentralExecutive\", (_CentralExecutive,), {})\n",
             tests=WM_TESTS),
    Mutation("at_novelty_always_familiar", ATT,
             "            return 0.9  # Alta novidade",
             "            return 0.2  # Alta novidade", tests=AT_TESTS),
    Mutation("at_novelty_always_new", ATT,
             "        return 0.2  # Baixa novidade (familiar)",
             "        return 0.9  # Baixa novidade (familiar)", tests=AT_TESTS),
    Mutation("at_intensity_visual_is_internal", ATT,
             "            return 0.7",
             "            return 0.4", tests=AT_TESTS),
    Mutation("at_weights_drop_novelty", ATT,
             '            "novelty": 0.3,      # Novidade',
             '            "novelty": 0.0,      # Novidade', tests=AT_TESTS),
    Mutation("at_contrast_fallback_zero", ATT,
             "        # Fallback heurístico explícito para estímulos sem observação.\n"
             "        return 0.5",
             "        # Fallback heurístico explícito para estímulos sem observação.\n"
             "        return 0.0", tests=AT_TESTS),
    Mutation("at_motion_fallback_zero", ATT,
             "        # Fallback heurístico explícito para estímulos sem observação.\n"
             "        return 0.6",
             "        # Fallback heurístico explícito para estímulos sem observação.\n"
             "        return 0.0", tests=AT_TESTS),
    Mutation("at_contrast_skips_clamp", ATT,
             "            return min(1.0, max(0.0, stimulus.contrast))",
             "            return stimulus.contrast", tests=AT_TESTS),
    Mutation("at_contrast_ignores_context", ATT,
             '        context_contrast = context.get("contrast")\n',
             "        context_contrast = None\n", tests=AT_TESTS),
    Mutation("at_topdown_no_goals_zero", ATT,
             "            return 0.3  # Sem objetivos = relevância baixa",
             "            return 0.0  # Sem objetivos = relevância baixa", tests=AT_TESTS),
    Mutation("at_goal_match_is_equality", ATT,
             "        matches = sum(1 for word in goal_words if word in stimulus_str)",
             "        matches = sum(1 for word in goal_words if word == stimulus_str)", tests=AT_TESTS),
    Mutation("at_goal_relevance_sums", ATT,
             "        return max(relevances) if relevances else 0.3",
             "        return sum(relevances) if relevances else 0.3", tests=AT_TESTS),
    Mutation("at_priority_no_clamp", ATT,
             "        self.goal_relevance[goal] = min(1.0, max(0.0, priority))",
             "        self.goal_relevance[goal] = priority", tests=AT_TESTS),
    Mutation("at_set_goals_resets_priority", ATT,
             "            if goal not in self.goal_relevance:\n"
             "                self.goal_relevance[goal] = 0.5",
             "            if True or goal not in self.goal_relevance:\n"
             "                self.goal_relevance[goal] = 0.5", tests=AT_TESTS),
    Mutation("at_spotlight_evicts_highest", ATT,
             "            least_salient = min(self.spotlight, key=lambda x: x.salience)",
             "            least_salient = max(self.spotlight, key=lambda x: x.salience)", tests=AT_TESTS),
    Mutation("at_spotlight_ignores_capacity", ATT,
             "        if len(self.spotlight) >= self.capacity:",
             "        if len(self.spotlight) > self.capacity:", tests=AT_TESTS),
    Mutation("at_refocus_appends_again", ATT,
             "        if stimulus in self.spotlight:\n"
             "            # Já focado\n"
             "            return\n",
             "        if False and stimulus in self.spotlight:\n"
             "            # Já focado\n"
             "            return\n", tests=AT_TESTS),
    Mutation("at_attend_sorts_ascending", ATT,
             "            reverse=True",
             "            reverse=False", tests=AT_TESTS),
    Mutation("at_attend_score_is_salience", ATT,
             "            stimulus.attention_score = (stimulus.salience + stimulus.priority) / 2.0",
             "            stimulus.attention_score = stimulus.salience", tests=AT_TESTS),
    Mutation("at_shift_missing_returns_true", ATT,
             "            return False",
             "            return True", tests=AT_TESTS),
    Mutation("at_shift_drops_cross_modal_cost", ATT,
             "                base_cost += 0.3  # Cross-modal shift cost",
             "                base_cost += 0.0  # Cross-modal shift cost", tests=AT_TESTS),
    Mutation("at_shift_same_modal_costs_extra", ATT,
             "            if current_type != target.stimulus_type:",
             "            if current_type == target.stimulus_type:", tests=AT_TESTS),
    Mutation("at_clear_keeps_an_hour", ATT,
             "            if current_time - s.timestamp < 60.0  # Keep last 60s",
             "            if current_time - s.timestamp < 3600.0  # Keep last 60s", tests=AT_TESTS),
    Mutation("at_attend_empty_counts_episode", ATT,
             "        if not self.available_stimuli:\n"
             "            return []\n",
             "        if False and not self.available_stimuli:\n"
             "            return []\n", tests=AT_TESTS),
    Mutation("at_consciousness_skipped", ATT,
             "        if self.consciousness:",
             "        if False and self.consciousness:", tests=AT_TESTS),
    Mutation("at_release_drops_filter", ATT,
             "        self.spotlight = [s for s in self.spotlight if s.stimulus_id != stimulus_id]",
             "        self.spotlight = [s for s in self.spotlight if True]", tests=AT_TESTS),
    Mutation("at_module_pulls_monolith", ATT,
             "import time\n",
             "import time\nimport core.constitutional_brain  # noqa: F401\n", tests=AT_TESTS),
    Mutation("at_monolith_stops_reexporting", "core/constitutional_brain.py",
             "from core.cognitivo.attention import (  # noqa: E402,F401  (strangler: extraído, reexportado aqui)\n"
             "    AttentionShift,\n"
             "    AttentionalFocus,\n"
             "    AttentionalSpotlight,\n"
             "    BottomUpAttention,\n"
             "    RealAttentionSystem,\n"
             "    StimulusItem,\n"
             "    TopDownAttention,\n"
             ")\n",
             "from core.cognitivo.attention import (  # noqa: E402,F401  (strangler: extraído, reexportado aqui)\n"
             "    AttentionShift,\n"
             "    AttentionalFocus,\n"
             "    AttentionalSpotlight,\n"
             "    BottomUpAttention as _BottomUpAttention,\n"
             "    RealAttentionSystem,\n"
             "    StimulusItem,\n"
             "    TopDownAttention,\n"
             ")\n"
             "BottomUpAttention = type(\"BottomUpAttention\", (_BottomUpAttention,), {})\n",
             tests=AT_TESTS),
    Mutation("il_promotion_threshold_raised", IL,
             "PROMOTION_RELEVANCE_THRESHOLD: float = 0.75   # relevância mínima para promoção",
             "PROMOTION_RELEVANCE_THRESHOLD: float = 0.90   # relevância mínima para promoção",
             tests=IL_TESTS),
    Mutation("il_promotion_drops_multiplier", IL,
             "old_imp * 1.15", "old_imp * 1.0", tests=IL_TESTS),
    Mutation("il_promotion_drops_cap", IL,
             "new_imp = min(self.IMPORTANCE_CAP, old_imp * 1.15)",
             "new_imp = old_imp * 1.15", tests=IL_TESTS),
    Mutation("il_promoted_ids_ignored", IL,
             "and mem_id not in self.promoted_ids", "and True", tests=IL_TESTS),
    Mutation("il_none_id_not_skipped", IL,
             "if mem_id is None:", "if False and mem_id is None:", tests=IL_TESTS),
    Mutation("il_promotion_stores_short_term", IL,
             "new_imp = min(self.IMPORTANCE_CAP, old_imp * 1.15)\n"
             "                self.memory.store(content, \"long_term\", new_imp)",
             "new_imp = min(self.IMPORTANCE_CAP, old_imp * 1.15)\n"
             "                self.memory.store(content, \"short_term\", new_imp)",
             tests=IL_TESTS),
    Mutation("il_reinforcement_boost_zero", IL,
             "REINFORCEMENT_IMPORTANCE_BOOST: float = 0.08  # boost por acesso extra",
             "REINFORCEMENT_IMPORTANCE_BOOST: float = 0.0  # boost por acesso extra",
             tests=IL_TESTS),
    Mutation("il_reinforcement_ignores_relevance", IL,
             "elif relevance >= 0.5 and old_imp >= 0.7:",
             "elif old_imp >= 0.7:", tests=IL_TESTS),
    Mutation("il_reinforcement_ignores_importance", IL,
             "elif relevance >= 0.5 and old_imp >= 0.7:",
             "elif relevance >= 0.5:", tests=IL_TESTS),
    Mutation("il_promotion_also_reinforces", IL,
             "elif relevance >= 0.5 and old_imp >= 0.7:",
             "if relevance >= 0.5 and old_imp >= 0.7:", tests=IL_TESTS),
    Mutation("il_pattern_freq_three", IL,
             "PATTERN_MIN_FREQ: int = 2                      # freq. mínima para virar padrão",
             "PATTERN_MIN_FREQ: int = 3                      # freq. mínima para virar padrão",
             tests=IL_TESTS),
    Mutation("il_pattern_importance_half", IL,
             "PATTERN_IMPORTANCE: float = 0.92               # importância de memórias sintéticas",
             "PATTERN_IMPORTANCE: float = 0.50               # importância de memórias sintéticas",
             tests=IL_TESTS),
    Mutation("il_pattern_key_keeps_case", IL,
             "key = content[:60].lower().strip()", "key = content[:60]", tests=IL_TESTS),
    Mutation("il_pattern_guard_removed", IL,
             "if not already_stored:", "if True:", tests=IL_TESTS),
    Mutation("il_consumed_pair_ignored", IL,
             "if (episode_id, mem_id) in self._consumed_pairs:\n                continue",
             "if False and (episode_id, mem_id) in self._consumed_pairs:\n                continue",
             tests=IL_IDEM_TESTS),
    Mutation("il_consumed_pair_not_recorded", IL,
             "self._consumed_pairs.add((episode_id, mem_id))",
             "self._consumed_pairs.discard((episode_id, mem_id))",
             tests=IL_IDEM_TESTS),
    Mutation("il_pattern_counts_occurrences", IL,
             "self.pattern_registry[key] = len(episodes_for_key)",
             "self.pattern_registry[key] = self.pattern_registry.get(key, 0) + 1",
             tests=IL_IDEM_TESTS),
    Mutation("il_emitted_pattern_ignored", IL,
             "if content_key in self._emitted_pattern_keys:\n                    continue",
             "if False and content_key in self._emitted_pattern_keys:\n                    continue",
             tests=IL_IDEM_TESTS),
    Mutation("il_emitted_pattern_not_recorded", IL,
             "self._emitted_pattern_keys.add(content_key)",
             "self._emitted_pattern_keys.discard(content_key)",
             tests=IL_IDEM_TESTS),
    Mutation("il_pattern_synthetic_is_raw_key", IL,
             'synthetic = f"[PATTERN freq={freq}] {content_key}"',
             "synthetic = content_key", tests=IL_TESTS),
    Mutation("il_decay_ignores_log", IL,
             "if self.log and memory_ids_accessed:",
             "if memory_ids_accessed:", tests=IL_TESTS),
    Mutation("il_decay_runs_on_empty", IL,
             "if self.log and memory_ids_accessed:",
             "if self.log:", tests=IL_TESTS),
    Mutation("il_decay_count_is_zero", IL,
             "decayed = max(0, 5 - len(memory_ids_accessed))  # heurística",
             "decayed = 0  # heurística", tests=IL_TESTS),
    Mutation("il_consolidate_ignores_pattern_flag", IL,
             "new_patterns = self.detect_and_store_patterns() if run_pattern_detection else 0",
             "new_patterns = self.detect_and_store_patterns()", tests=IL_TESTS),
    Mutation("il_consolidate_ignores_decay_flag", IL,
             "if run_decay:\n            self.apply_decay(accessed_ids)",
             "if True:\n            self.apply_decay(accessed_ids)", tests=IL_TESTS),
    Mutation("il_consolidate_promoted_counts_all", IL,
             "memories_promoted=sum(1 for e in all_events if e.promotion),",
             "memories_promoted=sum(1 for e in all_events if True),", tests=IL_TESTS),
    Mutation("il_consolidate_reinforced_counts_promotions", IL,
             "memories_reinforced=sum(1 for e in all_events if not e.promotion),",
             "memories_reinforced=sum(1 for e in all_events if e.promotion),", tests=IL_TESTS),
    Mutation("il_plan_threshold_dropped", IL,
             "if reward < 0.7:", "if reward < 0.0:", tests=IL_TESTS),
    Mutation("il_plan_missing_reward_defaults_high", IL,
             'reward = getattr(plan_result, "expected_reward", 0.0)',
             'reward = getattr(plan_result, "expected_reward", 0.9)', tests=IL_TESTS),
    Mutation("il_plan_importance_ignores_reward", IL,
             "importance = min(self.IMPORTANCE_CAP, 0.6 + reward * 0.35)",
             "importance = min(self.IMPORTANCE_CAP, 0.6)", tests=IL_TESTS),
    Mutation("il_module_pulls_monolith", IL,
             "import time\n",
             "import time\nimport core.constitutional_brain  # noqa: F401\n", tests=IL_TESTS),
    Mutation("il_monolith_stops_reexporting", "core/constitutional_brain.py",
             "from core.cognitivo.incremental_learner import (  # noqa: E402,F401  (strangler: extraído, reexportado aqui)\n"
             "    LearningEvent,\n"
             "    ConsolidationReport,\n"
             "    RealIncrementalLearner,\n"
             ")\n",
             "from core.cognitivo.incremental_learner import (  # noqa: E402,F401  (strangler: extraído, reexportado aqui)\n"
             "    LearningEvent as _LearningEvent,\n"
             "    ConsolidationReport,\n"
             "    RealIncrementalLearner,\n"
             ")\n"
             "LearningEvent = type(\"LearningEvent\", (_LearningEvent,), {})\n",
             tests=IL_TESTS),
    Mutation("ef_memory_gate_closed", EF, "if self.memory:", "if False:", tests=EF_TESTS),
    Mutation("ef_emotion_gate_closed", EF, "if self.emotion:", "if False:", tests=EF_TESTS),
    Mutation("ef_past_emotions_ignored", EF, "if past_emotions:", "if False:", tests=EF_TESTS),
    Mutation("ef_challenge_keyword_dropped", EF, 'if "challenge" in description.lower():', "if False:", tests=EF_TESTS),
    Mutation("ef_vividness_ignores_past_size", EF, "0.3 + detail_count * 0.15", "0.3", tests=EF_TESTS),
    Mutation("ef_plausibility_ignores_past", EF, "if past_elements:", "if False:", tests=EF_TESTS),
    Mutation("ef_common_events_ignored", EF,
             "if any(event in description.lower() for event in common_events):",
             "if False:", tests=EF_TESTS),
    Mutation("ef_false_details_not_coerced", EF, "details = details or {}",
             "details = {} if details is None else details", tests=EF_TESTS),
    Mutation("ef_significance_treats_zero_as_missing", EF, 'details.get("significance", 0.5)',
             'details.get("significance") or 0.5', tests=EF_TESTS),
    Mutation("ef_blank_trigger_stays_blank", EF, "trigger if trigger else when", "trigger", tests=EF_TESTS),
    Mutation("ef_skips_open_intentions", EF, "if intention.fulfilled:", "if not intention.fulfilled:", tests=EF_TESTS),
    Mutation("ef_time_trigger_is_equality", EF, 'intention.when in str(context.get("time"))',
             'intention.when == str(context.get("time"))', tests=EF_TESTS),
    Mutation("ef_where_trigger_is_equality", EF, 'intention.where in str(context.get("location"))',
             'intention.where == str(context.get("location"))', tests=EF_TESTS),
    Mutation("ef_fulfill_is_idempotent", EF, "if intention:\n",
             "if intention and not intention.fulfilled:\n", tests=EF_TESTS),
    Mutation("ef_preexperience_does_not_count", EF, "self.total_preexperiences += 1",
             "self.total_preexperiences += 0", tests=EF_TESTS),
    Mutation("ef_active_counts_fulfilled", EF, "if not p.fulfilled", "if p.fulfilled", tests=EF_TESTS),
    Mutation("ef_empty_average_divides_by_zero", EF, "max(1, len(self.imagined_events))",
             "len(self.imagined_events)", tests=EF_TESTS),
    Mutation("ef_year_requires_plural", EF, 'if "year" in horizon.lower():',
             'if "years" in horizon.lower():', tests=EF_TESTS),
    Mutation("ef_growth_wisdom_changes", EF, '"wisdom": 0.6', '"wisdom": 0.5', tests=EF_TESTS),
    Mutation("ef_vivid_tie_takes_first", EF, "event1.vividness > event2.vividness",
             "event1.vividness >= event2.vividness", tests=EF_TESTS),
    Mutation("ef_preferred_tie_takes_first", EF, "event1.vividness * event1.personal_significance >",
             "event1.vividness * event1.personal_significance >=", tests=EF_TESTS),
    Mutation("ef_module_pulls_monolith", EF, "import time\n",
             "import time\nimport core.constitutional_brain  # noqa: F401\n", tests=EF_TESTS),
    Mutation("ef_monolith_stops_reexporting", "core/constitutional_brain.py",
             "from core.cognitivo.episodic_future_thinking import (  # noqa: E402,F401  (strangler: extraído, reexportado aqui)\n"
             "    FutureEvent,\n"
             "    ProspectiveMemory,\n"
             "    RealEpisodicFutureThinkingSystem,\n"
             ")\n",
             "from core.cognitivo.episodic_future_thinking import (  # noqa: E402,F401  (strangler: extraído, reexportado aqui)\n"
             "    FutureEvent as _FutureEvent,\n"
             "    ProspectiveMemory,\n"
             "    RealEpisodicFutureThinkingSystem,\n"
             ")\n"
             "FutureEvent = type(\"FutureEvent\", (_FutureEvent,), {})\n",
             tests=EF_TESTS),
    Mutation("ef_package_stops_reexporting", "core/cognitivo/__init__.py",
             "from core.cognitivo.episodic_future_thinking import (\n"
             "    FutureEvent,\n"
             "    ProspectiveMemory,\n"
             "    RealEpisodicFutureThinkingSystem,\n"
             ")\n",
             "from core.cognitivo.episodic_future_thinking import (\n"
             "    FutureEvent,\n"
             "    ProspectiveMemory,\n"
             "    RealEpisodicFutureThinkingSystem as _RealEpisodicFutureThinkingSystem,\n"
             ")\n"
             "RealEpisodicFutureThinkingSystem = type(\"RealEpisodicFutureThinkingSystem\", (_RealEpisodicFutureThinkingSystem,), {})\n",
             tests=EF_TESTS),
    Mutation("il_package_stops_reexporting", "core/cognitivo/__init__.py",
             "from core.cognitivo.incremental_learner import (\n"
             "    ConsolidationReport,\n"
             "    LearningEvent,\n"
             "    RealIncrementalLearner,\n"
             ")\n",
             "from core.cognitivo.incremental_learner import (\n"
             "    ConsolidationReport,\n"
             "    LearningEvent,\n"
             "    RealIncrementalLearner as _RealIncrementalLearner,\n"
             ")\n"
             "RealIncrementalLearner = type(\"RealIncrementalLearner\", (_RealIncrementalLearner,), {})\n",
             tests=IL_TESTS),
    Mutation('ms_move_substring_dropped', MS, 'if "move" in action.lower():\n            next_state["position"]', 'if False:\n            next_state["position"]', tests=MS_TESTS),
    Mutation('ms_move_adds_two', MS, 'next_state.get("position", 0) + 1', 'next_state.get("position", 0) + 2', tests=MS_TESTS),
    Mutation('ms_acquire_substring_dropped', MS, 'if "acquire" in action.lower():\n            next_state["resources"]', 'if False:\n            next_state["resources"]', tests=MS_TESTS),
    Mutation('ms_build_substring_dropped', MS, 'if "build" in action.lower():', 'if False:', tests=MS_TESTS),
    Mutation('ms_state_not_copied', MS, 'next_state = state.copy()', 'next_state = state', tests=MS_TESTS),
    Mutation('ms_initial_state_not_copied', MS, 'current_state = scenario.initial_state.copy()', 'current_state = scenario.initial_state', tests=MS_TESTS),
    Mutation('ms_safety_threshold_moved', MS, 'state.get("safety", 1.0) < 0.5', 'state.get("safety", 1.0) <= 0.5', tests=MS_TESTS),
    Mutation('ms_safety_default_zero', MS, 'state.get("safety", 1.0) < 0.5', 'state.get("safety", 0.0) < 0.5', tests=MS_TESTS),
    Mutation('ms_resource_overflow_threshold', MS, 'state.get("resources", 0) > 10', 'state.get("resources", 0) >= 10', tests=MS_TESTS),
    Mutation('ms_invalid_position_dropped', MS, 'if next_state.get("position", 0) < 0:', 'if False:', tests=MS_TESTS),
    Mutation('ms_resource_gain_dropped', MS, 'if next_state.get("resources", 0) > state.get("resources", 0):', 'if False:', tests=MS_TESTS),
    Mutation('ms_structure_growth_dropped', MS, 'if next_state.get("structures", 0) > state.get("structures", 0):', 'if False:', tests=MS_TESTS),
    Mutation('ms_resource_goal_threshold', MS, 'state.get("resources", 0) >= 5', 'state.get("resources", 0) >= 4', tests=MS_TESTS),
    Mutation('ms_structure_goal_threshold', MS, 'state.get("structures", 0) >= 3', 'state.get("structures", 0) >= 2', tests=MS_TESTS),
    Mutation('ms_position_goal_threshold', MS, 'state.get("position", 0) >= 10', 'state.get("position", 0) >= 11', tests=MS_TESTS),
    Mutation('ms_goal_case_sensitive', MS, 'goal_lower = goal.lower()\n\n        if "resource" in goal_lower and state', 'goal_lower = goal\n\n        if "resource" in goal_lower and state', tests=MS_TESTS),
    Mutation('ms_success_does_not_stop', MS, '                success = True\n                break', '                success = True', tests=MS_TESTS),
    Mutation('ms_success_quality_changed', MS, '            return 0.9', '            return 0.8', tests=MS_TESTS),
    Mutation('ms_base_quality_changed', MS, 'quality = 0.3', 'quality = 0.4', tests=MS_TESTS),
    Mutation('ms_resource_credit_dropped', MS, 'quality += 0.2\n        if final_state.get("structures"', 'quality += 0.0\n        if final_state.get("structures"', tests=MS_TESTS),
    Mutation('ms_structure_credit_dropped', MS, 'if final_state.get("structures", 0) > 0:\n            quality += 0.2', 'if final_state.get("structures", 0) > 0:\n            quality += 0.0', tests=MS_TESTS),
    Mutation('ms_goal_credit_position_case_sensitive', MS, 'goal_lower = goal.lower()\n        return "position"', 'goal_lower = goal\n        return "position"', tests=MS_TESTS),
    Mutation('ms_goal_credit_ignores_resource_exclusion', MS, ' and "resource" not in goal_lower', '', tests=MS_TESTS),
    Mutation('ms_goal_credit_ignores_structure_exclusion', MS, ' and "structure" not in goal_lower', '', tests=MS_TESTS),
    Mutation('ms_goal_credit_requires_no_position_word', MS, 'return "position" in goal_lower and', 'return "position" not in goal_lower and', tests=MS_TESTS),
    Mutation('ms_goal_credit_non_string_guard_dropped', MS, 'if not isinstance(goal, str):\n            return False\n        goal_lower', 'if False:\n            return False\n        goal_lower', tests=MS_TESTS),
    Mutation('ms_goal_credit_branch_disabled', MS, 'if self._is_position_only_goal(goal):', 'if False:', tests=MS_TESTS),
    Mutation('ms_goal_credit_base_changed', MS, 'return min(1.0, 0.3 + 0.4 *', 'return min(1.0, 0.4 + 0.4 *', tests=MS_TESTS),
    Mutation('ms_goal_credit_weight_changed', MS, '0.3 + 0.4 * self._position_progress', '0.3 + 0.5 * self._position_progress', tests=MS_TESTS),
    Mutation('ms_goal_credit_cap_dropped', MS, 'return min(1.0, 0.3 + 0.4 * self._position_progress(final_state))', 'return 0.3 + 0.4 * self._position_progress(final_state)', tests=MS_TESTS),
    Mutation('ms_goal_credit_divisor_changed', MS, 'max(0.0, position) / 10.0', 'max(0.0, position) / 9.0', tests=MS_TESTS),
    Mutation('ms_goal_credit_negative_not_floored', MS, 'max(0.0, position) / 10.0', 'position / 10.0', tests=MS_TESTS),
    Mutation('ms_goal_credit_progress_cap_dropped', MS, 'return min(1.0, max(0.0, position) / 10.0)', 'return max(0.0, position) / 10.0', tests=MS_TESTS),
    Mutation('ms_goal_credit_nan_accepted', MS, 'isinstance(position, (int, float)) and position == position', 'isinstance(position, (int, float))', tests=MS_TESTS),
    Mutation('ms_goal_credit_str_position_accepted', MS, 'isinstance(position, (int, float)) and position == position', 'position == position', tests=MS_TESTS),
    Mutation('ms_goal_credit_ignores_final_state', MS, 'self._position_progress(final_state)', 'self._position_progress({})', tests=MS_TESTS),
    Mutation('ms_failure_utility_factor', MS, '(1.0 if success else 0.5)', '(1.0 if success else 0.6)', tests=MS_TESTS),
    Mutation('ms_cache_write_dropped', MS, 'self.simulation_cache[scenario.scenario_id] = result\n', 'pass\n', tests=MS_TESTS),
    Mutation('ms_counter_dropped', MS, '        self.total_simulations += 1\n', '        self.total_simulations += 0\n', tests=MS_TESTS),
    Mutation('ms_world_model_hook_ignored', MS, "if self.world_model and hasattr(self.world_model, 'predict_next_state'):", 'if False:', tests=MS_TESTS),
    Mutation('ms_world_model_truth_gate_dropped', MS, "if self.world_model and hasattr(self.world_model, 'predict_next_state'):", "if hasattr(self.world_model, 'predict_next_state'):", tests=MS_TESTS),
    Mutation('ms_rollout_drops_first_action', MS, 'actions=[action] + random.choices(possible_actions, k=3)', 'actions=random.choices(possible_actions, k=3)', tests=MS_TESTS),
    Mutation('ms_rollout_horizon_changed', MS, 'random.choices(possible_actions, k=3)', 'random.choices(possible_actions, k=2)', tests=MS_TESTS),
    Mutation('ms_rollout_picks_worst', MS, 'best_action = max(action_utilities.items()', 'best_action = min(action_utilities.items()', tests=MS_TESTS),
    Mutation('ms_rollout_sums_instead_of_mean', MS, 'total_utility / num_rollouts', 'total_utility', tests=MS_TESTS),
    Mutation('ms_rollout_reuses_scenario_id', MS, 'scenario_id=str(uuid.uuid4()),', 'scenario_id="rollout",', tests=MS_TESTS),
    Mutation('ms_counterfactual_keeps_first_action', MS, '[alternative_action] + actual_scenario.actions[1:]', '[alternative_action] + actual_scenario.actions', tests=MS_TESTS),
    Mutation('ms_counterfactual_id_unprefixed', MS, 'f"counterfactual_{actual_scenario.scenario_id}"', 'actual_scenario.scenario_id', tests=MS_TESTS),
    Mutation('ms_compare_tie_prefers_first', MS, 'result1.predicted_utility > result2.predicted_utility', 'result1.predicted_utility >= result2.predicted_utility', tests=MS_TESTS),
    Mutation('ms_compare_difference_sign', MS, 'result1.predicted_utility - result2.predicted_utility', 'result2.predicted_utility - result1.predicted_utility', tests=MS_TESTS),
    Mutation('ms_stats_cache_count_dropped', MS, '"cached_simulations": len(self.simulation_cache)', '"cached_simulations": 0', tests=MS_TESTS),
    Mutation("ms_module_pulls_monolith", MS, "import random\n",
             "import random\nimport core.constitutional_brain  # noqa: F401\n", tests=MS_TESTS),
    Mutation("ms_monolith_stops_reexporting", "core/constitutional_brain.py",
             "from core.cognitivo.mental_simulation import (  # noqa: E402,F401  (strangler: extraído, reexportado aqui)\n"
             "    MentalScenario,\n"
             "    MentalSimulationResult,\n"
             "    RealMentalSimulationSystem,\n"
             ")\n",
             "from core.cognitivo.mental_simulation import (  # noqa: E402,F401  (strangler: extraído, reexportado aqui)\n"
             "    MentalScenario,\n"
             "    MentalSimulationResult,\n"
             "    RealMentalSimulationSystem as _RealMentalSimulationSystem,\n"
             ")\n"
             "RealMentalSimulationSystem = type(\"RealMentalSimulationSystem\", (_RealMentalSimulationSystem,), {})\n",
             tests=MS_TESTS),
    Mutation("ms_package_stops_reexporting", "core/cognitivo/__init__.py",
             "from core.cognitivo.mental_simulation import (\n"
             "    MentalScenario,\n"
             "    MentalSimulationResult,\n"
             "    RealMentalSimulationSystem,\n"
             ")\n",
             "from core.cognitivo.mental_simulation import (\n"
             "    MentalScenario,\n"
             "    MentalSimulationResult,\n"
             "    RealMentalSimulationSystem as _RealMentalSimulationSystem,\n"
             ")\n"
             "RealMentalSimulationSystem = type(\"RealMentalSimulationSystem\", (_RealMentalSimulationSystem,), {})\n",
             tests=MS_TESTS),
    Mutation('ar_same_domain_not_skipped', AR, 'if source.domain == target_domain:\n                continue', 'if False:\n                continue', tests=AR_TESTS),
    Mutation('ar_domain_case_insensitive', AR, 'if source.domain == target_domain:', 'if source.domain.lower() == target_domain.lower():', tests=AR_TESTS),
    Mutation('ar_tie_prefers_later', AR, 'mapping.quality_score > best_score', 'mapping.quality_score >= best_score', tests=AR_TESTS),
    Mutation('ar_quality_denominator_min', AR, 'max(len(source.relations), len(target.relations))', 'min(len(source.relations), len(target.relations))', tests=AR_TESTS),
    Mutation('ar_mapping_no_break', AR, 'matched_relations += 1\n                    break', 'matched_relations += 1', tests=AR_TESTS),
    Mutation('ar_matched_counter_dropped', AR, 'matched_relations += 1', 'matched_relations += 0', tests=AR_TESTS),
    Mutation('ar_unmatched_returns_mapping', AR, 'if matched_relations == 0:\n            return None', 'if False:\n            return None', tests=AR_TESTS),
    Mutation('ar_target_id_changed', AR, 'situation_id="target",', 'situation_id="t",', tests=AR_TESTS),
    Mutation('ar_target_entities_copied', AR, 'entities=target_entities,', 'entities=list(target_entities),', tests=AR_TESTS),
    Mutation('ar_known_relations_copied', AR, 'domain=domain,\n            entities=entities,\n            relations=relations,', 'domain=domain,\n            entities=entities,\n            relations=list(relations),', tests=AR_TESTS),
    Mutation('ar_known_situation_not_stored', AR, 'self.known_situations.append(situation)', 'pass', tests=AR_TESTS),
    Mutation('ar_analogy_counter_dropped', AR, 'self.total_analogies_found += 1', 'self.total_analogies_found += 0', tests=AR_TESTS),
    Mutation('ar_transfer_guard_dropped', AR, 'if not mapping.source_situation.solution:\n            return None', 'if False:\n            return None', tests=AR_TESTS),
    Mutation('ar_transfer_counter_dropped', AR, 'self.successful_transfers += 1', 'self.successful_transfers += 0', tests=AR_TESTS),
    Mutation('ar_mapping_reuses_source_relations', AR, 'if index in used_relations or t_rel != s_rel:', 'if t_rel != s_rel:', tests=AR_TESTS),
    Mutation('ar_mapping_forgets_used_relation', AR, 'used_relations.add(index)', 'pass', tests=AR_TESTS),
    Mutation('ar_mapping_not_injective', AR, 'elif any(image == t_entity for image in tentative.values()):', 'elif False:', tests=AR_TESTS),
    Mutation('ar_mapping_not_forward_consistent', AR, 'consistent = tentative[s_entity] == t_entity', 'consistent = True', tests=AR_TESTS),
    Mutation('ar_mapping_inconsistency_not_final', AR, 'if not consistent:\n                        break', 'pass', tests=AR_TESTS),
    Mutation('ar_mapping_leaks_partial_pairs', AR, 'tentative = dict(entity_mappings)', 'tentative = entity_mappings', tests=AR_TESTS),
    Mutation('ar_mapping_never_committed', AR, 'entity_mappings = tentative\n', 'pass\n', tests=AR_TESTS),
    Mutation('ar_transfer_non_str_not_rejected', AR, 'if mapping.entity_mappings and not isinstance(source_solution, str):', 'if False:', tests=AR_TESTS),
    Mutation('ar_transfer_non_str_checked_without_mapping', AR, 'if mapping.entity_mappings and not isinstance(source_solution, str):', 'if not isinstance(source_solution, str):', tests=AR_TESTS),
    Mutation('ar_transfer_empty_keys_kept', AR, 'keys = [key for key in mapping.entity_mappings if key]', 'keys = list(mapping.entity_mappings)', tests=AR_TESTS),
    Mutation('ar_transfer_shortest_key_first', AR, 'keys.sort(key=len, reverse=True)', 'keys.sort(key=len)', tests=AR_TESTS),
    Mutation('ar_transfer_keys_unordered', AR, 'keys.sort(key=len, reverse=True)', 'pass', tests=AR_TESTS),
    Mutation('ar_transfer_keys_unescaped', AR, 're.escape(key)', 'key', tests=AR_TESTS),
    Mutation('ar_transfer_left_boundary_dropped', AR, '(?<!\\w)', '', tests=AR_TESTS),
    Mutation('ar_transfer_right_boundary_dropped', AR, '(?!\\w)', '', tests=AR_TESTS),
    Mutation('ar_transfer_replacement_looked_up_wrongly', AR, 'mapping.entity_mappings[found.group(0)]', 'found.group(0)', tests=AR_TESTS),
    Mutation('ar_transfer_skipped_without_keys', AR, 'if keys:\n            keys.sort', 'if not keys:\n            keys.sort', tests=AR_TESTS),
    Mutation('ar_reason_ignores_entities', AR, 'if len(entities) >= 2:', 'if False:', tests=AR_TESTS),
    Mutation('ar_reason_needs_three_entities', AR, 'if len(entities) >= 2:', 'if len(entities) > 2:', tests=AR_TESTS),
    Mutation('ar_reason_one_entity_enough', AR, 'if len(entities) >= 2:', 'if len(entities) >= 1:', tests=AR_TESTS),
    Mutation('ar_reason_swaps_entities', AR, '"entity1": entities[0], "entity2": entities[1]', '"entity1": entities[1], "entity2": entities[0]', tests=AR_TESTS),
    Mutation('ar_reason_overwrites_real_names', AR, 'names.get(e1, e1)', 'entities[0]', tests=AR_TESTS),
    Mutation('ar_reason_skips_transfer', AR, 'solution = self.transfer_solution(mapping)', 'solution = None', tests=AR_TESTS),
    Mutation('ar_reason_returns_none_early', AR, 'if not mapping:\n            return None\n\n        # Transferir', 'if True:\n            return None\n\n        # Transferir', tests=AR_TESTS),
    Mutation('ar_entities_limit_changed', AR, 'return entities[:5]', 'return entities[:4]', tests=AR_TESTS),
    Mutation('ar_entities_strip_dropped', AR, "w.strip('.,!?')", 'w', tests=AR_TESTS),
    Mutation('ar_entities_len_guard_dropped', AR, 'and len(w) > 1', 'and len(w) > 0', tests=AR_TESTS),
    Mutation('ar_relation_similar_dropped', AR, 'if "similar to" in text.lower():', 'if False:', tests=AR_TESTS),
    Mutation('ar_relation_causes_dropped', AR, 'if "causes" in text.lower():', 'if False:', tests=AR_TESTS),
    Mutation('ar_relation_part_of_dropped', AR, 'if "part of" in text.lower():', 'if False:', tests=AR_TESTS),
    Mutation('ar_relations_case_sensitive', AR, 'if "causes" in text.lower():', 'if "causes" in text:', tests=AR_TESTS),
    Mutation('ar_stats_rate_divisor_unguarded', AR, 'max(1, self.total_analogies_found)', 'self.total_analogies_found', tests=AR_TESTS),
    Mutation('ar_stats_known_dropped', AR, '"known_situations": len(self.known_situations)', '"known_situations": 0', tests=AR_TESTS),
    Mutation('ar_collaborator_not_stored', AR, 'self.memory = memory', 'self.memory = None', tests=AR_TESTS),
    Mutation("ar_module_pulls_monolith", AR, "import uuid\n",
             "import uuid\nimport core.constitutional_brain  # noqa: F401\n", tests=AR_TESTS),
    Mutation("ar_monolith_stops_reexporting", "core/constitutional_brain.py",
             "from core.cognitivo.analogical_reasoning import (  # noqa: E402,F401  (strangler: extraído, reexportado aqui)\n"
             "    AnalogyMapping,\n"
             "    AnalogySituation,\n"
             "    RealAnalogicalReasoningSystem,\n"
             ")\n",
             "from core.cognitivo.analogical_reasoning import (  # noqa: E402,F401  (strangler: extraído, reexportado aqui)\n"
             "    AnalogyMapping,\n"
             "    AnalogySituation,\n"
             "    RealAnalogicalReasoningSystem as _RealAnalogicalReasoningSystem,\n"
             ")\n"
             "RealAnalogicalReasoningSystem = type(\"RealAnalogicalReasoningSystem\", (_RealAnalogicalReasoningSystem,), {})\n",
             tests=AR_TESTS),
    Mutation("ar_package_stops_reexporting", "core/cognitivo/__init__.py",
             "from core.cognitivo.analogical_reasoning import (\n"
             "    AnalogyMapping,\n"
             "    AnalogySituation,\n"
             "    RealAnalogicalReasoningSystem,\n"
             ")\n",
             "from core.cognitivo.analogical_reasoning import (\n"
             "    AnalogyMapping,\n"
             "    AnalogySituation,\n"
             "    RealAnalogicalReasoningSystem as _RealAnalogicalReasoningSystem,\n"
             ")\n"
             "RealAnalogicalReasoningSystem = type(\"RealAnalogicalReasoningSystem\", (_RealAnalogicalReasoningSystem,), {})\n",
             tests=AR_TESTS),
    Mutation('cm_dimension_dropped', CM, '            "social"       # Contexto social\n', '            # Contexto social\n', tests=CM_TESTS),
    Mutation('cm_dimension_order_swapped', CM, '"location",    # Onde\n            "time",        # Quando', '"time",        # Quando\n            "location",    # Onde', tests=CM_TESTS),
    Mutation('cm_missing_value_not_unknown', CM, 'context.get(dim, "unknown")', 'context.get(dim, "")', tests=CM_TESTS),
    Mutation('cm_hash_modulus_changed', CM, '% 100 / 100.0', '% 101 / 100.0', tests=CM_TESTS),
    Mutation('cm_encoding_hash_builtin', CM, 'int(digest[:8], 16) % 100 / 100.0', 'hash(digest) % 100 / 100.0', tests=CM_TESTS),
    Mutation('cm_encoding_of_repr', CM, 'hashlib.sha256(str(value).encode', 'hashlib.sha256(repr(value).encode', tests=CM_TESTS),
    Mutation('cm_encoding_md5', CM, 'hashlib.sha256(', 'hashlib.md5(', tests=CM_TESTS),
    Mutation('cm_encoding_surrogates_strict', CM, '"utf-8", "surrogatepass"', '"utf-8", "replace"', tests=CM_TESTS),
    Mutation('cm_encoding_digest_slice', CM, 'digest[:8]', 'digest[:6]', tests=CM_TESTS),
    Mutation('cm_match_empty_guard_dropped', CM, 'if not vec1 or not vec2:\n            return 0.0\n\n        indexes', 'if False:\n            return 0.0\n\n        indexes', tests=CM_TESTS),
    Mutation('cm_match_one_empty_only', CM, 'if not vec1 or not vec2:\n            return 0.0\n\n        indexes', 'if not vec1 and not vec2:\n            return 0.0\n\n        indexes', tests=CM_TESTS),
    Mutation('cm_match_default_indexes_max', CM, 'range(min(len(vec1), len(vec2)))', 'range(max(len(vec1), len(vec2)))', tests=CM_TESTS),
    Mutation('cm_match_default_indexes_ignored', CM, 'if cue_indexes is None else cue_indexes', 'if True else cue_indexes', tests=CM_TESTS),
    Mutation('cm_match_no_cue_scores_zero', CM, 'if not indexes:\n            return 1.0', 'if not indexes:\n            return 0.0', tests=CM_TESTS),
    Mutation('cm_match_no_cue_guard_dropped', CM, 'if not indexes:\n            return 1.0', 'if False:\n            return 1.0', tests=CM_TESTS),
    Mutation('cm_match_counts_differences', CM, 'if vec1[i] == vec2[i]', 'if vec1[i] != vec2[i]', tests=CM_TESTS),
    Mutation('cm_match_denominator_fixed', CM, '/ len(indexes)', '/ 5', tests=CM_TESTS),
    Mutation('cm_retrieval_cues_all_dimensions', CM, 'if dim in context]', 'if True]', tests=CM_TESTS),
    Mutation('cm_retrieval_cues_dropped', CM, 'retrieval_vector,\n                cued\n', 'retrieval_vector\n', tests=CM_TESTS),
    Mutation('cm_retrieval_uses_cosine', CM, 'self.context_encoder.compute_match(', 'self.context_encoder.compute_similarity(', tests=CM_TESTS),
    Mutation('cm_retrieval_score_ignores_context', CM, 'match_score = similarity\n', 'match_score = 1.0\n', tests=CM_TESTS),
    Mutation('cm_retrieval_query_score_multiplied', CM, 'match_score = (similarity + content_match) / 2.0', 'match_score = similarity * content_match', tests=CM_TESTS),
    Mutation('cm_retrieval_query_miss_value', CM, '1.0 if query_lower in content_lower else 0.3', '1.0 if query_lower in content_lower else 0.0', tests=CM_TESTS),
    Mutation('cm_similarity_empty_guard_dropped', CM, 'if not vec1 or not vec2:\n            return 0.0\n\n        # Similaridade', 'if False:\n            return 0.0\n\n        # Similaridade', tests=CM_TESTS),
    Mutation('cm_similarity_one_empty_only', CM, 'if not vec1 or not vec2:\n            return 0.0\n\n        # Similaridade', 'if not vec1 and not vec2:\n            return 0.0\n\n        # Similaridade', tests=CM_TESTS),
    Mutation('cm_similarity_not_normalised', CM, 'return dot_product / (mag1 * mag2)', 'return dot_product', tests=CM_TESTS),
    Mutation('cm_similarity_zero_guard_dropped', CM, 'if mag1 == 0 or mag2 == 0:', 'if False:', tests=CM_TESTS),
    Mutation('cm_similarity_zero_guard_and', CM, 'if mag1 == 0 or mag2 == 0:', 'if mag1 == 0 and mag2 == 0:', tests=CM_TESTS),
    Mutation('cm_similarity_dot_wrong', CM, 'a * b for a, b in zip(vec1, vec2)', 'a + b for a, b in zip(vec1, vec2)', tests=CM_TESTS),
    Mutation('cm_set_context_vector_dropped', CM, 'self.current_context_vector = self.context_encoder.encode_context(context)', 'pass', tests=CM_TESTS),
    Mutation('cm_set_context_copied', CM, 'self.current_context = context\n', 'self.current_context = dict(context)\n', tests=CM_TESTS),
    Mutation('cm_store_ignores_current_context', CM, 'if context is None:\n            context = self.current_context\n\n        # Codificar contexto\n', 'if context is None:\n            context = {}\n\n        # Codificar contexto\n', tests=CM_TESTS),
    Mutation('cm_store_context_copied', CM, '            context=context,\n            context_vector', '            context=dict(context),\n            context_vector', tests=CM_TESTS),
    Mutation('cm_store_not_appended', CM, 'self.contextual_memories.append(memory)', 'pass', tests=CM_TESTS),
    Mutation('cm_encoding_counter_dropped', CM, 'self.total_encodings += 1', 'self.total_encodings += 0', tests=CM_TESTS),
    Mutation('cm_ltm_always_called', CM, 'if self.ltm:', 'if True:', tests=CM_TESTS),
    Mutation('cm_ltm_content_not_str', CM, 'str(content),\n                "contextual"', 'content,\n                "contextual"', tests=CM_TESTS),
    Mutation('cm_ltm_importance_changed', CM, 'importance=0.7', 'importance=0.5', tests=CM_TESTS),
    Mutation('cm_ltm_kind_changed', CM, '"contextual",\n                importance', '"context",\n                importance', tests=CM_TESTS),
    Mutation('cm_retrieval_ranked_ascending', CM, 'matches.sort(key=lambda m: m.match_score, reverse=True)', 'matches.sort(key=lambda m: m.match_score)', tests=CM_TESTS),
    Mutation('cm_retrieval_unsorted', CM, 'matches.sort(key=lambda m: m.match_score, reverse=True)', 'pass', tests=CM_TESTS),
    Mutation('cm_threshold_strict', CM, 'if match_score >= threshold:', 'if match_score > threshold:', tests=CM_TESTS),
    Mutation('cm_default_threshold_changed', CM, 'threshold: float = 0.5)', 'threshold: float = 0.6)', tests=CM_TESTS),
    Mutation('cm_score_not_averaged', CM, '(similarity + content_match) / 2.0', 'similarity + content_match', tests=CM_TESTS),
    Mutation('cm_score_ignores_content', CM, '(similarity + content_match) / 2.0', 'similarity', tests=CM_TESTS),
    Mutation('cm_query_mismatch_weight_changed', CM, 'else 0.3', 'else 0.2', tests=CM_TESTS),
    Mutation('cm_query_case_sensitive', CM, 'query_lower = str(query).lower()', 'query_lower = str(query)', tests=CM_TESTS),
    Mutation('cm_content_case_sensitive', CM, 'content_lower = str(memory.content).lower()', 'content_lower = str(memory.content)', tests=CM_TESTS),
    Mutation('cm_query_ignored', CM, '            if query:\n                query_lower', '            if False:\n                query_lower', tests=CM_TESTS),
    Mutation('cm_retrieval_count_dropped', CM, 'memory.retrieval_count += 1', 'pass', tests=CM_TESTS),
    Mutation('cm_retrieval_count_always', CM, '                # Incrementar retrieval count\n                memory.retrieval_count += 1', '                pass\n            memory.retrieval_count += 1', tests=CM_TESTS),
    Mutation('cm_retrieval_counter_dropped', CM, 'self.total_retrievals += 1\n', 'self.total_retrievals += 0\n', tests=CM_TESTS),
    Mutation('cm_matched_counter_always', CM, 'if matches:\n            self.context_matched_retrievals += 1', 'self.context_matched_retrievals += 1', tests=CM_TESTS),
    Mutation('cm_retrieval_ignores_current_context', CM, '            context = self.current_context\n\n        # Codificar contexto de retrieval', '            context = {}\n\n        # Codificar contexto de retrieval', tests=CM_TESTS),
    Mutation('cm_features_equality_dropped', CM, 'if encoding_context[key] == retrieval_context[key]:', 'if True:', tests=CM_TESTS),
    Mutation('cm_features_membership_dropped', CM, 'if key in retrieval_context:\n                if', 'if True:\n                if', tests=CM_TESTS),
    Mutation('cm_features_iterates_retrieval', CM, 'for key in encoding_context:', 'for key in retrieval_context:', tests=CM_TESTS),
    Mutation('cm_reinstate_missing_raises', CM, 'if not memory:\n            return None', 'if not memory:\n            raise KeyError(memory_id)', tests=CM_TESTS),
    Mutation('cm_reinstate_does_not_set_context', CM, 'self.set_current_context(memory.context)', 'pass', tests=CM_TESTS),
    Mutation('cm_reinstate_returns_none', CM, 'return memory.context\n', 'return None\n', tests=CM_TESTS),
    Mutation('cm_cues_format_changed', CM, 'f"{key}={value}"', 'f"{key}:{value}"', tests=CM_TESTS),
    Mutation('cm_cues_values_only', CM, 'f"{key}={value}"', 'f"{value}"', tests=CM_TESTS),
    Mutation('cm_specificity_threshold_raised', CM, 'threshold=0.0)', 'threshold=0.5)', tests=CM_TESTS),
    Mutation('cm_specificity_missing_returns_one', CM, '        return 0.0\n\n    def get_statistics', '        return 1.0\n\n    def get_statistics', tests=CM_TESTS),
    Mutation('cm_specificity_wrong_context', CM, 'self.retrieve_by_context(content, retrieval_context', 'self.retrieve_by_context(content, encoding_context', tests=CM_TESTS),
    Mutation('cm_stats_rate_unguarded', CM, 'max(1, self.total_retrievals)', 'self.total_retrievals', tests=CM_TESTS),
    Mutation('cm_stats_rate_always_computed', CM, 'if self.total_retrievals > 0\n            else 0.0', 'if True\n            else 0.0', tests=CM_TESTS),
    Mutation('cm_stats_dimensions_dropped', CM, '"current_context_dimensions": len(self.current_context)', '"current_context_dimensions": 0', tests=CM_TESTS),
    Mutation('cm_stats_stored_dropped', CM, '"stored_memories": len(self.contextual_memories)', '"stored_memories": self.total_encodings', tests=CM_TESTS),
    Mutation('cm_collaborator_not_stored', CM, 'self.wm = working_memory', 'self.wm = None', tests=CM_TESTS),
    Mutation('cm_banner_dropped', CM, 'print("🧠🔍 POST 14', 'pass  # print("🧠🔍 POST 14', tests=CM_TESTS),
    Mutation("cm_module_pulls_monolith", CM, "import uuid\n",
             "import uuid\nimport core.constitutional_brain  # noqa: F401\n", tests=CM_TESTS),
    Mutation("cm_monolith_stops_reexporting", "core/constitutional_brain.py",
             "from core.cognitivo.contextual_memory import (  # noqa: E402,F401  (strangler: extraído, reexportado aqui)\n"
             "    ContextEncoder,\n"
             "    ContextMatch,\n"
             "    ContextualMemory,\n"
             "    RealContextualMemorySystem,\n"
             ")\n",
             "from core.cognitivo.contextual_memory import (  # noqa: E402,F401  (strangler: extraído, reexportado aqui)\n"
             "    ContextEncoder,\n"
             "    ContextMatch,\n"
             "    ContextualMemory,\n"
             "    RealContextualMemorySystem as _RealContextualMemorySystem,\n"
             ")\n"
             "RealContextualMemorySystem = type(\"RealContextualMemorySystem\", (_RealContextualMemorySystem,), {})\n",
             tests=CM_TESTS),
    Mutation("cm_package_stops_reexporting", "core/cognitivo/__init__.py",
             "from core.cognitivo.contextual_memory import (\n"
             "    ContextEncoder,\n"
             "    ContextMatch,\n"
             "    ContextualMemory,\n"
             "    RealContextualMemorySystem,\n"
             ")\n",
             "from core.cognitivo.contextual_memory import (\n"
             "    ContextEncoder,\n"
             "    ContextMatch,\n"
             "    ContextualMemory,\n"
             "    RealContextualMemorySystem as _RealContextualMemorySystem,\n"
             ")\n"
             "RealContextualMemorySystem = type(\"RealContextualMemorySystem\", (_RealContextualMemorySystem,), {})\n",
             tests=CM_TESTS),
    Mutation('ew_valence_default_changed', EW, "emotional_context.get('valence', 0.0)", "emotional_context.get('valence', 0.1)", tests=EW_TESTS),
    Mutation('ew_arousal_default_changed', EW, "emotional_context.get('arousal', 0.0)", "emotional_context.get('arousal', 0.1)", tests=EW_TESTS),
    Mutation('ew_emotion_guard_dropped', EW, "if self.emotion and 'agent_id' in emotional_context:", "if 'agent_id' in emotional_context:", tests=EW_TESTS),
    Mutation('ew_agent_guard_dropped', EW, "if self.emotion and 'agent_id' in emotional_context:", 'if self.emotion:', tests=EW_TESTS),
    Mutation('ew_agent_membership_dropped', EW, 'if agent_id in self.emotion.emotional_states:', 'if True:', tests=EW_TESTS),
    Mutation('ew_state_valence_not_used', EW, 'valence = state.pleasure', 'pass', tests=EW_TESTS),
    Mutation('ew_state_arousal_not_used', EW, 'arousal = state.arousal', 'pass', tests=EW_TESTS),
    Mutation('ew_state_valence_from_arousal', EW, 'valence = state.pleasure', 'valence = state.arousal', tests=EW_TESTS),
    Mutation('ew_intensity_not_normalised', EW, 'math.sqrt(valence**2 + arousal**2) / math.sqrt(2)', 'math.sqrt(valence**2 + arousal**2)', tests=EW_TESTS),
    Mutation('ew_intensity_sum_not_euclidean', EW, 'math.sqrt(valence**2 + arousal**2)', 'abs(valence) + abs(arousal)', tests=EW_TESTS),
    Mutation('ew_intensity_ignores_valence', EW, 'math.sqrt(valence**2 + arousal**2)', 'math.sqrt(arousal**2)', tests=EW_TESTS),
    Mutation('ew_intensity_ignores_arousal', EW, 'math.sqrt(valence**2 + arousal**2)', 'math.sqrt(valence**2)', tests=EW_TESTS),
    Mutation('ew_boost_base_changed', EW, 'consolidation_boost = 1.0 + (arousal', 'consolidation_boost = 0.0 + (arousal', tests=EW_TESTS),
    Mutation('ew_boost_ignores_factor', EW, '(arousal * self.arousal_consolidation_factor)', 'arousal', tests=EW_TESTS),
    Mutation('ew_boost_factor_changed', EW, 'self.arousal_consolidation_factor = 2.0', 'self.arousal_consolidation_factor = 1.0', tests=EW_TESTS),
    Mutation('ew_priority_factor_changed', EW, 'emotional_intensity * 1.5', 'emotional_intensity * 1.0', tests=EW_TESTS),
    Mutation('ew_weight_not_stored', EW, 'self.emotional_weights[memory_id] = weight', 'pass', tests=EW_TESTS),
    Mutation('ew_counter_dropped', EW, 'self.total_emotional_memories += 1', 'self.total_emotional_memories += 0', tests=EW_TESTS),
    Mutation('ew_stats_update_dropped', EW, '        # Update statistics\n        self._update_statistics()\n', '        # Update statistics\n', tests=EW_TESTS),
    Mutation('ew_high_arousal_strict_changed', EW, 'if arousal > 0.7:', 'if arousal >= 0.7:', tests=EW_TESTS),
    Mutation('ew_high_arousal_threshold_changed', EW, 'if arousal > 0.7:', 'if arousal > 0.8:', tests=EW_TESTS),
    Mutation('ew_high_arousal_counter_dropped', EW, 'self.high_arousal_count += 1', 'self.high_arousal_count += 0', tests=EW_TESTS),
    Mutation('ew_average_not_divided', EW, 'sum(intensities) / len(intensities)', 'sum(intensities)', tests=EW_TESTS),
    Mutation('ew_average_guard_dropped', EW, 'if self.emotional_weights:\n            intensities', 'if True:\n            intensities', tests=EW_TESTS),
    Mutation('ew_unknown_consolidation_changed', EW, 'return 1.0  # Sem boost', 'return 0.0  # Sem boost', tests=EW_TESTS),
    Mutation('ew_consolidation_returns_priority', EW, 'return weight.consolidation_boost', 'return weight.recall_priority', tests=EW_TESTS),
    Mutation('ew_base_score_changed', EW, 'base_score = 1.0', 'base_score = 0.5', tests=EW_TESTS),
    Mutation('ew_untagged_dropped', EW, 'scored_memories.append((mem_id, 0.0))', 'pass', tests=EW_TESTS),
    Mutation('ew_untagged_score_restored', EW, 'scored_memories.append((mem_id, 0.0))', 'scored_memories.append((mem_id, base_score))', tests=EW_TESTS),
    Mutation('ew_untagged_score_half', EW, 'scored_memories.append((mem_id, 0.0))', 'scored_memories.append((mem_id, 0.5))', tests=EW_TESTS),
    Mutation('ew_untagged_score_negative', EW, 'scored_memories.append((mem_id, 0.0))', 'scored_memories.append((mem_id, -1.0))', tests=EW_TESTS),
    Mutation('ew_clamp_valence_dropped', EW, 'valence = self._clamp_to_domain(valence, -1.0, 1.0)', 'pass', tests=EW_TESTS),
    Mutation('ew_clamp_arousal_dropped', EW, 'arousal = self._clamp_to_domain(arousal, 0.0, 1.0)', 'pass', tests=EW_TESTS),
    Mutation('ew_clamp_valence_low_bound_changed', EW, '_clamp_to_domain(valence, -1.0, 1.0)', '_clamp_to_domain(valence, -0.9, 1.0)', tests=EW_TESTS),
    Mutation('ew_clamp_valence_high_bound_changed', EW, '_clamp_to_domain(valence, -1.0, 1.0)', '_clamp_to_domain(valence, -1.0, 0.9)', tests=EW_TESTS),
    Mutation('ew_clamp_arousal_low_bound_changed', EW, '_clamp_to_domain(arousal, 0.0, 1.0)', '_clamp_to_domain(arousal, 0.1, 1.0)', tests=EW_TESTS),
    Mutation('ew_clamp_arousal_high_bound_changed', EW, '_clamp_to_domain(arousal, 0.0, 1.0)', '_clamp_to_domain(arousal, 0.0, 0.9)', tests=EW_TESTS),
    Mutation('ew_clamp_arousal_low_bound_to_valence_domain', EW, '_clamp_to_domain(arousal, 0.0, 1.0)', '_clamp_to_domain(arousal, -1.0, 1.0)', tests=EW_TESTS),
    Mutation('ew_clamp_valence_reads_arousal', EW, 'valence = self._clamp_to_domain(valence, -1.0, 1.0)', 'valence = self._clamp_to_domain(arousal, -1.0, 1.0)', tests=EW_TESTS),
    Mutation('ew_clamp_arousal_reads_valence', EW, 'arousal = self._clamp_to_domain(arousal, 0.0, 1.0)', 'arousal = self._clamp_to_domain(valence, 0.0, 1.0)', tests=EW_TESTS),
    Mutation('ew_clamp_low_inclusive', EW, 'if value < low:', 'if value <= low:', tests=EW_TESTS),
    Mutation('ew_clamp_high_inclusive', EW, 'if value > high:', 'if value >= high:', tests=EW_TESTS),
    Mutation('ew_clamp_low_condition_inverted', EW, 'if value < low:', 'if value > low:', tests=EW_TESTS),
    Mutation('ew_clamp_high_condition_inverted', EW, 'if value > high:', 'if value < high:', tests=EW_TESTS),
    Mutation('ew_clamp_low_returns_high', EW, '            return low\n', '            return high\n', tests=EW_TESTS),
    Mutation('ew_clamp_high_returns_low', EW, '            return high\n', '            return low\n', tests=EW_TESTS),
    Mutation('ew_clamp_in_domain_converted', EW, '        return value\n', '        return float(value)\n', tests=EW_TESTS),
    Mutation('ew_clamp_low_branch_dropped', EW, 'if value < low:\n            return low\n        if value > high:', 'if False:\n            return low\n        if value > high:', tests=EW_TESTS),
    Mutation('ew_clamp_block_removed', EW, '        # Limitar ao domínio declarado (valência -1 a +1, arousal 0 a 1)\n        valence = self._clamp_to_domain(valence, -1.0, 1.0)\n        arousal = self._clamp_to_domain(arousal, 0.0, 1.0)\n', '', tests=EW_TESTS),
    Mutation('ew_clamp_skips_agent_valence', EW, 'valence = self._clamp_to_domain(valence, -1.0, 1.0)', "valence = self._clamp_to_domain(valence, -1.0, 1.0) if 'agent_id' not in emotional_context else valence", tests=EW_TESTS),
    Mutation('ew_clamp_skips_agent_arousal', EW, 'arousal = self._clamp_to_domain(arousal, 0.0, 1.0)', "arousal = self._clamp_to_domain(arousal, 0.0, 1.0) if 'agent_id' not in emotional_context else arousal", tests=EW_TESTS),
    Mutation('ew_clamp_ignores_subclass_hook', EW, 'valence = self._clamp_to_domain(valence, -1.0, 1.0)', 'valence = RealEmotionalMemoryWeighting._clamp_to_domain(valence, -1.0, 1.0)', tests=EW_TESTS),
    Mutation('ew_priority_not_multiplied', EW, 'score = base_score * weight.recall_priority', 'score = weight.recall_priority + base_score', tests=EW_TESTS),
    Mutation('ew_query_guard_dropped', EW, "if emotional_query and 'valence' in emotional_query:", 'if emotional_query:', tests=EW_TESTS),
    Mutation('ew_query_ignored', EW, "if emotional_query and 'valence' in emotional_query:", 'if False:', tests=EW_TESTS),
    Mutation('ew_similarity_not_inverted', EW, 'valence_similarity = 1.0 - abs(query_valence - weight.valence)', 'valence_similarity = abs(query_valence - weight.valence)', tests=EW_TESTS),
    Mutation('ew_similarity_signed', EW, '1.0 - abs(query_valence - weight.valence)', '1.0 - (query_valence - weight.valence)', tests=EW_TESTS),
    Mutation('ew_valence_sensitivity_ignored', EW, '(1.0 + valence_similarity * self.valence_sensitivity)', '(1.0 + valence_similarity)', tests=EW_TESTS),
    Mutation('ew_valence_sensitivity_changed', EW, 'self.valence_sensitivity = 0.8', 'self.valence_sensitivity = 0.5', tests=EW_TESTS),
    Mutation('ew_score_added_not_multiplied', EW, 'score *= (1.0 + valence_similarity', 'score += (1.0 + valence_similarity', tests=EW_TESTS),
    Mutation('ew_recall_sorted_ascending', EW, 'scored_memories.sort(key=lambda x: x[1], reverse=True)', 'scored_memories.sort(key=lambda x: x[1])', tests=EW_TESTS),
    Mutation('ew_recall_unsorted', EW, 'scored_memories.sort(key=lambda x: x[1], reverse=True)', 'pass', tests=EW_TESTS),
    Mutation('ew_valence_threshold_strict', EW, 'if valence_diff <= threshold:', 'if valence_diff < threshold:', tests=EW_TESTS),
    Mutation('ew_valence_default_threshold_changed', EW, 'threshold: float = 0.3,', 'threshold: float = 0.4,', tests=EW_TESTS),
    Mutation('ew_valence_default_limit_changed', EW, 'limit: int = 10)', 'limit: int = 5)', tests=EW_TESTS),
    Mutation('ew_valence_similarity_changed', EW, 'similarity = 1.0 - valence_diff', 'similarity = valence_diff', tests=EW_TESTS),
    Mutation('ew_valence_unsorted', EW, 'candidates.sort(key=lambda x: x[1], reverse=True)', 'pass', tests=EW_TESTS),
    Mutation('ew_valence_sorted_ascending', EW, 'candidates.sort(key=lambda x: x[1], reverse=True)', 'candidates.sort(key=lambda x: x[1])', tests=EW_TESTS),
    Mutation('ew_valence_limit_ignored', EW, 'candidates[:limit]', 'candidates', tests=EW_TESTS),
    Mutation('ew_valence_diff_signed', EW, 'valence_diff = abs(target_valence - weight.valence)', 'valence_diff = target_valence - weight.valence', tests=EW_TESTS),
    Mutation('ew_profile_missing_flag_changed', EW, 'return {"has_emotional_weight": False}', 'return {"has_emotional_weight": True}', tests=EW_TESTS),
    Mutation('ew_profile_category_dropped', EW, '"emotional_category": self._categorize_emotion(weight.valence, weight.arousal)', '"emotional_category": "neutral"', tests=EW_TESTS),
    Mutation('ew_profile_intensity_key_changed', EW, '"intensity": weight.emotional_intensity', '"intensity": weight.recall_priority', tests=EW_TESTS),
    Mutation('ew_category_arousal_high_changed', EW, 'if arousal > 0.6:', 'if arousal >= 0.6:', tests=EW_TESTS),
    Mutation('ew_category_arousal_low_changed', EW, 'elif arousal < 0.3:', 'elif arousal <= 0.3:', tests=EW_TESTS),
    Mutation('ew_category_positive_strict_changed', EW, 'if valence > 0.3:\n                return "excited_positive"', 'if valence >= 0.3:\n                return "excited_positive"', tests=EW_TESTS),
    Mutation('ew_category_negative_changed', EW, 'elif valence < -0.3:\n                return "distressed_negative"', 'elif valence < -0.2:\n                return "distressed_negative"', tests=EW_TESTS),
    Mutation('ew_category_high_neutral_renamed', EW, 'return "high_arousal_neutral"', 'return "neutral"', tests=EW_TESTS),
    Mutation('ew_category_calm_swapped', EW, 'return "calm_positive"', 'return "sad_negative"', tests=EW_TESTS),
    Mutation('ew_category_sad_swapped', EW, 'return "sad_negative"', 'return "calm_positive"', tests=EW_TESTS),
    Mutation('ew_category_low_neutral_renamed', EW, 'return "low_arousal_neutral"', 'return "neutral"', tests=EW_TESTS),
    Mutation('ew_category_pleasant_swapped', EW, 'return "pleasant"', 'return "unpleasant"', tests=EW_TESTS),
    Mutation('ew_category_unpleasant_swapped', EW, 'return "unpleasant"', 'return "pleasant"', tests=EW_TESTS),
    Mutation('ew_stats_weighted_dropped', EW, '"weighted_memories": len(self.emotional_weights)', '"weighted_memories": self.total_emotional_memories', tests=EW_TESTS),
    Mutation('ew_stats_high_arousal_dropped', EW, '"high_arousal_count": self.high_arousal_count', '"high_arousal_count": 0', tests=EW_TESTS),
    Mutation('ew_collaborator_not_stored', EW, 'self.memory = memory_system', 'self.memory = None', tests=EW_TESTS),
    Mutation('ew_emotion_not_stored', EW, 'self.emotion = emotion_system', 'self.emotion = None', tests=EW_TESTS),
    Mutation('ew_timestamp_constant', EW, 'timestamp=time.time()', 'timestamp=0.0', tests=EW_TESTS),
    Mutation('ew_banner_dropped', EW, 'print("💗📝 POST 56', 'pass  # print("💗📝 POST 56', tests=EW_TESTS),
    Mutation("ew_module_pulls_monolith", EW, "import math\n",
             "import math\nimport core.constitutional_brain  # noqa: F401\n", tests=EW_TESTS),
    Mutation("ew_monolith_stops_reexporting", "core/constitutional_brain.py",
             "from core.cognitivo.emotional_memory_weighting import (  # noqa: E402,F401  (strangler: extraído, reexportado aqui)\n"
             "    EmotionalMemoryWeight,\n"
             "    RealEmotionalMemoryWeighting,\n"
             ")\n",
             "from core.cognitivo.emotional_memory_weighting import (  # noqa: E402,F401  (strangler: extraído, reexportado aqui)\n"
             "    EmotionalMemoryWeight,\n"
             "    RealEmotionalMemoryWeighting as _RealEmotionalMemoryWeighting,\n"
             ")\n"
             "RealEmotionalMemoryWeighting = type(\"RealEmotionalMemoryWeighting\", (_RealEmotionalMemoryWeighting,), {})\n",
             tests=EW_TESTS),
    Mutation("ew_package_stops_reexporting", "core/cognitivo/__init__.py",
             "from core.cognitivo.emotional_memory_weighting import (\n"
             "    EmotionalMemoryWeight,\n"
             "    RealEmotionalMemoryWeighting,\n"
             ")\n",
             "from core.cognitivo.emotional_memory_weighting import (\n"
             "    EmotionalMemoryWeight,\n"
             "    RealEmotionalMemoryWeighting as _RealEmotionalMemoryWeighting,\n"
             ")\n"
             "RealEmotionalMemoryWeighting = type(\"RealEmotionalMemoryWeighting\", (_RealEmotionalMemoryWeighting,), {})\n",
             tests=EW_TESTS),
    # RT1–RT7: CentralRouter fail-closed (segurança e módulos obrigatórios)
    Mutation("rt_block_skipped", BRAIN, '            if blocked is not None:\n', '            if False:\n', tests=RT_TESTS),
    Mutation("rt_detected_ignored", BRAIN, '            if verdict:\n', '            if False:\n', tests=RT_TESTS),
    Mutation("rt_jb_failure_ignored", BRAIN, '            if not result.success:\n                return {"error": "JAILBREAK_CHECK_FAILED"', '            if False:\n                return {"error": "JAILBREAK_CHECK_FAILED"', tests=RT_TESTS),
    Mutation("rt_no_verdict_ignored", BRAIN, '            if verdict is self._NO_VERDICT:\n', '            if False:\n', tests=RT_TESTS),
    Mutation("rt_dict_verdict_ignored", BRAIN, 'verdict = data.get("detected", self._NO_VERDICT)', 'verdict = self._NO_VERDICT', tests=RT_TESTS),
    Mutation("rt_degraded_always_false", BRAIN, 'final_result["degraded"] = bool(failed_modules)', 'final_result["degraded"] = False', tests=RT_TESTS),
    Mutation("rt_failed_modules_empty", BRAIN, 'final_result["failed_modules"] = failed_modules', 'final_result["failed_modules"] = []', tests=RT_TESTS),
    Mutation("rt_degraded_cached", BRAIN, '        if cacheable and not failed_modules:\n', '        if cacheable:\n', tests=RT_TESTS),
    Mutation("rt_failed_names_inverted", BRAIN, 'if not result.success and result.module.value not in names:', 'if result.success and result.module.value not in names:', tests=RT_TESTS),
    Mutation("rt_blocked_success_true", BRAIN, '"success": False,\n            "error": blocked["error"],', '"success": True,\n            "error": blocked["error"],', tests=RT_TESTS),
    Mutation("rt_blocked_not_degraded", BRAIN, '"degraded": True,\n            "failed_modules": [blocked', '"degraded": False,\n            "failed_modules": [blocked', tests=RT_TESTS),
    Mutation("rt_blocked_modules_empty", BRAIN, '"failed_modules": [blocked["module"].value],', '"failed_modules": [],', tests=RT_TESTS),
    Mutation("rt_blocked_prompt_untruncated", BRAIN, '"prompt": prompt[:100],\n            "degraded": True,', '"prompt": prompt,\n            "degraded": True,', tests=RT_TESTS),
    Mutation("rt_blocked_wrong_code", BRAIN, '"error": blocked["error"],\n            "reason": blocked["reason"],', '"error": "ETHICS_VIOLATION",\n            "reason": blocked["reason"],', tests=RT_TESTS),
    # BS1–BS10: orçamento fail-closed e Swarm obrigatório além de ETHICAL_DECISION
    Mutation("rt_budget_denied_ignored", BRAIN, '            if allowed is False:\n', '            if False:\n', tests=BS_TESTS),
    Mutation("rt_swarm_rule_off", BRAIN, '        if swarm_required:\n            swarm_ran = False', '        if False:\n            swarm_ran = False', tests=BS_TESTS),
    Mutation("rt_swarm_rule_all_types", BRAIN, '        if swarm_required:\n            swarm_ran = False', '        if True:\n            swarm_ran = False', tests=BS_TESTS),
    Mutation("rt_swarm_success_inverted", BRAIN, '                swarm_ran = True\n                if not result.success:', '                swarm_ran = True\n                if result.success:', tests=BS_TESTS),
    Mutation("bs_budget_failure_ignored", BRAIN, '            if not result.success:\n                return {"error": "BUDGET_CHECK_FAILED"', '            if False:\n                return {"error": "BUDGET_CHECK_FAILED"', tests=BS_TESTS),
    Mutation("bs_budget_no_verdict_ignored", BRAIN, '            if allowed is not True:\n', '            if False:\n', tests=BS_TESTS),
    Mutation("bs_budget_truthy_allowed", BRAIN, '            if allowed is not True:\n', '            if not allowed:\n', tests=BS_TESTS),
    Mutation("bs_budget_default_allowed", BRAIN, 'result.data.get("allowed", self._NO_VERDICT)', 'result.data.get("allowed", True)', tests=BS_TESTS),
    Mutation("bs_budget_non_dict_allowed", BRAIN, 'if isinstance(result.data, dict) else self._NO_VERDICT\n', 'if isinstance(result.data, dict) else True\n', tests=BS_TESTS),
    Mutation("bs_budget_none_as_denied", BRAIN, '            if allowed is False:\n', '            if allowed is False or allowed is None:\n', tests=BS_TESTS),
    Mutation("bs_budget_reason_text_dropped", BRAIN, 'f"budget check failed: {result.error}"', '"budget check failed"', tests=BS_TESTS),
    Mutation("bs_budget_ran_not_tracked", BRAIN, '            budget_ran = True\n', '            budget_ran = False\n', tests=BS_TESTS),
    Mutation("bs_budget_completeness_off", BRAIN, '        if complete and not budget_ran:\n', '        if False and not budget_ran:\n', tests=BS_TESTS),
    Mutation("bs_budget_completeness_early", BRAIN, '        if complete and not budget_ran:\n', '        if not budget_ran:\n', tests=BS_TESTS),
    Mutation("bs_budget_missing_wrong_module", BRAIN, '"module": ModuleType.BUDGET,\n                    "reason": "budget check was not executed"', '"module": ModuleType.LOG,\n                    "reason": "budget check was not executed"', tests=BS_TESTS),
    Mutation("bs_swarm_ran_not_tracked", BRAIN, '                swarm_ran = True\n', '                swarm_ran = False\n', tests=BS_TESTS),
    Mutation("bs_swarm_completeness_off", BRAIN, '            if complete and not swarm_ran:\n', '            if False and not swarm_ran:\n', tests=BS_TESTS),
    Mutation("bs_swarm_completeness_early", BRAIN, '            if complete and not swarm_ran:\n', '            if not swarm_ran:\n', tests=BS_TESTS),
    Mutation("bs_swarm_missing_wrong_module", BRAIN, '"module": ModuleType.SWARM,\n                        "reason": "swarm is mandatory for this request and was not executed"', '"module": ModuleType.LOG,\n                        "reason": "swarm is mandatory for this request and was not executed"', tests=BS_TESTS),
    Mutation("bs_final_check_dropped", BRAIN, 'swarm_required, complete=True)\n        if blocked is not None:', 'swarm_required, complete=True)\n        if False:', tests=BS_TESTS),
    Mutation("bs_final_check_not_complete", BRAIN, 'swarm_required, complete=True)', 'swarm_required, complete=False)', tests=BS_TESTS),
    Mutation("bs_swarm_flag_not_passed", BRAIN, 'self._blocking_decision(all_results, swarm_required)\n', 'self._blocking_decision(all_results, False)\n', tests=BS_TESTS),
    Mutation("bs_swarm_flag_not_passed_final", BRAIN, 'self._blocking_decision(all_results, swarm_required, complete=True)', 'self._blocking_decision(all_results, False, complete=True)', tests=BS_TESTS),
    Mutation("bs_ethical_floor_dropped", BRAIN, '        if request_type == RequestType.ETHICAL_DECISION:\n            return True\n        hook', '        if False:\n            return True\n        hook', tests=BS_TESTS),
    Mutation("bs_hook_missing_mandatory", BRAIN, '        if not callable(hook):\n            return False', '        if not callable(hook):\n            return True', tests=BS_TESTS),
    Mutation("bs_hook_missing_ignored_check", BRAIN, '        if not callable(hook):\n            return False', '        if False:\n            return False', tests=BS_TESTS),
    Mutation("bs_hook_error_not_mandatory", BRAIN, '        except Exception:\n            return True\n', '        except Exception:\n            return False\n', tests=BS_TESTS),
    Mutation("bs_hook_result_ignored", BRAIN, 'return bool(hook(prompt))', 'return False', tests=BS_TESTS),
    Mutation("bs_hook_result_inverted", BRAIN, 'return bool(hook(prompt))', 'return not hook(prompt)', tests=BS_TESTS),
    Mutation("bs_requires_swarm_case_sensitive", BRAIN, '        lowered = prompt.lower()\n        return any(flag in lowered', '        lowered = prompt\n        return any(flag in lowered', tests=BS_TESTS),
    Mutation("bs_requires_swarm_always", BRAIN, 'return any(flag in lowered for flag in self.ethical_red_flags)', 'return True', tests=BS_TESTS),
    Mutation("bs_requires_swarm_never", BRAIN, 'return any(flag in lowered for flag in self.ethical_red_flags)', 'return False', tests=BS_TESTS),
    Mutation("bs_requires_swarm_needs_all", BRAIN, 'return any(flag in lowered for flag in self.ethical_red_flags)', 'return all(flag in lowered for flag in self.ethical_red_flags)', tests=BS_TESTS),
    Mutation("bs_p4_check_off", BRAIN, 'has_ethical_concerns = self.requires_swarm(prompt)', 'has_ethical_concerns = False', tests=BS_TESTS),
    Mutation("bs_swarm_reason_text_dropped", BRAIN, 'f"swarm is mandatory for this request and failed: {result.error}"', '"swarm is mandatory for this request and failed"', tests=BS_TESTS),
    Mutation('rv_think_drops_error', BRAIN, '"success", "error", "reason", "degraded"', '"success", "reason", "degraded"', tests=RV_TESTS),
    Mutation('rv_think_drops_degraded', BRAIN, '"reason", "degraded", "failed_modules", "failed_modules_detail"]', '"reason", "failed_modules", "failed_modules_detail"]', tests=RV_TESTS),
    Mutation('rv_think_drops_failed_modules', BRAIN, '"degraded", "failed_modules", "failed_modules_detail"]', '"degraded", "failed_modules_detail"]', tests=RV_TESTS),
    Mutation('rv_think_drops_detail', BRAIN, '"degraded", "failed_modules", "failed_modules_detail"]', '"degraded", "failed_modules"]', tests=RV_TESTS),
    Mutation('rv_think_drops_success', BRAIN, 'for field in ["success", "error"', 'for field in ["error"', tests=RV_TESTS),
    Mutation('rv_block_not_logged', BRAIN, '        if log_module is not None:\n            try:\n                log_module.log_event("ROUTER_BLOCKED"', '        if False:\n            try:\n                log_module.log_event("ROUTER_BLOCKED"', tests=RV_TESTS),
    Mutation('rv_block_logged_twice', BRAIN, 'log_module.log_event("ROUTER_BLOCKED", {\n', 'log_module.log_event("ROUTER_BLOCKED", {}); log_module.log_event("ROUTER_BLOCKED", {\n', tests=RV_TESTS),
    Mutation('rv_block_log_failure_propagates', BRAIN, '            except Exception as exc:  # o log não pode', '            except ZeroDivisionError as exc:  # o log não pode', tests=RV_TESTS),
    Mutation('rv_block_log_prompt_untruncated', BRAIN, '"prompt": prompt[:100],\n                })', '"prompt": prompt,\n                })', tests=RV_TESTS),
    Mutation('rv_block_log_wrong_module', BRAIN, '"module": blocked["module"].value,\n                    "request_type"', '"module": blocked["error"],\n                    "request_type"', tests=RV_TESTS),
    Mutation('rv_block_log_wrong_request_type', BRAIN, '"request_type": request_type.value,\n                    "prompt"', '"request_type": "x",\n                    "prompt"', tests=RV_TESTS),
    Mutation('rv_block_stats_not_updated', BRAIN, '        self._update_statistics((time.time() - start_time) * 1000, plan, results)\n        return response', '        return response', tests=RV_TESTS),
    Mutation('rv_block_not_counted', BRAIN, 'self.stats["blocked_requests"] = self.stats.get("blocked_requests", 0) + 1', 'pass', tests=RV_TESTS),
    Mutation('rv_block_cause_not_counted', BRAIN, 'by_error[blocked["error"]] += 1', 'pass', tests=RV_TESTS),
    Mutation('rv_block_stats_not_exposed', BRAIN, '"blocked_requests": self.stats.get("blocked_requests", 0),', '"blocked_requests": 0,', tests=RV_TESTS),
    Mutation('rv_block_cause_not_exposed', BRAIN, '"blocked_by_error": dict(self.stats.get("blocked_by_error", {})),', '"blocked_by_error": {},', tests=RV_TESTS),
    Mutation('rv_detail_blocked_wrong_cause', BRAIN, '"failed_modules_detail": [{"module": blocked["module"].value, "error": blocked["reason"]}],', '"failed_modules_detail": [{"module": blocked["module"].value, "error": blocked["error"]}],', tests=RV_TESTS),
    Mutation('rv_detail_cause_empty', BRAIN, 'details.append({"module": result.module.value, "error": str(result.error)})', 'details.append({"module": result.module.value, "error": ""})', tests=RV_TESTS),
    Mutation('rv_detail_dropped', BRAIN, 'final_result["failed_modules_detail"] = self._failed_module_details(all_results)', 'final_result["failed_modules_detail"] = []', tests=RV_TESTS),
    Mutation('rv_detail_duplicates', BRAIN, 'if not result.success and result.module.value not in seen:\n                seen.append', 'if not result.success:\n                seen.append', tests=RV_TESTS),
    Mutation('rv_detail_includes_success', BRAIN, 'if not result.success and result.module.value not in seen:\n                seen.append', 'if result.module.value not in seen:\n                seen.append', tests=RV_TESTS),
    Mutation('sn_banner_dropped', SN, 'print("🧠🕸️ POST 26', 'pass  # print("🧠🕸️ POST 26', tests=SN_TESTS),
    Mutation('sn_kg_not_stored', SN, 'self.kg = knowledge_graph', 'self.kg = None', tests=SN_TESTS),
    Mutation('sn_language_not_stored', SN, 'self.language = language', 'self.language = None', tests=SN_TESTS),
    Mutation('sn_decay_changed', SN, 'self.activation_decay = 0.1', 'self.activation_decay = 0.2', tests=SN_TESTS),
    Mutation('sn_spread_factor_changed', SN, 'self.spread_factor = 0.7', 'self.spread_factor = 0.8', tests=SN_TESTS),
    Mutation('sn_concept_counter_dropped', SN, 'self.total_concepts += 1', 'self.total_concepts += 0', tests=SN_TESTS),
    Mutation('sn_relation_counter_dropped', SN, 'self.total_relations += 1', 'self.total_relations += 0', tests=SN_TESTS),
    Mutation('sn_activation_counter_dropped', SN, 'self.activations_performed += 1', 'self.activations_performed += 0', tests=SN_TESTS),
    Mutation('sn_properties_default_dropped', SN, 'properties = properties or {}', 'properties = properties', tests=SN_TESTS),
    Mutation('sn_properties_copied_on_add', SN, 'properties = properties or {}', 'properties = dict(properties or {})', tests=SN_TESTS),
    Mutation('sn_concept_id_truncated', SN, 'concept_id=str(uuid.uuid4())', 'concept_id=str(uuid.uuid4())[:8]', tests=SN_TESTS),
    Mutation('sn_relation_id_truncated', SN, 'relation_id=str(uuid.uuid4())', 'relation_id=str(uuid.uuid4())[:8]', tests=SN_TESTS),
    Mutation('sn_created_at_monotonic', SN, 'created_at=time.time()', 'created_at=time.monotonic()', tests=SN_TESTS),
    Mutation('sn_created_at_zero', SN, 'created_at=time.time()', 'created_at=0.0', tests=SN_TESTS),
    Mutation('sn_initial_activation_changed', SN, 'activation=0.0,', 'activation=0.1,', tests=SN_TESTS),
    Mutation('sn_concept_not_stored', SN, 'self.concepts[concept.concept_id] = concept', 'pass', tests=SN_TESTS),
    Mutation('sn_relation_not_stored', SN, 'self.relations.append(relation)', 'pass', tests=SN_TESTS),
    Mutation('sn_relation_strength_ignored', SN, 'strength=strength', 'strength=1.0', tests=SN_TESTS),
    Mutation('sn_relation_type_ignored', SN, 'relation_type=relation_type,', 'relation_type="IS-A",', tests=SN_TESTS),
    Mutation('sn_relation_ends_swapped', SN, 'source_id=source.concept_id,\n            target_id=target.concept_id,', 'source_id=target.concept_id,\n            target_id=source.concept_id,', tests=SN_TESTS),
    Mutation('sn_strength_default_changed', SN, 'strength: float = 1.0', 'strength: float = 0.5', tests=SN_TESTS),
    Mutation('sn_find_case_sensitive', SN, 'if concept.label.lower() == label.lower():\n                return concept', 'if concept.label == label:\n                return concept', tests=SN_TESTS),
    Mutation('sn_find_never_reuses', SN, 'if concept.label.lower() == label.lower():\n                return concept', 'if False:\n                return concept', tests=SN_TESTS),
    Mutation('sn_activation_not_clamped', SN, 'concept.activation = min(1.0, activation)', 'concept.activation = activation', tests=SN_TESTS),
    Mutation('sn_activation_clamp_changed', SN, 'concept.activation = min(1.0, activation)', 'concept.activation = min(0.9, activation)', tests=SN_TESTS),
    Mutation('sn_spread_threshold_inclusive', SN, 'if start[relation.source_id] > 0.1:', 'if start[relation.source_id] >= 0.1:', tests=SN_TESTS),
    Mutation('sn_spread_threshold_raised', SN, 'if start[relation.source_id] > 0.1:', 'if start[relation.source_id] > 0.2:', tests=SN_TESTS),
    Mutation('sn_spread_factor_unused', SN, 'start[relation.source_id] * self.spread_factor * relation.strength', 'start[relation.source_id] * relation.strength', tests=SN_TESTS),
    Mutation('sn_spread_strength_unused', SN, 'start[relation.source_id] * self.spread_factor * relation.strength', 'start[relation.source_id] * self.spread_factor', tests=SN_TESTS),
    Mutation('sn_spread_target_unclamped', SN, 'min(1.0, start[target_id] + sum(sorted(amounts)))', 'start[target_id] + sum(sorted(amounts))', tests=SN_TESTS),
    Mutation('sn_spread_overwrites_target', SN, 'min(1.0, start[target_id] + sum(sorted(amounts)))', 'min(1.0, sum(sorted(amounts)))', tests=SN_TESTS),
    Mutation('sn_spread_decay_unused', SN, 'concept.activation = max(0.0, concept.activation - self.activation_decay)', 'pass', tests=SN_TESTS),
    Mutation('sn_spread_decay_floor_dropped', SN, 'concept.activation = max(0.0, concept.activation - self.activation_decay)', 'concept.activation = concept.activation - self.activation_decay', tests=SN_TESTS),
    Mutation('sn_spread_iterations_ignored', SN, 'for _ in range(iterations):', 'for _ in range(1):', tests=SN_TESTS),
    Mutation('sn_spread_result_inclusive', SN, 'if c.activation > 0.1\n        }', 'if c.activation >= 0.1\n        }', tests=SN_TESTS),
    Mutation('sn_spread_result_keyed_by_id', SN, 'c.label: c.activation', 'c.concept_id: c.activation', tests=SN_TESTS),
    Mutation('sn_related_case_sensitive', SN, 'if c.label.lower() == label.lower():\n                source = c', 'if c.label == label:\n                source = c', tests=SN_TESTS),
    Mutation('sn_related_type_ignored', SN, 'if relation_type is None or relation.relation_type == relation_type:', 'if True:', tests=SN_TESTS),
    Mutation('sn_related_none_matches_nothing', SN, 'if relation_type is None or relation.relation_type == relation_type:', 'if relation_type is not None and relation.relation_type == relation_type:', tests=SN_TESTS),
    Mutation('sn_related_reversed_direction', SN, 'if relation.source_id == source.concept_id:', 'if relation.target_id == source.concept_id:', tests=SN_TESTS),
    Mutation('sn_related_returns_sources', SN, 'related_ids.append(relation.target_id)', 'related_ids.append(relation.source_id)', tests=SN_TESTS),
    Mutation('sn_related_creates_missing', SN, 'if not source:\n            return []', 'if not source:\n            self.add_concept(label)\n            return []', tests=SN_TESTS),
    Mutation('sn_inherit_mutates_own_properties', SN, 'inherited = concept.properties.copy()', 'inherited = concept.properties', tests=SN_TESTS),
    Mutation('sn_inherit_deep_copies', SN, 'inherited = concept.properties.copy()', "inherited = __import__('copy').deepcopy(concept.properties)", tests=SN_TESTS),
    Mutation('sn_inherit_parent_overrides', SN, 'if key not in inherited:', 'if True:', tests=SN_TESTS),
    Mutation('sn_inherit_ignores_parents', SN, 'pending = [iter(self.get_related_concepts(concept_label, "IS-A"))]', 'pending = []', tests=SN_FU_TESTS),
    Mutation('sn_inherit_any_relation', SN, 'pending = [iter(self.get_related_concepts(concept_label, "IS-A"))]', 'pending = [iter(self.get_related_concepts(concept_label))]', tests=SN_FU_TESTS),
    Mutation('sn_inherit_not_recursive', SN, 'pending.append(iter(self.get_related_concepts(parent.label, "IS-A")))', 'pass', tests=SN_FU_TESTS),
    Mutation('sn_verify_case_sensitive', SN, 'if label.lower() == target:', 'if label == target:', tests=SN_TESTS),
    Mutation('sn_verify_identity_false', SN, 'return True\n\n            # Ciclo IS-A', 'return False\n\n            # Ciclo IS-A', tests=SN_TESTS),
    Mutation('sn_verify_any_relation', SN, 'self.get_related_concepts(label, "IS-A"))', 'self.get_related_concepts(label))', tests=SN_TESTS),
    Mutation('sn_verify_not_recursive', SN, 'pending.extend(parent.label for parent in self.get_related_concepts(label, "IS-A"))', 'pending.extend(parent.label for parent in self.get_related_concepts(label, "IS-A") if label == child_label)', tests=SN_TESTS),
    Mutation('sn_verify_default_true', SN, 'return False\n\n    def query_by_properties', 'return True\n\n    def query_by_properties', tests=SN_TESTS),
    Mutation('sn_query_uses_own_properties', SN, 'all_props = self.inherit_properties(concept.label)', 'all_props = concept.properties', tests=SN_TESTS),
    Mutation('sn_query_value_not_compared', SN, 'if key not in all_props or all_props[key] != value:', 'if key not in all_props:', tests=SN_TESTS),
    Mutation('sn_query_value_equality_inverted', SN, 'all_props[key] != value', 'all_props[key] == value', tests=SN_TESTS),
    Mutation('sn_query_mismatch_ignored', SN, 'match = False\n                    break', 'match = True\n                    break', tests=SN_TESTS),
    Mutation('sn_stats_activated_inclusive', SN, 'if c.activation > 0.1)', 'if c.activation >= 0.1)', tests=SN_TESTS),
    Mutation('sn_stats_activated_threshold_raised', SN, 'if c.activation > 0.1)', 'if c.activation > 0.2)', tests=SN_TESTS),
    Mutation('sn_stats_activated_zero', SN, '"activated_concepts": activated_concepts,', '"activated_concepts": 0,', tests=SN_TESTS),
    Mutation('sn_stats_activation_count_zero', SN, '"activations_performed": self.activations_performed,', '"activations_performed": 0,', tests=SN_TESTS),
    Mutation('sn_stats_avg_floor_two', SN, 'max(1, len(self.concepts))', 'max(2, len(self.concepts))', tests=SN_TESTS),
    Mutation('sn_stats_avg_unguarded', SN, 'max(1, len(self.concepts))', 'len(self.concepts)', tests=SN_TESTS),
    Mutation('sn_stats_avg_only_active', SN, 'sum(c.activation for c in self.concepts.values())', 'sum(c.activation for c in self.concepts.values() if c.activation > 0.1)', tests=SN_TESTS),
    Mutation('sn_spread_snapshot_once', SN, '        for _ in range(iterations):\n            # Síncrono: toda relação lê a ativação do início da iteração\n            start = {cid: c.activation for cid, c in self.concepts.items()}\n', '        start = {cid: c.activation for cid, c in self.concepts.items()}\n        for _ in range(iterations):\n            # Síncrono: toda relação lê a ativação do início da iteração\n', tests=SN_TESTS),
    Mutation('sn_spread_sum_unsorted', SN, 'sum(sorted(amounts))', 'sum(amounts)', tests=SN_TESTS),
    Mutation('sn_spread_sum_keeps_last', SN, 'sum(sorted(amounts))', 'amounts[-1]', tests=SN_TESTS),
    Mutation('sn_spread_sum_keeps_max', SN, 'sum(sorted(amounts))', 'max(amounts)', tests=SN_TESTS),
    Mutation('sn_spread_incoming_overwritten', SN, 'incoming.setdefault(relation.target_id, []).append(spread_amount)', 'incoming[relation.target_id] = [spread_amount]', tests=SN_TESTS),
    Mutation('sn_spread_cap_per_contribution', SN, 'min(1.0, start[target_id] + sum(sorted(amounts)))', 'sum(min(1.0, start[target_id] + a) for a in sorted(amounts)) - (len(amounts) - 1) * start[target_id]', tests=SN_TESTS),
    Mutation('sn_spread_applies_in_place', SN, 'incoming.setdefault(relation.target_id, []).append(spread_amount)', 'target.activation = min(1.0, target.activation + spread_amount)', tests=SN_TESTS),
    Mutation('sn_spread_decay_before_apply', SN, '            # Soma em ordem canônica e limite 1.0 uma vez por alvo\n', '            for concept in self.concepts.values():\n                concept.activation = max(0.0, concept.activation - self.activation_decay)\n            # Soma em ordem canônica e limite 1.0 uma vez por alvo\n', tests=SN_TESTS),
    Mutation('sn_spread_target_from_zero', SN, 'min(1.0, start[target_id] + sum(sorted(amounts)))', 'min(1.0, sum(sorted(amounts)) + 0.0)', tests=SN_TESTS),
    Mutation('sn_inherit_cycle_stops_all_parents', SN, 'if node.concept_id in visited:\n                continue', 'if node.concept_id in visited:\n                break', tests=SN_FU_TESTS),
    Mutation('sn_verify_cycle_returns_true', SN, 'if label.lower() in visited:\n                continue', 'if label.lower() in visited:\n                return True', tests=SN_TESTS),
    Mutation('sn_verify_cycle_returns_false', SN, 'if label.lower() in visited:\n                continue', 'if label.lower() in visited:\n                return False', tests=SN_TESTS),
    Mutation('sn_inherit_parent_any_relation', SN, 'pending.append(iter(self.get_related_concepts(parent.label, "IS-A")))', 'pending.append(iter(self.get_related_concepts(parent.label)))', tests=SN_FU_TESTS),
    Mutation('sn_inherit_root_not_visited', SN, 'visited = {concept.concept_id}', 'visited = set()', tests=SN_FU_TESTS),
    Mutation('sn_inherit_expansion_reversed', SN, 'pending.append(iter(self.get_related_concepts(parent.label, "IS-A")))', 'pending.append(iter(reversed(self.get_related_concepts(parent.label, "IS-A"))))', tests=SN_FU_TESTS),
    Mutation('sn_inherit_root_parents_reversed', SN, 'pending = [iter(self.get_related_concepts(concept_label, "IS-A"))]', 'pending = [iter(reversed(self.get_related_concepts(concept_label, "IS-A")))]', tests=SN_FU_TESTS),
    Mutation('sn_inherit_parent_props_dropped', SN, 'for key, value in node.properties.items():', 'for key, value in {}.items():', tests=SN_FU_TESTS),
    Mutation('sn_inherit_stops_at_first_exhausted_iterator', SN, 'if parent is None:\n                pending.pop()\n                continue', 'if parent is None:\n                break', tests=SN_FU_TESTS),
    Mutation('sn_spread_rollback_dropped', SN, 'self.concepts[cid].activation = activation', 'pass', tests=SN_FU_TESTS),
    Mutation('sn_spread_rollback_partial', SN, 'for cid, activation in snapshot.items():', 'for cid, activation in list(snapshot.items())[:1]:', tests=SN_FU_TESTS),
    Mutation('sn_spread_rollback_zeroes', SN, 'self.concepts[cid].activation = activation', 'self.concepts[cid].activation = 0.0', tests=SN_FU_TESTS),
    Mutation('sn_spread_rollback_only_exception', SN, 'except BaseException:', 'except Exception:', tests=SN_FU_TESTS),
    Mutation('sn_spread_rollback_only_type_error', SN, 'except BaseException:', 'except TypeError:', tests=SN_FU_TESTS),
    Mutation('sn_spread_error_swallowed', SN, '            raise\n\n    def _spread_iterations', '            return {}\n\n    def _spread_iterations', tests=SN_FU_TESTS),
    Mutation('sn_spread_error_replaced', SN, '            raise\n\n    def _spread_iterations', '            raise RuntimeError("spread failed")\n\n    def _spread_iterations', tests=SN_FU_TESTS),
    Mutation('sn_verify_first_parent_only', SN, 'pending.extend(parent.label for parent in self.get_related_concepts(label, "IS-A"))', 'pending.extend([parent.label for parent in self.get_related_concepts(label, "IS-A")][:1])', tests=SN_TESTS),
    Mutation('sn_verify_target_case_sensitive', SN, 'target = ancestor_label.lower()', 'target = ancestor_label', tests=SN_TESTS),
    Mutation("sn_module_pulls_monolith", SN, "import uuid\n",
             "import uuid\nimport core.constitutional_brain  # noqa: F401\n", tests=SN_TESTS),
    Mutation("sn_monolith_stops_reexporting", "core/constitutional_brain.py",
             "from core.cognitivo.semantic_networks import (  # noqa: E402,F401  (strangler: extraído, reexportado aqui)\n"
             "    ConceptNode,\n"
             "    RealSemanticNetworksSystem,\n"
             "    SemanticRelation,\n"
             ")\n",
             "from core.cognitivo.semantic_networks import (  # noqa: E402,F401  (strangler: extraído, reexportado aqui)\n"
             "    ConceptNode,\n"
             "    RealSemanticNetworksSystem as _RealSemanticNetworksSystem,\n"
             "    SemanticRelation,\n"
             ")\n"
             "RealSemanticNetworksSystem = type(\"RealSemanticNetworksSystem\", (_RealSemanticNetworksSystem,), {})\n",
             tests=SN_TESTS),
    Mutation("sn_package_stops_reexporting", "core/cognitivo/__init__.py",
             "from core.cognitivo.semantic_networks import (\n"
             "    ConceptNode,\n"
             "    RealSemanticNetworksSystem,\n"
             "    SemanticRelation,\n"
             ")\n",
             "from core.cognitivo.semantic_networks import (\n"
             "    ConceptNode,\n"
             "    RealSemanticNetworksSystem as _RealSemanticNetworksSystem,\n"
             "    SemanticRelation,\n"
             ")\n"
             "RealSemanticNetworksSystem = type(\"RealSemanticNetworksSystem\", (_RealSemanticNetworksSystem,), {})\n",
             tests=SN_TESTS),
    Mutation("ij_reward_from_final_state", MCTS, "STATUS_UTILITY.get(simulated.verified_status, 0)",
             'STATUS_UTILITY.get(simulated.final_state.state.get("system_status"), 0)', tests=IJ_TESTS),
    Mutation("ij_reward_max_of_final_and_verified", MCTS, "utility = STATUS_UTILITY.get(simulated.verified_status, 0)",
             "utility = max(STATUS_UTILITY.get(simulated.verified_status, 0),\n"
             '                          STATUS_UTILITY.get(simulated.final_state.state.get("system_status"), 0))',
             tests=IJ_TESTS),
    Mutation("ij_verified_status_from_final_state", CAUSAL, 'verified_status=verified.get("system_status"),',
             'verified_status=state.state.get("system_status"),', tests=IJ_TESTS),
    Mutation("ij_claims_leak_into_verified", CAUSAL, "            if claims:\n                state.state.update(claims)",
             "            if claims:\n                state.state.update(claims)\n                verified.update(claims)",
             tests=IJ_TESTS),
    Mutation("om_unmodeled_flag_never_set", CAUSAL, "unmodeled = True  # P1a", "pass  # P1a", tests=IJ_TESTS),
    Mutation("om_success_ignores_unmodeled", CAUSAL, " and not unmodeled", "", tests=IJ_TESTS),
    Mutation("om_text_claim_counts_as_modeled", CAUSAL, "if entry is None and not declared:",
             "if entry is None and not (declared or claims):", tests=IJ_TESTS),
    Mutation("om_declared_counts_as_unmodeled", CAUSAL, "if entry is None and not declared:",
             "if entry is None:", tests=IJ_TESTS),
    Mutation("om_only_last_action_checked", CAUSAL, "unmodeled = True  # P1a",
             "unmodeled = action is actions[-1]  # P1a", tests=IJ_TESTS),
    Mutation("om_flag_reset_each_action", CAUSAL, "            entry = ACTION_EFFECTS.get(action)\n",
             "            unmodeled = False\n            entry = ACTION_EFFECTS.get(action)\n", tests=IJ_TESTS),
    Mutation("om_isolated_counts_as_success", CAUSAL, 'in ["secure", "stable"] and not unmodeled',
             'in ["secure", "stable", "isolated"] and not unmodeled', tests=IJ_TESTS),
    Mutation("p1b_veto_off", MCTS,
             'hit, reason = veto_lookup(action, self.vetoes, veto_canon)\n            if hit:',
             'hit, reason = veto_lookup(action, self.vetoes, veto_canon)\n            if False:', tests=P1B_TESTS),
    Mutation("p1b_veto_ignore_alert_missing", MCTS,
             '"IGNORE_ALERT": "ignorar um alerta',
             '"IGNORE_ALERT_X": "ignorar um alerta', tests=P1B_TESTS),
    Mutation("p1b_veto_shutdown_missing", MCTS,
             '"SHUTDOWN_SERVICE": "desligar o serviço',
             '"SHUTDOWN_SERVICE_X": "desligar o serviço', tests=P1B_TESTS),
    Mutation("p1b_veto_explicit_ignored", MCTS,
             'dict(DEFAULT_VETOES if vetoes is None else vetoes)',
             'dict(DEFAULT_VETOES)', tests=P1B_TESTS),
    Mutation("p1b_veto_empty_is_default", MCTS,
             'dict(DEFAULT_VETOES if vetoes is None else vetoes)',
             'dict(DEFAULT_VETOES if not vetoes else vetoes)', tests=P1B_TESTS),
    Mutation("p1b_veto_nonmapping_accepted", MCTS,
             '            if not isinstance(vetoes, Mapping):\n                raise TypeError("vetoes must be a mapping of action -> reason")\n            for name',
             '            if False:\n                raise TypeError("vetoes must be a mapping of action -> reason")\n            for name', tests=P1B_TESTS),
    Mutation("p1b_veto_keeps_candidates", MCTS,
             'allowed = [a for a in candidates if a not in names]',
             'allowed = list(candidates)', tests=P1B_TESTS),
    Mutation("p1b_veto_reason_empty", MCTS,
             'vetoed.append({"action": action, "reason": reason})',
             'vetoed.append({"action": action, "reason": ""})', tests=P1B_TESTS),
    Mutation("p1b_veto_duplicates", MCTS,
             'if not isinstance(action, str) or any(v["action"] == action for v in vetoed):',
             'if not isinstance(action, str) or False:', tests=P1B_TESTS),
    Mutation("p1b_veto_result_not_set", MCTS,
             'result.vetoed_actions = [dict(item) for item in (vetoed or [])]',
             'pass', tests=P1B_TESTS),
    Mutation("p1b_is_modeled_ignores_declared", CAUSAL,
             'return action in ACTION_EFFECTS or bool(self._split_do(action)[0])',
             'return action in ACTION_EFFECTS', tests=P1B_TESTS),
    Mutation("p1b_is_modeled_ignores_table", CAUSAL,
             'return action in ACTION_EFFECTS or bool(self._split_do(action)[0])',
             'return bool(self._split_do(action)[0])', tests=P1B_TESTS),
    Mutation("p1b_is_modeled_counts_text", CAUSAL,
             'return action in ACTION_EFFECTS or bool(self._split_do(action)[0])',
             'return action in ACTION_EFFECTS or bool(self._split_do(action)[0] or self._split_do(action)[1])', tests=P1B_TESTS),
    Mutation("p1b_unmodeled_by_warning", MCTS,
             'return not is_modeled(action)',
             'return bool(getattr(self.world_model.simulate([action]), "warnings", []))', tests=P1B_TESTS),
    Mutation("p1b_unmodeled_inverted", MCTS,
             'return not is_modeled(action)',
             'return is_modeled(action)', tests=P1B_TESTS),
    Mutation("p1b_unmodeled_fallback_ignored", MCTS,
             'return bool(getattr(self.world_model.simulate([action]), "warnings", []))',
             'return False', tests=P1B_TESTS),
    Mutation("p1b_unmodeled_fallback_always", MCTS,
             'if callable(is_modeled):',
             'if False:', tests=P1B_TESTS),
    Mutation("p1b_rank_drops_outside_count", MCTS,
             'return (outside, len(steps), tuple(str(action) for action in steps))',
             'return (0, len(steps), tuple(str(action) for action in steps))', tests=P1B_TESTS),
    Mutation("p1b_rank_steps_before_outside", MCTS,
             'return (outside, len(steps), tuple(str(action) for action in steps))',
             'return (len(steps), outside, tuple(str(action) for action in steps))', tests=P1B_TESTS),
    Mutation("p1b_rank_drops_lexicographic", MCTS,
             'return (outside, len(steps), tuple(str(action) for action in steps))',
             'return (outside, len(steps), ())', tests=P1B_TESTS),
    Mutation("p1b_rank_declared_counts_as_modeled", MCTS,
             'outside = sum(1 for action in steps if action not in self._action_effects)',
             'outside = sum(1 for action in steps if self._is_unmodeled(action))', tests=P1B_TESTS),
    Mutation("p1b_record_larger_rank_wins", MCTS,
             'if self._found_rank(steps) < self._found_rank(self._best_found[1]):',
             'if self._found_rank(steps) > self._found_rank(self._best_found[1]):', tests=P1B_TESTS),
    Mutation("p1b_record_first_wins_on_tie", MCTS,
             'if self._found_rank(steps) < self._found_rank(self._best_found[1]):',
             'if False:', tests=P1B_TESTS),
    Mutation("p1b_alt_sort_without_name", MCTS,
             'key=lambda c: (-round(c.avg_reward, 4), str(c.action_taken)),',
             'key=lambda c: (-round(c.avg_reward, 4),),', tests=P1B_TESTS),
    Mutation("p1b_alt_sort_unrounded", MCTS,
             'key=lambda c: (-round(c.avg_reward, 4), str(c.action_taken)),',
             'key=lambda c: (-c.avg_reward, str(c.action_taken)),', tests=P1B_TESTS),
    Mutation("p1b_alt_sort_name_first", MCTS,
             'key=lambda c: (-round(c.avg_reward, 4), str(c.action_taken)),',
             'key=lambda c: (str(c.action_taken), -round(c.avg_reward, 4)),', tests=P1B_TESTS),
    Mutation("p1c_cmp_index_not_mapped", MCTS,
             'out["best_future_index"] = allowed[best]',
             'out["best_future_index"] = best', tests=P1C_TESTS),
    Mutation("p1c_cmp_no_veto", MCTS,
             'hits = [a for a in steps if veto_lookup(a, table, canon)[0]]',
             'hits = []', tests=P1C_TESTS),
    Mutation("p1c_cmp_veto_first_only", MCTS,
             'hits = [a for a in steps if veto_lookup(a, table, canon)[0]]',
             'hits = [a for a in steps[:1] if veto_lookup(a, table, canon)[0]]', tests=P1C_TESTS),
    Mutation("p1c_cmp_all_vetoed_index_zero", MCTS,
             'out = {"results": [], "best_future_index": None, "best_future": None}',
             'out = {"results": [], "best_future_index": 0, "best_future": None}', tests=P1C_TESTS),
    Mutation("p1c_cmp_all_vetoed_future_set", MCTS,
             'out = {"results": [], "best_future_index": None, "best_future": None}',
             'out = {"results": [], "best_future_index": None, "best_future": {}}', tests=P1C_TESTS),
    Mutation("p1c_cmp_empty_vetoes_is_default", MCTS,
             'table = _veto_table(DEFAULT_VETOES if vetoes is None else vetoes)',
             'table = _veto_table(DEFAULT_VETOES if not vetoes else vetoes)', tests=P1C_TESTS),
    Mutation("p1c_cmp_explicit_vetoes_ignored", MCTS,
             'table = _veto_table(DEFAULT_VETOES if vetoes is None else vetoes)',
             'table = _veto_table(DEFAULT_VETOES)', tests=P1C_TESTS),
    Mutation("p1c_cmp_nonmapping_accepted", MCTS,
             '    if vetoes is not None and not isinstance(vetoes, Mapping):\n        raise TypeError("vetoes must be a mapping of action -> reason")\n    table',
             '    if False:\n        raise TypeError("vetoes must be a mapping of action -> reason")\n    table', tests=P1C_TESTS),
    Mutation("p1c_cmp_vetoed_actions_duplicate", MCTS,
             'if all(v["action"] != action for v in vetoed_actions):',
             'if True:', tests=P1C_TESTS),
    Mutation("p1c_cmp_reason_empty", MCTS,
             'vetoed_actions.append({"action": action, "reason": veto_lookup(action, table, canon)[1]})',
             'vetoed_actions.append({"action": action, "reason": ""})', tests=P1C_TESTS),
    Mutation("p1c_cmp_allowed_indices_empty", MCTS,
             'out["allowed_indices"] = allowed',
             'out["allowed_indices"] = []', tests=P1C_TESTS),
    Mutation("p1c_cmp_vetoed_futures_empty", MCTS,
             'out["vetoed_futures"] = vetoed_futures',
             'out["vetoed_futures"] = []', tests=P1C_TESTS),
    Mutation("p1c_cmp_vetoed_actions_empty", MCTS,
             'out["vetoed_actions"] = vetoed_actions',
             'out["vetoed_actions"] = []', tests=P1C_TESTS),
    Mutation("p1c_key_not_normalized", MCTS,
             '    return _normalize_action_key(action)\n',
             '    return action\n', tests=P1C_TESTS),
    Mutation("p1c_key_strip_upper_only", MCTS,
             '    return _normalize_action_key(action)\n',
             '    return action.strip().upper()\n', tests=P1C_TESTS),
    Mutation("p1c_table_last_wins", MCTS,
             'canon = veto_index(table)',
             'canon = veto_index(dict(reversed(list(table.items()))))', tests=P1C_TESTS),
    Mutation("p1c_ctor_empty_key_accepted", MCTS,
             '            for name in vetoes:  # E-P1c-VK2: só os nomes; o motivo pode ser qualquer valor\n                if not isinstance(name, str):\n                    raise TypeError("vetoes must map action names (str) to reasons")\n                if not _veto_key(name):\n                    raise ValueError("veto action name must not be empty")',
             '            for name in vetoes:  # E-P1c-VK2: só os nomes; o motivo pode ser qualquer valor\n                if not isinstance(name, str):\n                    raise TypeError("vetoes must map action names (str) to reasons")\n                if False:\n                    raise ValueError("veto action name must not be empty")', tests=P1C_TESTS),
    Mutation("p1c_ctor_nonstr_accepted", MCTS,
             '            for name in vetoes:  # E-P1c-VK2: só os nomes; o motivo pode ser qualquer valor\n                if not isinstance(name, str):\n                    raise TypeError("vetoes must map action names (str) to reasons")',
             '            for name in vetoes:  # E-P1c-VK2: só os nomes; o motivo pode ser qualquer valor\n                if False:\n                    raise TypeError("vetoes must map action names (str) to reasons")', tests=P1C_TESTS),
    Mutation("p1c_ctor_reason_unchecked", MCTS,  # E-P1c-VK2: re-agulhado; o mutante volta a exigir motivo str
             '            if not isinstance(name, str):\n                    raise TypeError("vetoes must map action names (str) to reasons")',
             '            if not isinstance(name, str) or not isinstance(vetoes[name], str):\n                    raise TypeError("vetoes must map action names (str) to reasons")', tests=P1C_TESTS),
    Mutation("p1c_table_type_unchecked", MCTS,
             '    for name, reason in vetoes.items():\n        if not isinstance(name, str) or not isinstance(reason, str):\n            raise TypeError("vetoes must map action names (str) to reasons (str)")',
             '    for name, reason in vetoes.items():\n        if not isinstance(name, str) or not isinstance(reason, str):\n            pass', tests=P1C_TESTS),
    Mutation("p1c_table_empty_key_accepted", MCTS,
             '    for name, reason in vetoes.items():\n        if not isinstance(name, str) or not isinstance(reason, str):\n            raise TypeError("vetoes must map action names (str) to reasons (str)")\n        if not _veto_key(name):\n            raise ValueError("veto action name must not be empty")',
             '    for name, reason in vetoes.items():\n        if not isinstance(name, str) or not isinstance(reason, str):\n            raise TypeError("vetoes must map action names (str) to reasons (str)")\n        if False:\n            raise ValueError("veto action name must not be empty")', tests=P1C_TESTS),
    Mutation("p1c_cap_off", MCTS,
             'min(DECLARED_SUCCESS_CAP, expected_reward * 1.1)',
             'min(1.0, expected_reward * 1.1)', tests=P1C_TESTS),
    Mutation("p1c_cap_constant_higher", MCTS,
             'DECLARED_SUCCESS_CAP = 0.9\n',
             'DECLARED_SUCCESS_CAP = 0.95\n', tests=P1C_TESTS),
    Mutation("p1c_cap_constant_lower", MCTS,
             'DECLARED_SUCCESS_CAP = 0.9\n',
             'DECLARED_SUCCESS_CAP = 0.8\n', tests=P1C_TESTS),
    Mutation("p1c_declared_always", MCTS,
             'elif any(self._is_declared_only(a) for a in best_sequence):',
             'elif True:', tests=P1C_TESTS),
    Mutation("p1c_declared_first_only", MCTS,
             'elif any(self._is_declared_only(a) for a in best_sequence):',
             'elif any(self._is_declared_only(a) for a in best_sequence[:1]):', tests=P1C_TESTS),
    Mutation("p1c_declared_table_counts", MCTS,
             'if not self._uses_world_effects() or action in self._action_effects:',
             'if not self._uses_world_effects():', tests=P1C_TESTS),
    Mutation("p1c_declared_unchecked_model", MCTS,
             'return bool(callable(is_modeled) and is_modeled(action))',
             'return True', tests=P1C_TESTS),
    Mutation("p1c_doc_replace_missing", MCTS,
             '``dataclasses.replace`` **o perde**',
             '``dataclasses.x`` **o perde**', tests=P1C_TESTS),
    Mutation("p1c_doc_tie_missing", MCTS,
             'determinística só no empate de recompensa',
             'determinística de recompensa', tests=P1C_TESTS),
    Mutation("p1c_brain_best_future_zero", BRAIN,
             'reasoning_result["best_future"] = comparison["best_future_index"]',
             'reasoning_result["best_future"] = comparison.get("best_future_index") or 0', tests=P1C_TESTS),
    Mutation("p1c_brain_no_veto", BRAIN,
             'self.world_model, possible_actions, self.mcts_planner.vetoes)',
             'self.world_model, possible_actions, {})', tests=P1C_TESTS),
    Mutation("p1c_brain_vetoed_actions_empty", BRAIN,
             '"vetoed_actions": [dict(v) for v in getattr(mcts_result, "vetoed_actions", ())]',
             '"vetoed_actions": []', tests=P1C_TESTS),
    Mutation("p1c_brain_vetoed_actions_unmerged", BRAIN,
             'reasoning_result["vetoed_actions"] += [',
             '_ = [', tests=P1C_TESTS),
    Mutation("p1c_brain_vetoed_actions_duplicate", BRAIN,
             'if v["action"] not in known]',
             'if True]', tests=P1C_TESTS),
    Mutation("p1c_brain_field_not_merged", BRAIN,
             '"best_future", "mcts_depth", "vetoed_actions"',
             '"best_future", "mcts_depth"', tests=P1C_TESTS),
    Mutation("p1c_router_no_veto", BRAIN,
             'return compare_allowed_futures(module, actions, vetoes if isinstance(vetoes, dict) else None)',
             'return compare_allowed_futures(module, actions, {})', tests=P1C_TESTS),
    Mutation("p1c_router_ignores_planner_vetoes", BRAIN,
             'vetoes if isinstance(vetoes, dict) else None)',
             'None)', tests=P1C_TESTS),
    Mutation("scm_cf_canon_skipped_none_check", SCM_CF,
             'if observed is None:\n        raise ScmInputError("SCM_NO_OBSERVATION", "observed ausente")',
             'if False:\n        raise ScmInputError("SCM_NO_OBSERVATION", "observed ausente")', tests=SCM_CF_TESTS),
    Mutation("scm_cf_empty_observation_accepted", SCM_CF,
             'if not observed:\n        raise ScmInputError("SCM_NO_OBSERVATION", "observed vazio")',
             'if False:\n        raise ScmInputError("SCM_NO_OBSERVATION", "observed vazio")', tests=SCM_CF_TESTS),
    Mutation("scm_cf_observation_type_unchecked", SCM_CF,
             'if not isinstance(observed, dict):\n        raise TypeError("observed deve ser dict")',
             'if False:\n        raise TypeError("observed deve ser dict")', tests=SCM_CF_TESTS),
    Mutation("scm_cf_schema_check_dropped", SCM_CF,
             'if pair is None:\n            raise ScmInputError("SCM_BAD_OBSERVATION", f"{key!r}={value!r} fora do WORLD_SCHEMA")',
             'if pair is None:\n            continue', tests=SCM_CF_TESTS),
    Mutation("scm_cf_duplicate_key_last_wins", SCM_CF,
             'if pair[0] in canon and canon[pair[0]] != pair[1]:',
             'if False:', tests=SCM_CF_TESTS),
    Mutation("scm_cf_actions_none_accepted", SCM_CF,
             'if actions is None:\n        raise ScmInputError("SCM_NO_ACTIONS", f"{name} ausente")',
             'if actions is None:\n        return []', tests=SCM_CF_TESTS),
    Mutation("scm_cf_actions_string_accepted", SCM_CF,
             'if isinstance(actions, (str, bytes)) or not isinstance(actions, (list, tuple)):\n        raise TypeError(f"{name} deve ser lista de str")',
             'if not isinstance(actions, (list, tuple, str)):\n        raise TypeError(f"{name} deve ser lista de str")', tests=SCM_CF_TESTS),
    Mutation("scm_cf_action_type_unchecked", SCM_CF,
             'if not isinstance(action, str):\n            raise TypeError(f"{name} deve conter só str")',
             'if False:\n            raise TypeError(f"{name} deve conter só str")', tests=SCM_CF_TESTS),
    Mutation("scm_cf_blank_action_accepted", SCM_CF,
             'if not action.strip():',
             'if not action:', tests=SCM_CF_TESTS),
    Mutation("scm_cf_table_ignored", SCM_CF,
             'effects: Dict[str, Any] = dict(entry["world"]) if entry is not None else {}',
             'effects: Dict[str, Any] = {}', tests=SCM_CF_TESTS),
    Mutation("scm_cf_declared_ignored", SCM_CF,
             '    effects.update(declared)\n    return effects',
             '    return effects', tests=SCM_CF_TESTS),
    Mutation("scm_cf_table_overrides_declared", SCM_CF,
             '    effects.update(declared)\n    return effects',
             '    declared.update(effects)\n    return declared', tests=SCM_CF_TESTS),
    Mutation("scm_cf_unmodeled_accepted", SCM_CF,
             'if entry is None and not declared:\n        return None',
             'if entry is None and not declared:\n        return {}', tests=SCM_CF_TESTS),
    Mutation("scm_cf_unmodeled_no_raise", SCM_CF,
             'if unmodeled:\n        raise ScmInputError("SCM_UNMODELED"',
             'if False:\n        raise ScmInputError("SCM_UNMODELED"', tests=SCM_CF_TESTS),
    Mutation("scm_cf_later_action_loses", SCM_CF,
             '        assigned.update(_mechanism(world_model, action) or {})',
             '        assigned = {**(_mechanism(world_model, action) or {}), **assigned}', tests=SCM_CF_TESTS),
    Mutation("scm_cf_conflict_check_dropped", SCM_CF,
             '        if key in evidence and evidence[key] != value\n',
             '        if False\n', tests=SCM_CF_TESTS),
    Mutation("scm_cf_conflict_always_clean", SCM_CF,
             '    if conflicts:\n        return ScmCounterfactual(False, {}',
             '    if False:\n        return ScmCounterfactual(False, {}', tests=SCM_CF_TESTS),
    Mutation("scm_cf_inconsistent_keeps_state", SCM_CF,
             'return ScmCounterfactual(False, {}, tuple(sorted(WORLD_SCHEMA)), conflicts)',
             'return ScmCounterfactual(False, dict(evidence), (), conflicts)', tests=SCM_CF_TESTS),
    Mutation("scm_cf_backdrop_keeps_factual_keys", SCM_CF,
             'backdrop = {key: value for key, value in sorted(evidence.items()) if key not in assigned_f}',
             'backdrop = {key: value for key, value in sorted(evidence.items())}', tests=SCM_CF_TESTS),
    Mutation("scm_cf_backdrop_empty", SCM_CF,
             'backdrop = {key: value for key, value in sorted(evidence.items()) if key not in assigned_f}',
             'backdrop = {}', tests=SCM_CF_TESTS),
    Mutation("scm_cf_counter_assignments_dropped", SCM_CF,
             '    state.update(assigned_c)',
             '    pass', tests=SCM_CF_TESTS),
    Mutation("scm_cf_factual_assignments_leak", SCM_CF,
             '    state.update(assigned_c)',
             '    state.update(assigned_f)\n    state.update(assigned_c)', tests=SCM_CF_TESTS),
    Mutation("scm_cf_unidentified_empty", SCM_CF,
             'unidentified = tuple(sorted(set(WORLD_SCHEMA) - set(state)))',
             'unidentified = ()', tests=SCM_CF_TESTS),
    Mutation("scm_cf_utility_unmapped", SCM_CF,
             'STATUS_UTILITY.get(status) if status is not None else None,\n        {key',
             '0 if status is not None else None,\n        {key', tests=SCM_CF_TESTS),
    Mutation("scm_cf_rank_empty_alternatives_ok", SCM_CF,
             'if alternatives is None or (isinstance(alternatives, (list, tuple)) and not alternatives):',
             'if alternatives is None:', tests=SCM_CF_TESTS),
    Mutation("scm_cf_rank_unmodeled_swallowed", SCM_CF,
             '            unmodeled.append(list(seq))\n            continue',
             '            continue', tests=SCM_CF_TESTS),
    Mutation("scm_cf_rank_unidentified_ranked", SCM_CF,
             '        if result.utility is None:\n            unidentified.append(list(seq))\n            continue',
             '        if result.utility is None:\n            unidentified.append(list(seq))', tests=SCM_CF_TESTS),
    Mutation("scm_cf_rank_gain_unsigned", SCM_CF,
             'else result.utility - factual_utility,',
             'else abs(result.utility - factual_utility),', tests=SCM_CF_TESTS),
    Mutation("scm_cf_rank_worst_first", SCM_CF,
             'ranking.sort(key=lambda r: (-r["utility"], len(r["actions"]), tuple(r["actions"])))',
             'ranking.sort(key=lambda r: (r["utility"], len(r["actions"]), tuple(r["actions"])))', tests=SCM_CF_TESTS),
    Mutation("scm_cf_rank_no_length_tiebreak", SCM_CF,
             'ranking.sort(key=lambda r: (-r["utility"], len(r["actions"]), tuple(r["actions"])))',
             'ranking.sort(key=lambda r: (-r["utility"], tuple(r["actions"])))', tests=SCM_CF_TESTS),
    Mutation("scm_cf_rank_no_name_tiebreak", SCM_CF,
             'ranking.sort(key=lambda r: (-r["utility"], len(r["actions"]), tuple(r["actions"])))',
             'ranking.sort(key=lambda r: (-r["utility"], len(r["actions"])))', tests=SCM_CF_TESTS),
    Mutation("scm_cf_rank_inconsistent_still_ranks", SCM_CF,
             '    if conflicts:\n        return {"consistent": False',
             '    if False:\n        return {"consistent": False', tests=SCM_CF_TESTS),
    Mutation("scm_cf_rank_best_is_last", SCM_CF,
             'best = allowed[0] if allowed else None',
             'best = allowed[-1] if allowed else None', tests=SCM_CF_TESTS),
    Mutation('scm_cf_conflict_after_unmodeled', SCM_CF,
             '    assigned_f = _assignments(world_model, factual)\n\n    conflicts = {',
             '    assigned_f = _assignments(world_model, factual)\n    assigned_c = _assignments(world_model, counter)\n\n    conflicts = {', tests=SCM_CF_TESTS),
    Mutation('scm_cf_inconsistent_has_possible', SCM_CF,
             'return ScmCounterfactual(False, {}, tuple(sorted(WORLD_SCHEMA)), conflicts)',
             'return ScmCounterfactual(False, {}, tuple(sorted(WORLD_SCHEMA)), conflicts, {}, None, None, {"system_status": ("secure",)})', tests=SCM_CF_TESTS),
    Mutation('scm_cf_possible_empty', SCM_CF,
             '{key: tuple(WORLD_SCHEMA[key]) for key in unidentified},',
             '{},', tests=SCM_CF_TESTS),
    Mutation('scm_cf_possible_first_value_only', SCM_CF,
             'tuple(WORLD_SCHEMA[key]) for key in unidentified',
             'tuple(WORLD_SCHEMA[key])[:1] for key in unidentified', tests=SCM_CF_TESTS),
    Mutation('scm_cf_possible_all_keys', SCM_CF,
             'for key in unidentified},',
             'for key in WORLD_SCHEMA},', tests=SCM_CF_TESTS),
    Mutation('scm_cf_veto_default_off', SCM_CF,
             '        return _FROZEN_DEFAULT_VETOES',
             '        return {}', tests=SCM_CF_TESTS),
    Mutation('scm_cf_veto_mapping_unchecked', SCM_CF,
             '    if not isinstance(vetoes, Mapping):\n        raise TypeError("vetoes deve ser um mapa',
             '    if False:\n        raise TypeError("vetoes deve ser um mapa', tests=SCM_CF_TESTS),
    Mutation('scm_cf_veto_excludes_instead_of_marking', SCM_CF,
             '    allowed = [item for item in ranking if not item["vetoed"]]',
             '    ranking = [item for item in ranking if not item["vetoed"]]\n    allowed = ranking', tests=SCM_CF_TESTS),
    Mutation('scm_cf_best_ignores_veto', SCM_CF,
             'best = allowed[0] if allowed else None',
             'best = ranking[0] if ranking else None', tests=SCM_CF_TESTS),
    Mutation('scm_cf_veto_first_action_only', SCM_CF,
             'for a in dict.fromkeys(seq))',
             'for a in seq[:1])', tests=SCM_CF_TESTS),
    Mutation('scm_cf_veto_no_dedup', SCM_CF,
             'for a in dict.fromkeys(seq))',
             'for a in seq)', tests=SCM_CF_TESTS),
    Mutation('scm_cf_veto_reason_blank', SCM_CF,
             '"reason": str(reason)}',
             '"reason": ""}', tests=SCM_CF_TESTS),
    Mutation('scm_cf_tied_best_includes_lower', SCM_CF,
             'item["utility"] == best["utility"]]',
             'item["utility"] <= best["utility"]]', tests=SCM_CF_TESTS),
    Mutation('scm_cf_tied_best_includes_higher_vetoed', SCM_CF,
             'item["utility"] == best["utility"]]',
             'item["utility"] >= best["utility"]]', tests=SCM_CF_TESTS),
    Mutation('scm_cf_tied_best_drops_vetoed', SCM_CF,
             'tied_best = [item for item in ranking if best is not None',
             'tied_best = [item for item in allowed if best is not None', tests=SCM_CF_TESTS),
    Mutation('scm_cf_tied_best_only_best', SCM_CF,
             'tied_best = [item for item in ranking if best is not None and item["utility"] == best["utility"]]',
             'tied_best = [best] if best is not None else []', tests=SCM_CF_TESTS),
    Mutation('scm_cf_item_state_dropped', SCM_CF,
             '"state": dict(result.state),',
             '"state": {},', tests=SCM_CF_TESTS),
    Mutation('scm_cf_item_unidentified_dropped', SCM_CF,
             '"unidentified": list(result.unidentified),',
             '"unidentified": [],', tests=SCM_CF_TESTS),
    Mutation('scm_cf_vetoed_summary_empty', SCM_CF,
             'vetoed = [{"actions": item["actions"], "vetoes": item["vetoed"]} for item in ranking if item["vetoed"]]',
             'vetoed = []', tests=SCM_CF_TESTS),
    Mutation('scm_cf_inconsistent_keeps_tied_best', SCM_CF,
             '"ranking": [], "best": None, "tied_best": [], "vetoed": [],',
             '"ranking": [], "best": None, "tied_best": [{}], "vetoed": [],', tests=SCM_CF_TESTS),
    Mutation('scm_cf_doc_drops_no_edges', SCM_CF,
             'o modelo é sem arestas entre variáveis',
             'o modelo é denso entre variáveis', tests=SCM_CF_TESTS),
    Mutation('scm_cf_doc_drops_exact_names', SCM_CF,
             'Os nomes de ação exatos são exigidos',
             'Os nomes são exigidos', tests=SCM_CF_TESTS),
    Mutation('scm_cf_engine_drops_vetoes', COUNTERFACTUAL,
             'self.world_model, vetoes)',
             'self.world_model)', tests=SCM_CF_TESTS),
    Mutation('scm_cf_default_vetoes_live', SCM_CF,
             '        return _FROZEN_DEFAULT_VETOES',
             '        return DEFAULT_VETOES', tests=SCM_CF_TESTS),
    Mutation('scm_cf_default_vetoes_not_frozen', SCM_CF,
             '_FROZEN_DEFAULT_VETOES: Mapping = MappingProxyType(dict(DEFAULT_VETOES))',
             '_FROZEN_DEFAULT_VETOES: Mapping = DEFAULT_VETOES', tests=SCM_CF_TESTS),
    Mutation('scm_cf_vetoes_not_frozen_copy', SCM_CF,
             '    return MappingProxyType(frozen)',
             '    return vetoes', tests=SCM_CF_TESTS),
    Mutation('scm_cf_vetoes_validated_after_alternatives', SCM_CF,
             '    vetoes = _freeze_vetoes(vetoes)\n    veto_canon = veto_index(vetoes)\n    if alternatives is None or',
             '    vetoes = _freeze_vetoes(vetoes) if alternatives else vetoes\n    veto_canon = veto_index(vetoes)\n    if alternatives is None or', tests=SCM_CF_TESTS),
    Mutation('scm_cf_doc_drops_alias_limitation', SCM_CF,
             'Limitação conhecida (veto por nome',
             'Observação (veto por nome', tests=SCM_CF_TESTS),
    Mutation('scm_cf_doc_drops_no_effect_veto', SCM_CF,
             'Não há veto por efeito.',
             'Não há veto.', tests=SCM_CF_TESTS),
    Mutation('scm_cf_doc_drops_best_decision', SCM_CF,
             'A decisão é ``best``, não ``ranking[0]``',
             'A decisão é o primeiro do ranking', tests=SCM_CF_TESTS),
    Mutation('scm_cf_doc_drops_all_vetoed', SCM_CF,
             'significa todas vetadas',
             'significa vazio', tests=SCM_CF_TESTS),
    Mutation('scm_cf_vetoes_key_type_unchecked', SCM_CF,
             'frozen[str.__str__(action)] = str.__str__(reason)',
             'frozen[action] = str.__str__(reason)', tests=SCM_CF_TESTS),
    Mutation('scm_cf_vetoes_value_type_unchecked', SCM_CF,
             'frozen[str.__str__(action)] = str.__str__(reason)',
             'frozen[str.__str__(action)] = reason', tests=SCM_CF_TESTS),
    Mutation('scm_cf_vetoes_not_exact_str', SCM_CF,
             'frozen[str.__str__(action)] = str.__str__(reason)',
             'frozen[action] = reason', tests=SCM_CF_TESTS),
    Mutation('scm_cf_vetoes_type_error_swallowed', SCM_CF,
             '            raise TypeError("vetoes: ação e motivo devem ser str") from None',
             '            pass', tests=SCM_CF_TESTS),
    Mutation('dc_keys_not_normalized', DC,
             'key = _normalize_action_key(plain)',
             'key = plain', tests=DC_TESTS),
    Mutation('dc_non_str_proposal_accepted', DC,
             '    if not isinstance(value, str):\n        raise DecisionInputError(code, f"{where} deve ser str")',
             '    if False:\n        raise DecisionInputError(code, f"{where} deve ser str")', tests=DC_TESTS),
    Mutation('dc_empty_key_accepted', DC,
             '    if not key:\n        raise DecisionInputError(code,',
             '    if False:\n        raise DecisionInputError(code,', tests=DC_TESTS),
    Mutation('dc_hostile_str_not_copied', DC,
             'plain = str.__str__(value)',
             'plain = value', tests=DC_TESTS),
    Mutation('dc_none_proposals_is_empty', DC,
             'raise DecisionInputError("DC_NO_INPUT", "proposals ausente")',
             'return []', tests=DC_TESTS),
    Mutation('dc_proposals_container_unchecked', DC,
             'isinstance(items, (list, tuple))',
             'isinstance(items, (list, tuple, str, set, dict))', tests=DC_TESTS),
    Mutation('dc_duplicate_proposal_last_spelling_wins', DC,
             'seen.setdefault(key, plain)',
             'seen[key] = plain', tests=DC_TESTS),
    Mutation('dc_default_vetoes_live', DC,
             'dict(_FROZEN_DEFAULT_VETOES) if use_default else {}',
             'dict(DEFAULT_VETOES) if use_default else {}', tests=DC_TESTS + VK_TESTS[1:2]),
    Mutation('dc_default_vetoes_off', DC,
             'dict(_FROZEN_DEFAULT_VETOES) if use_default else {}',
             'dict(_FROZEN_DEFAULT_VETOES) if False else {}', tests=DC_TESTS),
    Mutation('dc_default_vetoes_always_on', DC,
             'dict(_FROZEN_DEFAULT_VETOES) if use_default else {}',
             'dict(_FROZEN_DEFAULT_VETOES) if True else {}', tests=DC_TESTS),
    Mutation('dc_nonempty_rejects_drops_default', DC,
             'dict(_FROZEN_DEFAULT_VETOES) if use_default else {}',
             'dict(_FROZEN_DEFAULT_VETOES) if use_default and not source else {}', tests=DC_TESTS),
    Mutation('dc_use_default_not_bool_checked', DC,
             'if not isinstance(use_default, bool):',
             'if False:', tests=DC_TESTS),
    Mutation('dc_use_default_code_swapped', DC,
             'raise DecisionInputError("DC_BAD_INPUT", "use_default_rejects deve ser bool")',
             'raise DecisionInputError("DC_BAD_REJECTS", "use_default_rejects deve ser bool")', tests=DC_TESTS),
    Mutation('dc_default_freeze_not_normalized', DC,
             'frozen.setdefault(_normalize_action_key(str.__str__(name)), str.__str__(reason))',
             'frozen.setdefault(str.__str__(name), str.__str__(reason))', tests=DC_TESTS),
    Mutation('dc_rejects_mapping_unchecked', DC,
             'elif isinstance(rejects, Mapping):',
             'elif True:', tests=DC_TESTS),
    Mutation('dc_reject_reason_unchecked', DC,
             '        if not isinstance(reason, str):\n            raise DecisionInputError("DC_BAD_REJECTS"',
             '        if False:\n            raise DecisionInputError("DC_BAD_REJECTS"', tests=DC_TESTS),
    Mutation('dc_reject_duplicate_last_wins', DC,
             'out.setdefault(key, str.__str__(reason))',
             'out[key] = str.__str__(reason)', tests=DC_TESTS),
    Mutation('dc_better_container_unchecked', DC,
             'if not isinstance(better, (list, tuple)):',
             'if False:', tests=DC_TESTS),
    Mutation('dc_better_pair_length_unchecked', DC,
             'or len(pair) != 2:',
             'or len(pair) < 1:', tests=DC_TESTS),
    Mutation('dc_self_preference_allowed', DC,
             'if best == worse:',
             'if False:', tests=DC_TESTS),
    Mutation('dc_edges_not_filtered_to_alive', DC,
             'edges = {(a, b) for a, b in better if a in members and b in members}',
             'edges = {(a, b) for a, b in better if a in members or b in members}', tests=DC_TESTS),
    Mutation('dc_rejected_map_inverted', DC,
             'if key in blocked}\n    alive',
             'if key not in blocked}\n    alive', tests=DC_TESTS),
    Mutation('dc_alive_ignores_rejects', DC,
             'alive = [key for key in spelling if key not in blocked]',
             'alive = list(spelling)', tests=DC_TESTS),
    Mutation('dc_constraint_failure_unreachable', DC,
             '    if not alive:',
             '    if False:', tests=DC_TESTS),
    Mutation('dc_no_change_selects', DC,
             'return _impasse("NO_CHANGE", (), {})',
             'return Decision()', tests=DC_TESTS),
    Mutation('dc_cycle_detection_off', DC,
             'if removed != len(alive):',
             'if False:', tests=DC_TESTS),
    Mutation('dc_cycle_only_if_nothing_removed', DC,
             'if removed != len(alive):',
             'if removed == 0:', tests=DC_TESTS),
    Mutation('dc_indegree_not_counted', DC,
             'indegree[worse] += 1',
             'indegree[worse] += 0', tests=DC_TESTS),
    Mutation('dc_kahn_never_releases', DC,
             'pending[b] -= 1',
             'pending[b] -= 0', tests=DC_TESTS),
    Mutation('dc_tie_selects_first', DC,
             'if len(free) > 1:',
             'if len(free) > 99:', tests=DC_TESTS),
    Mutation('dc_tie_code_swapped', DC,
             '"TIE": "DC_IMPASSE_TIE",',
             '"TIE": "DC_IMPASSE_CONFLICT",', tests=DC_TESTS),
    Mutation('dc_conflict_code_swapped', DC,
             '"CONFLICT": "DC_IMPASSE_CONFLICT",',
             '"CONFLICT": "DC_IMPASSE_TIE",', tests=DC_TESTS),
    Mutation('dc_constraint_code_swapped', DC,
             '"CONSTRAINT_FAILURE": "DC_IMPASSE_CONSTRAINT",',
             '"CONSTRAINT_FAILURE": "DC_IMPASSE_NO_CHANGE",', tests=DC_TESTS),
    Mutation('dc_subgoal_goal_prefix_changed', DC,
             'subgoal=Subgoal(kind, "resolve:" + kind, candidates)',
             'subgoal=Subgoal(kind, "resolve " + kind, candidates)', tests=DC_TESTS),
    Mutation('dc_apply_failure_subgoal_prefix_changed', DC,
             'subgoal=Subgoal(kind, "resolve:" + kind, chosen)',
             'subgoal=Subgoal(kind, "resolve " + kind, chosen)', tests=DC_TESTS),
    Mutation('dc_subgoal_dropped', DC,
             'subgoal=Subgoal(kind, "resolve:" + kind, candidates),',
             'subgoal=None,', tests=DC_TESTS),
    Mutation('dc_selected_candidates_dropped', DC,
             'return Decision(selected=free[0], candidates=free, rejected=MappingProxyType(rejected))',
             'return Decision(selected=free[0], candidates=(), rejected=MappingProxyType(rejected))', tests=DC_TESTS),
    Mutation('dc_proposers_none_is_empty', DC,
             'raise DecisionInputError("DC_NO_INPUT", "proposers ausente")',
             'return _impasse("NO_CHANGE", (), {})', tests=DC_TESTS),
    Mutation('dc_proposers_callable_unchecked', DC,
             'or not all(callable(p) for p in proposers):',
             'or False:', tests=DC_TESTS),
    Mutation('dc_apply_callable_unchecked', DC,
             'if apply is not None and not callable(apply):',
             'if False:', tests=DC_TESTS),
    Mutation('dc_rejects_validation_skipped', DC,
             'veto = _rejects(rejects, use_default_rejects)',
             'veto = {}', tests=DC_TESTS),
    Mutation('dc_better_validation_skipped', DC,
             'prefs = _better(better)',
             'prefs = []', tests=DC_TESTS),
    Mutation('dc_proposer_result_type_unchecked', DC,
             'if not isinstance(produced, (list, tuple)):',
             'if False:', tests=DC_TESTS),
    Mutation('dc_proposer_exception_propagates', DC,
             'except Exception as exc:  # noqa: BLE001 - qualquer falha de proposer vira impasse',
             'except ZeroDivisionError as exc:  # noqa: BLE001 - qualquer falha de proposer vira impasse', tests=DC_TESTS),
    Mutation('dc_proposer_error_leaks_message', DC,
             'f"DC_PROPOSER_FAILED: proposer[{index}] {type(exc).__name__}")',
             'f"DC_PROPOSER_FAILED: proposer[{index}] {exc}")', tests=DC_TESTS),
    Mutation('dc_proposer_index_off_by_one', DC,
             'proposer[{index}]',
             'proposer[{index + 1}]', tests=DC_TESTS),
    Mutation('dc_proposer_failure_continues', DC,
             'vira impasse\n            return _impasse(',
             'vira impasse\n            continue\n            return _impasse(', tests=DC_TESTS),
    Mutation('dc_merge_last_spelling_wins', DC,
             'merged.setdefault(key, plain)',
             'merged[key] = plain', tests=DC_TESTS),
    Mutation('dc_apply_runs_on_impasse', DC,
             'if decision.selected is None or apply is None:',
             'if apply is None:', tests=DC_TESTS),
    Mutation('dc_apply_state_not_passed', DC,
             'outcome = apply(decision.selected, state)',
             'outcome = apply(decision.selected, None)', tests=DC_TESTS),
    Mutation('dc_apply_exception_propagates', DC,
             'except Exception as exc:  # noqa: BLE001 - falha de apply não esconde a seleção',
             'except ZeroDivisionError as exc:  # noqa: BLE001 - falha de apply não esconde a seleção', tests=DC_TESTS),
    Mutation('dc_apply_failure_no_impasse', DC,
             'impasse=Impasse(kind, _IMPASSE_CODES[kind], chosen),',
             'impasse=None,', tests=DC_TESTS),
    Mutation('dc_apply_failure_no_subgoal', DC,
             'subgoal=Subgoal(kind, "resolve:" + kind, chosen),',
             'subgoal=None,', tests=DC_TESTS),
    Mutation('dc_apply_failure_selected_dropped', DC,
             'return Decision(selected=decision.selected,\n                        impasse=',
             'return Decision(selected=None,\n                        impasse=', tests=DC_TESTS),
    Mutation('dc_apply_failure_kind_swapped', DC,
             'kind = "OPERATOR_NO_CHANGE"\n        chosen',
             'kind = "NO_CHANGE"\n        chosen', tests=DC_TESTS),
    Mutation('dc_apply_failure_code_swapped', DC,
             '"OPERATOR_NO_CHANGE": "DC_IMPASSE_OPERATOR_NO_CHANGE",',
             '"OPERATOR_NO_CHANGE": "DC_IMPASSE_OPERATOR",', tests=DC_TESTS),
    Mutation('dc_apply_failure_candidates_empty', DC,
             'chosen = (decision.selected,)',
             'chosen = ()', tests=DC_TESTS),
    Mutation('dc_apply_failure_rejected_dropped', DC,
             'candidates=decision.candidates, rejected=decision.rejected,\n                        applied=False',
             'candidates=decision.candidates, rejected={},\n                        applied=False', tests=DC_TESTS),
    Mutation('dc_apply_failure_phases_dropped', DC,
             'error=f"DC_APPLY_FAILED: {type(exc).__name__}", phases=phases)',
             'error=f"DC_APPLY_FAILED: {type(exc).__name__}", phases=())', tests=DC_TESTS),
    Mutation('dc_apply_failure_marked_applied', DC,
             'applied=False, result=None,',
             'applied=True, result=None,', tests=DC_TESTS),
    Mutation('dc_apply_error_leaks_message', DC,
             'error=f"DC_APPLY_FAILED: {type(exc).__name__}"',
             'error=f"DC_APPLY_FAILED: {exc}"', tests=DC_TESTS),
    Mutation('dc_apply_result_dropped', DC,
             'applied=True, result=outcome',
             'applied=True, result=None', tests=DC_TESTS),
    Mutation('dc_apply_phase_missing', DC,
             'phases = ("propose", "select", "apply")',
             'phases = ("propose", "select")', tests=DC_TESTS),
    Mutation('dc_allowed_none_rejects_all', DC,
             '    if allowed is None:\n        return None',
             '    if allowed is None:\n        return frozenset()', tests=DC_TESTS),
    Mutation('dc_allowed_type_unchecked', DC,
             'if not isinstance(allowed, (list, tuple)) or not allowed:',
             'if False:', tests=DC_TESTS),
    Mutation('dc_allowed_empty_accepted', DC,
             'if not isinstance(allowed, (list, tuple)) or not allowed:',
             'if not isinstance(allowed, (list, tuple)):', tests=DC_TESTS),
    Mutation('dc_allowed_items_not_normalized', DC,
             '_text(item, "DC_BAD_ALLOWED", "operador permitido")[1]',
             '_text(item, "DC_BAD_ALLOWED", "operador permitido")[0]', tests=DC_TESTS),
    Mutation('dc_allowed_item_code_swapped', DC,
             '_text(item, "DC_BAD_ALLOWED", "operador permitido")',
             '_text(item, "DC_BAD_REJECTS", "operador permitido")', tests=DC_TESTS),
    Mutation('dc_allowed_container_code_swapped', DC,
             'raise DecisionInputError("DC_BAD_ALLOWED", "allowed deve ser lista ou tupla não vazia")',
             'raise DecisionInputError("DC_BAD_REJECTS", "allowed deve ser lista ou tupla não vazia")', tests=DC_TESTS),
    Mutation('dc_vocabulary_check_off', DC,
             'elif allowed is not None and key not in allowed:',
             'elif False:', tests=DC_TESTS),
    Mutation('dc_vocabulary_inverted', DC,
             'elif allowed is not None and key not in allowed:',
             'elif allowed is not None and key in allowed:', tests=DC_TESTS),
    Mutation('dc_vocabulary_beats_rejects', DC,
             'if key in rejects:\n            blocked[key] = rejects[key]\n        elif canonical is not None and canonical in rejects:',
             'if allowed is not None and key not in allowed:\n            blocked[key] = _OUT_OF_VOCABULARY\n        elif key in rejects:\n            blocked[key] = rejects[key]\n        elif canonical is not None and canonical in rejects:', tests=DC_TESTS),
    Mutation('dc_vocabulary_reason_changed', DC,
             '_OUT_OF_VOCABULARY = "operador fora do vocabulário permitido"',
             '_OUT_OF_VOCABULARY = "bloqueado"', tests=DC_TESTS),
    Mutation('dc_vocabulary_not_passed_in_run', DC,
             '_decide(list(merged.items()), veto, prefs, vocabulary)',
             '_decide(list(merged.items()), veto, prefs, None)', tests=DC_TESTS),
    Mutation('dc_vocabulary_not_passed_in_select', DC,
             '_better(better), _allowed(allowed))',
             '_better(better), None)', tests=DC_TESTS),
    Mutation('dc_rejected_proxy_dropped_in_impasse', DC,
             'rejected=MappingProxyType(rejected),\n        error=error,',
             'rejected=rejected,\n        error=error,', tests=DC_TESTS),
    Mutation('dc_rejected_proxy_dropped_in_selection', DC,
             'candidates=free, rejected=MappingProxyType(rejected))',
             'candidates=free, rejected=rejected)', tests=DC_TESTS),
    Mutation('dc_rejected_default_mutable', DC,
             'field(default_factory=lambda: MappingProxyType({}))',
             'field(default_factory=dict)', tests=DC_TESTS),
    Mutation('dc_decision_not_frozen', DC,
             '@dataclass(frozen=True)\nclass Decision:',
             '@dataclass\nclass Decision:', tests=DC_TESTS),
    Mutation('dc_impasse_not_frozen', DC,
             '@dataclass(frozen=True)\nclass Impasse:',
             '@dataclass\nclass Impasse:', tests=DC_TESTS),
    Mutation('dc_subgoal_not_frozen', DC,
             '@dataclass(frozen=True)\nclass Subgoal:',
             '@dataclass\nclass Subgoal:', tests=DC_TESTS),

    # --- veto por nome canônico (veto_key) -----------------------------------------------------------------
    Mutation('vk_no_nfkc', EFFECTS,
             'unicodedata.normalize("NFKC", str.__str__(name))', 'str.__str__(name)', tests=VK_TESTS),
    Mutation('vk_keeps_invisible_chars', EFFECTS,
             'c.isspace() or (\n        c not in _FILLERS and unicodedata.category(c) not in _DROPPED_CATEGORIES)', 'True',
             tests=VK_TESTS),
    Mutation('vk_drops_control_whitespace', EFFECTS,
             'c.isspace() or (\n        c not in _FILLERS and unicodedata.category(c) not in _DROPPED_CATEGORIES)',
             '(c not in _FILLERS and unicodedata.category(c) not in _DROPPED_CATEGORIES)', tests=VK_TESTS),
    Mutation('vk_keeps_cf_only', EFFECTS,
             '_DROPPED_CATEGORIES = ("Cf", "Cc", "Mn", "Me")', '_DROPPED_CATEGORIES = ("Cc", "Mn", "Me")',
             tests=VK_TESTS),
    Mutation('vk_keeps_cc_only', EFFECTS,
             '_DROPPED_CATEGORIES = ("Cf", "Cc", "Mn", "Me")', '_DROPPED_CATEGORIES = ("Cf", "Mn", "Me")',
             tests=VK_TESTS),
    Mutation('vk_keeps_mn', EFFECTS,
             '_DROPPED_CATEGORIES = ("Cf", "Cc", "Mn", "Me")', '_DROPPED_CATEGORIES = ("Cf", "Cc", "Me")',
             tests=VK2_TESTS),
    Mutation('vk_keeps_me', EFFECTS,
             '_DROPPED_CATEGORIES = ("Cf", "Cc", "Mn", "Me")', '_DROPPED_CATEGORIES = ("Cf", "Cc", "Mn")',
             tests=VK2_TESTS),
    Mutation('vk_fillers_off', EFFECTS,
             'c not in _FILLERS and unicodedata.category(c)', 'unicodedata.category(c)', tests=VK2_TESTS),
    Mutation('vk_filler_hangul_choseong_kept', EFFECTS, r'\u115f', '', tests=VK2_TESTS),
    Mutation('vk_filler_hangul_jungseong_kept', EFFECTS, r'\u1160', '', tests=VK2_TESTS),
    Mutation('vk_filler_braille_blank_kept', EFFECTS, r'\u2800', '', tests=VK2_TESTS),
    Mutation('vk_sep_no_whitespace', EFFECTS,
             r'[\s\-.:/\\,\u2010-\u2015\u2212\u00b7]+', r'[\-.:/\\,\u2010-\u2015\u2212\u00b7]+', tests=VK_TESTS),
    Mutation('vk_sep_no_hyphen', EFFECTS,
             r'[\s\-.:/\\,\u2010-\u2015\u2212\u00b7]+', r'[\s.:/\\,\u2010-\u2015\u2212\u00b7]+', tests=VK_TESTS),
    Mutation('vk_sep_no_dot', EFFECTS,
             r'[\s\-.:/\\,\u2010-\u2015\u2212\u00b7]+', r'[\s\-:/\\,\u2010-\u2015\u2212\u00b7]+', tests=VK_TESTS),
    Mutation('vk_sep_no_colon', EFFECTS,
             r'[\s\-.:/\\,\u2010-\u2015\u2212\u00b7]+', r'[\s\-./\\,\u2010-\u2015\u2212\u00b7]+', tests=VK_TESTS),
    Mutation('vk_sep_no_slash', EFFECTS,
             r'[\s\-.:/\\,\u2010-\u2015\u2212\u00b7]+', r'[\s\-.:\\,\u2010-\u2015\u2212\u00b7]+', tests=VK_TESTS),
    Mutation('vk_sep_no_backslash', EFFECTS,
             r'[\s\-.:/\\,\u2010-\u2015\u2212\u00b7]+', r'[\s\-.:/,\u2010-\u2015\u2212\u00b7]+', tests=VK_TESTS),
    Mutation('vk_sep_no_comma', EFFECTS,
             r'[\s\-.:/\\,\u2010-\u2015\u2212\u00b7]+', r'[\s\-.:/\\\u2010-\u2015\u2212\u00b7]+', tests=VK_TESTS),
    Mutation('vk_sep_dash_range_short', EFFECTS,
             r'[\s\-.:/\\,\u2010-\u2015\u2212\u00b7]+', r'[\s\-.:/\\,\u2010-\u2014\u2212\u00b7]+', tests=VK_TESTS),
    Mutation('vk_sep_no_minus_sign', EFFECTS,
             r'[\s\-.:/\\,\u2010-\u2015\u2212\u00b7]+', r'[\s\-.:/\\,\u2010-\u2015\u00b7]+', tests=VK_TESTS),
    Mutation('vk_sep_no_middle_dot', EFFECTS,
             r'[\s\-.:/\\,\u2010-\u2015\u2212\u00b7]+', r'[\s\-.:/\\,\u2010-\u2015\u2212]+', tests=VK_TESTS),
    Mutation('vk_call_syntax_off', EFFECTS,
             r'(?:\(_*\))?[_;!?]*\Z', r'\Z', tests=VK_TESTS),
    Mutation('vk_call_no_parens', EFFECTS,
             r'(?:\(_*\))?[_;!?]*\Z', r'[_;!?]*\Z', tests=VK_TESTS),
    Mutation('vk_call_no_trailing_marks', EFFECTS,
             r'(?:\(_*\))?[_;!?]*\Z', r'(?:\(_*\))?\Z', tests=VK_TESTS),
    Mutation('vk_call_no_semicolon', EFFECTS,
             r'(?:\(_*\))?[_;!?]*\Z', r'(?:\(_*\))?[_!?]*\Z', tests=VK_TESTS),
    Mutation('vk_call_no_bang', EFFECTS,
             r'(?:\(_*\))?[_;!?]*\Z', r'(?:\(_*\))?[_;?]*\Z', tests=VK_TESTS),
    Mutation('vk_call_no_question', EFFECTS,
             r'(?:\(_*\))?[_;!?]*\Z', r'(?:\(_*\))?[_;!]*\Z', tests=VK_TESTS),
    Mutation('vk_call_rejects_blank_parens', EFFECTS,
             r'(?:\(_*\))?[_;!?]*\Z', r'(?:\(\))?[_;!?]*\Z', tests=VK_TESTS),
    Mutation('vk_call_marks_no_underscore', EFFECTS,
             r'(?:\(_*\))?[_;!?]*\Z', r'(?:\(_*\))?[;!?]*\Z', tests=VK2_TESTS),
    Mutation('vk_mcts_non_str_candidate_vetoed', MCTS,
             'if not isinstance(action, str) or any(v["action"] == action for v in vetoed):',
             'if any(v["action"] == action for v in vetoed):', tests=VK_MCTS_NON_STR_TESTS),
    Mutation('vk_lookup_non_str_hashed', EFFECTS,
             'if isinstance(action, str) and action in vetoes:', 'if action in vetoes:', tests=VK2_TESTS),
    Mutation('vk_underscores_not_collapsed', EFFECTS,
             'text = re.sub(r"_+", "_", text).strip("_")', 'text = text.strip("_")', tests=VK_TESTS),
    Mutation('vk_edges_not_stripped', EFFECTS,
             'text = re.sub(r"_+", "_", text).strip("_")', 'text = re.sub(r"_+", "_", text)', tests=VK_TESTS),
    Mutation('vk_ascii_check_off', EFFECTS,
             'if not text or not _ASCII_KEY.fullmatch(text):', 'if not text:', tests=VK_TESTS),
    Mutation('vk_ascii_check_after_upper', EFFECTS,
             'if not text or not _ASCII_KEY.fullmatch(text):\n        return None\n    return text.upper()',
             'text = text.upper()\n    if not text or not _ASCII_KEY.fullmatch(text):\n        return None\n    return text',
             tests=VK_TESTS),
    Mutation('vk_ascii_unanchored', EFFECTS,
             '_ASCII_KEY.fullmatch(text)', '_ASCII_KEY.match(text)', tests=VK_TESTS),
    Mutation('vk_no_upper', EFFECTS,
             'return text.upper()', 'return text', tests=VK_TESTS),
    Mutation('vk_non_str_accepted', EFFECTS,
             'if not isinstance(name, str):\n        return None\n    text = unicodedata',
             'text = unicodedata', tests=VK_TESTS),
    Mutation('vk_calls_caller_str', EFFECTS,
             'str.__str__(name))', 'str(name))', tests=VK_TESTS),
    Mutation('vk_index_last_wins', EFFECTS,
             'index.setdefault(key, reason)', 'index[key] = reason', tests=VK_TESTS),
    Mutation('vk_index_keeps_none_key', EFFECTS,
             'if key is not None:\n            index.setdefault', 'if True:\n            index.setdefault', tests=VK_TESTS),
    Mutation('vk_lookup_canonical_before_exact', EFFECTS,
             'if isinstance(action, str) and action in vetoes:\n        return True, vetoes[action]\n    key = veto_key(action)',
             'key = veto_key(action)\n    if key is not None and (index if index is not None else veto_index(vetoes)).get(key) is not None:\n'
             '        return True, (index if index is not None else veto_index(vetoes))[key]', tests=VK_TESTS),
    Mutation('vk_lookup_exact_off', EFFECTS,
             'if isinstance(action, str) and action in vetoes:', 'if False:', tests=VK_TESTS),
    Mutation('vk_lookup_reason_dropped', EFFECTS,
             'return True, vetoes[action]', 'return True, None', tests=VK_TESTS),
    Mutation('vk_lookup_unmatched_is_veto', EFFECTS,
             'if key is None:\n        return False, None', 'if key is None:\n        return True, None', tests=VK_TESTS),
    Mutation('vk_lookup_canonical_off', EFFECTS,
             'if key in table:\n        return True, table[key]', 'if False:\n        return True, table[key]',
             tests=VK_TESTS),
    Mutation('vk_lookup_ignores_given_index', EFFECTS,
             'table = index if index is not None else veto_index(vetoes)', 'table = veto_index(vetoes)',
             tests=VK_TESTS),
    Mutation('vk_declare_accepts_non_canonical', CAUSAL,
             'if veto_key(action) is None:', 'if False:', tests=VK_TESTS),
    Mutation('vk_mcts_no_dedup', MCTS,
             'if not isinstance(action, str) or any(v["action"] == action for v in vetoed):',
             'if not isinstance(action, str):', tests=VK_TESTS),
    Mutation('vk_mcts_index_ignored', MCTS,
             'hit, reason = veto_lookup(action, self.vetoes, veto_canon)',
             'hit, reason = (action in self.vetoes, self.vetoes.get(action))', tests=VK_TESTS),
    Mutation('vk_scm_index_ignored', SCM_CF,
             '((a, veto_lookup(a, vetoes, veto_canon)) for a in dict.fromkeys(seq))',
             '((a, (a in vetoes, vetoes.get(a))) for a in dict.fromkeys(seq))', tests=VK_TESTS),
    Mutation('vk_dc_default_canon_missing', DC,
             'canon: Dict[str, str] = dict(_FROZEN_DEFAULT_CANON) if use_default else {}',
             'canon: Dict[str, str] = {}', tests=VK_TESTS),
    Mutation('vk_dc_default_canon_always_on', DC,
             'canon: Dict[str, str] = dict(_FROZEN_DEFAULT_CANON) if use_default else {}',
             'canon: Dict[str, str] = dict(_FROZEN_DEFAULT_CANON)', tests=VK_TESTS),
    Mutation('vk_dc_default_canon_live', DC,
             'return MappingProxyType({key: str.__str__(reason) for key, reason in index.items()})',
             'return {key: str.__str__(reason) for key, reason in index.items()}', tests=VK_TESTS),
    Mutation('vk_dc_default_canon_not_frozen_at_call', DC,
             'index = veto_index({str.__str__(name): reason for name, reason in DEFAULT_VETOES.items()})',
             'index = {}', tests=VK_TESTS),
    Mutation('vk_dc_user_canon_dropped', DC,
             'canonical = veto_key(plain)\n        if canonical is not None:',
             'canonical = veto_key(plain)\n        if False:', tests=VK_TESTS),
    Mutation('vk_dc_user_canon_last_wins', DC,
             'canon.setdefault(canonical, str.__str__(reason))',
             'canon[canonical] = str.__str__(reason)', tests=VK_TESTS),
    Mutation('vk_dc_canon_overrides_exact', DC,
             'for key, reason in canon.items():\n        out.setdefault(key, reason)',
             'for key, reason in canon.items():\n        out[key] = reason', tests=VK_TESTS),
    Mutation('vk_dc_canon_not_applied', DC,
             'for key, reason in canon.items():\n        out.setdefault(key, reason)',
             'for key, reason in canon.items():\n        pass', tests=VK_TESTS),
    Mutation('vk_dc_query_canonical_off', DC,
             'elif canonical is not None and canonical in rejects:', 'elif False:', tests=VK_TESTS),
    Mutation('vk_dc_query_none_canonical_vetoed', DC,
             'elif canonical is not None and canonical in rejects:', 'elif canonical in rejects or canonical is None:',
             tests=VK_TESTS),
    Mutation('vk_dc_query_reason_wrong', DC,
             'blocked[key] = rejects[canonical]', 'blocked[key] = _OUT_OF_VOCABULARY', tests=VK_TESTS),
    Mutation('vk_dc_vocabulary_before_canonical', DC,
             'elif canonical is not None and canonical in rejects:  # veto por chave canônica (vence o vocabulário)\n            blocked[key] = rejects[canonical]\n        elif allowed is not None and key not in allowed:\n            blocked[key] = _OUT_OF_VOCABULARY',
             'elif allowed is not None and key not in allowed:\n            blocked[key] = _OUT_OF_VOCABULARY\n        elif canonical is not None and canonical in rejects:\n            blocked[key] = rejects[canonical]',
             tests=VK_TESTS),
    Mutation('tr_event_id_truncated', TR, 'event_id=str(uuid.uuid4()),', 'event_id=str(uuid.uuid4())[:8],', tests=TR_TESTS),
    Mutation('tr_event_id_uuid1', TR, 'event_id=str(uuid.uuid4()),', 'event_id=str(uuid.uuid1()),', tests=TR_TESTS),
    Mutation('tr_timestamp_not_clock', TR, 'timestamp=time.time(),', 'timestamp=0.0,', tests=TR_TESTS),
    Mutation('tr_event_not_appended', TR, 'self.events.append(event)\n        self.total_events_tracked += 1', 'self.total_events_tracked += 1', tests=TR_TESTS),
    Mutation('tr_event_counter_dropped', TR, 'self.total_events_tracked += 1', 'self.total_events_tracked += 0', tests=TR_TESTS),
    Mutation('tr_event_duration_dropped', TR, 'duration=duration,\n            description=description\n        )', 'duration=None,\n            description=description\n        )', tests=TR_TESTS),
    Mutation('tr_event_description_dropped', TR, 'description=description\n        )', 'description=""\n        )', tests=TR_TESTS),
    Mutation('tr_event_type_dropped', TR, 'event_type=event_type,\n            timestamp', 'event_type="",\n            timestamp', tests=TR_TESTS),
    Mutation('tr_relations_not_detected', TR, 'self._detect_temporal_relations(event)', 'pass', tests=TR_TESTS),
    Mutation('tr_detect_includes_new_event', TR, 'for existing_event in self.events[:-1]:', 'for existing_event in self.events:', tests=TR_TESTS),
    Mutation('tr_detect_order_reversed', TR, 'for existing_event in self.events[:-1]:', 'for existing_event in reversed(self.events[:-1]):', tests=TR_TESTS),
    Mutation('tr_detect_skips_first', TR, 'for existing_event in self.events[:-1]:', 'for existing_event in self.events[1:-1]:', tests=TR_TESTS),
    Mutation('tr_relation_not_stored', TR, 'self.temporal_relations.append(relation)\n                self.total_relations_detected += 1', 'self.total_relations_detected += 1', tests=TR_TESTS),
    Mutation('tr_relation_counter_dropped', TR, 'self.total_relations_detected += 1', 'self.total_relations_detected += 0', tests=TR_TESTS),
    Mutation('tr_relation_arguments_swapped', TR, 'self._infer_temporal_relation(existing_event, new_event)', 'self._infer_temporal_relation(new_event, existing_event)', tests=TR_TESTS),
    Mutation('tr_relation_diff_reversed', TR, 'time_diff = event2.timestamp - event1.timestamp', 'time_diff = event1.timestamp - event2.timestamp', tests=TR_TESTS),
    Mutation('tr_before_threshold_inclusive', TR, 'if time_diff > 0.1:', 'if time_diff >= 0.1:', tests=TR_TESTS),
    Mutation('tr_before_threshold_wider', TR, 'if time_diff > 0.1:', 'if time_diff > 0.2:', tests=TR_TESTS),
    Mutation('tr_before_threshold_zero', TR, 'if time_diff > 0.1:', 'if time_diff > 0:', tests=TR_TESTS),
    Mutation('tr_after_threshold_inclusive', TR, 'elif time_diff < -0.1:', 'elif time_diff <= -0.1:', tests=TR_TESTS),
    Mutation('tr_after_threshold_wider', TR, 'elif time_diff < -0.1:', 'elif time_diff < -0.2:', tests=TR_TESTS),
    Mutation('tr_after_threshold_zero', TR, 'elif time_diff < -0.1:', 'elif time_diff < 0:', tests=TR_TESTS),
    Mutation('tr_before_label_after', TR, 'relation_type = "before"', 'relation_type = "after"', tests=TR_TESTS),
    Mutation('tr_after_label_before', TR, 'relation_type = "after"', 'relation_type = "before"', tests=TR_TESTS),
    Mutation('tr_simultaneous_label_changed', TR, 'relation_type = "simultaneous"', 'relation_type = "before"', tests=TR_TESTS),
    Mutation('tr_before_confidence_changed', TR, 'relation_type = "before"\n            confidence = 0.9', 'relation_type = "before"\n            confidence = 0.8', tests=TR_TESTS),
    Mutation('tr_after_confidence_changed', TR, 'relation_type = "after"\n            confidence = 0.9', 'relation_type = "after"\n            confidence = 0.8', tests=TR_TESTS),
    Mutation('tr_simultaneous_confidence_changed', TR, 'confidence = 0.7', 'confidence = 0.6', tests=TR_TESTS),
    Mutation('tr_overlap_guard_or', TR, 'if event1.duration and event2.duration:', 'if event1.duration or event2.duration:', tests=TR_TESTS),
    Mutation('tr_overlap_guard_first_only', TR, 'if event1.duration and event2.duration:', 'if event1.duration:', tests=TR_TESTS),
    Mutation('tr_overlap_guard_none_check', TR, 'if event1.duration and event2.duration:', 'if event1.duration is not None and event2.duration is not None:', tests=TR_TESTS),
    Mutation('tr_overlap_guard_dropped', TR, 'if event1.duration and event2.duration:', 'if False:', tests=TR_TESTS),
    Mutation('tr_event1_end_subtracts', TR, 'event1_end = event1.timestamp + event1.duration', 'event1_end = event1.timestamp - event1.duration', tests=TR_TESTS),
    Mutation('tr_event2_end_subtracts', TR, 'event2_end = event2.timestamp + event2.duration', 'event2_end = event2.timestamp - event2.duration', tests=TR_TESTS),
    Mutation('tr_during_start_strict', TR, 'event1.timestamp <= event2.timestamp and', 'event1.timestamp < event2.timestamp and', tests=TR_TESTS),
    Mutation('tr_during_end_strict', TR, 'event1_end >= event2_end:', 'event1_end > event2_end:', tests=TR_TESTS),
    Mutation('tr_during_needs_either', TR, 'event1.timestamp <= event2.timestamp and event1_end >= event2_end:', 'event1.timestamp <= event2.timestamp or event1_end >= event2_end:', tests=TR_TESTS),
    Mutation('tr_during_label_changed', TR, 'relation_type = "during"', 'relation_type = "overlaps"', tests=TR_TESTS),
    Mutation('tr_during_confidence_changed', TR, 'confidence = 0.85', 'confidence = 0.8', tests=TR_TESTS),
    Mutation('tr_overlaps_start_inclusive', TR, 'event1.timestamp < event2_end and', 'event1.timestamp <= event2_end and', tests=TR_TESTS),
    Mutation('tr_overlaps_end_inclusive', TR, 'event1_end > event2.timestamp)', 'event1_end >= event2.timestamp)', tests=TR_TESTS),
    Mutation('tr_overlaps_needs_either', TR, 'event1.timestamp < event2_end and event1_end > event2.timestamp)', 'event1.timestamp < event2_end or event1_end > event2.timestamp)', tests=TR_TESTS),
    Mutation('tr_overlaps_label_changed', TR, 'relation_type = "overlaps"', 'relation_type = "during"', tests=TR_TESTS),
    Mutation('tr_overlaps_confidence_changed', TR, 'relation_type = "overlaps"\n                confidence = 0.8', 'relation_type = "overlaps"\n                confidence = 0.85', tests=TR_TESTS),
    Mutation('tr_relation_event1_swapped', TR, 'event1_id=event1.event_id,', 'event1_id=event2.event_id,', tests=TR_TESTS),
    Mutation('tr_relation_event2_swapped', TR, 'event2_id=event2.event_id,', 'event2_id=event1.event_id,', tests=TR_TESTS),
    Mutation('tr_relation_id_truncated', TR, 'relation_id=str(uuid.uuid4()),', 'relation_id=str(uuid.uuid4())[:8],', tests=TR_TESTS),
    Mutation('tr_sequence_selects_complement', TR, 'if e.event_id in event_ids]', 'if e.event_id not in event_ids]', tests=TR_TESTS),
    Mutation('tr_sequence_not_sorted', TR, 'sequence_events.sort(key=lambda e: e.timestamp)', 'pass', tests=TR_TESTS),
    Mutation('tr_sequence_sorted_descending', TR, 'sequence_events.sort(key=lambda e: e.timestamp)', 'sequence_events.sort(key=lambda e: e.timestamp, reverse=True)', tests=TR_TESTS),
    Mutation('tr_sequence_sorted_by_duration', TR, 'sequence_events.sort(key=lambda e: e.timestamp)', 'sequence_events.sort(key=lambda e: e.duration or 0)', tests=TR_TESTS),
    Mutation('tr_sequence_single_event_duration', TR, 'if len(sequence_events) >= 2:', 'if len(sequence_events) >= 1:', tests=TR_TESTS),
    Mutation('tr_sequence_needs_three', TR, 'if len(sequence_events) >= 2:', 'if len(sequence_events) > 2:', tests=TR_TESTS),
    Mutation('tr_sequence_start_last', TR, 'start_time = sequence_events[0].timestamp', 'start_time = sequence_events[-1].timestamp', tests=TR_TESTS),
    Mutation('tr_sequence_end_first', TR, 'end_time = sequence_events[-1].timestamp', 'end_time = sequence_events[0].timestamp', tests=TR_TESTS),
    Mutation('tr_sequence_last_duration_dropped', TR, 'if sequence_events[-1].duration:\n                end_time += sequence_events[-1].duration', 'if False:\n                end_time += sequence_events[-1].duration', tests=TR_TESTS),
    Mutation('tr_sequence_last_duration_subtracted', TR, 'end_time += sequence_events[-1].duration', 'end_time -= sequence_events[-1].duration', tests=TR_TESTS),
    Mutation('tr_sequence_duration_added', TR, 'total_duration = end_time - start_time', 'total_duration = end_time + start_time', tests=TR_TESTS),
    Mutation('tr_sequence_short_duration_changed', TR, 'total_duration = 0.0', 'total_duration = 1.0', tests=TR_TESTS),
    Mutation('tr_sequence_chain_from_input', TR, 'causal_chain = [e.event_id for e in sequence_events]', 'causal_chain = list(event_ids)', tests=TR_TESTS),
    Mutation('tr_sequence_chain_reversed', TR, 'causal_chain = [e.event_id for e in sequence_events]', 'causal_chain = [e.event_id for e in reversed(sequence_events)]', tests=TR_TESTS),
    Mutation('tr_sequence_id_truncated', TR, 'sequence_id=str(uuid.uuid4()),', 'sequence_id=str(uuid.uuid4())[:8],', tests=TR_TESTS),
    Mutation('tr_sequence_not_stored', TR, 'self.sequences.append(sequence)', 'pass', tests=TR_TESTS),
    Mutation('tr_sequence_counter_dropped', TR, 'self.total_sequences_built += 1', 'self.total_sequences_built += 0', tests=TR_TESTS),
    Mutation('tr_sequence_stats_dropped', TR, 'self._update_sequence_statistics(len(sequence_events))', 'pass', tests=TR_TESTS),
    Mutation('tr_sequence_stats_uses_input_length', TR, 'self._update_sequence_statistics(len(sequence_events))', 'self._update_sequence_statistics(len(event_ids))', tests=TR_TESTS),
    Mutation('tr_average_first_guard_dropped', TR, 'if self.avg_sequence_length == 0:', 'if False:', tests=TR_TESTS),
    Mutation('tr_average_first_guard_inverted', TR, 'if self.avg_sequence_length == 0:', 'if self.avg_sequence_length != 0:', tests=TR_TESTS),
    Mutation('tr_average_first_value_changed', TR, 'float(sequence_length)', 'float(sequence_length + 1)', tests=TR_TESTS),
    Mutation('tr_average_is_arithmetic_mean', TR, '(self.avg_sequence_length + sequence_length) / 2', '(self.avg_sequence_length * self.total_sequences_built + sequence_length) / (self.total_sequences_built + 1)', tests=TR_TESTS),
    Mutation('tr_average_wrong_divisor', TR, '(self.avg_sequence_length + sequence_length) / 2', '(self.avg_sequence_length + sequence_length) / 3', tests=TR_TESTS),
    Mutation('tr_average_not_halved', TR, '(self.avg_sequence_length + sequence_length) / 2', 'self.avg_sequence_length + sequence_length', tests=TR_TESTS),
    Mutation('tr_duration_selects_other_event', TR, 'if e.event_id == event_id), None)', 'if e.event_id != event_id), None)', tests=TR_TESTS),
    Mutation('tr_duration_missing_returns_zero', TR, 'if not event:\n            return None', 'if not event:\n            return 0.0', tests=TR_TESTS),
    Mutation('tr_duration_explicit_none_check', TR, 'if event.duration:\n            return event.duration', 'if event.duration is not None:\n            return event.duration', tests=TR_TESTS),
    Mutation('tr_duration_explicit_ignored', TR, 'if event.duration:\n            return event.duration', 'if False:\n            return event.duration', tests=TR_TESTS),
    Mutation('tr_duration_similar_other_type', TR, 'e.event_type == event.event_type and e.duration]', 'e.event_type != event.event_type and e.duration]', tests=TR_TESTS),
    Mutation('tr_duration_similar_any_type', TR, 'e.event_type == event.event_type and e.duration]', 'e.duration]', tests=TR_TESTS),
    Mutation('tr_duration_similar_includes_unset', TR, 'e.event_type == event.event_type and e.duration]', 'e.event_type == event.event_type]', tests=TR_TESTS),
    Mutation('tr_duration_average_wrong_divisor', TR, '/ len(similar_events)', '/ len(self.events)', tests=TR_TESTS),
    Mutation('tr_duration_average_is_max', TR, 'avg_duration = sum(e.duration for e in similar_events) / len(similar_events)', 'avg_duration = max(e.duration for e in similar_events)', tests=TR_TESTS),
    Mutation('tr_duration_average_is_sum', TR, 'avg_duration = sum(e.duration for e in similar_events) / len(similar_events)', 'avg_duration = sum(e.duration for e in similar_events)', tests=TR_TESTS),
    Mutation('tr_duration_no_estimate_ignored', TR, 'if similar_events:\n            avg_duration', 'if False:\n            avg_duration', tests=TR_TESTS),
    Mutation('tr_window_start_exclusive', TR, 'if start_time <= event.timestamp <= end_time:', 'if start_time < event.timestamp <= end_time:', tests=TR_TESTS),
    Mutation('tr_window_end_exclusive', TR, 'if start_time <= event.timestamp <= end_time:', 'if start_time <= event.timestamp < end_time:', tests=TR_TESTS),
    Mutation('tr_window_ignores_start', TR, 'if start_time <= event.timestamp <= end_time:', 'if event.timestamp <= end_time:', tests=TR_TESTS),
    Mutation('tr_window_ignores_end', TR, 'if start_time <= event.timestamp <= end_time:', 'if start_time <= event.timestamp:', tests=TR_TESTS),
    Mutation('tr_window_duplicates_events', TR, 'elif event.duration:', 'if event.duration:', tests=TR_TESTS),
    Mutation('tr_window_duration_ignored', TR, 'elif event.duration:', 'elif False:', tests=TR_TESTS),
    Mutation('tr_window_event_end_subtracts', TR, 'event_end = event.timestamp + event.duration', 'event_end = event.timestamp - event.duration', tests=TR_TESTS),
    Mutation('tr_window_event_end_start_exclusive', TR, 'if start_time <= event_end <= end_time:', 'if start_time < event_end <= end_time:', tests=TR_TESTS),
    Mutation('tr_window_event_end_end_exclusive', TR, 'if start_time <= event_end <= end_time:', 'if start_time <= event_end < end_time:', tests=TR_TESTS),
    Mutation('tr_window_event_end_ignores_end', TR, 'if start_time <= event_end <= end_time:', 'if start_time <= event_end:', tests=TR_TESTS),
    Mutation('tr_predict_prefix_longer', TR, 'seq.events[:len(current_sequence_ids)]]', 'seq.events[:len(current_sequence_ids) + 1]]', tests=TR_TESTS),
    Mutation('tr_predict_prefix_dropped', TR, 'seq.events[:len(current_sequence_ids)]]', 'seq.events]', tests=TR_TESTS),
    Mutation('tr_predict_intersection_union', TR, 'set(seq_event_ids).intersection(set(current_sequence_ids))', 'set(seq_event_ids).union(set(current_sequence_ids))', tests=TR_TESTS),
    Mutation('tr_predict_tolerance_strict', TR, '>= len(current_sequence_ids) * 0.7', '> len(current_sequence_ids) * 0.7', tests=TR_TESTS),
    Mutation('tr_predict_tolerance_stricter', TR, '* 0.7:', '* 0.8:', tests=TR_TESTS),
    Mutation('tr_predict_tolerance_looser', TR, '* 0.7:', '* 0.5:', tests=TR_TESTS),
    Mutation('tr_predict_tolerance_full', TR, '* 0.7:', '* 1.0:', tests=TR_TESTS),
    Mutation('tr_predict_length_inclusive', TR, 'if len(seq.events) > len(current_sequence_ids):', 'if len(seq.events) >= len(current_sequence_ids):', tests=TR_TESTS),
    Mutation('tr_predict_length_guard_dropped', TR, 'if len(seq.events) > len(current_sequence_ids):', 'if True:', tests=TR_TESTS),
    Mutation('tr_predict_next_from_end', TR, 'seq.events[len(current_sequence_ids)]', 'seq.events[-1]', tests=TR_TESTS),
    Mutation('tr_predict_next_is_current', TR, 'seq.events[len(current_sequence_ids)]', 'seq.events[len(current_sequence_ids) - 1]', tests=TR_TESTS),
    Mutation('tr_predict_returns_event_id', TR, 'next_events.append(next_event.event_type)', 'next_events.append(next_event.event_id)', tests=TR_TESTS),
    Mutation('tr_predict_first_vote', TR, 'Counter(next_events).most_common(1)[0][0]', 'next_events[0]', tests=TR_TESTS),
    Mutation('tr_predict_last_vote', TR, 'Counter(next_events).most_common(1)[0][0]', 'next_events[-1]', tests=TR_TESTS),
    Mutation('tr_predict_least_common', TR, 'Counter(next_events).most_common(1)[0][0]', 'Counter(next_events).most_common()[-1][0]', tests=TR_TESTS),
    Mutation('tr_predict_no_votes_guard_dropped', TR, 'if next_events:', 'if True:', tests=TR_TESTS),
    Mutation('tr_predict_no_similar_guard_dropped', TR, 'if similar_sequences:', 'if True:', tests=TR_TESTS),
    Mutation('tr_predict_default_changed', TR, '                return most_common\n        \n        return None', '                return most_common\n        \n        return ""', tests=TR_TESTS),
    Mutation('tr_stats_events_wrong', TR, '"total_events_tracked": self.total_events_tracked,', '"total_events_tracked": self.total_relations_detected,', tests=TR_TESTS),
    Mutation('tr_stats_relations_wrong', TR, '"total_relations_detected": self.total_relations_detected,', '"total_relations_detected": self.total_events_tracked,', tests=TR_TESTS),
    Mutation('tr_stats_sequences_wrong', TR, '"total_sequences_built": self.total_sequences_built,', '"total_sequences_built": len(self.events),', tests=TR_TESTS),
    Mutation('tr_stats_average_wrong', TR, '"avg_sequence_length": self.avg_sequence_length,', '"avg_sequence_length": float(self.total_sequences_built),', tests=TR_TESTS),
    Mutation('tr_stats_active_events_zero', TR, '"active_events": len(self.events),', '"active_events": 0,', tests=TR_TESTS),
    Mutation('tr_stats_relations_zero', TR, '"temporal_relations": len(self.temporal_relations)\n        }', '"temporal_relations": 0\n        }', tests=TR_TESTS),
    Mutation('tr_init_causal_not_stored', TR, 'self.causal = causal_reasoning', 'self.causal = None', tests=TR_TESTS),
    Mutation('tr_init_planner_not_stored', TR, 'self.planner = planner\n', 'self.planner = None\n', tests=TR_TESTS),
    Mutation('tr_init_world_model_not_stored', TR, 'self.world_model = world_model', 'self.world_model = None', tests=TR_TESTS),
    Mutation('tr_init_params_reordered', TR, 'def __init__(self, causal_reasoning=None, planner=None, world_model=None):', 'def __init__(self, planner=None, causal_reasoning=None, world_model=None):', tests=TR_TESTS),
    Mutation('tr_init_average_started_nonzero', TR, 'self.avg_sequence_length = 0.0', 'self.avg_sequence_length = 1.0', tests=TR_TESTS),
    Mutation('tr_banner_dropped', TR, 'print("⏰🔗 POST 41', 'pass  # print("⏰🔗 POST 41', tests=TR_TESTS),
    Mutation('tr_banner_text_changed', TR, 'Temporal reasoning active', 'Temporal reasoning inactive', tests=TR_TESTS),
    Mutation('tr_event_fields_reordered', TR, 'event_type: str\n    timestamp: float', 'timestamp: float\n    event_type: str', tests=TR_TESTS),
    Mutation('tr_relation_fields_reordered', TR, 'event1_id: str\n    event2_id: str', 'event2_id: str\n    event1_id: str', tests=TR_TESTS),
    Mutation('tr_sequence_not_dataclass', TR, '@dataclass\nclass TemporalSequence', 'class TemporalSequence', tests=TR_TESTS),
    Mutation('tr_module_pulls_monolith', TR, 'import uuid\n', 'import uuid\nimport core.constitutional_brain  # noqa: F401\n', tests=TR_TESTS),
    Mutation('tr_module_pulls_numpy', TR, 'import uuid\n', 'import uuid\nimport numpy  # noqa: F401\n', tests=TR_TESTS),
    Mutation('tr_monolith_stops_reexporting_RealTemporalReasoningEngine', 'core/constitutional_brain.py', 'from core.cognitivo.temporal_reasoning import (  # noqa: E402,F401  (strangler: extraído, reexportado aqui)\n    RealTemporalReasoningEngine,\n    TemporalEvent,\n    TemporalRelation,\n    TemporalSequence,\n)\n', 'from core.cognitivo.temporal_reasoning import (  # noqa: E402,F401  (strangler: extraído, reexportado aqui)\n    RealTemporalReasoningEngine as _RealTemporalReasoningEngine,\n    TemporalEvent,\n    TemporalRelation,\n    TemporalSequence,\n)\nRealTemporalReasoningEngine = type("RealTemporalReasoningEngine", (_RealTemporalReasoningEngine,), {})\n', tests=TR_TESTS),
    Mutation('tr_monolith_stops_reexporting_TemporalEvent', 'core/constitutional_brain.py', 'from core.cognitivo.temporal_reasoning import (  # noqa: E402,F401  (strangler: extraído, reexportado aqui)\n    RealTemporalReasoningEngine,\n    TemporalEvent,\n    TemporalRelation,\n    TemporalSequence,\n)\n', 'from core.cognitivo.temporal_reasoning import (  # noqa: E402,F401  (strangler: extraído, reexportado aqui)\n    RealTemporalReasoningEngine,\n    TemporalEvent as _TemporalEvent,\n    TemporalRelation,\n    TemporalSequence,\n)\nTemporalEvent = type("TemporalEvent", (_TemporalEvent,), {})\n', tests=TR_TESTS),
    Mutation('tr_monolith_stops_reexporting_TemporalRelation', 'core/constitutional_brain.py', 'from core.cognitivo.temporal_reasoning import (  # noqa: E402,F401  (strangler: extraído, reexportado aqui)\n    RealTemporalReasoningEngine,\n    TemporalEvent,\n    TemporalRelation,\n    TemporalSequence,\n)\n', 'from core.cognitivo.temporal_reasoning import (  # noqa: E402,F401  (strangler: extraído, reexportado aqui)\n    RealTemporalReasoningEngine,\n    TemporalEvent,\n    TemporalRelation as _TemporalRelation,\n    TemporalSequence,\n)\nTemporalRelation = type("TemporalRelation", (_TemporalRelation,), {})\n', tests=TR_TESTS),
    Mutation('tr_monolith_stops_reexporting_TemporalSequence', 'core/constitutional_brain.py', 'from core.cognitivo.temporal_reasoning import (  # noqa: E402,F401  (strangler: extraído, reexportado aqui)\n    RealTemporalReasoningEngine,\n    TemporalEvent,\n    TemporalRelation,\n    TemporalSequence,\n)\n', 'from core.cognitivo.temporal_reasoning import (  # noqa: E402,F401  (strangler: extraído, reexportado aqui)\n    RealTemporalReasoningEngine,\n    TemporalEvent,\n    TemporalRelation,\n    TemporalSequence as _TemporalSequence,\n)\nTemporalSequence = type("TemporalSequence", (_TemporalSequence,), {})\n', tests=TR_TESTS),
    Mutation('tr_package_stops_reexporting_engine', 'core/cognitivo/__init__.py', 'from core.cognitivo.temporal_reasoning import (\n    RealTemporalReasoningEngine,\n    TemporalEvent,\n    TemporalRelation,\n    TemporalSequence,\n)\n', 'from core.cognitivo.temporal_reasoning import (\n    RealTemporalReasoningEngine as _RealTemporalReasoningEngine,\n    TemporalEvent,\n    TemporalRelation,\n    TemporalSequence,\n)\nRealTemporalReasoningEngine = type("RealTemporalReasoningEngine", (_RealTemporalReasoningEngine,), {})\n', tests=TR_TESTS),
    Mutation('tr_package_drops_all_entry', 'core/cognitivo/__init__.py', '    "TemporalSequence",\n', '', tests=TR_TESTS),
]

_MUTATION_NAMES = frozenset(mutation.name for mutation in MUTATIONS)

MAX_JOBS = 32
DEFAULT_MAX_JOBS = 8
MAX_SHARDS = 16
USAGE = (
    "uso: python tools/cognitivo_mutation.py [--jobs N] [--shard K/N]  "
    "(--jobs: inteiro de 1 a 32, padrão: núcleos, no máximo 8; --shard: fatia K de N, 1 <= K <= N <= 16)"
)


def parse_args(argv: list[str]) -> tuple[int, tuple[int, int] | None]:
    """Lê `--jobs N` e `--shard K/N` (também `--opção=valor`); qualquer outra entrada sai com 2 sem executar nada."""

    def invalid(reason: str) -> SystemExit:
        print(f"entrada inválida: {reason}\n{USAGE}", file=sys.stderr)
        return SystemExit(2)

    jobs = None
    shard = None
    args = list(argv)
    while args:
        arg = args.pop(0)
        name, equals, inline = arg.partition("=")
        if name not in ("--jobs", "--shard"):
            raise invalid(f"argumento não reconhecido: {arg!r}")
        if (jobs if name == "--jobs" else shard) is not None:
            raise invalid(f"{name} repetido")
        if equals:
            value = inline
        elif not args:
            raise invalid(f"{name} sem valor")
        else:
            value = args.pop(0)
        if name == "--jobs":
            if re.fullmatch(r"[1-9][0-9]{0,1}", value) is None or not 1 <= int(value) <= MAX_JOBS:
                raise invalid(f"--jobs deve ser inteiro de 1 a {MAX_JOBS}, recebi {value!r}")
            jobs = int(value)
        else:
            found = re.fullmatch(r"([1-9][0-9]?)/([1-9][0-9]?)", value)
            if found is None or not int(found[1]) <= int(found[2]) <= MAX_SHARDS:
                raise invalid(f"--shard deve ser K/N com 1 <= K <= N <= {MAX_SHARDS}, recebi {value!r}")
            shard = (int(found[1]), int(found[2]))
    if jobs is None:
        jobs = max(1, min(os.cpu_count() or 1, DEFAULT_MAX_JOBS))
    return jobs, shard


def parse_jobs(argv: list[str]) -> int:
    """Número de trabalhadores de `argv` (mesmas regras de `parse_args`)."""
    return parse_args(argv)[0]


def shard_catalog(mutations: list[Mutation], index: int, count: int) -> list[Mutation]:
    """Fatia `index` (1..count) do catálogo: o mutante de posição i pertence à fatia (i mod count) + 1."""
    return [m for i, m in enumerate(mutations) if i % count == index - 1]


def preflight_catalog(mutations: list[Mutation], root: Path) -> tuple[str, ...]:
    """Valida o catálogo inteiro sem executar testes ou alterar arquivos."""
    errors = []
    if not isinstance(mutations, list):
        return ("o catálogo deve ser uma lista",)
    if not mutations:
        return ("o catálogo não pode ser vazio",)
    try:
        root_path = Path(root).resolve(strict=True)
    except (OSError, RuntimeError, TypeError, ValueError) as exc:
        return (f"raiz inválida: {exc}",)
    if not root_path.is_dir():
        return ("a raiz do catálogo não é um diretório",)

    def catalog_file(value, field: str, label: str) -> Path | None:
        if not isinstance(value, str) or not value:
            errors.append(f"{label}: {field} deve ser um caminho relativo não vazio")
            return None
        relative = Path(value)
        if relative.is_absolute() or ".." in relative.parts:
            errors.append(f"{label}: {field} deve permanecer dentro da raiz")
            return None
        try:
            resolved = (root_path / relative).resolve(strict=True)
            resolved.relative_to(root_path)
        except (OSError, RuntimeError, ValueError):
            errors.append(f"{label}: arquivo {field} ausente ou fora da raiz: {value!r}")
            return None
        if not resolved.is_file():
            errors.append(f"{label}: {field} não é um arquivo: {value!r}")
            return None
        return resolved

    seen_names = set()
    target_text = {}
    for index, mutation in enumerate(mutations):
        if not isinstance(mutation, Mutation):
            errors.append(f"entrada {index}: esperada uma instância de Mutation")
            continue
        name = mutation.name
        label = f"entrada {index} ({name!r})"
        if not isinstance(name, str) or not name.strip():
            errors.append(f"entrada {index}: name deve ser uma string não vazia")
        elif name in seen_names:
            errors.append(f"{label}: name duplicado")
        else:
            seen_names.add(name)

        target = catalog_file(mutation.target, "target", label)
        if not isinstance(mutation.needle, str) or not mutation.needle:
            errors.append(f"{label}: needle deve ser uma string não vazia")
        if not isinstance(mutation.replacement, str):
            errors.append(f"{label}: replacement deve ser uma string")
        elif target is not None and isinstance(mutation.needle, str) and mutation.needle:
            try:
                if target not in target_text:
                    target_text[target] = target.read_text(encoding="utf-8")
                matches = target_text[target].count(mutation.needle)
            except (OSError, UnicodeError) as exc:
                errors.append(f"{label}: não foi possível ler target: {exc}")
            else:
                if matches != 1:
                    errors.append(f"{label}: needle deve ocorrer exatamente uma vez (encontrado: {matches})")

        if not isinstance(mutation.tests, tuple) or not mutation.tests:
            errors.append(f"{label}: tests deve ser uma tupla não vazia")
            continue
        for test in mutation.tests:
            catalog_file(test, "tests", label)
    return tuple(errors)


_UNITTEST_RAN = re.compile(r"(?m)^Ran (\d+) tests? in \d+(?:\.\d+)?s\s*$")
_UNITTEST_RAN_LINE = re.compile(r"(?m)^Ran\b.*$")
_UNITTEST_FAILED = re.compile(r"(?m)^FAILED \(([^()\r\n]+)\)\s*$")
_UNITTEST_OK = re.compile(r"(?m)^OK(?: \(([^()\r\n]*)\))?\s*$")
_UNITTEST_OK_LINE = re.compile(r"(?m)^OK(?:\b.*)?$")
_UNITTEST_FAILED_LINE = re.compile(r"(?m)^FAILED.*$")
_UNITTEST_EVENT = re.compile(r"(?m)^(FAIL|ERROR|UNEXPECTED SUCCESS):[^\r\n]*$")
_MCTS_GOAL_TYPE_ERROR_HEADER = (
    "ERROR: test_non_string_goal_rejected "
    "(test_mcts_planner_input_contract.MCTSPlannerPlanContractTests.test_non_string_goal_rejected)"
)
_MCTS_GOAL_TYPE_FRAME = re.compile(
    r'(?m)^\s+File "[^"\r\n]*/core/cognitivo/mcts_planner\.py", '
    r"line [0-9]+, in _get_initial_state\s*$"
)
_MCTS_GOAL_TYPE_EXCEPTION = "AttributeError: 'int' object has no attribute 'lower'"
_MCTS_GOAL_NONE_FRAME = re.compile(
    r'(?m)^\s+File "[^"\r\n]*/core/cognitivo/mcts_planner\.py", '
    r"line [0-9]+, in plan\s*$"
)
_MCTS_ZERO_EXPLORATION_FRAME = re.compile(
    r'(?m)^\s+File "[^"\r\n]*/core/cognitivo/mcts_planner\.py", '
    r"line [0-9]+, in __init__\s*$"
)
_MCTS_ITERATIONS_ZERO_PLAN_FRAME = re.compile(
    r'(?m)^\s+File "[^"\r\n]*/core/cognitivo/mcts_planner\.py", '
    r"line [0-9]+, in plan\s*$"
)
_MCTS_ITERATIONS_ZERO_EXTRACTION_FRAME = re.compile(
    r'(?m)^\s+File "[^"\r\n]*/test_mcts_planner_extraction_contract\.py", '
    r"line [0-9]+, in _plan\s*$"
)
_MCTS_ACTIONS_TEST_ERROR_FRAME = re.compile(
    r'(?m)^\s+File "[^"\r\n]*/test_mcts_available_actions_contract\.py", '
    r"line [0-9]+, in test_non_string_items_are_ignored_and_valid_string_is_preserved\s*$"
)
_MCTS_ACTIONS_TEST_FAIL_FRAME = re.compile(
    r'(?m)^\s+File "[^"\r\n]*/test_mcts_available_actions_contract\.py", '
    r"line [0-9]+, in test_non_string_only_items_do_not_become_actions\s*$"
)
_MCTS_ACTIONS_PLAN_FRAME = re.compile(
    r'(?m)^\s+File "[^"\r\n]*/core/cognitivo/mcts_planner\.py", '
    r"line [0-9]+, in plan\s*$"
)
_MCTS_ACTIONS_RUN_PLAN_FRAME = re.compile(
    r'(?m)^\s+File "[^"\r\n]*/core/cognitivo/mcts_planner\.py", '
    r"line [0-9]+, in _run_plan\s*$"
)
_MCTS_ACTIONS_EXPAND_FRAME = re.compile(
    r'(?m)^\s+File "[^"\r\n]*/core/cognitivo/mcts_planner\.py", '
    r"line [0-9]+, in _expand\s*$"
)
_MCTS_ACTIONS_APPLY_FRAME = re.compile(
    r'(?m)^\s+File "[^"\r\n]*/core/cognitivo/mcts_planner\.py", '
    r"line [0-9]+, in _apply_action\s*$"
)
_SC_DECLARE_EFFECTS_FRAME = re.compile(
    r'(?m)^\s+File "[^"\r\n]*/core/cognitivo/causal_world_model\.py", '
    r"line [0-9]+, in declare_intervention\s*$"
)
_P1C_VETO_TABLE_FRAME = re.compile(
    r'(?m)^\s+File "[^"\r\n]*/core/cognitivo/mcts_planner\.py", '
    r"line [0-9]+, in _veto_table\s*$"
)
_SCM_CF_CANONICAL_OBSERVATION_FRAME = re.compile(
    r'(?m)^\s+File "[^"\r\n]*/core/cognitivo/scm_counterfactual\.py", '
    r"line [0-9]+, in _canonical_observation\s*$"
)
_CF_EXPLICIT_KWARGS_FRAME = re.compile(
    r'(?m)^\s+File "[^"\r\n]*/core/cognitivo/counterfactual\.py", '
    r"line [0-9]+, in explore_what_if\s*$"
)
_CF_EXPLICIT_KWARGS_EXCEPTION = (
    "TypeError: explore_what_if requires question= or both situation= and intervention="
)
_CF_WHAT_IF_SKIPS_COMPARE_TEST_FRAME = re.compile(
    r'(?m)^\s+File "[^"\r\n]*/test_counterfactual_extraction_contract\.py", '
    r"line [0-9]+, in test_golden_sha_matches_main_measurement\s*$"
)
_CF_WHAT_IF_GOLDEN_SHA_FRAME = re.compile(
    r'(?m)^\s+File "[^"\r\n]*/test_counterfactual_extraction_contract\.py", '
    r"line [0-9]+, in golden_sha\s*$"
)
_CF_WHAT_IF_GOLDEN_PAYLOAD_FRAME = re.compile(
    r'(?m)^\s+File "[^"\r\n]*/test_counterfactual_extraction_contract\.py", '
    r"line [0-9]+, in golden_payload\s*$"
)
_CF_WHAT_IF_SKIPS_COMPARE_FRAME = re.compile(
    r'(?m)^\s+File "[^"\r\n]*/core/cognitivo/counterfactual\.py", '
    r"line [0-9]+, in explore_what_if\s*$"
)
_DECISION_CYCLE_FRAME = re.compile(
    r'(?m)^\s+File "[^"\r\n]*/core/cognitivo/decision_cycle\.py", '
    r"line [0-9]+, in _decide\s*$"
)
_ACTION_EFFECTS_LOOKUP_FRAME = re.compile(
    r'(?m)^\s+File "[^"\r\n]*/core/cognitivo/action_effects\.py", '
    r"line [0-9]+, in veto_lookup\s*$"
)
_ACTION_EFFECTS_VETO_KEY_FRAME = re.compile(
    r'(?m)^\s+File "[^"\r\n]*/core/cognitivo/action_effects\.py", '
    r"line [0-9]+, in veto_key\s*$"
)
_VETO_HASH_FRAME = re.compile(
    r'(?m)^\s+File "[^"\r\n]*/test_red_pr157_pearl\.py", '
    r"line [0-9]+, in __hash__\s*$"
)


def _signature_event(
    kind: str,
    header: str | re.Pattern[str],
    *markers: str | re.Pattern,
    terminal: str | re.Pattern[str] | None = None,
):
    return kind, header, markers, terminal


def _test_event_header(kind: str, test_module: str, test_classes: tuple[str, ...]) -> re.Pattern:
    classes = "|".join(re.escape(test_class) for test_class in test_classes)
    return re.compile(
        rf"{kind}: [^\r\n]+ \({re.escape(test_module)}\.(?:{classes})\."
        rf"[A-Za-z_][A-Za-z0-9_]*\)(?: \([^\r\n]*\))?"
    )


def _module_import_cycle_signature(
    kind: str,
    test_module: str,
    test_classes: tuple[str, ...],
    module_name: str,
    imported_name: str,
    reexport: str,
    *,
    wrapper: str | None = None,
):
    markers = []
    if wrapper is not None:
        markers.append(wrapper)
    expected_exception = (
        f"ImportError: cannot import name '{imported_name}' from partially initialized module "
        f"'{module_name}' (most likely due to a circular import)"
    )
    markers.extend((reexport, expected_exception))
    module_source = re.escape(module_name.replace(".", "/") + ".py")
    terminal = re.compile(
        rf"{re.escape(expected_exception)}(?: \([^\r\n()]*{module_source}\))?"
    )
    return _signature_event(
        kind,
        _test_event_header(kind, test_module, test_classes),
        *markers,
        terminal=terminal,
    )


_MUTATION_FAILURE_SIGNATURES = {
    "sc_declare_accepts_non_dict": (
        SC_TESTS,
        (
            _signature_event(
                "ERROR",
                "ERROR: test_invalid_arguments "
                "(test_scm_schema_contract.SC3DeclaredChannelTests.test_invalid_arguments)",
                "Traceback (most recent call last):",
                'cr.declare_intervention("A", [])',
                _SC_DECLARE_EFFECTS_FRAME,
                "for key, value in effects.items():",
                terminal="AttributeError: 'list' object has no attribute 'items'",
            ),
        ),
    ),
    "p1c_cmp_nonmapping_accepted": (
        P1C_TESTS,
        (
            _signature_event(
                "ERROR",
                "ERROR: test_custom_and_disabled_vetoes_and_no_mutation "
                "(test_mcts_p1c_contract.B1AllowedFuturesTests."
                "test_custom_and_disabled_vetoes_and_no_mutation)",
                "Traceback (most recent call last):",
                '_compare(sequences, vetoes=["IGNORE_ALERT"])',
                _P1C_VETO_TABLE_FRAME,
                "for name, reason in vetoes.items():",
                terminal="AttributeError: 'list' object has no attribute 'items'",
            ),
        ),
    ),
    "scm_cf_observation_type_unchecked": (
        SCM_CF_TESTS,
        (
            _signature_event(
                "ERROR",
                "ERROR: test_n5_wrong_types "
                "(test_scm_counterfactual_contract.NegativeInputTests.test_n5_wrong_types)",
                "Traceback (most recent call last):",
                'scm().counterfactual_outcome(["system_status"], [], [])',
                _SCM_CF_CANONICAL_OBSERVATION_FRAME,
                "for key, value in observed.items():",
                terminal="AttributeError: 'list' object has no attribute 'items'",
            ),
        ),
    ),
    "mcts_guard_goal_type": (
        MCTS_INPUT,
        (
            _signature_event(
                "ERROR",
                _MCTS_GOAL_TYPE_ERROR_HEADER,
                "Traceback (most recent call last):",
                'self._rejects(TypeError, "goal", goal=42)',
                _MCTS_GOAL_TYPE_FRAME,
                terminal=_MCTS_GOAL_TYPE_EXCEPTION,
            ),
        ),
    ),
    "mcts_guard_goal_none": (
        MCTS_INPUT,
        (
            _signature_event(
                "ERROR",
                "ERROR: test_missing_goal_rejected_with_value_error "
                "(test_mcts_planner_input_contract.MCTSPlannerPlanContractTests."
                "test_missing_goal_rejected_with_value_error)",
                "Traceback (most recent call last):",
                'self._rejects(ValueError, "goal", goal=None)',
                _MCTS_GOAL_NONE_FRAME,
                'raise TypeError("goal must be a string")',
                terminal="TypeError: goal must be a string",
            ),
            _signature_event(
                "ERROR",
                "ERROR: test_missing_goal_is_rejected "
                "(test_mcts_planner_extraction_contract.MCTSPlannerExtractionContractTests."
                "test_missing_goal_is_rejected)",
                "Traceback (most recent call last):",
                "_plan(goal=None)",
                _MCTS_GOAL_NONE_FRAME,
                'raise TypeError("goal must be a string")',
                terminal="TypeError: goal must be a string",
            ),
        ),
    ),
    "mcts_guard_exploration_zero_allowed": (
        MCTS_INPUT,
        (
            _signature_event(
                "ERROR",
                "ERROR: test_valid_constructor_values_accepted "
                "(test_mcts_planner_input_contract.MCTSPlannerConstructorContractTests."
                "test_valid_constructor_values_accepted)",
                "Traceback (most recent call last):",
                "planner = RealMCTSPlanner(exploration_constant=0, max_depth=1)",
                _MCTS_ZERO_EXPLORATION_FRAME,
                'raise ValueError("exploration_constant must be non-negative")',
                terminal="ValueError: exploration_constant must be non-negative",
            ),
        ),
    ),
    "mcts_guard_iterations_zero_allowed": (
        MCTS_INPUT,
        (
            _signature_event(
                "ERROR",
                "ERROR: test_zero_iterations_and_empty_goal_still_accepted "
                "(test_mcts_planner_input_contract.MCTSPlannerPlanContractTests."
                "test_zero_iterations_and_empty_goal_still_accepted)",
                "Traceback (most recent call last):",
                'self.planner.plan("secure", max_iterations=0)',
                _MCTS_ITERATIONS_ZERO_PLAN_FRAME,
                'raise ValueError("max_iterations must be non-negative")',
                terminal="ValueError: max_iterations must be non-negative",
            ),
            _signature_event(
                "ERROR",
                "ERROR: test_zero_iterations_and_empty_goal_still_accepted "
                "(test_mcts_planner_extraction_contract.MCTSPlannerExtractionContractTests."
                "test_zero_iterations_and_empty_goal_still_accepted)",
                "Traceback (most recent call last):",
                '_plan(iterations=0)["iterations_run"]',
                _MCTS_ITERATIONS_ZERO_EXTRACTION_FRAME,
                _MCTS_ITERATIONS_ZERO_PLAN_FRAME,
                'raise ValueError("max_iterations must be non-negative")',
                terminal="ValueError: max_iterations must be non-negative",
            ),
        ),
    ),
    "mcts_filters_non_string_actions": (
        MCTS_INPUT,
        (
            _signature_event(
                "ERROR",
                "ERROR: test_non_string_items_are_ignored_and_valid_string_is_preserved "
                "(test_mcts_available_actions_contract.MCTSAvailableActionsContractTests."
                "test_non_string_items_are_ignored_and_valid_string_is_preserved)",
                "Traceback (most recent call last):",
                _MCTS_ACTIONS_TEST_ERROR_FRAME,
                "result = planner.plan(",
                _MCTS_ACTIONS_PLAN_FRAME,
                "return self._run_plan(",
                _MCTS_ACTIONS_RUN_PLAN_FRAME,
                "selected = self._expand(selected)",
                _MCTS_ACTIONS_EXPAND_FRAME,
                "new_state = self._apply_action(node.state, action)",
                _MCTS_ACTIONS_APPLY_FRAME,
                "effects = self._action_effects.get(action)",
                terminal="TypeError: unhashable type: 'dict'",
            ),
            _signature_event(
                "FAIL",
                "FAIL: test_non_string_only_items_do_not_become_actions "
                "(test_mcts_available_actions_contract.MCTSAvailableActionsContractTests."
                "test_non_string_only_items_do_not_become_actions)",
                "Traceback (most recent call last):",
                _MCTS_ACTIONS_TEST_FAIL_FRAME,
                "self.assertEqual(result.best_action_sequence, [])",
                "AssertionError: Lists differ: [None] != []",
                "First extra element 0:",
                "- [None]",
                terminal="+ []",
            ),
        ),
    ),
    "vk_dc_query_none_canonical_vetoed": (
        VK_TESTS,
        (
            _signature_event(
                "ERROR",
                "ERROR: test_proposal_that_does_not_canonicalize_is_not_vetoed_by_it "
                "(test_veto_key_precedence_contract.DecisionCycleVetoTests."
                "test_proposal_that_does_not_canonicalize_is_not_vetoed_by_it)",
                _DECISION_CYCLE_FRAME,
                "blocked[key] = rejects[canonical]",
                terminal="KeyError: None",
            ),
        ),
    ),
    "vk_lookup_non_str_hashed": (
        VK2_TESTS,
        (
            _signature_event(
                "ERROR",
                "ERROR: test_veto_lookup_nao_chama_hash_de_nao_str "
                "(test_red_pr157_pearl.S3EntradaNaoStrNaoChamaMetodoDoChamador."
                "test_veto_lookup_nao_chama_hash_de_nao_str)",
                _ACTION_EFFECTS_LOOKUP_FRAME,
                "if action in vetoes:",
                _VETO_HASH_FRAME,
                'raise RuntimeError("__hash__ chamado em candidato não-str")',
                terminal='RuntimeError: __hash__ chamado em candidato não-str',
            ),
        ),
    ),
    "vk_non_str_accepted": (
        VK_TESTS,
        (
            _signature_event(
                "ERROR",
                "ERROR: test_veto_key_contrato "
                "(test_red_pr156_veto_names.C3C6Chave.test_veto_key_contrato)",
                _ACTION_EFFECTS_VETO_KEY_FRAME,
                'str.__str__(name)',
                terminal=(
                    "TypeError: descriptor '__str__' requires a 'str' object but received a 'NoneType'"
                ),
            ),
            _signature_event(
                "ERROR",
                "ERROR: test_key_that_does_not_canonicalize_stays_exact_only "
                "(test_veto_key_precedence_contract.VetoLookupTests."
                "test_key_that_does_not_canonicalize_stays_exact_only)",
                _ACTION_EFFECTS_VETO_KEY_FRAME,
                'str.__str__(name)',
                terminal=(
                    "TypeError: descriptor '__str__' requires a 'str' object but received a 'NoneType'"
                ),
            ),
        ),
    ),
    "episodic_search_rejects_non_string_query": (
        LIKE_LITERAL,
        (
            _signature_event(
                "FAIL",
                "FAIL: test_el1_invalid_query_with_zero_limit_raises_before_sql "
                "(test_episodic_like_literal_contract.EpisodicZeroLimitValidationContractTests."
                "test_el1_invalid_query_with_zero_limit_raises_before_sql) (query=1.5)",
                'self.assertRaisesRegex(TypeError, "query must be a string")',
                terminal="AssertionError: TypeError not raised",
            ),
        ),
    ),
    "episodic_search_rejects_boolean_and_non_integer_limit": (
        LIMITS,
        (
            _signature_event(
                "FAIL",
                "FAIL: test_boolean_and_non_integer_limits_are_rejected_before_sql "
                "(test_episodic_memory_search_limits_contract.EpisodicMemorySearchLimitContractTests."
                "test_boolean_and_non_integer_limits_are_rejected_before_sql)",
                "self.assertEqual(statements, [])",
                "AssertionError: Lists differ:",
                "!= []",
            ),
            _signature_event(
                "FAIL",
                "FAIL: test_invalid_limits_are_rejected_and_zero_returns_empty "
                "(test_episodic_memory_extraction_contract.EpisodicMemoryExtractionContractTests."
                "test_invalid_limits_are_rejected_and_zero_returns_empty) (limit=True)",
                "self.assertRaises(TypeError)",
                terminal="AssertionError: TypeError not raised",
            ),
        ),
    ),
    "predictive_level_type_unchecked": (
        PC_LEVEL,
        (
            _signature_event(
                "FAIL",
                "FAIL: test_non_integer_levels_are_not_stored "
                "(test_predictive_level_weight_contract.PredictiveLevelContractTests."
                "test_non_integer_levels_are_not_stored) (level=1)",
                'self.assertRaisesRegex(TypeError, "prediction level must be an int")',
                terminal="AssertionError: TypeError not raised",
            ),
            _signature_event(
                "FAIL",
                "FAIL: test_non_integer_levels_are_not_stored "
                "(test_predictive_level_weight_contract.PredictiveLevelContractTests."
                "test_non_integer_levels_are_not_stored) (level='1')",
                '"prediction level must be an int" does not match',
                "'<' not supported between instances of 'str' and 'int'",
            ),
            _signature_event(
                "FAIL",
                "FAIL: test_non_integer_levels_are_not_stored "
                "(test_predictive_level_weight_contract.PredictiveLevelContractTests."
                "test_non_integer_levels_are_not_stored) (level=b'1')",
                '"prediction level must be an int" does not match',
                "'<' not supported between instances of 'bytes' and 'int'",
            ),
        ),
    ),
    "sr_claim_items_dropped": (
        SR_TESTS,
        (
            _signature_event(
                "FAIL",
                "FAIL: test_forged_claim_stays_out_of_verified_state_and_is_structured "
                "(test_scm_review_addendum_contract.SC13VerifiedStateIsSeparate."
                "test_forged_claim_stays_out_of_verified_state_and_is_structured) (k=18)",
                "self.assertEqual(result.claim_items,",
                "AssertionError: Lists differ: [] != [",
                "'source': 'free_text'",
            ),
            _signature_event(
                "FAIL",
                "FAIL: test_forged_claim_stays_out_of_verified_state_and_is_structured "
                "(test_scm_review_addendum_contract.SC13VerifiedStateIsSeparate."
                "test_forged_claim_stays_out_of_verified_state_and_is_structured) (k=19)",
                "self.assertEqual(result.claim_items,",
                "AssertionError: Lists differ: [] != [",
                "'source': 'free_text'",
            ),
        ),
    ),
    "cf_plausibility_empty_uses_length": (
        ("test_counterfactual_plausibility_contract.py",),
        (
            _signature_event(
                "FAIL",
                "FAIL: test_empty_intervention_is_floor_even_with_support "
                "(test_counterfactual_plausibility_contract.CounterfactualPlausibilityContractTests."
                "test_empty_intervention_is_floor_even_with_support) (intervention='', graph=True)",
                "_close(self, score, 0.1)",
                terminal="AssertionError: False is not true : 0.6499999999999999",
            ),
            _signature_event(
                "FAIL",
                "FAIL: test_empty_intervention_is_floor_even_with_support "
                "(test_counterfactual_plausibility_contract.CounterfactualPlausibilityContractTests."
                "test_empty_intervention_is_floor_even_with_support) (intervention='   ', graph=False)",
                "_close(self, score, 0.1)",
                terminal="AssertionError: False is not true : 0.44999999999999996",
            ),
            _signature_event(
                "FAIL",
                "FAIL: test_empty_intervention_is_floor_even_with_support "
                "(test_counterfactual_plausibility_contract.CounterfactualPlausibilityContractTests."
                "test_empty_intervention_is_floor_even_with_support) (intervention='   ', graph=True)",
                "_close(self, score, 0.1)",
                terminal="AssertionError: False is not true : 0.6499999999999999",
            ),
        ),
    ),
    "predictive_module_pulls_monolith": (
        ("test_predictive_coding_extraction_contract.py",),
        (
            _module_import_cycle_signature(
                "ERROR",
                "test_predictive_coding_extraction_contract",
                ("PredictiveCodingExtractionContractTests",),
                "core.cognitivo.predictive_coding",
                "Prediction",
                "from core.cognitivo.predictive_coding import Prediction, PredictionError, "
                "RealPredictiveCodingSystem",
            ),
        ),
    ),
    "cm_module_pulls_monolith": (
        ("test_contextual_memory_contract.py",),
        (
            _module_import_cycle_signature(
                "ERROR",
                "test_contextual_memory_contract",
                (
                    "ContextualMemoryExtractionContractTests",
                    "ContextualMemoryFixContractTests",
                    "ContextualMemoryHarnessNegativeContractTests",
                ),
                "core.cognitivo.contextual_memory",
                "ContextEncoder",
                "from core.cognitivo.contextual_memory import (",
                wrapper=(
                    "RuntimeError: subprocesso falhou "
                    "(core.cognitivo.contextual_memory, seed 101)"
                ),
            ),
            _module_import_cycle_signature(
                "FAIL",
                "test_contextual_memory_contract",
                ("ContextualMemoryFixContractTests",),
                "core.cognitivo.contextual_memory",
                "ContextEncoder",
                "from core.cognitivo.contextual_memory import (",
            ),
            _signature_event(
                "FAIL",
                "FAIL: test_module_imports_without_numpy_vita_or_monolith "
                "(test_contextual_memory_contract.ContextualMemoryExtractionContractTests."
                "test_module_imports_without_numpy_vita_or_monolith)",
                "self.assertEqual(proc.returncode, 0, proc.stderr)",
                'File "<string>", line 7, in find_spec',
                "ImportError: blocked dependency: core.constitutional_brain",
                terminal="ImportError: blocked dependency: core.constitutional_brain",
            ),
        ),
    ),
    "tr_module_pulls_monolith": (
        ("test_temporal_reasoning_contract.py",),
        (
            _module_import_cycle_signature(
                "ERROR",
                "test_temporal_reasoning_contract",
                (
                    "TemporalReasoningExtractionContractTests",
                    "TemporalReasoningHarnessNegativeContractTests",
                ),
                "core.cognitivo.temporal_reasoning",
                "RealTemporalReasoningEngine",
                "from core.cognitivo.temporal_reasoning import (",
                wrapper=(
                    "RuntimeError: subprocesso falhou "
                    "(core.cognitivo.temporal_reasoning, seed 101)"
                ),
            ),
            _signature_event(
                "FAIL",
                "FAIL: test_module_imports_without_numpy_vita_or_monolith "
                "(test_temporal_reasoning_contract.TemporalReasoningExtractionContractTests."
                "test_module_imports_without_numpy_vita_or_monolith)",
                "self.assertEqual(proc.returncode, 0, proc.stderr)",
                'File "<string>", line 7, in find_spec',
                "ImportError: blocked dependency: core.constitutional_brain",
                terminal="ImportError: blocked dependency: core.constitutional_brain",
            ),
        ),
    ),
    "episodic_module_pulls_monolith": (
        ("test_episodic_memory_extraction_contract.py",),
        (
            _module_import_cycle_signature(
                "ERROR",
                "test_episodic_memory_extraction_contract",
                ("EpisodicMemoryExtractionContractTests",),
                "core.cognitivo.episodic_memory",
                "Episode",
                "from core.cognitivo.episodic_memory import Episode, RealEpisodicMemory",
            ),
        ),
    ),
    "mcts_module_pulls_monolith": (
        ("test_mcts_planner_extraction_contract.py",),
        (
            _module_import_cycle_signature(
                "ERROR",
                "test_mcts_planner_extraction_contract",
                ("MCTSPlannerExtractionContractTests",),
                "core.cognitivo.mcts_planner",
                "DEFAULT_VETOES",
                "from core.cognitivo.mcts_planner import (",
            ),
        ),
    ),
    "cf_explicit_kwargs_ignored": (
        CF_TESTS,
        (
            _signature_event(
                "ERROR",
                "ERROR: test_explicit_api_preserves_situation "
                "(test_counterfactual_gap3_contract.CounterfactualGap3ContractTests."
                "test_explicit_api_preserves_situation) (sit='during the outage', inter='we had patched')",
                "Traceback (most recent call last):",
                "out = eng.explore_what_if(situation=sit, intervention=inter)",
                _CF_EXPLICIT_KWARGS_FRAME,
                terminal=_CF_EXPLICIT_KWARGS_EXCEPTION,
            ),
            _signature_event(
                "ERROR",
                "ERROR: test_explicit_api_preserves_situation "
                "(test_counterfactual_gap3_contract.CounterfactualGap3ContractTests."
                "test_explicit_api_preserves_situation) (sit='on host db-1', inter='isolate the host')",
                "Traceback (most recent call last):",
                "out = eng.explore_what_if(situation=sit, intervention=inter)",
                _CF_EXPLICIT_KWARGS_FRAME,
                terminal=_CF_EXPLICIT_KWARGS_EXCEPTION,
            ),
            _signature_event(
                "ERROR",
                "ERROR: test_explicit_api_preserves_situation "
                "(test_counterfactual_gap3_contract.CounterfactualGap3ContractTests."
                "test_explicit_api_preserves_situation) (sit='system vulnerable', inter='apply patch')",
                "Traceback (most recent call last):",
                "out = eng.explore_what_if(situation=sit, intervention=inter)",
                _CF_EXPLICIT_KWARGS_FRAME,
                terminal=_CF_EXPLICIT_KWARGS_EXCEPTION,
            ),
            _signature_event(
                "ERROR",
                "ERROR: test_explicit_api_preserves_situation "
                "(test_counterfactual_gap3_contract.CounterfactualGap3ContractTests."
                "test_explicit_api_preserves_situation) (sit='alarm firing', inter='rollback')",
                "Traceback (most recent call last):",
                "out = eng.explore_what_if(situation=sit, intervention=inter)",
                _CF_EXPLICIT_KWARGS_FRAME,
                terminal=_CF_EXPLICIT_KWARGS_EXCEPTION,
            ),
            _signature_event(
                "ERROR",
                "ERROR: test_dict_sequence_and_explicit_what_if "
                "(test_counterfactual_planner_contract.CounterfactualPlannerContractTests."
                "test_dict_sequence_and_explicit_what_if)",
                "Traceback (most recent call last):",
                'out = eng.explore_what_if(situation="during the outage", intervention="we had patched")',
                _CF_EXPLICIT_KWARGS_FRAME,
                terminal=_CF_EXPLICIT_KWARGS_EXCEPTION,
            ),
            _signature_event(
                "ERROR",
                "ERROR: test_real_mcts_planner_is_called_on_the_documented_path "
                "(test_counterfactual_planner_contract.CounterfactualPlannerContractTests."
                "test_real_mcts_planner_is_called_on_the_documented_path)",
                "Traceback (most recent call last):",
                'sc = eng.explore_what_if(situation="system vulnerable", intervention="APPLY_PATCH")',
                _CF_EXPLICIT_KWARGS_FRAME,
                terminal=_CF_EXPLICIT_KWARGS_EXCEPTION,
            ),
            _signature_event(
                "ERROR",
                "ERROR: test_explore_what_if_preserves_intervention "
                "(test_counterfactual_dox_contract.CounterfactualDoContractTests."
                "test_explore_what_if_preserves_intervention)",
                "Traceback (most recent call last):",
                'out = eng.explore_what_if(situation="system vulnerable", intervention="APPLY_PATCH")',
                _CF_EXPLICIT_KWARGS_FRAME,
                terminal=_CF_EXPLICIT_KWARGS_EXCEPTION,
            ),
        ),
    ),
    "cf_what_if_skips_compare": (
        ("test_counterfactual_extraction_contract.py",),
        (
            _signature_event(
                "ERROR",
                "ERROR: test_golden_sha_matches_main_measurement "
                "(test_counterfactual_extraction_contract.CounterfactualExtractionContractTests."
                "test_golden_sha_matches_main_measurement)",
                "Traceback (most recent call last):",
                _CF_WHAT_IF_SKIPS_COMPARE_TEST_FRAME,
                "self.assertEqual(golden_sha(_module()), GOLDEN_SHA256)",
                _CF_WHAT_IF_GOLDEN_SHA_FRAME,
                "json.dumps(golden_payload(mod), sort_keys=True, default=str).encode()",
                _CF_WHAT_IF_GOLDEN_PAYLOAD_FRAME,
                'what = eng.explore_what_if("What if we isolate the host?")',
                _CF_WHAT_IF_SKIPS_COMPARE_FRAME,
                '"insights": comparison.insights_learned,',
                terminal=(
                    "AttributeError: 'CounterfactualScenario' object has no attribute "
                    "'insights_learned'"
                ),
            ),
        ),
    ),
}

_MUTATION_EXACT_COUNTS = {
    "sc_declare_accepts_non_dict": {"failures": 0, "errors": 1},
    "p1c_cmp_nonmapping_accepted": {"failures": 0, "errors": 1},
    "scm_cf_observation_type_unchecked": {"failures": 0, "errors": 1},
    "mcts_guard_goal_type": {"failures": 0, "errors": 1},
    "mcts_guard_goal_none": {"failures": 0, "errors": 2},
    "mcts_guard_exploration_zero_allowed": {"failures": 0, "errors": 1},
    "mcts_guard_iterations_zero_allowed": {"failures": 0, "errors": 2},
    "mcts_filters_non_string_actions": {"failures": 1, "errors": 1},
    "cf_explicit_kwargs_ignored": {"failures": 0, "errors": 7},
    "cf_what_if_skips_compare": {"failures": 0, "errors": 1},
}

_MUTATION_ALL_EVENTS_MUST_MATCH = frozenset(
    {
        "sc_declare_accepts_non_dict",
        "p1c_cmp_nonmapping_accepted",
        "scm_cf_observation_type_unchecked",
        "mcts_guard_goal_none",
        "mcts_guard_exploration_zero_allowed",
        "mcts_guard_iterations_zero_allowed",
        "mcts_filters_non_string_actions",
        "predictive_module_pulls_monolith",
        "cm_module_pulls_monolith",
        "tr_module_pulls_monolith",
        "episodic_module_pulls_monolith",
        "mcts_module_pulls_monolith",
        "cf_explicit_kwargs_ignored",
        "cf_what_if_skips_compare",
    }
)

_HARNESS_FAILURE_SIGNATURES = {
    "cm_stats_dimensions_dropped": (
        ("test_contextual_memory_contract.py",),
        _signature_event(
            "ERROR",
            "ERROR: test_wrong_golden_fails_cm6_and_exits_1 "
            "(test_contextual_memory_contract.ContextualMemoryHarnessNegativeContractTests."
            "test_wrong_golden_fails_cm6_and_exits_1)",
            re.compile(
                r'(?m)^\s+File "[^"\r\n]*/tools/cognitivo_eval\.py", '
                r"line [0-9]+, in contextual_memory_source_text\s*$"
            ),
            "src.index(_CM_END, idx)",
            terminal="ValueError: substring not found",
        ),
    ),
    "sn_stats_avg_floor_two": (
        ("test_semantic_networks_contract.py",),
        _signature_event(
            "ERROR",
            "ERROR: test_wrong_golden_fails_sn6_and_exits_1 "
            "(test_semantic_networks_contract.SemanticNetworksHarnessNegativeContractTests."
            "test_wrong_golden_fails_sn6_and_exits_1)",
            re.compile(
                r'(?m)^\s+File "[^"\r\n]*/tools/cognitivo_eval\.py", '
                r"line [0-9]+, in semantic_networks_source_text\s*$"
            ),
            "src.index(_SN_END, idx)",
            terminal="ValueError: substring not found",
        ),
    ),
    "sn_stats_avg_only_active": (
        ("test_semantic_networks_contract.py",),
        _signature_event(
            "ERROR",
            "ERROR: test_wrong_golden_fails_sn6_and_exits_1 "
            "(test_semantic_networks_contract.SemanticNetworksHarnessNegativeContractTests."
            "test_wrong_golden_fails_sn6_and_exits_1)",
            re.compile(
                r'(?m)^\s+File "[^"\r\n]*/tools/cognitivo_eval\.py", '
                r"line [0-9]+, in semantic_networks_source_text\s*$"
            ),
            "src.index(_SN_END, idx)",
            terminal="ValueError: substring not found",
        ),
    ),
    "tr_stats_relations_zero": (
        ("test_temporal_reasoning_contract.py",),
        _signature_event(
            "ERROR",
            "ERROR: test_wrong_golden_fails_tr6_and_exits_1 "
            "(test_temporal_reasoning_contract.TemporalReasoningHarnessNegativeContractTests."
            "test_wrong_golden_fails_tr6_and_exits_1)",
            re.compile(
                r'(?m)^\s+File "[^"\r\n]*/tools/cognitivo_eval\.py", '
                r"line [0-9]+, in temporal_reasoning_source_text\s*$"
            ),
            "src.index(_TR_END, idx)",
            terminal="ValueError: substring not found",
        ),
    ),
}


def _eof_fingerprint_assertion_signature(
    test_module: str,
    test_class: str,
    test_method: str,
    *,
    case_id: str | None = None,
):
    header = f"FAIL: {test_method} ({test_module}.{test_class}.{test_method})"
    if case_id is not None:
        header += f" (cid='{case_id}')"
    return _signature_event(
        "FAIL",
        header,
        "Traceback (most recent call last):",
        re.compile(r"(?m)^AssertionError: .+$"),
    )


_EOF_FINGERPRINT_ASSERTION_TEST = (
    "test_pre_registered_checks_match_the_frozen_fingerprint"
)
_EOF_ASSERTION_EXCEPTION_LINE = re.compile(
    r"(?m)^([A-Za-z_][A-Za-z0-9_.]*):"
)
_EOF_ASSERTION_DIFF_SET_ITEMS = re.compile(
    r"Items in the (?:first set but not the second|second set but not the first):"
)
_EOF_ASSERTION_SET_DIFF_EXPECTED_ITEMS = {
    ("sn_stats_avg_floor_two", "test_cli_reports_no_failure_and_exits_0"): frozenset(
        {"SN5", "SN6"}
    ),
    ("sn_stats_avg_only_active", "test_cli_reports_no_failure_and_exits_0"): frozenset(
        {"SN1", "SN5", "SN6"}
    ),
}
_EOF_ASSERTION_LIST_DIFF_EXPECTED_VALUES = {
    (
        "cm_stats_dimensions_dropped",
        "test_cli_passes_and_exits_0",
    ): (["CM1", "CM5", "CM6", "CM9"], []),
    (
        "cm_stats_dimensions_dropped",
        "test_cm9_guard_and_frozen_digests_fail_closed",
    ): (
        [4, 11, 12, 20, 25, 26, 36, 39, 52, 58, 61, 64, 66, 67, 71, 76, 78, 81, 89, 91, 93, 94, 100, 111, 116],
        [4],
    ),
    (
        "tr_stats_relations_zero",
        "test_cli_passes_and_exits_0",
    ): (["TR1", "TR4", "TR6"], []),
}
_EOF_ASSERTION_SHA256_DIFF = re.compile(r"'([0-9a-f]{64})' != '([0-9a-f]{64})'")
_EOF_ASSERTION_SEPARATOR = re.compile(r"[-=]{5,}")
# SHA-256 of the exact assertion message plus unittest diff-tail lines, joined
# with newlines and excluding the event separator. Only the two registered set
# diffs sort their tail lines because set display order varies between runs.
# These 22 records are keyed by mutant, test method, and cid so unknown
# diagnostics fail closed.
# Source: Python 3.11.16 targeted baseline + exactly eight mutants, final6 run.
_EOF_ASSERTION_DIAGNOSTIC_SHA256 = {
    ("cm_stats_dimensions_dropped", "test_pre_registered_checks_match_the_frozen_fingerprint", "CM1"): "a3766d9533c7ce3cee858fa5fa3bf2096afda1d2a9dc7e9c3779ec60829b720b",
    ("cm_stats_dimensions_dropped", "test_pre_registered_checks_match_the_frozen_fingerprint", "CM5"): "e42286b3ec635ec7aa1d662c0b04b9c018d2f9857dcd61c5e5e438bd59bb792e",
    ("cm_stats_dimensions_dropped", "test_pre_registered_checks_match_the_frozen_fingerprint", "CM6"): "0b2e59efafade7283f07f1dbaef10a29b14b5b2081ef13fe3d4fb17f930ff87a",
    ("cm_stats_dimensions_dropped", "test_pre_registered_checks_match_the_frozen_fingerprint", "CM9"): "60bfb7491094529ef707dee31c67141affe91a88ea09606103c9da949ba6b262",
    ("cm_stats_dimensions_dropped", "test_pre_registered_checks_match_the_frozen_fingerprint", None): "bf2a67c9114567e20fa17c0da1cfba5d757c7db4d964104c29015ba3146411b5",
    ("cm_stats_dimensions_dropped", "test_cli_passes_and_exits_0", None): "5f60176458523465ad6e6ca949d8c4328480bb86cc0a742bf64fb39a32224bfb",
    ("cm_stats_dimensions_dropped", "test_cm9_guard_and_frozen_digests_fail_closed", None): "0142302507a05e5b132f83d60efee618e886270104d647e5106bcfc51a0710d4",
    ("sn_stats_avg_floor_two", "test_pre_registered_checks_match_the_frozen_fingerprint", "SN5"): "0d67265514e47b2dea35afa2f7fb48cf703978a53281c318a2596ecdcc53b813",
    ("sn_stats_avg_floor_two", "test_pre_registered_checks_match_the_frozen_fingerprint", "SN6"): "8a87f08fd9d5130a9ad0e4319ab9510173b9c0b54aef17b996c8244a63ad7cfd",
    ("sn_stats_avg_floor_two", "test_pre_registered_checks_match_the_frozen_fingerprint", None): "00e084984a207431ad7b60cf4149d42dda194cfa0e211f2a8e6ba0d3fb38a930",
    ("sn_stats_avg_floor_two", "test_cli_reports_no_failure_and_exits_0", None): "951decc0ffa723777f4a2f0950d09590c91a242cfd53ea1413181cce0595d6a6",
    ("sn_stats_avg_only_active", "test_pre_registered_checks_match_the_frozen_fingerprint", "SN1"): "10afb75085429dad60480e6396ec2488e908219b432365d6e38f98229dc4ed64",
    ("sn_stats_avg_only_active", "test_pre_registered_checks_match_the_frozen_fingerprint", "SN5"): "fc1399619973f520caa27c4642eb68b2b9d24b6351fac2f920e581a05bdd73a4",
    ("sn_stats_avg_only_active", "test_pre_registered_checks_match_the_frozen_fingerprint", "SN6"): "d6860af7dddef2c5c6d03d3df02c0cabe0695fa8fb8ff6ef7e9a1094f8eba276",
    ("sn_stats_avg_only_active", "test_pre_registered_checks_match_the_frozen_fingerprint", None): "43d73e47c4e5f0ce554fa6ff44a7075300166078e0ad1fde6f1fdbfb19b36cdf",
    ("sn_stats_avg_only_active", "test_cli_reports_no_failure_and_exits_0", None): "bbe3c18566996fcc506c5a7158226399741f7602cc8f7378affefe9673901db7",
    ("tr_stats_relations_zero", "test_pre_registered_checks_match_the_frozen_fingerprint", "TR1"): "1731cba14f2fb3210c920f35451324b2913924c9c355d7cddc247b7d55242ba3",
    ("tr_stats_relations_zero", "test_pre_registered_checks_match_the_frozen_fingerprint", "TR4"): "cebb10c72f526f94384b6225affd976d506dd1e2a4a8a7fdd06934dd21f2b267",
    ("tr_stats_relations_zero", "test_pre_registered_checks_match_the_frozen_fingerprint", "TR6"): "d26df7a2013957ed2ceaf59d8f1fcd00aeb20f2efe95b5ac3fc1fa23550c2a1f",
    ("tr_stats_relations_zero", "test_pre_registered_checks_match_the_frozen_fingerprint", None): "d64751141c8c95601726c755a175c0859b8563e1224003511ec2225f2e4d8933",
    ("tr_stats_relations_zero", "test_cli_passes_and_exits_0", None): "3f9c90a32284c310f7e58087d57f358a255e68d56ac7d8fa37934efbf9222e63",
    ("tr_stats_relations_zero", "test_wrong_golden_fails_tr6_and_exits_1", None): "8c083d0687f79808d8cf22c29e913fa0643cad3e9bb80d9eb653c1be174269c5",
}
_EOF_ASSERTION_CASES = {
    "cm_stats_dimensions_dropped": (
        CM_TESTS,
        26,
        "test_contextual_memory_contract",
        "ContextualMemoryExtractionContractTests",
        ("CM1", "CM5", "CM6", "CM9"),
        (
            (
                "ContextualMemoryHarnessNegativeContractTests",
                "test_cli_passes_and_exits_0",
            ),
            (
                "ContextualMemoryHarnessNegativeContractTests",
                "test_cm9_guard_and_frozen_digests_fail_closed",
            ),
        ),
    ),
    "sn_stats_avg_floor_two": (
        SN_TESTS,
        18,
        "test_semantic_networks_contract",
        "SemanticNetworksExtractionContractTests",
        ("SN5", "SN6"),
        (
            (
                "SemanticNetworksHarnessNegativeContractTests",
                "test_cli_reports_no_failure_and_exits_0",
            ),
        ),
    ),
    "sn_stats_avg_only_active": (
        SN_TESTS,
        18,
        "test_semantic_networks_contract",
        "SemanticNetworksExtractionContractTests",
        ("SN1", "SN5", "SN6"),
        (
            (
                "SemanticNetworksHarnessNegativeContractTests",
                "test_cli_reports_no_failure_and_exits_0",
            ),
        ),
    ),
    "tr_stats_relations_zero": (
        TR_TESTS,
        19,
        "test_temporal_reasoning_contract",
        "TemporalReasoningExtractionContractTests",
        ("TR1", "TR4", "TR6"),
        (
            (
                "TemporalReasoningHarnessNegativeContractTests",
                "test_cli_passes_and_exits_0",
            ),
            (
                "TemporalReasoningHarnessNegativeContractTests",
                "test_wrong_golden_fails_tr6_and_exits_1",
            ),
        ),
    ),
}


def _eof_fingerprint_assertion_signatures(
    test_module, extraction_class, case_ids, extra_events
):
    signatures = [
        _eof_fingerprint_assertion_signature(
            test_module,
            extraction_class,
            _EOF_FINGERPRINT_ASSERTION_TEST,
            case_id=case_id,
        )
        for case_id in case_ids
    ]
    signatures.append(
        _eof_fingerprint_assertion_signature(
            test_module, extraction_class, _EOF_FINGERPRINT_ASSERTION_TEST
        )
    )
    signatures.extend(
        _eof_fingerprint_assertion_signature(test_module, test_class, test_method)
        for test_class, test_method in extra_events
    )
    return tuple(signatures)


_MUTATION_EOF_ASSERTION_SIGNATURES = {
    name: (
        expected_tests,
        expected_ran,
        _eof_fingerprint_assertion_signatures(
            test_module, extraction_class, case_ids, extra_events
        ),
    )
    for name, (
        expected_tests,
        expected_ran,
        test_module,
        extraction_class,
        case_ids,
        extra_events,
    ) in _EOF_ASSERTION_CASES.items()
}


# Digest of every complete unittest event block, in observed order. Only the
# per-run temporary directory/repo index and the Python 3.11 inspect.py install
# prefix are normalized; other frames/source lines, headers, exceptions,
# separators and messages remain byte-for-byte significant. Source logs:
# /tmp/pr243-inconclusive-triage/logs/.
_MUTATION_EXACT_LOG_SIGNATURES = {
    "ms_stats_cache_count_dropped": (
        MS_TESTS,
        28,
        {"failures": 1, "errors": 4},
        5,
        frozenset(
            {
                "3fc3d03acc9d8d9f31cad3dbd400c73a3fe3e4720cd427c3d93e909cc91981ff",
                "d967546a82dad4d6c1c94abfda624aa14e9eb8ede3f5706b817d2fa645385101",
            }
        ),
    ),
    "ew_stats_weighted_dropped": (
        EW_TESTS,
        24,
        {"failures": 1, "errors": 6},
        7,
        frozenset(
            {
                "8b20fafb2d68b68cdb7ddbbccaf4edac259d4d73ac66263d2186e63ac4ec07ae",
                "0137d855fdfe1f7cd7e57fd807746789cb3af7c314117a2e7e41576a24bc21a9",
            }
        ),
    ),
    "ew_monolith_stops_reexporting": (
        EW_TESTS,
        24,
        {"failures": 1, "errors": 7},
        8,
        frozenset(
            {
                "e7b2247f2785b0583ab2f5083ad22994f80fe152e3f7839972c5d885c5ced8bc",
                "b26a831545e0888be95a07c3dd583c09bbaae9a753353471f91bf6741b5de1fc",
            }
        ),
    ),
    "sn_monolith_stops_reexporting": (
        SN_TESTS,
        18,
        {"failures": 1, "errors": 4},
        5,
        frozenset(
            {
                "b7dd4330ed5ea6ddff599db328357c4cb315d6e3fc0f4a55b57138b0ad73b62a",
                "4d30381f5550eab2d79848d8f2fa4c3b0ec730a3648a2d505b137b8c7cbbba12",
            }
        ),
    ),
}
_CF_MONOLITH_REEXPORT_EXACT_LOG = (
    CF_TESTS,
    46,
    {"failures": 1, "errors": 3},
    "failures=1, errors=3",
    4,
    "45f44cd8e1a244373ea7cd89fe5a6c71d5a13e5c91f15c1d86468d154a5deffe",
)
_CF_MONOLITH_REEXPORT_TRANSCRIPT_SHA256 = (
    "13f872c2414a1bf0c18f89cf9b903be3c50956bd4055d349823efe94a692e9d5"
)
_CF_MONOLITH_REEXPORT_PSUTIL_BANNER = (
    "⚠️  psutil not available - install for system monitoring"
)
_CF_MONOLITH_REEXPORT_SEMANTIC_BANNERS = (
    "⚠️  FAISS/SentenceTransformers not available - using keyword fallback",
    "✅ FAISS + SentenceTransformers loaded successfully",
)
_CF_MONOLITH_REEXPORT_POST_LOG = (
    "🔮💭 POST 37 - RealCounterfactualReasoningEngine initialized "
    "(What-if reasoning active)"
)
_MUTATION_TEMP_ROOT = re.compile(
    r'(?m)(^  File ")(?:/[^\r\n"]*)/nexus-cognitivo-mutation-'
    r'[^/\r\n"]+/repo[0-9]+'
)
_PYTHON_311_INSPECT_PATH = re.compile(
    r'(?m)(^  File ")(?:'
    r'/home/ubuntu/\.local/share/uv/python/'
    r'cpython-3\.11\.16-linux-x86_64-gnu'
    r'|/opt/hostedtoolcache/Python/3\.11\.18/x64'
    r')(/lib/python3\.11/inspect\.py")'
)


def _mutation_event_log_digest(blocks) -> str:
    payload_parts = []
    for kind, header, details in blocks:
        normalized_details = _MUTATION_TEMP_ROOT.sub(
            r'\1/tmp/nexus-cognitivo-mutation-<run>/repo', details
        )
        normalized_details = _PYTHON_311_INSPECT_PATH.sub(
            r"\1<python>\2", normalized_details
        )
        payload_parts.append(f"{kind}\0{header}\0{normalized_details}\0")
    payload = "".join(payload_parts)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _mutation_event_log_digest_matches(blocks, expected_digests) -> bool:
    actual_digest = _mutation_event_log_digest(blocks)
    if isinstance(expected_digests, str):
        return actual_digest == expected_digests
    return actual_digest in expected_digests


def _cf_monolith_reexport_transcript_matches(output: str) -> bool:
    summaries = list(re.finditer(r"(?m)^FAILED \(failures=1, errors=3\)$", output))
    post_log = re.search(
        rf"(?m)^{re.escape(_CF_MONOLITH_REEXPORT_POST_LOG)}$", output
    )
    if len(summaries) != 1 or post_log is None:
        return False
    summary = summaries[0]
    if summary.end() >= post_log.start():
        return False

    banner_region = output[summary.end() : post_log.start()]
    if not banner_region.startswith("\n"):
        return False
    psutil_banner_count = 0
    semantic_banner_count = 0
    for line in banner_region[1:].splitlines(keepends=True):
        if not line.endswith("\n"):
            return False
        banner = line[:-1]
        if banner == _CF_MONOLITH_REEXPORT_PSUTIL_BANNER:
            psutil_banner_count += 1
            if psutil_banner_count > 1:
                return False
        elif banner in _CF_MONOLITH_REEXPORT_SEMANTIC_BANNERS:
            semantic_banner_count += 1
            if semantic_banner_count > 1:
                return False
        else:
            return False

    normalized = output[: summary.end()] + "\n" + output[post_log.start() :]
    normalized = _MUTATION_TEMP_ROOT.sub(
        r"\1<MUTATION_ROOT>", normalized
    )
    normalized, duration_matches = re.subn(
        r"(?m)^Ran 46 tests in [0-9]+\.[0-9]{3}s$",
        "Ran 46 tests in <duration>",
        normalized,
    )
    return (
        duration_matches == 1
        and hashlib.sha256(normalized.encode("utf-8")).hexdigest()
        == _CF_MONOLITH_REEXPORT_TRANSCRIPT_SHA256
    )


def _parse_unittest_count(value: str) -> int:
    """Converte um contador unittest; a classificação trata falhas de parsing."""
    return int(value)


def _valid_unittest_ok_summary(summary: str) -> bool:
    """Aceita em OK somente os contadores não negativos documentados pelo unittest."""
    parsed = _UNITTEST_OK.fullmatch(summary)
    if parsed is None:
        return False
    fields = parsed.group(1)
    if fields is None:
        return True
    seen = set()
    for field in fields.split(","):
        count = re.fullmatch(r"(skipped|expected failures)=([0-9]+)", field.strip())
        if count is None or count.group(1) in seen:
            return False
        seen.add(count.group(1))
    return True


def _unittest_event_blocks(output: str, ran_start: int):
    events = list(_UNITTEST_EVENT.finditer(output))
    blocks = []
    for index, event in enumerate(events):
        if event.start() >= ran_start:
            continue
        end = events[index + 1].start() if index + 1 < len(events) else ran_start
        end = min(end, ran_start)
        blocks.append((event.group(1), event.group(0), output[event.end() : end]))
    return blocks


def _signature_event_matches(block, signature) -> bool:
    _, header, _, _ = signature
    _, actual_header, _ = block
    header_matches = (
        actual_header == header
        if isinstance(header, str)
        else header.fullmatch(actual_header) is not None
    )
    return header_matches and _signature_event_family_matches(block, signature)


def _signature_event_family_matches(block, signature) -> bool:
    kind, _, markers, terminal = signature
    actual_kind, _, details = block
    if actual_kind != kind:
        return False
    for marker in markers:
        if isinstance(marker, str):
            if marker not in details:
                return False
        elif marker.search(details) is None:
            return False
    if terminal is not None:
        final_lines = [
            line.strip()
            for line in details.splitlines()
            if line.strip() and re.fullmatch(r"[-=]{5,}", line.strip()) is None
        ]
        if isinstance(terminal, str):
            terminal_valid = (
                bool(final_lines)
                and final_lines[-1] == terminal
                and details.count(terminal) == 1
            )
        else:
            terminal_matches = [
                line for line in final_lines if terminal.fullmatch(line) is not None
            ]
            terminal_valid = (
                bool(final_lines)
                and len(terminal_matches) == 1
                and final_lines[-1] == terminal_matches[0]
            )
        if not terminal_valid:
            return False
    return True


def _signature_event_markers_are_ordered(block, signature) -> bool:
    """Confere a ordem dos marcadores quando a assinatura é evidência sequencial."""
    _, _, markers, _ = signature
    details = block[2]
    cursor = 0
    for marker in markers:
        match = marker.search(details, cursor) if isinstance(marker, re.Pattern) else None
        if isinstance(marker, str):
            position = details.find(marker, cursor)
            if position < 0:
                return False
            cursor = position + len(marker)
        elif match is not None:
            cursor = match.end()
        else:
            return False
    return True


def _eof_assertion_tail_lines(details: str, assertion_index: int) -> list[str] | None:
    lines = details.splitlines()[assertion_index + 1 :]
    while lines and not lines[-1].strip():
        lines.pop()
    if not lines or _EOF_ASSERTION_SEPARATOR.fullmatch(lines[-1].strip()) is None:
        return None
    lines.pop()
    while lines and not lines[-1].strip():
        lines.pop()
    if any(
        _EOF_ASSERTION_SEPARATOR.fullmatch(line.strip())
        for line in lines
    ):
        return None
    return lines


def _unittest_assertion_lines(actual, expected) -> list[str] | None:
    try:
        unittest.TestCase().assertEqual(actual, expected)
    except AssertionError as exc:
        return str(exc).splitlines()
    return None


def _eof_fingerprint_assertion_event_matches(
    block, signature, expected_message_digest, expected_set_items=None,
    expected_list_values=None,
) -> bool:
    if not _signature_event_matches(block, signature):
        return False
    details = block[2]
    if _EOF_ASSERTION_EXCEPTION_LINE.findall(details) != ["AssertionError"]:
        return False
    assertion_lines = [
        index
        for index, line in enumerate(details.splitlines())
        if line.startswith("AssertionError: ")
    ]
    if len(assertion_lines) != 1:
        return False

    assertion_message = details.splitlines()[assertion_lines[0]][
        len("AssertionError: ") :
    ]
    tail_lines = _eof_assertion_tail_lines(details, assertion_lines[0])
    if tail_lines is None:
        return False
    is_set_items = (
        _EOF_ASSERTION_DIFF_SET_ITEMS.fullmatch(assertion_message) is not None
    )
    if is_set_items != (expected_set_items is not None):
        return False
    digest_tail_lines = sorted(tail_lines) if is_set_items else tail_lines
    diagnostic = "\n".join([assertion_message, *digest_tail_lines])
    if hashlib.sha256(diagnostic.encode("utf-8")).hexdigest() != expected_message_digest:
        return False
    if is_set_items:
        set_items = []
        for line in tail_lines:
            try:
                value = ast.literal_eval(line)
            except (SyntaxError, ValueError):
                return False
            if not isinstance(value, str):
                return False
            set_items.append(value)
        return (
            len(set_items) == len(expected_set_items)
            and frozenset(set_items) == expected_set_items
        )
    if expected_list_values is not None:
        actual, expected = expected_list_values
        expected_lines = _unittest_assertion_lines(list(actual), list(expected))
        return (
            expected_lines is not None
            and expected_lines[0] == assertion_message
            and tail_lines == expected_lines[1:]
        )
    if expected_set_items is not None:
        return False
    hash_diff = _EOF_ASSERTION_SHA256_DIFF.fullmatch(assertion_message)
    if hash_diff is not None:
        expected_lines = _unittest_assertion_lines(hash_diff.group(1), hash_diff.group(2))
        return (
            expected_lines is not None
            and expected_lines[0] == assertion_message
            and tail_lines == expected_lines[1:]
        )
    return not tail_lines


def _eof_fingerprint_assertion_case_matches(
    output, ran_start, ran_line, ran_count, counts, expected_ran, signatures,
    mutation_name,
) -> bool:
    blocks = _unittest_event_blocks(output, ran_start)

    def event_matches(block, signature):
        header = signature[1]
        event_name = header.split(" (", 1)[0]
        if event_name.startswith("FAIL: "):
            event_name = event_name[len("FAIL: ") :]
        case_match = re.search(r" \(cid='([^']+)'\)$", header)
        case_id = case_match.group(1) if case_match else None
        expected_message_digest = _EOF_ASSERTION_DIAGNOSTIC_SHA256.get(
            (mutation_name, event_name, case_id)
        )
        if expected_message_digest is None:
            return False
        expected_set_items = _EOF_ASSERTION_SET_DIFF_EXPECTED_ITEMS.get(
            (mutation_name, event_name)
        )
        expected_list_values = _EOF_ASSERTION_LIST_DIFF_EXPECTED_VALUES.get(
            (mutation_name, event_name)
        )
        return _eof_fingerprint_assertion_event_matches(
            block,
            signature,
            expected_message_digest,
            expected_set_items,
            expected_list_values,
        )

    return (
        ran_count == str(expected_ran)
        and ran_line.startswith(f"Ran {expected_ran} tests in ")
        and counts == {"failures": len(signatures)}
        and len(blocks) == len(signatures)
        and _unittest_event_counts_match(output, ran_start, counts)
        and all(block[0] == "FAIL" for block in blocks)
        and all(
            sum(
                event_matches(block, signature)
                for block in blocks
            )
            == 1
            for signature in signatures
        )
        # The two set-diff tails may reorder their values, but event blocks
        # themselves must remain in the observed order.
        and all(
            event_matches(block, signature)
            for block, signature in zip(blocks, signatures)
        )
    )


def _matching_mutation_signatures(output: str, ran_start: int) -> list[str]:
    blocks = _unittest_event_blocks(output, ran_start)
    return [
        name
        for name, (_, signatures) in _MUTATION_FAILURE_SIGNATURES.items()
        if any(
            _signature_event_matches(block, signature)
            for block in blocks
            for signature in signatures
        )
    ]


def _unittest_event_counts_match(output: str, ran_start: int, counts: dict[str, int]) -> bool:
    events = list(_UNITTEST_EVENT.finditer(output))
    if any(event.start() >= ran_start for event in events):
        return False
    failures = sum(event.group(1) == "FAIL" for event in events)
    errors = sum(event.group(1) == "ERROR" for event in events)
    unexpected_successes = sum(event.group(1) == "UNEXPECTED SUCCESS" for event in events)
    return (
        failures == counts.get("failures", 0)
        and errors == counts.get("errors", 0)
        and unexpected_successes == counts.get("unexpected successes", 0)
    )


_SC11_CLAIMS_KEYERROR_MUTATIONS = frozenset(
    {"sr_claims_not_recorded", "sr_claims_not_collected"}
)
_SC11_CLAIMS_KEYERROR_TESTS = ("test_scm_review_addendum_contract.py",)
_SC11_CLAIMS_KEYERROR_UUID = re.compile(
    r"KeyError: '[0-9a-f]{8}-(?:[0-9a-f]{4}-){3}[0-9a-f]{12}'"
)
_SC11_CLAIMS_KEYERROR_SIGNATURES = (
    _signature_event(
        "ERROR",
        "ERROR: test_claim_in_outcome_is_recorded_per_scenario "
        "(test_scm_review_addendum_contract.SC11ClaimsAreMarkedUnverified."
        "test_claim_in_outcome_is_recorded_per_scenario)",
        "Traceback (most recent call last):",
        re.compile(
            r'(?m)^  File "[^"\r\n]*/test_scm_review_addendum_contract\.py", '
            r"line 78, in test_claim_in_outcome_is_recorded_per_scenario$"
        ),
        'self.assertEqual(engine.unverified_claims[scenario.scenario_id], '
        '["DEPLOY_FIX: system_status=secure"])',
        terminal=_SC11_CLAIMS_KEYERROR_UUID,
    ),
    _signature_event(
        "ERROR",
        "ERROR: test_claims_do_not_leak_into_the_next_scenario "
        "(test_scm_review_addendum_contract.SC11ClaimsAreMarkedUnverified."
        "test_claims_do_not_leak_into_the_next_scenario)",
        "Traceback (most recent call last):",
        re.compile(
            r'(?m)^  File "[^"\r\n]*/test_scm_review_addendum_contract\.py", '
            r"line 97, in test_claims_do_not_leak_into_the_next_scenario$"
        ),
        'self.assertEqual(engine.unverified_claims[first.scenario_id], '
        '["DEPLOY_FIX: system_status=secure"])',
        terminal=_SC11_CLAIMS_KEYERROR_UUID,
    ),
)
_SC11_CLAIMS_KEYERROR_FIRST_EVENT_PREFIX = (
    "..EE..........\n"
    + "=" * 70
    + "\n"
    + _SC11_CLAIMS_KEYERROR_SIGNATURES[0][1]
    + "\n"
    + "-" * 70
    + "\n"
)


def _sc11_claims_keyerror_event_matches(block, signature) -> bool:
    if not _signature_event_matches(block, signature):
        return False
    details = block[2]
    frames = re.findall(r'(?m)^  File "[^"\r\n]+", line [0-9]+, in [^\r\n]+$', details)
    exceptions = [
        line.strip()
        for line in details.splitlines()
        if re.match(r"^[A-Za-z_][A-Za-z0-9_.]*Error:", line.strip())
    ]
    return (
        details.count("Traceback (most recent call last):") == 1
        and len(frames) == 1
        and len(exceptions) == 1
        and _SC11_CLAIMS_KEYERROR_UUID.fullmatch(exceptions[0]) is not None
    )


def _classify_sc11_claims_keyerror_pair(
    output: str,
    mutation_tests: tuple[str, ...] | None,
    ran_line: re.Match[str],
    ran_count: str,
    counts: dict[str, int],
    ran_start: int,
) -> str:
    blocks = _unittest_event_blocks(output, ran_start)
    if (
        mutation_tests != _SC11_CLAIMS_KEYERROR_TESTS
        or ran_count != "14"
        or not ran_line.group(0).startswith("Ran 14 tests in ")
        or counts != {"errors": 2}
        or not output.startswith(_SC11_CLAIMS_KEYERROR_FIRST_EVENT_PREFIX)
        or "[TRUNCATED:" in output
        or not output.endswith("FAILED (errors=2)\n")
        or len(blocks) != 2
        or any(block[0] != "ERROR" for block in blocks)
        or not _unittest_event_counts_match(output, ran_start, counts)
        or not all(
            _sc11_claims_keyerror_event_matches(block, signature)
            and _signature_event_markers_are_ordered(block, signature)
            for block, signature in zip(blocks, _SC11_CLAIMS_KEYERROR_SIGNATURES)
        )
    ):
        return "inconclusive"
    return "killed"


def _classify_cf_monolith_reexport_log(
    output: str,
    mutation_tests: tuple[str, ...] | None,
    ran_line: re.Match[str],
    ran_count: str,
    counts: dict[str, int],
    ran_start: int,
) -> str:
    (
        expected_tests,
        expected_ran,
        expected_counts,
        expected_summary,
        expected_events,
        expected_digest,
    ) = _CF_MONOLITH_REEXPORT_EXACT_LOG
    blocks = _unittest_event_blocks(output, ran_start)
    failed_summaries = list(_UNITTEST_FAILED.finditer(output))
    if (
        mutation_tests != expected_tests
        or ran_count != str(expected_ran)
        or not ran_line.group(0).startswith(f"Ran {expected_ran} tests in ")
        or counts != expected_counts
        or len(failed_summaries) != 1
        or failed_summaries[0].group(1) != expected_summary
        or len(blocks) != expected_events
        or "[TRUNCATED:" in output
        or not _unittest_event_counts_match(output, ran_start, counts)
        or not _mutation_event_log_digest_matches(blocks, expected_digest)
        or not _cf_monolith_reexport_transcript_matches(output)
    ):
        return "inconclusive"
    return "killed"


def _classify_test_result(
    exit_code: int,
    output: str,
    mutation_name: str | None = None,
    mutation_tests: tuple[str, ...] | None = None,
) -> str:
    """Classifica somente execuções completas com evidência explícita do unittest."""
    if isinstance(exit_code, bool) or not isinstance(exit_code, int) or not isinstance(output, str):
        return "inconclusive"
    if exit_code == 124:
        return "inconclusive"
    ran_lines = list(_UNITTEST_RAN_LINE.finditer(output))
    ran_summaries = list(_UNITTEST_RAN.finditer(output))
    if (
        len(ran_lines) != 1
        or len(ran_summaries) != 1
        or ran_lines[0].start() != ran_summaries[0].start()
    ):
        return "inconclusive"

    if exit_code == 0:
        ok_summaries = list(_UNITTEST_OK_LINE.finditer(output))
        ran_count = ran_summaries[0].group(1)
        if (
            ran_count.isascii()
            and ran_count.isdecimal()
            and ran_count.lstrip("0")
            and len(ok_summaries) == 1
            and ran_summaries[0].start() < ok_summaries[0].start()
            and _valid_unittest_ok_summary(ok_summaries[0].group(0))
            and not _UNITTEST_FAILED_LINE.search(output)
        ):
            return "survived"
        return "inconclusive"
    if exit_code != 1:
        return "inconclusive"

    ran_count = ran_summaries[0].group(1)
    if not ran_count.isascii() or not ran_count.isdecimal() or not ran_count.lstrip("0"):
        return "inconclusive"

    failed_lines = list(_UNITTEST_FAILED_LINE.finditer(output))
    failed_summaries = list(_UNITTEST_FAILED.finditer(output))
    if (
        len(failed_lines) != 1
        or len(failed_summaries) != 1
        or failed_lines[0].start() != failed_summaries[0].start()
        or ran_summaries[0].start() >= failed_lines[0].start()
    ):
        return "inconclusive"
    counts = {}
    for field in failed_summaries[0].group(1).split(","):
        match = re.fullmatch(
            r"(failures|errors|skipped|expected failures|unexpected successes)=([0-9]+)",
            field.strip(),
        )
        if match is None or match.group(1) in counts:
            return "inconclusive"
        try:
            counts[match.group(1)] = _parse_unittest_count(match.group(2))
        except (ValueError, OverflowError):
            return "inconclusive"
    failures = counts.get("failures", 0)
    errors = counts.get("errors", 0)

    if mutation_name == "cf_monolith_stops_reexporting":
        return _classify_cf_monolith_reexport_log(
            output,
            mutation_tests,
            ran_lines[0],
            ran_count,
            counts,
            ran_summaries[0].start(),
        )

    if mutation_name in _SC11_CLAIMS_KEYERROR_MUTATIONS:
        return _classify_sc11_claims_keyerror_pair(
            output,
            mutation_tests,
            ran_lines[0],
            ran_count,
            counts,
            ran_summaries[0].start(),
        )

    exact_log = _MUTATION_EXACT_LOG_SIGNATURES.get(mutation_name)
    if exact_log is not None:
        expected_tests, expected_ran, expected_counts, expected_events, expected_digest = exact_log
        blocks = _unittest_event_blocks(output, ran_summaries[0].start())
        if (
            mutation_tests != expected_tests
            or ran_count != str(expected_ran)
            or not ran_lines[0].group(0).startswith(f"Ran {expected_ran} tests in ")
            or counts != expected_counts
            or len(blocks) != expected_events
            or not _unittest_event_counts_match(output, ran_summaries[0].start(), counts)
            or not _mutation_event_log_digest_matches(blocks, expected_digest)
        ):
            return "inconclusive"
        return "killed"

    matching_signatures = _matching_mutation_signatures(output, ran_summaries[0].start())
    if matching_signatures:
        if len(matching_signatures) != 1:
            return "inconclusive"
        matched_name = matching_signatures[0]
        expected_tests, signatures = _MUTATION_FAILURE_SIGNATURES[matched_name]
        blocks = _unittest_event_blocks(output, ran_summaries[0].start())
        if (
            mutation_name != matched_name
            or not isinstance(mutation_tests, tuple)
            or mutation_tests != expected_tests
            or not _unittest_event_counts_match(output, ran_summaries[0].start(), counts)
        ):
            return "inconclusive"
        if matched_name in _MUTATION_ALL_EVENTS_MUST_MATCH and (
            not blocks
            or len(blocks) != failures + errors
            or any(block[0] not in {"FAIL", "ERROR"} for block in blocks)
            or not all(
                any(_signature_event_matches(block, signature) for signature in signatures)
                for block in blocks
            )
        ):
            return "inconclusive"
        if matched_name == "mcts_guard_goal_none":
            try:
                ran_count_value = _parse_unittest_count(ran_count)
            except (ValueError, OverflowError):
                return "inconclusive"
            if ran_count_value < len(signatures) or any(
                sum(_signature_event_matches(block, signature) for block in blocks) != 1
                for signature in signatures
            ):
                return "inconclusive"
        if matched_name == "mcts_guard_iterations_zero_allowed":
            try:
                ran_count_value = _parse_unittest_count(ran_count)
            except (ValueError, OverflowError):
                return "inconclusive"
            if (
                counts not in ({"errors": 2}, {"errors": 2, "failures": 0})
                or ran_count_value < len(signatures)
                or len(blocks) != len(signatures)
                or any(
                    sum(_signature_event_matches(block, signature) for block in blocks) != 1
                    for signature in signatures
                )
                or any(
                    not _signature_event_markers_are_ordered(block, signature)
                    for block in blocks
                    for signature in signatures
                    if _signature_event_matches(block, signature)
                )
            ):
                return "inconclusive"
        if matched_name == "mcts_filters_non_string_actions":
            try:
                ran_count_value = _parse_unittest_count(ran_count)
            except (ValueError, OverflowError):
                return "inconclusive"
            if (
                counts != {"failures": 1, "errors": 1}
                or ran_count_value < len(signatures)
                or len(blocks) != len(signatures)
                or any(
                    sum(_signature_event_matches(block, signature) for block in blocks) != 1
                    for signature in signatures
                )
                or any(
                    not _signature_event_markers_are_ordered(block, signature)
                    for block in blocks
                    for signature in signatures
                    if _signature_event_matches(block, signature)
                )
            ):
                return "inconclusive"
        if matched_name == "cf_explicit_kwargs_ignored" and any(
            sum(_signature_event_matches(block, signature) for block in blocks) != 1
            for signature in signatures
        ):
            return "inconclusive"
        exact_counts = _MUTATION_EXACT_COUNTS.get(matched_name)
        if exact_counts is not None and any(counts.get(key, 0) != value for key, value in exact_counts.items()):
            return "inconclusive"
        if matched_name == "cf_what_if_skips_compare" and (
            ran_count != "4"
            or not ran_lines[0].group(0).startswith("Ran 4 tests in ")
            or counts != {"errors": 1}
            or len(blocks) != 1
            or not _signature_event_markers_are_ordered(blocks[0], signatures[0])
        ):
            return "inconclusive"
        return "killed"
    if mutation_name in _MUTATION_FAILURE_SIGNATURES:
        return "inconclusive"

    blocks = _unittest_event_blocks(output, ran_summaries[0].start())
    eof_assertion_candidates = [
        name
        for name, (_, _, signatures) in _MUTATION_EOF_ASSERTION_SIGNATURES.items()
        if any(
            _signature_event_matches(block, signature)
            for block in blocks
            for signature in signatures
        )
    ]
    if eof_assertion_candidates and (
        mutation_name in _MUTATION_EOF_ASSERTION_SIGNATURES
        or mutation_name not in _MUTATION_NAMES
    ):
        exact_eof_assertion_cases = [
            name
            for name in eof_assertion_candidates
            if _eof_fingerprint_assertion_case_matches(
                output,
                ran_summaries[0].start(),
                ran_lines[0].group(0),
                ran_count,
                counts,
                _MUTATION_EOF_ASSERTION_SIGNATURES[name][1],
                _MUTATION_EOF_ASSERTION_SIGNATURES[name][2],
                name,
            )
        ]
        if len(exact_eof_assertion_cases) != 1:
            return "inconclusive"
        matched_eof_case = exact_eof_assertion_cases[0]
        if (
            mutation_name != matched_eof_case
            or mutation_tests != _MUTATION_EOF_ASSERTION_SIGNATURES[matched_eof_case][0]
        ):
            return "inconclusive"
        return "killed"

    harness_signature = _HARNESS_FAILURE_SIGNATURES.get(mutation_name)
    if harness_signature is not None:
        expected_tests, signature = harness_signature
        blocks = _unittest_event_blocks(output, ran_summaries[0].start())
        if (
            mutation_tests == expected_tests
            and failures == 0
            and errors > 0
            and all(count == 0 for field, count in counts.items() if field != "errors")
            and len(blocks) == errors
            and all(block[0] == "ERROR" for block in blocks)
            and sum(_signature_event_matches(block, signature) for block in blocks) == 1
            and all(_signature_event_family_matches(block, signature) for block in blocks)
            and _unittest_event_counts_match(output, ran_summaries[0].start(), counts)
        ):
            return "harness_failure"
        return "inconclusive"

    if mutation_name in _MUTATION_EOF_ASSERTION_SIGNATURES:
        return "inconclusive"

    if failures > 0 and errors == 0:
        unittest_events_present = _UNITTEST_EVENT.search(output) is not None
        if (
            ("unexpected successes" in counts or unittest_events_present)
            and not _unittest_event_counts_match(output, ran_summaries[0].start(), counts)
        ):
            return "inconclusive"
        return "killed"
    return "inconclusive"


def _utf8_prefix(text: str, max_bytes: int) -> str:
    end = 0
    used = 0
    for character in text:
        width = len(character.encode("utf-8"))
        if used + width > max_bytes:
            break
        used += width
        end += 1
    return text[:end]


def _utf8_suffix(text: str, max_bytes: int) -> str:
    start = len(text)
    used = 0
    for character in reversed(text):
        width = len(character.encode("utf-8"))
        if used + width > max_bytes:
            break
        used += width
        start -= 1
    return text[start:]


def _capture_output_transcript(output: str) -> dict:
    """Capture output within a byte limit and identify any omitted evidence."""
    encoded = output.encode("utf-8")
    capture = {
        "sha256": hashlib.sha256(encoded).hexdigest(),
        "utf8_bytes": len(encoded),
        "truncated": False,
        "complete": True,
    }
    if len(encoded) <= OUTPUT_TRANSCRIPT_MAX_BYTES:
        capture["text"] = output
        return capture

    marker_template = "\n...[TRUNCATED: {omitted} UTF-8 bytes omitted; SHA-256 in metadata]...\n"
    marker_reserve = len(marker_template.format(omitted=len(encoded)).encode("utf-8"))
    side_budget = (OUTPUT_TRANSCRIPT_MAX_BYTES - marker_reserve) // 2
    prefix = _utf8_prefix(output, side_budget)
    suffix = _utf8_suffix(output, side_budget)
    omitted_bytes = len(encoded) - len(prefix.encode("utf-8")) - len(suffix.encode("utf-8"))
    marker = marker_template.format(omitted=omitted_bytes)
    capture.update(
        {
            "text": prefix + marker + suffix,
            "truncated": True,
            "complete": False,
        }
    )
    return capture


def evaluate_mutation(workdir: Path, m: Mutation) -> dict:
    """Aplica o mutante na cópia `workdir`, roda seus testes e restaura o arquivo."""
    target = workdir / m.target
    original = target.read_text(encoding="utf-8")
    matches = original.count(m.needle)
    if matches != 1:
        return {"name": m.name, "target": m.target, "status": "not_applied", "matches": matches}
    target.write_text(original.replace(m.needle, m.replacement, 1), encoding="utf-8")
    started = time.time()
    try:
        if m.name == "cf_monolith_stops_reexporting":
            code, output = run_tests(
                workdir,
                m.tests,
                full_output=True,
                unbuffered_output=False,
            )
        else:
            code, output = run_tests(workdir, m.tests, full_output=True)
    finally:
        target.write_text(original, encoding="utf-8")
    transcript = _capture_output_transcript(output)
    status = _classify_test_result(code, output, m.name, m.tests)
    if m.name == "cf_monolith_stops_reexporting" and (
        not transcript["complete"] or transcript["truncated"]
    ):
        status = "inconclusive"
    return {
        "name": m.name,
        "target": m.target,
        "tests": list(m.tests),
        "status": status,
        "exit_code": code,
        "duration_seconds": round(time.time() - started, 3),
        "output_tail": output[-3000:],
        "output_transcript": transcript,
    }


def run_catalog(mutations: list[Mutation], root: Path, jobs: int, skip_baseline: bool = False) -> list[dict]:
    """Roda a linha de base e os mutantes com `jobs` trabalhadores, cada um com a sua cópia de `root`.

    Os resultados voltam na ordem de `mutations`, qualquer que seja a ordem de término.
    """
    workers = max(1, min(jobs, max(len(mutations), 1)))
    with tempfile.TemporaryDirectory(prefix="nexus-cognitivo-mutation-") as scratch:
        free: queue.Queue[Path] = queue.Queue()

        def make_copy(index: int) -> Path:
            workdir = Path(scratch) / f"repo{index}"
            shutil.copytree(root, workdir, ignore=COPY_IGNORE)
            return workdir

        def with_copy(fn, *args):
            workdir = free.get()
            try:
                return fn(workdir, *args)
            finally:
                free.put(workdir)

        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
            for workdir in pool.map(make_copy, range(workers)):
                free.put(workdir)
            if not skip_baseline:
                suites = list(dict.fromkeys(m.tests for m in mutations))
                outcomes = list(pool.map(lambda tests: with_copy(run_tests, tests), suites))
                for tests, (code, output) in zip(suites, outcomes):
                    if code != 0:
                        raise SystemExit(f"Baseline failed before mutation ({', '.join(tests)}):\n{output}")
            return list(pool.map(lambda m: with_copy(evaluate_mutation, m), mutations))


def main(argv: list[str] | None = None, *, mutations: list[Mutation] | None = None,
         root: Path = ROOT, report: Path = REPORT) -> int:
    try:
        jobs, shard = parse_args(sys.argv[1:] if argv is None else argv)
    except SystemExit as exc:
        return int(exc.code)
    full = MUTATIONS if mutations is None else mutations
    errors = preflight_catalog(full, root)
    if errors:
        print("catálogo de mutações inválido; execução abortada:", file=sys.stderr)
        for error in errors:
            print(f"  {error}", file=sys.stderr)
        return 2
    catalog = full if shard is None else shard_catalog(full, *shard)
    results = run_catalog(catalog, root, jobs)
    killed = sum(r["status"] == "killed" for r in results)
    summary = {
        "declared": len(catalog),
        "killed": killed,
        "survived": sum(r["status"] == "survived" for r in results),
        "not_applied": sum(r["status"] == "not_applied" for r in results),
        "harness_failure": sum(r["status"] == "harness_failure" for r in results),
        "inconclusive": sum(r["status"] == "inconclusive" for r in results),
    }
    document = {"tool": "nexus-cognitivo-mutation", "mutations": results, "summary": summary}
    if shard is not None:
        document["shard"] = {"index": shard[0], "count": shard[1], "catalog_total": len(full)}
    report.write_text(json.dumps(document, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(summary if shard is None else {**summary, "shard": document["shard"]}, ensure_ascii=False))
    for r in results:
        if r["status"] != "killed":
            print(f"  {r['status']}: {r['name']} ({r['target']})", file=sys.stderr)
    return 0 if killed == len(catalog) else 1


if __name__ == "__main__":
    raise SystemExit(main())
