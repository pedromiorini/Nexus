"""Contrato conservador de classificação do runner de mutações cognitivas."""
from __future__ import annotations

from pathlib import Path
import tempfile
import unittest
from unittest import mock

from tools import cognitivo_mutation as cm
from tools.targeted_mutation import Mutation

TESTS = ("test_mod.py",)

# Event headers and summaries are copied verbatim from the two preserved logs.
UNEXPECTED_SUCCESS_LOG_FIXTURES = (
    (
        "sn_inherit_root_parents_reversed",
        (
            "FAIL: test_pre_registered_checks_match_the_frozen_fingerprint "
            "(test_semantic_networks_contract.SemanticNetworksExtractionContractTests."
            "test_pre_registered_checks_match_the_frozen_fingerprint) (cid='SN2')",
            "FAIL: test_pre_registered_checks_match_the_frozen_fingerprint "
            "(test_semantic_networks_contract.SemanticNetworksExtractionContractTests."
            "test_pre_registered_checks_match_the_frozen_fingerprint) (cid='SN5')",
            "FAIL: test_pre_registered_checks_match_the_frozen_fingerprint "
            "(test_semantic_networks_contract.SemanticNetworksExtractionContractTests."
            "test_pre_registered_checks_match_the_frozen_fingerprint) (cid='SN6')",
            "FAIL: test_pre_registered_checks_match_the_frozen_fingerprint "
            "(test_semantic_networks_contract.SemanticNetworksExtractionContractTests."
            "test_pre_registered_checks_match_the_frozen_fingerprint)",
            "FAIL: test_cli_reports_no_failure_and_exits_0 "
            "(test_semantic_networks_contract.SemanticNetworksHarnessNegativeContractTests."
            "test_cli_reports_no_failure_and_exits_0)",
            "FAIL: test_k10_under_one_second "
            "(test_semantic_networks_followup_contract.F2Complete.test_k10_under_one_second)",
            "FAIL: test_k9_under_one_second "
            "(test_semantic_networks_followup_contract.F2Complete.test_k9_under_one_second)",
            "FAIL: test_same_items_and_order_on_random_cyclic_graphs "
            "(test_semantic_networks_followup_contract.F3PreservesCurrentResult."
            "test_same_items_and_order_on_random_cyclic_graphs)",
            "FAIL: test_query_matches_the_current_result_on_random_cyclic_graphs "
            "(test_semantic_networks_followup_contract.F8QueryDelegates."
            "test_query_matches_the_current_result_on_random_cyclic_graphs)",
            "UNEXPECTED SUCCESS: test_direct_parent_beats_grandparent "
            "(test_semantic_networks_followup_contract.F7SpecificityKnownGaps."
            "test_direct_parent_beats_grandparent)",
            "UNEXPECTED SUCCESS: test_most_specific_parent_wins_even_when_listed_second "
            "(test_semantic_networks_followup_contract.F7SpecificityKnownGaps."
            "test_most_specific_parent_wins_even_when_listed_second)",
        ),
        "Ran 38 tests in 3.390s",
        "FAILED (failures=9, expected failures=1, unexpected successes=2)",
    ),
    (
        "sn_inherit_not_recursive",
        (
            "FAIL: test_pre_registered_checks_match_the_frozen_fingerprint "
            "(test_semantic_networks_contract.SemanticNetworksExtractionContractTests."
            "test_pre_registered_checks_match_the_frozen_fingerprint) (cid='SN1')",
            "FAIL: test_pre_registered_checks_match_the_frozen_fingerprint "
            "(test_semantic_networks_contract.SemanticNetworksExtractionContractTests."
            "test_pre_registered_checks_match_the_frozen_fingerprint) (cid='SN2')",
            "FAIL: test_pre_registered_checks_match_the_frozen_fingerprint "
            "(test_semantic_networks_contract.SemanticNetworksExtractionContractTests."
            "test_pre_registered_checks_match_the_frozen_fingerprint) (cid='SN4')",
            "FAIL: test_pre_registered_checks_match_the_frozen_fingerprint "
            "(test_semantic_networks_contract.SemanticNetworksExtractionContractTests."
            "test_pre_registered_checks_match_the_frozen_fingerprint) (cid='SN4b')",
            "FAIL: test_pre_registered_checks_match_the_frozen_fingerprint "
            "(test_semantic_networks_contract.SemanticNetworksExtractionContractTests."
            "test_pre_registered_checks_match_the_frozen_fingerprint) (cid='SN5')",
            "FAIL: test_pre_registered_checks_match_the_frozen_fingerprint "
            "(test_semantic_networks_contract.SemanticNetworksExtractionContractTests."
            "test_pre_registered_checks_match_the_frozen_fingerprint) (cid='SN6')",
            "FAIL: test_pre_registered_checks_match_the_frozen_fingerprint "
            "(test_semantic_networks_contract.SemanticNetworksExtractionContractTests."
            "test_pre_registered_checks_match_the_frozen_fingerprint)",
            "FAIL: test_cli_reports_no_failure_and_exits_0 "
            "(test_semantic_networks_contract.SemanticNetworksHarnessNegativeContractTests."
            "test_cli_reports_no_failure_and_exits_0)",
            "FAIL: test_families_pass_for_a_correct_implementation_and_fail_for_the_block "
            "(test_semantic_networks_contract.SemanticNetworksHarnessNegativeContractTests."
            "test_families_pass_for_a_correct_implementation_and_fail_for_the_block)",
            "FAIL: test_wrong_golden_fails_sn6_and_exits_1 "
            "(test_semantic_networks_contract.SemanticNetworksHarnessNegativeContractTests."
            "test_wrong_golden_fails_sn6_and_exits_1)",
            "FAIL: test_chain_of_1500_does_not_hit_recursion_limit "
            "(test_semantic_networks_followup_contract.F1DeepChain."
            "test_chain_of_1500_does_not_hit_recursion_limit)",
            "FAIL: test_same_items_and_order_on_random_cyclic_graphs "
            "(test_semantic_networks_followup_contract.F3PreservesCurrentResult."
            "test_same_items_and_order_on_random_cyclic_graphs)",
            "FAIL: test_query_matches_the_current_result_on_random_cyclic_graphs "
            "(test_semantic_networks_followup_contract.F8QueryDelegates."
            "test_query_matches_the_current_result_on_random_cyclic_graphs)",
            "UNEXPECTED SUCCESS: test_direct_parent_beats_grandparent "
            "(test_semantic_networks_followup_contract.F7SpecificityKnownGaps."
            "test_direct_parent_beats_grandparent)",
        ),
        "Ran 38 tests in 2.443s",
        "FAILED (failures=13, expected failures=2, unexpected successes=1)",
    ),
)
INDEPENDENT_ERROR_LOG_HEADER = (
    "ERROR: test_wrong_types_are_not_coerced "
    "(test_analogical_reasoning_contract.AnalogicalReasoningInvalidInputContractTests."
    "test_wrong_types_are_not_coerced)"
)


def import_cycle_details(module, symbol, reexport, wrapper=None):
    lines = ["Traceback (most recent call last):"]
    if wrapper is not None:
        lines.append(wrapper)
    lines.extend(
        (
            reexport,
            f"ImportError: cannot import name '{symbol}' from partially initialized module "
            f"'{module}' (most likely due to a circular import)",
        )
    )
    return "\n".join(lines)


BLOCKED_CONSTITUTIONAL_DEPENDENCY = (
    "Traceback (most recent call last):\n"
    '  File "<string>", line 7, in find_spec\n'
    "self.assertEqual(proc.returncode, 0, proc.stderr)\n"
    "ImportError: blocked dependency: core.constitutional_brain"
)

MONOLITH_IMPORT_CYCLE_CASES = (
    (
        "predictive_module_pulls_monolith",
        ("test_predictive_coding_extraction_contract.py",),
        (
            (
                "ERROR: test_missing_or_empty_input_is_rejected "
                "(test_predictive_coding_extraction_contract.PredictiveCodingExtractionContractTests."
                "test_missing_or_empty_input_is_rejected)",
                import_cycle_details(
                    "core.cognitivo.predictive_coding",
                    "Prediction",
                    "from core.cognitivo.predictive_coding import Prediction, PredictionError, "
                    "RealPredictiveCodingSystem",
                ),
            ),
        ),
    ),
    (
        "cm_module_pulls_monolith",
        ("test_contextual_memory_contract.py",),
        (
            (
                "ERROR: test_pre_registered_checks_match_the_frozen_fingerprint "
                "(test_contextual_memory_contract.ContextualMemoryExtractionContractTests."
                "test_pre_registered_checks_match_the_frozen_fingerprint)",
                import_cycle_details(
                    "core.cognitivo.contextual_memory",
                    "ContextEncoder",
                    "from core.cognitivo.contextual_memory import (",
                    "RuntimeError: subprocesso falhou "
                    "(core.cognitivo.contextual_memory, seed 101)",
                ),
            ),
            (
                "FAIL: test_vector_is_identical_across_hash_seeds "
                "(test_contextual_memory_contract.ContextualMemoryFixContractTests."
                "test_vector_is_identical_across_hash_seeds)",
                import_cycle_details(
                    "core.cognitivo.contextual_memory",
                    "ContextEncoder",
                    "from core.cognitivo.contextual_memory import (",
                ),
            ),
            (
                "FAIL: test_module_imports_without_numpy_vita_or_monolith "
                "(test_contextual_memory_contract.ContextualMemoryExtractionContractTests."
                "test_module_imports_without_numpy_vita_or_monolith)",
                BLOCKED_CONSTITUTIONAL_DEPENDENCY,
            ),
        ),
    ),
    (
        "tr_module_pulls_monolith",
        ("test_temporal_reasoning_contract.py",),
        (
            (
                "ERROR: test_pre_registered_checks_match_the_frozen_fingerprint "
                "(test_temporal_reasoning_contract.TemporalReasoningExtractionContractTests."
                "test_pre_registered_checks_match_the_frozen_fingerprint)",
                import_cycle_details(
                    "core.cognitivo.temporal_reasoning",
                    "RealTemporalReasoningEngine",
                    "from core.cognitivo.temporal_reasoning import (",
                    "RuntimeError: subprocesso falhou "
                    "(core.cognitivo.temporal_reasoning, seed 101)",
                ),
            ),
            (
                "FAIL: test_module_imports_without_numpy_vita_or_monolith "
                "(test_temporal_reasoning_contract.TemporalReasoningExtractionContractTests."
                "test_module_imports_without_numpy_vita_or_monolith)",
                BLOCKED_CONSTITUTIONAL_DEPENDENCY,
            ),
        ),
    ),
    (
        "episodic_module_pulls_monolith",
        ("test_episodic_memory_extraction_contract.py",),
        (
            (
                "ERROR: test_empty_database_is_not_an_error "
                "(test_episodic_memory_extraction_contract.EpisodicMemoryExtractionContractTests."
                "test_empty_database_is_not_an_error)",
                import_cycle_details(
                    "core.cognitivo.episodic_memory",
                    "Episode",
                    "from core.cognitivo.episodic_memory import Episode, RealEpisodicMemory",
                ),
            ),
        ),
    ),
    (
        "mcts_module_pulls_monolith",
        ("test_mcts_planner_extraction_contract.py",),
        (
            (
                "ERROR: test_fixed_seed_plan_matches_main "
                "(test_mcts_planner_extraction_contract.MCTSPlannerExtractionContractTests."
                "test_fixed_seed_plan_matches_main)",
                import_cycle_details(
                    "core.cognitivo.mcts_planner",
                    "DEFAULT_VETOES",
                    "from core.cognitivo.mcts_planner import (",
                ),
            ),
        ),
    ),
)


class MutationClassificationContract(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory(prefix="cm-classification-")
        self.root = Path(self._tmp.name)
        (self.root / "mod.py").write_text(
            "def f():\n    return 1\n\ndef unused():\n    return 1\n",
            encoding="utf-8",
        )
        (self.root / "test_mod.py").write_text(
            "import unittest\nimport mod\n\n"
            "class Contract(unittest.TestCase):\n"
            "    def test_f(self):\n"
            "        self.assertEqual(mod.f(), 1)\n",
            encoding="utf-8",
        )

    def tearDown(self):
        self._tmp.cleanup()

    def mutation(self, name, needle="def f():\n    return 1", replacement="def f():\n    return 2", tests=TESTS):
        return Mutation(name, "mod.py", needle, replacement, tests)

    def completed_failure_output(self, events, summary, ran=1):
        sections = []
        for header, details in events:
            sections.append(
                f"{'=' * 70}\n{header}\n{'-' * 70}\n{details}\n{'-' * 70}\n"
            )
        plural = "" if ran == 1 else "s"
        sections.append(f"Ran {ran} test{plural} in 0.001s\n\nFAILED ({summary})\n")
        return "".join(sections)

    def module_import_cycle_output(self, case, additional_events=()):
        _, _, expected_events = case
        events = (*expected_events, *additional_events)
        failures = sum(header.startswith("FAIL:") for header, _ in events)
        errors = sum(header.startswith("ERROR:") for header, _ in events)
        counts = []
        if failures:
            counts.append(f"failures={failures}")
        if errors:
            counts.append(f"errors={errors}")
        return self.completed_failure_output(events, ", ".join(counts), ran=len(events))

    def cf_explicit_kwargs_log_events(self):
        """Seven matching ERROR blocks copied from the preserved mutant log."""
        root = "/tmp/nexus-cognitivo-mutation-o6jw6kky/repo0"
        terminal = (
            "TypeError: explore_what_if requires question= or both situation= and intervention="
        )
        core_frame = (
            f'  File "{root}/core/cognitivo/counterfactual.py", '
            "line 558, in explore_what_if"
        )

        def details(test_file, line, function, source, caret):
            return (
                "Traceback (most recent call last):\n"
                f'  File "{root}/{test_file}", line {line}, in {function}\n'
                f"    {source}\n"
                f"         {caret}\n"
                f"{core_frame}\n"
                "    raise TypeError(\n"
                f"{terminal}"
            )

        return (
            (
                "ERROR: test_explicit_api_preserves_situation "
                "(test_counterfactual_gap3_contract.CounterfactualGap3ContractTests."
                "test_explicit_api_preserves_situation) (sit='during the outage', inter='we had patched')",
                details(
                    "test_counterfactual_gap3_contract.py",
                    35,
                    "test_explicit_api_preserves_situation",
                    "out = eng.explore_what_if(situation=sit, intervention=inter)",
                    "^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^",
                ),
            ),
            (
                "ERROR: test_explicit_api_preserves_situation "
                "(test_counterfactual_gap3_contract.CounterfactualGap3ContractTests."
                "test_explicit_api_preserves_situation) (sit='on host db-1', inter='isolate the host')",
                details(
                    "test_counterfactual_gap3_contract.py",
                    35,
                    "test_explicit_api_preserves_situation",
                    "out = eng.explore_what_if(situation=sit, intervention=inter)",
                    "^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^",
                ),
            ),
            (
                "ERROR: test_explicit_api_preserves_situation "
                "(test_counterfactual_gap3_contract.CounterfactualGap3ContractTests."
                "test_explicit_api_preserves_situation) (sit='system vulnerable', inter='apply patch')",
                details(
                    "test_counterfactual_gap3_contract.py",
                    35,
                    "test_explicit_api_preserves_situation",
                    "out = eng.explore_what_if(situation=sit, intervention=inter)",
                    "^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^",
                ),
            ),
            (
                "ERROR: test_explicit_api_preserves_situation "
                "(test_counterfactual_gap3_contract.CounterfactualGap3ContractTests."
                "test_explicit_api_preserves_situation) (sit='alarm firing', inter='rollback')",
                details(
                    "test_counterfactual_gap3_contract.py",
                    35,
                    "test_explicit_api_preserves_situation",
                    "out = eng.explore_what_if(situation=sit, intervention=inter)",
                    "^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^",
                ),
            ),
            (
                "ERROR: test_dict_sequence_and_explicit_what_if "
                "(test_counterfactual_planner_contract.CounterfactualPlannerContractTests."
                "test_dict_sequence_and_explicit_what_if)",
                details(
                    "test_counterfactual_planner_contract.py",
                    83,
                    "test_dict_sequence_and_explicit_what_if",
                    'out = eng.explore_what_if(situation="during the outage", intervention="we had patched")',
                    "^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^",
                ),
            ),
            (
                "ERROR: test_real_mcts_planner_is_called_on_the_documented_path "
                "(test_counterfactual_planner_contract.CounterfactualPlannerContractTests."
                "test_real_mcts_planner_is_called_on_the_documented_path)",
                details(
                    "test_counterfactual_planner_contract.py",
                    192,
                    "test_real_mcts_planner_is_called_on_the_documented_path",
                    'sc = eng.explore_what_if(situation="system vulnerable", intervention="APPLY_PATCH")',
                    "^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^",
                ),
            ),
            (
                "ERROR: test_explore_what_if_preserves_intervention "
                "(test_counterfactual_dox_contract.CounterfactualDoContractTests."
                "test_explore_what_if_preserves_intervention)",
                details(
                    "test_counterfactual_dox_contract.py",
                    205,
                    "test_explore_what_if_preserves_intervention",
                    'out = eng.explore_what_if(situation="system vulnerable", intervention="APPLY_PATCH")',
                    "^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^",
                ),
            ),
        )

    def confirmed_mutation_signature_cases(self):
        unrelated_error = (
            "ERROR: test_unrelated (test_unrelated.Contract.test_unrelated)",
            "Traceback (most recent call last):\nRuntimeError: unrelated",
        )
        return (
            (
                "vk_dc_query_none_canonical_vetoed",
                (
                    "test_red_pr156_veto_names.py",
                    "test_veto_key_precedence_contract.py",
                    "test_scm_counterfactual_second_review_contract.py",
                    "test_decision_cycle_review_contract.py",
                ),
                "ERROR: test_proposal_that_does_not_canonicalize_is_not_vetoed_by_it "
                "(test_veto_key_precedence_contract.DecisionCycleVetoTests."
                "test_proposal_that_does_not_canonicalize_is_not_vetoed_by_it)",
                'Traceback (most recent call last):\n'
                '  File "/tmp/tree/core/cognitivo/decision_cycle.py", line 217, in _decide\n'
                '    blocked[key] = rejects[canonical]\nKeyError: None',
                (),
                "errors=1",
                1,
            ),
            (
                "vk_lookup_non_str_hashed",
                (
                    "test_red_pr156_veto_names.py",
                    "test_veto_key_precedence_contract.py",
                    "test_scm_counterfactual_second_review_contract.py",
                    "test_decision_cycle_review_contract.py",
                    "test_red_pr157_pearl.py",
                ),
                "ERROR: test_veto_lookup_nao_chama_hash_de_nao_str "
                "(test_red_pr157_pearl.S3EntradaNaoStrNaoChamaMetodoDoChamador."
                "test_veto_lookup_nao_chama_hash_de_nao_str)",
                'Traceback (most recent call last):\n'
                '  File "/tmp/tree/core/cognitivo/action_effects.py", line 98, in veto_lookup\n'
                '    if action in vetoes:\n'
                '  File "/tmp/tree/test_red_pr157_pearl.py", line 127, in __hash__\n'
                '    raise RuntimeError("__hash__ chamado em candidato não-str")\n'
                'RuntimeError: __hash__ chamado em candidato não-str',
                (),
                "errors=1",
                1,
            ),
            (
                "vk_non_str_accepted",
                (
                    "test_red_pr156_veto_names.py",
                    "test_veto_key_precedence_contract.py",
                    "test_scm_counterfactual_second_review_contract.py",
                    "test_decision_cycle_review_contract.py",
                ),
                "ERROR: test_veto_key_contrato "
                "(test_red_pr156_veto_names.C3C6Chave.test_veto_key_contrato)",
                'Traceback (most recent call last):\n'
                '  File "/tmp/tree/core/cognitivo/action_effects.py", line 67, in veto_key\n'
                '    text = unicodedata.normalize("NFKC", str.__str__(name))\n'
                "TypeError: descriptor '__str__' requires a 'str' object but received a 'NoneType'",
                (),
                "errors=1",
                1,
            ),
            (
                "episodic_search_rejects_non_string_query",
                ("test_episodic_like_literal_contract.py",),
                "FAIL: test_el1_invalid_query_with_zero_limit_raises_before_sql "
                "(test_episodic_like_literal_contract.EpisodicZeroLimitValidationContractTests."
                "test_el1_invalid_query_with_zero_limit_raises_before_sql) (query=1.5)",
                'Traceback (most recent call last):\n'
                '    with self.assertRaisesRegex(TypeError, "query must be a string"):\n'
                "AssertionError: TypeError not raised",
                (unrelated_error,),
                "failures=1, errors=1",
                2,
            ),
            (
                "episodic_search_rejects_boolean_and_non_integer_limit",
                (
                    "test_episodic_memory_search_limits_contract.py",
                    "test_episodic_memory_extraction_contract.py",
                ),
                "FAIL: test_invalid_limits_are_rejected_and_zero_returns_empty "
                "(test_episodic_memory_extraction_contract.EpisodicMemoryExtractionContractTests."
                "test_invalid_limits_are_rejected_and_zero_returns_empty) (limit=True)",
                "Traceback (most recent call last):\n"
                "    with self.subTest(limit=bad), self.assertRaises(TypeError):\n"
                "AssertionError: TypeError not raised",
                (unrelated_error,),
                "failures=1, errors=1",
                2,
            ),
            (
                "predictive_level_type_unchecked",
                ("test_predictive_level_weight_contract.py",),
                "FAIL: test_non_integer_levels_are_not_stored "
                "(test_predictive_level_weight_contract.PredictiveLevelContractTests."
                "test_non_integer_levels_are_not_stored) (level=1)",
                'Traceback (most recent call last):\n'
                '    with self.assertRaisesRegex(TypeError, "prediction level must be an int"):\n'
                "AssertionError: TypeError not raised",
                (unrelated_error,),
                "failures=1, errors=1",
                2,
            ),
            (
                "sr_claim_items_dropped",
                ("test_scm_review_addendum_contract.py",),
                "FAIL: test_forged_claim_stays_out_of_verified_state_and_is_structured "
                "(test_scm_review_addendum_contract.SC13VerifiedStateIsSeparate."
                "test_forged_claim_stays_out_of_verified_state_and_is_structured) (k=18)",
                'Traceback (most recent call last):\n'
                '    self.assertEqual(result.claim_items, [{"action": action, "key": "system_status"...\n'
                "AssertionError: Lists differ: [] != [{'action': 'FIXVLZHFTMN', 'key': 'system_status', "
                "'value': 'stable', 'source': 'free_text', 'confidence': None}]",
                (unrelated_error,),
                "failures=1, errors=1",
                2,
            ),
            (
                "cf_plausibility_empty_uses_length",
                ("test_counterfactual_plausibility_contract.py",),
                "FAIL: test_empty_intervention_is_floor_even_with_support "
                "(test_counterfactual_plausibility_contract.CounterfactualPlausibilityContractTests."
                "test_empty_intervention_is_floor_even_with_support) (intervention='', graph=True)",
                "Traceback (most recent call last):\n"
                "    _close(self, score, 0.1)\n"
                "AssertionError: False is not true : 0.6499999999999999",
                (unrelated_error,),
                "failures=1, errors=1",
                2,
            ),
        )

    def mcts_goal_type_error_output(
        self,
        *,
        header=(
            "ERROR: test_non_string_goal_rejected "
            "(test_mcts_planner_input_contract.MCTSPlannerPlanContractTests.test_non_string_goal_rejected)"
        ),
        frame='  File "/tmp/project/core/cognitivo/mcts_planner.py", line 375, in _get_initial_state',
        exception="AttributeError: 'int' object has no attribute 'lower'",
        ran_line="Ran 1 test in 0.001s",
        summary="FAILED (errors=1)",
        additional_events=(),
    ):
        events = "".join(f"{event}\n" for event in additional_events)
        return (
            f"{header}\n"
            "Traceback (most recent call last):\n"
            '  File "/tmp/project/test_mcts_planner_input_contract.py", line 66, '
            "in test_non_string_goal_rejected\n"
            '    self._rejects(TypeError, "goal", goal=42)\n'
            f"{frame}\n"
            "    goal_lower = goal.lower()\n"
            f"{exception}\n"
            "----------------------------------------------------------------------\n"
            f"{events}"
            f"{ran_line}\n\n"
            f"{summary}\n"
        )

    def test_known_extractor_crashes_remain_harness_failures(self):
        cases = (
            (
                "cm_stats_dimensions_dropped",
                ("test_contextual_memory_contract.py",),
                "test_contextual_memory_contract.ContextualMemoryHarnessNegativeContractTests",
                "test_wrong_golden_fails_cm6_and_exits_1",
                "contextual_memory_source_text",
                "_CM_END",
                7,
                26,
            ),
            (
                "sn_stats_avg_floor_two",
                ("test_semantic_networks_contract.py",),
                "test_semantic_networks_contract.SemanticNetworksHarnessNegativeContractTests",
                "test_wrong_golden_fails_sn6_and_exits_1",
                "semantic_networks_source_text",
                "_SN_END",
                4,
                18,
            ),
            (
                "sn_stats_avg_only_active",
                ("test_semantic_networks_contract.py",),
                "test_semantic_networks_contract.SemanticNetworksHarnessNegativeContractTests",
                "test_wrong_golden_fails_sn6_and_exits_1",
                "semantic_networks_source_text",
                "_SN_END",
                4,
                18,
            ),
            (
                "tr_stats_relations_zero",
                ("test_temporal_reasoning_contract.py",),
                "test_temporal_reasoning_contract.TemporalReasoningHarnessNegativeContractTests",
                "test_wrong_golden_fails_tr6_and_exits_1",
                "temporal_reasoning_source_text",
                "_TR_END",
                4,
                19,
            ),
        )
        outputs = {}
        for name, tests, test_class, test_name, frame, marker, errors, ran in cases:
            with self.subTest(name=name):
                details = (
                    "Traceback (most recent call last):\n"
                    f'  File "/tmp/repo/tools/cognitivo_eval.py", line 5101, in {frame}\n'
                    f"    end = src.index({marker}, idx) + len({marker})\n"
                    "ValueError: substring not found"
                )
                events = [
                    (f"ERROR: {test_name} ({test_class}.{test_name})", details),
                    *(
                        (
                            f"ERROR: test_other_{index} (test_mod.Other.test_other_{index})",
                            details,
                        )
                        for index in range(1, errors)
                    ),
                ]
                output = self.completed_failure_output(events, f"errors={errors}", ran=ran)
                outputs[name] = output
                with mock.patch.object(cm, "run_tests", return_value=(1, output)) as run:
                    result = cm.evaluate_mutation(self.root, self.mutation(name, tests=tests))
                run.assert_called_once()
                self.assertEqual(result["status"], "harness_failure")

        name, tests, *_ = cases[0]
        output = outputs[name]
        controls = (
            ("extractor-crash", tests, output),
            (name, ("test_mod.py",), output),
            (name, tests, output.replace("tools/cognitivo_eval.py", "tools/other.py")),
            (name, tests, output.replace("src.index(_CM_END, idx)", "src.index(_OTHER_END, idx)")),
            (name, tests, output.replace("ValueError: substring not found", "ValueError: unrelated")),
            (name, tests, output.replace("FAILED (errors=7)", "FAILED (failures=1, errors=7)")),
        )
        for control_name, control_tests, control in controls:
            with self.subTest(name=control_name, tests=control_tests, control=control):
                self.assertEqual(
                    cm._classify_test_result(1, control, control_name, control_tests),
                    "inconclusive",
                )

    def test_harness_failure_rejects_an_independent_error_block(self):
        name = "cm_stats_dimensions_dropped"
        tests = ("test_contextual_memory_contract.py",)
        registered_header = (
            "ERROR: test_wrong_golden_fails_cm6_and_exits_1 "
            "(test_contextual_memory_contract.ContextualMemoryHarnessNegativeContractTests."
            "test_wrong_golden_fails_cm6_and_exits_1)"
        )
        extractor_details = (
            "Traceback (most recent call last):\n"
            '  File "/tmp/repo/tools/cognitivo_eval.py", line 5101, '
            "in contextual_memory_source_text\n"
            "    end = src.index(_CM_END, idx) + len(_CM_END)\n"
            "ValueError: substring not found"
        )
        unrelated_error = (
            "ERROR: test_independent_failure (test_mod.Independent.test_independent_failure)",
            "Traceback (most recent call last):\nRuntimeError: independent failure",
        )
        output = self.completed_failure_output(
            ((registered_header, extractor_details), unrelated_error), "errors=2", ran=2
        )

        self.assertEqual(
            cm._classify_test_result(1, output, name, tests),
            "inconclusive",
        )

    def test_completed_assertion_failure_is_a_kill(self):
        result = cm.evaluate_mutation(self.root, self.mutation("assertion-kill"))
        self.assertNotEqual(result["exit_code"], 0)
        self.assertIn("FAILED (failures=1)", result["output_tail"])
        self.assertEqual(result["status"], "killed")

    def test_completed_success_is_a_survivor(self):
        result = cm.evaluate_mutation(
            self.root,
            self.mutation("survivor", "def unused():\n    return 1", "def unused():\n    return 2"),
        )
        self.assertEqual(result["exit_code"], 0)
        self.assertIn("Ran 1 test", result["output_tail"])
        self.assertIn("OK", result["output_tail"])
        self.assertEqual(result["status"], "survived")

    def test_ok_summary_accepts_only_known_nonnegative_unique_counts(self):
        valid_summaries = (
            "OK",
            "OK (skipped=0)",
            "OK (skipped=1)",
            "OK (expected failures=2)",
            "OK (skipped=1, expected failures=2)",
            "OK (expected failures=0, skipped=0)",
        )
        for summary in valid_summaries:
            with self.subTest(summary=summary):
                output = f"Ran 2 tests in 0.001s\n\n{summary}\n"
                self.assertEqual(cm._classify_test_result(0, output), "survived")

        invalid_summaries = (
            "OK (failures=1)",
            "OK (errors=0)",
            "OK (unexpected successes=1)",
            "OK (mystery=1)",
            "OK (skipped=nope)",
            "OK (skipped=-1)",
            "OK (skipped=1,)",
            "OK (skipped=1, skipped=2)",
            "OK (expected failures=1, expected failures=2)",
            "OK ()",
        )
        for summary in invalid_summaries:
            with self.subTest(summary=summary):
                output = f"Ran 2 tests in 0.001s\n\n{summary}\n"
                self.assertEqual(cm._classify_test_result(0, output), "inconclusive")

    def test_ok_requires_one_positive_ran_summary_before_ok(self):
        outputs = (
            "Ran 0 tests in 0.001s\n\nOK\n",
            "OK\nRan 1 test in 0.001s\n",
            "Ran 1 test in 0.001s\nRan 1 test in 0.001s\n\nOK\n",
        )
        for output in outputs:
            with self.subTest(output=output):
                self.assertEqual(cm._classify_test_result(0, output), "inconclusive")

    def test_ok_rejects_an_additional_malformed_ok_line(self):
        outputs = (
            "Ran 1 test in 0.001s\n\nOK\nOK (skipped=1\n",
            "Ran 1 test in 0.001s\n\nOK (skipped=1)\nOK (expected failures=\n",
        )
        for output in outputs:
            with self.subTest(output=output):
                self.assertEqual(cm._classify_test_result(0, output), "inconclusive")

    def test_ok_counters_are_not_bounded_by_ran_count(self):
        output = "Ran 1 test in 0.001s\n\nOK (skipped=2, expected failures=3)\n"
        self.assertEqual(cm._classify_test_result(0, output), "survived")

    def test_timeout_is_inconclusive(self):
        with mock.patch.object(cm, "run_tests", return_value=(124, "timeout após 180s")):
            result = cm.evaluate_mutation(self.root, self.mutation("timeout"))
        self.assertEqual((result["status"], result["exit_code"]), ("inconclusive", 124))

    def test_syntax_error_is_inconclusive(self):
        result = cm.evaluate_mutation(
            self.root,
            self.mutation("syntax-error", "def unused():", "def unused(:"),
        )
        self.assertNotEqual(result["exit_code"], 0)
        self.assertIn("SyntaxError", result["output_tail"])
        self.assertEqual(result["status"], "inconclusive")

    def test_mixed_assertion_and_error_output_is_inconclusive(self):
        output = (
            "Traceback (most recent call last):\nValueError: unrelated\n"
            "Ran 2 tests in 0.001s\n\nFAILED (failures=1, errors=1)\n"
        )
        with mock.patch.object(cm, "run_tests", return_value=(1, output)):
            result = cm.evaluate_mutation(self.root, self.mutation("mixed"))
        self.assertEqual(result["status"], "inconclusive")

    def test_errors_without_harness_signature_are_inconclusive(self):
        output = "ERROR: test_f (test_mod.Contract.test_f)\nRan 1 test in 0.001s\n\nFAILED (errors=1)\n"
        self.assertEqual(cm._classify_test_result(1, output), "inconclusive")

    def test_confirmed_mutation_signatures_require_exact_name_tests_and_complete_counts(self):
        for name, tests, header, details, extra_events, summary, ran in self.confirmed_mutation_signature_cases():
            with self.subTest(name=name):
                events = ((header, details),) + extra_events
                output = self.completed_failure_output(events, summary, ran=ran)
                with mock.patch.object(cm, "run_tests", return_value=(1, output)) as run:
                    result = cm.evaluate_mutation(self.root, self.mutation(name, tests=tests))
                run.assert_called_once()
                self.assertEqual(run.call_args.args[1], tests)
                self.assertEqual(result["status"], "killed")

    def test_known_signature_rejects_nearby_mutant_test_and_failure_controls(self):
        name, tests, header, details, _, _, _ = self.confirmed_mutation_signature_cases()[3]
        target_only = self.completed_failure_output(((header, details),), "failures=1")
        controls = (
            ("nearby_mutation", tests, target_only),
            (name, ("test_mod.py",), target_only),
            (
                name,
                tests,
                self.completed_failure_output(
                    ((header, details.replace("TypeError not raised", "ValueError not raised")),),
                    "failures=1",
                ),
            ),
            (
                name,
                tests,
                self.completed_failure_output(
                    ((header.replace("EpisodicZeroLimitValidationContractTests", "NearbyTests"), details),),
                    "failures=1",
                ),
            ),
            (name, tests, self.completed_failure_output(((header, details),), "failures=2")),
            (name, tests, target_only.replace("Ran 1 test in", "Ran 0 tests in")),
        )
        for control_name, control_tests, output in controls:
            with self.subTest(name=control_name, tests=control_tests, output=output):
                self.assertEqual(
                    cm._classify_test_result(1, output, control_name, control_tests), "inconclusive"
                )

    def test_harness_error_signature_is_inconclusive_not_a_kill(self):
        output = (
            'ERROR: test_f (test_mod.Contract.test_f)\n'
            'Traceback (most recent call last):\n'
            '  File "tools/cognitivo_eval.py", line 64, in _extract\n'
            '    idx = src.index(_CM_END, idx)\n'
            'ValueError: substring not found\n'
            '----------------------------------------------------------------------\n'
            'Ran 1 test in 0.001s\n\n'
            'FAILED (errors=1)\n'
        )
        self.assertEqual(cm._classify_test_result(1, output), "inconclusive")

    def test_confirmed_mcts_goal_type_contract_error_is_a_kill(self):
        for summary in ("FAILED (errors=1)", "FAILED (errors=1, failures=0)"):
            with self.subTest(summary=summary):
                output = self.mcts_goal_type_error_output(summary=summary)
                with mock.patch.object(cm, "run_tests", return_value=(1, output)) as run:
                    result = cm.evaluate_mutation(
                        self.root, self.mutation("mcts_guard_goal_type", tests=cm.MCTS_INPUT)
                    )
                run.assert_called_once()
                self.assertEqual(result["status"], "killed")

    def test_mcts_goal_type_error_requires_exact_mutation_test_frame_and_signature(self):
        wrong_test = (
            "ERROR: test_other_goal_rejected "
            "(test_mcts_planner_input_contract.MCTSPlannerPlanContractTests.test_other_goal_rejected)"
        )
        wrong_frame = '  File "/tmp/project/core/cognitivo/other.py", line 375, in _get_initial_state'
        wrong_function = (
            '  File "/tmp/project/core/cognitivo/mcts_planner.py", line 375, in _build_initial_state'
        )
        controls = (
            ("other_mutation", self.mcts_goal_type_error_output()),
            ("mcts_guard_goal_type", self.mcts_goal_type_error_output(header=wrong_test)),
            ("mcts_guard_goal_type", self.mcts_goal_type_error_output(frame=wrong_frame)),
            ("mcts_guard_goal_type", self.mcts_goal_type_error_output(frame=wrong_function)),
            (
                "mcts_guard_goal_type",
                self.mcts_goal_type_error_output(exception="TypeError: goal must be str"),
            ),
        )
        for name, output in controls:
            with self.subTest(name=name, output=output):
                with mock.patch.object(cm, "run_tests", return_value=(1, output)):
                    result = cm.evaluate_mutation(
                        self.root,
                        self.mutation(name, tests=cm.MCTS_INPUT if name == "mcts_guard_goal_type" else TESTS),
                    )
                self.assertEqual(result["status"], "inconclusive")

    def test_mcts_goal_type_error_rejects_multiple_errors_and_mixed_counts(self):
        second_error = (
            "ERROR: test_other (test_other.Contract.test_other)\n"
            "Traceback (most recent call last):\n"
            "RuntimeError: unrelated\n"
            "----------------------------------------------------------------------"
        )
        multiple_errors = self.mcts_goal_type_error_output(
            ran_line="Ran 2 tests in 0.001s",
            summary="FAILED (errors=2)",
            additional_events=(second_error,),
        )
        mixed_counts = self.mcts_goal_type_error_output(summary="FAILED (errors=1, failures=1)")
        for output in (multiple_errors, mixed_counts):
            with self.subTest(output=output):
                with mock.patch.object(cm, "run_tests", return_value=(1, output)):
                    result = cm.evaluate_mutation(
                        self.root, self.mutation("mcts_guard_goal_type", tests=cm.MCTS_INPUT)
                    )
                self.assertEqual(result["status"], "inconclusive")

    def test_mcts_goal_type_error_rejects_malformed_or_duplicate_summaries(self):
        malformed = (
            "FAILED (errors=1, failures=oops)",
            "FAILED (errors=1, errors=1)",
            "FAILED (errors=1, retries=1)",
        )
        outputs = [self.mcts_goal_type_error_output(summary=summary) for summary in malformed]
        outputs.append(self.mcts_goal_type_error_output() + "FAILED (errors=1)\n")
        for output in outputs:
            with self.subTest(output=output):
                with mock.patch.object(cm, "run_tests", return_value=(1, output)):
                    result = cm.evaluate_mutation(
                        self.root, self.mutation("mcts_guard_goal_type", tests=cm.MCTS_INPUT)
                    )
                self.assertEqual(result["status"], "inconclusive")

    def test_unexpected_exit_code_with_failed_summary_is_inconclusive(self):
        output = "Ran 1 test in 0.001s\n\nFAILED (failures=1)\n"
        self.assertEqual(cm._classify_test_result(2, output), "inconclusive")

    def test_unexpected_exit_code_with_harness_signature_is_inconclusive(self):
        output = (
            'File "tools/cognitivo_eval.py", line 64, in _extract\n'
            '    idx = src.index(_CM_END, idx)\n'
            'ValueError: substring not found\n'
            'Ran 1 test in 0.001s\n\nFAILED (errors=1)\n'
        )
        self.assertEqual(cm._classify_test_result(2, output), "inconclusive")

    def test_completed_assertion_failure_with_skipped_test_is_a_kill(self):
        output = "Ran 2 tests in 0.001s\n\nFAILED (failures=1, skipped=1)\n"
        with mock.patch.object(cm, "run_tests", return_value=(1, output)):
            result = cm.evaluate_mutation(self.root, self.mutation("assertion-and-skip"))
        self.assertEqual(result["exit_code"], 1)
        self.assertIn("FAILED (failures=1, skipped=1)", result["output_tail"])
        self.assertEqual(result["status"], "killed")

    def test_completed_assertion_failure_with_expected_failures_is_a_kill(self):
        output = "Ran 3 tests in 0.001s\n\nFAILED (failures=1, expected failures=2)\n"
        with mock.patch.object(cm, "run_tests", return_value=(1, output)):
            result = cm.evaluate_mutation(self.root, self.mutation("assertion-and-expected-failures"))
        self.assertEqual(result["exit_code"], 1)
        self.assertEqual(result["status"], "killed")

    def test_expected_failures_without_assertion_failure_are_not_a_kill(self):
        output = "Ran 2 tests in 0.001s\n\nFAILED (expected failures=2)\n"
        self.assertEqual(cm._classify_test_result(1, output), "inconclusive")

    def test_documented_module_import_cycles_are_kills_for_exact_mutation_and_tests(self):
        for case in MONOLITH_IMPORT_CYCLE_CASES:
            name, tests, _ = case
            output = self.module_import_cycle_output(case)
            with self.subTest(name=name):
                self.assertEqual(cm._classify_test_result(1, output, name, tests), "killed")

    def test_module_import_cycle_accepts_the_matching_python_source_suffix(self):
        for name, tests, events in MONOLITH_IMPORT_CYCLE_CASES:
            altered_events = []
            for header, details in events:
                import_line = next(
                    (
                        line
                        for line in details.splitlines()
                        if line.startswith("ImportError: cannot import name '")
                    ),
                    None,
                )
                if import_line is not None:
                    module_name = import_line.split("'")[3]
                    source_path = module_name.replace(".", "/") + ".py"
                    details = details.replace(
                        import_line,
                        f"{import_line} (/tmp/mutation-copy/{source_path})",
                        1,
                    )
                altered_events.append((header, details))
            output = self.module_import_cycle_output((name, tests, tuple(altered_events)))
            with self.subTest(name=name):
                self.assertEqual(cm._classify_test_result(1, output, name, tests), "killed")

    def test_module_import_cycle_requires_exact_mutation_name_and_test_tuple(self):
        for case in MONOLITH_IMPORT_CYCLE_CASES:
            name, tests, _ = case
            output = self.module_import_cycle_output(case)
            with self.subTest(name=name, mismatch="mutation"):
                self.assertEqual(
                    cm._classify_test_result(1, output, f"{name}_other", tests),
                    "inconclusive",
                )
            with self.subTest(name=name, mismatch="tests"):
                self.assertEqual(
                    cm._classify_test_result(1, output, name, ("test_unrelated_contract.py",)),
                    "inconclusive",
                )

    def test_module_import_cycle_requires_terminal_import_error(self):
        trailing_content = (
            "\nRuntimeError: trailing output",
            "\nTraceback (most recent call last):\nRuntimeError: trailing output",
        )
        for case in MONOLITH_IMPORT_CYCLE_CASES:
            name, tests, events = case
            import_event_indexes = [
                index
                for index, (_, details) in enumerate(events)
                if "ImportError: cannot import name '" in details
            ]
            self.assertTrue(import_event_indexes, name)
            for index in import_event_indexes:
                for trailing in trailing_content:
                    altered_events = list(events)
                    header, details = altered_events[index]
                    altered_events[index] = (header, details + trailing)
                    output = self.module_import_cycle_output(
                        (name, tests, tuple(altered_events))
                    )
                    with self.subTest(name=name, event=index, trailing=trailing):
                        self.assertEqual(
                            cm._classify_test_result(1, output, name, tests),
                            "inconclusive",
                        )

    def test_blocked_constitutional_dependency_requires_terminal_import_error(self):
        blocked_error = "ImportError: blocked dependency: core.constitutional_brain"
        for case in MONOLITH_IMPORT_CYCLE_CASES:
            name, tests, events = case
            for index, (header, details) in enumerate(events):
                if blocked_error not in details:
                    continue
                altered_events = list(events)
                altered_events[index] = (header, details + "\nRuntimeError: trailing output")
                output = self.module_import_cycle_output(
                    (name, tests, tuple(altered_events))
                )
                with self.subTest(name=name, event=index):
                    self.assertEqual(
                        cm._classify_test_result(1, output, name, tests),
                        "inconclusive",
                    )

    def test_module_import_cycle_rejects_an_independent_error_or_failure_block(self):
        unrelated_events = (
            (
                "ERROR: test_unrelated (test_unrelated_contract.UnrelatedTests.test_unrelated)",
                "Traceback (most recent call last):\nRuntimeError: unrelated failure",
            ),
            (
                "FAIL: test_unrelated (test_unrelated_contract.UnrelatedTests.test_unrelated)",
                "Traceback (most recent call last):\nAssertionError: unrelated failure",
            ),
        )
        for case in MONOLITH_IMPORT_CYCLE_CASES:
            name, tests, _ = case
            for event in unrelated_events:
                output = self.module_import_cycle_output(case, (event,))
                with self.subTest(name=name, event=event[0]):
                    self.assertEqual(
                        cm._classify_test_result(1, output, name, tests),
                        "inconclusive",
                    )

    def test_module_import_cycle_requires_exact_import_identity_and_terminal_blocked_error(self):
        for case in MONOLITH_IMPORT_CYCLE_CASES:
            name, tests, events = case
            for index, (header, details) in enumerate(events):
                replacements = []
                if "ImportError: cannot import name '" in details:
                    replacements.append(
                        (
                            "wrong_symbol",
                            "ImportError: cannot import name '",
                            "ImportError: cannot import name 'Other",
                        )
                    )
                blocked_error = "ImportError: blocked dependency: core.constitutional_brain"
                if blocked_error in details:
                    replacements.extend(
                        (
                            (
                                "wrong_dependency",
                                blocked_error,
                                "ImportError: blocked dependency: core.other",
                            ),
                            (
                                "nonterminal_dependency",
                                blocked_error,
                                blocked_error + "\nRuntimeError: trailing output",
                            ),
                        )
                    )
                for label, old, new in replacements:
                    altered_events = list(events)
                    altered_events[index] = (header, details.replace(old, new, 1))
                    altered_case = (name, tests, tuple(altered_events))
                    with self.subTest(name=name, event=index, mismatch=label):
                        output = self.module_import_cycle_output(altered_case)
                        self.assertEqual(
                            cm._classify_test_result(1, output, name, tests),
                            "inconclusive",
                        )

    def test_log_derived_unexpected_success_summaries_are_kills_with_exact_events(self):
        for name, events, ran_line, summary in UNEXPECTED_SUCCESS_LOG_FIXTURES:
            with self.subTest(mutation=name):
                output = "\n".join((*events, ran_line, "", summary, ""))
                self.assertEqual(cm._classify_test_result(1, output), "killed")

    def test_unexpected_success_only_is_not_a_kill(self):
        event = UNEXPECTED_SUCCESS_LOG_FIXTURES[0][1][-2]
        output = "\n".join(
            (event, "Ran 1 test in 0.001s", "", "FAILED (unexpected successes=1)", "")
        )
        self.assertEqual(cm._classify_test_result(1, output), "inconclusive")

    def test_unexpected_success_event_count_mismatch_is_inconclusive(self):
        _, events, ran_line, _ = UNEXPECTED_SUCCESS_LOG_FIXTURES[0]
        summaries = (
            "FAILED (failures=8, expected failures=1, unexpected successes=2)",
            "FAILED (failures=9, expected failures=1, unexpected successes=1)",
            "FAILED (failures=9, expected failures=1)",
        )
        for summary in summaries:
            with self.subTest(summary=summary):
                output = "\n".join((*events, ran_line, "", summary, ""))
                self.assertEqual(cm._classify_test_result(1, output), "inconclusive")

    def test_independent_error_event_prevents_unexpected_success_kill(self):
        _, events, ran_line, _ = UNEXPECTED_SUCCESS_LOG_FIXTURES[0]
        output = "\n".join(
            (
                *events,
                INDEPENDENT_ERROR_LOG_HEADER,
                ran_line,
                "",
                "FAILED (failures=9, errors=1, expected failures=1, unexpected successes=2)",
                "",
            )
        )
        self.assertEqual(cm._classify_test_result(1, output), "inconclusive")

    def test_independent_error_event_prevents_generic_failure_kill(self):
        output = (
            "FAIL: test_assertion (test_example.ExampleTests.test_assertion)\n"
            "ERROR: test_independent (test_example.ExampleTests.test_independent)\n"
            "Ran 2 tests in 0.001s\n\nFAILED (failures=1, errors=0)\n"
        )
        self.assertEqual(cm._classify_test_result(1, output), "inconclusive")

    def test_missing_or_duplicate_failure_summary_is_inconclusive(self):
        outputs = (
            "Ran 1 test in 0.001s\n",
            "Ran 1 test in 0.001s\n\nFAILED (failures=1)\nFAILED (failures=1)\n",
            "Ran 1 test in 0.001s\nRan 1 test in 0.001s\n\nFAILED (failures=1)\n",
        )
        for output in outputs:
            with self.subTest(output=output):
                self.assertEqual(cm._classify_test_result(1, output), "inconclusive")

    def test_failed_summary_requires_one_positive_ran_before_failed(self):
        outputs = (
            "Ran 0 tests in 0.001s\n\nFAILED (failures=1)\n",
            "FAILED (failures=1)\nRan 1 test in 0.001s\n",
        )
        for output in outputs:
            with self.subTest(output=output):
                self.assertEqual(cm._classify_test_result(1, output), "inconclusive")

    def test_failed_summary_rejects_an_additional_malformed_ran_line(self):
        output = "Ran 1 test in 0.001s\nRan 1 test in invalids\n\nFAILED (failures=1)\n"
        self.assertEqual(cm._classify_test_result(1, output), "inconclusive")

    def test_failed_summary_rejects_additional_malformed_failed_lines(self):
        outputs = (
            "Ran 1 test in 0.001s\n\nFAILED (failures=1)\nFAILED (failures=oops)\n",
            "Ran 1 test in 0.001s\n\nFAILED (failures=1)\nFAILED summary unavailable\n",
            "Ran 1 test in 0.001s\n\nFAILED (failures=1)\nFAILED (errors=\n",
        )
        for output in outputs:
            with self.subTest(output=output):
                self.assertEqual(cm._classify_test_result(1, output), "inconclusive")

    def test_failure_count_is_not_bounded_by_ran_count(self):
        output = "Ran 1 test in 0.001s\n\nFAILED (failures=3)\n"
        self.assertEqual(cm._classify_test_result(1, output), "killed")

    def test_unparseably_long_failure_count_is_inconclusive(self):
        output = f"Ran 1 test in 0.001s\n\nFAILED (failures={'9' * 5000})\n"
        self.assertEqual(cm._classify_test_result(1, output), "inconclusive")

    def test_failure_count_parser_error_is_inconclusive(self):
        output = "Ran 1 test in 0.001s\n\nFAILED (failures=1)\n"
        class ControlledIntMeta(type):
            def __instancecheck__(cls, instance):
                return isinstance(instance, int)

        class ControlledInt(metaclass=ControlledIntMeta):
            def __new__(cls, value):
                raise ValueError("controlled parse failure")

        with mock.patch.object(cm, "int", ControlledInt, create=True):
            result = cm._classify_test_result(1, output)
        self.assertEqual(result, "inconclusive")

    def test_exit_124_with_partial_failed_summary_is_inconclusive(self):
        partial_output = "Ran 1 test in 0.001s\n\nFAILED (failures=1)\n"
        with mock.patch.object(cm, "run_tests", return_value=(124, partial_output)):
            result = cm.evaluate_mutation(self.root, self.mutation("timeout-with-partial-summary"))
        self.assertEqual((result["status"], result["exit_code"]), ("inconclusive", 124))

    def test_failure_summary_rejects_duplicate_malformed_and_unknown_counts(self):
        for fields in (
            "failures=1, failures=2",
            "failures=1, skipped=nope",
            "failures=1, retries=1",
            "failures=1, expected failures=1, expected failures=2",
            "failures=1, expected failures=oops",
        ):
            with self.subTest(fields=fields):
                output = f"Ran 3 tests in 0.001s\n\nFAILED ({fields})\n"
                self.assertEqual(cm._classify_test_result(1, output), "inconclusive")

    def test_non_matching_needle_stays_not_applied(self):
        result = cm.evaluate_mutation(
            self.root,
            self.mutation("not-applied", "needle-absent", "replacement"),
        )
        self.assertEqual((result["status"], result["matches"]), ("not_applied", 0))

    def test_cf_explicit_kwargs_mutation_applies_once_and_stays_valid_python(self):
        entries = [m for m in cm.MUTATIONS if m.name == "cf_explicit_kwargs_ignored"]
        self.assertEqual(len(entries), 1)
        mutation = entries[0]
        target = cm.ROOT / mutation.target
        source = target.read_text(encoding="utf-8")
        self.assertEqual(source.count(mutation.needle), 1)

        mutated = source.replace(mutation.needle, mutation.replacement, 1)
        self.assertNotEqual(mutated, source)
        self.assertEqual(mutated.count(mutation.needle), 0)
        compile(mutated, str(target), "exec")

    def test_cf_explicit_kwargs_repeated_signature_with_omission_is_inconclusive(self):
        events = self.cf_explicit_kwargs_log_events()
        repeated_with_omission = (*events[:-1], events[0])
        output = self.completed_failure_output(repeated_with_omission, "errors=7", ran=46)
        self.assertEqual(
            cm._classify_test_result(
                1,
                output,
                "cf_explicit_kwargs_ignored",
                cm.CF_TESTS,
            ),
            "inconclusive",
        )

    def test_cf_explicit_kwargs_logged_failure_is_a_kill_only_for_exact_signature(self):
        events = self.cf_explicit_kwargs_log_events()
        output = self.completed_failure_output(events, "errors=7", ran=46)
        with mock.patch.object(cm, "run_tests", return_value=(1, output)) as run:
            result = cm.evaluate_mutation(
                self.root,
                self.mutation("cf_explicit_kwargs_ignored", tests=cm.CF_TESTS),
            )
        run.assert_called_once()
        self.assertEqual(run.call_args.args[1], cm.CF_TESTS)
        self.assertEqual(result["status"], "killed")

        unrelated_events = (
            (
                "ERROR: test_independent (test_unrelated.Contract.test_independent)",
                "Traceback (most recent call last):\nRuntimeError: unrelated",
            ),
            (
                "FAIL: test_independent (test_unrelated.Contract.test_independent)",
                "Traceback (most recent call last):\nAssertionError: unrelated",
            ),
        )
        controls = (
            (
                "wrong mutation name",
                "cf_explicit_kwargs_ignored_other",
                cm.CF_TESTS,
                output,
            ),
            (
                "wrong test tuple",
                "cf_explicit_kwargs_ignored",
                cm.CF_TESTS[:-1],
                output,
            ),
            (
                "changed terminal exception",
                "cf_explicit_kwargs_ignored",
                cm.CF_TESTS,
                output.replace(
                    "TypeError: explore_what_if requires question= or both situation= and intervention=",
                    "ValueError: explore_what_if requires question= or both situation= and intervention=",
                ),
            ),
            (
                "changed implementation frame",
                "cf_explicit_kwargs_ignored",
                cm.CF_TESTS,
                output.replace(
                    "/core/cognitivo/counterfactual.py",
                    "/core/cognitivo/other.py",
                    1,
                ),
            ),
            (
                "event-count mismatch",
                "cf_explicit_kwargs_ignored",
                cm.CF_TESTS,
                output.replace("FAILED (errors=7)", "FAILED (errors=6)"),
            ),
        )
        for label, name, tests, candidate in controls:
            with self.subTest(control=label):
                self.assertEqual(
                    cm._classify_test_result(1, candidate, name, tests),
                    "inconclusive",
                )

        for event in unrelated_events:
            with self.subTest(control=event[0]):
                events_with_unrelated = (*events, event)
                failures = int(event[0].startswith("FAIL:"))
                summary = "errors=8, failures=1" if failures else "errors=8"
                candidate = self.completed_failure_output(
                    events_with_unrelated,
                    summary,
                    ran=47,
                )
                self.assertEqual(
                    cm._classify_test_result(
                        1,
                        candidate,
                        "cf_explicit_kwargs_ignored",
                        cm.CF_TESTS,
                    ),
                    "inconclusive",
                )


if __name__ == "__main__":
    unittest.main()
