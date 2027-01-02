"""Contrato do classificador genérico da mutação cognitiva.

Critérios C1–C7 e N1–N5 em
docs/agentes/CLASSIFICADOR_MUTACAO_GENERICO_PRE_REGISTRO_2026-12-10.md,
gravados antes deste arquivo e antes da correção. Não nomeia mutante dentro
do classificador: os nomes abaixo são do contrato, não da função que rotula.
"""

from __future__ import annotations

import ast
import hashlib
import inspect
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from hypothesis import given, settings
from hypothesis import strategies as st

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from test_cognitivo_mutation_parallel_contract import Project, synthetic_catalog  # noqa: E402
from tools import cognitivo_mutation as cm  # noqa: E402
from tools.targeted_mutation import COPY_IGNORE  # noqa: E402

# Pins após reancorar três mutantes MCTS para os pontos atuais de veto/cache.
IDENTITY_SHA256 = "832731ccd972dc62f4eaaf8c6a89ddaf2f46d5ed528323a4612e86a29ae73c2a"
REPLACEMENT_SHA256_EXCEPT_KWARGS = "d735b85be7d23d95e9108081629fd7838a9255ee389d0e40d23711c912a2992a"
# Hashes-base dos contratos alterados por regressões autorizadas nesta auditoria, inclusive extensões N9 documentadas.
PINNED_N9 = {
    "test_cognitivo_mutation_parallel_contract.py":
        "856106ddfd54430fc4d71ab05c9e6b6e0abfc58c6102c6d66e7bc7a073bd50c5",
    "test_ci_gate_shard_contract.py":
        "9ffa6a6cddebc57a55da41cdb8fb6bcd27b434f103baddbf9c8bf62955b1a2e1",
    "test_deferred_task_snapshot.py":
        "4da64c559161ba682822f23d48a93f63757032f9d5184a48a039705ca4e2c43f",
    "test_central_router_contract.py":
        "069b2afb54835f1acd8ee342ceb1ae92d1ff0931932a47bdfa5f53715af0921c",
    "test_router_budget_swarm_contract.py":
        "166fd23fc9d95b2b4974c9ff25f7d62af6c2df00eea86f08b4a6fbe4994ff863",
    "test_router_fail_closed_contract.py":
        "384127ffed2d6527e0d123a71760e0a92499397d53e6d64bb00f50734adbe40b",
    "test_router_review_addendum_contract.py":
        "0fef73722637a6d3c559bf210c0bbf4862901b4a882941c26c8ac69d2bc97458",
    "test_router_episodic_memory_bridge_contract.py":
        "6404446c75fe0fb31537cd4203268b56717e83659846353f1d2e1c2307e7f79d",
    "test_router_episodic_memory_bridge_e1_e6_red_contract.py":
        "0a5324cb32e88199310f32c963803127fea9456b035308f08f98eaa133c968c1",
    "test_counterfactual_contract.py":
        "afd20e55961724afc31ae67e93d1663fcf9fb5bf6475661ef8b864031d18f764",
    "test_counterfactual_dox_contract.py":
        "3a12a97b937220ce71a29f651d495f63da80379b1db0983293316704655188f8",
    "test_counterfactual_extraction_contract.py":
        "fb97b1f7cbb11fb49f28d09619979b0005c85dd5f2af17d037930d5a067f1e31",
    "test_counterfactual_planner_contract.py":
        "89453122449f6139f7438141d21a81f4db89d907c44fbc9ba05492788cb992fe",
    "test_counterfactual_plausibility_contract.py":
        "ce7b5a894dd19dc535cb9ba2a8f669153b24fcf2c5ce4a1cec2e2d84f6a14203",
    "test_decision_cycle_contract.py":
        "257984a78b6bad583d77bc64920b1c84f298ca6857d282ac973b01f2619c3395",
    "test_mcts_p1b_contract.py":
        "7d2450fc3a7b266ecc335c5dc0b4899c0a04f41eb69a3f44d94807a6675c3720",
    "test_mcts_compare_veto_contract.py":
        "59da9a5b334239be510276aae8c39236770512219a57562d5d7724633d90e026",
    "test_mcts_expected_reward_contract.py":
        "038d8cf15df183cc786871d318c73113483a8df1fe5881eb34644de0a6b0590b",
    "test_mcts_world_effects_contract.py":
        "196eb28bf8ad0d321112b2f845b25dedd420c2c217cbfa1e26ef26671bb4d982",
    "test_router_decision_cycle_bridge_contract.py":
        "3f0943afdc640b7d267f17b3aaa76d33ac4da0a5402721f6220277e72cc53533",
    "test_router_decision_cycle_bridge_red_contract.py":
        "29c798684be56339b3474662411685dbb1a54c3cc633ccdded6aadda73b2d290",
    "test_scm_counterfactual_second_review_contract.py":
        "636e1d6fed271bdae4f384c0278dbdec8a63b64137ae99ac184f3df11c205989",
    "test_scm_review_addendum_contract.py":
        "82ff96b1dff9e7e087b0c5cdbf0328adcb3afbca6f8a1dd8b16448ff557ddf8e",
    "test_state_stray_marker_contract.py":
        "da70f0584fb5c1761a80bcffdda1fdf33dba5ae490d54c23da643944cfab04d6",
    "test_veto_key_precedence_contract.py":
        "00a8b095ce63b389ff17edfabf3fe155d21b54278ffbad1b2ac68c26b7374aba",
    "test_veto_key_retired_mutants_contract.py":
        "ae485d47a66293ff536926a6fc96099f52846deeef688194c4ac85b0d042d6e7",
}

# Pins de EXISTING_TEST_SHA256 na base 10479ee. O checkout do CI é raso e não tem esse objeto.
BASELINE_N9 = {
    'test_action_effects_contract.py': 'ec91baf5e3e8b87101e03ec3b3e652142990118622f1301bd66a019f10e25369',
    'test_agent_instruction_versions_contract.py': '10807649e48bb1e065d7e646855c658b36492b13bd728deba9f3206da62e2c4f',
    'test_agent_pr79_composition_contract.py': 'a846c141e4ec7ade11d1eabe954f3605cdbd9405eb70cb06a9cf19a34ed56f8d',
    'test_agent_registry_contract.py': '8de446f2221522b164c77e68c1364852d3d1f74847270a93b5b985ffd3c50544',
    'test_agent_replay_contract.py': '9915064907c845052e8d71a2af9c0aa0359d8c4927fa8e30b04fc0f78beb499e',
    'test_analogical_reasoning_contract.py': '507eb52c41ac8b8be5896521819bd60730c9ce6ca81ee270008a739ca52b9cee',
    'test_artefatos_drift_contract.py': '29c7a7a3f2fe2befdb9060658b87763a96e17f0003a50c46b07f7aad4e7ed90d',
    'test_attention_contract.py': 'bf88fe8fefa6496e528f8fc9b907e00c679eb335561b4ade70912920f5bc7188',
    'test_attention_signal_contract.py': '6fc8ceafcb58a2ee21eeaec7274062d8bcb7ea417ad00ed154998246736b3699',
    'test_audit_atomic_restore_regression.py': '6dea2aafbefb158fa617e56d1d7d995eebc8e2c1aa27b1064becc5538832aed8',
    'test_capability_benchmark.py': '68e91904f72e4854eb08fcb9a4bded15c3aacb61c5d31b31c203a7f30012cccb',
    'test_causal_eval_contract.py': '1270486c93695efec70351c6c6ed3cbc395be69049be55b4bfd0dd3631a91a3d',
    'test_causal_extraction_contract.py': '4c74b94dab52980246caf9116ebef931cb1ad893673a1467de27c08ebceece49',
    'test_causal_world_model_extraction_contract.py': '84461bd94f2fa50ab40924b437410c870399defbfd791b3cd4f8cda4a94bf34d',
    'test_central_router_contract.py': '069b2afb54835f1acd8ee342ceb1ae92d1ff0931932a47bdfa5f53715af0921c',
    'test_ci_gate_shard_contract.py': '9ffa6a6cddebc57a55da41cdb8fb6bcd27b434f103baddbf9c8bf62955b1a2e1',
    'test_cognitivo_eval_cli_contract.py': '94476fcacf9b27ae1ace2b5b71e89de00c3284fa341429422dfd090baa5eb457',
    'test_cognitivo_mutation_parallel_contract.py': '856106ddfd54430fc4d71ab05c9e6b6e0abfc58c6102c6d66e7bc7a073bd50c5',
    'test_cognitivo_mutation_preflight_edges_contract.py': '834600135a863a1c80e268ccae12e2e005afc7fafb0922535dd3ba75e12bdd9b',
    'test_consensus_application_contract.py': '5936233a5f80ef3d249f15ff6fa52c957ba62f3371ebaab85421ef385ed0c744',
    'test_contextual_memory_contract.py': '8b18cbe6c9fbf9675524a2b0322f48b4176c945c4491872b556572ddb09edd98',
    'test_core_hygiene_contract.py': '3de0b0e1e1217b4fe8ea8093c77f6d829c83d89c088f89cd928c0da13573c4a6',
    'test_correction_claim_audit_contract.py': 'c1c79f4c3455e4b392b4146bdb3c720bb276460ff5b621c57e3d161dd960a865',
    'test_counterfactual_contract.py': 'afd20e55961724afc31ae67e93d1663fcf9fb5bf6475661ef8b864031d18f764',
    'test_counterfactual_dox_contract.py': '3a12a97b937220ce71a29f651d495f63da80379b1db0983293316704655188f8',
    'test_counterfactual_eval_contract.py': 'f3bf675d00d37268020f8ca6f41cf21b5b70556cd50eb6361eedadc7f716f86c',
    'test_counterfactual_extraction_contract.py': 'fb97b1f7cbb11fb49f28d09619979b0005c85dd5f2af17d037930d5a067f1e31',
    'test_counterfactual_gap3_contract.py': '900cb42861f82bde8497d39081b498c6d1521b4eb44667572ea333e419d5f1da',
    'test_counterfactual_gap4_contract.py': '70691d749f5c284dbbd55abdd6acdb2d72aab65638fda7bfb9da385075dc4548',
    'test_counterfactual_planner_contract.py': '89453122449f6139f7438141d21a81f4db89d907c44fbc9ba05492788cb992fe',
    'test_counterfactual_plausibility_contract.py': 'ce7b5a894dd19dc535cb9ba2a8f669153b24fcf2c5ce4a1cec2e2d84f6a14203',
    'test_decision_cycle_contract.py': '257984a78b6bad583d77bc64920b1c84f298ca6857d282ac973b01f2619c3395',
    'test_decision_cycle_review_contract.py': '6d58366ce537de2e6475b9775dc52d2e82b70fb6c75668a39b72a14bc5587760',
    'test_deferred_task_properties.py': '0ce69187dc0cb6d761bf3b19a5b35d85b162943cd3da8135d5ac17723abf79ec',
    'test_deferred_task_queue.py': '6aa2f184942d3a1aea4f8ae0ccdfa0a4b69d16e70be453b5763bcac4e9ec0bf5',
    'test_deferred_task_snapshot.py': '4da64c559161ba682822f23d48a93f63757032f9d5184a48a039705ca4e2c43f',
    'test_embedded_assert_audit.py': '81070f33b6035f2c6b4c19afaf99aaff9562f92330c8aaceef5b6ad7b34a74fa',
    'test_embedded_assert_line_contract.py': '0181c330f73e743720df53e325e1c2f33225a6c88c34d64f453ab88acf68e231',
    'test_emotional_memory_weighting_contract.py': '9ef14f7639a1b9b1162f5a1f9c8e037f728be31d13833591d554bc6e00bad92b',
    'test_episodic_future_thinking_contract.py': '0f9b3a42a1f16509a1e205775646797a2b4b75ae10bd9027ed5cf7c16792fc66',
    'test_episodic_like_literal_contract.py': '77ad72999806872d4c893f6a419d0635211a696747428e6145660778994c2c30',
    'test_episodic_memory_concurrency_contract.py': '147d5d3c5b48d8e618c66d62fe0b57c57ca57c283c7c08c67d3ecf50820ad8d7',
    'test_episodic_memory_extraction_contract.py': '19213f817fb1f3f5818dc344494cb980d8cb9a713904fcc951a15f7a19ba101d',
    'test_episodic_memory_search_limits_contract.py': '9688301c1c77472f611fc3ed10f8f321cc9118041871c1a3d3c8c235c1ef7dd3',
    'test_episodic_memory_statistics_contract.py': '939aea93b37e6404c6ecaf1ae1d313f9c8304b52651af4079cc13dc317869fad',
    'test_episodic_retrieval_contract.py': '8adf6c8ff9e2a67031ec96281b9e6c6a110cae4e940d4f998c4e1d32dc41fa41',
    'test_error_correction_contract.py': 'c8aa12089e92bfb3d37375a9f473b92a4847263c77cc64e3257a04604857c8ac',
    'test_evidence_omission_contract.py': '12f2f243c5dbcbac041cc9c831e2875c9d01430da1557a4adf757f69ae342629',
    'test_explicit_gap_contract.py': '09b6b9587692b2db94ce4b4c8a414cd7e29b439fee4d8cadd9a53a3019b4e512',
    'test_format_json_contract.py': '028edfe3c271df2ef403598a4c02f85a72a272a455c4ca1013d462d4f72037be',
    'test_futures_ranking_contract.py': 'ca89acfc0ac9df8e0e873830625bd740611344ce30397ba6d532eaa449fe2d9e',
    'test_global_workspace_contract.py': 'a84a139ef5b9d0903374794a87f0d1fd66bff702cb892aaca8b8e6975daf4bb3',
    'test_grok_individual_acceptance_contract.py': '33e138edafe2313bacaf2590136526b0ea63799d5bf9d08fb154dc73e38aebbf',
    'test_hardware_telemetry_contract.py': '81d15f84086cd0e65c18e1707acedd5dac27c78e41337f45db0b3c7e30c80961',
    'test_immutable_log_contract.py': 'c009e34c73a1169aadae4c360b6e45c38bd5a6e98e15d9e80717b28a24574f02',
    'test_implementation_gap_audit.py': '318832b486b731896e0b576068f05124a00d45e52f537ad0e91e617f4e9f3875',
    'test_implementation_gap_raise_class_contract.py': '3f41a6753dea606dd42296d515a20009ab5daf0ea48e6221ee778f34a196c344',
    'test_incremental_consolidate_contract.py': 'c0267c2f7070df57c79d690cfc8097e39d718c540b681cb3ec2f120a20c9bd81',
    'test_incremental_learner_contract.py': '5169ff598d6ea3b6dc2101e0e35121d931a021be13ca6524787c84f7a093a3d3',
    'test_integrated_manifest_duplicate_count_contract.py': '2ed613d9658a74b46f22bfd55f0e2f2b2ba4cb012fb722b1dab826b6ae32bed0',
    'test_integrated_suite_summary.py': 'a8c73b6b3c2ef60dc0cb36b39c9ad94f7f63b5cb3889884e3078bd7103a2f7a4',
    'test_integrated_summary_duplicates_contract.py': 'dca9b2403cbdcd8fb3065daa9832679e47521152bec83258f09e4979aa41d0f5',
    'test_integration_synergy_contract.py': '03a42f67104f468ded21e6046d68ec36c6f8e09fb8225651519ebf5c329cffe4',
    'test_jailbreak_detector_contract.py': '36632fa9caf7b67bad7e14f71bb66646bf2b53f7a7fb3110433d97596f0a0eb1',
    'test_knowledge_graph_contract.py': 'd716eee4fef33230fd497e21884b471b0240d49dfd0439668b3bb9dd3bf5ccfd',
    'test_knowledge_graph_endpoint_hops_contract.py': '37f73869676246d88ab19aeda926f6f932513adc221eee36d6f4b2e6ecde758a',
    'test_knowledge_graph_hops_contract.py': 'cd067c8184df852f1335923dba347428b867cc00db28c86a48b816b48ac90b89',
    'test_math_calculate_resource_limits.py': 'fe01fea8bbeea48398cc0e408c7f8e108d91ded5ade0e8fd39f68a46ec294615',
    'test_mcts_action_contract.py': '08904efd16f2988ccbd620bf74fa1b1f90ab261a656cc4e9f4710fb4e2a40089',
    'test_mcts_compare_veto_contract.py': '59da9a5b334239be510276aae8c39236770512219a57562d5d7724633d90e026',
    'test_mcts_expected_reward_contract.py': '038d8cf15df183cc786871d318c73113483a8df1fe5881eb34644de0a6b0590b',
    'test_mcts_p1b_contract.py': '7d2450fc3a7b266ecc335c5dc0b4899c0a04f41eb69a3f44d94807a6675c3720',
    'test_mcts_p1c_contract.py': '1ed5ae36905d6803d2dfde7c856254dc1d9daa7f63a1ca7ee2841423b2f5b363',
    'test_mcts_p1c_veto_key_errata_contract.py': 'b4f860c6f850de3de30047fb5eab0feb0f7c0d4f05eb98e63482e88631ca3fe4',
    'test_mcts_planner_extraction_contract.py': '9d33df751edc22423693050ed529035b6593e5cc9454ed0d400002509fac848c',
    'test_mcts_planner_input_contract.py': 'f8e0c10147bae56d7752f89579dc35d44a49f107a1a44141fd5b7e23f326e011',
    'test_mcts_planner_quality_contract.py': '55f21b4b2ddaf6030c282d87c06aa33307912132abf07360a96a9ff989dc4a21',
    'test_mcts_prompt_injection_contract.py': '7c739ebbc9ffccef8d332d23dc3f1f9deac21a4c0f4bc8f1104d6b011d0ba0de',
    'test_mcts_world_effects_contract.py': '196eb28bf8ad0d321112b2f845b25dedd420c2c217cbfa1e26ef26671bb4d982',
    'test_memory_sql_contract.py': '564ddec8e7c013d4981ee8c417c5330ce44542449696d66e6af64234afb0ca17',
    'test_mental_simulation_contract.py': 'e5e127c900c5410661317be4ddde085c52d31ff123027ce98cf8d81fa2472470',
    'test_mental_simulation_goal_credit.py': '796975b500a7c180d85a6096658833fb1ad32aa488f960729cbcd293f140b39a',
    'test_multimodal_backend_contract.py': '5d999c8e73e7e897cad9f3d46738b9e7717ab46a0fe580645824769887bf9a19',
    'test_pomdp_belief_filter_contract.py': '9ad31203f03abbfe8b650e56b86272a7f49808cbcc2c6c17bec1b11d498ee095',
    'test_pomdp_benchmark_v2.py': '19dfd8c4edcf990a3df2d8c9598035eb045439e1ab35f170d5d810af2c0d3d6f',
    'test_predictive_coding_extraction_contract.py': '6d9814fd50779986e7448c29ac0c3fa30bfdd0255ec9d68855c3c5b3e7988454',
    'test_predictive_learning_contract.py': '02406c9bec67f5a2d41f004ca2d4e7780fb8dbb4b043d6758f5cba12da412040',
    'test_python_compatibility_gate_contract.py': '389881aa4ec4ad8762644f734c58ebe8644cf72619c288dfd9429eb913a7ba4b',
    'test_reality_audit.py': '10bb2ab8ac861d309bf9bf9a93a4e3b815cf7ae788ca477cd243bb0187985c36',
    'test_reality_audit_cognitivo_contract.py': 'c38373b0324832af2d05103264dd05d29c64bc4c9f3bb667b771df673a9861c3',
    'test_recovery_diagnostics_contract.py': 'edbc03394723bcd7f4c889e36d20989b3dfe91a73a92f3159b63a93815cfc463',
    'test_red_pr156_veto_names.py': '8afd23a10bc5a3600b57cbbc7e33923d1f0e0bc164b36eb540437e18cdc71fb0',
    'test_red_pr157_pearl.py': '3ebf8ef920f0a8288d92bf20983597c1f0ffa406bfe4ad9815dcbfddc5acfb4c',
    'test_reminiscence_bump_contract.py': '0219481263fb08ecfeac0a729bacf437aa3fa2c3064dc0011b519205f23f0ac4',
    'test_router_budget_swarm_contract.py': '166fd23fc9d95b2b4974c9ff25f7d62af6c2df00eea86f08b4a6fbe4994ff863',
    'test_router_decision_cycle_bridge_contract.py': '3f0943afdc640b7d267f17b3aaa76d33ac4da0a5402721f6220277e72cc53533',
    'test_router_decision_cycle_bridge_red_contract.py': '29c798684be56339b3474662411685dbb1a54c3cc633ccdded6aadda73b2d290',
    'test_router_episodic_memory_bridge_contract.py': '6404446c75fe0fb31537cd4203268b56717e83659846353f1d2e1c2307e7f79d',
    'test_router_episodic_memory_bridge_e1_e6_red_contract.py': '0a5324cb32e88199310f32c963803127fea9456b035308f08f98eaa133c968c1',
    'test_router_fail_closed_contract.py': '384127ffed2d6527e0d123a71760e0a92499397d53e6d64bb00f50734adbe40b',
    'test_router_review_addendum_contract.py': '0fef73722637a6d3c559bf210c0bbf4862901b4a882941c26c8ac69d2bc97458',
    'test_scm_counterfactual_contract.py': '383978b45445145a00a33204ccdf05e86c956b09cad878b102e3695bee8fd099',
    'test_scm_counterfactual_review_contract.py': '878dd1a9252e6d9d77c6093f67bd95a35121000e9ec865c94ace2f80853ac0ee',
    'test_scm_counterfactual_second_review_contract.py': '636e1d6fed271bdae4f384c0278dbdec8a63b64137ae99ac184f3df11c205989',
    'test_scm_exact_str_contract.py': '08a58a62dd309cd56e9d500ee5f35ca5b82b6c7f7e1162a76e976b307e8561b8',
    'test_scm_intervention_contract.py': '8e9be97c0a4f1a7ae7a4bb875573249b70b679fbc104b431c95bf2eabd20e943',
    'test_scm_outside_table_contract.py': '35a9c67e95ab1bcebd62a726647b959639b5567f63ba6d37a4693cc8716df52c',
    'test_scm_review_addendum_contract.py': '82ff96b1dff9e7e087b0c5cdbf0328adcb3afbca6f8a1dd8b16448ff557ddf8e',
    'test_scm_schema_contract.py': 'dd2430cc6437f34f513063f37244920792bd0ef24da43b9b08f79eb5d9dfd943',
    'test_security_triage.py': 'ea6cb6e859fd78d927851502e0c560903bc6cae4d5a14dcc3ca7ec3c5b117001',
    'test_security_triage_line_contract.py': '79c6879a7cf77f091c8c85f08ccb47411be90105ff28caa152a22740b7fe0e8b',
    'test_semantic_networks_contract.py': 'e02ec2f214207db9510adab1f3c423abd00a98930ba7bbb27c8cd7ca62cb0e5e',
    'test_semantic_networks_followup_contract.py': '43340224c8c791bf74275e8c82cb97e54ff6aed483764f7219fe053e38990e23',
    'test_semantic_networks_sn3b_sn4b_contract.py': '8bac29e91ffb19a642bc5fc7d5679f8669fadee61a2059548002898b76ead0c9',
    'test_sensorimotor_multimodal_contract.py': 'b8ccd5e6e86d187a64d7ac0cab3558c3d0356ba02ef0c757280314894aed291e',
    'test_shadow_clone_reintegration_contract.py': '1872f624b2bd74f3fea86b702c24ec04221916d2627694bfdc4b6a09c93caeb7',
    'test_snapshot_depth_atomicity_contract.py': '9ed1f6c13546e365e351d0aa664a8afe43c0c24d8471a482728a1eda44267f3a',
    'test_state_consistency_audit.py': '7fa0b203cb53e33ea56af84392d3f055e06b9a29a5f0485e04727aafb8bf6e0f',
    'test_state_counter_sentinel_contract.py': 'fcb36197b9ae6900f568a0a338f46aecfecd65506a8e20bdbdbc226ba6d1a95b',
    'test_state_manifest.py': 'b91bdcaa050f94972f5b29a938852c3b8f2b8d2ffc2a0e75a0182e8b6ca1aa54',
    'test_state_stray_marker_contract.py': 'da70f0584fb5c1761a80bcffdda1fdf33dba5ae490d54c23da643944cfab04d6',
    'test_swarm_statistics_contract.py': '714514de77f1b6fdfb4c3ba9a3997e11857add234383bc693689766e6a7fc162',
    'test_system_health_diagnostics_contract.py': '7bdf2e48c955321c2c9ce529e4b69dce6d3b2cff1166f638d4e1c66ba6777967',
    'test_system_health_diagnostics_extraction_contract.py': '840624e73076e9f06b81eb081294b9302657394151bedfe0bab8cc9b690f0a27',
    'test_temporal_facts_contract.py': '7333b5eb57c49b0ccfa80b2beb8dce664200aea061f46a6d5983722ac49279fc',
    'test_temporal_graph_integration_contract.py': 'e9f0ebca1ee6b4d6cabb4ea4e355e2b474faac906ec23bf44ae200c370950bd0',
    'test_temporal_head_hash_concurrency_contract.py': '2e6cd6f43a7c12ec763076474e11f755c28aadafee1177cd401da6692b400ef9',
    'test_temporal_reasoning_contract.py': '30108793e5522acc8e272c4e465978498fb6e74d20c59eb26f032847ddaf29d5',
    'test_temporal_snapshot_cut_validation_contract.py': 'bd8b3f04a9b1c5a19b48e31b5ac2a931415bd014274ea99da5600f5295cbcca3',
    'test_test_summary.py': 'ceebf825b3b9a4b4950f84bf22550523e643a4e0b78fdc1c1556c60a1e8ad3bb',
    'test_timeout_margin_contract.py': 'dff35e6b44aedf32410280ebae2504163135e6719378c121d34d7aec0fc92db1',
    'test_tool_cache_hit_contract.py': '76eea335499c35c2c310a280e78a9221d7e721f6b88115daaca6801a9cf0716c',
    'test_tool_cache_key_contract.py': '421a9ac84afd0bad7838d50fb548302bf8c978c6fd337be9044e771bccb3362f',
    'test_tool_cache_snapshot_contract.py': 'f4899666cf0cabb94e6f77e5512b1897c1030cd568b313bdacc9ac9845270168',
    'test_tool_cache_store_contract.py': '2674082c21267c0b4351fb52e45e1d27fc85ee3703bdd9d0de7948378553115e',
    'test_tool_definition_contract.py': '1e9b506714d4ed8018c6f7024733726fc66040254313ed4f961a8e29bc910cdb',
    'test_tool_parameter_contract.py': '6bd6621051becc679e1ad7c36916305114c08080bfe5d91328feb665cbfd49d0',
    'test_tool_permission_failclosed_contract.py': '01c79328d0eeee83cdafab1c8620932007b051b16470b5c0841c2a99880bba5a',
    'test_transfer_mapping_contract.py': 'b0fa6d0e27c309014a82582998332782ef7434ea61cb890f0aea0c49192c2917',
    'test_veto_key_precedence_contract.py': '00a8b095ce63b389ff17edfabf3fe155d21b54278ffbad1b2ac68c26b7374aba',
    'test_veto_key_retired_mutants_contract.py': 'ae485d47a66293ff536926a6fc96099f52846deeef688194c4ac85b0d042d6e7',
    'test_vita_audit_bounds_contract.py': 'f4f9ba454408f5a2079500438576f6c3611e9363556286a69b4ea358a5456563',
    'test_vita_audit_concurrency_contract.py': 'b5b52a4d8b136589cf75602d55e1479847a9386da212c04db7ede3f827355e35',
    'test_vita_audit_cross_connection_contract.py': 'b97db3b16982da35a241335684a19cf39eef1e51e2e7a033d23680cb9669f6f8',
    'test_vita_telemetry_counter_contract.py': '96e4c38cbb814a433f3e5eb5cacdb6356bbe8b6d99be8c3b3a7c22f51908ab96',
    'test_vram_defense_guard.py': 'a0330b8c008eb2ca458f83be0d6a412fd8204795d90581211251469287180672',
    'test_working_memory_contract.py': 'b11a89af1d2bac48b9fc5e277cdf34bbbc8aa9f830dbb4713df68e13b1043045',
}

KWARGS_MUTANT = "cf_explicit_kwargs_ignored"
FALSE_KILLS = (
    (
        "cm_stats_dimensions_dropped",
        "test_contextual_memory_contract.ContextualMemoryExtractionContractTests"
        ".test_pre_registered_checks_match_the_frozen_fingerprint",
    ),
    (
        "sn_stats_avg_floor_two",
        "test_semantic_networks_contract.SemanticNetworksExtractionContractTests"
        ".test_pre_registered_checks_match_the_frozen_fingerprint",
    ),
    (
        "sn_stats_avg_only_active",
        "test_semantic_networks_contract.SemanticNetworksExtractionContractTests"
        ".test_pre_registered_checks_match_the_frozen_fingerprint",
    ),
    (
        "tr_stats_relations_zero",
        "test_temporal_reasoning_contract.TemporalReasoningExtractionContractTests"
        ".test_pre_registered_checks_match_the_frozen_fingerprint",
    ),
)
_RAN_LINE = re.compile(r"^Ran ([0-9]+) tests? in [0-9.]+s$", re.M)
_FAILED_LINE = re.compile(r"^FAILED \(([^)\n]*)\)$", re.M)
_OK_LINE = re.compile(r"^OK(?: \([^)\n]*\))?$", re.M)
_BAR_ALPHABET = list("abcFAIL:=() \n-_x.")


def _block(kind: str, title: str, body: str) -> str:
    return f"{'=' * 70}\n{kind}: {title}\n{'-' * 70}\n{body.rstrip(chr(10))}\n"


def _report(blocks: list[str], *, ran: str, footer: str, banner: str = "") -> str:
    text = "".join(blocks)
    text += f"{'-' * 70}\n{ran}\n\n{footer}\n"
    return text + banner


def _behavior_report(banner: str = "") -> str:
    return _report(
        [_block("FAIL", "test_f (test_mod.T.test_f)", "AssertionError: 1 != 2")],
        ran="Ran 1 test in 0.001s",
        footer="FAILED (failures=1)",
        banner=banner,
    )


def _extractor_block() -> str:
    body = (
        'Traceback (most recent call last):\n'
        '  File "test_contextual_memory_contract.py", line 70, in _checks\n'
        "    eval_contextual_memory()\n"
        '  File "tools/cognitivo_eval.py", line 5101, in contextual_memory_source_text\n'
        "    end = src.index(end_marker)\n"
        "ValueError: substring not found\n"
    )
    return _block("ERROR", "test_fingerprint (test_mod.T.test_fingerprint)", body)


def _load_block() -> str:
    body = (
        "Traceback (most recent call last):\n"
        '  File "unittest/loader.py", line 162, in loadTestsFromName\n'
        "ImportError: Failed to import test module: test_mod\n"
        "SyntaxError: invalid syntax\n"
    )
    return _block("ERROR", "test_mod (unittest.loader._FailedTest.test_mod)", body)


def _identity_blob(mutations) -> str:
    return "\n".join(
        f"{m.name}\0{m.target}\0{m.needle}\0{','.join(m.tests)}" for m in mutations
    )


def _replacement_blob(mutations) -> str:
    return "\n".join(
        f"{m.name}\0{'' if m.name == KWARGS_MUTANT else m.replacement}" for m in mutations
    )


def _pins(text: str) -> dict:
    tree = ast.parse(text)
    for node in tree.body:
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id == "EXISTING_TEST_SHA256":
                    return ast.literal_eval(node.value)
    raise AssertionError("EXISTING_TEST_SHA256 ausente")


def _banner_keeps_single_summary(banner: str) -> bool:
    for line in banner.splitlines():
        if _RAN_LINE.match(line) or _FAILED_LINE.match(line) or _OK_LINE.match(line):
            return False
    return True


class ClassifierRules(unittest.TestCase):
    def classify(self, code, output):
        fn = getattr(cm, "classify_result", None)
        self.assertTrue(callable(fn), "classify_result ausente")
        return fn(code, output)

    def test_c2_behavior_is_killed_with_banner_after_summary(self):
        banner = (
            "⚠️  psutil not available - install for system monitoring\n"
            "⚠️  FAISS/SentenceTransformers not available - using keyword fallback\n"
            f"{'=' * 70}\nFAIL: not-a-unittest-event\nthis banner is after the summary\n"
        )
        output = _behavior_report(banner)
        self.assertEqual(self.classify(1, output), "killed")
        self.assertIn("Ran 1 test in 0.001s", output)
        self.assertGreater(output.index(banner), output.index("FAILED (failures=1)"))

    def test_c3_extractor_only_is_harness_failure_and_mixed_is_killed(self):
        only = _report(
            [_extractor_block()],
            ran="Ran 1 test in 0.002s",
            footer="FAILED (errors=1)",
        )
        self.assertEqual(self.classify(1, only), "harness_failure")
        mixed = _report(
            [
                _block("FAIL", "test_f (test_mod.T.test_f)", "AssertionError: nope"),
                _extractor_block(),
            ],
            ran="Ran 2 tests in 0.003s",
            footer="FAILED (failures=1, errors=1)",
        )
        self.assertEqual(self.classify(1, mixed), "killed")
        other_file = _report(
            [_block(
                "ERROR",
                "test_f (test_mod.T.test_f)",
                '  File "core/cognitivo/contextual_memory.py", line 4, in stats\n'
                "ValueError: substring not found\n",
            )],
            ran="Ran 1 test in 0.001s",
            footer="FAILED (errors=1)",
        )
        self.assertEqual(self.classify(1, other_file), "killed")

    def test_c4_timeout_missing_duplicate_divergent_and_load_are_inconclusive(self):
        killed = _behavior_report()
        self.assertEqual(self.classify(124, killed), "inconclusive")
        self.assertEqual(self.classify(1, "SyntaxError: invalid syntax\n"), "inconclusive")
        duplicated = killed + "\n" + killed
        self.assertEqual(self.classify(1, duplicated), "inconclusive")
        divergent = _report(
            [_block("FAIL", "test_f (test_mod.T.test_f)", "AssertionError: 1 != 2")],
            ran="Ran 2 tests in 0.001s",
            footer="FAILED (failures=2)",
        )
        self.assertEqual(self.classify(1, divergent), "inconclusive")
        load_only = _report(
            [_load_block()],
            ran="Ran 1 test in 0.001s",
            footer="FAILED (errors=1)",
        )
        self.assertEqual(self.classify(1, load_only), "inconclusive")
        mixed_load = _report(
            [_load_block(), _extractor_block()],
            ran="Ran 2 tests in 0.001s",
            footer="FAILED (errors=2)",
        )
        self.assertEqual(self.classify(1, mixed_load), "inconclusive")
        expected_only = _report(
            [],
            ran="Ran 1 test in 0.001s",
            footer="FAILED (expected failures=1)",
        )
        self.assertEqual(self.classify(1, expected_only), "inconclusive")

    def test_c5_ok_is_survived_and_rc_zero_without_ok_is_not(self):
        ok = f"{'-' * 70}\nRan 3 tests in 0.010s\n\nOK\n"
        self.assertEqual(self.classify(0, ok), "survived")
        skipped = f"{'-' * 70}\nRan 3 tests in 0.010s\n\nOK (skipped=2)\n"
        self.assertEqual(self.classify(0, skipped), "survived")
        self.assertEqual(self.classify(0, f"{'-' * 70}\nRan 1 test in 0.001s\n"), "inconclusive")
        self.assertEqual(self.classify(0, _behavior_report()), "inconclusive")
        self.assertEqual(self.classify(2, _behavior_report()), "inconclusive")

    def test_invalid_types_are_inconclusive(self):
        killed = _behavior_report()
        self.assertEqual(self.classify(True, killed), "inconclusive")
        self.assertEqual(self.classify(False, "OK"), "inconclusive")
        self.assertEqual(self.classify(1.0, killed), "inconclusive")
        self.assertEqual(self.classify(float("nan"), killed), "inconclusive")
        self.assertEqual(self.classify(float("inf"), killed), "inconclusive")
        self.assertEqual(self.classify(-1, killed), "inconclusive")
        self.assertEqual(self.classify(1, None), "inconclusive")
        self.assertEqual(self.classify(1, b"FAILED"), "inconclusive")
        self.assertEqual(self.classify("1", killed), "inconclusive")

    @given(st.text(alphabet=_BAR_ALPHABET, max_size=160))
    @settings(max_examples=40, deadline=None)
    def test_banner_without_a_second_summary_stays_killed(self, banner):
        if not _banner_keeps_single_summary(banner):
            return
        self.assertEqual(self.classify(1, _behavior_report(banner)), "killed")


class CatalogAndPins(unittest.TestCase):
    def classify(self, code, output):
        fn = getattr(cm, "classify_result", None)
        self.assertTrue(callable(fn), "classify_result ausente")
        return fn(code, output)

    def _run(self, mutation, tests, workdir: Path) -> tuple[int, str]:
        target = workdir / mutation.target
        original = target.read_text(encoding="utf-8")
        self.assertEqual(original.count(mutation.needle), 1, mutation.name)
        target.write_text(original.replace(mutation.needle, cm.applied_replacement(mutation), 1), encoding="utf-8")
        try:
            env = {**os.environ, "PYTHONPATH": str(workdir), "PYTHONDONTWRITEBYTECODE": "1"}
            completed = subprocess.run(
                [sys.executable, "-m", "unittest", *tests],
                cwd=workdir,
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                timeout=180,
            )
        finally:
            target.write_text(original, encoding="utf-8")
        return completed.returncode, completed.stdout

    def test_c1_four_false_kills_die_by_assertion_not_extractor_crash(self):
        by_name = {m.name: m for m in cm.MUTATIONS}
        with tempfile.TemporaryDirectory(prefix="cm-c1-") as tmp:
            workdir = Path(tmp) / "repo"
            shutil.copytree(ROOT, workdir, ignore=COPY_IGNORE)
            for name, test in FALSE_KILLS:
                with self.subTest(name=name):
                    code, output = self._run(by_name[name], (test,), workdir)
                    self.assertNotIn("ValueError: substring not found", output)
                    self.assertIn("AssertionError", output)
                    self.assertEqual(self.classify(code, output), "killed")

    def test_c6_explicit_kwargs_compiles_and_dies_by_behavior(self):
        mutation = next(m for m in cm.MUTATIONS if m.name == KWARGS_MUTANT)
        self.assertNotIn("#", mutation.replacement)
        source = (ROOT / mutation.target).read_text(encoding="utf-8")
        mutated = source.replace(mutation.needle, mutation.replacement, 1)
        try:
            compile(mutated, mutation.target, "exec")
        except SyntaxError as exc:
            self.fail(f"SyntaxError: {exc}")
        with tempfile.TemporaryDirectory(prefix="cm-c6-") as tmp:
            workdir = Path(tmp) / "repo"
            shutil.copytree(ROOT, workdir, ignore=COPY_IGNORE)
            code, output = self._run(mutation, mutation.tests, workdir)
        self.assertNotIn("SyntaxError: invalid syntax", output)
        self.assertEqual(self.classify(code, output), "killed")

    def test_c7_every_catalog_mutant_compiles(self):
        for mutation in cm.MUTATIONS:
            source = (ROOT / mutation.target).read_text(encoding="utf-8")
            mutated = source.replace(mutation.needle, cm.applied_replacement(mutation), 1)
            with self.subTest(name=mutation.name):
                compile(mutated, str(ROOT / mutation.target), "exec")

    def test_n1_catalog_identity_and_other_replacements_stay(self):
        self.assertEqual(len(cm.MUTATIONS), 1149)
        self.assertEqual(len({m.name for m in cm.MUTATIONS}), 1149)
        self.assertEqual(
            hashlib.sha256(_identity_blob(cm.MUTATIONS).encode()).hexdigest(),
            IDENTITY_SHA256,
        )
        self.assertEqual(
            hashlib.sha256(_replacement_blob(cm.MUTATIONS).encode()).hexdigest(),
            REPLACEMENT_SHA256_EXCEPT_KWARGS,
        )

    def test_n2_only_authorized_n9_pins_change(self):
        old_pins = BASELINE_N9
        new_pins = _pins((ROOT / "test_episodic_b2b_open_current_contract.py").read_text(encoding="utf-8"))
        self.assertEqual(set(old_pins), set(new_pins))
        changed = {key for key in old_pins if old_pins[key] != new_pins[key]}
        self.assertEqual(changed, set(PINNED_N9))
        for name, old_hash in PINNED_N9.items():
            self.assertEqual(old_pins[name], old_hash)
            current = hashlib.sha256((ROOT / name).read_bytes()).hexdigest()
            self.assertEqual(new_pins[name], current)
            self.assertNotEqual(current, old_hash)

    def test_n5_classifier_has_no_mutant_name_hash_or_python_path(self):
        blobs = []
        for name in ("classify_result", "_failure_events", "_event_kind", "run_tests_full"):
            fn = getattr(cm, name, None)
            self.assertTrue(callable(fn), name)
            blobs.append(inspect.getsource(fn))
        source = "\n".join(blobs)
        for mutation in cm.MUTATIONS:
            self.assertNotIn(mutation.name, source)
        self.assertIsNone(re.search(r"\b[0-9a-f]{64}\b", source))
        for forbidden in ("python3.11", "python3.13", "/usr/bin/python", "cpython"):
            self.assertNotIn(forbidden, source)
        self.assertNotIn("sys.executable =", source)


class SummaryAndExtractor(unittest.TestCase):
    def test_summary_grows_harness_and_inconclusive_and_all_killed_exits_0(self):
        catalog = [m for m in synthetic_catalog() if m.name == "kills-f"]
        with Project() as project:
            report = project.root / "report.json"
            code = cm.main(["--jobs", "1"], mutations=catalog, root=project.root, report=report)
            data = json.loads(report.read_text(encoding="utf-8"))
        self.assertEqual(code, 0)
        self.assertEqual(
            data["summary"],
            {
                "declared": 1,
                "killed": 1,
                "survived": 0,
                "not_applied": 0,
                "harness_failure": 0,
                "inconclusive": 0,
            },
        )

    def test_timeout_through_the_cognitive_runner_is_inconclusive(self):
        if not hasattr(cm, "subprocess"):
            self.fail("saída integral ausente: timeout ainda conta como killed")
        with Project() as project, mock.patch(
            "tools.cognitivo_mutation.subprocess.run",
            side_effect=subprocess.TimeoutExpired("x", 1),
        ):
            result = cm.evaluate_mutation(project.root, synthetic_catalog()[0])
        self.assertEqual((result["status"], result["exit_code"]), ("inconclusive", 124))

    def test_public_source_text_still_raises_without_the_end_marker(self):
        from tools import cognitivo_eval

        cases = (
            (cognitivo_eval.contextual_memory_source_text, cognitivo_eval._CM_MARKER),
            (cognitivo_eval.semantic_networks_source_text, cognitivo_eval._SN_MARKER),
            (cognitivo_eval.temporal_reasoning_source_text, cognitivo_eval._TR_MARKER),
        )
        for fn, marker in cases:
            with self.subTest(fn=fn.__name__):
                with self.assertRaises(ValueError):
                    fn("nothing here")
                with self.assertRaises(ValueError):
                    fn("x\n" + marker + "\nno end")

    def test_sha_path_matches_the_public_slice_and_falls_back_to_eof(self):
        from tools import cognitivo_eval

        fn = getattr(cognitivo_eval, "_fingerprint_source_text", None)
        self.assertTrue(callable(fn), "fallback EOF ausente no caminho de SHA")
        samples = (
            (
                cognitivo_eval.contextual_memory_source_text,
                cognitivo_eval._contextual_memory_source_sha,
                "core/cognitivo/contextual_memory.py",
                cognitivo_eval._CM_MARKER,
                cognitivo_eval._CM_END,
            ),
            (
                cognitivo_eval.semantic_networks_source_text,
                cognitivo_eval._semantic_networks_source_sha,
                "core/cognitivo/semantic_networks.py",
                cognitivo_eval._SN_MARKER,
                cognitivo_eval._SN_END,
            ),
            (
                cognitivo_eval.temporal_reasoning_source_text,
                cognitivo_eval._temporal_reasoning_source_sha,
                "core/cognitivo/temporal_reasoning.py",
                cognitivo_eval._TR_MARKER,
                cognitivo_eval._TR_END,
            ),
        )
        for public, sha, path, marker, end in samples:
            with self.subTest(path=path):
                text = (ROOT / path).read_text(encoding="utf-8")
                self.assertEqual(fn(text, marker, end), public(text))
                self.assertEqual(
                    sha(),
                    hashlib.sha256(public(text).encode()).hexdigest(),
                )
                present = "prefix\n" + marker + "\nmiddle\n" + end + "\nafter\n"
                self.assertEqual(fn(present, marker, end), public(present))
                missing = "prefix\n" + marker + "\nmiddle without end\n"
                with self.assertRaises(ValueError):
                    public(missing)
                got = fn(missing, marker, end)
                self.assertIn(marker, got)
                self.assertIn("middle without end", got)
                self.assertNotIn(end, got)
                with self.assertRaises(ValueError):
                    fn("no marker at all", marker, end)


if __name__ == "__main__":
    unittest.main()
