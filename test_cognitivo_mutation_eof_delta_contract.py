"""Regressions for mutation classifications affected by the EOF fingerprint fix."""

from __future__ import annotations

import hashlib
import json
import re
import unittest
from pathlib import Path

from tools import cognitivo_mutation as cm
from test_cognitivo_mutation_classification_contract import (
    EXACT_MUTATION_LOG_FIXTURES,
    EXACT_MUTATION_TESTS,
)


_ASSERTION_CASES = {
    "cm_stats_dimensions_dropped": (
        ("test_contextual_memory_contract.py",),
        26,
        (
            "FAIL: test_pre_registered_checks_match_the_frozen_fingerprint "
            "(test_contextual_memory_contract.ContextualMemoryExtractionContractTests."
            "test_pre_registered_checks_match_the_frozen_fingerprint) (cid='CM1')",
            "FAIL: test_pre_registered_checks_match_the_frozen_fingerprint "
            "(test_contextual_memory_contract.ContextualMemoryExtractionContractTests."
            "test_pre_registered_checks_match_the_frozen_fingerprint) (cid='CM5')",
            "FAIL: test_pre_registered_checks_match_the_frozen_fingerprint "
            "(test_contextual_memory_contract.ContextualMemoryExtractionContractTests."
            "test_pre_registered_checks_match_the_frozen_fingerprint) (cid='CM6')",
            "FAIL: test_pre_registered_checks_match_the_frozen_fingerprint "
            "(test_contextual_memory_contract.ContextualMemoryExtractionContractTests."
            "test_pre_registered_checks_match_the_frozen_fingerprint) (cid='CM9')",
            "FAIL: test_pre_registered_checks_match_the_frozen_fingerprint "
            "(test_contextual_memory_contract.ContextualMemoryExtractionContractTests."
            "test_pre_registered_checks_match_the_frozen_fingerprint)",
            "FAIL: test_cli_passes_and_exits_0 "
            "(test_contextual_memory_contract.ContextualMemoryHarnessNegativeContractTests."
            "test_cli_passes_and_exits_0)",
            "FAIL: test_cm9_guard_and_frozen_digests_fail_closed "
            "(test_contextual_memory_contract.ContextualMemoryHarnessNegativeContractTests."
            "test_cm9_guard_and_frozen_digests_fail_closed)",
        ),
    ),
    "sn_stats_avg_floor_two": (
        ("test_semantic_networks_contract.py",),
        18,
        (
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
        ),
    ),
    "sn_stats_avg_only_active": (
        ("test_semantic_networks_contract.py",),
        18,
        (
            "FAIL: test_pre_registered_checks_match_the_frozen_fingerprint "
            "(test_semantic_networks_contract.SemanticNetworksExtractionContractTests."
            "test_pre_registered_checks_match_the_frozen_fingerprint) (cid='SN1')",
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
        ),
    ),
    "tr_stats_relations_zero": (
        ("test_temporal_reasoning_contract.py",),
        19,
        (
            "FAIL: test_pre_registered_checks_match_the_frozen_fingerprint "
            "(test_temporal_reasoning_contract.TemporalReasoningExtractionContractTests."
            "test_pre_registered_checks_match_the_frozen_fingerprint) (cid='TR1')",
            "FAIL: test_pre_registered_checks_match_the_frozen_fingerprint "
            "(test_temporal_reasoning_contract.TemporalReasoningExtractionContractTests."
            "test_pre_registered_checks_match_the_frozen_fingerprint) (cid='TR4')",
            "FAIL: test_pre_registered_checks_match_the_frozen_fingerprint "
            "(test_temporal_reasoning_contract.TemporalReasoningExtractionContractTests."
            "test_pre_registered_checks_match_the_frozen_fingerprint) (cid='TR6')",
            "FAIL: test_pre_registered_checks_match_the_frozen_fingerprint "
            "(test_temporal_reasoning_contract.TemporalReasoningExtractionContractTests."
            "test_pre_registered_checks_match_the_frozen_fingerprint)",
            "FAIL: test_cli_passes_and_exits_0 "
            "(test_temporal_reasoning_contract.TemporalReasoningHarnessNegativeContractTests."
            "test_cli_passes_and_exits_0)",
            "FAIL: test_wrong_golden_fails_tr6_and_exits_1 "
            "(test_temporal_reasoning_contract.TemporalReasoningHarnessNegativeContractTests."
            "test_wrong_golden_fails_tr6_and_exits_1)",
        ),
    ),
}

_FIXTURE_PATH = Path(__file__).with_name(
    "test_cognitivo_mutation_eof_assertion_fixtures.json"
)
_FIXTURE_DATA = json.loads(_FIXTURE_PATH.read_text(encoding="utf-8"))
_FIXTURE_EVENTS = {
    (event["mutation"], event["event"], event["case_id"]): event
    for event in _FIXTURE_DATA["events"]
}
_EOF_HASH_MESSAGE = re.compile(r"'([0-9a-f]{64})' != '([0-9a-f]{64})'")


# Exact source-line movements caused by the already-published fingerprint
# helper/wrapper insertion. These are a narrow secondary digest, not a general
# normalization of traceback line numbers.
_CURRENT_EVAL_FRAME_LINES = {
    "ms_stats_cache_count_dropped": {7748: 7765},
    "ew_stats_weighted_dropped": {
        6018: 6031,
        6025: 6038,
        6056: 6069,
        7748: 7765,
    },
    "ew_monolith_stops_reexporting": {
        5804: 5817,
        5947: 5960,
        6055: 6068,
        7748: 7765,
    },
    "sn_monolith_stops_reexporting": {
        6939: 6952,
        6991: 7004,
        7051: 7066,
        7748: 7765,
    },
}
_CURRENT_EVAL_FRAME_DIGESTS = {
    "ms_stats_cache_count_dropped": "d967546a82dad4d6c1c94abfda624aa14e9eb8ede3f5706b817d2fa645385101",
    "ew_stats_weighted_dropped": "0137d855fdfe1f7cd7e57fd807746789cb3af7c314117a2e7e41576a24bc21a9",
    "ew_monolith_stops_reexporting": "b26a831545e0888be95a07c3dd583c09bbaae9a753353471f91bf6741b5de1fc",
    "sn_monolith_stops_reexporting": "4d30381f5550eab2d79848d8f2fa4c3b0ec730a3648a2d505b137b8c7cbbba12",
}
_EVAL_FRAME = re.compile(
    r'(?m)(?P<prefix>  File "[^"\r\n]*/tools/cognitivo_eval\.py", line )'
    r"(?P<line>[0-9]+)(?P<suffix>, in [^\r\n]+)"
)


def _fixture_event(name: str, header: str) -> dict:
    event_name = header[len("FAIL: ") :].split(" (", 1)[0]
    case_match = re.search(r" \(cid='([^']+)'\)$", header)
    case_id = case_match.group(1) if case_match else None
    return _FIXTURE_EVENTS[(name, event_name, case_id)]


def _assertion_log(name: str, headers: tuple[str, ...], ran: int) -> str:
    blocks = []
    for header in headers:
        fixture = _fixture_event(name, header)
        details = f"AssertionError: {fixture['assertion_message']}\n"
        if fixture["tail_lines"]:
            details += "\n".join(fixture["tail_lines"]) + "\n"
        blocks.append(
            f"{header}\n"
            "Traceback (most recent call last):\n"
            '  File "/tmp/tree/test_contract.py", line 17, in test_contract\n'
            "    self.assertEqual(actual, expected)\n"
            + details
            + "----------------------------------------------------------------------\n"
        )
    return (
        "".join(blocks)
        + f"Ran {ran} tests in 0.001s\n\nFAILED (failures={len(headers)})\n"
    )


def _rewrite_first_assertion(output: str, rewrite) -> str:
    updated, count = re.subn(
        r"(?m)^(AssertionError: [^\r\n]*)$",
        lambda match: rewrite(match.group(1)),
        output,
        count=1,
    )
    if count != 1:
        raise AssertionError(
            "fixture did not contain exactly one AssertionError to rewrite"
        )
    return updated


def _current_line_fixture(name: str) -> str:
    output = EXACT_MUTATION_LOG_FIXTURES[name]
    mapping = _CURRENT_EVAL_FRAME_LINES[name]
    seen = set()

    def replace(match: re.Match[str]) -> str:
        old_line = int(match.group("line"))
        if old_line in mapping:
            seen.add(old_line)
            return (
                match.group("prefix") + str(mapping[old_line]) + match.group("suffix")
            )
        return match.group(0)

    output = _EVAL_FRAME.sub(replace, output)
    if seen != set(mapping):
        raise AssertionError(f"fixture frame map mismatch for {name}: {seen}")
    return output


class CognitiveMutationEOFDeltaContract(unittest.TestCase):
    def test_allowlist_pins_all_22_real_event_diagnostics(self):
        self.assertEqual(len(_FIXTURE_DATA["events"]), 22)
        self.assertEqual(len(_FIXTURE_EVENTS), 22)
        self.assertEqual(set(_FIXTURE_EVENTS), set(cm._EOF_ASSERTION_DIAGNOSTIC_SHA256))
        for key, fixture in _FIXTURE_EVENTS.items():
            tail_lines = fixture["tail_lines"]
            if key[:2] in cm._EOF_ASSERTION_SET_DIFF_EXPECTED_ITEMS:
                tail_lines = sorted(tail_lines)
            diagnostic = "\n".join([fixture["assertion_message"], *tail_lines])
            with self.subTest(event=key):
                self.assertEqual(
                    hashlib.sha256(diagnostic.encode("utf-8")).hexdigest(),
                    cm._EOF_ASSERTION_DIAGNOSTIC_SHA256[key],
                )

    def test_four_eof_mutants_are_killed_only_by_their_complete_assertion_set(self):
        for name, (tests, ran, headers) in _ASSERTION_CASES.items():
            output = _assertion_log(name, headers, ran)
            with self.subTest(mutation=name):
                self.assertEqual(
                    cm._classify_test_result(1, output, name, tests), "killed"
                )
                ran_match = cm._UNITTEST_RAN.search(output)
                self.assertIsNotNone(ran_match)
                event_blocks = cm._unittest_event_blocks(output, ran_match.start())
                event_text = [header + details for _, header, details in event_blocks]
                reordered_events = (
                    output[: output.index(event_blocks[0][1])]
                    + event_text[1]
                    + event_text[0]
                    + "".join(event_text[2:])
                    + output[ran_match.start() :]
                )
                self.assertNotEqual(reordered_events, output)
                set_fixture = next(
                    (
                        fixture
                        for fixture in _FIXTURE_DATA["events"]
                        if fixture["mutation"] == name
                        and (name, fixture["event"])
                        in cm._EOF_ASSERTION_SET_DIFF_EXPECTED_ITEMS
                    ),
                    None,
                )
                if set_fixture is not None:
                    original_tail = "\n".join(set_fixture["tail_lines"])
                    reordered_tail = "\n".join(sorted(set_fixture["tail_lines"]))
                    if reordered_tail != original_tail:
                        reordered_set = output.replace(original_tail, reordered_tail, 1)
                        self.assertNotEqual(reordered_set, output)
                        self.assertEqual(
                            cm._classify_test_result(1, reordered_set, name, tests),
                            "killed",
                        )

                unrelated = (
                    "ERROR: test_independent (test_other.Contract.test_independent)\n"
                    "Traceback (most recent call last):\nRuntimeError: independent\n"
                    "----------------------------------------------------------------------\n"
                )
                mixed = output.replace(
                    f"Ran {ran} tests in 0.001s\n\nFAILED (failures={len(headers)})\n",
                    f"{unrelated}Ran {ran} tests in 0.001s\n\n"
                    f"FAILED (failures={len(headers)}, errors=1)\n",
                )
                self.assertEqual(
                    cm._classify_test_result(1, mixed, name, tests), "inconclusive"
                )
                self.assertEqual(
                    cm._classify_test_result(1, output, name + "_other", tests),
                    "inconclusive",
                )
                self.assertEqual(
                    cm._classify_test_result(1, output, name, tests[:-1]),
                    "inconclusive",
                )

                missing_event = _assertion_log(name, headers[:-1], ran)
                duplicated_event = _assertion_log(name, headers + (headers[0],), ran)
                self.assertEqual(
                    cm._classify_test_result(1, missing_event, name, tests),
                    "inconclusive",
                )
                self.assertEqual(
                    cm._classify_test_result(1, duplicated_event, name, tests),
                    "inconclusive",
                )

                altered_header = output.replace(headers[0], "FAIL: unrelated", 1)
                self.assertEqual(
                    cm._classify_test_result(1, altered_header, name, tests),
                    "inconclusive",
                )
                no_signature = output
                for header in headers:
                    no_signature = no_signature.replace(header, "FAIL: unrelated", 1)
                self.assertEqual(
                    cm._classify_test_result(1, no_signature, name, tests),
                    "inconclusive",
                )
                altered_terminal = _rewrite_first_assertion(
                    output, lambda _: "RuntimeError: unrelated"
                )
                self.assertEqual(
                    cm._classify_test_result(1, altered_terminal, name, tests),
                    "inconclusive",
                )
                mixed_exception = _rewrite_first_assertion(
                    output,
                    lambda line: f"{line}\nRuntimeError: unrelated",
                )
                self.assertEqual(
                    cm._classify_test_result(1, mixed_exception, name, tests),
                    "inconclusive",
                )
                custom_exception = _rewrite_first_assertion(
                    output,
                    lambda line: f"{line}\nBoom: unrelated custom exception",
                )
                arbitrary_suffix = _rewrite_first_assertion(
                    output,
                    lambda line: f"{line}\nunrelated trailing text",
                )
                unrelated_assertion = _rewrite_first_assertion(
                    output,
                    lambda _: "AssertionError: completely unrelated failure",
                )
                summary = (
                    f"Ran {ran} tests in 0.001s\n\nFAILED (failures={len(headers)})\n"
                )
                trailing_suffix = output.replace(
                    summary, "unrelated trailing text\n" + summary, 1
                )
                negative_controls = [
                    ("custom exception", custom_exception),
                    ("arbitrary suffix", arbitrary_suffix),
                    ("unrelated assertion message", unrelated_assertion),
                    ("event blocks out of observed order", reordered_events),
                    ("trailing text after diff", trailing_suffix),
                ]
                hash_fixture = next(
                    (
                        fixture
                        for fixture in _FIXTURE_DATA["events"]
                        if fixture["mutation"] == name
                        and _EOF_HASH_MESSAGE.fullmatch(fixture["assertion_message"])
                    ),
                    None,
                )
                if hash_fixture is not None:
                    hash_match = _EOF_HASH_MESSAGE.fullmatch(
                        hash_fixture["assertion_message"]
                    )
                    old_hash, new_hash = hash_match.groups()
                    replacement_old, replacement_new = "c" * 64, "d" * 64
                    swapped_hashes = output.replace(
                        f"AssertionError: '{old_hash}' != '{new_hash}'",
                        f"AssertionError: '{replacement_old}' != '{replacement_new}'",
                        1,
                    ).replace(
                        f"- {old_hash}\n+ {new_hash}",
                        f"- {replacement_old}\n+ {replacement_new}",
                        1,
                    )
                    if swapped_hashes == output:
                        raise AssertionError("hash-pair fixture was not replaced")
                    negative_controls.append(
                        ("different syntactically valid SHA-256 pair", swapped_hashes)
                    )
                for prefix in ("- ", "+ ", "? "):
                    after_separator = output.replace(
                        "-" * 70 + "\n",
                        "-" * 70 + "\n" + prefix + "unverified payload\n",
                        1,
                    )
                    if after_separator == output:
                        raise AssertionError(
                            "fixture did not contain an event separator"
                        )
                    negative_controls.append(
                        (f"{prefix.strip()} prefix after separator", after_separator)
                    )
                if name in {
                    "cm_stats_dimensions_dropped",
                    "tr_stats_relations_zero",
                }:
                    for extra_diff in (
                        "- unverified payload",
                        "+ ['UNREGISTERED']",
                        "? unverified hint",
                    ):
                        injected_diff = output.replace(
                            "+ []\n", "+ []\n" + extra_diff + "\n", 1
                        )
                        if injected_diff == output:
                            raise AssertionError(
                                "list-diff fixture did not contain + []"
                            )
                        negative_controls.append(
                            (f"list diff plus {extra_diff[:2]}", injected_diff)
                        )
                if name in {"sn_stats_avg_floor_two", "sn_stats_avg_only_active"}:
                    literal_set_extra = output.replace(
                        "'SN5'\n", "'SN5'\n'Boom: unrelated exception'\n", 1
                    )
                    if literal_set_extra == output:
                        raise AssertionError("set-diff fixture did not contain SN5")
                    negative_controls.append(
                        ("unexpected set literal", literal_set_extra)
                    )
                for label, candidate in negative_controls:
                    with self.subTest(mutation=name, control=label):
                        self.assertEqual(
                            cm._classify_test_result(1, candidate, name, tests),
                            "inconclusive",
                        )

    def test_eof_signature_does_not_reclassify_non_target_mutant(self):
        target = "cm_stats_dimensions_dropped"
        tests, ran, headers = _ASSERTION_CASES[target]
        output = _assertion_log(target, headers, ran)
        non_target = next(
            mutation
            for mutation in cm.MUTATIONS
            if mutation.name == "cm_missing_value_not_unknown"
        )
        self.assertEqual(non_target.tests, tests)
        self.assertNotIn(non_target.name, cm._MUTATION_EOF_ASSERTION_SIGNATURES)
        self.assertEqual(
            cm._classify_test_result(1, output, non_target.name, non_target.tests),
            "killed",
        )

    def test_historical_eof_extractor_crash_signature_remains_harness_failure(self):
        name = "cm_stats_dimensions_dropped"
        tests = ("test_contextual_memory_contract.py",)
        expected_header = (
            "ERROR: test_wrong_golden_fails_cm6_and_exits_1 "
            "(test_contextual_memory_contract.ContextualMemoryHarnessNegativeContractTests."
            "test_wrong_golden_fails_cm6_and_exits_1)"
        )
        details = (
            "Traceback (most recent call last):\n"
            '  File "/tmp/repo/tools/cognitivo_eval.py", line 5101, '
            "in contextual_memory_source_text\n"
            "    end = src.index(_CM_END, idx) + len(_CM_END)\n"
            "ValueError: substring not found"
        )
        events = [
            (expected_header, details),
            *(
                (
                    f"ERROR: test_other_{index} (test_mod.Other.test_other_{index})",
                    details,
                )
                for index in range(1, 7)
            ),
        ]
        output = (
            "".join(
                f"{'=' * 70}\n{header}\n{'-' * 70}\n{body}\n{'-' * 70}\n"
                for header, body in events
            )
            + "Ran 7 tests in 0.001s\n\nFAILED (errors=7)\n"
        )
        self.assertEqual(
            cm._classify_test_result(1, output, name, tests), "harness_failure"
        )

    def test_exact_log_allowlist_accepts_only_the_known_current_frame_shift(self):
        for name, mapping in _CURRENT_EVAL_FRAME_LINES.items():
            tests = EXACT_MUTATION_TESTS[name]
            shifted = _current_line_fixture(name)
            ran = cm._UNITTEST_RAN.search(shifted)
            self.assertIsNotNone(ran)
            blocks = cm._unittest_event_blocks(shifted, ran.start())
            with self.subTest(mutation=name, case="known current line map"):
                self.assertEqual(
                    cm._mutation_event_log_digest(blocks),
                    _CURRENT_EVAL_FRAME_DIGESTS[name],
                )
                self.assertEqual(
                    cm._classify_test_result(1, shifted, name, tests), "killed"
                )

            changed = next(iter(mapping.values()))
            frame = re.search(
                rf'(?m)(  File "[^"\r\n]*/tools/cognitivo_eval\.py", line ){changed}'
                rf"(?=, in )",
                shifted,
            )
            self.assertIsNotNone(frame)
            line_start, line_end = frame.span(0)
            # The final digit is changed without changing any other evidence.
            number_start = line_end - len(str(changed))
            arbitrary_shift = (
                shifted[:number_start] + str(changed + 1) + shifted[line_end:]
            )
            with self.subTest(mutation=name, case="unregistered frame shift"):
                self.assertEqual(
                    cm._classify_test_result(1, arbitrary_shift, name, tests),
                    "inconclusive",
                )


if __name__ == "__main__":
    unittest.main()
