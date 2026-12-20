"""Contracts for delegated-scope attenuation and per-effect revocation checks."""

import copy
import threading
import unittest
from unittest.mock import patch

from core.authorization_policy import (
    Capability,
    Effect,
    EffectSequenceResult,
    delegation_scope_is_subset,
    run_effect_sequence,
)
from core.constitutional_brain import RealToolUse


class DelegatedAuthorizationScopeContractTests(unittest.TestCase):
    def _cap(self, resource, operation):
        return Capability(resource=resource, operation=operation)

    def test_equal_and_strictly_narrower_scopes_are_allowed(self):
        parent = frozenset(
            {
                self._cap("mailbox:work", "read"),
                self._cap("calendar:work", "write"),
            }
        )
        self.assertTrue(delegation_scope_is_subset(parent, parent))
        self.assertTrue(
            delegation_scope_is_subset(
                parent,
                frozenset({self._cap("mailbox:work", "read")}),
            )
        )
        self.assertTrue(delegation_scope_is_subset(parent, frozenset()))

    def test_new_resource_or_operation_cannot_be_delegated(self):
        parent = frozenset({self._cap("mailbox:work", "read")})
        requests = (
            frozenset({self._cap("mailbox:personal", "read")}),
            frozenset({self._cap("mailbox:work", "write")}),
        )
        for requested in requests:
            with self.subTest(requested=requested):
                self.assertFalse(delegation_scope_is_subset(parent, requested))

    def test_scope_is_a_set_of_pairs_not_a_resource_operation_cross_product(self):
        parent = frozenset(
            {
                self._cap("mailbox:work", "read"),
                self._cap("calendar:work", "write"),
            }
        )
        cross_pair_absent_from_parent = frozenset(
            {self._cap("mailbox:work", "write")}
        )
        self.assertFalse(
            delegation_scope_is_subset(parent, cross_pair_absent_from_parent)
        )

    def test_mutable_malformed_or_invalid_scopes_fail_closed(self):
        valid = frozenset({self._cap("mailbox:work", "read")})
        malformed_inputs = (
            (set(valid), frozenset()),
            (valid, set()),
            (None, frozenset()),
            (valid, None),
            (valid, frozenset({"mailbox:work:read"})),
            (valid, frozenset({self._cap("", "read")})),
            (valid, frozenset({self._cap("mailbox:work", True)})),
            (frozenset({self._cap("", "read")}), frozenset({self._cap("", "read")})),
            (frozenset({self._cap(True, "read")}), frozenset()),
            (frozenset({self._cap("mailbox:work", "")}), frozenset()),
        )
        for parent, requested in malformed_inputs:
            with self.subTest(parent=parent, requested=requested):
                self.assertFalse(delegation_scope_is_subset(parent, requested))


class EffectRevocationContractTests(unittest.TestCase):
    def _effect(self, resource, operation, label):
        return Effect(
            capability=Capability(resource=resource, operation=operation),
            payload=label,
        )

    def test_authorization_is_checked_immediately_before_each_effect(self):
        effects = (
            self._effect("mailbox:work", "read", "first"),
            self._effect("calendar:work", "write", "second"),
        )
        events = []

        def authorize(grant_id, capability):
            events.append(("authorize", grant_id, capability))
            return True

        def apply(effect):
            events.append(("apply", effect.payload))

        result = run_effect_sequence("grant-17", effects, authorize, apply)

        self.assertEqual(
            events,
            [
                ("authorize", "grant-17", effects[0].capability),
                ("apply", "first"),
                ("authorize", "grant-17", effects[1].capability),
                ("apply", "second"),
            ],
        )
        self.assertEqual(
            result,
            EffectSequenceResult(
                complete=True,
                completed_count=2,
                blocked_index=None,
            ),
        )

    def test_revoked_grant_before_first_effect_produces_no_effect(self):
        effects = (self._effect("mailbox:work", "write", "send"),)
        applied = []
        checked = []

        def authorize(grant_id, capability):
            checked.append((grant_id, capability))
            return False

        result = run_effect_sequence(
            "grant-revoked", effects, authorize, applied.append
        )

        self.assertEqual(checked, [("grant-revoked", effects[0].capability)])
        self.assertEqual(applied, [])
        self.assertEqual(
            result,
            EffectSequenceResult(
                complete=False,
                completed_count=0,
                blocked_index=0,
            ),
        )

    def test_revocation_during_effect_allows_it_to_finish_but_blocks_next(self):
        effects = (
            self._effect("mailbox:work", "write", "first-effect"),
            self._effect("calendar:work", "write", "second-effect"),
            self._effect("mailbox:work", "read", "third-effect"),
        )
        grant_active = True
        checked = []
        applied = []

        def authorize(grant_id, capability):
            checked.append((grant_id, capability))
            return grant_active

        def apply(effect):
            nonlocal grant_active
            applied.append(effect.payload)
            if effect.payload == "first-effect":
                # Model revocation while this already-started effect is running.
                grant_active = False

        result = run_effect_sequence("grant-18", effects, authorize, apply)

        self.assertEqual(
            checked,
            [
                ("grant-18", effects[0].capability),
                ("grant-18", effects[1].capability),
            ],
        )
        self.assertEqual(applied, ["first-effect"])
        self.assertEqual(
            result,
            EffectSequenceResult(
                complete=False,
                completed_count=1,
                blocked_index=1,
            ),
        )

    def test_only_literal_true_from_authorizer_allows_effect(self):
        effects = (self._effect("mailbox:work", "read", "must-not-run"),)
        for decision in (False, 1, None, object()):
            with self.subTest(decision=decision):
                applied = []
                result = run_effect_sequence(
                    "grant-19",
                    effects,
                    lambda _grant_id, _capability, decision=decision: decision,
                    applied.append,
                )
                self.assertEqual(applied, [])
                self.assertEqual(result.completed_count, 0)
                self.assertEqual(result.blocked_index, 0)
                self.assertFalse(result.complete)

    def test_authorizer_exception_fails_closed_before_effect(self):
        effects = (self._effect("mailbox:work", "read", "must-not-run"),)
        applied = []

        def unavailable_authorizer(_grant_id, _capability):
            raise RuntimeError("authorization service unavailable")

        result = run_effect_sequence(
            "grant-20", effects, unavailable_authorizer, applied.append
        )

        self.assertEqual(applied, [])
        self.assertEqual(result.completed_count, 0)
        self.assertEqual(result.blocked_index, 0)
        self.assertFalse(result.complete)

    def test_sink_exception_propagates_and_stops_later_effects(self):
        effects = (
            self._effect("mailbox:work", "write", "first-may-have-applied"),
            self._effect("calendar:work", "write", "must-not-be-attempted"),
        )
        attempted = []

        def apply(effect):
            attempted.append(effect.payload)
            if effect.payload == "first-may-have-applied":
                raise RuntimeError("sink outcome is uncertain")

        with self.assertRaisesRegex(RuntimeError, "sink outcome is uncertain"):
            run_effect_sequence(
                "grant-21",
                effects,
                lambda _grant_id, _capability: True,
                apply,
            )

        # The first sink call may have taken effect before raising; do not retry
        # it or proceed to the second effect from this runner.
        self.assertEqual(attempted, ["first-may-have-applied"])

    def test_invalid_sequence_inputs_are_rejected_before_any_sink_call(self):
        valid_effects = (self._effect("mailbox:work", "read", "effect"),)
        sink_calls = []
        invalid_calls = (
            (True, valid_effects, lambda _grant, _cap: True, sink_calls.append),
            ("grant-22", list(valid_effects), lambda _grant, _cap: True, sink_calls.append),
            ("grant-22", (object(),), lambda _grant, _cap: True, sink_calls.append),
            ("grant-22", valid_effects, None, sink_calls.append),
            ("grant-22", valid_effects, lambda _grant, _cap: True, None),
        )
        for arguments in invalid_calls:
            with self.subTest(arguments=arguments):
                with self.assertRaisesRegex(ValueError, "effect sequence input rejected"):
                    run_effect_sequence(*arguments)
        self.assertEqual(sink_calls, [])


class RealToolUseEffectAuthorizationIntegrationTests(unittest.TestCase):
    class _Log:
        def __init__(self):
            self.events = []

        def log_event(self, name, payload):
            self.events.append((name, payload))

    class _ObservedRLock:
        def __init__(self):
            self._lock = threading.RLock()
            self._state_lock = threading.Lock()
            self._owner = None
            self._depth = 0
            self._revoker_ident = None
            self.revocation_attempted = threading.Event()
            self.revocation_contended = None

        def mark_current_thread_as_revoker(self):
            with self._state_lock:
                self._revoker_ident = threading.get_ident()

        def acquire(self, blocking=True, timeout=-1):
            ident = threading.get_ident()
            with self._state_lock:
                if ident == self._revoker_ident:
                    self.revocation_contended = (
                        self._owner is not None and self._owner != ident
                    )
                    self.revocation_attempted.set()
            if timeout == -1:
                acquired = self._lock.acquire(blocking)
            else:
                acquired = self._lock.acquire(blocking, timeout)
            if acquired:
                with self._state_lock:
                    if self._owner == ident:
                        self._depth += 1
                    else:
                        self._owner = ident
                        self._depth = 1
            return acquired

        def release(self):
            ident = threading.get_ident()
            with self._state_lock:
                self._lock.release()
                if self._owner != ident:
                    raise RuntimeError("cannot release unowned observed lock")
                self._depth -= 1
                if self._depth == 0:
                    self._owner = None

        def __enter__(self):
            self.acquire()
            return self

        def __exit__(self, exc_type, exc_value, traceback):
            self.release()
            return False

    def setUp(self):
        self.tool_use = RealToolUse(self._Log())

    def _require_permission(self, *, permission_level="read"):
        tool = self.tool_use.registry.get_tool("list_operations")
        tool.requires_permission = True
        tool.permission_level = permission_level
        self.assertTrue(self.tool_use.registry.register_tool(tool))
        return tool

    def _assert_permission_lock_held_by_effect_thread(self):
        acquired = self.tool_use._permission_lock.acquire(blocking=False)
        if acquired:
            self.tool_use._permission_lock.release()
        self.assertFalse(acquired, "permission lock must span gate-to-callback")

    def test_real_dispatch_runs_as_one_capability_checked_effect(self):
        self._require_permission()
        self.tool_use.grant_permission("list_operations")
        events = []

        from core.authorization_policy import run_effect_sequence as real_runner

        def observed_runner(grant_id, effects, authorize, apply):
            events.append(("sequence", grant_id, effects[0].capability))

            def observed_authorize(current_grant_id, capability):
                allowed = authorize(current_grant_id, capability)
                events.append(("authorize", current_grant_id, capability, allowed))
                return allowed

            def observed_apply(effect):
                events.append(("effect", effect.capability))
                return apply(effect)

            return real_runner(
                grant_id,
                effects,
                observed_authorize,
                observed_apply,
            )

        def executor(_params):
            events.append(("executor", "list_operations"))
            return [1, 2]

        with patch(
            "core.constitutional_brain.run_effect_sequence",
            side_effect=observed_runner,
        ) as runner, patch.object(
            self.tool_use,
            "_execute_list_operations",
            side_effect=executor,
        ) as execute:
            result = self.tool_use.execute_tool(
                "list_operations", {"items": [2, 1], "operation": "sort"}
            )

        self.assertTrue(result.success, result.error)
        self.assertEqual(result.result, [1, 2])
        runner.assert_called_once()
        execute.assert_called_once()
        self.assertEqual(
            events,
            [
                ("sequence", "list_operations", Capability("list_operations", "read")),
                ("authorize", "list_operations", Capability("list_operations", "read"), True),
                ("effect", Capability("list_operations", "read")),
                ("executor", "list_operations"),
            ],
        )

    def test_concurrent_revocation_cannot_pass_gate_before_executor_start(self):
        tool = self._require_permission()
        tool.cacheable = False
        self.tool_use.grant_permission("list_operations")
        observed_lock = self._ObservedRLock()
        self.tool_use._permission_lock = observed_lock
        authorization_returned = threading.Event()
        allow_effect_start = threading.Event()
        revocation_completed = threading.Event()
        results = []
        real_runner = run_effect_sequence

        def delayed_runner(grant_id, effects, authorize, apply):
            def delayed_authorize(current_grant_id, capability):
                decision = authorize(current_grant_id, capability)
                authorization_returned.set()
                if not allow_effect_start.wait(2):
                    raise RuntimeError("test barrier timed out")
                return decision

            return real_runner(grant_id, effects, delayed_authorize, apply)

        def revoke():
            observed_lock.mark_current_thread_as_revoker()
            self.tool_use.revoke_permission("list_operations")
            revocation_completed.set()

        with patch(
            "core.constitutional_brain.run_effect_sequence",
            side_effect=delayed_runner,
        ), patch.object(
            self.tool_use, "_execute_list_operations", return_value=[1, 2]
        ) as executor:
            execution_thread = threading.Thread(
                target=lambda: results.append(
                    self.tool_use.execute_tool(
                        "list_operations",
                        {"items": [2, 1], "operation": "sort"},
                    )
                )
            )
            execution_thread.start()
            revocation_thread = None
            try:
                self.assertTrue(authorization_returned.wait(2))
                self._assert_permission_lock_held_by_effect_thread()
                executor.assert_not_called()
                revocation_thread = threading.Thread(target=revoke)
                revocation_thread.start()
                self.assertTrue(observed_lock.revocation_attempted.wait(2))
                self.assertTrue(observed_lock.revocation_contended)
                self.assertFalse(revocation_completed.is_set())
            finally:
                allow_effect_start.set()
                execution_thread.join(2)
                if revocation_thread is not None:
                    revocation_thread.join(2)

        self.assertFalse(execution_thread.is_alive())
        self.assertIsNotNone(revocation_thread)
        self.assertFalse(revocation_thread.is_alive())
        self.assertTrue(revocation_completed.is_set())
        self.assertEqual(len(results), 1)
        self.assertTrue(results[0].success, results[0].error)
        executor.assert_called_once()
        subsequent = self.tool_use.execute_tool(
            "list_operations", {"items": [2, 1], "operation": "sort"}
        )
        self.assertFalse(subsequent.success)

    def test_revocation_while_copying_cache_blocks_cached_result_disclosure(self):
        tool = self._require_permission()
        tool.cacheable = True
        self.tool_use.grant_permission("list_operations")
        params = {"items": [2, 1], "operation": "sort"}
        real_deepcopy = copy.deepcopy

        def revoke_during_copy(value):
            copied = real_deepcopy(value)
            self.tool_use.revoke_permission("list_operations")
            return copied

        with patch.object(
            self.tool_use,
            "_execute_list_operations",
            return_value=[1, 2],
        ) as executor:
            first = self.tool_use.execute_tool("list_operations", params)
            self.assertTrue(first.success, first.error)
            with patch(
                "core.constitutional_brain.copy.deepcopy",
                side_effect=revoke_during_copy,
            ):
                second = self.tool_use.execute_tool("list_operations", params)

        self.assertFalse(second.success)
        self.assertIn("permission", second.error.lower())
        self.assertFalse(second.cached)
        self.assertEqual(executor.call_count, 1)

    def test_concurrent_revocation_cannot_pass_gate_before_cache_disclosure(self):
        tool = self._require_permission()
        tool.cacheable = True
        self.tool_use.grant_permission("list_operations")
        observed_lock = self._ObservedRLock()
        self.tool_use._permission_lock = observed_lock
        params = {"items": [2, 1], "operation": "sort"}
        results = []
        authorization_returned = threading.Event()
        allow_disclosure = threading.Event()
        revocation_completed = threading.Event()
        real_runner = run_effect_sequence

        def delayed_runner(grant_id, effects, authorize, apply):
            def delayed_authorize(current_grant_id, capability):
                decision = authorize(current_grant_id, capability)
                authorization_returned.set()
                if not allow_disclosure.wait(2):
                    raise RuntimeError("test barrier timed out")
                return decision

            return real_runner(grant_id, effects, delayed_authorize, apply)

        def revoke():
            observed_lock.mark_current_thread_as_revoker()
            self.tool_use.revoke_permission("list_operations")
            revocation_completed.set()

        with patch.object(
            self.tool_use, "_execute_list_operations", return_value=[1, 2]
        ) as executor:
            first = self.tool_use.execute_tool("list_operations", params)
            self.assertTrue(first.success, first.error)
            with patch(
                "core.constitutional_brain.run_effect_sequence",
                side_effect=delayed_runner,
            ):
                cached_thread = threading.Thread(
                    target=lambda: results.append(
                        self.tool_use.execute_tool("list_operations", params)
                    )
                )
                cached_thread.start()
                revocation_thread = None
                try:
                    self.assertTrue(authorization_returned.wait(2))
                    self._assert_permission_lock_held_by_effect_thread()
                    self.assertEqual(executor.call_count, 1)
                    revocation_thread = threading.Thread(target=revoke)
                    revocation_thread.start()
                    self.assertTrue(observed_lock.revocation_attempted.wait(2))
                    self.assertTrue(observed_lock.revocation_contended)
                    self.assertFalse(revocation_completed.is_set())
                finally:
                    allow_disclosure.set()
                    cached_thread.join(2)
                    if revocation_thread is not None:
                        revocation_thread.join(2)

        self.assertFalse(cached_thread.is_alive())
        self.assertIsNotNone(revocation_thread)
        self.assertFalse(revocation_thread.is_alive())
        self.assertTrue(revocation_completed.is_set())
        self.assertEqual(len(results), 1)
        self.assertTrue(results[0].success, results[0].error)
        self.assertTrue(results[0].cached)
        executor.assert_called_once()
        subsequent = self.tool_use.execute_tool("list_operations", params)
        self.assertFalse(subsequent.success)

    def test_concurrent_revocation_cannot_pass_after_cache_callback_before_return(self):
        tool = self._require_permission()
        tool.cacheable = True
        self.tool_use.grant_permission("list_operations")
        params = {"items": [2, 1], "operation": "sort"}
        results = []
        callback_completed = threading.Event()
        allow_method_return = threading.Event()
        revocation_completed = threading.Event()
        real_runner = run_effect_sequence

        def delayed_return_runner(grant_id, effects, authorize, apply):
            result = real_runner(grant_id, effects, authorize, apply)
            callback_completed.set()
            if not allow_method_return.wait(2):
                raise RuntimeError("test barrier timed out")
            return result

        def revoke():
            observed_lock.mark_current_thread_as_revoker()
            self.tool_use.revoke_permission("list_operations")
            revocation_completed.set()

        with patch.object(
            self.tool_use, "_execute_list_operations", return_value=[1, 2]
        ) as executor:
            first = self.tool_use.execute_tool("list_operations", params)
            self.assertTrue(first.success, first.error)
            observed_lock = self._ObservedRLock()
            self.tool_use._permission_lock = observed_lock
            with patch(
                "core.constitutional_brain.run_effect_sequence",
                side_effect=delayed_return_runner,
            ):
                cached_thread = threading.Thread(
                    target=lambda: results.append(
                        self.tool_use.execute_tool("list_operations", params)
                    )
                )
                cached_thread.start()
                revocation_thread = None
                try:
                    self.assertTrue(callback_completed.wait(2))
                    self._assert_permission_lock_held_by_effect_thread()
                    self.assertEqual(results, [])
                    revocation_thread = threading.Thread(target=revoke)
                    revocation_thread.start()
                    self.assertTrue(observed_lock.revocation_attempted.wait(2))
                    self.assertTrue(observed_lock.revocation_contended)
                    self.assertFalse(revocation_completed.is_set())
                finally:
                    allow_method_return.set()
                    cached_thread.join(2)
                    if revocation_thread is not None:
                        revocation_thread.join(2)

        self.assertFalse(cached_thread.is_alive())
        self.assertIsNotNone(revocation_thread)
        self.assertFalse(revocation_thread.is_alive())
        self.assertTrue(revocation_completed.is_set())
        self.assertEqual(len(results), 1)
        self.assertTrue(results[0].success, results[0].error)
        self.assertTrue(results[0].cached)
        executor.assert_called_once()

    def test_executor_cannot_widen_granted_permission_level(self):
        tool = self._require_permission(permission_level="read")
        self.tool_use.grant_permission("list_operations")
        tool.permission_level = "admin"

        with patch.object(
            self.tool_use, "_execute_list_operations", return_value=[1, 2]
        ) as executor:
            result = self.tool_use.execute_tool(
                "list_operations", {"items": [2, 1], "operation": "sort"}
            )

        self.assertFalse(result.success)
        self.assertIn("permission", result.error.lower())
        executor.assert_not_called()

    def test_revocation_inside_real_executor_blocks_the_next_call(self):
        self._require_permission()
        self.tool_use.grant_permission("list_operations")

        def revoke_while_running(*_args, **_kwargs):
            self.tool_use.revoke_permission("list_operations")
            return [1, 2]

        with patch.object(
            self.tool_use,
            "_execute_list_operations",
            side_effect=revoke_while_running,
        ) as executor:
            current = self.tool_use.execute_tool(
                "list_operations", {"items": [2, 1], "operation": "sort"}
            )
            subsequent = self.tool_use.execute_tool(
                "list_operations", {"items": [2, 1], "operation": "sort"}
            )

        self.assertTrue(current.success, current.error)
        self.assertFalse(subsequent.success)
        self.assertIn("permission", subsequent.error.lower())
        self.assertEqual(executor.call_count, 1)


if __name__ == "__main__":
    unittest.main()
