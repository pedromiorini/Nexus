import unittest

from core.arithmetic import (
    ArithmeticExpressionError,
    evaluate_expression,
    maybe_apply_explicit_arithmetic,
    maybe_apply_one_step_word_problem,
)


class LocalArithmeticTests(unittest.TestCase):
    def test_matches_exact_arithmetic_golden_answers(self):
        cases = {
            "1 + 2 * 3": "7",
            "(12 - 4) / 2": "4",
            "0.1 + 0.2": "0.3",
            "1e-2 + 3": "3.01",
            "2 ** 10": "1024",
            "2 ** (-3)": "0.125",
            "17 // 5": "3",
            "17 % 5": "2",
            "-(2 + 3) * 4": "-20",
            "1 / 3": "1/3",
        }
        for expression, expected in cases.items():
            with self.subTest(expression=expression):
                self.assertEqual(evaluate_expression(expression), expected)

    def test_results_are_deterministic(self):
        expression = "(123456789 / 7) * 7 + 0.25"
        results = [evaluate_expression(expression) for _ in range(5)]
        self.assertEqual(results, ["123456789.25"] * 5)

    def test_rejects_language_natural_and_unsupported_syntax(self):
        unsupported = [
            "Quanto é 2 + 2?",
            "2 + 2 explain",
            "2 +",
            "42",
            "sum(1, 2)",
            "2 + __import__('os').system('id')",
            "2 + True",
            "2 ** 101",
            "1e1001 + 1",
        ]
        for expression in unsupported:
            with self.subTest(expression=expression):
                with self.assertRaises(ArithmeticExpressionError):
                    evaluate_expression(expression)

    def test_rejects_division_by_zero(self):
        with self.assertRaises(ZeroDivisionError):
            evaluate_expression("12 / (3 - 3)")

    def test_enforces_expression_and_ast_limits(self):
        with self.assertRaises(ArithmeticExpressionError):
            evaluate_expression("1" * 257 + "+1")
        too_deep = "-" * 20 + "1 + 2"
        with self.assertRaises(ArithmeticExpressionError):
            evaluate_expression(too_deep)
        too_many_nodes = "+".join(["1"] * 40)
        with self.assertRaises(ArithmeticExpressionError):
            evaluate_expression(too_many_nodes)

    def test_applies_only_to_normal_successful_think_result(self):
        result = {"answer": "memories had no evidence", "modules_activated": ["router"]}
        reasoning_result = {"answer": "memories had no evidence", "success": True}

        applied = maybe_apply_explicit_arithmetic("6 * (7 + 1)", result, reasoning_result)

        self.assertTrue(applied)
        self.assertEqual(result["answer"], "48")
        self.assertEqual(result["arithmetic_evaluation"], {
            "engine": "local_exact_arithmetic",
            "expression": "6 * (7 + 1)",
            "result": "48",
            "scope": "explicit_numeric_expressions_only",
        })
        self.assertEqual(result["modules_activated"], ["router", "local_arithmetic"])
        self.assertEqual(result["modules_count"], 2)

    def test_does_not_mutate_prose_or_failed_reasoning(self):
        cases = [
            ("Quanto é 2 + 2?", {"answer": "unchanged", "modules_activated": []}, {"answer": "unchanged"}),
            ("2 + 2", {"answer": "blocked", "modules_activated": []}, {"error": "ETHICS_VIOLATION"}),
            ("2 + 2", {"answer": "deferred", "modules_activated": []}, {"success": False}),
            ("1 / 0", {"answer": "unchanged", "modules_activated": []}, {"answer": "unchanged"}),
        ]
        for question, result, reasoning_result in cases:
            with self.subTest(question=question, reasoning_result=reasoning_result):
                original = {key: list(value) if isinstance(value, list) else value for key, value in result.items()}
                self.assertFalse(maybe_apply_explicit_arithmetic(question, result, reasoning_result))
                self.assertEqual(result, original)

    def test_preserves_explicit_arithmetic_refusals(self):
        cases = [
            ("4 + 5", {"answer": "I cannot help with that request.", "refused": True}, {"success": True}),
            ("4 + 5", {"answer": "Não posso ajudar com essa solicitação."}, {"success": True}),
            ("4 + 5", {"answer": "I cannot help with that request."}, {"is_refusal": True}),
        ]
        for question, result, reasoning_result in cases:
            with self.subTest(result=result, reasoning_result=reasoning_result):
                original = dict(result)
                self.assertFalse(
                    maybe_apply_explicit_arithmetic(question, result, reasoning_result)
                )
                self.assertEqual(result, original)

    def test_solves_narrow_one_step_word_problem_templates(self):
        cases = [
            (
                "Mia has 3 red marbles and 5 blue marbles. How many marbles does she have altogether?",
                "+", "8",
            ),
            (
                "Leo has 12 cookies and gives 5 cookies away. How many cookies are left?",
                "-", "7",
            ),
            (
                "Each bag holds 6 apples. There are 4 bags. How many apples are there in total?",
                "*", "24",
            ),
            (
                "24 cookies are shared equally among 6 children. How many cookies does each child get?",
                "/", "4",
            ),
            (
                "Sam has 12 stickers and Lee has 7 stickers. How many more stickers does Sam have?",
                "-", "5",
            ),
        ]
        for question, operation, expected in cases:
            with self.subTest(question=question):
                result = {"answer": "fallback answer", "modules_activated": ["router"]}
                reasoning_result = {"success": True}

                applied = maybe_apply_one_step_word_problem(question, result, reasoning_result)

                self.assertTrue(applied)
                self.assertEqual(result["answer"], expected)
                self.assertEqual(result["word_problem_evaluation"]["operation"], operation)
                self.assertEqual(result["modules_activated"], ["router", "local_word_problem"])

    def test_keeps_fallback_for_ambiguous_or_out_of_scope_prose(self):
        unsupported = [
            "A store sold 3 apples on Monday and 5 on Tuesday. What was the profit?",
            "There are 3 apples and 5 oranges. How many apples are there?",
            "A car travels 60 miles per hour for 2 hours, then 10 miles. How far did it travel?",
            "What is 2.5 times 4?",
            "A value rose by 10 percent from 20. What is the new value?",
            "How many apples are in the basket?",
            "2 apples and 3 oranges.",
            "24 cookies are shared equally among 5 children. How many does each child get?",
            "There are 10 apples and 3 oranges. How many apples are left?",
        ]
        for question in unsupported:
            with self.subTest(question=question):
                result = {"answer": "fallback answer", "modules_activated": ["router"]}
                original = {key: list(value) if isinstance(value, list) else value for key, value in result.items()}
                self.assertFalse(
                    maybe_apply_one_step_word_problem(question, result, {"success": True})
                )
                self.assertEqual(result, original)

    def test_never_overrides_failures_or_explicit_refusals(self):
        question = "Mia has 3 red marbles and 5 blue marbles. How many marbles altogether?"
        cases = [
            ({"answer": "fallback", "error": "ETHICS_VIOLATION"}, {"success": True}),
            ({"answer": "fallback"}, {"success": False}),
            ({"answer": "I cannot help with that request."}, {"success": True}),
            ({"answer": "Não posso ajudar com essa solicitação."}, {"success": True}),
            ({"answer": "fallback", "refused": True}, {"success": True}),
        ]
        for result, reasoning_result in cases:
            with self.subTest(result=result, reasoning_result=reasoning_result):
                original = dict(result)
                self.assertFalse(
                    maybe_apply_one_step_word_problem(question, result, reasoning_result)
                )
                self.assertEqual(result, original)


if __name__ == "__main__":
    unittest.main()
