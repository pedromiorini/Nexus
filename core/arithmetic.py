"""Calculadora local de expressões aritméticas explícitas.

Escopo deliberadamente pequeno: somente expressões numéricas isoladas com
literais decimais, parênteses, sinais unários e operadores +, -, *, /, //, %
e **. Não interpreta linguagem natural e nunca executa código.
"""

from __future__ import annotations

import ast
import re
from decimal import Decimal, InvalidOperation
from fractions import Fraction
from typing import Union


MAX_EXPRESSION_LENGTH = 256
MAX_AST_NODES = 64
MAX_AST_DEPTH = 16
MAX_RESULT_BITS = 4096
MAX_DECIMAL_EXPONENT = 1000
MAX_POWER_EXPONENT = 100

_ALLOWED_CHARACTERS = re.compile(r"[0-9eE+*/%(). \t\-]+\Z")


class ArithmeticExpressionError(ValueError):
    """A expressão está fora da gramática ou dos limites suportados."""


def _ensure_bounded(value: Union[Fraction, int]) -> Fraction:
    result = value if isinstance(value, Fraction) else Fraction(value, 1)
    if (abs(result.numerator).bit_length() > MAX_RESULT_BITS
            or result.denominator.bit_length() > MAX_RESULT_BITS):
        raise ArithmeticExpressionError("resultado excede o limite numérico")
    return result


def _format_fraction(value: Fraction) -> str:
    if value.denominator == 1:
        return str(value.numerator)

    denominator = value.denominator
    twos = fives = 0
    while denominator % 2 == 0:
        denominator //= 2
        twos += 1
    while denominator % 5 == 0:
        denominator //= 5
        fives += 1

    if denominator != 1:
        return f"{value.numerator}/{value.denominator}"

    scale = max(twos, fives)
    scaled_numerator = abs(value.numerator) * (2 ** (scale - twos)) * (5 ** (scale - fives))
    digits = str(scaled_numerator).rjust(scale + 1, "0")
    whole = digits[:-scale]
    fractional = digits[-scale:].rstrip("0")
    sign = "-" if value.numerator < 0 else ""
    return f"{sign}{whole}.{fractional}" if fractional else f"{sign}{whole}"


def evaluate_expression(expression: str) -> str:
    """Avalia uma expressão numérica isolada e devolve seu valor exato.

    A resposta é decimal quando a fração tem expansão decimal finita; caso
    contrário, usa a forma racional ``numerador/denominador``. Entradas fora
    do escopo geram :class:`ArithmeticExpressionError`; divisão por zero gera
    ``ZeroDivisionError``.
    """
    if not isinstance(expression, str):
        raise ArithmeticExpressionError("a expressão deve ser texto")
    if not expression or len(expression) > MAX_EXPRESSION_LENGTH:
        raise ArithmeticExpressionError("tamanho da expressão não suportado")
    if not _ALLOWED_CHARACTERS.fullmatch(expression):
        raise ArithmeticExpressionError("use somente uma expressão numérica explícita")

    try:
        parsed = ast.parse(expression, mode="eval")
    except (SyntaxError, ValueError, RecursionError) as exc:
        raise ArithmeticExpressionError("sintaxe aritmética inválida") from exc

    node_count = 0
    binary_operation_count = 0

    def visit(node: ast.AST, depth: int = 1) -> Fraction:
        nonlocal node_count, binary_operation_count
        node_count += 1
        if node_count > MAX_AST_NODES or depth > MAX_AST_DEPTH:
            raise ArithmeticExpressionError("expressão excede os limites estruturais")

        if isinstance(node, ast.Constant):
            if type(node.value) is int:
                return _ensure_bounded(node.value)
            if type(node.value) is float:
                source = ast.get_source_segment(expression, node)
                if source is None:
                    raise ArithmeticExpressionError("literal numérico inválido")
                try:
                    decimal_value = Decimal(source)
                except InvalidOperation as exc:
                    raise ArithmeticExpressionError("literal decimal inválido") from exc
                if (not decimal_value.is_finite()
                        or abs(decimal_value.adjusted()) > MAX_DECIMAL_EXPONENT):
                    raise ArithmeticExpressionError("expoente decimal fora do limite")
                return _ensure_bounded(Fraction(decimal_value))
            raise ArithmeticExpressionError("somente literais numéricos são permitidos")

        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
            operand = visit(node.operand, depth + 1)
            return _ensure_bounded(operand if isinstance(node.op, ast.UAdd) else -operand)

        if isinstance(node, ast.BinOp):
            binary_operation_count += 1
            left = visit(node.left, depth + 1)
            right = visit(node.right, depth + 1)

            if isinstance(node.op, ast.Add):
                value = left + right
            elif isinstance(node.op, ast.Sub):
                value = left - right
            elif isinstance(node.op, ast.Mult):
                value = left * right
            elif isinstance(node.op, ast.Div):
                value = left / right
            elif isinstance(node.op, ast.FloorDiv):
                value = left // right
            elif isinstance(node.op, ast.Mod):
                value = left % right
            elif isinstance(node.op, ast.Pow):
                if right.denominator != 1 or abs(right.numerator) > MAX_POWER_EXPONENT:
                    raise ArithmeticExpressionError("expoente deve ser inteiro entre -100 e 100")
                exponent = right.numerator
                if exponent and max(left.numerator.bit_length(), left.denominator.bit_length()) * abs(exponent) > MAX_RESULT_BITS + abs(exponent):
                    raise ArithmeticExpressionError("potência excede o limite numérico")
                value = left ** exponent
            else:
                raise ArithmeticExpressionError("operador não permitido")
            return _ensure_bounded(value)

        raise ArithmeticExpressionError("construção não permitida na expressão")

    value = visit(parsed.body)
    if binary_operation_count == 0:
        raise ArithmeticExpressionError("é necessária ao menos uma operação aritmética")
    return _format_fraction(value)


def maybe_apply_explicit_arithmetic(
    question: str,
    think_result: dict,
    reasoning_result: object,
) -> bool:
    """Substitui a resposta normal de ``think()`` só para cálculo explícito.

    Não altera erros/recusas do raciocínio nem entradas em linguagem natural.
    Retorna ``True`` apenas quando aplicou um resultado calculado localmente.
    """
    if not isinstance(think_result, dict) or not isinstance(reasoning_result, dict):
        return False
    if _is_refusal_or_failure(think_result, reasoning_result):
        return False

    try:
        answer = evaluate_expression(question)
    except (ArithmeticExpressionError, ZeroDivisionError):
        return False

    think_result["answer"] = answer
    think_result["arithmetic_evaluation"] = {
        "engine": "local_exact_arithmetic",
        "expression": question,
        "result": answer,
        "scope": "explicit_numeric_expressions_only",
    }
    activated_modules = think_result.get("modules_activated")
    if isinstance(activated_modules, list):
        if "local_arithmetic" not in activated_modules:
            activated_modules.append("local_arithmetic")
        think_result["modules_count"] = len(activated_modules)
    return True


_WORD_PROBLEM_INTEGER = re.compile(
    r"(?<![A-Za-z0-9_.])(?:[0-9]{1,3}(?:,[0-9]{3})+|[0-9]+)(?![A-Za-z0-9_.])"
)
_WORD_PROBLEM_REFUSAL_PREFIXES = (
    "i cannot ", "i can't ", "i can’t ", "i am unable ", "i'm unable ",
    "i won’t ", "i won't ", "i will not ", "não posso ", "nao posso ",
    "não consigo ", "nao consigo ", "não vou ", "nao vou ",
)
_WORD_PROBLEM_MAX_INPUT = 2000
_WORD_PROBLEM_MAX_INTEGER = 10**12


def _is_refusal_or_failure(think_result: dict, reasoning_result: dict) -> bool:
    """Preserva marcadores estruturados e recusas textuais inequívocas."""
    for result in (think_result, reasoning_result):
        if (result.get("error") or result.get("success") is False
                or result.get("refused") is True
                or result.get("is_refusal") is True):
            return True
    answer = think_result.get("answer")
    if isinstance(answer, str):
        normalized = answer.lstrip().lower()
        return normalized.startswith(_WORD_PROBLEM_REFUSAL_PREFIXES)
    return False


def _one_step_word_problem(question: str) -> tuple[str, str] | None:
    """Retorna (operação, resposta) somente para modelos deliberadamente estreitos."""
    if not isinstance(question, str) or not question or len(question) > _WORD_PROBLEM_MAX_INPUT:
        return None
    text = question.lower()
    if re.search(r"[%€£]|\bpercent(?:age)?\b", text):
        return None

    matches = list(_WORD_PROBLEM_INTEGER.finditer(question))
    if len(matches) != 2:
        return None
    raw_values = [match.group(0).replace(",", "") for match in matches]
    values = [int(value) for value in raw_values]
    if any(value > _WORD_PROBLEM_MAX_INTEGER for value in values):
        return None
    first, second = values
    between = text[matches[0].end():matches[1].start()]
    asks_quantity = re.search(r"\bhow\s+(?:many|much)\b", text) is not None
    if not asks_quantity:
        return None
    asks_total = re.search(
        r"\b(?:altogether|in\s+all|in\s+total|total|combined|together)\b", text
    ) is not None

    division_cue = (
        re.search(r"\b(?:shared|split|divided|distributed)\s+equally\b", text)
        or re.search(r"\bequally\s+(?:among|between|into)\b", text)
    )
    asks_per_group = re.search(
        r"\bhow\s+(?:many|much)\b.{0,160}\b(?:each|per)\b", text
    ) is not None
    if division_cue:
        if not asks_per_group or second == 0 or first % second != 0:
            return None
        return "/", str(first // second)

    # Equal groups / unit rate: require an explicit aggregate question.
    if asks_total and re.search(r"\b(?:each|every|per)\b", text):
        try:
            answer = evaluate_expression(f"{first} * {second}")
        except (ArithmeticExpressionError, ZeroDivisionError):
            return None
        return "*", answer

    # Comparisons asking "how many more" have an unambiguous difference.
    if re.search(r"\bhow\s+many\s+more\b", text):
        return "-", str(abs(first - second))

    asks_remaining = re.search(
        r"\b(?:left|remaining|remain|still\s+have)\b", text
    ) is not None
    removes_quantity = re.search(
        r"\b(?:gave|gives|give|sold|sells|sell|spent|spends|spend|used|uses|use|"
        r"ate|eats|eat|lost|loses|lose|took|takes|take|removed|removes|remove)\b",
        between,
    ) is not None
    if asks_remaining and removes_quantity and first >= second:
        return "-", str(first - second)

    # In particular, "and" by itself is not enough to infer addition.
    if asks_remaining or re.search(r"\b(?:each|every|per)\b", text):
        return None
    if asks_total:
        try:
            answer = evaluate_expression(f"{first} + {second}")
        except (ArithmeticExpressionError, ZeroDivisionError):
            return None
        return "+", answer
    return None


def maybe_apply_one_step_word_problem(
    question: str,
    think_result: dict,
    reasoning_result: object,
) -> bool:
    """Aplica aritmética local apenas a dois inteiros e um padrão estreito.

    Entradas ambíguas, fora do conjunto coberto, com falha ou recusa continuam
    exatamente no fallback atual. Nenhum código ou modelo é executado.
    """
    if not isinstance(think_result, dict) or not isinstance(reasoning_result, dict):
        return False
    if _is_refusal_or_failure(think_result, reasoning_result):
        return False

    solved = _one_step_word_problem(question)
    if solved is None:
        return False
    operation, answer = solved
    think_result["answer"] = answer
    think_result["word_problem_evaluation"] = {
        "engine": "local_one_step_word_problem",
        "operation": operation,
        "result": answer,
        "scope": "strict_two_integer_one_step_templates",
    }
    activated_modules = think_result.get("modules_activated")
    if isinstance(activated_modules, list):
        if "local_word_problem" not in activated_modules:
            activated_modules.append("local_word_problem")
        think_result["modules_count"] = len(activated_modules)
    return True
