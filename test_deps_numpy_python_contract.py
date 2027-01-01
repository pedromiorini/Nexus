"""Contrato: pins NumPy resolvíveis no Python 3.11 e alinhados ao lock do CI.

Pré-registro: docs/agentes/EVOLUCAO_2027-01-01_deps.md (commit anterior a este
arquivo). Sem rede. Só stdlib. O ambiente do lock 3.11 não instala packaging.

Fatos da base a5d56e2, CPython 3.11.18:
- requirements.txt declara numpy>=1.26,<3; o lock do CI pina numpy==2.4.6.
- requirements-dev.txt declara numpy==2.5.5, que o lock 2.4.6 não satisfaz.
- o diff da #307 sobe o piso para numpy>=2.6.0,<3 e pina numpy==2.6.0.

Hipóteses no pré-registro: H1–H5. C1–C6 devem passar no RED; N1 e N3 devem
falhar no RED por causa de numpy==2.5.5.
"""
from __future__ import annotations

import re
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent
LOCK = ROOT / "requirements-ci.lock"
RUNTIME = ROOT / "requirements.txt"
DEV = ROOT / "requirements-dev.txt"
PY311 = (3, 11)
LOCK_PIN_RE = re.compile(r"^numpy==([0-9]+(?:\.[0-9]+)*)\s*\\?\s*$")
SPEC_RE = re.compile(
    r"^(===|==|!=|<=|>=|<|>|~=)\s*([0-9]+(?:\.[0-9]+)*)(\.\*)?$"
)
MARKER_RE = re.compile(
    r"""^python_version\s*(===|==|!=|<=|>=|<|>)\s*['"]([0-9]+(?:\.[0-9]+)*)['"]$"""
)
PR307_RUNTIME = "numpy>=2.6.0,<3"
PR307_DEV = "numpy==2.6.0"


class ContractError(ValueError):
    """Falha fechada do verificador."""


def _require_text(value, label):
    if isinstance(value, bool) or not isinstance(value, str):
        raise ContractError(f"{label} deve ser texto")
    return value


def parse_version(text):
    raw = _require_text(text, "versão").strip()
    if not raw or not re.fullmatch(r"[0-9]+(?:\.[0-9]+)*", raw):
        raise ContractError(f"versão inválida: {text!r}")
    return tuple(int(part) for part in raw.split("."))


def _pad(left, right):
    width = max(len(left), len(right))
    return left + (0,) * (width - len(left)), right + (0,) * (width - len(right))


def cmp_version(left, right):
    a, b = _pad(left, right)
    return (a > b) - (a < b)


def parse_lock_numpy(text):
    body = _require_text(text, "lock")
    found = []
    for line in body.splitlines():
        match = LOCK_PIN_RE.match(line.strip())
        if match:
            found.append(parse_version(match.group(1)))
    if len(found) != 1:
        raise ContractError(f"lock deve pinar exatamente um numpy==; achados={found!r}")
    return found[0]


def _split_marker(line):
    if ";" not in line:
        return line.strip(), None
    req, marker = line.split(";", 1)
    return req.strip(), marker.strip()


def marker_active(marker, python_version):
    if marker is None or marker == "":
        return True
    text = _require_text(marker, "marcador").strip()
    if " and " in text or " or " in text:
        raise ContractError(f"marcador composto não suportado: {marker!r}")
    match = MARKER_RE.match(text)
    if not match:
        raise ContractError(f"marcador não suportado: {marker!r}")
    op, raw = match.group(1), match.group(2)
    return _compare(python_version, op, parse_version(raw))


def _compare(left, op, right):
    order = cmp_version(left, right)
    if op in {"==", "==="}:
        return order == 0
    if op == "!=":
        return order != 0
    if op == "<":
        return order < 0
    if op == "<=":
        return order <= 0
    if op == ">":
        return order > 0
    if op == ">=":
        return order >= 0
    raise ContractError(f"operador inválido: {op!r}")


def parse_requirement_line(line):
    text = _require_text(line, "linha").strip()
    if not text or text.startswith("#") or text.startswith("-"):
        return None
    req, marker = _split_marker(text)
    if not req.lower().startswith("numpy"):
        return None
    rest = req[5:].strip()
    if rest.startswith("["):
        raise ContractError("extras de numpy não suportados")
    specs = []
    if rest:
        for piece in rest.split(","):
            item = piece.strip()
            match = SPEC_RE.match(item)
            if not match:
                raise ContractError(f"especificador inválido: {item!r}")
            specs.append((match.group(1), parse_version(match.group(2)), bool(match.group(3))))
    return {"specs": specs, "marker": marker, "raw": text}


def iter_numpy_requirements(text):
    body = _require_text(text, "requirements")
    found = []
    for line in body.splitlines():
        parsed = parse_requirement_line(line)
        if parsed is not None:
            found.append(parsed)
    return found


def specifier_allows(version, specs):
    if not specs:
        return True
    for op, bound, wildcard in specs:
        if wildcard:
            raise ContractError("wildcard não suportado")
        if op == "~=":
            raise ContractError("~= não suportado")
        if not _compare(version, op, bound):
            return False
    return True


def lower_bound(specs):
    bound = None
    exclusive = False
    for op, value, wildcard in specs:
        if wildcard:
            raise ContractError("wildcard não suportado")
        if op in {">=", "==", "==="}:
            if bound is None or cmp_version(value, bound) > 0:
                bound = value
                exclusive = False
            elif cmp_version(value, bound) == 0 and op in {"==", "==="}:
                exclusive = False
        elif op == ">":
            if bound is None or cmp_version(value, bound) > 0 or (
                cmp_version(value, bound) == 0 and not exclusive
            ):
                bound = value
                exclusive = True
    return bound, exclusive


def lower_bound_exceeds_lock(specs, lock_version):
    bound, exclusive = lower_bound(specs)
    if bound is None:
        return False
    order = cmp_version(bound, lock_version)
    if exclusive:
        return order >= 0
    return order > 0


def active_numpy_requirements(text, python_version):
    active = []
    for item in iter_numpy_requirements(text):
        if marker_active(item["marker"], python_version):
            active.append(item)
    return active


def runtime_lower_bound_ok(runtime_text, lock_version):
    reqs = iter_numpy_requirements(runtime_text)
    if not reqs:
        raise ContractError("requirements.txt sem linha numpy")
    return all(not lower_bound_exceeds_lock(item["specs"], lock_version) for item in reqs)


def runtime_allows_lock(runtime_text, lock_version):
    reqs = iter_numpy_requirements(runtime_text)
    if not reqs:
        raise ContractError("requirements.txt sem linha numpy")
    return all(specifier_allows(lock_version, item["specs"]) for item in reqs)


def dev_active_compatible_with_lock(dev_text, lock_version, python_version):
    active = active_numpy_requirements(dev_text, python_version)
    if not active:
        return False
    return all(specifier_allows(lock_version, item["specs"]) for item in active)


def dev_active_lower_bound_ok(dev_text, lock_version, python_version):
    active = active_numpy_requirements(dev_text, python_version)
    if not active:
        return False
    return all(not lower_bound_exceeds_lock(item["specs"], lock_version) for item in active)


def combined_ok(runtime_text, dev_text, lock_text, python_version=PY311):
    lock_version = parse_lock_numpy(lock_text)
    return (
        runtime_lower_bound_ok(runtime_text, lock_version)
        and runtime_allows_lock(runtime_text, lock_version)
        and dev_active_compatible_with_lock(dev_text, lock_version, python_version)
        and dev_active_lower_bound_ok(dev_text, lock_version, python_version)
    )


def apply_pr307(runtime_text, dev_text):
    runtime = _require_text(runtime_text, "requirements")
    dev = _require_text(dev_text, "requirements-dev")
    new_runtime = []
    replaced_runtime = False
    for line in runtime.splitlines():
        parsed = parse_requirement_line(line)
        if parsed is not None:
            new_runtime.append(PR307_RUNTIME)
            replaced_runtime = True
        else:
            new_runtime.append(line)
    new_dev = []
    replaced_dev = False
    for line in dev.splitlines():
        parsed = parse_requirement_line(line)
        if parsed is not None:
            new_dev.append(PR307_DEV)
            replaced_dev = True
        else:
            new_dev.append(line)
    if not replaced_runtime or not replaced_dev:
        raise ContractError("não foi possível aplicar o diff da #307")
    return "\n".join(new_runtime) + "\n", "\n".join(new_dev) + "\n"


class DepsNumpyPythonContractTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.lock_text = LOCK.read_text(encoding="utf-8")
        cls.runtime_text = RUNTIME.read_text(encoding="utf-8")
        cls.dev_text = DEV.read_text(encoding="utf-8")
        cls.lock_version = parse_lock_numpy(cls.lock_text)

    def test_c1_lock_pins_one_numeric_numpy(self):
        self.assertEqual(self.lock_version, parse_version("2.4.6"))

    def test_c2_runtime_lower_bound_does_not_exceed_lock(self):
        self.assertTrue(runtime_lower_bound_ok(self.runtime_text, self.lock_version))

    def test_c3_lock_satisfies_runtime_specifier(self):
        self.assertTrue(runtime_allows_lock(self.runtime_text, self.lock_version))

    def test_c4_marker_activity_for_python_311(self):
        self.assertTrue(marker_active(None, PY311))
        self.assertTrue(marker_active('python_version < "3.12"', PY311))
        self.assertFalse(marker_active('python_version >= "3.12"', PY311))
        self.assertTrue(marker_active('python_version >= "3.12"', (3, 12)))

    def test_c5_parser_rejects_invalid_types(self):
        for bad in (True, False, None, b"numpy==2.4.6", 246):
            with self.subTest(bad=bad):
                with self.assertRaises(ContractError):
                    parse_requirement_line(bad)
                with self.assertRaises(ContractError):
                    parse_version(bad)
                with self.assertRaises(ContractError):
                    parse_lock_numpy(bad)
        for bad in (True, False, b'python_version < "3.12"', 311):
            with self.subTest(marker=bad):
                with self.assertRaises(ContractError):
                    marker_active(bad, PY311)

    def test_c6_pr307_diff_fails_combined_checker(self):
        runtime_307, dev_307 = apply_pr307(self.runtime_text, self.dev_text)
        self.assertFalse(
            combined_ok(runtime_307, dev_307, self.lock_text, PY311),
            "o diff da #307 deveria falhar o contrato",
        )
        self.assertFalse(runtime_lower_bound_ok(runtime_307, self.lock_version))
        self.assertFalse(
            dev_active_compatible_with_lock(dev_307, self.lock_version, PY311)
        )

    def test_n1_dev_lines_active_on_311_match_lock(self):
        self.assertTrue(
            dev_active_compatible_with_lock(self.dev_text, self.lock_version, PY311)
        )

    def test_n2_dev_has_numpy_line_active_on_311(self):
        active = active_numpy_requirements(self.dev_text, PY311)
        self.assertGreaterEqual(len(active), 1)

    def test_n3_dev_active_lower_bound_does_not_exceed_lock(self):
        self.assertTrue(
            dev_active_lower_bound_ok(self.dev_text, self.lock_version, PY311)
        )


if __name__ == "__main__":
    unittest.main()
