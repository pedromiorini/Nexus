"""Contrato: claims[].expira_em exige texto RFC 3339 com fuso e preserva frações.

Sonda na main 71e5238a33345179bf4f239d29677e7922fdc5a1, CPython 3.12.3:
- `_parse_time('2026-10-22T00:00:00')` devolve datetime naive promovido a UTC.
- `_parse_time('2026-10-22')` também é aceito e promovido a UTC.
- `_parse_time(True)` levanta ValueError (`Invalid isoformat string: 'True'`).
- `2026-10-21T15:00:00.0000001Z` e `...0000009Z` truncam para o mesmo instante
  que `datetime(2026, 10, 21, 15, 0, tzinfo=timezone.utc)`, então ambos
  comparam como expirados.

Hipóteses:
- H1: expira_em já exige texto RFC 3339 com fuso explícito e recusa data só,
  timestamp sem fuso, formatos alternativos e tipos que não são texto, sem
  levantar exceção para o chamador. Falsifica se um valor inválido for aceito
  ou se validate/main levantarem.
- H2: timestamps aware com offset ou Z já são comparados pelo instante.
  Falsifica se um offset equivalente a NOW deixar de expirar ou se um
  instante posterior a NOW expirar.
- H3: frações com mais de seis dígitos já preservam a ordem submicrosegundo.
  Falsifica se `.0000001Z` em NOW for tratado como expirado, ou se
  `.0000009Z` em NOW+1µs deixar de expirar.
- H4: a CLI já relata expira_em inválido como erro estruturado
  `claim[i]: expira_em ...` e sai 1. Falsifica se a CLI levantar ou omitir
  esse prefixo.

Os casos novos abaixo são os que a PR #280 acrescentou em
test_agent_registry_contract.py, reancorados neste arquivo separado.
"""
import hashlib
import json
import shutil
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from datetime import date, datetime, timezone
from io import StringIO
from pathlib import Path

import yaml

from tools.agente.validar_registro import ROOT, main, validate

NOW = datetime(2026, 10, 21, 15, 0, tzinfo=timezone.utc)
REG = Path("docs/agentes/REGISTRO_AGENTES.yaml")
CLA = Path("docs/agentes/CLAIMS.yaml")


class AgentRegistryExpiraEmRfc3339Contract(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp)
        (self.tmp / "docs/agentes/schema").mkdir(parents=True)
        shutil.copy(ROOT / "docs/agentes/schema/registro_agentes.schema.json", self.tmp / "docs/agentes/schema/")
        instr = self.tmp / "docs/agentes/INSTR.md"
        instr.write_text("instrucoes v9\n", encoding="utf-8")
        self.reg = {
            "schema_version": 1,
            "instrucoes_atuais": {"arquivo": "docs/agentes/INSTR.md", "versao": "9"},
            "agentes": [self._agent("a"), self._agent("b")],
        }
        self.claims = {"schema_version": 1, "claims": [
            self._claim("a", ["core/x.py"]), self._claim("b", ["docs/y.md"])]}

    def _agent(self, ident):
        digest = hashlib.sha256(b"instrucoes v9\n").hexdigest()
        return {"id": ident, "operador": "op", "ferramenta": "t", "modelo": "m",
                "instrucoes": {"arquivo": "docs/agentes/INSTR.md", "sha256": digest, "versao_aceita": "9"},
                "skills": [], "escopo_arquivos": [], "limites": [], "contato": "c", "last_seen": "2026-10-21"}

    @staticmethod
    def _claim(agent, files, expires="2026-10-22T00:00:00+00:00"):
        return {"agente": agent, "tarefa": "t", "arquivos": files, "expira_em": expires}

    def _run(self, expired_as_warning=False, now=NOW):
        (self.tmp / REG).write_text(yaml.safe_dump(self.reg), encoding="utf-8")
        (self.tmp / CLA).write_text(yaml.safe_dump(self.claims), encoding="utf-8")
        return validate(self.tmp, REG, CLA, now, expired_as_warning)

    def test_schema_declares_expira_em_as_datetime_string(self):
        schema = json.loads((self.tmp / "docs/agentes/schema/registro_agentes.schema.json").read_text())
        claim = schema["$defs"]["claim"]
        self.assertEqual(claim["properties"]["expira_em"], {"type": "string", "format": "date-time"})

    def test_claim_expiration_requires_rfc3339_text_with_explicit_timezone(self):
        invalid = (
            "2026-10-22",
            "2026-10-22T00:00:00",
            "2026-10-22 00:00:00+00:00",
            "20261022T00:00:00+00:00",
            "2026-10-22T00:00:00+0000",
            "2026-10-22T00:00:00+24:00",
            "2026-02-30T00:00:00Z",
            True,
            False,
            [],
            {},
            1,
            None,
            date(2026, 10, 22),
            datetime(2026, 10, 22),
            datetime(2026, 10, 22, tzinfo=timezone.utc),
        )
        for value in invalid:
            with self.subTest(value=value):
                self.claims["claims"][0]["expira_em"] = value
                try:
                    errors, warnings = self._run()
                except Exception as exc:
                    self.fail(f"validate lançou {type(exc).__name__} para expira_em={value!r}: {exc}")
                self.assertTrue(any("expira_em" in error for error in errors), errors)
                self.assertEqual(warnings, [])

    def test_valid_aware_claim_expirations_keep_offset_and_z_semantics(self):
        for value in (
            "2026-10-22T00:00:00+00:00",
            "2026-10-22T00:00:00Z",
            "2026-10-22t00:00:00z",
            "2026-10-22T03:00:00+03:00",
            "2026-10-22T00:00:00.123456-04:00",
        ):
            with self.subTest(value=value):
                self.claims["claims"][0]["expira_em"] = value
                self.assertEqual(self._run(), ([], []))

    def test_aware_claim_expiration_is_compared_by_instant(self):
        cases = (
            ("2026-10-21T16:00:00+01:00", True),
            ("2026-10-21T17:00:00+01:00", False),
        )
        for value, expired in cases:
            with self.subTest(value=value):
                self.claims["claims"][0]["expira_em"] = value
                errors, _ = self._run()
                self.assertEqual(any("expirado" in error for error in errors), expired, errors)

    def test_submicrosecond_claim_expirations_keep_exact_ordering(self):
        cases = (
            ("2026-10-21T15:00:00.0000001Z", NOW, False),
            ("2026-10-21T15:00:00.00000010Z", NOW, False),
            ("2026-10-21T17:00:00.0000001+02:00", NOW, False),
            ("2026-10-21T15:00:00.0000009Z", NOW.replace(microsecond=1), True),
            ("2026-10-21T15:00:00.0000010Z", NOW.replace(microsecond=1), True),
            ("2026-10-21T15:00:00.0000011Z", NOW.replace(microsecond=1), False),
        )
        for value, now, expired in cases:
            with self.subTest(value=value, now=now):
                self.claims["claims"][0]["expira_em"] = value
                errors, _ = self._run(now=now)
                self.assertEqual(any("expirado" in error for error in errors), expired, errors)

    def test_invalid_claim_expiration_is_reported_by_cli(self):
        self.claims["claims"][0]["expira_em"] = "2026-10-22T00:00:00"
        (self.tmp / REG).write_text(yaml.safe_dump(self.reg), encoding="utf-8")
        (self.tmp / CLA).write_text(yaml.safe_dump(self.claims), encoding="utf-8")
        stderr = StringIO()
        stdout = StringIO()
        with redirect_stderr(stderr), redirect_stdout(stdout):
            rc = main([
                "--root", str(self.tmp), "--registro", str(REG), "--claims", str(CLA),
                "--agora", NOW.isoformat(),
            ])
        self.assertEqual(rc, 1)
        self.assertIn("ERRO: claim[0] a: expira_em", stderr.getvalue())
        self.assertIn("registro de agentes: FALHOU", stdout.getvalue())


if __name__ == "__main__":
    unittest.main()
