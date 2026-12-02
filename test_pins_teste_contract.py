"""Contrato da guarda pins_teste.sh.

Critérios da seção 9 de docs/agentes/PINS_TESTE_PRE_REGISTRO_2026-12-02.md.
O teste cria os repositórios no diretório temporário. Não abre SHA histórico.
"""

import hashlib
import subprocess
import tempfile
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parent
GUARD = ROOT / "tools" / "agente" / "pins_teste.sh"


def _init_repo(repo):
    subprocess.run(
        ["git", "init", "-q", "-b", "main", str(repo)],
        check=True,
        capture_output=True,
    )


def _commit(repo):
    subprocess.run(
        ["git", "-C", str(repo), "add", "-A"],
        check=True,
        capture_output=True,
    )
    subprocess.run(
        [
            "git", "-C", str(repo),
            "-c", "user.email=t@t",
            "-c", "user.name=t",
            "commit", "-q", "-m", "fx",
        ],
        check=True,
        capture_output=True,
    )


def _run(repo, *args):
    return subprocess.run(
        [str(GUARD), str(repo), *args],
        capture_output=True,
        text=True,
        timeout=30,
    )


class PinsTesteContract(unittest.TestCase):
    def test_fora_de_git_sai_3(self):
        with tempfile.TemporaryDirectory(prefix="pin-fora-") as tmp:
            path = Path(tmp)
            (path / "a.txt").write_text("x\n", encoding="utf-8")
            result = _run(path, "a.txt")
        self.assertEqual(result.returncode, 3, result.stdout + result.stderr)
        self.assertEqual(result.stdout, "")
        self.assertIn("fora de repositorio git", result.stderr)

    def test_hash_so_em_doc_sai_0_com_citado(self):
        with tempfile.TemporaryDirectory(prefix="pin-doc-") as tmp:
            repo = Path(tmp)
            _init_repo(repo)
            alvo = repo / "alvo.txt"
            alvo.write_text("conteudo alvo\n", encoding="utf-8")
            digest = hashlib.sha256(alvo.read_bytes()).hexdigest()
            (repo / "docs").mkdir()
            (repo / "docs" / "nota.md").write_text(f"citacao {digest}\n", encoding="utf-8")
            (repo / "docs" / "nota.txt").write_text(f"docs nao md {digest}\n", encoding="utf-8")
            (repo / "leia.md").write_text(f"citacao {digest}\n", encoding="utf-8")
            (repo / "outro.py").write_text(f"nao e teste {digest}\n", encoding="utf-8")
            _commit(repo)
            result = _run(repo, "alvo.txt")
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("CITADO ", result.stdout)
        self.assertIn("OK: sem pins", result.stdout)
        self.assertNotIn("PIN ", result.stdout)
        self.assertNotIn("outro.py", result.stdout)

    def test_hash_em_test_py_sai_4(self):
        with tempfile.TemporaryDirectory(prefix="pin-teste-") as tmp:
            repo = Path(tmp)
            _init_repo(repo)
            alvo = repo / "alvo.txt"
            alvo.write_text("conteudo alvo\n", encoding="utf-8")
            digest = hashlib.sha256(alvo.read_bytes()).hexdigest()
            (repo / "docs").mkdir()
            (repo / "docs" / "nota.md").write_text(f"citacao {digest}\n", encoding="utf-8")
            nested = repo / "nested"
            nested.mkdir()
            (nested / "test_dentro.py").write_text(f"pin aninhado {digest}\n", encoding="utf-8")
            (repo / "test_pin_contract.py").write_text(f"pin raiz {digest}\n", encoding="utf-8")
            _commit(repo)
            result = _run(repo, "alvo.txt")
        self.assertEqual(result.returncode, 4, result.stdout + result.stderr)
        self.assertIn(f"PIN alvo.txt ({digest}) em nested/test_dentro.py:", result.stdout)
        self.assertIn(f"PIN alvo.txt ({digest}) em test_pin_contract.py:", result.stdout)
        self.assertIn(f"CITADO alvo.txt ({digest}) em ", result.stdout)
        self.assertIn("Inclua a troca desses digests no pre-registro.", result.stdout)

    def test_arquivo_ausente_sai_3(self):
        with tempfile.TemporaryDirectory(prefix="pin-ausente-") as tmp:
            repo = Path(tmp)
            _init_repo(repo)
            (repo / "presente.txt").write_text("ok\n", encoding="utf-8")
            _commit(repo)
            result = _run(repo, "arquivo_inexistente.py")
        self.assertEqual(result.returncode, 3, result.stdout + result.stderr)
        self.assertIn("ausente:", result.stderr)

    def test_sem_arq_sai_3(self):
        with tempfile.TemporaryDirectory(prefix="pin-uso-") as tmp:
            result = _run(Path(tmp))
        self.assertEqual(result.returncode, 3, result.stdout + result.stderr)
        self.assertIn("uso: pins_teste.sh DIR ARQ...", result.stderr)


if __name__ == "__main__":
    unittest.main()
