"""Contrato da guarda ``tools/agente/predeleg.sh`` e da biblioteca comum.

Critérios congelados no pré-registro
``docs/agentes/PREDELEG_BASE_VIVA_UNIFICACAO_PRE_REGISTRO_2026-12-02.md``
(seções 4, 5, 8 e 9). Os onze métodos de comportamento descrevem a saída
medida em ``a33d140``. Os três estruturais exigem ``merge_tree_comum.sh`` e
o shim; falham enquanto a cópia em ``replay/`` ainda é byte-idêntica.

Saídas do ``predeleg``: 0 sem conflito ou só ``.md``; 2 conflito de código;
3 hash inexistente. Sem argumentos o bash sai 1. Fora de um repositório e
sem ``R``, sai 128. O ``base_viva`` no mesmo conflito continua 9.
Git sem ``merge-tree --write-tree`` (git < 2.38) pula os casos que o invocam.
"""
from __future__ import annotations

import os
import stat
import subprocess
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PREDELEG = ROOT / "tools" / "agente" / "predeleg.sh"
BASE_VIVA = ROOT / "tools" / "agente" / "base_viva.sh"
LIBRARY = ROOT / "tools" / "agente" / "merge_tree_comum.sh"
SHIM = ROOT / "tools" / "agente" / "replay" / "predeleg.sh"
NEEDLE = "git merge-tree --write-tree"
BANNERS = ("PARAR:", "AVISO:", "base_viva:", "OK: sem conflito", "exit 2", "exit 9")


def _write_tree_supported() -> bool:
    proc = subprocess.run(
        ["git", "merge-tree", "-h"],
        capture_output=True,
        text=True,
        check=False,
    )
    return "--write-tree" in (proc.stdout + proc.stderr)


def _git(repo: Path, *args: str) -> None:
    proc = subprocess.run(
        [
            "git",
            "-c",
            "user.name=predeleg",
            "-c",
            "user.email=predeleg@example.invalid",
            "-c",
            "commit.gpgsign=false",
            *args,
        ],
        cwd=repo,
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        raise AssertionError(
            f"git {args!r} rc={proc.returncode}\n{proc.stdout}\n{proc.stderr}"
        )


def _run(
    script: Path,
    args: list[str],
    *,
    cwd: Path,
    repo: Path | None,
) -> subprocess.CompletedProcess[str]:
    env = {
        "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
        "LC_ALL": "C.UTF-8",
        "LANG": "C.UTF-8",
    }
    if repo is not None:
        env["R"] = str(repo)
    return subprocess.run(
        [os.fspath(script), *args],
        cwd=cwd,
        capture_output=True,
        text=True,
        check=False,
        env=env,
    )


class PredelegGuardContract(unittest.TestCase):
    def setUp(self) -> None:
        if not _write_tree_supported():
            self.skipTest(
                "git sem merge-tree --write-tree (git < 2.38); contrato pulado"
            )
        self.assertTrue(PREDELEG.is_file(), "predeleg.sh ausente")

    def _repo(self) -> Path:
        tmp = tempfile.TemporaryDirectory(prefix="nexus-predeleg-")
        self.addCleanup(tmp.cleanup)
        repo = Path(tmp.name)
        _git(repo, "init", "-q", "-b", "main")
        return repo

    def _diverge(
        self,
        repo: Path,
        conflict: list[str],
        stable: list[str] | None = None,
    ) -> None:
        names = [*conflict, *(stable or [])]
        for name in names:
            (repo / name).write_text("base\n", encoding="utf-8")
        _git(repo, "add", "--", *names)
        _git(repo, "commit", "-q", "-m", "base")
        _git(repo, "checkout", "-q", "-b", "topic")
        for name in conflict:
            (repo / name).write_text("topic\n", encoding="utf-8")
        _git(repo, "add", "--", *conflict)
        _git(repo, "commit", "-q", "-m", "topic")
        _git(repo, "checkout", "-q", "main")
        for name in conflict:
            (repo / name).write_text("main\n", encoding="utf-8")
        _git(repo, "add", "--", *conflict)
        _git(repo, "commit", "-q", "-m", "main")

    def test_clean_is_0_and_ok_sem_conflito(self) -> None:
        repo = self._repo()
        (repo / "a.txt").write_text("base\n", encoding="utf-8")
        (repo / "b.txt").write_text("base\n", encoding="utf-8")
        _git(repo, "add", "--", "a.txt", "b.txt")
        _git(repo, "commit", "-q", "-m", "base")
        _git(repo, "checkout", "-q", "-b", "topic")
        (repo / "b.txt").write_text("topic\n", encoding="utf-8")
        _git(repo, "add", "--", "b.txt")
        _git(repo, "commit", "-q", "-m", "topic")
        _git(repo, "checkout", "-q", "main")
        (repo / "a.txt").write_text("main\n", encoding="utf-8")
        _git(repo, "add", "--", "a.txt")
        _git(repo, "commit", "-q", "-m", "main")

        proc = _run(PREDELEG, ["topic", "main"], cwd=repo, repo=repo)

        self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
        self.assertEqual(proc.stdout, "OK: sem conflito\n")
        self.assertEqual(proc.stderr, "")

    def test_md_only_is_0_and_aviso_joins_names_with_spaces(self) -> None:
        repo = self._repo()
        self._diverge(repo, ["only.md", "other.md"])

        proc = _run(PREDELEG, ["topic", "main"], cwd=repo, repo=repo)

        self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
        self.assertEqual(
            proc.stdout,
            "AVISO: conflito so em docs de handoff: only.md other.md\n",
        )
        self.assertEqual(proc.stderr, "")

    def test_code_conflict_is_2_and_hides_md(self) -> None:
        repo = self._repo()
        self._diverge(repo, ["code.txt", "doc.md"])

        proc = _run(PREDELEG, ["topic", "main"], cwd=repo, repo=repo)

        self.assertEqual(proc.returncode, 2, proc.stdout + proc.stderr)
        self.assertEqual(
            proc.stdout,
            "PARAR: conflito de codigo previsto: code.txt\n",
        )
        self.assertNotIn("doc.md", proc.stdout)
        self.assertEqual(proc.stderr, "")

    def test_twenty_one_code_files_are_not_capped(self) -> None:
        repo = self._repo()
        names = [f"c{index:02d}.txt" for index in range(21)]
        self._diverge(repo, names)

        proc = _run(PREDELEG, ["topic", "main"], cwd=repo, repo=repo)
        viva = _run(BASE_VIVA, ["topic", "main"], cwd=repo, repo=repo)

        self.assertEqual(proc.returncode, 2, proc.stdout + proc.stderr)
        self.assertEqual(
            proc.stdout,
            "PARAR: conflito de codigo previsto: " + "\n".join(names) + "\n",
        )
        self.assertEqual(viva.returncode, 9, viva.stdout + viva.stderr)
        listed = [line for line in viva.stdout.splitlines() if line.endswith(".txt")]
        self.assertEqual(listed, names[:20])
        self.assertNotIn(names[20], listed)

    def test_uppercase_md_suffix_is_code(self) -> None:
        repo = self._repo()
        self._diverge(repo, ["Note.MD"])

        proc = _run(PREDELEG, ["topic", "main"], cwd=repo, repo=repo)

        self.assertEqual(proc.returncode, 2, proc.stdout + proc.stderr)
        self.assertEqual(
            proc.stdout,
            "PARAR: conflito de codigo previsto: Note.MD\n",
        )

    def test_quoted_code_name_does_not_glob(self) -> None:
        repo = self._repo()
        self._diverge(repo, ["*"], stable=["other.txt"])

        proc = _run(PREDELEG, ["topic", "main"], cwd=repo, repo=repo)

        self.assertEqual(proc.returncode, 2, proc.stdout + proc.stderr)
        self.assertEqual(proc.stdout, "PARAR: conflito de codigo previsto: *\n")
        self.assertNotIn("other.txt", proc.stdout)

    def test_unquoted_aviso_globs_against_cwd(self) -> None:
        repo = self._repo()
        self._diverge(repo, ["*.md"], stable=["keep.md"])

        proc = _run(PREDELEG, ["topic", "main"], cwd=repo, repo=repo)

        self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
        self.assertEqual(
            proc.stdout,
            "AVISO: conflito so em docs de handoff: *.md keep.md\n",
        )

    def test_missing_hash_is_3_and_git_fatal_stays_on_stderr(self) -> None:
        repo = self._repo()
        (repo / "a.txt").write_text("base\n", encoding="utf-8")
        _git(repo, "add", "--", "a.txt")
        _git(repo, "commit", "-q", "-m", "base")

        proc = _run(PREDELEG, ["deadbeef", "main"], cwd=repo, repo=repo)

        self.assertEqual(proc.returncode, 3, proc.stdout + proc.stderr)
        self.assertEqual(proc.stdout, "PARAR: hash inexistente\n")
        self.assertEqual(
            proc.stderr,
            "fatal: Not a valid object name deadbeef^{commit}\n",
        )

    def test_missing_args_exit_1_unbound(self) -> None:
        repo = self._repo()
        none = _run(PREDELEG, [], cwd=repo, repo=repo)
        one = _run(PREDELEG, ["HEAD"], cwd=repo, repo=repo)

        self.assertEqual(none.returncode, 1, none.stdout + none.stderr)
        self.assertEqual(none.stdout, "")
        self.assertTrue(
            none.stderr.endswith(
                "tools/agente/predeleg.sh: line 4: $1: unbound variable\n"
            ),
            none.stderr,
        )
        self.assertEqual(one.returncode, 1, one.stdout + one.stderr)
        self.assertTrue(
            one.stderr.endswith(
                "tools/agente/predeleg.sh: line 4: $2: unbound variable\n"
            ),
            one.stderr,
        )

    def test_outside_repo_without_R_exits_128(self) -> None:
        tmp = tempfile.TemporaryDirectory(prefix="nexus-predeleg-noroot-")
        self.addCleanup(tmp.cleanup)

        proc = _run(PREDELEG, ["HEAD", "HEAD"], cwd=Path(tmp.name), repo=None)

        self.assertEqual(proc.returncode, 128, proc.stdout + proc.stderr)
        self.assertEqual(proc.stdout, "")
        self.assertIn("fatal: not a git repository", proc.stderr)
        self.assertNotIn("PARAR:", proc.stdout)

    def test_base_viva_same_fixture_stays_9_when_predeleg_is_0_or_2(self) -> None:
        md_repo = self._repo()
        self._diverge(md_repo, ["only.md", "other.md"])
        md_pre = _run(PREDELEG, ["topic", "main"], cwd=md_repo, repo=md_repo)
        md_viva = _run(BASE_VIVA, ["topic", "main"], cwd=md_repo, repo=md_repo)

        self.assertEqual(md_pre.returncode, 0, md_pre.stdout + md_pre.stderr)
        self.assertEqual(md_viva.returncode, 9, md_viva.stdout + md_viva.stderr)
        self.assertEqual(
            md_viva.stdout,
            "base_viva: CONFLITO com main:\nonly.md\nother.md\n",
        )

        code_repo = self._repo()
        self._diverge(code_repo, ["code.txt", "doc.md"])
        code_pre = _run(PREDELEG, ["topic", "main"], cwd=code_repo, repo=code_repo)
        code_viva = _run(BASE_VIVA, ["topic", "main"], cwd=code_repo, repo=code_repo)

        self.assertEqual(code_pre.returncode, 2, code_pre.stdout + code_pre.stderr)
        self.assertEqual(code_viva.returncode, 9, code_viva.stdout + code_viva.stderr)
        self.assertEqual(
            code_viva.stdout,
            "base_viva: CONFLITO com main:\ncode.txt\ndoc.md\n",
        )


class PredelegStructureContract(unittest.TestCase):
    """Falham até a biblioteca e o shim existirem. Não chamam merge-tree."""

    def test_library_is_only_merge_tree_call_site(self) -> None:
        self.assertTrue(LIBRARY.is_file(), "merge_tree_comum.sh ausente")
        hits = sorted(
            str(path.relative_to(ROOT))
            for path in (ROOT / "tools" / "agente").rglob("*.sh")
            if NEEDLE in path.read_text(encoding="utf-8")
        )
        self.assertEqual(hits, ["tools/agente/merge_tree_comum.sh"])

    def test_library_sets_no_shell_option_and_prints_no_banner(self) -> None:
        self.assertTrue(LIBRARY.is_file(), "merge_tree_comum.sh ausente")
        text = LIBRARY.read_text(encoding="utf-8")
        for line in text.splitlines():
            self.assertFalse(line.startswith("set "), line)
        for banner in BANNERS:
            self.assertNotIn(banner, text, banner)
        mode = LIBRARY.stat().st_mode
        self.assertFalse(mode & stat.S_IXUSR, "biblioteca não é executável")

    def test_replay_shim_execs_canonical_and_is_not_byte_copy(self) -> None:
        self.assertNotEqual(
            PREDELEG.read_bytes(),
            SHIM.read_bytes(),
            "replay/predeleg.sh ainda é cópia byte-idêntica do canônico",
        )
        text = SHIM.read_text(encoding="utf-8")
        self.assertIn("exec", text)
        self.assertIn("tools/agente/predeleg.sh", text)
        self.assertNotIn("merge-tree", text)
        listed = subprocess.run(
            ["git", "ls-files", "-s", "--", "tools/agente/replay/predeleg.sh"],
            cwd=ROOT,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertTrue(
            listed.stdout.startswith("100755 "),
            listed.stdout,
        )


if __name__ == "__main__":
    unittest.main()
