# Evolução controlada — 2026-12-10 — mutantes da guarda de bool exato

Handoff desta rodada. `CONTINUATION.md` não foi editado: a autorização do dono o deixa intocado, e o arquivo está no diff do branch `origin/axis/post62-extraction-20261106`. O bloco `NEXUS-CURRENT-STATE` dos quatro documentos de estado não foi reescrito. `NEXUS_EVIDENCE.md`, `NEXUS_KNOWLEDGE.md` e `SECURITY_TRIAGE.md` não foram editados. `docs/agentes/EVOLUCAO_2026-12-10.md` não foi editado. `docs/agentes/REGISTRO_AGENTES.yaml` não foi editado. Esta seção não é evidência de capacidade.

- **Data:** 2026-12-10
- **Branch:** `cursor/mutantes-flag-bool-32a4`
- **Base:** `1e3a82d2d6ce8b47dc4dc8a1f6296dcf4ef5c9b9` (`origin/main`; `git rev-parse` dos dois no início, depois de `git fetch origin main`)
- **Agent-Id:** `grok-bot`
- **Instruções:** SHA-256 `8f03762d2a2d128eea955597f1b55210e387c08385bdc5544514ea2f39701b5d` no ponto de entrada e no artefato `docs/agentes/versoes/3.4.2/8f03762d2a2d128eea955597f1b55210e387c08385bdc5544514ea2f39701b5d.md`. `cmp` saiu 0. Versão aceita `3.4.2`, já no registro de `grok-bot`. A Constituição prevalece.
- **Commits anteriores deste branch:** `e29bdce9909c5ceb6472e79856114ccf19a68c5e` (pré-registro congelado e claim), `27a9613` (teste novo em RED, produção ainda a de `1e3a82d`) e `010dde8` (adições em `tools/targeted_mutation.py` e a linha autorizada da opção A). Este arquivo entra no commit que devolve `CLAIMS.yaml` a `claims: []`.

## Coordenação

`list_pull_requests` state open devolveu `[]`. Claims na `main`: `claims: []`. `bash tools/agente/predeleg.sh HEAD origin/main` saiu 0 (`OK: sem conflito`). `validar_registro.py --expirados aviso` saiu 0, só os dois avisos de versão 3.4.1 de `cursor-grok-4-7` e `cursor-grok-4-7-il`. Esses aceites não foram alterados.

PRs #38 a #50 e #60 não foram comentadas, fechadas, rebaseadas nem tiveram branches apagadas. O branch `origin/axis/post62-extraction-20261106` está 89 commits atrás e 2 à frente, sem PR aberta. Os 2 commits dele tocam `AUDIT_REALITY_REPORT.md`, `CONTINUATION.md`, `audit_reality.json`, `core/constitutional_brain.py`, `core/system_health_diagnostics.py`, `test_reality_audit.py`, `test_system_health_diagnostics_contract.py`, `test_system_health_diagnostics_extraction_contract.py` e `tools/reality_audit.py`. Nenhum desses arquivos foi editado nesta rodada. `tools/targeted_mutation.py` está no escopo do Axis; o dono autorizou a exceção pontual de só adições.

Tensão com a regra 7 e a §11.3: o handoff iria para `CONTINUATION.md`. A autorização o proíbe. O registro ficou neste arquivo e no pré-registro `docs/agentes/MUTANTE_CONSOLIDATE_FLAG_BOOL_PRE_REGISTRO_2026-12-10.md`, onde C1–C5 e N1–N9 foram congelados antes da edição de produção. N2, que o plano tinha medido como falha (`102 != 100`), ficou resolvida pela opção A autorizada: uma linha em `test_targeted_mutation_guards_contract.py`.

`docs/agentes/CLAIMS.yaml` ganhou um claim de `grok-bot` no primeiro commit (`expira_em: 2026-12-13T16:00:00+00:00`; arquivos `tools/targeted_mutation.py`, `test_targeted_mutation_guards_contract.py`, `test_incremental_flag_mutants_contract.py`, o pré-registro, este handoff e `docs/agentes/CLAIMS.yaml`). `PY=/tmp/nexus-ci/bin/python bash tools/agente/claims_contrato.sh .` com esse claim saiu 0: `OK: 1 claim(s) ativo(s), nenhum contrato de lista vazia`. Este commit devolve `claims: []` (§9C.3). Esta rodada não marca o PR como pronto e não mescla.

## Fenômeno

Em `1e3a82d`, `RealIncrementalLearner.consolidate_learning` recusa tipo que não seja bool exato antes de `start_time = time.time()` e de `self.total_consolidations += 1`:

```python
if type(run_pattern_detection) is not bool:
    raise TypeError("run_pattern_detection must be bool")
if type(run_decay) is not bool:
    raise TypeError("run_decay must be bool")
```

O catálogo dirigido tinha 100 nomes distintos e não citava `incremental_learner.py`. O blob de identidade do prefixo de 100 (nome, alvo, needle, replacement, tests; campos separados por NUL) tinha SHA-256 `036e8efd052841a8a0a7573967f8f410fab3c25f17d800dad423839d7ea303e2`, medido de novo em CPython 3.11.18. `tools/cognitivo_mutation.py` tinha 1146 mutantes, 33 com prefixo `il_`, e nenhum dos dois nomes novos. Cada needle casava exatamente uma vez. `pins_teste.sh . tools/targeted_mutation.py` saiu 0.

Os dois mutantes removem só as duas linhas da guarda correspondente. `incremental_learner.py` não foi editado.

### Hipóteses

- **H1.** Remover cada guarda faz o contrato da #254 falhar por comportamento (`killed`). Sobreviveu nesta corrida: os dois saíram `killed` em `classify_result`, com `rc=1`, `Ran 6` e `FAILED (failures=28)`.
- **H2.** Cada needle casa uma vez e o arquivo mutado compila. Sobreviveu: o contrato novo (`test_c3`) passou, `compile()` saiu sem `SyntaxError` e o gate dirigido teve `not_applied` 0.
- **H3.** Os 100 antigos continuam `killed` e a identidade do prefixo não muda. Sobreviveu: SHA-256 do prefixo igual ao congelado, os 102 `exit_code` são 1, suíte `Ran 1848` verde. O único `test_*.py` já existente no diff é a linha da opção A.
- **H4.** Nenhum teste existente precisa mudar. Continua falsificada, como no plano. A corrida usou a opção A autorizada.

## RED e GREEN

Python 3.11.18 em `/tmp/nexus-ci` (`uv python install 3.11`; `python -m pip install --require-hashes -r requirements-ci.lock`). Ruff 0.17.6, Bandit 1.9.4, Coverage 7.17.5, Hypothesis 6.170.17, NumPy 2.4.6. `PYTHONPATH=.`. `NEXUS_AUDIT_DB` fora do repo. `LC_ALL=C`.

RED, produção ainda a de `1e3a82d` (commit `27a9613`, sem os mutantes):

```sh
PYTHONPATH=. NEXUS_AUDIT_DB=/tmp/nexus_audit_red.sqlite3 LC_ALL=C \
  /tmp/nexus-ci/bin/python -m unittest -v test_incremental_flag_mutants_contract.py
```

Saída 1. `Ran 5 tests in 0.001s`. `FAILED (failures=2, errors=3)`. Falhas: `test_c1` (`AssertionError: 0 != 1` no nome `il_consolidate_pattern_flag_exact_bool`) e `test_n1` (`AssertionError: 100 not greater than or equal to 102`). Erros: `test_c2`, `test_c3` e `test_c4`, `KeyError: 'il_consolidate_pattern_flag_exact_bool'`.

GREEN, o mesmo comando depois das adições (commit `010dde8`): `Ran 5 tests in 0.003s`, saída 0, `OK`.

Classificação (`tools.cognitivo_mutation.run_tests_full` + `classify_result`), cada mutante numa cópia com só a sua troca. Linha de base de `test_incremental_flag_bool_contract.py`, sem mutação: `Ran 6 tests in 0.975s`, `OK`, saída 0.

| mutante | compile | rc | classify_result | resumo |
|---|---|---|---|---|
| `il_consolidate_pattern_flag_exact_bool` | ok | 1 | killed | `Ran 6`, `FAILED (failures=28)` |
| `il_consolidate_decay_flag_exact_bool` | ok | 1 | killed | `Ran 6`, `FAILED (failures=28)` |

## Gates neste ambiente

- Ruff `check core vita tools test_*.py benchmarks/nexus_pomdp_benchmark_v2.py`: saída 0, `All checks passed!`. `compileall -q` dos mesmos caminhos: saída 0.
- `bash tools/agente/pins_teste.sh . tools/targeted_mutation.py test_targeted_mutation_guards_contract.py test_incremental_flag_mutants_contract.py docs/agentes/CLAIMS.yaml docs/agentes/MUTANTE_CONSOLIDATE_FLAG_BOOL_PRE_REGISTRO_2026-12-10.md`: `OK: sem pins`, saída 0.
- Suíte `python -m unittest discover -p 'test_*.py'`: `Ran 1848 tests in 93.131s`, `OK (expected failures=5)`, saída 0.
- `python tools/targeted_mutation.py`: `{"declared": 102, "applicable": 102, "killed": 102, "survived": 0, "not_applied": 0, "score_percent": 100.0}`, saída 0. Os 102 `exit_code` são 1. Nenhum 124. Soma de `duration_seconds` dos 102: 206,8 s. Os dois novos estão `killed` com `exit_code` 1.
- Shards, cada um com `--jobs 2`, em paralelo com o gate dirigido (o CI não passa `--jobs`; o default de lá é `min(núcleos, 8)`):
  - `--shard 1/3`: `declared` 382, `killed` 382, `survived` 0, `not_applied` 0, `harness_failure` 0, `inconclusive` 0, `catalog_total` 1146, saída 0.
  - `--shard 2/3`: os mesmos zeros e 382 `killed`, `catalog_total` 1146, saída 0.
  - `--shard 3/3`: os mesmos zeros e 382 `killed`, `catalog_total` 1146, saída 0.
  - Soma 1146 `killed`. `len(cm.MUTATIONS)` continua 1146. `tools/cognitivo_mutation.py` e `tools/cognitivo_eval.py` não foram editados.
- Identidade do prefixo de 100, depois das adições: SHA-256 `036e8efd052841a8a0a7573967f8f410fab3c25f17d800dad423839d7ea303e2`.
- `PY=/tmp/nexus-ci/bin/python bash tools/agente/artefatos_drift.sh .` neste tree, já com `claims: []` e este arquivo: saída 0. Bandit e `reality_audit` não pediram commit de relatório.
- `PY=/tmp/nexus-ci/bin/python bash tools/agente/claims_contrato.sh .`: `OK: sem claims ativos`, saída 0.
- `PY=/tmp/nexus-ci/bin/python bash tools/agente/claim_saida.sh . grok-bot`: `OK: nenhum claim de grok-bot (0 claim(s) de outros agentes)`, saída 0. A mesma guarda será repetida no head já commitado, antes do push.

## Limitações

- O gate `targeted_mutation.py` continua contando qualquer `rc != 0`, inclusive timeout 124, como morte. Nesta corrida os 102 tiveram `exit_code` 1. A classificação `killed` dos dois novos foi conferida à parte, na saída integral, com `classify_result`.
- `--jobs 2` nos shards locais não é o comando byte a byte do workflow. O placar (1146 `killed`, saída 0) é o que N3 pede. O job hospedado é o que confirma o comando do CI.
- Os três mutantes opcionais do plano não entraram (N9).
- A suíte com coverage e os pisos `--fail-under` do workflow não rodou aqui. O job `contract-gate` do CI roda.

## Não verificado neste commit

CI hospedado (N6: 8 de 8, inclusive o gate de mutação e os 3 shards). Python 3.12 e 3.13 locais (o workflow de compatibilidade os roda). actionlint e zizmor locais. Nenhum verificador desta sessão falhou depois das adições; `docs/agentes/LICOES_APRENDIDAS.md` não recebeu entrada nova.
