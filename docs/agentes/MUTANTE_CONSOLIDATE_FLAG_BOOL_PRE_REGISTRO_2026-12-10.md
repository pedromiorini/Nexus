# Pré-registro: mutantes da guarda de bool exato de `consolidate_learning`

Status: critérios C1–C5 e N1–N9 congelados neste commit, depois da autorização do dono e antes de qualquer edição de `tools/targeted_mutation.py`. Se um critério falhar depois da correção mínima, a corrida para e relata opções. Não se afrouxa critério.

Base: `1e3a82d2d6ce8b47dc4dc8a1f6296dcf4ef5c9b9` (`main`; `git rev-parse HEAD` e `git rev-parse origin/main` no início da corrida, os dois iguais a esse SHA, depois de `git fetch origin main`).
Data: 2026-12-10. Agent-Id: `grok-bot`.
Instruções lidas: artefato `docs/agentes/versoes/3.4.2/8f03762d2a2d128eea955597f1b55210e387c08385bdc5544514ea2f39701b5d.md`, SHA-256 `8f03762d2a2d128eea955597f1b55210e387c08385bdc5544514ea2f39701b5d`, versão aceita `3.4.2`. Nesta corrida, `sha256sum` do ponto de entrada `docs/agentes/INSTRUCOES_AGENTE_NEXUS_v3.md` devolveu o mesmo SHA e `cmp` dos dois saiu 0. `grok-bot` já está no registro com esse trio. Este commit não edita `docs/agentes/REGISTRO_AGENTES.yaml`.

Ambiente desta corrida: CPython 3.11.18 (`uv python install 3.11`; o apt da imagem não tem `python3.11`), venv `/tmp/nexus-ci` com `python -m pip install --require-hashes -r requirements-ci.lock`. Ruff 0.17.6, Bandit 1.9.4, Coverage 7.17.5, Hypothesis 6.170.17, NumPy 2.4.6. O CI usa 3.11. A medição do plano, em CPython 3.13.5, não é resultado desta corrida.

Vocabulário: Fato é o que foi lido ou executado nesta base. Inferência está marcada. Hipótese é o que o GREEN ainda não rodou no git.

## 0. O que este commit é

Este arquivo e o claim de `grok-bot` em `docs/agentes/CLAIMS.yaml`. Nenhum arquivo de produção muda. Nenhum arquivo de teste muda. Sem push neste commit. O teste novo `test_incremental_flag_mutants_contract.py` entra no commit seguinte, ainda sem os mutantes: é o RED, medido com `tools/targeted_mutation.py` igual ao de `1e3a82d`. A saída dessa falha vai no handoff e no corpo do PR. O GREEN (as adições em `tools/targeted_mutation.py` e a linha autorizada da opção A) é o commit depois do RED.

## 1. Precedência e tensões

- `tools/targeted_mutation.py` está no `escopo_arquivos` do Axis (`REGISTRO_AGENTES.yaml`, linha 42). O dono autorizou esta corrida a editá-lo só com adições: 1 constante `INCREMENTAL_FLAG` e 2 `Mutation` no fim de `MUTATIONS`, conforme `mutants.diff`. Exceção pontual ao escopo do Axis. O arquivo do registro não é editado. `list_pull_requests` state open devolveu lista vazia. `bash tools/agente/predeleg.sh HEAD origin/main` saiu 0 (`OK: sem conflito`). O branch `origin/axis/post62-extraction-20261106` está 89 commits atrás e 2 à frente de `main`, sem PR aberta; os 2 commits dele não tocam `tools/targeted_mutation.py` (`git diff --name-only origin/main...origin/axis/post62-extraction-20261106`).
- `CONTINUATION.md` e a regra 7 / §11.3: a autorização deixa `CONTINUATION.md` intocado. O registro da rodada vai em `docs/agentes/EVOLUCAO_2026-12-10_mutantes_flag_bool.md`, arquivo novo. `docs/agentes/EVOLUCAO_2026-12-10.md` não é editado.
- §9C.3: o claim entra neste primeiro commit e sai no último commit do mesmo PR, deixando `claims: []`. O head entregue tem de sair 0 em `claim_saida.sh . grok-bot`. Esta corrida não marca pronta e não mescla.
- §11.1: não há PR aberta, então não há sobreposição de arquivos de código com outro head aberto. PRs #38 a #50 e #60 não são comentadas, fechadas nem rebaseadas.
- **N2 resolvida pela opção A, autorizada pelo dono antes deste congelamento.** No plano, N2 (nenhum `test_*.py` existente editado e suíte verde) falhou: `test_targeted_mutation_guards_contract.py::test_n1_legacy_catalog_is_unchanged` fixa `len(tm.MUTATIONS) == 100` e qualquer mutante novo o reprova (`102 != 100`). O dono autorizou exatamente a opção A: 1 linha, `LEGACY_COUNT + len(GUARDS)` passa a `LEGACY_COUNT + len(GUARDS) + 2`, conforme `opcao_A_edicao_teste_existente.diff`. O critério congelado abaixo é essa linha e a suíte verde, não a redação que o plano já tinha medido como falha. Nenhum outro `test_*.py` existente entra no diff.

Autorização do dono, registrada aqui antes da edição de produção: editar somente `tools/targeted_mutation.py` (apenas adições: 1 constante e 2 `Mutation`, conforme `mutants.diff`), **1 linha** de `test_targeted_mutation_guards_contract.py` (opção A), mais os arquivos novos `test_incremental_flag_mutants_contract.py`, este pré-registro e `docs/agentes/EVOLUCAO_2026-12-10_mutantes_flag_bool.md`, e o claim temporário em `docs/agentes/CLAIMS.yaml` (removido no último commit, deixando `claims: []`). Proibido: merge, force-push, rebase, marcar pronta, comentar ou fechar outras PRs, apagar branch, qualquer outro `test_*.py` existente, workflows, timeouts, pisos de cobertura, `CONTINUATION.md`, `tools/cognitivo_mutation.py`, `tools/cognitivo_eval.py`, `core/cognitivo/incremental_learner.py`, validadores, contratos e aceites existentes, pins N9, `REGISTRO_AGENTES.yaml`. Os 3 mutantes de `extras_opcionais.diff` ficam de fora. Se for preciso mudar algo fora dessa lista, a corrida para e relata sem mudar. Exceção operacional já escrita na autorização da corrida: `artefatos_drift.sh` com saída 7 manda rodar `python tools/reality_audit.py`, commitar os relatórios e repetir; saída 3 para e relata. `claims_contrato.sh` com saída 8 para e relata sem editar o teste; saída 3 para e relata.

## 2. Fenômeno observado nesta base

Fatos conferidos nesta corrida, em `1e3a82d`, CPython 3.11.18, antes de editar produção:

1. A guarda existe em `core/cognitivo/incremental_learner.py`, `consolidate_learning`, antes de `start_time = time.time()` e de `self.total_consolidations += 1`: `type(run_pattern_detection) is not bool` e `type(run_decay) is not bool`, cada uma seguida do `TypeError` correspondente. Cada needle dos dois mutantes casa exatamente 1 vez.
2. `tools/targeted_mutation.py` tem 100 mutantes e 100 nomes distintos. Não cita `incremental_learner`. O blob de identidade (nome, alvo, needle, replacement, tests; campos separados por NUL, linhas por `\n`) do prefixo de 100 tem SHA-256 `036e8efd052841a8a0a7573967f8f410fab3c25f17d800dad423839d7ea303e2`.
3. `tools/cognitivo_mutation.py` tem 1146 mutantes e 1146 nomes distintos, 33 com prefixo `il_`. Nenhum se chama `il_consolidate_pattern_flag_exact_bool` nem `il_consolidate_decay_flag_exact_bool`.
4. `bash tools/agente/pins_teste.sh . tools/targeted_mutation.py` saiu 0 (`OK: sem pins`).

Fatos do plano (CPython 3.13.5, cópia em `/tmp`, não reexecutados ainda nesta corrida): o contrato `test_incremental_flag_bool_contract.py` tem 6 testes e ficou verde sem mutação; o RED do teste novo foi `Ran 5 tests`, `FAILED (failures=2, errors=3)`; o GREEN com o patch foi `OK`; o gate completo saiu `102/102` em 2 min 55 s; a suíte com o patch, o teste novo e a opção A saiu `Ran 1848 tests, OK (expected failures=5)`. Isso é observação anterior, não o placar desta corrida.

Inferência: sem esses mutantes, remover as duas guardas não reprova o gate de mutação dirigida, só a suíte do contrato da #254.

## 3. Hipóteses

- H1. Remover cada guarda (só ela) faz o contrato da #254 falhar por comportamento (`killed`). Falsificação: `survived` ou `inconclusive`.
- H2. Cada needle casa 1 vez e o arquivo mutado compila. Falsificação: `not_applied` ou `SyntaxError`.
- H3. Os 100 mutantes antigos não mudam de status. Falsificação: algum muda ou algum teste existente falha fora da linha autorizada.
- H4. Nenhum teste existente precisa mudar. **Já falsificada na medição do plano** (pino de contagem). A corrida segue pela opção A autorizada, não por H4.

## 4. Critérios congelados

Sucesso:

- C1. Dois mutantes novos no fim de `MUTATIONS`, nesta ordem: `il_consolidate_pattern_flag_exact_bool`, `il_consolidate_decay_flag_exact_bool`; cada um remove exatamente as duas linhas da sua guarda; constante nova `INCREMENTAL_FLAG = ("test_incremental_flag_bool_contract.py",)`.
- C2. Cada needle casa exatamente 1 vez em `core/cognitivo/incremental_learner.py`; arquivo mutado compila.
- C3. Cada um é `killed` por `tools.cognitivo_mutation.classify_result` (rc 1, `Ran N` com N>0, `FAILED (...)`, blocos `FAIL:` de comportamento). Linha de base do contrato: rc 0, `Ran 6 tests ... OK`.
- C4. `python tools/targeted_mutation.py` sai 0 com `declared 102, applicable 102, killed 102, survived 0, not_applied 0, score_percent 100.0`.
- C5. Teste novo `test_incremental_flag_mutants_contract.py`: RED na main (falha por comportamento), GREEN com o patch; cobre C1, C2 e N1.

Sem regressão:

- N1. Os 100 mutantes antigos intactos: SHA-256 da identidade (nome, alvo, needle, replacement, tests) do prefixo de 100 = `036e8efd052841a8a0a7573967f8f410fab3c25f17d800dad423839d7ea303e2`.
- N2. **Resolvida pela opção A autorizada pelo dono.** A única edição de `test_*.py` existente é a linha de `test_targeted_mutation_guards_contract.py`: `self.assertEqual(len(tm.MUTATIONS), LEGACY_COUNT + len(GUARDS))` passa a `self.assertEqual(len(tm.MUTATIONS), LEGACY_COUNT + len(GUARDS) + 2)  # + 2 mutantes il_consolidate_*_flag_exact_bool`. Nenhum outro `test_*.py` existente é editado. Suíte completa verde em CPython 3.11: `Ran 1848 tests`, `OK (expected failures=5)`. Sem essa linha a suíte reprova o pino `len == 100`; a corrida não apaga nem enfraquece outro assert.
- N3. Catálogo cognitivo inalterado: `len(cm.MUTATIONS) == 1146`, 3 shards, rc 0; `tools/cognitivo_mutation.py` e `tools/cognitivo_eval.py` não editados.
- N4. Nenhum workflow, timeout, piso de cobertura, validador, contrato, aceite, pin N9 ou `CONTINUATION.md` tocado; `incremental_learner.py` não editado; `pins_teste.sh` nos arquivos editados sai 0.
- N5. `artefatos_drift.sh` e `claims_contrato.sh` saem 0; Ruff limpo.
- N6. CI hospedado 8/8 verde no head entregue (incluindo gate de mutação e 3 shards) e na main depois do merge (merge só com autorização separada).
- N7. `CLAIMS.yaml` volta a `claims: []` no último commit; `claim_saida.sh . grok-bot` sai 0 no head.
- N8. Suíte completa verde em CPython 3.11 do lock (a executar na corrida real; o plano mediu 1848 em 3.13.5).
- N9. Nenhum mutante extra além dos dois (os 3 de `extras_opcionais.diff` ficam FORA; se o dono os incluísse, C4 viria `105/105` e C1/N1/teste novo mudariam antes da autorização — não mudaram).

## 5. Fora desta PR

`tools/cognitivo_mutation.py`, `tools/cognitivo_eval.py`, workflows, timeouts, pisos de cobertura, `CONTINUATION.md`, `docs/agentes/EVOLUCAO_2026-12-10.md`, `CLAIMS.yaml` além do claim temporário, qualquer `test_*.py` existente exceto a linha da opção A, validadores, contratos e aceites alheios, a regra `rc != 0` de `run_tests`, comentário/rebase/fechamento de PRs, merge, apagar branch, `REGISTRO_AGENTES.yaml`, `core/cognitivo/incremental_learner.py`.

## 6. Autorização recebida (opção A)

O dono autorizou o lançamento desta corrida a partir da main `1e3a82d`, no escopo da seção 1. A opção A deixa de ser decisão pendente.

## 7. O que este commit ainda não executou

O RED, o GREEN, o gate `targeted_mutation.py` nesta corrida, a classificação `classify_result` dos dois mutantes, os 3 shards cognitivos, a suíte completa em 3.11, Bandit, `reality_audit` no tree final, `claim_saida.sh` e o CI hospedado.
