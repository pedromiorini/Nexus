# Pré-registro: mutantes das 6 guardas de tipo

Status: critérios C e N congelados nesta corrida, depois da autorização do dono e antes de qualquer edição de `tools/targeted_mutation.py`. Se um critério falhar depois da correção mínima, a corrida para e relata. Não se afrouxa critério.

Base: `85d2b17528bdd4a6a181832bab135f1910d02490` (`main`; `git rev-parse HEAD` e `git rev-parse origin/main` no início da corrida, os dois iguais a esse SHA).
Data: 2026-12-10.
Agent-Id: `grok-bot`.
Instruções lidas: artefato `docs/agentes/versoes/3.4.2/8f03762d2a2d128eea955597f1b55210e387c08385bdc5544514ea2f39701b5d.md`, SHA-256 `8f03762d2a2d128eea955597f1b55210e387c08385bdc5544514ea2f39701b5d`, versão aceita `3.4.2`. Nesta corrida, `sha256sum` do ponto de entrada `docs/agentes/INSTRUCOES_AGENTE_NEXUS_v3.md` devolveu o mesmo SHA e `cmp` dos dois saiu 0. `grok-bot` já está no registro com esse trio. Este commit não edita `docs/agentes/REGISTRO_AGENTES.yaml`.

Ambiente desta corrida: CPython 3.11.18 (`uv python install 3.11`; o apt da imagem não tem `python3.11`), venv `/tmp/nexus-ci` com `python -m pip install --require-hashes -r requirements-ci.lock`. Ruff 0.17.6, Bandit 1.9.4, Coverage 7.17.5, Hypothesis 6.170.17, NumPy 2.4.6. O CI usa 3.11.

Vocabulário: Fato é o que foi lido ou executado nesta base. Inferência está marcada. Hipótese é o que o GREEN ainda não rodou no git. A medição prévia do plano, em CPython 3.13.5, não é resultado desta corrida.

## 0. O que este commit é

Este arquivo, o teste novo `test_targeted_mutation_guards_contract.py` e o claim de `grok-bot` em `docs/agentes/CLAIMS.yaml`. Nenhum arquivo de produção muda. Nenhum `test_*.py` existente muda. Sem push neste commit. O teste novo é o RED: na `main`, sem os seis mutantes, ele falha. A saída dessa falha vai no handoff e no corpo do PR. O GREEN (as adições em `tools/targeted_mutation.py`) é o commit seguinte.

## 1. Precedência e tensões

- `tools/targeted_mutation.py` está no `escopo_arquivos` do Axis (`REGISTRO_AGENTES.yaml`, linha 42). O dono autorizou esta corrida a editá-lo só com adições: 5 constantes e 6 `Mutation`, conforme `mutants.diff`. Exceção pontual ao escopo do Axis. O arquivo do registro não é editado. Não há PR aberta (`list_pull_requests` state open devolveu lista vazia). `bash tools/agente/predeleg.sh HEAD origin/main` saiu 0 (`OK: sem conflito`).
- `CONTINUATION.md` e a regra 7: a autorização deixa `CONTINUATION.md` intocado. O registro da rodada é `docs/agentes/EVOLUCAO_2026-12-10.md`, arquivo novo, no commit do handoff.
- §9C.3: o claim entra neste primeiro commit e sai no último commit do mesmo PR, deixando `claims: []`. O head entregue tem de sair 0 em `claim_saida.sh . grok-bot`. Esta corrida não marca pronta e não mescla.
- §11.1: não há PR aberta, então não há sobreposição de arquivos de código com outro head.

Autorização do dono, registrada aqui antes da edição de produção: editar somente `tools/targeted_mutation.py` (apenas adições: 5 constantes e 6 `Mutation`, conforme `mutants.diff`), mais os arquivos novos `test_targeted_mutation_guards_contract.py`, este pré-registro e `docs/agentes/EVOLUCAO_2026-12-10.md`, e o claim temporário em `docs/agentes/CLAIMS.yaml` (removido no último commit, deixando `claims: []`). Proibido: merge, marcar pronta, qualquer `test_*.py` existente, workflows, timeouts, pisos de cobertura, `CONTINUATION.md`, `tools/cognitivo_mutation.py`, validadores, contratos e aceites existentes, pins N9, `REGISTRO_AGENTES.yaml`, branches do Axis, apagar branch. Se for preciso mudar algo fora dessa lista, a corrida para e relata sem mudar. Exceção operacional já escrita na autorização da corrida: `artefatos_drift.sh` com saída 7 manda rodar `python tools/reality_audit.py`, commitar os relatórios e repetir.

## 2. Fenômeno observado nesta base

Fatos conferidos nesta corrida, em `85d2b17`, antes de editar produção:

1. `tools/targeted_mutation.py` tem 94 mutantes e 94 nomes distintos. O blob de identidade (nome, alvo, needle, replacement, tests; campos separados por NUL, linhas por `\n`) tem SHA-256 `5eeef4ea948b9ac6fd373bd1e64825110932f5ce2b94f7a9e94e2c8d8391979e`.
2. Cada needle proposto casa exatamente 1 vez no alvo: `core/deferred_task_queue.py` (export e restore), `core/temporal_facts.py`, `vita/nexus_constitutional_bridge_v3.py`, `core/cognitivo/episodic_memory.py` (flag e status). Os cinco arquivos de contrato existem.
3. A lista de PRs abertas está vazia. Nenhum nome dos seis mutantes aparece em `tools/cognitivo_mutation.py`.

Fatos do plano (CPython 3.13.5, cópia em `/tmp`, não reexecutados ainda nesta corrida): as seis guardas estão nas linhas citadas pelo plano; a medição prévia matou os seis e o gate completo saiu `100/100` em 2 min 35 s. Isso é observação anterior, não o placar desta corrida.

Inferência: sem esses mutantes, remover qualquer uma das seis guardas não reprova o gate de mutação dirigida, só a suíte do contrato de origem.

## 3. Hipóteses

- H1. Remover cada guarda (e só ela) faz o contrato do PR de origem falhar por comportamento (`killed`). Falsificação: algum dos seis sai `survived` ou `inconclusive`.
- H2. Os seis needles casam exatamente uma vez e o arquivo mutado compila. Falsificação: `not_applied` ou `SyntaxError`.
- H3. Adicionar os seis mutantes não muda o resultado dos 94 antigos nem pina nada existente. Falsificação: algum antigo muda de status, ou algum teste existente falha.
- H4. Não é preciso nenhum teste existente editado, nenhum pin N9 trocado e nenhuma mudança de workflow. Falsificação: `pins_teste.sh` nos arquivos editados sai 4, ou algum teste existente falha.

## 4. Critérios congelados

Sucesso:

- C1. Seis mutantes novos em `tools/targeted_mutation.py`, com estes nomes: `queue_export_snapshot_flag_exact_bool`, `queue_restore_snapshot_flag_exact_bool`, `temporal_export_snapshot_flag_exact_bool`, `vita_recovery_export_flag_exact_bool`, `episodic_search_include_current_open_exact_bool`, `episodic_search_status_must_be_str`. Cada um remove exatamente as duas linhas da guarda e nada mais.
- C2. Cada needle casa exatamente 1 vez no alvo; o arquivo mutado compila (`compile()`); nenhum `SyntaxError`.
- C3. Cada um dos seis é `killed` pelo seu contrato (rc=1, uma linha `Ran N` com N>0, uma `FAILED (...)`, ao menos um bloco `FAIL:`/`ERROR:` de comportamento, contagem de blocos igual a failures+errors), medido com `tools.cognitivo_mutation.classify_result`. Cada mutante usa só o arquivo de contrato do PR de origem (`DEFERRED_SNAPSHOT_FLAG`, `TEMPORAL_SNAPSHOT_FLAG`, `RECOVERY_EXPORT_FLAG`, `EPISODIC_OPEN_FLAG`, `EPISODIC_STATUS_TYPE`).
- C4. Linha de base verde dos cinco arquivos de contrato: rc 0, `OK`.
- C5. `python tools/targeted_mutation.py` sai 0 com `declared 100, applicable 100, killed 100, survived 0, not_applied 0, score_percent 100.0`.
- C6. Teste novo `test_targeted_mutation_guards_contract.py` (arquivo novo): RED na main (falha por comportamento), GREEN depois, e o gate dele cobre C1, C2 e N1.

Sem regressão:

- N1. Os 94 mutantes antigos intactos: identidade (nome, alvo, needle, replacement, tests) com SHA-256 `5eeef4ea948b9ac6fd373bd1e64825110932f5ce2b94f7a9e94e2c8d8391979e` no prefixo de 94; só adições no fim da lista e das constantes. Todos os 94 continuam `killed`.
- N2. Nenhum `test_*.py` existente editado; nenhum pin N9 trocado (`EXISTING_TEST_SHA256` e `PINNED_N9` intactos; `test_timeout_margin_contract.py` `dff35e6b…` e `test_agent_replay_contract.py` `99150649…` intactos). `pins_teste.sh . tools/targeted_mutation.py` sai 0 antes e `test_*.py` existentes seguem com o mesmo SHA depois.
- N3. Nenhum workflow, timeout, piso de cobertura, validador, contrato ou aceite tocado. `tools/cognitivo_mutation.py` e `tools/cognitivo_eval.py` não editados.
- N4. Catálogo cognitivo inalterado: 3 shards, 1146 `killed`, rc 0 (`cm.MUTATIONS` com 1146 e nenhum nome em comum com os novos).
- N5. Testes que citam `cognitivo_mutation`, `targeted_mutation` ou `cognitivo_eval` seguem verdes (conjunto medido: ci_gate_shard, parallel, classifier, preflight_edges, episodic_b2b_open_current, veto_key_retired: 75 testes, OK).
- N6. `artefatos_drift.sh` sai 0 e `claims_contrato.sh` sai 0; Bandit baseline e `reality_audit` sem diff nos relatórios.
- N7. CI hospedado 8 de 8 verde (incluindo 3 shards de mutação) no head entregue e na main depois do merge (merge só com autorização separada).
- N8. `docs/agentes/CLAIMS.yaml` volta a `claims: []` no último commit; `claim_saida.sh . grok-bot` sai 0 no head.
- N9. Suíte completa verde em CPython 3.11 do lock (a executar na corrida real; não executada no plano).
- N10. Nenhum mutante extra além dos seis (os 7 extras do plano ficam de fora).

## 5. Fora desta PR

Edição de `tools/cognitivo_mutation.py`, `tools/cognitivo_eval.py`, workflows, timeouts, pisos de cobertura, `CONTINUATION.md`, `CLAIMS.yaml` além do claim temporário, testes existentes, validadores, contratos e aceites alheios, a regra `rc != 0` do `run_tests` de `targeted_mutation.py` (classificador novo só em `cognitivo_mutation.py`), comentário/rebase/fechamento de PRs, merge, apagar branch, `REGISTRO_AGENTES.yaml`.

## 6. O que este commit ainda não executou

O GREEN, o gate `targeted_mutation.py` nesta corrida, os 3 shards cognitivos, a suíte completa, Bandit e o CI hospedado. O RED do teste novo é medido neste commit, com a produção ainda a de `85d2b17`, e a saída fica anexada no handoff.
