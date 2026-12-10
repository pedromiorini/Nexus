# Pré-registro — classificador genérico da mutação cognitiva

Status: critérios congelados antes de qualquer edição de produção ou de teste. Este commit só acrescenta este arquivo e o claim de `grok-bot` em `docs/agentes/CLAIMS.yaml`. Não altera `tools/`, `test_*.py`, workflows, timeouts, pisos, `CONTINUATION.md` nem aceites.

Base: `10479ee1f751d9d12a0d28e592541a4f3c2f82d3` (`main`; `git rev-parse HEAD` no início da corrida).
Data: 2026-12-10.
Agent-Id: `grok-bot`.
Instruções lidas: artefato `docs/agentes/versoes/3.4.2/8f03762d2a2d128eea955597f1b55210e387c08385bdc5544514ea2f39701b5d.md`, SHA-256 `8f03762d2a2d128eea955597f1b55210e387c08385bdc5544514ea2f39701b5d`, versão aceita `3.4.2`. `sha256sum` do ponto de entrada `docs/agentes/INSTRUCOES_AGENTE_NEXUS_v3.md` devolveu o mesmo SHA. `cmp` dos dois saiu 0. `grok-bot` já está no registro com esse trio. Este commit não edita `docs/agentes/REGISTRO_AGENTES.yaml`.

Ambiente da observação abaixo: CPython 3.11.18 (o apt da imagem não tem `python3.11`; o interpretador veio de `uv python install 3.11`), venv com `python -m pip install --require-hashes -r requirements-ci.lock` (ruff 0.17.6 do lock, não o 0.16.10 citado no snapshot de outubro das instruções).

Vocabulário: Fato é o que foi lido ou executado nesta base. Inferência está marcada. Hipótese é o que o RED e o GREEN ainda não rodaram no git. Se um critério abaixo falhar depois da correção mínima, a corrida para e relata opções. Não se afroxa critério.

## 0. O que este commit é

Um arquivo novo e um claim. Nenhum arquivo de produção muda. Não há push neste commit.

## 1. Precedência e tensões

A Constituição prevalece. Tensões, sem resolvê-las por edição fora da autorização:

- A regra 7 da Constituição e a §11.3 pedem registro em `CONTINUATION.md`. A autorização desta corrida deixa `CONTINUATION.md` intocado. O registro desta fatia é este arquivo.
- A §9C.3 põe o claim no primeiro commit e manda removê-lo no último commit do mesmo PR, antes do merge. O head entregue tem de sair 0 em `claim_saida.sh . grok-bot`. O claim deste commit sai nesse último commit. Esta corrida não marca pronta e não mescla.
- A §11.1 pede arquivos de código disjuntos dos PRs abertos. As PRs #243 e #245 (Axis) tocam `tools/cognitivo_mutation.py`, `test_ci_gate_shard_contract.py`, `test_cognitivo_mutation_parallel_contract.py` e `test_episodic_b2b_open_current_contract.py`. A #245 também toca `tools/cognitivo_eval.py` e `.github/workflows/nexus-contract-gate.yml`. O dono autorizou esta corrida a partir de `main` e proibiu comentar, rebasear ou fechar essas PRs e as branches delas. Esta PR nova não empilha nelas. A sobreposição é decisão explícita do dono, não coordenação silenciosa. `git show origin/pr/243:docs/agentes/CLAIMS.yaml` e o mesmo da #245 estão `claims: []`. Não há claim ativo sobreposto.
- O protótipo `prototipo-classificador-2026-12-10.diff` é referência, não verdade. Ele troca as funções públicas `contextual_memory_source_text`, `semantic_networks_source_text` e `temporal_reasoning_source_text` por um fallback até EOF. `test_contextual_memory_contract.py` (linhas 448–453) e `test_semantic_networks_contract.py` (linhas 378–383) exigem `ValueError` quando o marcador final falta, e esses arquivos não estão na autorização. Aplicar o protótipo byte a byte quebraria esses testes. A correção mínima prevista fica no caminho de SHA que o eval realmente chama.

## 2. Fenômeno observado nesta base

Fatos, Python 3.11.18, `PYTHONPATH=.`:

1. `tools/cognitivo_mutation.py` classifica com `"killed" if code != 0 else "survived"` (`evaluate_mutation`). O resumo tem `declared`, `killed`, `survived`, `not_applied`. A saída do processo é 0 só se `killed == len(catalog)`. A linha de base aborta se `code != 0`.
2. `tools/targeted_mutation.py` `run_tests` devolve `completed.stdout[-3000:]` e, em timeout, o código 124 com o texto de mutante morto. Este arquivo não será editado. O catálogo cognitivo tem 1146 mutantes, 1146 nomes distintos.
3. `cf_explicit_kwargs_ignored` troca `situation is not None and intervention is not None` por `False  # mutant: ignore explicit API`. `compile()` do arquivo mutado levanta `SyntaxError` na linha 551, `expected ':'`. A linha resultante é `if False  # mutant: ignore explicit API:`. O `#` engole o `:` que está fora da needle.
4. `cm_stats_dimensions_dropped` aplicado numa cópia e o teste `ContextualMemoryExtractionContractTests.test_pre_registered_checks_match_the_frozen_fingerprint` saem `ERROR`, `ValueError: substring not found`, frame `tools/cognitivo_eval.py` em `contextual_memory_source_text` (`src.index(_CM_END, idx)`), chamado por `_contextual_memory_source_sha`. Resumo `Ran 1 test` / `FAILED (errors=1)`. Depois do resumo, no mesmo processo, aparecem os avisos `psutil` e `FAISS/SentenceTransformers`.
5. Na mesma cópia, trocando só `_contextual_memory_source_sha` para ir até o EOF quando o marcador final falta, o mesmo teste passa a `FAILED (failures=5)` com `AssertionError` em CM1, CM5, CM6, CM9 e no `assertEqual` do SHA de comportamento. Não houve `ValueError: substring not found`. A função pública não foi alterada nessa sonda.
6. Nove mutantes do catálogo removem um marcador final de extrator: `ef_empty_average_divides_by_zero` (EF), `ms_stats_cache_count_dropped` (MS), `ar_stats_rate_divisor_unguarded` (AR), `cm_stats_dimensions_dropped` (CM), `ew_stats_weighted_dropped` (EW), `sn_stats_avg_floor_two` (SN), `sn_stats_avg_unguarded` (SN), `sn_stats_avg_only_active` (SN), `tr_stats_relations_zero` (TR). Os quatro nomeados em C1 são CM, `sn_stats_avg_floor_two`, `sn_stats_avg_only_active` e TR. `sn_stats_avg_unguarded` perde o mesmo marcador SN; o fallback de SN o cobre. EF, MS, AR e EW ficam de fora desta correção: o protótipo, que só mudou CM, SN e TR, relatou 0 `harness_failure`. Se o gate desta corrida acusar `harness_failure` ou `survived` por causa deles, a corrida para (N4). Não se estende o fallback depois de ver o placar.
7. O mutante sintético `syntax-error` (`def g():` → `def g(:)`) faz o `unittest` sair 1 com traceback cru de `SyntaxError` e sem linha `Ran N`. Isso é resumo ausente, não um bloco `unittest.loader._FailedTest`.

Inferência: o classificador atual conta o crash do extrator como morte porque qualquer `rc != 0` é `killed`. O corte de 3000 caracteres pode deixar o resumo fora da cauda quando há texto depois dele; a classificação tem de ver a saída integral. O relatório pode continuar gravando só a cauda: a captura de transcript e o `if: always()` ficam para outra PR.

## 3. Hipóteses

- H1. Os quatro de C1, nesta base, morrem só pelo `ValueError` do extrator. Falsificação: a saída integral deles já contém bloco de comportamento e não é só o crash. Custo: rodar o teste de fingerprint de cada um antes da correção (o RED).
- H2. O fallback até EOF no SHA de CM, SN e TR, com as funções públicas ainda levantando `ValueError`, faz esses quatro falharem por asserção e mantém o SHA da fonte real igual ao da função pública. Falsificação: depois da troca, o teste de fingerprint ainda é `ERROR` do extrator, ou passa, ou o SHA da fonte não mutada muda.
- H3. Trocar o replacement de `cf_explicit_kwargs_ignored` por `False` (sem `#`) compila (`if False:`) e a suíte `CF_TESTS` falha por comportamento. Falsificação: `compile()` ainda erra, ou a suíte sai `OK`.
- H4. Um classificador sem nome de mutante, sem hash e sem caminho de interpretador separa `killed`, `harness_failure`, `survived` e `inconclusive` pelas regras da seção 4. Falsificação: um caso de C2–C5 recebe outro rótulo.
- H5. EF, MS, AR e EW continuam `killed` sem fallback, porque já têm bloco de comportamento misturado ao crash, como no protótipo. Falsificação: o placar dos 3 shards não é 1146 `killed`.

## 4. Critérios congelados

Transcrição da autorização do dono. Não mudam depois do resultado.

- C1. Os 4 falsos mortos (`cm_stats_dimensions_dropped`, `sn_stats_avg_floor_two`, `sn_stats_avg_only_active`, `tr_stats_relations_zero`) não são `killed` por crash do extrator e, com a correção EOF, morrem por asserção.
- C2. `rc=1` com resumo completo e bloco de comportamento é `killed`, inclusive com banners depois do resumo.
- C3. Só erros do extrator (`ValueError: substring not found` com frame em `tools/cognitivo_eval.py`) é `harness_failure`. Misturado com falha genuína é `killed`.
- C4. Timeout (`rc` 124), resumo ausente ou duplicado, contagem divergente e só erro de carga (`unittest.loader._FailedTest`) são `inconclusive`.
- C5. `rc=0` com `OK` é `survived`.
- C6. `cf_explicit_kwargs_ignored` compila e morre por comportamento.
- C7. Nenhum mutante do catálogo gera `SyntaxError`. O teste usa `compile()`.
- N1. Catálogo (1146) e needles inalterados, exceto aquele replacement.
- N2. Hashes N9: só os dois pins abaixo, em `test_episodic_b2b_open_current_contract.py`.
- N3. Nenhum timeout, piso de cobertura ou workflow tocado.
- N4. 3 shards, 1146 `killed`, `rc=0`, em Python 3.11 do `requirements-ci.lock`.
- N5. Nenhum nome nem hash de mutante no classificador. Nenhum caminho de interpretador Python.

Regras operacionais que esses critérios já fixam, para não reinterpretar depois:

- `killed` exige `rc=1`, exatamente uma linha `Ran N` com `N>0`, exatamente uma linha `FAILED (...)`, pelo menos um bloco `FAIL:` ou `ERROR:` de comportamento, e a contagem de blocos igual a `failures` + `errors` do resumo. Texto depois do resumo não entra na contagem de blocos.
- `harness_failure` só quando todos os blocos são o crash conhecido do extrator. Um bloco de comportamento no meio torna o resultado `killed`.
- `survived` é `rc=0` e uma linha `OK` (a forma `OK (...)` do unittest conta como `OK`). Sem linha `FAILED`.
- O resto pedido em C4, mais tipo inválido (`bool` no lugar de `int`, porque `True == 1`), é `inconclusive`.
- O resumo do relatório ganha `harness_failure` e `inconclusive`. A saída do processo continua 0 só se todo mutante declarado está `killed`. A linha de base verde continua exigida (`rc != 0` aborta antes do relatório).
- A classificação usa a saída integral. O campo `output_tail` do relatório continua nos últimos 3000 caracteres.

Identidade do catálogo medida nesta base, para o N1. O blob é uma linha por mutante, campos separados por NUL:

- nomes, alvos, needles e testes, SHA-256 `0b2245d434fb8d09e6a93493efb25b9ba8a295da02e7f2526bae932e61d2e94e`;
- replacements com o de `cf_explicit_kwargs_ignored` substituído por string vazia, SHA-256 `2b154d367ad32ee94287db8f8aa4e4f82e273c18172005e3f41d9f2e23a56267`.

O replacement novo previsto é a string `False`, sem `#`.

## 5. Troca dos pins N9

`pins_teste.sh` nestes cinco caminhos, nesta base, sai 4 e aponta exatamente estes dois pins em `EXISTING_TEST_SHA256`:

| arquivo | SHA-256 atual |
|---|---|
| `test_cognitivo_mutation_parallel_contract.py` | `856106ddfd54430fc4d71ab05c9e6b6e0abfc58c6102c6d66e7bc7a073bd50c5` |
| `test_ci_gate_shard_contract.py` | `9ffa6a6cddebc57a55da41cdb8fb6bcd27b434f103baddbf9c8bf62955b1a2e1` |

A autorização cobre exatamente quatro asserções:

1. `test_serial_and_parallel_report_are_identical_and_ordered`: `syntax-error` passa a `inconclusive`. O resumo literal dessa asserção ganha `harness_failure` e `inconclusive` para continuar igual ao relatório.
2. `test_all_killed_exits_0`: o mutante de sintaxe sai do trio e entra um mutante local que morre por asserção (`def f(x)` devolve 0). O `rc` esperado continua 0. O resumo literal ganha as duas chaves novas em zero.
3. `test_timeout_still_counts_as_killed`: timeout passa a `inconclusive` (`rc` 124). O teste pode ser renomeado. O patch deixa `tools.targeted_mutation.subprocess.run` e passa a `tools.cognitivo_mutation.subprocess.run`, porque a saída integral não pode continuar em `run_tests` (corte de 3000) e `tools/targeted_mutation.py` não pode ser editado.
4. `test_union_of_four_shards_equals_unsharded_run`: a fatia que só tem `syntax-error` deixa de sair 0. O `rc` coerente com a regra nova é `[0, 1, 1, 0]` (sobrevivente na fatia 2, inconclusivo na fatia 3).

Nenhuma outra chave de `EXISTING_TEST_SHA256` muda. Os valores novos são o SHA-256 dos bytes desses dois arquivos depois dessas edições. `test_timeout_margin_contract.py`, `test_agent_replay_contract.py` e os demais `test_*.py` existentes não são editados. O teste novo é `test_cognitivo_mutation_classifier_contract.py`.

## 6. Fora desta PR

`tools/targeted_mutation.py`. Qualquer workflow em `.github/`. Timeouts. Pisos de cobertura. `CONTINUATION.md`. `CLAIMS.yaml` além deste claim (removido no último commit). Validadores, contratos e aceites alheios. Captura de transcript e `if: always()`. Comentário, rebase ou fechamento das PRs #243 e #245 e das branches delas. Merge. Apagar branch.

## 7. O que ainda não foi executado

O contrato novo na `main` (RED), a correção, os 3 shards, a suíte que cita `cognitivo_mutation`, `targeted_mutation` ou `cognitivo_eval`, Bandit contra a baseline e o CI hospedado. Números de placar não são copiados para cá antes dessa execução.
