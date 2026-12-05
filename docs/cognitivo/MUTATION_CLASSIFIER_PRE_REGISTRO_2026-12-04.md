# Pré-registro — classificação conservadora do mutation runner

**Status:** pré-registro independente, registrado antes de alterar o classificador. Não representa resultado RED/GREEN nem validação do catálogo completo.

## Base, proveniência e escopo

- Branch: `fix/temporal-event-atomicity-20261203`; `HEAD` e `origin/main`: `a1d9294ad5235193350b408cced9ed260b20f41c`.
- Worktree autorizada: `/workspace/Nexus-temporal-event-atomicity-20261203`.
- SHA-256 observado antes da mudança: `tools/cognitivo_mutation.py` — `9c32a18bb9c3ba585196d8763a19ac1dad335b63fcf328cb60cc73b83458907b`; `test_cognitivo_mutation_parallel_contract.py` — `856106ddfd54430fc4d71ab05c9e6b6e0abfc58c6102c6d66e7bc7a073bd50c5`.
- Entrada própria de `axis` em `docs/agentes/CLAIMS.yaml`, expiração `2026-12-06T20:00:00-03:00`; será ampliada somente para este pré-registro e o novo teste.
- Evidência anterior que motivou a hipótese: `rerun.json` e logs em `/tmp/nexus_ambiguous_rerun_20261203/`. Os quatro runs `cm_stats_dimensions_dropped`, `sn_stats_avg_floor_two`, `sn_stats_avg_only_active` e `tr_stats_relations_zero` têm `ValueError: substring not found` em `src.index(_CM_END/_SN_END/_TR_END, idx)`. A fatia final de 3.000 caracteres de cada saída retém marcador, exceção e resumo `FAILED (errors=N)`. São dados já vistos e motivadores, não uma validação independente da correção.
- Arquivos permitidos nesta fatia: `tools/cognitivo_mutation.py` somente no classificador/agregação; novo `test_cognitivo_mutation_classification_contract.py`; atualização mínima autorizada de `test_cognitivo_mutation_parallel_contract.py`; este pré-registro; e somente a entrada própria de `axis` em `docs/agentes/CLAIMS.yaml`.
- Permanecem intocados: demais testes existentes, incluindo `test_cognitivo_mutation_preflight_edges_contract.py`; catálogo/definições de mutação; `tools/targeted_mutation.py`; avaliador e fontes cognitivas; relatórios já existentes; claims de terceiros; pins/N9; workflow; `CONTINUATION.md`; demais arquivos e worktrees. Não haverá stage, commit, push, PR, merge ou alteração à `main`; o catálogo completo não será executado.

## Contrato de classificação congelado

O resultado por mutante será classificado usando exclusivamente o código de saída e o texto de teste que o runner já retorna (incluindo a truncagem vigente, quando aplicável). O classificador deve falhar fechado:

- `killed`: somente execução `unittest` concluída, com resumo parseável `FAILED`, pelo menos uma falha de assertion (`failures > 0`) e nenhum erro (`errors == 0`). O exit code deve ser não zero.
- `harness_failure`: somente execução concluída, sem falhas de assertion (`failures == 0`), com erros (`errors > 0`) e a assinatura específica do extrator no avaliador: `src.index(_CM_END|_SN_END|_TR_END, idx)` seguido por `ValueError: substring not found`. É um erro do caminho de extração/fingerprint disparado pela alteração da fonte; não é prova de detecção do contrato-alvo e não conta como kill.
- `survived`: exit code zero, resumo completo `Ran N tests` e `OK`.
- `not_applied`: preserva a distinção existente quando o needle não ocorre exatamente uma vez; não conta como kill nem sobrevivente.
- `inconclusive`: qualquer outro estado, inclusive timeout/exit 124, `SyntaxError` ou outro crash de import/setup, resultado ausente ou ilegível, resumo incompatível com o exit code, ou mistura de assertion failures e errors. Não conta como kill confirmado.

O resumo continuará expondo contagens separadas para kills confirmados, sobreviventes e `not_applied`, e acrescentará contagens de `harness_failure` e `inconclusive`. A saída do CLI continuará sendo zero somente se todos os mutantes do recorte forem `killed`; qualquer sobrevivente, não aplicado, crash do harness ou inconclusivo mantém saída não zero. A classificação dos quatro runs discriminantes deve resultar em `harness_failure`, nunca `killed`.

## Hipóteses e casos discriminantes

- **H1 — exit code não zero já prova kill.** Falsificada se a assinatura de extração produzir `harness_failure` e não aumentar a contagem de `killed`.
- **H2 — assertion failure completa prova detecção comportamental.** Deve sobreviver como `killed`, com uma asserção negativa de controle; esse é o controle positivo obrigatório.
- **H3 — execução íntegra sem falha é sobrevivente.** Um caso com `Ran N tests` e `OK` deve ser `survived`.
- **H4 — timeout e erro de sintaxe são kills.** Rejeitada: ambos interrompem a verificação ou não demonstram a asserção do contrato, portanto devem ser `inconclusive`.
- **H5 — resultado não reconhecido pode ser inferido do exit code.** Rejeitada; sem evidência suficiente, manter `inconclusive`.

## Protocolo e aceitação

1. RED: adicionar o teste novo antes do código. Ele deve falhar no estado legado ao demonstrar o falso kill do crash de extração; o controle de assertion já deve aparecer como `killed`, e os casos de sobrevivência/timeout/sintaxe devem exercer as categorias previstas. Se o RED falhar por causa diferente, parar.
2. GREEN: implementar somente a classificação/agregação autorizada e ajustar apenas as expectativas incompatíveis em `test_cognitivo_mutation_parallel_contract.py`. O teste novo e os dois módulos focados do runner devem passar, sem modificar os demais contratos.
3. Exercitar somente os quatro IDs discriminantes e um controle sintético de assertion; não executar o catálogo completo nem outros mutantes. Usar relatório e banco temporários fora do repositório.
4. Conferir saída individual e resumo: nenhum dos quatro crashes conta como kill; assertion positiva conta como kill; sucesso completo conta como sobrevivente; timeout e sintaxe permanecem inconclusivos; `not_applied` continua distinto. Relatar denominadores e saídas exatos, sem alegar mutation score global.
5. Verificar diff apenas nos caminhos autorizados, `git diff --check`, branch/base, claim próprio e que os seis caminhos locais preexistentes foram preservados. Não atualizar `CONTINUATION.md` nem relatórios existentes.

## Alterações de expectativas autorizadas

`test_timeout_still_counts_as_killed` deixa de afirmar que exit 124 é kill: sem uma suíte concluída, será `inconclusive`. O teste sintético de `SyntaxError` deixa de contar como kill, pois o processo não chega à verificação comportamental; será `inconclusive`. As mutações sintéticas que falham por assertion continuam sendo `killed`, e o caso sintético de sucesso permanece `survived`. Nenhuma definição do catálogo real será editada.

## Resultados posteriores

A seção será preenchida depois dos testes, sem alterar os critérios acima.

### Registro de execução posterior — 2026-12-04

Este aditivo registra resultados; não altera o contrato nem os critérios congelados acima.

- Ambiente: Python 3.12.3. RED foi executado com `PYTHONDONTWRITEBYTECODE=1 python3 -m unittest test_cognitivo_mutation_classification_contract`: 7 testes, 4 falhas esperadas sob o classificador legado — crash do extrator, mistura de assertion/error, `SyntaxError` e timeout eram todos chamados `killed`. Os controles de assertion, sobrevivência e `not_applied` passaram.
- GREEN inicial: `PYTHONDONTWRITEBYTECODE=1 python3 -m unittest test_cognitivo_mutation_classification_contract test_cognitivo_mutation_parallel_contract test_cognitivo_mutation_preflight_edges_contract`: 29 testes em 3,991 s, `OK`.
- GREEN final, incluindo N9: `PYTHONDONTWRITEBYTECODE=1 python3 -m unittest test_episodic_b2b_open_current_contract.EpisodicB2bOpenCurrentContractTests.test_n9_existing_tests_are_not_edited test_cognitivo_mutation_classification_contract test_cognitivo_mutation_parallel_contract test_cognitivo_mutation_preflight_edges_contract`: 30 testes em 4,026 s, `OK`.
- Foram executados somente `cm_stats_dimensions_dropped`, `sn_stats_avg_floor_two`, `sn_stats_avg_only_active` e `tr_stats_relations_zero`, com relatório fora do repositório em `/tmp/nexus_cognitivo_classifier_focus_20261204.json`. Resultado agregado: 4 `harness_failure`, 0 `killed`, 0 `survived`, 0 `not_applied`, 0 `inconclusive`; o gate retornou 1, como esperado para mutantes sem kill comportamental. Cada tail retido contém `tools/cognitivo_eval.py`, a assinatura `src.index(_CM_END/_SN_END/_TR_END, idx)`, `ValueError: substring not found` e resumo `FAILED (errors=7)` para CM ou `FAILED (errors=4)` para os outros três. Durações reportadas: 14,046 s; 2,036 s; 2,048 s; 1,526 s.
- Expectativas legadas corrigidas: o mutante sintético `SyntaxError` passou de `killed` para `inconclusive`; timeout/exit 124 também passou de `killed` para `inconclusive`. Assertion failure concluída sem `errors` permanece `killed`; execução `OK` permanece `survived`.
- Após detectar que o teste legado estava no pin N9, o usuário autorizou explicitamente uma única exceção aos limites iniciais: atualizar somente sua entrada em `test_episodic_b2b_open_current_contract.py`, do SHA antigo `856106ddfd54430fc4d71ab05c9e6b6e0abfc58c6102c6d66e7bc7a073bd50c5` para `3c30f34f3a638ce4ebbb6dc5304e7aa395efcc0d47f9c03ee563532bb3127977`. O teste N9 acima passou; nenhum outro pin foi alterado.
- Catálogo completo, suíte completa, outros mutantes e publicação não foram executados. Estes quatro runs são uma verificação focada de classificação, não um mutation score global.

### Pré-registro focal posterior — `mcts_guard_exploration_zero_allowed` (2026-12-05)

Este aditivo registra critérios antes de alterar o classificador ou acrescentar sua regressão. A evidência de reprodução abaixo é somente a motivação e não conta como validação da mudança.

- Checkout observado: branch `fix/cognitive-mutation-classifier-2026-12-04`, `HEAD=0bd060cd2f14897374beee330219127416984478`, base `origin/main`/merge-base `d967ed4180d0a92b3e60c2014ae3cdc42926901f`. O worktree estava limpo; a draft #243 apontava ao mesmo HEAD. O mutante já existe no catálogo, sem alteração do catálogo.
- Motivação observada uma vez em cópia temporária por `run_catalog([m], ROOT, jobs=1)`: resultado atual `inconclusive`, exit 1, `Ran 21 tests`, `FAILED (errors=1)`. A única ocorrência foi `test_valid_constructor_values_accepted`, que chama `RealMCTSPlanner(exploration_constant=0, max_depth=1)` e recebe `ValueError: exploration_constant must be non-negative` na moldura `core/cognitivo/mcts_planner.py::__init__` após trocar `< 0` por `<= 0`. O contrato existente aceita explicitamente zero e exige apenas não-negatividade.
- Contrato de classificação: `killed` somente com `mutation_name == "mcts_guard_exploration_zero_allowed"`, `mutation_tests == MCTS_INPUT`, uma execução `unittest` concluída com `Ran` positivo, exatamente uma ocorrência `ERROR` com o cabeçalho do teste, chamada, arquivo/função `__init__`, erro terminal e mensagem acima, sem outras falhas ou erros. O contador exato de errors deve ser 1; todo o restante (evento extra/duplicado, teste/call/frame/exceção divergente, nome/testes errados, resumo inconsistente, saída/setup incompleto) fica `inconclusive`. Não classificar erro como `harness_failure`: a origem é o `assertRaises` do teste de contrato válido disparado pelo mutante.
- RED/GREEN previsto: adicionar controle positivo e negativos em `test_cognitivo_mutation_classification_contract.py` primeiro; confirmar RED sob o classificador atual; depois acrescentar só a assinatura/contagem/obrigatoriedade de eventos em `tools/cognitivo_mutation.py`. Preservar `test_valid_constructor_values_accepted` sem alteração; nenhum teste existente pinado será editado.
- Critérios de aceitação: o fixture exato é `killed`; todos os controles de ambiguidade são `inconclusive`; a reprodução focal do mutante em cópia temporária passa a `killed`; regressões focadas, Ruff e `git diff --check` passam. Sem campanha global, edição de produção, mudança de catálogo, pin, workflow, outro relatório, commit, push ou publicação nesta fatia local.

### Pré-registro focal posterior — `mcts_guard_iterations_zero_allowed` (2026-12-05)

Este aditivo foi registrado antes da reprodução focal e das mudanças no classificador/teste. A ocorrência no CI e o contrato-fonte são motivação; não contam como prova de que a classificação proposta está correta.

- Checkout observado: branch `fix/cognitive-mutation-classifier-2026-12-04`, `HEAD=365ee1b7ef69c05d6218baf9e78e51e93b53afea`, merge-base `d967ed4180d0a92b3e60c2014ae3cdc42926901f`; PR #243 aberta como draft no mesmo SHA; worktree limpa. O run `47551007486` listou `mcts_guard_iterations_zero_allowed` como `inconclusive` no shard 3/3. O mutante já existe no catálogo: troca `if max_iterations < 0:` por `if max_iterations <= 0:`; nenhum dado de mutante ou runner será alterado.
- Evidência direta de contrato estável: `test_mcts_planner_input_contract.py::MCTSPlannerPlanContractTests.test_zero_iterations_and_empty_goal_still_accepted` chama `plan("secure", max_iterations=0)` e exige `iterations_run == 0`; a implementação atual só rejeita `max_iterations < 0` com `ValueError`. Isso estabelece que zero é aceito; o resultado concreto da mutação será obtido uma única vez em cópia temporária após registrar estes critérios.
- Contrato de classificação: `killed` somente se o nome for `mcts_guard_iterations_zero_allowed`, a lista for exatamente `MCTS_INPUT`, a execução terminar com `Ran` positivo e houver exatamente um evento `ERROR` do teste acima, contendo a chamada com `max_iterations=0`, frame em `core/cognitivo/mcts_planner.py::plan`, o `raise ValueError` da validação do limite e o terminal `ValueError: max_iterations must be non-negative`; `errors=1`, `failures=0`, sem eventos adicionais. Nome/testes, teste/chamada/frame, exceção/mensagem, contagem ou resumo divergente, duplicação, evento adicional, `Ran` zero/ausente, ou log incompleto ficam `inconclusive`. O erro esperado é uma violação do contrato de entrada válida, não `harness_failure`.
- RED/GREEN: acrescentar primeiro fixture e controles negativos em `test_cognitivo_mutation_classification_contract.py`; o fixture positivo deve falhar sob o classificador atual. Depois adicionar somente a assinatura estrita, contagem exata e exigência de todos os eventos em `tools/cognitivo_mutation.py`. Não editar `test_mcts_planner_input_contract.py`, testes pinados, implementação de produção ou catálogo.
- Aceitação: fixture exato `killed`, controles negativos `inconclusive`, uma execução focal do mutante em cópia temporária `killed`, contratos focados, Ruff e `git diff --check` verdes. Sem campanha global, reexecução de outros mutantes, commit, push, atualização da PR, merge ou alteração de `main` nesta etapa local.

#### Errata pré-GREEN — cardinalidade das assinaturas

O pré-registro original acima previa um evento, mas a única reprodução focal registrada em 2026-12-05 mostrou dois `ERROR` distintos: o teste do contrato de entrada e o teste de extração, ambos em `test_zero_iterations_and_empty_goal_still_accepted`, com a chamada a `max_iterations=0`. Esta correção é registrada antes de alterar o classificador e torna o critério mais estrito, não mais permissivo.

- O GREEN exigirá exatamente essas duas assinaturas distintas, cada uma uma vez, `Ran >= 2`, `errors=2`, `failures=0`; ambos os eventos devem apontar a chamada de zero iterações, os respectivos testes, o frame de `plan` e o `ValueError` esperado. O evento de extração também deve conter o frame intermediário `_plan(iterations=0)`.
- Um evento ausente, repetição do primeiro no lugar do segundo, duplicata, falha extra, qualquer `FAIL`/`UNEXPECTED SUCCESS`, contador `Ran` insuficiente/ilegível ou qualquer divergência de nome, lista, teste, chamada, frame, exceção ou contagem permanece `inconclusive`; a falha focal não será chamada de `harness_failure`, pois ambos os eventos demonstram rejeição indevida de uma entrada válida.

### Pré-registro focal posterior — `mcts_filters_non_string_actions` (2026-12-05)

Este aditivo foi escrito antes da única reprodução focal; status `inconclusive` no CI era motivação, não evidência direta do comportamento mutado.

- Checkout: branch `fix/cognitive-mutation-classifier-2026-12-04`, `HEAD=fbef923f571355adb95390f6f29e2dad76effeb8`, merge-base `d967ed4180d0a92b3e60c2014ae3cdc42926901f`; worktree limpa. O run `47555608112` listou `mcts_filters_non_string_actions` como `inconclusive` no shard 3/3. O mutante existente troca `allowed = [action for action in action_iterator if isinstance(action, str)]` por `allowed = list(action_iterator)`; não alterar catálogo, produção ou seletor.
- Contrato existente: `test_mcts_available_actions_contract.py::test_non_string_items_are_ignored_and_valid_string_is_preserved` exige ignorar mapping não-string/unhashable e preservar `"ROLLBACK"`; `test_non_string_only_items_do_not_become_actions` exige sequência vazia para `[None]`. O docstring de `plan` também diz que itens não-string são ignorados. Esses testes já pertencem a `MCTS_INPUT` e permanecem intocados.
- Hipótese, a verificar uma única vez com `run_catalog([m], ROOT, jobs=1)` em cópia temporária: `Ran 21 tests`, exatamente dois eventos diretos — `ERROR` em `test_non_string_items_are_ignored_and_valid_string_is_preserved`, com `TypeError: unhashable type: 'dict'`, e `FAIL` em `test_non_string_only_items_do_not_become_actions`, pois o resultado traz `[None]` em vez de `[]`; resumo `FAILED (failures=1, errors=1)`. São previsões, não resultados observados.
- Contrato de classificação: somente `killed` se o nome for `mcts_filters_non_string_actions`, `mutation_tests == MCTS_INPUT`, houver `Ran >= 2` e exatamente esses dois eventos, cada um uma vez, com frames/chamadas/asserção e terminais correspondentes, contagens de um `FAIL` e um `ERROR`, sem eventos ou estados adicionais. Erro de parser, outro teste/chamada/exceção, assinatura ausente/duplicada, resumo divergente, falha extra ou crash ficam `inconclusive`, nunca `harness_failure`: são falhas dos contratos-alvo diretamente exercitados.
- RED/GREEN e aceitação: adicionar primeiro fixture positivo e controles negativos em `test_cognitivo_mutation_classification_contract.py`; o fixture deve falhar no classificador atual. Depois, acrescentar somente assinatura e contagens estritas ao classificador. Uma reprodução focal pós-GREEN deve retornar `killed`; controles de nome/lista, evento isolado/duplicado, evento extra, erro/assertion divergente, `Ran` insuficiente ou log incompleto devem retornar `inconclusive`. Rodar os contratos focados, Ruff e `git diff --check`. Sem campanha global, reexecução de outros mutantes, edição de produção/catálogo, commit, push, PR/merge ou mudança de `main` nesta fatia local.

#### Evidência focal posterior ao pré-registro e anterior ao GREEN

Uma única execução em cópia temporária retornou `inconclusive`, exit 1, `Ran 21 tests`, `FAILED (failures=1, errors=1)`. O `ERROR` veio de `test_non_string_items_are_ignored_and_valid_string_is_preserved`, com `TypeError: unhashable type: 'dict'` em `_action_effects.get(action)`; o `FAIL` veio de `test_non_string_only_items_do_not_become_actions`, com resultado `[None]` em vez de `[]`. A execução confirmou exatamente a hipótese registrada; nenhum código, teste ou catálogo havia sido alterado antes dessa observação.

#### Errata pré-GREEN — ordem dos marcadores

O matcher genérico reconhece marcadores presentes no bloco sem exigir sequência. Para esta assinatura, o GREEN também exige os frames e a chamada/asserção na ordem da saída do `unittest`; o erro terminal deve encerrar o evento `ERROR`, e `+ []` deve encerrar o evento `FAIL`. Marcadores reordenados permanecem `inconclusive`. Esta errata foi registrada antes da implementação do classificador.
