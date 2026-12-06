# Pré-registro — dois casos P2 do classificador de resultados unittest

**Status:** critérios congelados antes de qualquer alteração no classificador ou no teste. Este documento não registra resultados RED/GREEN; eles só poderão ser acrescentados depois, sem mudar os critérios abaixo.

## Base e proveniência

- Worktree: `/workspace/Nexus-temporal-event-atomicity-20261203`.
- Branch: `fix/temporal-event-atomicity-20261203`.
- `HEAD` observado: `a1d9294ad5235193350b408cced9ed260b20f41c`.
- `origin/main` observado: `d967ed4180d0a92b3e60c2014ae3cdc42926901f`, dois commits à frente de `HEAD`. A base local indicada permanece fixa: não haverá fetch/rebase/merge nem mudança para `main`.
- SHA-256 no estado pré-código: `tools/cognitivo_mutation.py` — `e3a389f87de247a3815a7920e1778cb38b57b4f8e425c50af5fa9c0deef90009`; `test_cognitivo_mutation_classification_contract.py` — `e07f884f1194d401d3b83d0ceed32a7f93be261bf6c4fbd7bb81386d97cf4132`.
- O pré-registro anterior `docs/cognitivo/MUTATION_CLASSIFIER_PRE_REGISTRO_2026-12-04.md` já contém resultados de outra fatia e não será reescrito nem usado como registro dos dois casos desta rodada.
- Revisão de claims: `origin/main` tem `claims: []`; a única PR aberta observada é #242, que altera somente `requirements-dev.txt` e cujo head também tem `claims: []`. O claim local próprio de `axis` já reservava o módulo e o teste. Com autorização expressa do owner, foi acrescentado a esse mesmo claim somente este caminho novo; tarefa, demais caminhos e expiração foram preservados. Não foi encontrado conflito de claim, PR ou código.
- O worktree já continha WIPs antes desta rodada. Permanecem fora de escopo: alterações preexistentes em `core/cognitivo/temporal_reasoning.py`, `test_cognitivo_mutation_parallel_contract.py`, `test_episodic_b2b_open_current_contract.py`, `tools/cognitivo_eval.py`, `tools/targeted_mutation.py`, demais trechos de `tools/cognitivo_mutation.py`, demais arquivos novos e quaisquer outros paths. Os testes existentes pinados não serão editados.

## Hipótese e contrato congelado

A hipótese é que `_classify_test_result` classifique incorretamente dois resultados que deveriam ser distintos: (1) uma suíte unittest concluída que reporta falha de assertion e também um teste pulado; (2) um runner encerrado pelo código de timeout 124, mesmo quando a saída parcial contém texto que parece um resumo completo de falha.

1. **Assertion failure com teste pulado:** para exit code não zero e exatamente um resumo concluído `Ran N test(s) in ...s` seguido de `FAILED (failures=1, skipped=1)`, o resultado deve ser `killed`. A condição contratual continua sendo: pelo menos uma falha de assertion, nenhum erro e evidência de execução concluída. Contadores de falhas, erros e testes pulados podem aparecer em qualquer ordem; `skipped` não invalida uma assertion failure concluída.
2. **Timeout explícito:** exit code `124` deve resultar sempre em `inconclusive`, mesmo que a saída parcial contenha `Ran ...` e `FAILED (failures=1)` ou outro resumo aparente. O código de timeout tem precedência sobre qualquer texto parcial.
3. **Parser conservador:** somente contadores unittest reconhecidos (`failures`, `errors`, `skipped`) com valores inteiros não negativos e sem repetição podem participar da classificação. Campo desconhecido, duplicado, incompleto ou malformado mantém o resultado `inconclusive`. Resumos ausentes/repetidos ou saída que não comprova conclusão também permanecem inconclusivos.
4. **Invariantes preservados:** sucesso unittest completo com exit code zero continua `survived`; assertion failure concluída sem erros continua `killed`; saída mista com erros permanece inconclusiva; a assinatura já reconhecida de `harness_failure` permanece; `SyntaxError`, timeout normal, saída incompleta e `not_applied` mantêm suas classificações atuais. O achado P3 de sinais separados para `harness_failure` está explicitamente fora de escopo e não será alterado.

## Escopo, controles e protocolo

- Produção: alterar somente a função `_classify_test_result` em `tools/cognitivo_mutation.py`. Nenhuma definição de mutação, agregação, runner, extrator, avaliador ou outro trecho do arquivo pode mudar.
- Testes: acrescentar regressões ao arquivo novo já existente `test_cognitivo_mutation_classification_contract.py`, para os dois resultados acima e a rejeição conservadora de contadores duplicados/malformados/desconhecidos. Não editar testes preexistentes ou pinados.
- Claim: a única alteração processual autorizada é a adição deste caminho à lista `arquivos` do claim próprio já existente de `axis` em `docs/agentes/CLAIMS.yaml`; nenhum outro campo ou claim será alterado.
- Nenhuma alteração a `CLAIMS.yaml` de terceiros, a `CONTINUATION.md`, catálogo, relatórios, workflow ou branch base. Sem stage, commit, push, PR, merge, rebase ou alteração de `main`.
- **RED:** depois deste pré-registro, adicionar os testes antes da implementação e executar somente `PYTHONDONTWRITEBYTECODE=1 python3 -m unittest test_cognitivo_mutation_classification_contract`. Os dois novos casos P2 devem falhar no comportamento legado pelas razões contratadas acima; se falharem por coleta, ambiente ou outra causa, parar e investigar, sem ampliar o escopo.
- **GREEN:** alterar apenas `_classify_test_result` e executar somente os módulos focados de classificação e preflight necessários: `test_cognitivo_mutation_classification_contract` e `test_cognitivo_mutation_preflight_edges_contract`. Não executar catálogo, mutações adicionais nem suíte completa. Os casos existentes de sobrevivência, `harness_failure`, sintaxe, mistura, timeout normal e `not_applied` devem continuar passando.
- Fechamento: revisar diff restrito, confirmar branch e `HEAD`, comparar o delta de `CLAIMS.yaml` com a autorização, executar `git diff --check` e registrar os comandos/saídas reais. Qualquer conflito novo de claim/PR/código, necessidade de tocar fora do escopo ou falha de teste inesperada é condição de parada.

## Resultados posteriores

Ainda não preenchido. Os critérios acima ficam congelados.


## Registro de execução posterior — 2026-12-04

Este aditivo substitui o estado “Ainda não preenchido” acima; registra somente resultados posteriores e não altera os critérios congelados.

- **RED:** `PYTHONDONTWRITEBYTECODE=1 python3 -m unittest test_cognitivo_mutation_classification_contract` — exit 1, 10 testes, exatamente 2 falhas esperadas. O caso `failures=1, skipped=1` recebeu `inconclusive` em vez de `killed`; exit 124 com resumo parcial foi chamado `killed` em vez de `inconclusive`. Os outros 8 testes passaram, incluindo os controles de contadores duplicados/malformados/desconhecidos.
- **GREEN:** `PYTHONDONTWRITEBYTECODE=1 python3 -m unittest test_cognitivo_mutation_classification_contract test_cognitivo_mutation_preflight_edges_contract` — exit 0, 14 testes, `OK` (10 de classificação e 4 de preflight). Os controles atuais de sobrevivência, `harness_failure`, sintaxe, mistura, timeout normal e `not_applied` passaram junto dos novos casos.
- `bash tools/agente/claims_contrato.sh .` — exit 0, `OK: 1 claim(s) ativo(s), nenhum contrato de lista vazia`.
- `git diff --check` — exit 0. A verificação dos dois arquivos novos também confirmou newline final e ausência de trailing whitespace.
- Encerramento local: branch `fix/temporal-event-atomicity-20261203`, `HEAD` `a1d9294ad5235193350b408cced9ed260b20f41c`, inalterados; `origin/main` permanece dois commits à frente. Nenhum arquivo staged. Catálogo, mutações adicionais e suíte completa não foram executados; não houve commit, push, PR, merge, rebase ou alteração de `main`.
