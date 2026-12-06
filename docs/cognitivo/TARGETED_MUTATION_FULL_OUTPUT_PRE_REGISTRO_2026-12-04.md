# Pré-registro — classificar com saída completa e relatar somente o tail

**Status:** critérios registrados antes de alterar o runner, o chamador ou o teste novo. Ainda não contém resultados RED/GREEN.

## Base e escopo

- Worktree: `/workspace/Nexus-temporal-event-atomicity-20261203`; branch `fix/temporal-event-atomicity-20261203`; `HEAD` mantido em `a1d9294ad5235193350b408cced9ed260b20f41c`.
- `origin/main` foi revalidada em `d967ed4180d0a92b3e60c2014ae3cdc42926901f`. O claim do `grok-bot` para `tools/cognitivo_mutation.py` não está na `main`; não há PR aberta. A comparação de `a1d9294..d967ed4` não mostrou alterações nos paths desta fatia. Não houve rebase nem merge.
- SHA-256 inicial nesta worktree: `tools/targeted_mutation.py` — `c39a888cc19f73df13bc8612b60ca9070fe08acb7eb4fbe94415dd74376274b5`; `tools/cognitivo_mutation.py` — `0616048baebf1b858dba71261b65b73f7cb9e2ea57c0ee4d7a30b7a6a237c910`. O segundo arquivo já contém WIP de uma tarefa anterior; esta fatia preserva esse WIP e altera somente a chamada/serialização em `evaluate_mutation`.
- Arquivos permitidos nesta fatia: `tools/targeted_mutation.py`; somente a integração de `evaluate_mutation` em `tools/cognitivo_mutation.py`; `test_targeted_mutation_full_output_contract.py`; este pré-registro; e a extensão do claim próprio `axis`. Não tocar em claims de terceiros, testes existentes, pins/N9, catálogos, relatórios anteriores, `CONTINUATION.md`, worktrees alheias ou `main`.
- Não haverá stage, commit, push, PR, merge, rebase, execução do catálogo completo, reclassificação dos 1.146 resultados nem alegação de mutation score.

## Fenômeno e hipótese

**Fato observado no código:** `tools.targeted_mutation.run_tests` devolve `(exit_code, stdout[-3000:])`. `tools.cognitivo_mutation.evaluate_mutation` usa esse texto tanto para `_classify_test_result` como para `output_tail`. Portanto, se o resumo `Ran N tests` e `FAILED (...)` estiver antes do corte e houver mais de 3.000 caracteres depois dele, a classificação recebe evidência incompleta e pode resultar `inconclusive`, embora a execução tenha terminado com falha de assertion.

**Hipótese H1:** uma opção explícita de retorno integral, com padrão legado preservado, permite que `evaluate_mutation` classifique a saída completa sem ampliar o relatório: o runner continua retornando somente o tail aos chamadores padrão; o chamador cognitivo solicita o texto integral, classifica com ele e grava somente os últimos 3.000 caracteres.

## Contrato congelado

1. `run_tests(workdir, tests)` sem a opção nova mantém exatamente o contrato legado: mesmo par `(return_code, output_tail)`, com o texto limitado a `stdout[-3000:]`; o caminho de timeout mantém código e mensagem atuais.
2. `run_tests(..., full_output=True)` devolve o stdout integral capturado, sem alterar comando, ambiente, timeout ou código de saída.
3. `evaluate_mutation` usa `full_output=True`; `_classify_test_result` recebe a saída completa e `result["output_tail"]` contém somente `full_output[-3000:]`.
4. Um unittest concluído com `FAILED (failures=1)` e sem `errors`, mesmo que o resumo fique fora do tail, continua `killed` conforme o classificador existente. Uma execução completa `OK` continua `survived`.
5. Timeout, crash de harness, resultado sem resumo, mistura de assertion/error e demais casos continuam sob as classificações conservadoras existentes; não são inferidos como kill por terem código não zero.
6. O schema e os campos legados do relatório não mudam; somente `output_tail` segue limitado a 3.000 caracteres.

## Casos e critérios de discriminação

- **Caso motivador:** resultado sintético de execução concluída com `Ran 1 test` e `FAILED (failures=1)` no começo do texto, seguido de mais de 3.000 caracteres. O tail sozinho não contém `Ran` nem `FAILED`; a classificação deve ser `killed`, e o relatório deve conter exatamente o tail de 3.000 caracteres.
- **Controle de compatibilidade:** chamada sem `full_output=True` continua devolvendo exatamente os últimos 3.000 caracteres, sem mudanças aos chamadores do runner legado.
- **Controle do modo integral:** chamada com `full_output=True` devolve o texto inteiro.
- **Controles negativos:** timeout permanece `inconclusive`; os contratos cognitivos preexistentes continuam verificando sobrevivência, erro de harness e saída mista; não se alteram as regras do classificador.

H1 é falsificada se o teste do caso motivador ainda for `inconclusive`, se o relatório contiver mais de 3.000 caracteres, se o modo padrão mudar, ou se os controles negativos mudarem de categoria.

## Protocolo congelado

1. Escrever este pré-registro e ampliar somente o claim próprio antes de adicionar o teste ou editar produção.
2. **RED:** adicionar `test_targeted_mutation_full_output_contract.py` e executar esse módulo contra o código atual. Espera-se falha reproduzível: `evaluate_mutation` não solicita `full_output=True` e a classificação vê somente o tail, sem resumo. Se a falha ocorrer por import, ambiente ou motivo diferente, parar e registrar.
3. **GREEN:** adicionar a opção `full_output=False` em `tools/targeted_mutation.py`, preservando o retorno padrão, e alterar somente a chamada/classificação/`output_tail` em `tools/cognitivo_mutation.evaluate_mutation` para solicitar o texto integral e truncar ao montar o relatório.
4. Executar somente o teste novo e os contratos focados do classificador/runner necessários para verificar os comportamentos preservados. Rodar apenas gates locais proporcionais nos paths alterados e `git diff --check`.
5. Não executar o catálogo completo, não reclassificar 1.146 entradas, não reportar mutation score, não modificar testes/pins existentes e não publicar nada. No resultado, listar hashes, status final, testes e gates realmente executados e confirmar a compatibilidade do retorno legado.

## Resultados posteriores

Preencher após RED/GREEN sem alterar a hipótese, os contratos ou os critérios acima.


## Registro posterior de execução — 2026-12-04

Este aditivo registra as execuções observadas e não altera os critérios pré-registrados.

- **RED:** `PYTHONDONTWRITEBYTECODE=1 python3 -m unittest -v test_targeted_mutation_full_output_contract` saiu 1: 3 testes, 1 passou, 1 falhou e 1 deu erro. O controle do retorno padrão já passou. O caso integrado recebeu apenas o tail e classificou como `inconclusive` em vez de `killed`; a chamada direta da opção ainda ausente deu `TypeError: run_tests() got an unexpected keyword argument 'full_output'`. A falha reproduziu a causa prevista, não problema de ambiente.
- **GREEN focado:** o mesmo comando após a mudança passou 3/3 em 0,003 s. O caso sintético completo, com `Ran`/`FAILED` antes de mais de 3.000 caracteres posteriores, classificou como `killed`; o relatório manteve exatamente os últimos 3.000 caracteres, sem os marcadores do resumo. O teste do caminho sem opção confirmou o tail legado exato, e o teste da opção retornou o texto completo.
- **Contratos existentes:** `PYTHONDONTWRITEBYTECODE=1 python3 -m unittest -v test_cognitivo_mutation_classification_contract test_cognitivo_mutation_parallel_contract test_cognitivo_mutation_preflight_edges_contract` passou 29/29 em 4,013 s. Cobriu assertion `killed`, sucesso `survived`, crash de extrator `harness_failure`, mistura `inconclusive`, timeout `inconclusive`, sintaxe, `not_applied`, contratos de paralelismo, gate e preflight. Os casos sintéticos dessas suítes não executaram o catálogo real.
- **Gates locais:** Ruff 0.17.1 (`ruff check tools/targeted_mutation.py tools/cognitivo_mutation.py test_targeted_mutation_full_output_contract.py`) passou; `PYTHONDONTWRITEBYTECODE=1 python3 -m py_compile tools/targeted_mutation.py tools/cognitivo_mutation.py test_targeted_mutation_full_output_contract.py` saiu 0; `bash tools/agente/claims_contrato.sh .` saiu 0 com um claim ativo; `python3 tools/agente/validar_registro.py --expirados aviso` saiu 0 com apenas os dois avisos preexistentes de versão 3.4.1 dos agentes Cursor; `git diff --check` saiu 0.
- **Limites:** não foram executados a suíte completa, o catálogo de mutações, reclassificação dos 1.146 resultados, benchmarks, CI hospedada ou cálculo de mutation score. Nenhum teste existente/pin N9 foi alterado nesta fatia. Não houve stage, commit, push, PR, merge ou rebase.
