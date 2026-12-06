# Pré-registro — captura dos transcripts do gate cognitivo

**Estado:** registrado antes de alterações em testes ou implementação.
**Checkout:** branch `investigation/log-capture-20261206`, commit-base `ea2b7558f71fe43a8ff4e36d71cf618a7eca548b`; worktree isolada em `/tmp/Nexus-log-capture-investigation-20261206`.
**Escopo autorizado:** investigar/corrigir localmente a captura de logs, com pré-registro e testes. Não editar o checkout principal, iniciar campanha de mutação ou CI, mudar classificação/catalogo/mutantes/código de produção do Nexus/teste N9, nem criar commit, push ou PR.

## Evidência inicial verificada

- Em `tools/targeted_mutation.py`, `run_tests(..., full_output=True)` retorna `completed.stdout` completo; a chamada padrão mantém apenas `completed.stdout[-3000:]`.
- Em `tools/cognitivo_mutation.py`, `evaluate_mutation` passa a saída completa para `_classify_test_result`, mas serializa apenas `output_tail: output[-3000:]` no relatório.
- `.github/workflows/nexus-contract-gate.yml` executa `python tools/cognitivo_mutation.py --shard <índice>/3` e publica `cognitivo_mutation_report.json` com nome `nexus-cognitivo-mutation-report-<shard>`, retenção de 14 dias. O relatório é publicado por shard; não foi encontrado passo que o baixe/agregue ou interprete downstream. O artefato `targeted_mutation_report.json` pertence a outro gate e não é o relatório cognitivo.
- O catálogo declarado nesta base tem 1.146 entradas e o workflow o divide em 3 shards. Portanto, acrescentar transcript sem limite pode ampliar consideravelmente os artefatos.

## Hipótese e contrato observável

**H1:** um campo aditivo, limitado e verificável no relatório cognitivo preservará mais evidência útil que `output_tail` sem alterar a classificação nem os consumidores existentes. Para transcript de até 16.384 bytes UTF-8, o conteúdo capturado será exato e completo. Para transcript maior, será mantido um excerto determinístico do início e do fim, separado por aviso explícito de truncagem; o registro conterá o tamanho UTF-8 e SHA-256 do transcript integral, e marcará `truncated=true`/`complete=false`. O custo bruto de captura por mutação fica limitado a 16 KiB, com crescimento máximo previsível por shard.

A hipótese fica **rejeitada** se a saída integral não chegar a `evaluate_mutation`, se a captura proposta exigir alteração do classificador, de suas assinaturas ou de outro gate, se a saída truncada puder parecer completa, se o campo exceder o limite estabelecido, ou se a alteração de `output_tail` quebrar compatibilidade. Se o workflow não publicar esse JSON, a implementação também não teria consumidor adequado e não deverá prosseguir.

## Testes discriminantes pré-especificados

1. **Evidência anterior ao tail:** criar transcript com traceback/diagnóstico único anterior aos últimos 3.000 caracteres. O relatório deverá permitir recuperar esse diagnóstico mesmo quando `output_tail` não o contém; verificar também que a classificação recebeu o transcript inteiro e que `output_tail` mantém sua semântica antiga.
2. **Múltiplos eventos e resumo:** transcript sob o limite contendo vários blocos `ERROR`/`FAIL`, linhas de contagem e resumo terminal `Ran`/`FAILED`. A captura completa deverá preservar texto, ordem e linhas de resumo sem omissões.
3. **Limite excedido:** transcript multibyte maior que 16.384 bytes. A captura serializada deverá permanecer dentro do limite de bytes estabelecido, indicar truncagem e separador explícitos, registrar o tamanho/hash calculados sobre o transcript completo e nunca declará-lo completo. O excerto deve preservar início e fim em limites UTF-8 válidos.
4. **Não regressão da classificação:** executar os testes contratuais focados existentes e provar, via mock/spy quando apropriado, que o classificador continua recebendo a saída integral disponível. Não executar mutantes do catálogo.

## Plano e critérios de parada

Após este registro, adicionar primeiro testes determinísticos que falhem na implementação-base; registrar RED, depois implementar somente no runner cognitivo e obter GREEN. Rodar apenas os testes contratuais focados, Ruff nos arquivos Python alterados e `git diff --check`. Não rodar suíte global, gate de mutação, benchmark, CI ou comando de geração de relatórios. Se o limite/representação não puderem ser demonstrados com teste, parar sem implementar ou deixar a limitação explicitamente documentada.

## Adendos de autorização — 2026-12-05

O owner autorizou inicialmente: “Autorizar investigação/correção local da captura de logs, com pré-registro e testes (Recomendado)”. Depois ampliou o escopo para permitir ajuste local do workflow para tentar reter artifacts mesmo quando o gate falha.

O teste `test_ci_gate_shard_contract.py` impedia qualquer `if` em steps do workflow e estava pinado no guard N9. O owner autorizou a exceção restrita com “prossiga”: adicionar `if: always()` somente ao uploader cognitivo, alterar somente a expectativa correspondente do contrato e atualizar somente o digest desse arquivo no mapa N9. Não autorizou alteração da lógica N9, de outros hashes, nem commit, push, PR, CI ou campanha global.

## Integridade do registro

Durante a execução, o adendo de autorização substituiu acidentalmente o texto-base no arquivo local. O texto-base acima foi restaurado a partir da leitura integral do pré-registro capturada nesta conversa antes das alterações. As autorizações e resultados posteriores estão separados em adendos; a versão restaurada é baseada no conteúdo observado, não uma cópia recuperada do filesystem original.

## Resultados posteriores à execução — 2026-12-06

- **RED:** os quatro testes novos falharam antes da implementação com `KeyError: output_transcript`, como previsto pela ausência do campo novo.
- **GREEN da captura:** `PYTHONPATH=. NEXUS_AUDIT_DB=/tmp/nexus_capture_green_final.sqlite3 LC_ALL=C python -m unittest -v test_cognitivo_mutation_log_capture_contract.py` — 4 testes, `OK`.
- **Regressões do classificador:** `PYTHONPATH=. NEXUS_AUDIT_DB=/tmp/nexus_capture_classification_final.sqlite3 LC_ALL=C python -m unittest -v test_cognitivo_mutation_classification_contract.py` — 63 testes, `OK`.
- **Workflow/shards:** `PYTHONPATH=. NEXUS_AUDIT_DB=/tmp/nexus_artifact_workflow_final.sqlite3 LC_ALL=C python -m unittest -v test_ci_gate_shard_contract.py` — 20 testes, `OK`. Inclui validação estrutural de `always()` restrito ao uploader cognitivo e exercícios sintéticos do runner; não é execução hospedada do GitHub Actions.
- **Guard N9:** `PYTHONPATH=. NEXUS_AUDIT_DB=/tmp/nexus_artifact_n9_final.sqlite3 LC_ALL=C python -m unittest -v test_episodic_b2b_open_current_contract.EpisodicB2bOpenCurrentContractTests.test_n9_existing_tests_are_not_edited` — 1 teste, `OK`.
- **Ruff:** `ruff check tools/cognitivo_mutation.py test_cognitivo_mutation_log_capture_contract.py test_ci_gate_shard_contract.py test_episodic_b2b_open_current_contract.py` — `All checks passed!`.
- **Integridade:** `git diff --check` passou; os arquivos novos também foram verificados quanto a whitespace final. SHA-256 de `test_ci_gate_shard_contract.py`: `678f919a2c7bee9a5e1e3592f3d77b9b10f76a8dbdc99f28b6c432741e358b1f`, correspondente ao único pin atualizado; o teste N9 direcionado passou.
- **Estado:** worktree isolada permanece em `investigation/log-capture-20261206`, HEAD esperado, sem commit. Checkout principal continua no HEAD esperado e com exatamente os três paths locais preexistentes descritos acima.
- `actionlint` e `zizmor` não estavam disponíveis. O contrato de workflow passou usando o parser PyYAML existente. Não foi iniciada CI, campanha global ou execução hospedada ponta a ponta; a retenção real do artifact no GitHub Actions continua sem validação direta.

## Arquivos locais desta alteração

- `.github/workflows/nexus-contract-gate.yml` — `if: always()` somente no uploader cognitivo.
- `tools/cognitivo_mutation.py` — captura adicional limitada; classificação e `output_tail` preservados.
- `test_cognitivo_mutation_log_capture_contract.py` — quatro regressões determinísticas novas.
- `test_ci_gate_shard_contract.py` — expectativa ajustada somente para o uploader cognitivo.
- `test_episodic_b2b_open_current_contract.py` — somente o digest correspondente no mapa N9.
- Este pré-registro e relatório de validação.
