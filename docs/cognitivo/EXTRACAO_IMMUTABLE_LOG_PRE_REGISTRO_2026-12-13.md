# Pré-registro — extração move-only de `RealImmutableLog`

- Data: 2026-12-13 (America/Sao_Paulo)
- Status: pré-registro e resultados RED/GREEN registrados; PR #260 aberta em draft; atualização de integração ao final.
- Base: `a36beba496118d81ccd792a92bc914314c3b26c2` (`origin/main` local; merge-base confirmado).
- Branch isolada: `prep/immutable-log-extraction-prereg-20261213`.
- Worktree: `/workspace/Nexus-immutable-log-extraction-prereg-20261213`.
- Blob da base de `core/constitutional_brain.py`: `21a8ac5e3fbf9a79a3b76f18cac0e02e6652359c`.
- Blob da base de `test_immutable_log_contract.py`: `0843d890cf54b36fdb71d000f50e8ab22d2c21d3`.
- Escopo autorizado nesta etapa: somente preparar este pré-registro local, antes de qualquer mudança de produção.
- Esta autorização não cobre adicionar ou executar testes, mover código, mudar contratos existentes, atualizar relatórios, abrir claim, stage, commit, push, PR ou merge. Cada etapa futura depende de autorização própria.

## Fatos observados na base

1. `LogEntry` e `RealImmutableLog` ocupam o bloco `MÓDULO 3: IMMUTABLE LOG (POST29)`, aproximadamente linhas 1033–1160 de `core/constitutional_brain.py` (128 linhas). A classe usa SQLite e bibliotecas padrão; não há import de módulo cognitivo dentro do bloco.
2. `CompleteNexusBrain` instancia `RealImmutableLog`. A suíte e `test_core_hygiene_contract.py` importam a classe pela fachada `core.constitutional_brain`; os nomes devem continuar acessíveis ali.
3. `test_immutable_log_contract.py` tem 13 testes que cobrem cadeia/hash, triggers append-only, adulteração e remoção, reabertura, instâncias concorrentes, escrita concorrente, falha de serialização, fechamento e context manager.
4. `README.md`, `SECURITY.md` e `CONTINUATION.md` descrevem o comportamento e também limitam a alegação: truncar a ponta final da cadeia não é detectável sem ancorar externamente o `head`. A extração não pode ampliar essa alegação.
5. `test_router_episodic_memory_bridge_contract.py` usa o índice absoluto `source[2033]` para conferir uma linha de importação do módulo episódico. Remover 128 linhas antes desse ponto desloca o índice; a asserção deve migrar para uma busca estrutural única, sem enfraquecer a verificação.
6. `bash tools/agente/pins_teste.sh "$PWD" test_router_episodic_memory_bridge_contract.py test_immutable_log_contract.py test_core_hygiene_contract.py` encontrou pins ativos e saiu com código 4, comportamento informativo do script. O digest atual de `test_router_episodic_memory_bridge_contract.py` é citado como pin ativo em `test_cognitivo_mutation_classifier_contract.py` e `test_episodic_b2b_open_current_contract.py`; há também citação histórica no pré-registro de BeliefTracker. Os testes do log e de higiene também têm pins ativos nos dois consumidores. As citações históricas não devem ser reescritas como se fossem o estado atual.

## Hipótese e objetivo

**Inferência:** o bloco forma uma fronteira coesa e suficientemente isolada para ser candidato a extração move-only. O alvo proposto é `core/immutable_log.py`, fora de `core/cognitivo/`, pois sua responsabilidade é persistência/auditoria constitucional, não uma capacidade cognitiva.

O objetivo futuro, se autorizado, seria retirar o bloco de 128 linhas do monólito e manter `LogEntry` e `RealImmutableLog` reexportados por `core.constitutional_brain`, sem mudança de comportamento, esquema SQLite, dependências ou alegações de segurança.

## Contrato comportamental proposto

- C1 — API compatível: `from core.constitutional_brain import LogEntry, RealImmutableLog` continua funcionando e expõe os mesmos objetos definidos pelo novo módulo; `CompleteNexusBrain` continua criando o log no mesmo caminho e com a mesma configuração. A extração não adiciona esses tipos ao pacote `core.cognitivo`.
- C2 — Persistência compatível: nome da tabela, colunas, tipos, `AUTOINCREMENT`, triggers e `busy_timeout` permanecem iguais. Bancos existentes continuam podendo ser reabertos sem migração.
- C3 — Verificação na abertura: a instância verifica a cadeia existente; se houver entrada adulterada, removida ou reordenada detectável pelo algoritmo atual, fecha a conexão e levanta `ValueError` com sequência e razão compatíveis.
- C4 — Escrita atômica: `log_event` mantém JSON com chaves ordenadas e `allow_nan=False`, começa transação `IMMEDIATE`, carrega o head do banco, calcula o SHA-256 com os mesmos componentes e separadores, commita apenas a entrada válida e atualiza `current_hash` somente após commit. Qualquer exceção durante a transação provoca rollback e se propaga.
- C5 — Cadeia verificável: `verify_chain()` preserva campos, ordem, razões e conteúdo do relatório atual; continua detectando divergência de `previous_hash` e de `content_hash`.
- C6 — Concorrência: instâncias independentes e threads continuam serializando escritas sem bifurcar a cadeia nem duplicar/omitir sequências.
- C7 — Fechamento: `close()` segue idempotente, o context manager fecha a conexão e a operação posterior à finalização conserva o comportamento atual do SQLite.
- C8 — Isolamento: importar `core.immutable_log` não importa `core.constitutional_brain` nem depende de backends cognitivos; nenhuma dependência de runtime nova é adicionada.
- C9 — Segurança documental: manter explícito que triggers e hash-chain não são assinatura, não impedem um agente com controle do arquivo de reescrever toda a cadeia e não detectam truncamento da ponta final sem âncora externa.

## Casos negativos e critérios de reprovação

Reprovar se qualquer teste contratual existente mudar de resultado; se JSON não serializável ou valor não finito deixar estado parcial; se escrita concorrente quebrar encadeamento; se UPDATE/DELETE comuns deixarem de ser bloqueados; se adulteração/removal detectável passar despercebida; se a reabertura de banco válido falhar; se a reabertura de banco inválido deixar de falhar; se o novo módulo depender do monólito; se o índice absoluto continuar sendo usado após a remoção; ou se qualquer pin não correspondente a um arquivo de teste deliberadamente alterado mudar.

Não criar teste afirmando que truncamento final é detectável sem âncora externa: isso contradiz a limitação registrada e não é capacidade desta extração.

## Escopo proposto para uma autorização futura

A execução futura deve ser limitada a:

1. Novo `core/immutable_log.py` com `LogEntry` e `RealImmutableLog` movidos sem edição semântica.
2. `core/constitutional_brain.py` com reexport compatível e remoção apenas do bloco movido.
3. Novo `test_immutable_log_extraction_contract.py` para identidade dos reexports, isolamento de import e equivalência estrutural do bloco movido.
4. Emenda estrita de `test_router_episodic_memory_bridge_contract.py` para substituir somente `source[2033]` por busca exata e única da linha de importação episódica. Atualizar apenas os pins ativos dessa suíte nos dois consumidores acima, após rodar `pins_teste.sh`; preservar a citação histórica no pré-registro de BeliefTracker e todos os demais pins.
5. Regenerar `AUDIT_REALITY_REPORT.md` e `audit_reality.json` somente se o gerador mostrar diferença causada pela extração.

Não ficam autorizadas nesta proposta outras mudanças de produção, teste, pin, workflow, dependência, documentação, claim, continuidade, commit ou publicação. Se for necessário ampliar o escopo, interromper e pedir autorização específica.

## Verificações planejadas após autorização própria

1. Registrar o baseline dos testes focados antes da edição; adicionar apenas o teste novo em RED e confirmar que ele falha porque o módulo ainda não existe, sem alterar a suíte existente.
2. Fazer a extração move-only com a fachada e a emenda estrutural acima; comparar o bloco movido com o blob da base, desconsiderando apenas mudanças de indentação/import explicitamente necessárias.
3. Rodar `test_immutable_log_contract.py`, `test_core_hygiene_contract.py`, o teste novo e o contrato de router afetado com `pytest` e `unittest`.
4. Rodar `tools/agente/pins_teste.sh` nos testes efetivamente alterados; recalcular exclusivamente os pins ativos identificados.
5. Rodar Ruff, `compileall`, `git diff --check`, suíte integral e a auditoria de realidade; registrar skips, xfails e avisos sem tratá-los como aprovação.
6. Solicitar revisão independente somente leitura do diff final se o escopo de produção for autorizado. Stage, commit e publicação permanecem fora deste pré-registro.

## Estado desta preparação antes da etapa GREEN

Nenhum teste foi executado e nenhum arquivo de produção foi alterado nesta etapa. O trabalho permanece em branch/worktree local isolada, baseada em `a36beba496118d81ccd792a92bc914314c3b26c2`; sem stage, commit ou publicação.


## Resultado RED e referência estrutural (2026-12-13 00:48 BRT)

O estado descrito em “Estado desta preparação” registrava a preparação antes da etapa RED. Depois, somente o teste novo foi executado: `PYTHONPATH=. python -m unittest -v test_immutable_log_extraction_contract`. Resultado: `Ran 3 tests`; 2 falharam como esperado porque `core.immutable_log` ainda não existe (`ModuleNotFoundError` e módulo ausente); o teste que mantém os tipos fora de `core.cognitivo` passou. Código de saída 1. Nenhum arquivo de produção foi alterado.

Como referência adicional para a comparação move-only, o SHA-256 de `\n`.join(`ast.dump(node, include_attributes=False)`) para as definições `LogEntry` e `RealImmutableLog`, na ordem e no `HEAD` desta base, é `d6845420b632f028b73d9bfe915f8ea2ba780ec597176350485504e681c68fdb`. Esse fingerprint complementa, mas não substitui, a revisão do diff nem os critérios C1–C9 já registrados.

## Resultado GREEN da etapa autorizada (2026-12-13 01:49 BRT)

A autorização posterior foi limitada à execução local do escopo move-only acima, incluindo a emenda estrita da suíte do router e a atualização apenas dos pins ativos que apontam para essa suíte. Stage, commit, push, PR e merge permaneceram fora do escopo.

- Antes da edição de produção, o baseline focado passou: `PYTHONPATH=. python -m pytest -q test_immutable_log_contract.py test_core_hygiene_contract.py test_router_episodic_memory_bridge_contract.py` — 48 testes e 29 subtestes aprovados.
- O fingerprint AST das classes movidas continuou exatamente `d6845420b632f028b73d9bfe915f8ea2ba780ec597176350485504e681c68fdb`; a extração manteve o reexport da fachada. O nome `core.constitutional_brain.json` foi preservado porque `test_tool_cache_key_contract.py` o usa como seam de monkeypatch; as anotações Ruff adicionadas não alteram a execução.
- `test_router_episodic_memory_bridge_contract.py` agora exige uma única linha de importação episódica e compara a linha completa, sem índice absoluto.
- Digest do router: `7c041b36506ef68702ce028662f9494e4343e189569ccf7fadce01b1eaa0aa9c` → `0017b79228ea3999f20669313e83651b9d94ecb8e4f61e43578edb5b28201805`. Atualizado somente em `test_cognitivo_mutation_classifier_contract.py` e `test_episodic_b2b_open_current_contract.py`. Os pins de `test_immutable_log_contract.py` (`c009e34c73a1169aadae4c360b6e45c38bd5a6e98e15d9e80717b28a24574f02`) e `test_core_hygiene_contract.py` (`3de0b0e1e1217b4fe8ea8093c77f6d829c83d89c088f89cd928c0da13573c4a6`) permaneceram inalterados; a citação histórica no pré-registro de BeliefTracker também permaneceu intocada.
- A cópia isolada do gerador mostrou diferenças nos relatórios derivados da extração: o núcleo passou a 22.751 linhas, 205 classes e 675 funções; `core.immutable_log.py` entrou como módulo extraído com 137 linhas, 2 classes e 8 funções. `AUDIT_REALITY_REPORT.md` e `audit_reality.json` foram regenerados pelo gerador oficial.

### Verificações

- Contratos focados com `pytest`: 52 testes e 29 subtestes aprovados.
- `test_tool_cache_key_contract.py` e `test_immutable_log_extraction_contract.py`: 9 testes e 7 subtestes aprovados.
- Contratos dos pins atualizados: 2 aprovados.
- Suíte integral `LC_ALL=C.UTF-8 PYTHONPATH=. python -m unittest discover -p 'test_*.py'`: 1.859 testes; `OK`, com 9 skips e 5 expected failures.
- `ruff check core vita tools test_*.py benchmarks/nexus_pomdp_benchmark_v2.py`, `python -m compileall -q core`, geração dos relatórios e `git diff --check`: concluídos com saída 0.
- A suíte registrou dependências opcionais ausentes (`psutil`, FAISS/SentenceTransformers) e usou os fallbacks previstos; os skips e expected failures foram reportados separadamente, não tratados como aprovações.
- Revisão independente somente leitura: sem achados de compatibilidade ou fidelidade move-only; confirmou identidade do reexport, isolamento de import, pins e relatórios. A classe extraída passa a expor `__module__ == "core.immutable_log"`, conforme o contrato novo.

No checkpoint GREEN, o resultado estava apenas na worktree local, sem arquivos preparados no índice Git, commit ou publicação; o estado posterior está registrado abaixo.

## Atualização de publicação e integração (2026-12-13 13:51 BRT)

- O retarget dos seis mutantes e os dois fingerprints necessários foram commitados em `a1432019dff6be59bcafed1d0ba7ee856d8df0f8`, na branch `prep/immutable-log-extraction-prereg-20261213`, sobre `main` `a36beba496118d81ccd792a92bc914314c3b26c2`.
- A draft PR #260 está aberta em https://github.com/pedromiorini/Nexus/pull/260; no head `a143201`, os oito checks hospedados passaram. A PR permanece em draft.
- O gate isolado de mutação registrou 102/102 mortos, zero sobreviventes e zero não aplicados; os seis mutantes de log foram mortos em `core/immutable_log.py`. Após o retarget, os 52 testes focados passaram; Ruff, `py_compile`, `git diff --check` e a checagem de pins ativos também passaram. O relatório local do gate está em `/tmp/nexus-pr260-targeted-mutation-report.json`.
- A suíte integral não foi rerodada após o retarget. O resultado integral anterior registrado acima não deve ser interpretado como execução no head `a143201`.
- Revisões de integração não encontraram defeito na extração. A compatibilidade de pickle entre versões não foi testada; `LogEntry.__module__` agora é `core.immutable_log`, então objetos pickled por essa versão podem não ser carregados por versões anteriores sem esse módulo. Não foi encontrado uso interno nem contrato de serialização dessa classe.
- Coordenação dos relatórios: a PR #256 (`6856abec007fde621f76801dd74f0e5445c3ee99`, base antiga `e0cf622e2f9d74046ce1857ad4fa2daea5f05ef9`) está aberta em draft e conflita com o `main` atual `a36beba`; ela também altera `AUDIT_REALITY_REPORT.md` e `audit_reality.json`. Os relatórios deste head da #260 refletem a extração, mas não a mudança da #256. Sequência recomendada: resolver a #256 contra a base atual e regenerar/verificar os dois relatórios nessa árvore; depois que a mudança entrar na base, atualizar a #260 para essa base, regenerar os relatórios sobre a árvore combinada, conferir que estão limpos e rerodar os checks pertinentes. Nenhuma alteração foi feita na #256, e a #260 deve continuar em draft até essa sequência ser resolvida.

## Integração em cadeia após a atualização da #256 — 2026-12-13 15:00 BRT

- A #256 permaneceu aberta em draft, baseada em `main` `a36beba496118d81ccd792a92bc914314c3b26c2`, no head `a800984403efd0acd9b55807489a62c841236a49`; os oito checks hospedados observados estavam aprovados. A #260 foi rebaseada localmente sobre esse head, preservando seus commits próprios; o snapshot de código validado foi `15fc02171af8a918307cd09332cdf8097468eede`. Não houve mudança em #256 ou `main`.
- O conflito de rebase ficou restrito a `AUDIT_REALITY_REPORT.md`; os relatórios da base foram mantidos até executar `python tools/reality_audit.py` na árvore combinada. A execução foi repetida e os hashes permaneceram iguais. Somente `AUDIT_REALITY_REPORT.md` e `audit_reality.json` mudaram pela geração: 22 módulos extraídos/7.788 linhas; núcleo com 22.751 linhas, 205 classes e 675 funções; `core/immutable_log.py` com 137 linhas, 2 classes e 8 funções.
- Os contratos focados passaram: 108 testes e 1.242 subtestes. `LC_ALL=C.UTF-8 PYTHONPATH=. python -m unittest discover -p 'test_*.py'` passou 1.871 testes, com 9 skips e 5 expected failures. Ruff, compilação dos arquivos afetados e `git diff --check` passaram.
- Revisão independente somente leitura: sem achados de regressão no código ou divergência nos relatórios; a nota de continuidade sobre a base dos relatórios foi atualizada. O ambiente informou ausência de `psutil` e FAISS/SentenceTransformers, usando os fallbacks previstos. Compatibilidade de pickle entre versões continua não testada.
- `pins_teste.sh` nos dois relatórios retornou `OK: sem pins`. A busca abrangente por testes retornou código 4 por encontrar pins existentes, mas os digests atuais conferem com os valores registrados; nenhum teste protegido mudou nesta integração.
- Este checkpoint foi registrado antes da atualização remota da branch/base da #260; os checks hospedados após o rebase ainda estavam pendentes. A coordenação mantém ambas as PRs em draft e não mescla nenhuma delas.
