# Evolução controlada — 2026-12-31 (noite)

Pré-registro desta rodada. Os critérios C e N abaixo foram escritos **antes** do commit RED e **antes** da guarda. Se um critério pré-registrado falhar, a rodada para e o critério não é ajustado. `CONTINUATION.md` não será editado: o arquivo está no escopo declarado de Axis em `docs/agentes/REGISTRO_AGENTES.yaml`. O bloco `NEXUS-CURRENT-STATE` dos quatro documentos de estado não será reescrito. `NEXUS_EVIDENCE.md`, `NEXUS_KNOWLEDGE.md`, `SECURITY_TRIAGE.md`, `core/constitutional_brain.py`, `tools/targeted_mutation.py` e `tools/cognitivo_mutation.py` não serão editados. `core/reminiscence_bump.py` e `core/cognitivo/narrative_coherence.py` não serão tocados. Nenhum `test_*.py` existente será editado. Esta seção não é evidência de capacidade.

- **Data:** 2026-12-31
- **Branch:** `cursor/knowledge-graph-confidence-985e`
- **Base:** `5ed0741c8e28f3a82abb0254b6aab8b28da3f6a8` (`origin/main`; `git rev-parse` no início, depois de `git fetch origin main`)
- **Agent-Id:** `grok-bot`
- **Instruções:** SHA-256 `8f03762d2a2d128eea955597f1b55210e387c08385bdc5544514ea2f39701b5d` no ponto de entrada, no anexo da tarefa e no artefato `docs/agentes/versoes/3.4.2/8f03762d2a2d128eea955597f1b55210e387c08385bdc5544514ea2f39701b5d.md`. Os três hashes coincidiram. Versão aceita `3.4.2`, já no registro de `grok-bot`. A Constituição prevalece.

## Coordenação

`list_pull_requests` state open devolveu lista vazia. Claims na `main`: `claims: []`. PRs #38–#50 e #60 estão fechadas e não serão comentadas, fechadas, rebaseadas nem terão branches apagadas.

Nenhum PR aberto toca `core/cognitivo/knowledge_graph.py`. `core/constitutional_brain.py` não será editado. Os contratos existentes de grafo (`test_knowledge_graph_contract.py`, `test_knowledge_graph_hops_contract.py`, `test_knowledge_graph_endpoint_hops_contract.py`, `test_temporal_graph_integration_contract.py`) estão pinados em N9; não serão editados. O contrato novo será `test_knowledge_graph_confidence_contract.py`. `bash tools/agente/pins_teste.sh . core/cognitivo/knowledge_graph.py docs/agentes/CLAIMS.yaml` saiu 0 (`OK: sem pins`).

Tensão com a regra 7 e a §11.3: o handoff iria para `CONTINUATION.md`. Esse arquivo está no escopo declarado de Axis. O registro fica neste arquivo. Tensão com a §8.5: `tools/targeted_mutation.py` não receberá mutante novo; o arquivo está no histórico das PRs #38–#50 e no escopo do Axis. Relatórios de realidade serão regenerados só se `artefatos_drift.sh` sair 7.

Candidatos lidos e não escolhidos: `cluster_memories_temporally` e `construct_life_chapter` já foram guardados hoje (#301, #302); `retrieve_by_context` já caracteriza threshold inválido só quando há memória; `get_events_between` já caracteriza `"a"`/`"b"` no contrato pinado; `set_prospective_memory`, `focus_on` e `rollout_planning` estão em módulos cujo SHA de fonte está congelado em `tools/cognitivo_eval.py`; `emotion_system.py` pina o AST das classes; `add_relation` com `temporal_store` já recusa confidence inválido via `TemporalFactStore.assert_fact`.

## Fenômeno

Em `5ed0741`, `RealKnowledgeGraph.add_entity` e `add_relation` gravam `confidence` sem guarda. Sem `temporal_store`, `add_relation` ainda cria entidades `auto_created` com `0.5` antes de gravar a relação. Com `temporal_store`, `assert_fact` já recusa confidence inválido e o grafo permanece vazio. Sonda local, produção ainda a da base, CPython 3.11.18:

| entrada | `add_entity("a","t", confidence=…)` | estado |
|---|---|---|
| default, `0.9`, `0`, `1`, `0.0`, `1.0` | devolve entidade | valor gravado com o tipo recebido (`0`/`1` ficam `int`) |
| `True` / `False` | devolve entidade | bool gravado; média `1.0` / `0.0` |
| `-0.1`, `1.1`, NaN, ±infinito | devolve entidade | média fora de `[0, 1]` ou não finita |
| `"0.9"`, `None`, lista | devolve entidade | tipo cru gravado; `get_statistics` levanta `TypeError` |
| `Decimal("0.9")`, `numpy.int64(1)`, `numpy.True_` | devolve entidade | tipo numpy/Decimal gravado |
| `numpy.float64(0.9)` | devolve entidade | `float64` gravado |
| overwrite `0.9` → `0.3` | atualiza no lugar | `total_entities` permanece 1 |

| entrada | `add_relation("s","p","o", confidence=…)` sem store | estado |
|---|---|---|
| default `0.9` | devolve relação | auto-cria `s` e `o` com `0.5`; `total_relations` 1 |
| `True`, NaN, `1.1`, `"0.9"`, `None` | devolve relação | confidence cru; autos criados |
| `1.5` | devolve relação | autos com `0.5`; relação com `1.5` |

Call sites de produção usam default, `0.9`, `1.0`, `0.6` e `0.7`. Contratos existentes usam `0.9`, `0.3`, `0.8`, `0.4`, `0.2` e `0.7`.

### Hipóteses

- **H1.** Confidence inválido já era `ValueError` antes de gravar entidade ou relação. Falsifica se a chamada devolve ou se o índice cresce.
- **H2.** Bool já era recusado, apesar de ser subclasse de `int`. Falsifica se `True` ou `False` gravam.
- **H3.** NaN, ±infinito, fora de `[0, 1]`, `str`, `None`, recipientes, `Decimal`, `numpy.int64` e `numpy.True_` já eram recusados. Falsifica se qualquer um desses grava.
- **H4.** Default, `0`, `1`, `0.0`, `1.0`, `0.4`, `0.9`, overwrite `0.9`→`0.3`, subclasse de `int` em `{0, 1}` e `numpy.float64` finito em `[0, 1]` preservam o caminho medido. Falsifica se passam a levantar ou se o valor gravado muda de tipo nos casos `int`.

A guarda pretendida recusa bool antes de `int`/`float`, exige número finito e exige o intervalo fechado `[0, 1]`. A recusa ocorre antes de mutar `entity_index`, `relation_index`, o grafo NetworkX/fallback e os contadores, e antes de auto-criar entidades em `add_relation`. Mensagens pré-registradas, iguais às de `TemporalFactStore`:

- tipo, bool ou não finito: `"confidence deve ser um número finito"`
- finito fora de `[0, 1]`: `"confidence deve estar em [0, 1]"`

## Critérios pré-registrados

Comando do contrato, produção ainda a da base no RED e já com a guarda no GREEN:

```sh
PYTHONPATH=. NEXUS_AUDIT_DB=/tmp/nexus_audit_red.sqlite3 LC_ALL=C \
  /tmp/nexus-ci/bin/python -m unittest -v test_knowledge_graph_confidence_contract.py
```

### C — positivos (devem sobreviver no RED e no GREEN)

- **C1.** A fachada `core.constitutional_brain.RealKnowledgeGraph` é a mesma classe extraída.
- **C2.** `add_entity` com default, `0.9`, `0`, `1`, `0.0`, `1.0`, `0.4` e `0.2` grava o valor recebido; `0` e `1` permanecem `int`.
- **C3.** Overwrite `add_entity("n1","person", confidence=0.9)` seguido de `("n1","project", confidence=0.3)` atualiza tipo e confidence e mantém `total_entities == 1`.
- **C4.** `add_relation` default grava `confidence == 0.9`, auto-cria extremos com `0.5` e incrementa `total_relations` para 1.
- **C5.** Subclasse de `int` em `{0, 1}` e `numpy.float64` finito em `[0, 1]` continuam gravando em `add_entity` e `add_relation`.
- **C6.** Hypothesis: floats finitos em `[0, 1]` gravam em `add_entity`.
- **C7.** Depois da guarda, os contratos existentes `test_knowledge_graph_contract`, `test_knowledge_graph_extraction_contract`, `test_knowledge_graph_hops_contract`, `test_knowledge_graph_endpoint_hops_contract`, `test_knowledge_graph_rag_topk_contract` e `test_temporal_graph_integration_contract` permanecem verdes.
- **C8.** `extract_and_add_from_text("Alice is a person. Rain causes floods.")` continua adicionando entidades com `0.6` e relação com `0.7`.
- **C9.** Com `temporal_store`, `add_relation(..., confidence=0.7)` continua gravando fato e relação.

### N — negativos e controles (falham no RED; passam no GREEN, salvo N5)

- **N1.** Cada valor em `_BAD_FINITE` (`True`, `False`, NaN, ±inf, `"0.9"`, `None`, lista, `Decimal("0.9")`, `numpy.int64(1)`, `numpy.True_`, `numpy.float64("nan")`) em `add_entity` levanta `ValueError` `"confidence deve ser um número finito"` e `entity_index` permanece vazio.
- **N2.** `-0.1`, `1.1` e `2.0` em `add_entity` levantam `ValueError` `"confidence deve estar em [0, 1]"` e `entity_index` permanece vazio.
- **N3.** Os mesmos inválidos de N1 e N2 em `add_relation` sem store levantam o `ValueError` correspondente; `entity_index` permanece vazio e `total_relations` permanece 0.
- **N4.** Overwrite de entidade já gravada com confidence inválido levanta `ValueError` e preserva tipo, confidence e `total_entities` anteriores.
- **N5.** Controle: com `temporal_store`, `add_relation(..., confidence=True)` já levanta `ValueError` e não muta grafo nem store (já verdadeiro na base).
- **N6.** Hypothesis: floats finitos fora de `[0, 1]` em `add_entity` são recusados com a mensagem de intervalo, sem gravar.

No RED, C1–C6, C8 e C9 devem passar e N1–N4 e N6 devem falhar. N5 e C7 são controles da base. C7 só se reexecuta depois da guarda. Qualquer C que falhe no GREEN, ou qualquer N (exceto o controle N5, que já passa na base) que continue falhando no GREEN, interrompe a rodada.

## Resultados

Os critérios C/N acima não foram alterados depois da medição.

Python 3.11.18 em `/tmp/nexus-ci`. Ruff 0.17.6, Bandit 1.9.4, Coverage 7.17.5, Hypothesis 6.170.17, NumPy 2.4.6. `PYTHONPATH=.`. `NEXUS_AUDIT_DB` fora do repo. `LC_ALL=C`.

RED, produção ainda a de `5ed0741` (commit `f18f223`, sem a guarda):

```sh
PYTHONPATH=. NEXUS_AUDIT_DB=/tmp/nexus_audit_red.sqlite3 LC_ALL=C \
  /tmp/nexus-ci/bin/python -m unittest -v test_knowledge_graph_confidence_contract.py
```

Saída 1. `Ran 14 tests in 0.121s`. `FAILED (failures=32)`. C1–C6, C8 e C9 passaram. N5 passou. As 12 falhas de N1, as 3 de N2, as 15 de N3, a de N4 e a de N6 são `ValueError not raised`.

A primeira execução GREEN (`c9b8a2d` ainda não commitado) levantou o `ValueError` pré-registrado, mas `assertRaisesRegex` tratou `[0, 1]` como classe de caracteres. Isso não alterou o critério N2/N3/N4/N6: a mensagem observada era exatamente `"confidence deve estar em [0, 1]"`. O matcher passou a usar `re.escape` da mesma mensagem. Com a produção da base e o matcher escapado, o RED repetiu saída 1 e `FAILED (failures=32)`.

GREEN, o mesmo comando depois da guarda (commit `c9b8a2d`): `Ran 14 tests in 0.130s`, saída 0, `OK`. C7: os seis contratos existentes de grafo passaram 45/45, saída 0. N1–N6 passaram. Os critérios C/N não foram ajustados.

### Critérios

| id | RED | GREEN |
|---|---|---|
| C1 | passou | passou |
| C2 | passou | passou |
| C3 | passou | passou |
| C4 | passou | passou |
| C5 | passou | passou |
| C6 | passou | passou |
| C7 | controle da base (não reexecutado no RED isolado) | passou 45/45 |
| C8 | passou | passou |
| C9 | passou | passou |
| N1 | falhou (12× `ValueError not raised`) | passou |
| N2 | falhou (3× `ValueError not raised`) | passou |
| N3 | falhou (15× `ValueError not raised`) | passou |
| N4 | falhou (`ValueError not raised`) | passou |
| N5 | passou | passou |
| N6 | falhou (`ValueError not raised`) | passou |

H1, H2 e H3 foram falsificadas no RED. H4 sobreviveu no controle, antes e depois.

## Gates neste ambiente

- Ruff `check core vita tools test_*.py benchmarks/nexus_pomdp_benchmark_v2.py`: saída 0. `compileall -q` dos mesmos caminhos: saída 0. `git diff --check`: saída 0.
- Suíte `python -m unittest discover -p 'test_*.py'` na base `5ed0741`: `Ran 2264 tests in 135.823s`, `OK (expected failures=5)`, saída 0.
- Suíte no branch depois da guarda, `coverage run --branch -m unittest discover -p 'test_*.py'`: `Ran 2278 tests in 347.616s`, `OK (expected failures=5)`, saída 0. `coverage run --append --branch core/constitutional_brain.py`: saída 0. JSON integrado: `result=passed`, `skipped=["0"]`, listas `missing`/`unexpected`/`conflicting`/`duplicates` vazias.
- Pisos da mesma execução, todos saída 0: total 88%; fila 97%; VRAM 95%; temporal 92%; Vita 81%; núcleo 76%; `core/cognitivo/*` 98%. `core/cognitivo/knowledge_graph.py` 98% (239 statements, 2 miss).
- `python tools/test_summary.py --output /tmp/test-summary.json`: `executed 2278`, `passed 2278`, `failed 0`, `skipped 0`, `result=passed`, saída 0.
- `reality_audit.py`: saída 0. Relatórios regenerados: `knowledge_graph.py` passou de 506 para 518 linhas e de 17 para 18 funções; extraídos de 12609 para 12621.
- Bandit na `main` `5ed0741`, `bandit -q -r core vita tools -f json`: 140 LOW, 0 MEDIUM, 0 HIGH, 0 erros. No branch, `bandit -q -r core vita tools -b /tmp/bandit-base.json -f json`: 0 achados novos, saída 0. Varredura completa no branch: 140 LOW, 0 MEDIUM, 0 HIGH. Comparação de `(arquivo, linha, test_id, severidade, texto)`: `only_branch=[]`, `only_base=[]`. `security_triage.py ... SECURITY_TRIAGE.md --check`: saída 0. `embedded_assert_audit.py /tmp/bandit-branch.json core/constitutional_brain.py`: `ok` true, saída 0.
- `targeted_mutation.py`: `declared 102, applicable 102, killed 102, survived 0, not_applied 0`, score 100, saída 0. Nenhum mutante cita a guarda nova de `confidence`. Nenhum mutante novo foi acrescentado.
- `bash tools/agente/predeleg.sh HEAD origin/main` depois da guarda, com HEAD em `c9b8a2d`, saiu 0 (`OK: sem conflito`). `validar_registro.py --expirados aviso` saiu 0, só os dois avisos de versão 3.4.1. `PY=/tmp/nexus-ci/bin/python bash tools/agente/claims_contrato.sh .` com o claim saiu 0: `OK: 1 claim(s) ativo(s), nenhum contrato de lista vazia`.
- `bash tools/agente/replay/run_replay.sh` não rodou: esta rodada não alterou scripts de guarda nem skills.

## Limitações

- A guarda vale só para `confidence` em `add_entity` e `add_relation`. `valid_from`, `source`, ids e propriedades continuam sem essa validação no caminho sem store; com store, `TemporalFactStore` já recusa vários desses campos.
- Subclasse de `int` em `{0, 1}` continua aceita e o valor gravado permanece a instância recebida. `numpy.float64` finito em `[0, 1]` também é aceito, porque é subclasse de `float`. `numpy.int64` é recusado.
- `0` e `1` continuam gravados como `int` quando recebidos assim.
- Entidades e relações já gravadas com confidence inválido não são revalidadas na leitura, em `rag_query` nem em `get_statistics`.
- `max_hops` de `multihop_query` ficou fora deste item.

## Não verificado

Python 3.12 e 3.13 locais, actionlint, zizmor e o CI hospedado deste head. A demo `python core/constitutional_brain.py` não foi executada isoladamente além do append de coverage; o banner dela não seria evidência de capacidade. Mutação dirigida da guarda nova. `tools/cognitivo_mutation.py` não foi reexecutado neste ambiente. A atestação `state_consistency_audit.py` não foi reproduzida no formato do job. PRs #38–#50 e #60 não foram comentadas, rebaseadas nem tiveram branches apagadas. Nenhum verificador desta sessão falhou depois da guarda; `docs/agentes/LICOES_APRENDIDAS.md` não recebeu entrada nova. `bash tools/agente/artefatos_drift.sh .`, `claims_contrato.sh` e `claim_saida.sh . grok-bot` no head entregue ficam medidos no relatório da entrega, depois deste commit.

`docs/agentes/CLAIMS.yaml` ganhou um claim de `grok-bot` no primeiro commit (`expira_em: 2027-01-03T18:00:00+00:00`; arquivos `core/cognitivo/knowledge_graph.py`, `test_knowledge_graph_confidence_contract.py`, este handoff e `docs/agentes/CLAIMS.yaml`). Este commit devolve `claims: []` (§9C.3). Esta rodada não marca o PR como pronto e não mescla.
