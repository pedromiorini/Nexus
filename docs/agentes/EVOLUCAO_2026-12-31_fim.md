# Evolução controlada — 2026-12-31 (fim)

Pré-registro desta rodada. Os critérios C e N abaixo foram escritos **antes** do commit RED e **antes** da guarda. Se um critério pré-registrado falhar, a rodada para e o critério não é ajustado. `CONTINUATION.md` não será editado: o arquivo está no escopo declarado de Axis em `docs/agentes/REGISTRO_AGENTES.yaml`. O bloco `NEXUS-CURRENT-STATE` dos quatro documentos de estado não será reescrito. `NEXUS_EVIDENCE.md`, `NEXUS_KNOWLEDGE.md`, `SECURITY_TRIAGE.md`, `core/constitutional_brain.py`, `tools/targeted_mutation.py` e `tools/cognitivo_mutation.py` não serão editados. `core/reminiscence_bump.py`, `core/cognitivo/narrative_coherence.py` e `core/cognitivo/knowledge_graph.py` não serão tocados. Nenhum `test_*.py` existente será editado. Esta seção não é evidência de capacidade.

- **Data:** 2026-12-31
- **Branch:** `cursor/working-memory-priority-40bb`
- **Base:** `40db6ce13789a7ccabbeea0bd503efa9500da3e1` (`origin/main`; `git rev-parse` no início, depois de `git fetch origin main`)
- **Agent-Id:** `grok-bot`
- **Instruções:** SHA-256 `8f03762d2a2d128eea955597f1b55210e387c08385bdc5544514ea2f39701b5d` no ponto de entrada, no anexo da tarefa e no artefato `docs/agentes/versoes/3.4.2/8f03762d2a2d128eea955597f1b55210e387c08385bdc5544514ea2f39701b5d.md`. Os três hashes coincidiram. Versão aceita `3.4.2`, já no registro de `grok-bot`. A Constituição prevalece.

## Coordenação

`list_pull_requests` state open devolveu lista vazia. Claims na `main`: `claims: []`. PRs #38–#50 e #60 estão fechadas e não serão comentadas, fechadas, rebaseadas nem terão branches apagadas.

Nenhum PR aberto toca `core/cognitivo/working_memory.py`. `core/constitutional_brain.py` não será editado. `test_working_memory_contract.py` está pinado em N9; não será editado. O contrato novo será `test_working_memory_priority_contract.py`. `bash tools/agente/pins_teste.sh . core/cognitivo/working_memory.py docs/agentes/CLAIMS.yaml` saiu 0 (`OK: sem pins`).

Tensão com a regra 7 e a §11.3: o handoff iria para `CONTINUATION.md`. Esse arquivo está no escopo declarado de Axis. O registro fica neste arquivo. Tensão com a §8.5: `tools/targeted_mutation.py` não receberá mutante novo; o arquivo está no histórico das PRs #38–#50 e no escopo do Axis. Relatórios de realidade serão regenerados só se `artefatos_drift.sh` sair 7.

Candidatos lidos e não escolhidos: `cluster_memories_temporally`, `construct_life_chapter` e `add_entity`/`add_relation` já foram guardados hoje (#301, #302, #303); `retrieve_by_context` está em módulo cujo SHA de fonte está congelado em `tools/cognitivo_eval.py`; `submit_attention_request` grava `priority`/`urgency` inválidos, mas `test_attention_routing_extraction_contract.py` pina o AST de `RealAttentionRoutingSystem` e caracteriza `AttentionRequest(..., True, nan, ...)`; `emotion_system.py` pina o AST das classes; `allocate_attention` da working memory já caracteriza o clamp, inclusive `True`/`False`/NaN/±inf, no contrato pinado e no fingerprint WM6.

## Fenômeno

Em `40db6ce`, `CentralExecutive.prioritize_item` faz `boost = priority * 0.3` e `item.activation = min(1.0, item.activation + boost)` sem guarda. Sonda local, produção ainda a da base, CPython 3.11.18, item com `activation=0.5`:

| entrada | `prioritize_item(item, …)` | activation depois |
|---|---|---|
| `1.0`, depois `10.0` (casos do fingerprint WM6) | atualiza | `0.8`, depois `1.0` |
| `0`, `1`, `0.5` | atualiza | `0.5`, `0.8`, `0.65` |
| `-0.1`, `1.1` | atualiza | `0.47`, `0.83` |
| `True` / `False` | atualiza como `1` / `0` | `0.8` / `0.5` |
| NaN | `min(1.0, nan)` | `1.0` |
| `+inf` | atualiza | `1.0` |
| `-inf` | atualiza | `-inf` |
| `"1.0"`, `None`, lista | `TypeError` da multiplicação | `0.5` intacta |
| `Decimal("1.0")` | `TypeError` | `0.5` intacta |
| subclasse de `int` `1`, `numpy.float64(1.0)`, `numpy.int64(1)`, `numpy.True_` | atualiza | `0.8` (`float` ou `float64`) |

O fingerprint WM6 chama só `prioritize_item(item, 1.0)` e depois `10.0`. Não há teto caracterizado: `10.0` é válido. Prioridade negativa finita reduz a activation no caminho medido; esta rodada não impõe intervalo `[0, 1]`.

### Hipóteses

- **H1.** Priority inválido já era `ValueError` `"priority deve ser um número finito"` antes de alterar `activation`. Falsifica se a chamada devolve ou se `activation` muda.
- **H2.** Bool já era recusado, apesar de ser subclasse de `int`. Falsifica se `True` ou `False` alteram `activation`.
- **H3.** NaN, ±infinito, `str`, `None`, recipientes, `Decimal`, `numpy.int64` e `numpy.True_` já eram recusados. Falsifica se qualquer um desses altera `activation` ou levanta só `TypeError`.
- **H4.** `1.0`, `10.0`, `0`, `1`, `0.5`, `-0.1`, `1.1`, subclasse de `int` `1` e `numpy.float64(1.0)` preservam o boost medido. Falsifica se passam a levantar ou se `1.0`/`10.0` deixam de produzir `0.8`/`1.0`.

A guarda pretendida recusa bool antes de `int`/`float` e exige número finito. A recusa ocorre antes de multiplicar ou gravar `item.activation`. Mensagem pré-registrada:

- tipo, bool ou não finito: `"priority deve ser um número finito"`

## Critérios pré-registrados

Comando do contrato, produção ainda a da base no RED e já com a guarda no GREEN:

```sh
PYTHONPATH=. NEXUS_AUDIT_DB=/tmp/nexus_audit_red.sqlite3 LC_ALL=C \
  /tmp/nexus-ci/bin/python -m unittest -v test_working_memory_priority_contract.py
```

### C — positivos (devem sobreviver no RED e no GREEN)

- **C1.** A fachada `core.constitutional_brain.CentralExecutive` é a mesma classe extraída.
- **C2.** Item com `activation=0.5`: `priority=1.0` produz `0.8`; em seguida `priority=10.0` produz `1.0`.
- **C3.** `0`, `1`, `0.5`, `-0.1` e `1.1` produzem `0.5`, `0.8`, `0.65`, `0.47` e `0.83`.
- **C4.** Subclasse de `int` `1` e `numpy.float64(1.0)` continuam produzindo `0.8`.
- **C5.** Hypothesis: floats finitos alteram `activation` pela fórmula `min(1.0, 0.5 + priority * 0.3)`.
- **C6.** Depois da guarda, `test_working_memory_contract` permanece verde, inclusive WM6 (`WM_GOLDEN_SHA`).
- **C7.** `prioritize_item` continua devolvendo `None` no caminho válido.

### N — negativos e controles (falham no RED; passam no GREEN, salvo N5)

- **N1.** Cada valor em `_BAD_FINITE` (`True`, `False`, NaN, ±inf, `"1.0"`, `None`, lista, `Decimal("1.0")`, `numpy.int64(1)`, `numpy.True_`, `numpy.float64("nan")`) levanta `ValueError` `"priority deve ser um número finito"` e `activation` permanece `0.5`.
- **N2.** Segunda chamada com priority inválido depois de `1.0` levanta `ValueError` e preserva `activation == 0.8`.
- **N3.** Hypothesis: NaN não é gerado aqui; o controle de tipo já está em N1. Sem N3 de intervalo, porque `10.0` e `-0.1` são válidos no caminho medido.
- **N4.** `str`, `None` e lista, que hoje levantam `TypeError`, passam a `ValueError` com a mensagem pré-registrada e sem gravar.
- **N5.** Controle: `allocate_attention("planning", strength=2.0)` continua devolvendo `strength == 1.0` (já verdadeiro na base; o clamp caracterizado não muda).

No RED, C1–C5 e C7 devem passar e N1, N2 e N4 devem falhar. N5 e o clamp existente são controles da base. C6 só se reexecuta depois da guarda. Qualquer C que falhe no GREEN, ou qualquer N (exceto o controle N5, que já passa na base) que continue falhando no GREEN, interrompe a rodada.

## Resultados

Os critérios C/N acima não foram alterados depois da medição.

Python 3.11.18 em `/tmp/nexus-ci`. Ruff 0.17.6, Bandit 1.9.4, Coverage 7.17.5, Hypothesis 6.170.17, NumPy 2.4.6. `PYTHONPATH=.`. `NEXUS_AUDIT_DB` fora do repo. `LC_ALL=C`.

RED, produção ainda a de `40db6ce` (commit `46e4082`, sem a guarda):

```sh
PYTHONPATH=. NEXUS_AUDIT_DB=/tmp/nexus_audit_red.sqlite3 LC_ALL=C \
  /tmp/nexus-ci/bin/python -m unittest -v test_working_memory_priority_contract.py
```

Saída 1. `Ran 8 tests in 0.045s`. `FAILED (failures=9, errors=4)`. C1–C5, C7 e N5 passaram. As 8 falhas de N1 (`True`, `False`, NaN, ±inf, `numpy.int64(1)`, `numpy.True_`, `numpy.float64("nan")`) e a falha de N2 são `ValueError not raised`. Os 4 erros de N1/N4 são `TypeError` da multiplicação em `"1.0"`, `None`, lista e `Decimal("1.0")`.

GREEN, o mesmo comando depois da guarda (commit `a38b746`): `Ran 8 tests in 0.050s`, saída 0, `OK`. C6: `test_working_memory_contract` passou 38/38, saída 0, inclusive WM6. N1, N2, N4 e N5 passaram. Os critérios C/N não foram ajustados.

### Critérios

| id | RED | GREEN |
|---|---|---|
| C1 | passou | passou |
| C2 | passou | passou |
| C3 | passou | passou |
| C4 | passou | passou |
| C5 | passou | passou |
| C6 | controle da base (não reexecutado no RED isolado) | passou 38/38 |
| C7 | passou | passou |
| N1 | falhou (8× `ValueError not raised`; 4× `TypeError`) | passou |
| N2 | falhou (`ValueError not raised`) | passou |
| N3 | sem caso próprio; coberto por N1 | sem caso próprio |
| N4 | falhou (4× `TypeError`) | passou |
| N5 | passou | passou |

H1, H2 e H3 foram falsificadas no RED. H4 sobreviveu no controle, antes e depois.

## Gates neste ambiente

- Ruff `check core vita tools test_*.py benchmarks/nexus_pomdp_benchmark_v2.py`: saída 0. `compileall -q` dos mesmos caminhos: saída 0. `git diff --check`: saída 0.
- Suíte `python -m unittest discover -p 'test_*.py'` na base `40db6ce`: `Ran 2278 tests in 141.215s`, `OK (expected failures=5)`, saída 0.
- Suíte no branch depois da guarda, `coverage run --branch -m unittest discover -p 'test_*.py'`: `Ran 2286 tests in 364.913s`, `OK (expected failures=5)`, saída 0. `coverage run --append --branch core/constitutional_brain.py`: saída 0. JSON integrado: `result=passed`, `skipped=["0"]`, listas `missing`/`unexpected`/`conflicting`/`duplicates` vazias.
- Pisos da mesma execução, todos saída 0: fila 97%; VRAM 95%; temporal 92%; Vita 81%; núcleo 75%; `core/cognitivo/*` 98%. `core/cognitivo/working_memory.py` 95% (261 statements, 12 miss).
- `python tools/test_summary.py --output /tmp/test-summary.json`: `executed 2286`, `passed 2286`, `failed 0`, `skipped 0`, `result=passed`, saída 0.
- `reality_audit.py`: saída 0. Relatórios regenerados: `working_memory.py` passou de 558 para 568 linhas e de 33 para 34 funções; extraídos de 12621 para 12631.
- Bandit na `main` `40db6ce`, `bandit -q -r core vita tools -f json`: 140 LOW, 0 MEDIUM, 0 HIGH, 0 erros. No branch, `bandit -q -r core vita tools -b /tmp/bandit-base.json -f json`: 0 achados novos, saída 0. Varredura completa no branch: 140 LOW, 0 MEDIUM, 0 HIGH. Comparação de `(arquivo, linha, test_id, severidade, texto)`: `only_branch=[]`, `only_base=[]`. `security_triage.py ... SECURITY_TRIAGE.md --check`: saída 0. `embedded_assert_audit.py /tmp/bandit-branch.json core/constitutional_brain.py`: `ok` true, saída 0.
- `targeted_mutation.py`: `declared 102, applicable 102, killed 102, survived 0, not_applied 0`, score 100, saída 0. Nenhum mutante cita a guarda nova de `priority`. Nenhum mutante novo foi acrescentado.
- `bash tools/agente/predeleg.sh HEAD origin/main` depois da guarda, com HEAD em `a38b746`, saiu 0 (`OK: sem conflito`). `validar_registro.py --expirados aviso` saiu 0, só os dois avisos de versão 3.4.1. `PY=/tmp/nexus-ci/bin/python bash tools/agente/claims_contrato.sh .` com o claim saiu 0: `OK: 1 claim(s) ativo(s), nenhum contrato de lista vazia`.
- `bash tools/agente/replay/run_replay.sh` não rodou: esta rodada não alterou scripts de guarda nem skills.

## Limitações

- A guarda vale só para `priority` em `prioritize_item`. `item` continua sem validação de tipo; `None` ainda levanta `AttributeError` depois da guarda de `priority` se `priority` for válido.
- Não há intervalo `[0, 1]`: `10.0` e `-0.1` continuam aceitos, como no caminho medido. Prioridade negativa finita reduz `activation`.
- Subclasse de `int` continua aceita. `numpy.float64` finito também é aceito, porque é subclasse de `float`. `numpy.int64` é recusado.
- `allocate_attention` continua com o clamp caracterizado, inclusive `True`/`False`/NaN/±inf.
- Activation já gravada com priority inválido não é revalidada na leitura.

## Não verificado

Python 3.12 e 3.13 locais, actionlint, zizmor e o CI hospedado deste head. A demo `python core/constitutional_brain.py` não foi executada isoladamente além do append de coverage; o banner dela não seria evidência de capacidade. Mutação dirigida da guarda nova. `tools/cognitivo_mutation.py` não foi reexecutado neste ambiente. A atestação `state_consistency_audit.py` não foi reproduzida no formato do job. PRs #38–#50 e #60 não foram comentadas, rebaseadas nem tiveram branches apagadas. Nenhum verificador desta sessão falhou depois da guarda; `docs/agentes/LICOES_APRENDIDAS.md` não recebeu entrada nova. `bash tools/agente/artefatos_drift.sh .`, `claims_contrato.sh` e `claim_saida.sh . grok-bot` no head entregue ficam medidos no relatório da entrega, depois deste commit.

`docs/agentes/CLAIMS.yaml` ganhou um claim de `grok-bot` no primeiro commit (`expira_em: 2027-01-04T00:00:00+00:00`; arquivos `core/cognitivo/working_memory.py`, `test_working_memory_priority_contract.py`, este handoff, `docs/agentes/CLAIMS.yaml`, `AUDIT_REALITY_REPORT.md` e `audit_reality.json`). Este commit devolve `claims: []` (§9C.3). Esta rodada não marca o PR como pronto e não mescla.
