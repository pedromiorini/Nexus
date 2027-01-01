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
