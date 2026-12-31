# Evolução controlada — 2026-12-31 (tarde)

Pré-registro desta rodada. Os critérios C e N abaixo foram escritos **antes** do commit RED e **antes** da guarda. Se um critério pré-registrado falhar, a rodada para e o critério não é ajustado. `CONTINUATION.md` não será editado: o arquivo está no escopo declarado de Axis em `docs/agentes/REGISTRO_AGENTES.yaml`. O bloco `NEXUS-CURRENT-STATE` dos quatro documentos de estado não será reescrito. `NEXUS_EVIDENCE.md`, `NEXUS_KNOWLEDGE.md`, `SECURITY_TRIAGE.md`, `core/constitutional_brain.py`, `tools/targeted_mutation.py` e `tools/cognitivo_mutation.py` não serão editados. `core/reminiscence_bump.py` e a branch da PR #301 não serão tocados. Nenhum `test_*.py` existente será editado. Esta seção não é evidência de capacidade.

- **Data:** 2026-12-31
- **Branch:** `cursor/narrative-chapter-times-48dd`
- **Base:** `f9219e64f5dfb03d881e78efc587c12e60e6a0d2` (`origin/main`; `git rev-parse` no início, depois de `git fetch origin main`)
- **Agent-Id:** `grok-bot`
- **Instruções:** SHA-256 `8f03762d2a2d128eea955597f1b55210e387c08385bdc5544514ea2f39701b5d` no ponto de entrada, no anexo da tarefa e no artefato `docs/agentes/versoes/3.4.2/8f03762d2a2d128eea955597f1b55210e387c08385bdc5544514ea2f39701b5d.md`. Os três hashes coincidiram. Versão aceita `3.4.2`, já no registro de `grok-bot`. A Constituição prevalece.

## Coordenação

`list_pull_requests` state open devolveu só a #301 (`cursor/reminiscence-window-size-34ea`, draft, head `a091f4ac752852ee3dc4d95722ded0e9dcd4039c`). Arquivos da #301: `AUDIT_REALITY_REPORT.md`, `audit_reality.json`, `core/reminiscence_bump.py`, `docs/agentes/EVOLUCAO_2026-12-31.md` e `test_reminiscence_window_size_contract.py`. O `CLAIMS.yaml` desse head é `claims: []`. Claims na `main`: `claims: []`. PRs #38–#50 e #60 estão fechadas e não serão comentadas, fechadas, rebaseadas nem terão branches apagadas.

Nenhum PR aberto toca `core/cognitivo/narrative_coherence.py`. `core/constitutional_brain.py` não será editado. `test_narrative_coherence_extraction_contract.py` não está pinado. O contrato novo será `test_narrative_chapter_times_contract.py`. `bash tools/agente/pins_teste.sh . core/cognitivo/narrative_coherence.py docs/agentes/CLAIMS.yaml` saiu 0 (`OK: sem pins`).

Tensão com a regra 7 e a §11.3: o handoff iria para `CONTINUATION.md`. Esse arquivo está no escopo declarado de Axis. O registro fica neste arquivo. Tensão com os relatórios de realidade: a #301 já os edita. A guarda deve preservar 374 linhas, 3 classes e 11 funções em `narrative_coherence.py`, para os relatórios versionados permanecerem iguais aos da `main`. Tensão com a §8.5: `tools/targeted_mutation.py` não receberá mutante novo; o arquivo está no histórico das PRs #38–#50 e no escopo do Axis.

Candidatos lidos e não escolhidos: `cluster_memories_temporally` está na PR #301; `retrieve_by_context` já caracteriza threshold inválido só quando há memória; `get_events_between` já caracteriza `"a"`/`"b"` no contrato pinado de raciocínio temporal; `examine_cognitive_state` já foi deixado de lado em rodadas anteriores porque o contrato de extração pina o AST; `emotion_system.py` pina o AST das classes.

## Fenômeno

Em `f9219e6`, `RealNarrativeCoherenceLayer.construct_life_chapter` grava `time_period=(start_time, end_time)` e acrescenta o capítulo em `life_chapters` sem guarda. Sonda local, produção ainda a da base, CPython 3.11.18, `title="t"`, `memory_ids=[]`:

| entrada | `construct_life_chapter` | estado |
|---|---|---|
| `10.0, 20.0` e `0.0, 1.0` (casos do contrato de extração) | devolve capítulo | período gravado; narrativa constrói |
| `10, 20` | devolve capítulo | período `(10, 20)` com `int` |
| `5.0, 5.0` | devolve capítulo | período pontual |
| `-5.0, -1.0` | devolve capítulo | timestamps negativos aceitos |
| `20.0, 10.0` | devolve capítulo | período invertido |
| `True, 20.0` / `10.0, False` | devolve capítulo | bool no período |
| NaN, ±infinito | devolve capítulo | período não finito |
| `"10"`, `None`, lista | devolve capítulo | tipo cru no período |
| `Decimal("10"), Decimal("20")` | devolve capítulo | `Decimal` no período |
| `numpy.float64(10.0), numpy.float64(20.0)` | devolve capítulo | `float64` |
| `numpy.int64(10), numpy.int64(20)` | devolve capítulo | `int64` |
| `numpy.True_, 20.0` | devolve capítulo | numpy bool |
| `memory_ids=None` | `TypeError` | `life_chapters` permanece vazio |

Não há call site de produção além da definição. O contrato de extração chama `("Turning point", 10.0, 20.0, memory_ids)` e `("Undocumented period", 0.0, 1.0, ids)`.

### Hipóteses

- **H1.** Tempos inválidos já eram `ValueError` antes de criar ou anexar o capítulo. Falsifica se a chamada devolve `LifeChapter` ou se `life_chapters` cresce.
- **H2.** Bool já era recusado, apesar de ser subclasse de `int`. Falsifica se `True` ou `False` constroem capítulo.
- **H3.** NaN, ±infinito, `str`, `None`, recipientes, `Decimal`, `numpy.int64`, `numpy.True_` e período invertido já eram recusados. Falsifica se qualquer um desses constrói capítulo.
- **H4.** `10.0/20.0`, `0.0/1.0`, inteiros, período pontual, timestamps negativos, subclasse de `int` e `numpy.float64` finito com `start <= end` preservam o caminho medido, inclusive o alias de `memory_ids` e a assinatura pública. Falsifica se passam a levantar ou se o período gravado muda.

A guarda pretendida recusa bool antes de `int`/`float`, exige número finito nos dois extremos e exige `start_time <= end_time`. A recusa ocorre antes de `LifeChapter(...)` e de `life_chapters.append`. Mensagens pré-registradas:

- tipo, bool ou não finito: `"start_time e end_time devem ser números finitos"`
- finitos com `start_time > end_time`: `"start_time deve ser <= end_time"`

## Critérios pré-registrados

Comando do contrato, produção ainda a da base no RED e já com a guarda no GREEN:

```sh
PYTHONPATH=. NEXUS_AUDIT_DB=/tmp/nexus_audit_red.sqlite3 LC_ALL=C \
  /tmp/nexus-ci/bin/python -m unittest -v test_narrative_chapter_times_contract.py
```

### C — positivos (devem sobreviver no RED e no GREEN)

- **C1.** A fachada `core.constitutional_brain.RealNarrativeCoherenceLayer` é a mesma classe extraída.
- **C2.** `construct_life_chapter("Turning point", 10.0, 20.0, memory_ids)` grava `time_period == (10.0, 20.0)`, preserva o alias de `memory_ids` e anexa o mesmo objeto em `life_chapters`.
- **C3.** `construct_life_chapter("Undocumented period", 0.0, 1.0, ids)` continua com tema `exploration`, tom `neutral` e impacto `0.5`.
- **C4.** Pares `(10, 20)`, `(5.0, 5.0)` e `(-5.0, -1.0)` constroem capítulo e gravam o par recebido.
- **C5.** Subclasse de `int` em `(10, 20)` e `numpy.float64` finito com `start <= end` continuam construindo.
- **C6.** Hypothesis: floats finitos `start <= end` em `[-1e6, 1e6]` constroem e gravam o par.
- **C7.** `python -m unittest -v test_narrative_coherence_extraction_contract.py` permanece verde depois da guarda.
- **C8.** Depois da guarda, `narrative_coherence.py` permanece com 374 linhas, 3 classes e 11 funções; `python tools/reality_audit.py` e `git diff --exit-code -- AUDIT_REALITY_REPORT.md audit_reality.json` saem 0.

### N — negativos e controles (falham no RED; passam no GREEN)

- **N1.** Cada extremo inválido em `_BAD` (`True`, `False`, NaN, ±inf, `"10"`, `None`, lista, `Decimal("10")`, `numpy.int64(10)`, `numpy.True_`, `numpy.float64("nan")`), no `start_time` com `end_time=20.0` e no `end_time` com `start_time=10.0`, levanta `ValueError` com a mensagem de finitude, e `life_chapters` permanece vazio.
- **N2.** Pares finitos invertidos `(20.0, 10.0)` e `(0.0, -1.0)` levantam `ValueError` `"start_time deve ser <= end_time"`, e `life_chapters` permanece vazio.
- **N3.** Hypothesis: floats finitos `start > end` em `[-1e6, 1e6]` são recusados com a mensagem de ordem, sem anexar capítulo.
- **N4.** Controle: `memory_ids=None` com tempos válidos continua `TypeError` e não anexa capítulo (fora do escopo da guarda de tempos).

No RED, C1–C6 devem passar e N1–N3 devem falhar. N4 e C7 são controles da base. C8 só se mede depois da guarda. Qualquer C que falhe no GREEN, ou qualquer N que continue falhando no GREEN, interrompe a rodada.

## Resultados

Ainda não medidos: o RED e o GREEN vêm depois deste pré-registro.
