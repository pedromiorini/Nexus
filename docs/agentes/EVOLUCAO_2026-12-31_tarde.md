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

Os critérios C/N acima não foram alterados depois da medição.

Python 3.11.18 em `/tmp/nexus-ci` (`uv python install 3.11`; `uv pip install --python /tmp/nexus-ci/bin/python --require-hashes -r requirements-ci.lock`). Ruff 0.17.6, Bandit 1.9.4, Coverage 7.17.5, Hypothesis 6.170.17, NumPy 2.4.6. `PYTHONPATH=.`. `NEXUS_AUDIT_DB` fora do repo. `LC_ALL=C`.

RED, produção ainda a de `f9219e6` (commit `e51ae3c`, sem a guarda):

```sh
PYTHONPATH=. NEXUS_AUDIT_DB=/tmp/nexus_audit_red.sqlite3 LC_ALL=C \
  /tmp/nexus-ci/bin/python -m unittest -v test_narrative_chapter_times_contract.py
```

Saída 1. `Ran 10 tests in 0.480s`. `FAILED (failures=27)`. C1–C6 passaram: `test_facade_reexports_the_same_layer_class`, `test_extraction_cases_keep_measured_chapter`, `test_valid_ordered_times_keep_stored_period`, `test_int_subclass_ordered_times_still_construct`, `test_numpy_float64_finite_ordered_times_still_construct` e `test_generated_ordered_finite_times_are_kept`. N4 passou. As 24 falhas de N1, as 2 de N2 e a de N3 são `ValueError not raised`.

GREEN, o mesmo comando depois da guarda (commit `0b3574b`): `Ran 10 tests in 0.066s`, saída 0, `OK`. C7: `test_narrative_coherence_extraction_contract.py` passou 18/18, saída 0. C8: `wc -l` = 374; AST 3 classes e 11 funções; `python tools/reality_audit.py` e `git diff --exit-code -- AUDIT_REALITY_REPORT.md audit_reality.json` saíram 0. N1–N4 passaram. O contrato novo não foi ajustado depois do GREEN.

### Critérios

| id | RED | GREEN |
|---|---|---|
| C1 | passou | passou |
| C2 | passou | passou |
| C3 | passou | passou |
| C4 | passou | passou |
| C5 | passou | passou |
| C6 | passou | passou |
| C7 | controle da base (não reexecutado no RED isolado) | passou 18/18 |
| C8 | n/a (mede-se depois da guarda) | passou (374/3/11; relatórios sem diff) |
| N1 | falhou (24× `ValueError not raised`) | passou |
| N2 | falhou (2× `ValueError not raised`) | passou |
| N3 | falhou (`ValueError not raised`) | passou |
| N4 | passou | passou |

H1, H2 e H3 foram falsificadas no RED. H4 sobreviveu no controle, antes e depois.

## Gates neste ambiente

- Ruff `check core vita tools test_*.py benchmarks/nexus_pomdp_benchmark_v2.py`: saída 0. `compileall -q` dos mesmos caminhos: saída 0. `git diff --check`: saída 0.
- Suíte `python -m unittest discover -p 'test_*.py'` na base `f9219e6`: `Ran 2246 tests in 129.200s`, `OK (expected failures=5)`, saída 0.
- Suíte no branch depois da guarda, `coverage run --branch -m unittest discover -p 'test_*.py'`: `Ran 2256 tests in 329.540s`, `OK (expected failures=5)`, saída 0. `coverage run --append --branch core/constitutional_brain.py`: saída 0. JSON integrado: `result=passed`, `skipped=["0"]`, listas `missing`/`unexpected`/`conflicting`/`duplicates` vazias.
- Pisos da mesma execução, todos saída 0: total 88%; fila 97%; VRAM 95%; temporal 92%; Vita 81%; núcleo 76%; `core/cognitivo/*` 98%. `core/cognitivo/narrative_coherence.py` 99% (156 statements, 0 miss).
- `python tools/test_summary.py --output /tmp/test-summary.json`: `executed 2256`, `passed 2256`, `failed 0`, `skipped 0`, `result=passed`, saída 0.
- `reality_audit.py`: saída 0. Os relatórios versionados ficaram sem diff. `narrative_coherence.py` permanece com 374 linhas, 3 classes e 11 funções.
- Bandit na `main` `f9219e6`, `bandit -q -r core vita tools -f json -o /tmp/base.json` com caminhos relativos: 140 LOW, 0 MEDIUM, 0 HIGH, 0 erros. No branch, `bandit -q -r core vita tools -b /tmp/base.json -f json`: 0 achados novos, saída 0. Varredura completa no branch: 140 LOW, 0 MEDIUM, 0 HIGH. Comparação independente de `(arquivo, linha, test_id, severidade, texto)`: `only_branch=[]`, `only_base=[]`. `security_triage.py ... SECURITY_TRIAGE.md --check`: saída 0. `embedded_assert_audit.py /tmp/bandit-branch.json core/constitutional_brain.py`: `ok` true, saída 0.
- `targeted_mutation.py`: `declared 102, applicable 102, killed 102, survived 0, not_applied 0`, score 100, saída 0. Nenhum mutante cita a guarda nova de tempos. Nenhum mutante novo foi acrescentado.
- `bash tools/agente/predeleg.sh HEAD origin/main` depois da guarda, com HEAD em `0b3574b`, saiu 0 (`OK: sem conflito`). `validar_registro.py --expirados aviso` saiu 0, só os dois avisos de versão 3.4.1. `PY=/tmp/nexus-ci/bin/python bash tools/agente/claims_contrato.sh .` com o claim saiu 0: `OK: 1 claim(s) ativo(s), nenhum contrato de lista vazia`.
- `bash tools/agente/replay/run_replay.sh` não rodou: esta rodada não alterou scripts de guarda nem skills.

## Limitações

- A guarda vale só para `start_time` e `end_time` em `construct_life_chapter`. `title` e `memory_ids` continuam sem essa validação; `memory_ids=None` segue `TypeError`.
- Subclasse de `int` ordenada continua aceita. `numpy.float64` finito com `start <= end` também é aceito, porque é subclasse de `float`. `numpy.int64` é recusado.
- Timestamps negativos continuam válidos quando `start_time <= end_time`. Não há teto de magnitude.
- Período pontual (`start_time == end_time`) continua válido.
- Capítulos já gravados com tempos inválidos não são revalidados na leitura nem em `construct_identity_narrative`.

## Não verificado

Python 3.12 e 3.13 locais, actionlint, zizmor e o CI hospedado deste head. A demo `python core/constitutional_brain.py` não foi executada isoladamente além do append de coverage; o banner dela não seria evidência de capacidade. Mutação dirigida da guarda nova. `tools/cognitivo_mutation.py` não foi reexecutado neste ambiente. A atestação `state_consistency_audit.py` não foi reproduzida no formato do job. A PR #301 e as PRs #38–#50 e #60 não foram comentadas, rebaseadas nem tiveram branches apagadas. Nenhum verificador desta sessão falhou depois da guarda; `docs/agentes/LICOES_APRENDIDAS.md` não recebeu entrada nova. `bash tools/agente/artefatos_drift.sh .`, `claims_contrato.sh` e `claim_saida.sh . grok-bot` no head entregue ficam medidos no relatório da entrega, depois deste commit.

`docs/agentes/CLAIMS.yaml` ganhou um claim de `grok-bot` no primeiro commit (`expira_em: 2027-01-03T18:00:00+00:00`; arquivos `core/cognitivo/narrative_coherence.py`, `test_narrative_chapter_times_contract.py`, este handoff e `docs/agentes/CLAIMS.yaml`). Este commit devolve `claims: []` (§9C.3). Esta rodada não marca o PR como pronto e não mescla.
