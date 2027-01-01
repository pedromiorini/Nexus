# Evolução controlada — 2027-01-01 — dependências NumPy / Python 3.11

Pré-registro desta rodada. Os critérios C e N abaixo foram escritos **antes** do commit RED e **antes** de qualquer alteração em `requirements.txt`, `requirements-dev.txt` ou `.github/dependabot.yml`. Se um critério pré-registrado falhar, a rodada para e o critério não é ajustado. `CONTINUATION.md` não será editado: o pedido desta rodada proíbe essa edição. O bloco `NEXUS-CURRENT-STATE` dos quatro documentos de estado não será reescrito. `NEXUS_EVIDENCE.md`, `NEXUS_KNOWLEDGE.md`, `SECURITY_TRIAGE.md`, `core/constitutional_brain.py`, `tools/targeted_mutation.py`, `tools/cognitivo_mutation.py`, `requirements-ci.lock`, workflows, timeouts, pisos de cobertura, validadores, contratos existentes, aceites, pins N9 e `test_*.py` existentes não serão editados. Esta seção não é evidência de capacidade.

- **Data:** 2027-01-01
- **Branch:** `cursor/deps-numpy-py311-daba`
- **Base:** `a5d56e242c1d79b8c000f17fc3a402d657ce85d9` (`origin/main`; `git rev-parse` depois de `git fetch origin main`)
- **Agent-Id:** `grok-bot`
- **Instruções:** SHA-256 `8f03762d2a2d128eea955597f1b55210e387c08385bdc5544514ea2f39701b5d` no ponto de entrada, no anexo da tarefa e no artefato `docs/agentes/versoes/3.4.2/8f03762d2a2d128eea955597f1b55210e387c08385bdc5544514ea2f39701b5d.md`. Os três hashes coincidiram. Versão aceita `3.4.2`, já no registro de `grok-bot`. A Constituição prevalece.

## Coordenação

`gh pr list --state open` devolveu só a PR #307 (Dependabot, head `e5c483326ea32232ec0bca26b3698eac358f7dfa`, arquivos `requirements.txt` e `requirements-dev.txt`). Claims na `main` e no head da #307: `claims: []`. Esta PR é alternativa à #307: sobrepõe esses dois arquivos de propósito, sem tocar a #307, a branch dela, nem comentá-la ou fechá-la. PRs #38–#50 e #60 não serão tocadas.

`core/constitutional_brain.py` não será editado. Nenhum `test_*.py` existente será editado. O contrato novo será `test_deps_numpy_python_contract.py`. `bash tools/agente/pins_teste.sh . requirements.txt requirements-dev.txt .github/dependabot.yml docs/agentes/CLAIMS.yaml` saiu 0 (`OK: sem pins`).

Tensão com a regra 7 e a §11.3: o handoff iria para `CONTINUATION.md`. O pedido desta rodada proíbe editar esse arquivo. O registro fica neste arquivo. Tensão com a §8.5: `tools/targeted_mutation.py` não receberá mutante novo; o pedido proíbe editá-lo. Tensão com o escopo declarado de `grok-bot` (`docs/agentes/**`, `tools/agente/**`, `.github/**`): o pedido autoriza `requirements.txt`, `requirements-dev.txt` e o contrato novo. Relatórios de realidade serão regenerados só se `artefatos_drift.sh` sair 7.

Tensão com a §11.2 item 6 (“workflows, dependências/lock e permissões: PR dedicado, nunca misturado”): este PR mistura pins de dependência, `.github/dependabot.yml` e um contrato novo, porque o pedido pede exatamente essa combinação e pede para não alterar o lock nem os workflows.

## Fenômeno

Fatos observados na base `a5d56e2`, CPython 3.11.18 em `/tmp/nexus-ci`, `uv` 0.14.0:

- `requirements.txt` declara `numpy>=1.26,<3`.
- `requirements-dev.txt` declara `numpy==2.5.5`, `coverage==7.18.0`, `hypothesis==6.177.3`.
- `requirements-ci.lock` pina `numpy==2.4.6`. O gate de CI instala esse lock, não `requirements-dev.txt`.
- README e o job `contract-gate` usam Python 3.11.
- PyPI: `numpy` 2.4.6 `Requires-Python >=3.11`; `numpy` 2.5.5 e 2.6.0 `Requires-Python >=3.12`; `coverage` 7.18.1 e `hypothesis` 6.179.0 `Requires-Python >=3.11`.
- `uv pip compile --python-version 3.11 requirements.txt` resolve `numpy==2.4.6`.
- `uv pip compile --python-version 3.11 requirements-dev.txt` não tem solução: `numpy==2.5.5` exige Python `>=3.12`.
- A #307 troca `requirements.txt` para `numpy>=2.6.0,<3` e `requirements-dev.txt` para `numpy==2.6.0`. Os dois `uv pip compile --python-version 3.11` da #307 não têm solução.

O CI hospedado da #307 não é evidência desta rodada: o workflow instala `requirements-ci.lock`.

### Hipóteses

- **H1.** `requirements.txt` da `main` já impede o lock `numpy==2.4.6` no Python 3.11. Falsifica se o limite inferior for `<= 2.4.6` e o lock satisfizer o especificador.
- **H2.** `requirements-dev.txt` da `main` já é instalável no Python 3.11 com o NumPy do lock. Falsifica se a linha ativa `numpy==2.5.5` não for satisfeita por `2.4.6`, ou se `uv pip compile --python-version 3.11` não tiver solução.
- **H3.** O diff da #307 preserva resolução no Python 3.11. Falsifica se o limite inferior `2.6.0` exceder o lock `2.4.6`, se `numpy==2.6.0` não for satisfeito pelo lock, ou se `uv pip compile --python-version 3.11` não tiver solução.
- **H4.** Marcadores `numpy==2.4.6; python_version < "3.12"` e `numpy==2.6.0; python_version >= "3.12"` tornam `requirements-dev.txt` resolvível no 3.11 com `numpy==2.4.6`, alinhado ao lock. Falsifica se o compile 3.11 falhar ou resolver outro NumPy.
- **H5.** O pin simples `numpy==2.4.6` também resolveria no 3.11. Não falsifica H4; é alternativa mais estreita, descartada nesta rodada porque o pedido admite 2.6.0 onde `Requires-Python` permite e o CI 3.12/3.13 já existe.

A correção pretendida: manter `numpy>=1.26,<3` em `requirements.txt`; em `requirements-dev.txt` aplicar `coverage==7.18.1` e `hypothesis==6.179.0` e os marcadores de H4; acrescentar `versioning-strategy: increase-if-necessary` ao bloco pip de `.github/dependabot.yml`. Sem marcador, `increase-if-necessary` ainda poderia reabrir pin `numpy==2.6.0` incompatível com 3.11; o contrato novo existe para falhar nesse caso. `requirements-ci.lock` permanece `numpy==2.4.6`.

## Critérios pré-registrados

Comando do contrato, arquivos ainda os da base no RED e já corrigidos no GREEN:

```sh
PYTHONPATH=. NEXUS_AUDIT_DB=/tmp/nexus_audit_red.sqlite3 LC_ALL=C \
  /tmp/nexus-ci/bin/python -m unittest -v test_deps_numpy_python_contract.py
```

O teste não usa rede. Só stdlib; se `packaging` estiver importável, pode usá-lo, mas o ambiente do lock 3.11 não o instala. Sem `packaging`, o avaliador stdlib cobre especificadores PEP 508 usados aqui e marcadores `python_version`. Tipo inválido (bool, `None`, bytes, número) falha fechado.

Compatível com o lock, neste contrato: a versão pinada em `requirements-ci.lock` satisfaz o especificador NumPy da linha.

### C — positivos (devem sobreviver no RED e no GREEN)

- **C1.** `requirements-ci.lock` contém exatamente um pin `numpy==` e a versão é um dotted numeric parseável. Na base observada: `2.4.6`.
- **C2.** Toda linha NumPy de `requirements.txt` tem limite inferior `<=` à versão do lock. Na base: `>=1.26,<3`.
- **C3.** A versão do lock satisfaz todo especificador NumPy de `requirements.txt`. Na base: `2.4.6` satisfaz `>=1.26,<3`.
- **C4.** Linha sem marcador é ativa no Python 3.11; linha `python_version >= "3.12"` não é ativa no 3.11; linha `python_version < "3.12"` é ativa no 3.11.
- **C5.** O parser recusa bool, `None`, bytes e número onde se espera texto de requisito ou de versão.
- **C6.** Controle N da #307: aplicar em memória o diff da #307 (`numpy>=2.6.0,<3` e `numpy==2.6.0`) faz o verificador combinado falhar. Já deve valer no RED.

### N — negativos (falham no RED; passam no GREEN, salvo o controle C6)

- **N1.** Toda linha NumPy de `requirements-dev.txt` ativa para Python 3.11 é compatível com o lock. Na base, `numpy==2.5.5` não é satisfeita por `2.4.6`.
- **N2.** Há pelo menos uma linha NumPy ativa no 3.11 em `requirements-dev.txt` depois de expandir só as linhas desse arquivo (o `-r requirements.txt` não substitui essa obrigação).
- **N3.** Nenhuma linha NumPy ativa no 3.11 em `requirements-dev.txt` pina uma versão cujo limite inferior exceda o lock.

No RED, C1–C6 devem passar e N1 e N3 devem falhar. N2 deve passar na base (`numpy==2.5.5` está ativa). Qualquer C que falhe no RED ou no GREEN, C6 que deixe de falhar o verificador no conteúdo da #307, ou N1/N3 que continuem falhando no GREEN, interrompe a rodada. Os critérios não serão reescritos depois da medição.

Verificação fora do teste, depois do GREEN:

```sh
uv pip compile --python-version 3.11 requirements.txt
uv pip compile --python-version 3.11 requirements-dev.txt
```

A primeira deve resolver `numpy==2.4.6`. A segunda deve resolver e pinar `numpy==2.4.6`.

## Resultados

Os critérios C/N acima não foram alterados depois da medição.

Python 3.11.18 em `/tmp/nexus-ci`. Ruff 0.17.6, Bandit 1.9.4, Coverage 7.17.5, Hypothesis 6.170.17, NumPy 2.4.6 (lock). `PYTHONPATH=.`. `NEXUS_AUDIT_DB` fora do repo. `LC_ALL=C`.

RED, arquivos ainda os de `a5d56e2` (commit `eb92506`, sem a correção):

```sh
PYTHONPATH=. NEXUS_AUDIT_DB=/tmp/nexus_audit_red.sqlite3 LC_ALL=C \
  /tmp/nexus-ci/bin/python -m unittest -v test_deps_numpy_python_contract.py
```

Saída 1. `Ran 9 tests in 0.001s`. `FAILED (failures=2)`. C1–C6 e N2 passaram. N1 e N3 falharam (`False is not true`) porque `numpy==2.5.5` não é satisfeita pelo lock `2.4.6` e o limite inferior `2.5.5` excede `2.4.6`.

GREEN, o mesmo comando depois da correção (commit `63f7681`): `Ran 9 tests in 0.001s`, saída 0, `OK`. Os critérios C/N não foram ajustados.

### Critérios

| id | RED | GREEN |
|---|---|---|
| C1 | passou | passou |
| C2 | passou | passou |
| C3 | passou | passou |
| C4 | passou | passou |
| C5 | passou | passou |
| C6 | passou (diff da #307 falha o verificador) | passou |
| N1 | falhou | passou |
| N2 | passou | passou |
| N3 | falhou | passou |

H1 foi falsificada no RED: o piso `1.26` de `requirements.txt` não excede o lock. H2 foi falsificada: `requirements-dev.txt` da `main` não resolve no 3.11. H3 foi falsificada: o compile 3.11 da #307 não tem solução. H4 sobreviveu no GREEN: `uv pip compile --python-version 3.11 requirements-dev.txt` resolveu `numpy==2.4.6`. H5 não foi adotada.

`uv pip compile --python-version 3.11 requirements.txt` resolveu `numpy==2.4.6`. O mesmo comando em `requirements-dev.txt` resolveu `numpy==2.4.6`, `coverage==7.18.1` e `hypothesis==6.179.0`. Fora do critério pré-registrado, o compile 3.12 de `requirements-dev.txt` resolveu `numpy==2.6.0`.

## Gates neste ambiente

- Ruff `check core vita tools test_*.py benchmarks/nexus_pomdp_benchmark_v2.py`: saída 0. `compileall -q` dos mesmos caminhos: saída 0.
- Suíte `python -m unittest discover -p 'test_*.py'` na base `a5d56e2`: `Ran 2300 tests in 152.945s`, `OK (expected failures=5)`, saída 0.
- Suíte no branch depois da correção, `coverage run --branch -m unittest discover -p 'test_*.py'`: `Ran 2309 tests in 399.722s`, `OK (expected failures=5)`, saída 0. `coverage run --append --branch core/constitutional_brain.py`: saída 0. JSON integrado: `result=passed`, `skipped=["0"]`.
- Pisos da mesma execução, todos saída 0: total 87%; fila 97%; VRAM 95%; temporal 92%; Vita 81%; núcleo 75%; `core/cognitivo/*` 98%.
- `python tools/test_summary.py --output /tmp/test-summary.json`: `executed 2309`, `passed 2309`, `failed 0`, `skipped 0`, `result=passed`, saída 0.
- `reality_audit.py`: saída 0. Relatórios inalterados (`git diff --exit-code` limpo).
- Bandit na `main` `a5d56e2` (arquivo extraído) e no branch: 140 LOW, 0 MEDIUM, 0 HIGH, 0 erros. Comparação de `(arquivo, test_id, severidade, texto, linha)`: `only_branch=[]`, `only_base=[]`. `security_triage.py ... SECURITY_TRIAGE.md --check`: saída 0.
- `targeted_mutation.py`: `declared 102, applicable 102, killed 102, survived 0, not_applied 0`, score 100, saída 0. Nenhum mutante novo foi acrescentado.
- `bash tools/agente/predeleg.sh HEAD origin/main` saiu 0 (`OK: sem conflito`). `validar_registro.py --expirados aviso` saiu 0, só os dois avisos de versão 3.4.1. `PY=/tmp/nexus-ci/bin/python bash tools/agente/claims_contrato.sh .` com o claim saiu 0. `PY=/tmp/nexus-ci/bin/python bash tools/agente/artefatos_drift.sh .` saiu 0.
- `bash tools/agente/replay/run_replay.sh` não rodou: esta rodada não alterou scripts de guarda nem skills.
- `tools/cognitivo_mutation.py` não foi reexecutado localmente: nenhum arquivo de `core/` mudou.

## Limitações

- O CI continua instalando `requirements-ci.lock` (`numpy==2.4.6`, coverage 7.17.5, hypothesis 6.170.17). Os pins novos de `requirements-dev.txt` não entram no gate.
- `increase-if-necessary` impede o Dependabot de subir o piso `numpy>=1.26,<3` só porque 2.6.0 existe; um pin `numpy==...` ainda pode ser proposto. O contrato falha se a linha ativa no 3.11 deixar de ser satisfeita pelo lock.
- O avaliador stdlib cobre os marcadores `python_version` usados aqui; marcador composto (`and`/`or`) falha fechado.
- `requirements.txt` não ganhou marcador: o intervalo `>=1.26,<3` já resolve 2.4.6 no 3.11.

## Não verificado

CI hospedado deste head, actionlint, zizmor, Python 3.12/3.13 locais da suíte, e mutação cognitiva. A demo `python core/constitutional_brain.py` rodou só como append de coverage; o banner dela não é evidência de capacidade. PRs #38–#50, #60 e #307 não foram comentadas, rebaseadas nem tiveram branches apagadas. Nenhum verificador desta sessão falhou depois do GREEN; `docs/agentes/LICOES_APRENDIDAS.md` não recebeu entrada nova.

`docs/agentes/CLAIMS.yaml` ganhou um claim de `grok-bot` no primeiro commit (`expira_em: 2027-01-04T06:00:00+00:00`; arquivos `requirements.txt`, `requirements-dev.txt`, `.github/dependabot.yml`, `test_deps_numpy_python_contract.py`, este handoff e `docs/agentes/CLAIMS.yaml`). Este commit devolve `claims: []` (§9C.3). Esta rodada não marca o PR como pronto e não mescla.
