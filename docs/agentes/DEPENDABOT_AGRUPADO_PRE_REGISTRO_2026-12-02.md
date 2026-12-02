# Pré-registro — agrupamento local dos PRs Dependabot #229–#232

Status: pré-registro. Este arquivo não altera pin, lock, workflow nem `dependabot.yml`. Não é RED e não é GREEN.

Base: `344791a6c2995706d28ed85c97d49b2d250c03e1` (`main`).
Branch local: `cursor/dependabot-agrupado-e262`.
Data da medição: 2026-12-02.
Sem push, sem PR, sem comentário, sem branch remota.

Vocabulário: Fato é o que foi lido ou executado. Inferência é conclusão a partir disso. Hipótese é o que os gates ainda não rodaram.

## C — o que muda

- **C1.** `requirements-dev.txt`: `hypothesis==6.170.17`, `coverage==7.17.5`, `zizmor==1.33.1`, `ruff==0.17.6`. São os pins dos PRs #229, #230, #231 e #232.
- **C2.** `requirements-ci.in`: `ruff==0.17.6`. O #232 muda esta linha e o `requirements-dev.txt`. O lock não está no diff do #232.
- **C3.** `requirements-ci.lock` regenerado para ficar coerente com o `.in` (`ruff==0.17.6`) e com as versões de hypothesis e coverage que o `.in` não pina e o lock fixa: `hypothesis==6.170.17`, `coverage==7.17.5`. Os outros 11 pins do lock permanecem. O cabeçalho continua o comando documentado no `.in`. `zizmor` não entra no lock: não está no `.in`.
- **C4.** Commit separado em `.github/dependabot.yml`: um grupo de `minor` e `patch` por ecossistema (`pip` e `github-actions`), `patterns: ["*"]`. O `interval: weekly` e o `open-pull-requests-limit: 10` não mudam.

## N — o que não muda

- **N1.** Não editar `test_*.py` existentes, `tools/targeted_mutation.py`, `tools/cognitivo_mutation.py`, workflows, pisos de cobertura, `CONTINUATION.md`, `docs/agentes/REGISTRO_AGENTES.yaml`.
- **N2.** Não criar claim. Não editar `docs/agentes/CLAIMS.yaml`.
- **N3.** Não promover numpy, bandit, networkx, defusedxml, nem as versões que um compile sem lock prévio resolveria hoje: coverage 7.18.0, hypothesis 6.170.27, markdown-it-py 4.3.0, pyyaml 6.0.4, stevedore 5.10.0.
- **N4.** O workflow continua baixando actionlint 1.7.12 e o binário zizmor 1.31.1. O pin `zizmor==1.33.1` fica só em `requirements-dev.txt`.
- **N5.** Sem push, sem PR, sem comentário em PR, sem merge.

## Hashes do lock medidos antes de editar o repositório

- Lock da base, SHA-256 `3236171a93e7cb92368721807bb3a1b768959d6b7b7abb84660bac44d86391b5`. Pins: ruff 0.17.1, hypothesis 6.170.5, coverage 7.16.2. O `.in` da base pina `ruff==0.17.5`. O lock já não acompanha o `.in` antes deste agrupamento.
- Lock esperado depois do C3, medido em `/tmp/lockprobe2` com `uv 0.13.12` e `--python-version 3.11`, SHA-256 `1c3c2ba0ea075a2425bd17119b743eb28d1dabf0962f179608ea107f1a73c269`. Repetir o comando documentado em cima desse arquivo saiu idêntico (`cmp`).

Comando que move só os três pacotes, preservando o lock existente como pin:

```sh
uv pip compile --generate-hashes --python-version 3.11 \
  --upgrade-package 'ruff==0.17.6' \
  --upgrade-package 'hypothesis==6.170.17' \
  --upgrade-package 'coverage==7.17.5' \
  --output-file requirements-ci.lock requirements-ci.in
```

O comando documentado, sem `--upgrade-package` e sem lock de saída prévio, não fica nesse conjunto: sobe coverage para 7.18.0 e hypothesis para 6.170.27 e também markdown-it-py, pyyaml e stevedore. Isso viola o N3. O comando documentado, com o lock do C3 já escrito, não altera o arquivo.

## Contrato que provaria a coerência lock/.in

Não há `test_*.py` que leia `requirements-ci.in` e compare o pin com `requirements-ci.lock`. `test_python_compatibility_gate_contract.py` só exige que o job matricial instale `requirements-ci.lock` com `--require-hashes`. Nenhum teste cita `6.170.15`, `7.17.3`, `1.32.0`, `0.17.5` nem os alvos `6.170.17`, `7.17.5`, `1.33.1`, `0.17.6`. A prova desta rodada é a resolução do `uv`, não um contrato novo. Não crio `test_*.py`.

## Claims na base

`docs/agentes/CLAIMS.yaml` nesta base não está `claims: []`. Há um claim de `grok-bot` (`expira_em: 2026-12-04T18:00:00+00:00`), SHA-256 `104bbdcd84bd68e3a643bb7f19ee1bb061275536a643dffecbe75106df44654e`, commit `eb1441b` (#233). Apagar esse claim não é o C1–C4. Esta branch não acrescenta claim.

## Gates esperados

Hipótese, ainda não executada: venv novo em Python 3.11 a partir do lock do C3; suíte completa, replay, ruff, `targeted_mutation`, `cognitivo_mutation` em todas as fatias, cobertura nos pisos do workflow, bandit e `security_triage.py --check`, `artefatos_drift.sh`, `claims_contrato.sh`. O conjunto de regras do ruff no `pyproject.toml` é `F`, `E9`, `B904`, `B006`, `B007`, `RUF013`. Se 0.17.6 muda o lint, o gate de ruff registra a diferença. CI hospedado e locales diferentes de `C` ficam não verificados.

## Risco do grupo (C4)

Fato da documentação do GitHub (`groups`): updates que casam a regra vão no mesmo pull request. Um update que quebra o CI, o lock ou um teste segura o grupo inteiro até sair do grupo ou ser corrigido. Updates `major` continuam individuais. `applies-to` omitido vale só para version updates; security updates não entram nesse grupo. `actionlint` e `zizmor` lintam workflows, não `dependabot.yml`. A checagem de sintaxe do YAML fica no commit do C4.
