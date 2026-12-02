# Pré-registro — dígito árabe em `timeout_margin.sh`

Status: pré-registro. Este arquivo não altera `tools/agente/timeout_margin.sh`, não altera teste e não é o conserto. Não é RED novo e não é GREEN.

Base do script: `cc82d6898f286bc0876bff8c2c3db2bcddfa3d86` (`main`). O commit anterior desta branch, `a4db065e9af13d6c4fd75071cbc296b89402ad4c`, tem esse commit como pai e só muda `tools/agente/README.md`. O SHA-256 de `timeout_margin.sh` continua o da base.

Data da medição: 2026-12-02.
Ambiente: bash 5.2.21, git 2.43.0, Python 3.12.3 do sistema e Python 3.11.18 instalado com `uv` em `/tmp/nexus-py311` (bandit 1.9.4, PyYAML 6.0.4). O locale da sessão era `en_US.UTF-8`. `locale -a` listou `C`, `C.utf8`, `en_US.utf8` e `POSIX`. Não havia locale `fi`.

Vocabulário: Fato é o que foi lido ou executado. Inferência é conclusão a partir disso. Hipótese é o que o GREEN ainda não rodou. Não verificado está na seção 13.

## 0. O que este commit é

Um arquivo novo. Não edita `timeout_margin.sh`. Não há push, PR nem claim nesta corrida. `docs/agentes/CLAIMS.yaml` não é editado. `CONTINUATION.md` não é editado. Nenhum `test_*.py` é editado. Os PRs #229–#232 não são tocados.

## 1. Precedência e a tensão do Axis

A Constituição (`NEXUS_CONSTITUTION.md`, SHA-256 `ade4e8964d67b6e451b7cb5c32d76adeeb8f4781d1de21236886d198b8512f59`) prevalece. As instruções v3.4.2 lidas são o artefato `8f03762d2a2d128eea955597f1b55210e387c08385bdc5544514ea2f39701b5d`, igual no anexo desta corrida, em `docs/agentes/INSTRUCOES_AGENTE_NEXUS_v3.md` e em `docs/agentes/versoes/3.4.2/8f03762d2a2d128eea955597f1b55210e387c08385bdc5544514ea2f39701b5d.md`.

A regra 7 da Constituição pede registro com data, commit, comando e interpretação. A §11.3 pede uma seção em `CONTINUATION.md`. Este pré-registro deixa `CONTINUATION.md` intocado. O registro desta fatia é este arquivo.

A §9C.1 e a §9C.2 pedem registro e claim antes de PR. Não há PR nesta corrida. Este commit não edita `REGISTRO_AGENTES.yaml` nem `CLAIMS.yaml`.

Tensão do glob, a mesma da seção 1 de `docs/agentes/PREDELEG_BASE_VIVA_UNIFICACAO_PRE_REGISTRO_2026-12-02.md`. O texto de lá diz: o glob `docs/agentes/**` está no escopo do `grok-bot` e no escopo do `axis`; o pré-registro é um path novo dentro desse glob; a leitura usada foi que "não mudar arquivos de Axis" fixa os blobs já listados e não proíbe o path novo, porque o entregável é o documento e os pré-registros de guarda já vivem em `docs/agentes/`; se a leitura estrita do glob for a desejada, o path novo é a tensão a decidir. A seção 11 daquele arquivo ainda diz que essa decisão estava declarada e não confirmada por um aceite novo do Axis. A instrução desta corrida afirma que o Pedro já aceitou essa mesma tensão e manda citá-la. Este arquivo é outro path novo no mesmo glob. Os blobs do escopo do Axis listados na seção 7 permanecem os desta base. Não achei nesta corrida um artefato separado, além dessa instrução e da seção 1 citada, em que esse aceite esteja gravado.

## 2. PRs abertos

Fato. Em 2026-12-02 a API de pull requests devolveu quatro PRs abertos e nenhum outro. Não foi feito `git fetch` de `refs/pull/*/head`. A lista de arquivos é a da API.

| PR | Head | Arquivos |
|---|---|---|
| #229 | `dependabot/pip/hypothesis-6.170.17` | `requirements-dev.txt` (`hypothesis==6.170.15` para `6.170.17`) |
| #230 | `dependabot/pip/coverage-7.17.5` | `requirements-dev.txt` (`coverage==7.17.3` para `7.17.5`) |
| #231 | `dependabot/pip/zizmor-1.33.1` | `requirements-dev.txt` (`zizmor==1.32.0` para `1.33.1`) |
| #232 | `dependabot/pip/ruff-0.17.6` | `requirements-ci.in` e `requirements-dev.txt` (`ruff==0.17.5` para `0.17.6`) |

Nenhum deles é `tools/agente/timeout_margin.sh`, `test_timeout_margin_contract.py` nem este path. Este commit não os edita. Não li o `CLAIMS.yaml` de cada head. Pelo conjunto de arquivos, nenhum deles toca `docs/agentes/CLAIMS.yaml`.

## 3. Fatos lidos no script e em quem o chama

`tools/agente/timeout_margin.sh`: 919 bytes (`wc -c`), SHA-256 `19c736022c4b7cc402ef4c81cefd0fe680ab9f85d9d2df5ec17cdb75ea41bf12`, modo git `100755`.

- Linha 4: `set -uo pipefail`. Não há `-e`.
- Linha 6: `[[ $t =~ ^[1-9][0-9]{0,4}$ ]]` ou stderr `entrada invalida: timeout '$t'` e `exit 3`.
- Linha 11: `[[ $l =~ ^[1-9][0-9]{0,8}$ ]]` ou stderr `entrada invalida: linha '$l'` e `exit 3`.
- Linha 12: `n=$((n+1)); (( l > max )) && max=$l`.
- Linha 15: `lim=$(( t*60*85/100 ))`.
- Linha 16: acima do limite, stdout `BLOQUEIO: max ${max}s > 85% de ${t}min (${lim}s)` e `exit 6`; senão stdout `OK: max ${max}s <= ${lim}s` e `exit 0`.

As duas únicas classes numéricas do script são `[1-9]` e `[0-9]`, nas linhas 6 e 11. Não há `[[:digit:]]`. `grep` de `[0-9]`, `[1-9]` e `[[:digit:]]` em `tools/agente/*.sh` e `tools/agente/replay/*.sh` só achou essas duas linhas.

Quem chama o script:

- `tools/agente/replay/run_replay.sh` linha 30, caso `tmo`: passa o timeout e o arquivo e descarta stdout e stderr. O runner não tem classe numérica.
- `tools/agente/timeout_margin_backtest.py`, função `guard`: grava durações com `f"{d}\n"` e chama o script. Esse arquivo não contém `[0-9]`.
- `test_timeout_margin_contract.py` chama o script. SHA-256 `dff35e6b44aedf32410280ebae2504163135e6719378c121d34d7aec0fc92db1`. O método `test_unparseable_lines` (linhas 103–108) põe na lista `bad` o caractere `٣` (U+0663) e espera rc 3, stderr com `entrada invalida` e stdout vazio. O teste não define `LC_ALL`; herda o ambiente.
- `test_episodic_b2b_open_current_contract.py`, método `test_n9_existing_tests_are_not_edited`, fixa esse SHA na entrada `"test_timeout_margin_contract.py"`.

Os fixtures `tmo_*.txt` são só dígitos ASCII, `abc` ou arquivo vazio. `tmo_origem.txt` começa em `310`. Nenhum fixture tem `٣`.

`tools/targeted_mutation.py` e `tools/cognitivo_mutation.py` não nomeiam `timeout_margin.sh`. Há `[0-9]` em `validar_registro.py` e em `cognitivo_mutation.py` para outros formatos. Esses arquivos não chamam esta guarda.

O workflow `.github/workflows/nexus-contract-gate.yml` não define `LC_ALL` nem `LANG`. SHA-256 `68a7bbc6c873090984cf69b55fd860253e0e3f224fd036b12f0f3f7191c347bf`.

Timeouts lidos: linha 19 → 20; 287 → 10; 320 → 20; 361 → 5; 390 → 5.

Pisos lidos: linha 98 `--fail-under=0`; 99 `core/deferred_task_queue.py` 90; 100 `core/vram_defense_guard.py` 90; 101 `core/temporal_facts.py` 90; 102 `vita/nexus_constitutional_bridge_v3.py` 70; 103 `core/constitutional_brain.py` 62; 104 `core/cognitivo/*` 90.

`docs/agentes/CLAIMS.yaml` nesta base não está `claims: []`. Há um claim de `grok-bot`, tarefa sobre `generate_prediction` e `precision_weighting`, arquivos `core/cognitivo/predictive_coding.py`, `test_predictive_level_weight_contract.py`, `tools/cognitivo_mutation.py`, `CONTINUATION.md`, `AUDIT_REALITY_REPORT.md` e `audit_reality.json`, `expira_em: "2026-12-04T18:00:00+00:00"`. SHA-256 `104bbdcd84bd68e3a643bb7f19ee1bb061275536a643dffecbe75106df44654e`. Esse conjunto não inclui `timeout_margin.sh` nem este path.

## 4. Fatos medidos, script ainda sem edição

Arquivo temporário com `printf`. O caminho do bash na mensagem é o do comando.

Duração `500\n٣\n`, timeout `12`, `LC_ALL=en_US.UTF-8`:

```
tools/agente/timeout_margin.sh: line 12: ((: ٣: syntax error: operand expected (error token is "٣")
OK: max 500s <= 612s
```

rc 0. O mesmo conteúdo com `LC_ALL=C.UTF-8` e com `LC_ALL=C`: stderr `entrada invalida: linha '٣'`, rc 3.

Só a linha `٣`, `LC_ALL=en_US.UTF-8`: o mesmo erro da linha 12, stdout `OK: max 0s <= 612s`, rc 0.

Linha `٣٣` (dois U+0663), `LC_ALL=en_US.UTF-8`: erro `operand expected (error token is "٣٣")`, stdout `OK: max 0s <= 612s`, rc 0.

Linha `٠` (U+0660) e linha `٩` (U+0669), `LC_ALL=en_US.UTF-8`: stderr `entrada invalida: linha '...'`, rc 3. Esses dois já são recusados pelo padrão atual.

Timeout igual a `٣` e arquivo `500\n`, `LC_ALL=en_US.UTF-8`:

```
tools/agente/timeout_margin.sh: line 15: ٣: syntax error: operand expected (error token is "٣")
tools/agente/timeout_margin.sh: line 16: lim: unbound variable
```

rc 1. Não é 0, nem 3, nem 6.

Caminhos ASCII com `LC_ALL=en_US.UTF-8`, timeout `12`: `500\n` sai 0 e `OK: max 500s <= 612s`; `700\n` sai 6 e `BLOQUEIO: max 700s > 85% de 12min (612s)`; `abc\n` sai 3 e `entrada invalida: linha 'abc'`.

`LC_ALL=en_US.UTF-8 python3 -m unittest test_timeout_margin_contract.GuardInvalidInputTests.test_unparseable_lines` em Python 3.12.3: `Ran 1 test`, `FAILED (failures=1)`, rc 1. A falha é só `line='٣'`: rc obtido 0, stdout `OK: max 500s <= 612s\n`, stderr com `syntax error: operand expected`. O mesmo comando em Python 3.11.18: o mesmo FAIL, rc 1.

`LC_ALL=C.UTF-8` e `LC_ALL=C`, Python 3.11.18, `python -m unittest test_timeout_margin_contract.py`: `Ran 22 tests`, `OK`, rc 0. Em Python 3.12.3, o arquivo inteiro sob `C.UTF-8` também foi `Ran 22 tests`, `OK`, rc 0; sob `en_US.UTF-8` foi `Ran 22 tests`, `FAILED (failures=1)`, rc 1, de novo só `٣`.

`bash tools/agente/replay/run_replay.sh`: 33 linhas `PASSOU`, `Executados: 33`, rc 0, incluindo os seis `tmo` (`T-origem` 6, `T-anterior` 0, e os quatro incompatíveis em 3).

Sonda de regex, sem editar o script, `LC_ALL=en_US.UTF-8`. `٣` casa `^[0-9]$` e `^[1-9]$`. Não casa `^[0123456789]$` nem `^[123456789]$`. Casa `^[1-9][0-9]{0,8}$` e também `^[1-9][0123456789]{0,8}$`. Não casa `^[123456789][0123456789]{0,8}$`. Sob `C.UTF-8`, `٣` não casa nenhum desses. ASCII `3` e `12` casam `^[1-9][0-9]{0,8}$`, `^[1-9][0123456789]{0,8}$` e `^[123456789][0123456789]{0,8}$` nos dois locales. `٣٣` casa o padrão atual e não casa `^[1-9][0123456789]{0,8}$`. `٠` casa `^[0-9]$` e não casa `^[1-9]$`. `٩` (U+0669) e `۹` (U+06F9) não casam `^[0-9]$` nem `^[1-9]$`.

Uma varredura de caracteres da categoria Unicode Nd, mais alguns intervalos de expoente, sob `en_US.UTF-8`, achou 595 code points que casam `^[0-9]$`, entre eles U+0663. A lista não é repetida aqui. Não passei esses 595 pelo script.

Inferência, a partir do `set` sem `-e` e da linha 12: a duração `٣` passa na regex, `(( l > max ))` escreve o erro e, sem `-e`, não aborta; o `&&` não atualiza `max`; o script segue e sai 0. Para o timeout `٣`, a falha está na atribuição da linha 15; `set -u` então mata o script na linha 16 com rc 1, antes do `exit 0`.

## 5. A correção proposta e o que a sonda mostra

Proposta lida para o GREEN, não aplicada: trocar `[0-9]` por `[0123456789]` nas linhas 6 e 11.

Fato da sonda, não do script editado: essa troca sozinha deixa `^[1-9][0123456789]{0,8}$`. Sob `en_US.UTF-8` um `٣` sozinho ainda casa, porque `[1-9]` casa U+0663 e `{0,8}` aceita zero dígitos seguintes. O teste existente usa exatamente um `٣` sozinho na linha. Inferência: um GREEN que só faça a troca escrita continua falhando `test_unparseable_lines` sob `en_US.UTF-8`.

A mesma sonda: `^[123456789][0123456789]{0,4}$` e `^[123456789][0123456789]{0,8}$` não casam `٣` nem `٣٣`, e casam ASCII `3` e `12`, em `en_US.UTF-8` e em `C.UTF-8`. Isso é medida de padrão, não execução do script alterado.

Hipótese, não rodada: escrever `[123456789]` no lugar de `[1-9]` e `[0123456789]` no lugar de `[0-9]`, nas linhas 6 e 11, faz o script recusar `٣` com rc 3 e as mensagens que já existem, e mantém os rc 0, 6 e 3 dos caminhos ASCII da seção 4. O timeout `٣`, que hoje sai 1, passaria a sair 3 na linha 6, com `entrada invalida: timeout`.

## 6. Critérios C1–C12

São o que a correção precisa fazer passar. O script deste commit ainda é o da base: o "depois" não foi executado. Nenhum limite desta seção se ajusta depois de ver o GREEN.

**C1. A falha de hoje sob `en_US.UTF-8`.**
Comando: `LC_ALL=en_US.UTF-8 python3.11 -m unittest test_timeout_margin_contract.GuardInvalidInputTests.test_unparseable_lines`
Medido neste commit: rc 1, `FAILED (failures=1)`, só `line='٣'`, stdout `OK: max 500s <= 612s\n`, stderr com `syntax error: operand expected`.
Depois: rc 0, `Ran 1 test`, `OK`.

**C2. O mesmo teste sob `C.UTF-8` e sob `C`.**
Comando: o de C1 com `LC_ALL=C.UTF-8` e, à parte, com `LC_ALL=C`, no arquivo inteiro `test_timeout_margin_contract.py`.
Medido: Python 3.11.18, os dois locales, `Ran 22 tests`, `OK`, rc 0.
Depois: o mesmo.

**C3. O script, duração com `٣`, nos dois locales.**
Comando: `printf '500\n٣\n' > "$f"` e `LC_ALL=en_US.UTF-8 bash tools/agente/timeout_margin.sh 12 "$f"`; repetir com `LC_ALL=C.UTF-8` e com `LC_ALL=C`.
Medido: `en_US.UTF-8` rc 0 e `OK: max 500s <= 612s` mais o erro da linha 12; `C.UTF-8` e `C` rc 3 e `entrada invalida: linha '٣'`.
Depois, nos três locales: rc 3, stdout vazio, stderr `entrada invalida: linha '٣'`.

**C4. Os caminhos ASCII não trocam de rc nem de texto.**
Comando: timeout `12`, `LC_ALL=en_US.UTF-8` e `LC_ALL=C.UTF-8`, conteúdos `500\n`, `700\n` e `abc\n`.
Medido em `en_US.UTF-8`: rc 0 `OK: max 500s <= 612s`; rc 6 `BLOQUEIO: max 700s > 85% de 12min (612s)`; rc 3 `entrada invalida: linha 'abc'`.
Depois, nos dois locales: esses três rc e esses três textos.

**C5. A troca só de `[0-9]` não é o GREEN.**
Comando, no script já editado, se a edição tiver sido só `[0-9]` → `[0123456789]`: o comando do C1 com `LC_ALL=en_US.UTF-8`.
Esperado: rc diferente de 0. A sonda da seção 5 é o motivo. Se esse comando sair 0, o critério C1 deste arquivo foi violado por um ajuste que a sonda não previu; isso seria errata, não silêncio.

**C6. O replay `tmo` e a tabela inteira.**
Comando: `bash tools/agente/replay/run_replay.sh`; `sha256sum tools/agente/replay/casos.tsv`.
Medido: 33 `PASSOU`, `Executados: 33`, rc 0. SHA-256 `1383edb3d924a245e68c1b2d584bfe4651f3c909e95cf2a97ecdde0bc31960e6`.
Depois: o mesmo, inclusive `T-origem rc=6`, `T-anterior rc=0` e os quatro `T-incompat-* rc=3`.

**C7. O teste existente não muda de byte.**
Comando: `sha256sum test_timeout_margin_contract.py`.
Esperado hoje e depois: `dff35e6b44aedf32410280ebae2504163135e6719378c121d34d7aec0fc92db1`.

**C8. O cartaz 0/6/3 e as frases do script.**
Comando: `grep -n 'entrada invalida\|BLOQUEIO:\|OK:' tools/agente/timeout_margin.sh` e os casos ASCII do C4.
Esperado: as frases das linhas 6, 7, 11, 14, 16 e 17 continuam as lidas na seção 3. Os rc 0, 6 e 3 dos casos ASCII continuam esses números. O rc 0 da duração `٣` é a falha; o C3 pede que ele vire 3. Isso não é mudança de um caminho ASCII.

**C9. O diff do GREEN fica no script.**
Comando, no commit do GREEN: `git diff --name-only cc82d6898f286bc0876bff8c2c3db2bcddfa3d86`
Fora deste pré-registro e do README já commitado em `a4db065`, o GREEN acrescenta só `tools/agente/timeout_margin.sh`.

**C10. O pin N9 do teste episódico continua batendo.**
Comando: `sha256sum test_timeout_margin_contract.py` comparado à linha 147 de `test_episodic_b2b_open_current_contract.py`.
Esperado: o hex `dff35e6b44aedf32410280ebae2504163135e6719378c121d34d7aec0fc92db1` nos dois. Não rodei o método `test_n9_existing_tests_are_not_edited`.

**C11. `claims_contrato.sh` neste checkout.**
Comando: `PY=/tmp/nexus-py311/bin/python bash tools/agente/claims_contrato.sh .` com o Python 3.11.18 e PyYAML 6.0.4.
Medido em `a4db065`, antes deste arquivo existir: stdout `OK: 1 claim(s) ativo(s), nenhum contrato de lista vazia`, rc 0. Não é rc 8. A repetição com este arquivo no worktree, ainda sem a linha `sha256_corpo`, deu o mesmo stdout e rc 0.
Depois do GREEN: rc 0, com o claim do grok-bot ainda presente, ou o mesmo texto. Se sair 8, parar: não editar o teste que o guarda apontar.

**C12. `artefatos_drift.sh` com bandit.**
Comando: `PY=/tmp/nexus-py311/bin/python bash tools/agente/artefatos_drift.sh .` (bandit 1.9.4).
Medido em `a4db065`, antes deste arquivo existir: rc 0, sem linha `DRIFT:`. A repetição com este arquivo no worktree, ainda sem a linha `sha256_corpo`, também saiu 0.
Depois do GREEN: rc 0. Se sair 7, o procedimento da guarda é regenerar `reality_audit` e repetir; se sair 3, parar. Este commit não fez essa regeneração.

## 7. Restrições N1–N12

O que a correção não muda. Hashes são os desta base, ou o do README depois de `a4db065`.

**N1. Rc 0, 6 e 3 dos caminhos que já os têm, e as frases.**
Os casos ASCII do C4 permanecem. As strings `entrada invalida: timeout`, `entrada invalida: arquivo`, `entrada invalida: linha`, `entrada invalida: sem duracoes`, `BLOQUEIO: max` e `OK: max` permanecem. O diagnóstico `syntax error: operand expected` não é frase da guarda; o C3 troca esse stderr pela frase que o teste já exige. O timeout `٣` hoje sai 1, fora do cartaz 0/6/3. A hipótese da seção 5 leva esse caso a 3. Isso não reescreve um caminho que hoje seja 0, 6 ou 3 por entrada ASCII.

**N2. `test_*.py` existentes.**
Nenhum é editado. O teste novo não é necessário: o C1 já falha sem edição.

**N3. `tools/targeted_mutation.py`.**
SHA-256 `e31ffbb2a97dc16a72cfe567c8f3a311504de2508303fa76ffdbd059c39a7f3c`.

**N4. `tools/cognitivo_mutation.py`.**
SHA-256 `3cfe529c51b87757ec48870c73be4036f7485892d8f4001765e8a0832b41372b`. O pré-registro da unificação citou outro hash, medido em `a33d140`. O pin desta base é o desta linha.

**N5. Workflow, timeouts e pisos.**
SHA-256 do workflow: `68a7bbc6c873090984cf69b55fd860253e0e3f224fd036b12f0f3f7191c347bf`. Timeouts e `fail-under` são os da seção 3. Nenhuma outra linha `timeout-minutes`.

**N6. `CONTINUATION.md`.**
SHA-256 `a02386dbb644c9a50562b31ab1e89791ba0fc485b25ace90982a659da11904af`.

**N7. `CLAIMS.yaml` não é esvaziado.**
SHA-256 `104bbdcd84bd68e3a643bb7f19ee1bb061275536a643dffecbe75106df44654e`. O arquivo permanece com o claim do grok-bot da seção 3. Não está `claims: []`. Apagar o claim para imitar o N11 do pré-registro anterior violaria esta base.

**N8. Arquivos do Axis e o registro.**
SHA-256 medidos nesta base:

- `tools/agente/validar_registro.py` `2b71297d4246a69580bf0b3f331ee7261e7d88e28f4d49ae61c5e939b7e600a9`
- `test_agent_registry_contract.py` `8de446f2221522b164c77e68c1364852d3d1f74847270a93b5b985ffd3c50544`
- `test_agent_replay_contract.py` `9915064907c845052e8d71a2af9c0aa0359d8c4927fa8e30b04fc0f78beb499e`
- `tools/targeted_mutation.py` o do N3
- `CONTINUATION.md` o do N6
- `docs/agentes/REGISTRO_AGENTES.yaml` `2dd2dee92b601ba0235ecc7d86eac826f9ce5f445a224eb19a22c9835f0dc8a3`
- as duas cópias das instruções, hash `8f03762d2a2d128eea955597f1b55210e387c08385bdc5544514ea2f39701b5d`

**N9. O pin do método `test_n9_existing_tests_are_not_edited`.**
`test_timeout_margin_contract.py` permanece `dff35e6b44aedf32410280ebae2504163135e6719378c121d34d7aec0fc92db1`. Editar esse teste quebra esse pin, além de apagar o RED.

**N10. O README desta branch.**
SHA-256 depois de `a4db065`: `3291a91912fa07855708c792286a8d510ffcd18838b6597248cff44d58aecef3`. A correção do dígito não edita esse arquivo. O hash anterior `80c6b2f8f79b30af12c2170f8cbe33499a6ba7102e0d735682465c33790a3948` era o README antes da fatia 4.

**N11. Modo e `set` do script.**
Continua `100755`. Continua `set -uo pipefail`, sem `-e`. Pôr `-e` mudaria o caminho do erro aritmético e não é esta correção.

**N12. Fixtures, `casos.tsv` e `run_replay.sh`.**
Não mudam. SHA-256 de `casos.tsv` no C6. SHA-256 de `run_replay.sh`: `cd99f44b53848891a057ea714321e38dc8270bfc52bfc5bdb758dbf122ff0eb4`.

## 8. O teste existente já é o RED

Sim, sem edição. `test_unparseable_lines` já inclui `٣` e já falha sob `en_US.UTF-8` (C1, medido em 3.11.18 e em 3.12.3). Passa sob `C.UTF-8` e sob `C` (C2). Não há commit RED que acrescente teste. Um commit que editasse o teste deixaria de ser RED e violaria o N2 e o N9.

## 9. Locale `fi`

Não foi preciso instalar nem gerar locale `fi`. `locale -a` não tem `fi`. A falha reproduziu com `LC_ALL=en_US.UTF-8`, nome aceito pelo bash a partir de `en_US.utf8`, que já estava gerado. `C.UTF-8` (`C.utf8`) e `C` também já estavam gerados e recusam `٣`. Não rodei `localedef`.

## 10. Mutantes e gates

Não há mutante de `timeout_margin.sh` em `tools/targeted_mutation.py` nem em `tools/cognitivo_mutation.py`. Os dois arquivos não citam o script. O gate que vê o dígito é `test_timeout_margin_contract.py`. O replay vê a guarda só pelos seis casos `tmo`, com fixtures ASCII; o C6 já passou no script atual. Bandit, no `SECURITY_TRIAGE.md`, cita `timeout_margin_backtest.py` (B404, B603, B607) por subprocesso, não a regex do shell. Hipótese: trocar a classe no shell não move esses achados. Não rodei bandit num script alterado.

Gates com `PY=/tmp/nexus-py311/bin/python`. Em `a4db065`, antes deste arquivo existir: `claims_contrato.sh` rc 0, stdout `OK: 1 claim(s) ativo(s), nenhum contrato de lista vazia`; `artefatos_drift.sh` rc 0, sem linha `DRIFT:`. Repetidos com este arquivo já no worktree e ainda sem a linha `sha256_corpo`: os dois de novo rc 0, o mesmo stdout no de claims. O `python3` do sistema não importa `bandit` (`ModuleNotFoundError`). Não usei esse interpretador no drift.

## 11. Plano das fatias

Fatia 1, este commit: somente este documento. Sem edição do script, sem teste novo, sem RED, sem GREEN.

Fatia 2, RED reproduzido: não cria arquivo. É repetir o C1 sob `en_US.UTF-8` e o C2 sob `C.UTF-8` e sob `C`, no commit anterior ao GREEN, e guardar rc e texto. Se o C1 sair 0 antes do GREEN, a fatia não vale.

Fatia 3, GREEN mínimo: editar só `tools/agente/timeout_margin.sh` até C1–C4 e C6–C8 passarem. A sonda da seção 5 diz que trocar só `[0-9]` não chega lá (C5). A hipótese que a sonda não rejeitou é escrever também `[1-9]` como `[123456789]` nas linhas 6 e 11. Isso continua hipótese até o script editado passar nos comandos. Não muda mensagem, não acrescenta `-e`, não edita teste, workflow, mutantes, `CONTINUATION.md` nem `CLAIMS.yaml`.

Fatia 4, PR: fora desta corrida. Um item, sem os arquivos dos PRs #229–#232, sem claim novo neste texto. Intenção, não implementação.

## 12. Inconsistências e riscos

1. A proposta de trocar só `[0-9]` não fecha o caso que o teste já cobre. `[1-9]` também casa `٣` sob `en_US.UTF-8`, e o quantificador aceita zero repetições. O C5 existe para esse GREEN incompleto não ser dado como pronto.
2. `٣٣` hoje também sai 0. A troca só de `[0-9]` rejeitaria `٣٣` na sonda e ainda aceitaria `٣` sozinho. Os dois caracteres não são o mesmo buraco.
3. O timeout `٣` sai 1, não 0, por causa de `set -u` depois da aritmética. O teste de timeout inválido não inclui `٣`. Rejeitar na linha 6 muda esse rc 1 para 3. O N1 não congela o rc 1.
4. `٠` e `٩` já saem 3. O buraco não é "todo dígito não ASCII". `٩` e `۹` nem casam `[0-9]` neste locale.
5. A varredura achou 595 code points que casam `[0-9]`. Um dígito não-zero que case `[1-9]` sobrevive à troca só de `[0-9]`. Não medi cada um no script.
6. Sem `-e`, erro de aritmética não é falha fechada. A correção pedida é a classe, não acrescentar `-e`. Acrescentar `-e` pode trocar rc de outros erros.
7. O CI não fixa `LC_ALL` no YAML. O enunciado desta corrida diz que o CI hospedado usa locale C e que o teste passa lá. Não li um log hospedado. Sob `C` e sob `C.UTF-8`, aqui, o arquivo de teste passa.
8. `CLAIMS.yaml` tem claim ativo e o guarda saiu 0, porque nenhum `test_*.py` casou o regex de `claims: []`. Rc 0 não significa lista vazia. Não apaguei o claim.
9. O hash de `cognitivo_mutation.py` e o de `CONTINUATION.md` nesta base não são os do pré-registro da unificação. Os pins da seção 7 são os medidos agora.
10. O README desta branch já não é o hash que o C10 da unificação esperava antes da fatia 4. A fatia 4, no commit `a4db065`, trocou "25 casos" por 33 e "8 claim" por 16, porque `casos.tsv` tem 3 `gh` + 3 `res` + 1 `merge` + 4 `pre` + 6 `tmo` + 16 `claim`. A frase `11 originais` ficou. Isso é o outro commit, não este conserto.

## 13. Não verificado

- O script com `[0-9]` ou `[1-9]` reescritos. A seção 5 é sonda de regex. O "depois" dos critérios C não rodou.
- `test_n9_existing_tests_are_not_edited` executado. Só comparei o hash da linha 147 com `sha256sum`.
- Log do CI hospedado e o locale efetivo do runner. O YAML não define `LC_ALL`.
- Locale `fi_FI.UTF-8` ou qualquer `fi`. Não estava instalado e não foi gerado.
- Os 595 code points da varredura passados pelo script, e caracteres fora dessa varredura.
- Bandit e `reality_audit` num script já corrigido. O drift rc 0 é o da árvore de `a4db065` e o da repetição com este arquivo presente, ainda sem a linha `sha256_corpo`.
- `targeted_mutation.py` e `cognitivo_mutation.py` executados. Os N3 e N4 fixam o byte, não o placar.
- Suíte completa, `ruff`, cobertura, actionlint, zizmor.
- `git fetch` das refs dos PRs #229–#232 e o `CLAIMS.yaml` de cada head, além do que a lista de arquivos da API permite.
- Repetir os dois gates depois da linha `sha256_corpo`. A repetição da seção 10 é anterior a essa linha.

## 14. SHA-256 do corpo

Um arquivo não contém o SHA-256 dos próprios bytes integrais: gravar o hash muda o hash. A última linha deste arquivo, `sha256_corpo`, é o SHA-256 de todos os bytes anteriores a ela, incluindo a quebra de linha que a precede. O token também aparece no comando abaixo, por isso a conta usa a última ocorrência, a que começa na coluna zero. O SHA-256 integral, o de `sha256sum` sobre o arquivo completo, é outro número e fica no relatório da corrida que gravou o arquivo.

```sh
python3 -c 'from pathlib import Path; p=Path("docs/agentes/TIMEOUT_MARGIN_DIGITO_ARABE_PRE_REGISTRO_2026-12-02.md"); t=p.read_bytes(); i=t.rindex(b"\nsha256_corpo: "); print(__import__("hashlib").sha256(t[:i+1]).hexdigest())'
```

O resultado desse comando é o hex da última linha.
sha256_corpo: 2a1426d410e45fde2d7b95e25fa67258e2d074e3b729f0b07df2ab6d14b4b102
