# Pré-registro — unificação de `base_viva.sh` e `predeleg.sh` (fatia 1)

Status: pré-registro. Este arquivo não implementa a biblioteca, os wrappers, o shim, o teste nem o README. Não é RED e não é GREEN.

Base: `a33d1402a011928f96c543a0076a167466f15efb` (`main` local no momento da escrita).
Data da medição: 2026-12-02.
Ambiente da medição: Python 3.12.3, bash 5.2.21, git 2.43.0. O CI do contrato usa Python 3.11. Estes dois scripts são shell; a diferença de Python vale para os `unittest` que foram rodados aqui.

Desenho aprovado pelo Pedro e congelado aqui: uma biblioteca comum, dois wrappers finos, e um shim no lugar da cópia em `tools/agente/replay/predeleg.sh`. Os códigos de saída não se unificam. `base_viva.sh` permanece 0/9/3. `predeleg.sh` permanece 0/2/3.

Nome congelado por este texto, ausente no repositório hoje: `tools/agente/merge_tree_comum.sh`, função `merge_tree_comum`. Outro nome falha o C1.

Vocabulário: Fato é o que foi lido ou executado. Inferência é conclusão a partir disso. Hipótese é o que a fatia 2 ou 3 ainda não rodou. Não verificado está na seção 11.

## 0. O que este commit é

Um arquivo novo. Nenhum arquivo já rastreado muda. Não há push e não há PR nesta corrida. `docs/agentes/CLAIMS.yaml` permanece `claims: []`. `CONTINUATION.md` não é editado. Nenhum `test_*.py` é editado. Os PRs #229–#232 não são tocados.

## 1. Precedência e tensões

A Constituição (`NEXUS_CONSTITUTION.md`, SHA-256 `ade4e8964d67b6e451b7cb5c32d76adeeb8f4781d1de21236886d198b8512f59`) prevalece. As instruções v3.4.2 lidas são o artefato `8f03762d2a2d128eea955597f1b55210e387c08385bdc5544514ea2f39701b5d`, igual no anexo desta corrida, em `docs/agentes/INSTRUCOES_AGENTE_NEXUS_v3.md` e em `docs/agentes/versoes/3.4.2/8f03762d2a2d128eea955597f1b55210e387c08385bdc5544514ea2f39701b5d.md`.

Tensões, sem resolvê-las por edição:

- A regra 7 da Constituição pede registro de resultado com data, commit, comando e interpretação. A §11.3 pede uma seção em `CONTINUATION.md`. O N10 deste pré-registro deixa `CONTINUATION.md` intocado. O registro desta fatia é este arquivo.
- A §9C.1 pede declaração no registro antes do primeiro PR. A §9C.2 pede um claim. Não há PR nesta corrida, e o N11 exige `claims: []`. Este commit não edita `REGISTRO_AGENTES.yaml` nem `CLAIMS.yaml`.
- O glob `docs/agentes/**` está no escopo do `grok-bot` e no escopo do `axis` (`docs/agentes/REGISTRO_AGENTES.yaml`, entrada `id: axis`). Este arquivo é um path novo dentro desse glob. Os blobs já existentes listados no N11 permanecem os mesmos. A leitura usada aqui: "não mudar arquivos de Axis" fixa esses blobs; não proíbe o path novo, porque o entregável é este documento e os pré-registros de guarda já vivem em `docs/agentes/`. Se a leitura estrita do glob for a desejada, este path é a tensão a decidir.

## 2. PRs abertos

Fato. Duas fontes, em 2026-12-02, devolveram os mesmos quatro PRs abertos e nenhum outro: a API de pull requests e `gh pr list --state open --limit 100 --json number,title,headRefName`. Não foi feito `git fetch` de `refs/pull/*/head` nesta corrida. A lista de arquivos é a da API (`list_pull_request_files`), não um `git diff` local.

| PR | Head | Arquivos |
|---|---|---|
| #229 | `dependabot/pip/hypothesis-6.170.17` | `requirements-dev.txt` (`hypothesis==6.170.15` para `6.170.17`) |
| #230 | `dependabot/pip/coverage-7.17.5` | `requirements-dev.txt` (`coverage==7.17.3` para `7.17.5`) |
| #231 | `dependabot/pip/zizmor-1.33.1` | `requirements-dev.txt` (`zizmor==1.32.0` para `1.33.1`) |
| #232 | `dependabot/pip/ruff-0.17.6` | `requirements-ci.in` e `requirements-dev.txt` (`ruff==0.17.5` para `0.17.6`) |

Nenhum desses arquivos é o deste pré-registro, nem `tools/agente/base_viva.sh`, nem `tools/agente/predeleg.sh`, nem `tools/agente/replay/predeleg.sh`. Este commit não os edita.

`docs/agentes/CLAIMS.yaml` na `main` local está com `claims: []`. Não li o `CLAIMS.yaml` de cada head dos quatro PRs. Não verificado se algum deles altera claims. Pelo conjunto de arquivos acima, nenhum deles toca `docs/agentes/CLAIMS.yaml`.

## 3. Fatos lidos no código

### 3.1 `tools/agente/base_viva.sh`

815 bytes. SHA-256 `f92047db1de888a63dc40840b04e34edce59ee16039e79c213290d6ca00436ce`. Modo git `100755`. Blob `2b1d152be15ca13fc5688aeb2d6206b188967336`.

- Linha 5: `set -uo pipefail`. Não há `-e`.
- Linha 6: `H=${1:-HEAD}`; `M=${2:-origin/main}`; `R=${R:-.}`. Argumentos opcionais.
- Linha 7: para cada ref, `git -C "$R" cat-file -e "$s^{commit}"` com stderr para `/dev/null`. Falha: `base_viva: SHA ausente $s` em stderr, `exit 3`.
- Linha 8: `git -C "$R" merge-tree --write-tree --name-only "$M" "$H"`, sem `--no-messages`, com `2>&1`. Ordem: base, depois head.
- Linha 9: rc 0 do merge-tree: stdout `base_viva: OK, mescla limpo sobre $M`, `exit 0`.
- Linha 10: rc 1: stdout `base_viva: CONFLITO com $M:`, depois `sed -n '2,/^$/p'`, remove linhas vazias, `head -20`, `exit 9`. Qualquer conflito, inclusive só `.md`, sai 9. A lista para na primeira linha em branco e no vigésimo nome.
- Linha 11: qualquer outro rc: stderr `base_viva: merge-tree falhou (rc=$rc)`, `exit 3`.

O script não classifica `.md` e não usa `--no-messages`.

### 3.2 `tools/agente/predeleg.sh`

697 bytes. SHA-256 `b329ec61b62ccf200ed6774867870722429e826eb31865232a1466c7b25fb945`. Modo git `100755`. Blob `60d9bd75aa7691ffcc34a00978057e8a78179b4f`.

- Linha 3: `set -euo pipefail`. Há `-e` e `-u`.
- Linha 4: `head=$1`; `base=$2`; `R=${R:-$(git rev-parse --show-toplevel)}`. Os dois argumentos são obrigatórios para o `set -u`. O default de `R` não é `.`.
- Linha 5: os dois `cat-file` num `&&`, sem redirecionar o stderr do git. Falha: stdout `PARAR: hash inexistente`, `exit 3`. A mensagem não diz qual hash faltou.
- Linha 6: `git -C "$R" merge-tree --write-tree --name-only --no-messages "$base" "$head"`. Há `--no-messages`. O stderr do git não entra em `out`. Sucesso: stdout `OK: sem conflito`, `exit 0`.
- Linhas 7–8: `tail -n +2`, tira linhas vazias, sem `head -20`. `grep -v '\.md$'` separa o que não termina em `.md` minúsculo. O `|| true` está nesse `grep`.
- Linha 9: se sobra arquivo que não é `.md`, stdout `PARAR: conflito de codigo previsto: $code` com `$code` entre aspas, `exit 2`.
- Linha 10: caso contrário, stdout `AVISO: conflito so em docs de handoff: $(echo $files)` com `$files` sem aspas, `exit 0`.

Inferência a partir dessas linhas, não de um merge-tree com rc diferente de 0 e de 1: qualquer rc não-zero do merge-tree cai no classificador. Se a saída não tiver path que falhe o `grep -v '\.md$'`, o script imprime o AVISO e sai 0. O `base_viva.sh` manda esse caso para o exit 3 na linha 11. Não executei um merge-tree com rc fora de 0 e 1.

### 3.3 A cópia e o replay

`tools/agente/replay/predeleg.sh` tem os mesmos 697 bytes e o mesmo SHA-256 `b329ec61b62ccf200ed6774867870722429e826eb31865232a1466c7b25fb945`. `cmp` dos dois arquivos saiu 0. Modo git `100755`. Mesmo blob `60d9bd75aa7691ffcc34a00978057e8a78179b4f`. As linhas 3–10 são as mesmas.

`tools/agente/replay/run_replay.sh` linha 19: SHA ausente não é entrada inválida do replay quando o tipo é `pre`; o guarda é quem rejeita. Linha 29: `R=$R "$D/predeleg.sh" "$1" "$2" >/dev/null 2>&1`. O replay chama a cópia dentro de `replay/`, descarta stdout e stderr, e fica só com o rc. Modo do runner: `100755`. SHA-256 do runner: `cd99f44b53848891a057ea714321e38dc8270bfc52bfc5bdb758dbf122ff0eb4`.

`tools/agente/replay/casos.tsv` linhas 9–12, os quatro casos `pre`:

```
C-origem58	pre	aecb2c7 721eb9a	2
C-anterior57	pre	f5fec45 7eabba7	0
C-anterior61	pre	eb706c7 d3e652f	0
C-incompat-hash	pre	deadbeef 721eb9a	3
```

SHA-256 de `casos.tsv`: `1383edb3d924a245e68c1b2d584bfe4651f3c909e95cf2a97ecdde0bc31960e6`. A tabela tem 33 casos executáveis (linhas com campos, fora de comentário). O README (`tools/agente/README.md`, linha 20) ainda fala em 25 casos (11 originais + 6 `tmo` + 8 `claim`). Fato: a frase do README e a contagem do arquivo divergem. Este pré-registro não corrige essa frase.

`test_agent_replay_contract.py` linhas 141–144: o caso sintético `C-incompat-hash	pre	deadbeef HEAD	3` espera rc 0 do replay e a linha `PASSOU C-incompat-hash rc=3`. SHA-256 desse teste: `9915064907c845052e8d71a2af9c0aa0359d8c4927fa8e30b04fc0f78beb499e`.

`test_base_viva_guard_contract.py` cobre o `base_viva.sh` com repositório sintético: conflito rc 9, mescla limpa rc 0, ref ausente rc 3, default `origin/main`, teto de 20 nomes (linhas 96–188). SHA-256: `31de25b7e1a4de7d9ed4d224df14f683a3b8c07b6f2fc474ed9b6eea8d4c4f3b`. Não há `test_predeleg_guard_contract.py` hoje.

O README documenta `predeleg.sh` na linha 7 (0, 2 e 3) e não nomeia `base_viva.sh`.

### 3.4 Formato do `merge-tree` medido em `C-origem58`

Comando, no clone compartilhado `/tmp/nexus-probe` (os objetos novos desse clone não foram para o `.git` do Nexus):

`git merge-tree --write-tree --name-only 721eb9a aecb2c7`

rc 1. Stdout: linha 1 é o OID `a5e6f40bc8902b3bc9e5f20bdbe7d22b1660984b`; linhas 2–6 são `CONTINUATION.md`, `NEXUS_EVIDENCE.md`, `NEXUS_KNOWLEDGE.md`, `SECURITY_TRIAGE.md`, `tools/targeted_mutation.py`; depois uma linha em branco; depois linhas `Auto-merging` e `CONFLICT (content)`. Stderr vazio.

O mesmo comando com `--no-messages`: rc 1, seis linhas (OID + cinco paths), sem linha em branco no meio, stderr vazio. Os cinco paths são os mesmos.

Inferência, não uma execução do `base_viva.sh` com a flag trocada: o `sed` da linha 10 corta na primeira linha em branco, então as linhas `Auto-merging` já ficam de fora da lista impressa. Sem `--no-messages` e sem a linha em branco, o mesmo `sed` iria até o fim. Nesta amostra os nomes coincidiriam. Isso não autoriza fixar uma flag só.

### 3.5 Workflow, pisos, timeouts, Axis

Arquivo `.github/workflows/nexus-contract-gate.yml`, SHA-256 `68a7bbc6c873090984cf69b55fd860253e0e3f224fd036b12f0f3f7191c347bf`.

Timeouts lidos:

- linha 19, job `contract-gate`: `timeout-minutes: 20`
- linha 287, job `python-compatibility`: `timeout-minutes: 10`
- linha 320, job `cognitivo-mutation`: `timeout-minutes: 20`
- linha 361, job `agent-guard-replay`: `timeout-minutes: 5`
- linha 390, job `state-manifest`: `timeout-minutes: 5`

Pisos lidos:

- linha 98: `coverage report --fail-under=0`
- linha 99: `core/deferred_task_queue.py` `--fail-under=90`
- linha 100: `core/vram_defense_guard.py` `--fail-under=90`
- linha 101: `core/temporal_facts.py` `--fail-under=90`
- linha 102: `vita/nexus_constitutional_bridge_v3.py` `--fail-under=70`
- linha 103: `core/constitutional_brain.py` `--fail-under=62`
- linha 104: `core/cognitivo/*` `--fail-under=90`

O job `agent-guard-replay` (linhas 365–369) pede `fetch-depth: 0`. O job de testes do contrato não pede isso. A L-014 registra que teste de `unittest` que exige SHA histórico quebra no checkout raso.

`tools/targeted_mutation.py` SHA-256 `e31ffbb2a97dc16a72cfe567c8f3a311504de2508303fa76ffdbd059c39a7f3c`. O docstring de `tools/cognitivo_mutation.py` (linhas 3–4) diz que esse arquivo é separado e que `tools/targeted_mutation.py` está no escopo do Axis. SHA-256 de `tools/cognitivo_mutation.py`: `756914432b18e953815ef26f662bd22425d879862d88868037478894881cbe5a`.

Escopo do `axis` no registro (linhas 31–46): `docs/agentes/**`, `tools/agente/validar_registro.py`, `test_agent_registry_contract.py`, `tools/targeted_mutation.py`, `CONTINUATION.md`. `docs/agentes/CI_GATE_PARALELO.md` linha 24 chama `test_agent_replay_contract.py` de teste do Axis. `.github/CODEOWNERS` não nomeia o Axis; nomeia `@pedromiorini` em `/docs/agentes/`, `/AGENTS.md` e no próprio CODEOWNERS.

SHA-256 adicionais fixados no N11:

- `tools/agente/validar_registro.py` `2b71297d4246a69580bf0b3f331ee7261e7d88e28f4d49ae61c5e939b7e600a9`
- `test_agent_registry_contract.py` `8de446f2221522b164c77e68c1364852d3d1f74847270a93b5b985ffd3c50544`
- `CONTINUATION.md` `57d7ba0672610bab298f2aae906276198c7aa745a6021700f1a2e5001aaed437`
- `docs/agentes/REGISTRO_AGENTES.yaml` `2dd2dee92b601ba0235ecc7d86eac826f9ce5f445a224eb19a22c9835f0dc8a3`
- `docs/agentes/CLAIMS.yaml` `365170142d3bd394692694e940a6a980bc2eb89bef926010eed3fbf0ab9a685f`
- `tools/agente/README.md` `80c6b2f8f79b30af12c2170f8cbe33499a6ba7102e0d735682465c33790a3948`

## 4. Fatos medidos

Os pares históricos rodaram com `R=/tmp/nexus-probe`. A cópia `replay/predeleg.sh` devolveu o mesmo rc, o mesmo stdout e o mesmo stderr que o canônico nos quatro pares. Sondas sintéticas usaram `R` no repositório temporário. Textos abaixo são repr de Python (`\n` é newline).

### 4.1 Os quatro pares do replay

| Caso | predeleg rc e texto | base_viva rc e texto |
|---|---|---|
| `aecb2c7` `721eb9a` | rc 2. stdout `PARAR: conflito de codigo previsto: tools/targeted_mutation.py\n`. stderr vazio. | rc 9. stdout `base_viva: CONFLITO com 721eb9a:\nCONTINUATION.md\nNEXUS_EVIDENCE.md\nNEXUS_KNOWLEDGE.md\nSECURITY_TRIAGE.md\ntools/targeted_mutation.py\n`. stderr vazio. |
| `f5fec45` `7eabba7` | rc 0. stdout `AVISO: conflito so em docs de handoff: CONTINUATION.md NEXUS_DECISIONS.md NEXUS_EVIDENCE.md NEXUS_KNOWLEDGE.md SECURITY_TRIAGE.md\n`. stderr vazio. Não é `OK: sem conflito`. | rc 9. stdout `base_viva: CONFLITO com 7eabba7:\nCONTINUATION.md\nNEXUS_DECISIONS.md\nNEXUS_EVIDENCE.md\nNEXUS_KNOWLEDGE.md\nSECURITY_TRIAGE.md\n`. |
| `eb706c7` `d3e652f` | rc 0. stdout `AVISO: conflito so em docs de handoff: CONTINUATION.md NEXUS_EVIDENCE.md NEXUS_KNOWLEDGE.md SECURITY_TRIAGE.md\n`. | rc 9. stdout `base_viva: CONFLITO com d3e652f:\nCONTINUATION.md\nNEXUS_EVIDENCE.md\nNEXUS_KNOWLEDGE.md\nSECURITY_TRIAGE.md\n`. |
| `deadbeef` `721eb9a` | rc 3. stdout `PARAR: hash inexistente\n`. stderr `fatal: Not a valid object name deadbeef^{commit}\n`. | rc 3. stdout vazio. stderr `base_viva: SHA ausente deadbeef\n`. O `fatal` do git não aparece. |

O mesmo commit é rc 2 para um script e rc 9 para o outro (`C-origem58`). O mesmo commit é rc 0 para um e rc 9 para o outro (`C-anterior57`, `C-anterior61`). Unificar o número quebraria um dos dois. O replay só olha o rc do `predeleg` e aceita o 0 do AVISO.

### 4.2 Sondas sintéticas

Mescla limpa (arquivos diferentes dos dois lados): predeleg rc 0, `OK: sem conflito\n`. base_viva rc 0, `base_viva: OK, mescla limpo sobre main\n`.

Só `only.md` e `other.md`: predeleg rc 0, `AVISO: conflito so em docs de handoff: only.md other.md\n`. base_viva rc 9, `base_viva: CONFLITO com main:\nonly.md\nother.md\n`.

`code.txt` e `doc.md`: predeleg rc 2, `PARAR: conflito de codigo previsto: code.txt\n` (o `.md` não entra). base_viva rc 9, `base_viva: CONFLITO com main:\ncode.txt\ndoc.md\n`.

21 arquivos `c00.txt`–`c20.txt`: predeleg rc 2 e a mensagem lista os 21, de `c00.txt` até `c20.txt`, o primeiro na mesma linha do prefixo e os outros em linhas seguintes. base_viva rc 9 e lista `c00.txt` até `c19.txt`. `c20.txt` não aparece.

`Note.MD`: predeleg rc 2, `PARAR: conflito de codigo previsto: Note.MD\n`. O `grep` é sensível a maiúsculas. base_viva rc 9 e lista `Note.MD`.

Arquivo cujo nome é `*` (asterisco), com `other.txt` no mesmo diretório: predeleg rc 2, `PARAR: conflito de codigo previsto: *\n`. O `$code` está entre aspas; o asterisco permanece literal.

Arquivo cujo nome é `*.md`, com `keep.md` sem conflito no worktree: predeleg rc 0, `AVISO: conflito so em docs de handoff: *.md keep.md\n`. `keep.md` não é arquivo em conflito. Fato: o `$files` sem aspas na linha 10 sofre expansão de pathname do diretório corrente. Um caso anterior, arquivo `star*.md` sozinho, imprimiu o próprio nome; esse caso não separa expansão de auto-casamento. O caso `*.md` + `keep.md` separa.

Sem argumentos, canônico: rc 1, stdout vazio, stderr terminando em `tools/agente/predeleg.sh: line 4: $1: unbound variable\n`. O caminho absoluto observado foi `/agent/repos/Nexus/tools/agente/predeleg.sh`. Um argumento só: o mesmo rc 1, sufixo `line 4: $2: unbound variable`. A cópia do replay, sem argumentos, usa o sufixo `tools/agente/replay/predeleg.sh: line 4: $1: unbound variable`. Esses rc 1 não estão na lista 0/2/3 do README.

Fora de um repositório, cwd `/tmp`, `R` ausente, argumentos `HEAD` `HEAD`: `bash -x` mostra `git rev-parse --show-toplevel` falhando com `fatal: not a git repository (or any of the parent directories): .git`, a expansão atribui `R` vazio, e o shell sai 128 antes de qualquer `PARAR`. Stdout vazio.

`base_viva.sh` sem argumentos num repositório sem `origin/main`: rc 3, stderr `base_viva: SHA ausente origin/main\n`, stdout vazio. Sem argumentos com cwd `/tmp` e sem `R`: rc 3, stderr `base_viva: SHA ausente HEAD\n`.

### 4.3 Suítes já existentes, nesta base

`python3 -m unittest test_base_viva_guard_contract.py`: `Ran 6 tests`, `OK`, rc 0.

`python3 -m unittest test_agent_replay_contract.ReplayContract.test_pre_missing_hash_is_left_to_the_guard`: `Ran 1 test`, `OK`, rc 0.

`bash tools/agente/replay/run_replay.sh`: 33 linhas `PASSOU`, `Executados: 33`, rc 0. Inclui `PASSOU C-origem58 rc=2`, `PASSOU C-anterior57 rc=0`, `PASSOU C-anterior61 rc=0`, `PASSOU C-incompat-hash rc=3`.

### 4.4 O predicado do exit 8

`tools/agente/claims_contrato.sh` linhas 186–192: sai 8 só se há claim ativo e algum `test_*.py` casa com o regex de `claims: []` ou de `["claims"], []`. Varredura neste checkout: 0 arquivos casam. Os testes que a L-013 cita pelo nome antigo não estão com esses nomes. `test_router_episodic_memory_bridge_contract.py` linhas 735–743 e `test_agent_pr79_composition_contract.py` linhas 115–122 chamam `validate` e esperam `errors == []`; o comentário diz que um claim no branch do PR é aceito. Não coloquei um claim para ver o `unittest`. Não verificado se um claim válido derruba a suíte nesta base. O que está verificado é que o regex do guarda, hoje, não aponta nenhum teste.

## 5. Desenho congelado

A biblioteca só executa o `merge-tree` e devolve o rc dele. Não escolhe 0, 2, 3 ou 9. Não imprime `PARAR`, `AVISO`, `base_viva:` nem `OK: sem conflito`. Não contém linha `set`. Não dá `exit` que mate o wrapper. É sourced. Modo git pretendido `100644`, para não virar um terceiro executável. Execução direta da biblioteca não tem contrato.

Função `merge_tree_comum`, cinco parâmetros: repositório, commit base, commit head, `no_messages` (0 ou 1), `capture_stderr` (0 ou 1). Imprime a saída crua. Devolve o rc do `merge-tree` por `return` dentro de condicional, para o `set -e` do `predeleg.sh` não abortar no rc 1. A ordem dos commits é base, depois head, como nas linhas 8 e 6 atuais.

O que permanece no wrapper, porque as medições mostram que unificar muda a saída:

- `base_viva.sh` chama com `no_messages=0` e `capture_stderr=1`. Mantém o `set -uo pipefail`, os defaults da linha 6, a mensagem de SHA em stderr, o corte na linha em branco, o `head -20`, e os exits 0, 9 e 3.
- `predeleg.sh` chama com `no_messages=1` e `capture_stderr=0`. Mantém o `set -euo pipefail`, a linha 4, o `PARAR: hash inexistente` com o stderr do `cat-file` visível, o filtro `\.md$`, a linha 9 com `$code` entre aspas, a linha 10 com `$files` sem aspas, e os exits 0, 2 e 3. Também permanecem os rc 1 (argumento ausente) e 128 (`R` ausente fora de um repositório): estão fora do cartaz 0/2/3 e são comportamento medido.

O shim `tools/agente/replay/predeleg.sh` deixa de ser a cópia. Passa a ser executável `100755` (o runner da linha 29 invoca o arquivo, não `bash`) e faz `exec` do canônico `tools/agente/predeleg.sh`, repassando `"$@"` e o ambiente, inclusive `R`. Não contém `merge-tree`.

Exceção textual declarada do shim, e só esta: hoje, `replay/predeleg.sh` sem dois argumentos faz o bash nomear `tools/agente/replay/predeleg.sh` na mensagem `unbound variable`. Depois do `exec`, o bash nomeia o canônico. O rc continua 1. O replay não vê isso: a linha 29 sempre passa dois argumentos e descarta stderr. Nenhum outro stdout ou stderr do oráculo pode divergir entre a cópia-de-hoje e o canônico, nem entre o shim e o canônico.

`run_replay.sh` e `casos.tsv` não mudam. O runner continua chamando `$D/predeleg.sh`.

## 6. Critérios C1–C10

São o que a unificação precisa fazer passar. Neste commit a biblioteca não existe: C1, C2, C3, C8 e C10 não são afirmações sobre o tree atual. C4–C7 já foram medidos na seção 4 e continuam obrigatórios depois. Nenhum limite desta seção se ajusta depois de ver a fatia 2 ou a fatia 3.

**C1. Um só `merge-tree`.**
Comando, na raiz, depois da fatia 3: `grep -n -F 'git merge-tree --write-tree' tools/agente/*.sh tools/agente/replay/*.sh`
Esperado: uma única ocorrência, em `tools/agente/merge_tree_comum.sh`. Zero em `base_viva.sh`, `predeleg.sh` e `replay/predeleg.sh`.
Fato de hoje: há três, nas linhas 8, 6 e 6 desses três arquivos.

**C2. A biblioteca não mexe em opção do shell e não fala a língua dos guardas.**
Comando: `grep -n '^set ' tools/agente/base_viva.sh tools/agente/predeleg.sh tools/agente/merge_tree_comum.sh`; e `grep -n -E 'PARAR:|AVISO:|base_viva:|OK: sem conflito|exit 2|exit 9' tools/agente/merge_tree_comum.sh`
Esperado: `base_viva.sh` tem `set -uo pipefail`; `predeleg.sh` tem `set -euo pipefail`; a biblioteca não tem linha `^set `; o segundo `grep` sai 1 (nenhuma ocorrência).

**C3. O shim delega e a saída do oráculo coincide.**
Comando: `git ls-files -s tools/agente/replay/predeleg.sh`; `cmp tools/agente/predeleg.sh tools/agente/replay/predeleg.sh`; `grep -n 'predeleg.sh' tools/agente/replay/predeleg.sh`; rodar os dois caminhos nos casos da seção 4.1 e nos sintéticos da seção 4.2, exceto a invocação sem argumentos da cópia.
Esperado: modo `100755`; `cmp` sai diferente de 0; o shim contém `exec` e o path do canônico `tools/agente/predeleg.sh`; não contém `merge-tree`; rc, stdout e stderr iguais aos do canônico em cada caso comparado. A única diferença admitida é a da exceção da seção 5 (pathname do `unbound variable` quando o shim é chamado com menos de dois argumentos): rc 1, e o sufixo passa a ser o do canônico.

**C4. Os rc e os textos medidos continuam.**
Comando: repetir a seção 4.1 com os objetos presentes, e repetir os sintéticos da seção 4.2 (limpa, só `.md`, misto, 21 arquivos, `Note.MD`, `*`, `*.md` com `keep.md` no worktree, argumento ausente no canônico, `/tmp` sem `R`, `base_viva` sem `origin/main`).
Esperado: os rc e as strings da seção 4. Em particular, `C-origem58` continua 2 e 9; `C-anterior57` continua 0 com AVISO e 9; o teto de 20 nomes continua só no `base_viva`; `Note.MD` continua código para o `predeleg`; `*.md` com `keep.md` ao lado continua a imprimir `keep.md` no AVISO.

**C5. O contrato que já existe do `base_viva` passa, sem edição.**
Comando: `python3 -m unittest test_base_viva_guard_contract.py`; `sha256sum test_base_viva_guard_contract.py`
Esperado: `Ran 6 tests`, `OK`, rc 0. SHA-256 permanece `31de25b7e1a4de7d9ed4d224df14f683a3b8c07b6f2fc474ed9b6eea8d4c4f3b`.

**C6. O replay existente passa e a tabela não muda.**
Comando: `bash tools/agente/replay/run_replay.sh`; `sha256sum tools/agente/replay/casos.tsv tools/agente/replay/run_replay.sh`; `grep -n 'predeleg.sh' tools/agente/replay/run_replay.sh`
Esperado: 33 `PASSOU`, `Executados: 33`, rc 0, incluindo os quatro rc 2, 0, 0 e 3. SHA de `casos.tsv` permanece `1383edb3d924a245e68c1b2d584bfe4651f3c909e95cf2a97ecdde0bc31960e6`. SHA de `run_replay.sh` permanece `cd99f44b53848891a057ea714321e38dc8270bfc52bfc5bdb758dbf122ff0eb4`. A linha 29 continua chamando `$D/predeleg.sh` e descartando stdout e stderr.

**C7. O caso de hash ausente do contrato de replay passa, sem edição.**
Comando: `python3 -m unittest test_agent_replay_contract.ReplayContract.test_pre_missing_hash_is_left_to_the_guard`; `sha256sum test_agent_replay_contract.py`
Esperado: `Ran 1 test`, `OK`, rc 0. SHA-256 permanece `9915064907c845052e8d71a2af9c0aa0359d8c4927fa8e30b04fc0f78beb499e`.

**C8. O teste novo existe, falha antes da biblioteca e passa depois, sem SHA histórico.**
Arquivo: `test_predeleg_guard_contract.py`, na raiz, só a partir da fatia 2.
Ele não chama `aecb2c7`, `721eb9a`, `f5fec45`, `7eabba7`, `eb706c7` nem `d3e652f`. O checkout do job de testes é raso (L-014). O oráculo histórico fica no C6, no job que pede `fetch-depth: 0`.
Métodos, com estes nomes:

- `test_clean_is_0_and_ok_sem_conflito`
- `test_md_only_is_0_and_aviso_joins_names_with_spaces`
- `test_code_conflict_is_2_and_hides_md`
- `test_twenty_one_code_files_are_not_capped`
- `test_uppercase_md_suffix_is_code`
- `test_quoted_code_name_does_not_glob`
- `test_unquoted_aviso_globs_against_cwd`
- `test_missing_hash_is_3_and_git_fatal_stays_on_stderr`
- `test_missing_args_exit_1_unbound`
- `test_outside_repo_without_R_exits_128`
- `test_base_viva_same_fixture_stays_9_when_predeleg_is_0_or_2`
- `test_library_is_only_merge_tree_call_site`
- `test_library_sets_no_shell_option_and_prints_no_banner`
- `test_replay_shim_execs_canonical_and_is_not_byte_copy`

Os onze primeiros descrevem a seção 4.2 e o não-unificar. Hipótese, não executada: escritos como caracterização do script de hoje, passam em `a33d140` antes da biblioteca. Os três últimos falham enquanto `merge_tree_comum.sh` não existe e `cmp` dos dois `predeleg.sh` sai 0.
Comando da fatia 2, no commit que só adiciona esse teste: `python3 -m unittest test_predeleg_guard_contract.py`; `cmp tools/agente/predeleg.sh tools/agente/replay/predeleg.sh`
Esperado da fatia 2: o `unittest` sai diferente de 0; o `cmp` sai 0. Se o `unittest` sair 0 nesse commit, a fatia 2 não vale: o teste não segurou a estrutura.
Comando da fatia 3: o mesmo `unittest`.
Esperado da fatia 3: rc 0.
Comando extra da fatia 3, não rodado aqui: clonar com `--depth 1` e rodar só esse arquivo. Esperado: rc 0. Isso é o C8 no checkout raso.

**C9. O diff das fatias de implementação fica no conjunto nomeado.**
Comando, depois da fatia 3: `git diff --name-only a33d1402a011928f96c543a0076a167466f15efb`
Esperado: só `docs/agentes/PREDELEG_BASE_VIVA_UNIFICACAO_PRE_REGISTRO_2026-12-02.md`, `test_predeleg_guard_contract.py`, `tools/agente/merge_tree_comum.sh`, `tools/agente/base_viva.sh`, `tools/agente/predeleg.sh`, `tools/agente/replay/predeleg.sh`.
Depois da fatia 4, o conjunto ganha apenas `tools/agente/README.md`.

**C10. O README da fatia 4 registra a divisão e não reescreve a frase dos 25 casos.**
Comando, antes da fatia 4: `sha256sum tools/agente/README.md`
Esperado até lá: `80c6b2f8f79b30af12c2170f8cbe33499a6ba7102e0d735682465c33790a3948`.
Comando, na fatia 4: `grep -n -E 'merge_tree_comum|0/9/3|0/2/3|shim' tools/agente/README.md`; `grep -n '11 originais' tools/agente/README.md`
Esperado: o README nomeia a biblioteca, o shim, os rc 0/9/3 do `base_viva.sh` e os rc 0/2/3 do `predeleg.sh`, e diz que esses conjuntos não foram unificados. A frase que contém `11 originais` permanece. A linha 7 continua descrevendo o `predeleg.sh` como 0, 2 e 3.

## 7. Critérios N1–N11

O que não muda. Valem neste commit e nas fatias seguintes. Comando comum de byte: `sha256sum` no path, comparado ao hash desta seção. `git diff --diff-filter=M` vazio para o path.

**N1. Os rc de cada script.**
Comando: os da seção 4.
Esperado: `base_viva.sh` continua 0 na mescla limpa, 9 em conflito (código, só `.md`, ou os dois), 3 com ref ausente ou sem `origin/main` no default. `predeleg.sh` continua 0 na mescla limpa e no conflito só de `.md` (com AVISO), 2 no conflito com arquivo que não termina em `.md`, 3 com hash inexistente. Permanecem também o rc 1 sem argumento e o rc 128 fora de um repositório sem `R`. Nenhum desses casos troca de número entre os dois scripts: onde a seção 4 mostra 2 e 9, ou 0 e 9, continua assim.

**N2. A saída textual atual.**
Comando: os da seção 4, mais `grep -n 'AVISO: conflito so em docs de handoff' tools/agente/predeleg.sh` e `grep -n 'PARAR: conflito de codigo previsto' tools/agente/predeleg.sh`.
Esperado: as strings da seção 4. A linha do AVISO continua com `$(echo $files)` e o `$files` sem aspas. A linha do PARAR continua com `$code` entre aspas. O `base_viva` continua mandando `SHA ausente` para stderr e o texto de conflito para stdout. O `predeleg` continua mandando `PARAR: hash inexistente` para stdout e deixando o `fatal` do `cat-file` no stderr.

**N3. O caso de replay existente.**
Comando: `sha256sum tools/agente/replay/casos.tsv tools/agente/replay/run_replay.sh test_agent_replay_contract.py`; as quatro linhas `pre` de `casos.tsv`; `sed -n '141,144p' test_agent_replay_contract.py`
Esperado: hashes `1383edb3d924a245e68c1b2d584bfe4651f3c909e95cf2a97ecdde0bc31960e6`, `cd99f44b53848891a057ea714321e38dc8270bfc52bfc5bdb758dbf122ff0eb4` e `9915064907c845052e8d71a2af9c0aa0359d8c4927fa8e30b04fc0f78beb499e`. As quatro linhas `pre` e as linhas 141–144 do teste permanecem as citadas na seção 3.3. O C6 é a execução.

**N4. Workflows.**
Comando: `sha256sum .github/workflows/nexus-contract-gate.yml`; `git diff --name-only a33d1402a011928f96c543a0076a167466f15efb -- .github`
Esperado: SHA-256 `68a7bbc6c873090984cf69b55fd860253e0e3f224fd036b12f0f3f7191c347bf`. O diff de `.github` é vazio em todas as fatias.

**N5. Timeouts.**
Comando: `grep -n 'timeout-minutes:' .github/workflows/nexus-contract-gate.yml`
Esperado, nestas linhas: 19 → 20; 287 → 10; 320 → 20; 361 → 5; 390 → 5. Nenhuma outra linha `timeout-minutes`.

**N6. Pisos de cobertura.**
Comando: `grep -n 'fail-under' .github/workflows/nexus-contract-gate.yml`
Esperado: as sete linhas 98–104 da seção 3.5, com os mesmos includes e os mesmos números (0, 90, 90, 90, 70, 62, 90).

**N7. `tools/targeted_mutation.py`.**
Comando: `sha256sum tools/targeted_mutation.py`
Esperado: `e31ffbb2a97dc16a72cfe567c8f3a311504de2508303fa76ffdbd059c39a7f3c`.

**N8. `tools/cognitivo_mutation.py`.**
Comando: `sha256sum tools/cognitivo_mutation.py`
Esperado: `756914432b18e953815ef26f662bd22425d879862d88868037478894881cbe5a`.

**N9. Os `test_*.py` que já existem.**
Comando: `git diff --diff-filter=M --name-only a33d1402a011928f96c543a0076a167466f15efb -- 'test_*.py'`
Esperado: saída vazia em todas as fatias. O único teste novo admitido é `test_predeleg_guard_contract.py`, e só a partir da fatia 2. Neste commit a lista de `test_*.py` adicionados também é vazia.

**N10. `CONTINUATION.md`.**
Comando: `sha256sum CONTINUATION.md`
Esperado: `57d7ba0672610bab298f2aae906276198c7aa745a6021700f1a2e5001aaed437`.

**N11. `CLAIMS.yaml` com `claims: []`, e os arquivos de Axis.**
Comando: `sha256sum docs/agentes/CLAIMS.yaml`; `grep -n '^claims:' docs/agentes/CLAIMS.yaml`; `sha256sum tools/agente/validar_registro.py test_agent_registry_contract.py test_agent_replay_contract.py tools/targeted_mutation.py CONTINUATION.md docs/agentes/REGISTRO_AGENTES.yaml docs/agentes/versoes/3.4.2/8f03762d2a2d128eea955597f1b55210e387c08385bdc5544514ea2f39701b5d.md docs/agentes/INSTRUCOES_AGENTE_NEXUS_v3.md`
Esperado: `CLAIMS.yaml` permanece `365170142d3bd394692694e940a6a980bc2eb89bef926010eed3fbf0ab9a685f` e a linha `claims:` é `claims: []`. Os outros hashes permanecem os da seção 3.5 e o das instruções `8f03762d2a2d128eea955597f1b55210e387c08385bdc5544514ea2f39701b5d` nos dois paths. `test_agent_replay_contract.py` entra nesta lista porque `CI_GATE_PARALELO.md` linha 24 o atribui ao Axis; o hash é o do N3.

## 8. Plano das quatro fatias

Fatia 1, este commit: somente este documento. Sem biblioteca, sem teste novo, sem README, sem RED, sem GREEN.

Fatia 2: adiciona `test_predeleg_guard_contract.py` com os métodos do C8. Não edita teste existente. Não adiciona a biblioteca. O `unittest` desse arquivo sai diferente de 0, e o `cmp` dos dois `predeleg.sh` ainda sai 0. Se o teste já passar, a fatia não cumpre o C8.

Fatia 3, GREEN mínimo: cria `tools/agente/merge_tree_comum.sh` e transforma os dois scripts em wrappers e o `replay/predeleg.sh` em shim, no desenho da seção 5. O teste novo passa. C4–C7 continuam passando. Não edita README, workflow, `CONTINUATION.md`, `CLAIMS.yaml`, os dois scripts de mutação, nem teste já existente.

Fatia 4: edita só `tools/agente/README.md`, no recorte do C10.

Cada fatia futura é outro commit. Este texto não as executa. Intenção, não implementação.

## 9. Previsão da fatia 2

Hipótese, escrita antes de existir o arquivo de teste. Não foi rodada.

No commit que só adiciona `test_predeleg_guard_contract.py` sobre este pré-registro, `python3 -m unittest test_predeleg_guard_contract.py` sai diferente de 0. A causa prevista são os três métodos estruturais (`test_library_is_only_merge_tree_call_site`, `test_library_sets_no_shell_option_and_prints_no_banner`, `test_replay_shim_execs_canonical_and_is_not_byte_copy`), porque a biblioteca está ausente e os dois `predeleg.sh` ainda são o mesmo blob. Os métodos de comportamento, se implementados como a seção 4.2, passariam sozinhos em `a33d140`. Não fixo um número de falhas: o arquivo ainda não foi escrito. Qualquer contagem futura que precise mudar um critério desta página é errata, não ajuste silencioso.

## 10. Inconsistências e riscos

1. A cópia byte-idêntica é o drift que o shim existe para fechar. Hoje `cmp` sai 0, então o drift ainda não aconteceu. O runner chama a cópia (linha 29), não o canônico. Um conserto que altere só `tools/agente/predeleg.sh` deixa o replay no arquivo velho.
2. O replay descarta stdout e stderr. Uma mudança de texto com o mesmo rc passa nos 33 casos. O C4 e o teste novo é que seguram o texto. O `base_viva.sh` nem está na tabela: o replay não o vê. Quem o vê hoje é `test_base_viva_guard_contract.py`.
3. Os mesmos SHAs dão rc diferentes nos dois scripts (seção 4.1). Um classificador compartilhado que escolha um número só quebra o C4.
4. Flags que não podem virar uma só: `--no-messages` só no `predeleg`; `2>&1` só no `base_viva`; `head -20` e corte na linha em branco só no `base_viva`; filtro `.md` só no `predeleg`; `set -e` só no `predeleg`; `R` default `.` num e `rev-parse` no outro; argumentos opcionais num e obrigatórios no outro. A inferência da seção 3.4 (nomes iguais com ou sem `--no-messages` nesta amostra) não autoriza apagar a flag.
5. Se a biblioteca, ao ser sourced, executar `set -e`, o `base_viva.sh` deixa de guardar o rc 1 do merge-tree na atribuição e pode sair 1 em vez de 9. Por isso o C2 proíbe `set` na biblioteca.
6. O `predeleg.sh` tem rc 1 e rc 128 fora do cartaz 0/2/3. "Manter 0/2/3" não significa reescrever esses dois para 3. O N1 os congela.
7. A linha 10 expande glob no diretório corrente (`*.md` puxou `keep.md`). Colocar aspas em `$files` mudaria essa saída. O N2 proíbe esse "conserto" nesta unificação.
8. O README diz 25 casos; `run_replay.sh` executou 33. Fato anterior a este desenho. A fatia 4 não aproveita para corrigir a frase (C10). O README também não documenta `base_viva.sh`; a fatia 4 passa a documentar, sem mudar os rc.
9. O comentário de `claims_contrato.sh` e o aviso "um claim derruba o CI" não batem com o regex neste checkout: 0 testes casam. A L-013 descreve asserts que, pelos nomes atuais e pelos comentários nas linhas 735–736 e 120, foram substituídos por `validate` com lista não necessariamente vazia. Não verifiquei a suíte com um claim inserido. Este commit não insere claim e não edita teste.
10. O `predeleg.sh` usa pipe dentro de substituição nas linhas 7–8. O rc que decide é o `exit` explícito, e o `grep` tem `|| true`. A biblioteca não pode colocar o `merge-tree` num pipe e ficar com o rc do último estágio. O C2/C3 exigem que o rc devolvido seja o do `merge-tree`.
11. O shim troca o pathname da mensagem `unbound variable` da cópia (seção 5). Tratar isso como "texto idêntico em todo caso" faria o C3 inalcançável. A exceção está nomeada para não ser alargada.
12. `merge-tree --write-tree` grava um objeto árvore. As sondas históricas usaram `/tmp/nexus-probe`. O `unittest` do `base_viva` e o `run_replay.sh` rodaram no clone Nexus e podem ter deixado objetos inalcançáveis no object store. `git status --short` depois disso estava vazio. Não é mudança de arquivo rastreado.

## 11. Não verificado nesta fatia

- Fatia 2 e fatia 3: o teste novo não foi escrito e a biblioteca não foi escrita. A previsão da seção 9 é hipótese.
- Checkout `--depth 1` do futuro teste.
- Python 3.11. Os `unittest` da seção 4.3 rodaram em 3.12.3.
- Suíte completa, `ruff`, cobertura, `targeted_mutation.py`, `cognitivo_mutation.py`, Bandit, `reality_audit.py`. Não rodei esses gates. O N7 e o N8 fixam o byte dos scripts; não fixam o placar de uma execução nova.
- `git fetch` das refs de PR. A lista da seção 2 é a API e o `gh`.
- `CLAIMS.yaml` nos heads #229–#232, além do que a lista de arquivos da API permite inferir (nenhum deles é esse path).
- Um claim temporário contra a suíte atual.
- `merge-tree` com rc diferente de 0 e de 1.
- Nome de arquivo com espaço, no `$files` sem aspas.
- CI hospedado.
- Se o glob `docs/agentes/**` do Axis deve impedir este path novo. A tensão está na seção 1; a decisão usada está declarada, não confirmada por um aceite novo do Axis.

## 12. SHA-256 do corpo

Um arquivo não contém o SHA-256 dos próprios bytes integrais: gravar o hash muda o hash. A última linha deste arquivo, `sha256_corpo`, é o SHA-256 de todos os bytes anteriores a ela, incluindo a quebra de linha que a precede. O token também aparece no comando abaixo, por isso a conta usa a última ocorrência, a que começa na coluna zero. O SHA-256 integral, o de `sha256sum` sobre o arquivo completo, é outro número e fica no relatório da corrida que gravou o arquivo.

```sh
python3 -c 'from pathlib import Path; p=Path("docs/agentes/PREDELEG_BASE_VIVA_UNIFICACAO_PRE_REGISTRO_2026-12-02.md"); t=p.read_bytes(); i=t.rindex(b"\nsha256_corpo: "); print(__import__("hashlib").sha256(t[:i+1]).hexdigest())'
```

O resultado desse comando é o hex da última linha.

sha256_corpo: df71fc8c94997cf51cac1f559d84c0dbd33e02b3b4ffda944dd119d1833b266c
