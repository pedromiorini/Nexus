# Pré-registro — guarda `pins_teste.sh`

Status: pré-registro. Este arquivo não cria `tools/agente/pins_teste.sh`, não edita `tools/agente/replay/run_replay.sh`, não edita `tools/agente/replay/casos.tsv`, não edita `tools/agente/README.md`, não cria teste e não altera produção. Não é RED e não é GREEN.

Base: `61e4cc8477aabaeca30e1f4c5868f5333b52919c` (`main` local no momento da escrita; HEAD destacado nesse commit).
Data da medição: 2026-12-02.
Ambiente da medição: Python 3.12.3, bash 5.2.21, git 2.43.0, sha256sum (GNU coreutils) 9.4. O CI do contrato usa Python 3.11. A guarda proposta é shell. O único `unittest` executado aqui foi `test_n9_existing_tests_are_not_edited`.

A proposta anexada a esta corrida (script, critérios, resultado, cinco linhas e dois diffs) foi medida na `main` `a33d140` em 2026-11-26. Aqui ela é dado de partida. Os números abaixo foram lidos ou executados de novo nesta base.

Vocabulário: Fato é o que foi lido ou executado. Inferência é conclusão a partir disso. Hipótese é o que a corrida RED+GREEN ainda não rodou no git do repositório. Não verificado está na seção 11.

## 0. O que este commit é

Um arquivo novo. Nenhum arquivo já rastreado muda. Não há push e não há PR nesta corrida. `docs/agentes/CLAIMS.yaml` não é editado. `CONTINUATION.md` não é editado. Nenhum `test_*.py` é editado. A versão executada da guarda ficou em `/tmp/pins_teste_proposto.sh` e não entra no commit.

Contagem congelada da tabela: os 33 casos atuais mais N=5, total 38. Os três comportamentos dos ajustes 1 e 2 são casos do teste novo, não linhas novas de `casos.tsv`. A frase do README que hoje diz 33 passa a dizer 38.

## 1. Precedência e tensões

A Constituição (`NEXUS_CONSTITUTION.md`, SHA-256 `ade4e8964d67b6e451b7cb5c32d76adeeb8f4781d1de21236886d198b8512f59`) prevalece. As instruções v3.4.2 lidas são o artefato `8f03762d2a2d128eea955597f1b55210e387c08385bdc5544514ea2f39701b5d`, igual no anexo desta corrida, em `docs/agentes/INSTRUCOES_AGENTE_NEXUS_v3.md` e em `docs/agentes/versoes/3.4.2/8f03762d2a2d128eea955597f1b55210e387c08385bdc5544514ea2f39701b5d.md`. `cmp` do ponto de entrada com o artefato saiu 0.

Tensões, sem resolvê-las por edição:

- A regra 7 da Constituição pede registro de resultado com data, commit, comando e interpretação. A §11.3 pede uma seção em `CONTINUATION.md`. O N6 deste pré-registro deixa `CONTINUATION.md` intocado. O registro desta fatia é este arquivo.
- A §9C.1 pede declaração no registro antes do primeiro PR. A §9C.2 pede um claim. Não há PR nesta corrida. Este commit não edita `REGISTRO_AGENTES.yaml` nem `CLAIMS.yaml`.
- O glob `docs/agentes/**` está no escopo do `grok-bot` e no escopo do `axis` (`docs/agentes/REGISTRO_AGENTES.yaml`). Este arquivo é um path novo dentro desse glob. Os blobs já listados no N7 permanecem os desta base. A leitura usada aqui é a do pré-registro `docs/agentes/PREDELEG_BASE_VIVA_UNIFICACAO_PRE_REGISTRO_2026-12-02.md`, seção 1: "não mudar arquivos de Axis" fixa esses blobs e não proíbe o path novo, porque o entregável é este documento e os pré-registros de guarda já vivem em `docs/agentes/`. Se a leitura estrita do glob for a desejada, este path é a tensão a decidir. Esta corrida não traz um aceite novo do Axis.
- O pedido de planejar o README 33→38 e o pedido de casos novos para os ajustes 1 e 2 puxam a contagem para lados diferentes. A decisão congelada está na seção 0: a tabela fica em 38; os ajustes 1 e 2 ficam no teste novo, porque o replay descarta stdout e um DIR fora de git não é um worktree. A seção 6 registra a alternativa de mais duas linhas e por que ela não foi a escolha.

## 2. PRs abertos

Fato, em 2026-12-02. `gh pr list --state open --limit 100 --json number,title,headRefName,baseRefName,isDraft,files` devolveu `[]`. `gh repo view` aponta `pedromiorini/Nexus`. `gh api "search/issues?q=repo:pedromiorini/Nexus+is:pr+is:open&per_page=5" --jq .total_count` devolveu `0`. Não há arquivo de PR aberto para sobrepor. Não li `CLAIMS.yaml` de head de PR: a lista de abertos está vazia. Não foi feito `git fetch` de `refs/pull/*/head`.

`docs/agentes/CLAIMS.yaml` nesta base tem um claim ativo, não uma lista vazia:

- agente: `grok-bot`
- tarefa: `generate_prediction e precision_weighting recusam nível, contexto e peso inválidos`
- arquivos: `core/cognitivo/predictive_coding.py`, `test_predictive_level_weight_contract.py`, `tools/cognitivo_mutation.py`, `CONTINUATION.md`, `AUDIT_REALITY_REPORT.md`, `audit_reality.json`
- `expira_em`: `2026-12-04T18:00:00+00:00`

Nenhum desses paths é este arquivo, nem `tools/agente/pins_teste.sh`, nem `tools/agente/replay/run_replay.sh`, nem `tools/agente/replay/casos.tsv`, nem `tools/agente/README.md`, nem `test_pins_teste_contract.py`. O N4 proíbe editar `tools/cognitivo_mutation.py`, que está no claim.

`bash tools/agente/claims_contrato.sh .` nesta base, antes deste arquivo: rc 0, stdout `OK: 1 claim(s) ativo(s), nenhum contrato de lista vazia`, stderr vazio. O regex do guarda (linhas 187–192 de `tools/agente/claims_contrato.sh`) não casa com `test_*.py` neste checkout. `test_agent_instruction_versions_contract.py` linha 45 grava a string `claims: []` via `write_text`; isso não é o `assert` que o regex procura.

## 3. Fatos lidos no código

### 3.1 Motivo, de novo nesta base

`1afe7f9e49a71c372652763ccef4d8c2cb36d89c` é `fix: validar claims ativos nos contratos que exigiam lista vazia (#225)`, 2026-11-26. O diff em `test_episodic_b2b_open_current_contract.py` troca dois valores de `EXISTING_TEST_SHA256`: `test_agent_pr79_composition_contract.py` de `4ed7fd83d72072325e952b7f171042d18f73525f580ee4c3fab21fdae57607b2` para `a846c141e4ec7ade11d1eabe954f3605cdbd9405eb70cb06a9cf19a34ed56f8d`, e `test_router_episodic_memory_bridge_contract.py` de `42b9df0f2b6fd7b71fae43a1511ab4192cea16f3582ac687a80d90f500d77767` para `95800613c0d845de3012a31415b7f4ecf82b40480abef0405546899eb05e3f85`.

`d7ac1fdd53d0e2149770b8b06d71235ba36548f3` é `fix(counterfactual): fallback de tokens só com a mesma veto_key (S2 Pearl) (#227)`, 2026-11-26. O mesmo mapa troca `test_counterfactual_dox_contract.py` de `9249ff591787b53394d157348054e9f537849bd75616e8355a28757bc71f4e06` para `3a12a97b937220ce71a29f651d495f63da80379b1db0983293316704655188f8`.

Os dois commits editam o arquivo do N9. Não reabri o run de agente citado na proposta antiga (`bc-a0b4ebe4`, commit `a2f8cf6`). O digest `9249ff59…` medido no worktree de `01d9886` é o valor que a #227 substituiu.

`test_n9_existing_tests_are_not_edited` (linhas 486–491) percorre só as chaves de `EXISTING_TEST_SHA256` e compara `hashlib.sha256` dos bytes. São 147 chaves. `test_pins_teste_contract.py` não está entre elas. `test_agent_replay_contract.py` está, digest `9915064907c845052e8d71a2af9c0aa0359d8c4927fa8e30b04fc0f78beb499e`. `test_timeout_margin_contract.py` está, digest `dff35e6b44aedf32410280ebae2504163135e6719378c121d34d7aec0fc92db1`. Os dois batem com `sha256sum` nesta base. O comando `python3 -m unittest test_episodic_b2b_open_current_contract.EpisodicB2bOpenCurrentContractTests.test_n9_existing_tests_are_not_edited` saiu 0 (`Ran 1 test`, `OK`).

Inferência, a partir desse laço e dessa execução: um `test_*.py` novo não altera os digests das 147 chaves, então o N9 continua 0 se nenhum arquivo já listado mudar. Não criei o arquivo novo para repetir o teste.

Em `docs/agentes/LICOES_APRENDIDAS.md` nesta base, as linhas 173 e 187 nomeiam `test_n9_existing_tests_are_not_edited` como verificador da L-014 (checkout raso, objeto `31f0aa0` ausente). Não são uma lição de pin. A nota da L-013 na linha 169 é que fala em recalcular digest do N9. A proposta antiga apontava as linhas 173 e 187 da `a33d140` como a classe N9; nesta base essas linhas são a L-014. Há dois blocos com o título L-014 (linhas 171 e 185); o segundo está depois de uma cerca aberta na linha 184. Este pré-registro não edita isso.

### 3.2 `casos.tsv`, o runner e o shim

`tools/agente/replay/casos.tsv`: modo `100644`, blob `417082223ca36910514bce0a03242b78159686dc`, SHA-256 `1383edb3d924a245e68c1b2d584bfe4651f3c909e95cf2a97ecdde0bc31960e6`. O mesmo blob está em `a33d140`. Quatro colunas separadas por tab: `id`, `tipo`, `args`, `rc_esperado`. Linha vazia ou que começa com `#` não executa. Contagem de linhas com campos, fora de comentário: 33. Por tipo: `gh` 3, `res` 3, `merge` 1, `pre` 4, `tmo` 6, `claim` 16. Os 11 originais são 3 `gh` + 3 `res` + 1 `merge` + 4 `pre`.

`tools/agente/replay/run_replay.sh`: modo `100755`, blob `f1d4176d8405563cd2f67283856cd5f6ce5944ab`, SHA-256 `cd99f44b53848891a057ea714321e38dc8270bfc52bfc5bdb758dbf122ff0eb4`. O mesmo blob está em `a33d140`. `set -uo pipefail`, sem `-e`. Linha 24: `set -- $args` parte a terceira coluna em palavras, sem aspas. O `case` conhece `gh`, `res`, `merge`, `pre`, `tmo`, `drift` e `claim`. Não há braço `pin` e não há braço `base_viva`. O braço `*)` (linha 33) escreve `FALHOU $id tipo desconhecido: $tipo` em stderr, põe `fail=1` e dá `continue` antes do incremento de `executados` (linha 35).

`tools/agente/replay/predeleg.sh` nesta base não é mais a cópia do canônico que a proposta antiga viu em `a33d140`. É um shim de três linhas, modo `100755`, blob `f3ee0dc96d5304eaba6feacb27fec326b5c63e99`, SHA-256 `aaba777655ea0b3fe50d6bdacbe99ffa0eb21d8db3bfd73ea508975da850be3a`:

```bash
#!/usr/bin/env bash
# shim de replay: exec do canônico tools/agente/predeleg.sh. Não classifica conflito.
exec "$(cd "$(dirname "$0")/.." && pwd)/predeleg.sh" "$@"
```

O canônico `tools/agente/predeleg.sh` tem SHA-256 `9d23d83c47cd3aee8ca7a81e91f600287039c4faefc1927a493a5fd48f62b617`. O runner só chama o shim no braço `pre` (linha 29): `R=$R "$D/predeleg.sh" "$1" "$2"`. O tipo `pin` não passa pelo shim. Este pré-registro não muda o shim nem o canônico.

O README `tools/agente/README.md` tem SHA-256 `3291a91912fa07855708c792286a8d510ffcd18838b6597248cff44d58aecef3`. Ele mudou desde `a33d140` (lá a frase falava em 25 casos). Nesta base a linha 23 diz "tabela padrão de 33 casos (11 originais + 6 `tmo` da guarda de timeout + 16 `claim` da guarda de claims)". A linha 37 diz "continua só com `casos.tsv` (33 casos)".

### 3.3 O que o diff da proposta faz, refeito aqui

Os dois diffs anexos foram aplicados numa cópia temporária, não no repositório. A cópia começou com os bytes atuais de `run_replay.sh` e `casos.tsv`, commit local em `/tmp/pin-copy`. `git -C /tmp/pin-copy apply --check` saiu 0 nos dois diffs. O `git diff` depois do `git apply` reproduz o hunk anexado, inclusive `index f1d4176..6435f8a` e `index 4170822..0149ef6`. Isso acontece porque esses blobs não mudaram desde `a33d140`. A base defasada, para estes dois arquivos, não quebra o hunk. O README sim mudou; o plano 33→38 abaixo usa as linhas 23 e 37 desta base, não as da `a33d140`.

O hunk de `run_replay.sh` acrescenta uma linha antes do `*)`:

```bash
    pin) shas_ok "$1" && abre "$1" || continue; a=$1; shift; "$D/../pins_teste.sh" "$T/$id" "$@" >/dev/null 2>&1; rc=$?;;
```

`a=$1` não é lido. A linha fica assim porque é o hunk que o `git apply --check` aceitou. `$1` antes do `shift` é o SHA. O `shift` deixa em `"$@"` os caminhos. `shas_ok` e `abre` abrem um worktree destacado em `$T/$id`. A guarda recebe esse worktree como DIR. Stdout e stderr são descartados. Só o rc entra na comparação com a quarta coluna. SHA ausente ou worktree que não abre segue o caminho já existente de entrada inválida do runner (rc 4 do replay, caso contado). Não é o rc 3 da guarda.

O hunk de `casos.tsv` acrescenta, sem alterar as 33 linhas atuais:

```
# pins de teste (retro 2026-11-26): digest fixado no N9 nao previsto no pre-registro
P-origem-227	pin	01d9886 test_counterfactual_dox_contract.py	4
P-origem-225	pin	0187f87 test_agent_pr79_composition_contract.py	4
P-anterior-228	pin	d7ac1fd test_counterfactual_s2_fallback_veto_key_contract.py	0
P-anterior-227-prod	pin	01d9886 core/cognitivo/counterfactual.py	0
P-incompat-ausente	pin	01d9886 arquivo_inexistente.py	3
```

As três colunas de args são palavras sem espaço. Os SHAs curtos resolvem, nesta base, para `01d98868db455cf8f426a52fc5cdf95054c4392b`, `0187f871fe10395697af843b69d98c0b956c3fd2` e `d7ac1fdd53d0e2149770b8b06d71235ba36548f3`.

## 4. A guarda proposta, só em /tmp

Arquivo executado: `/tmp/pins_teste_proposto.sh`. 1460 bytes. SHA-256 `4b41387df3549da282ff5826bdf8f0ad76a1304ba1edfb35cba19681c23a47b5`. `bash -n` saiu 0. Não está no repositório. A corrida posterior copia estes bytes para `tools/agente/pins_teste.sh` com modo git `100755`. Outro byte falha o contrato.

O script antigo anexado, também só em `/tmp/pins_teste_antigo.sh`, é o que a seção 5 chama de antigo. Ele não tem a checagem de work tree, e o `git grep` que decide o rc varre a árvore inteira com stderr descartado.

```bash
#!/usr/bin/env bash
# Guarda pins_teste: onde o SHA-256 atual de cada arquivo esta fixado no repo.
# uso: pins_teste.sh DIR ARQ...
# saidas: 0 sem pin em test_*.py; 4 ha pin em test_*.py; 3 entrada invalida.
# Citacao em *.md ou sob docs/ imprime CITADO e nao altera o rc.
set -uo pipefail
dir=${1:-}
shift || true
if [[ ! -d $dir || $# -eq 0 ]]; then
  echo "uso: pins_teste.sh DIR ARQ..." >&2
  exit 3
fi
dentro=$(git -C "$dir" rev-parse --is-inside-work-tree 2>/dev/null) || dentro=nao
if [[ $dentro != true ]]; then
  echo "entrada invalida: DIR fora de repositorio git: $dir" >&2
  exit 3
fi
achou=0
for a in "$@"; do
  if [[ ! -f $dir/$a ]]; then
    echo "ausente: $a" >&2
    exit 3
  fi
  h=$(sha256sum -- "$dir/$a" | cut -d' ' -f1)
  pins=$(git -C "$dir" grep -nF -I -- "$h" -- ':(glob)**/test_*.py' ":(exclude)$a" 2>/dev/null | cut -d: -f1,2 || true)
  citados=$(git -C "$dir" grep -nF -I -- "$h" -- ':(glob)**/*.md' ':(glob)docs/**' ":(exclude)$a" ':(exclude,glob)**/test_*.py' 2>/dev/null | cut -d: -f1,2 || true)
  if [[ -n $pins ]]; then
    achou=1
    while IFS= read -r l; do
      [[ -z $l ]] && continue
      echo "PIN $a ($h) em $l"
    done <<< "$pins"
  fi
  if [[ -n $citados ]]; then
    while IFS= read -r l; do
      [[ -z $l ]] && continue
      echo "CITADO $a ($h) em $l"
    done <<< "$citados"
  fi
done
if [[ $achou -eq 1 ]]; then
  echo "Inclua a troca desses digests no pre-registro."
  exit 4
fi
echo "OK: sem pins"
exit 0
```

Regras congeladas:

- Ordem: diretório e pelo menos um ARQ; depois `git -C DIR rev-parse --is-inside-work-tree` tem de imprimir `true`; depois cada ARQ tem de ser arquivo. DIR que existe e não é work tree sai 3 antes de olhar se o arquivo existe.
- O rc olha só caminhos cujo basename casa `test_*.py`. `git ls-files ':(glob)**/test_*.py'` nesta base lista 167 caminhos, o mesmo número dos basenames `test_*.py`. O único fora da raiz é `tools/test_summary.py`. O pathspec `test_*.py` sem `**` não o alcança (`git grep` de uma linha desse arquivo com esse pathspec devolveu 0). O pathspec com `**` devolveu 1. Por isso a busca do rc usa `:(glob)**/test_*.py`.
- `*.md` em qualquer pasta, e qualquer arquivo sob `docs/`, saem com prefixo `CITADO` e não entram no rc. Um `test_*.py` sob `docs/` seria PIN, não CITADO: a busca de CITADO exclui `:(glob)**/test_*.py`.
- Um `.py` que não se chama `test_*.py` não é PIN e não é CITADO.
- `OK: sem pins` significa ausência de PIN em `test_*.py`. Pode haver linhas `CITADO` antes dessa frase.
- Não há `set -e`. `git grep` sem acerto sai 1; o `|| true` está dentro da substituição.
- `-I` ignora binário, para uma linha `Binary file` não virar PIN. Os casos medidos não dependem disso.
- `cut -d: -f1,2` assume path sem dois-pontos.

Limites medidos e não promovidos a critério:

- Repositório `git init` sem commit, com um arquivo presente: `rev-parse --is-inside-work-tree` imprime `true`, e a guarda sai 0 com `OK: sem pins`. O `git grep` não tem commit para achar pin.
- `git init --bare`: `rev-parse --is-inside-work-tree` imprime `false` e sai 0. A guarda trata qualquer coisa diferente de `true` como rc 3. Não rodei a guarda em cima do bare.
- DIR que é subdiretório de um work tree passa no `rev-parse`. O replay passa a raiz do worktree, não um subdiretório.

## 5. Casos confirmados

Cada bloco abaixo foi executado com `/tmp/pins_teste_proposto.sh`. O antigo está citado só onde o rc muda.

### 5.1 Origem, anterior e incompatível (entram na tabela; N=5)

Worktrees, criados e depois removidos:

```sh
git worktree add -q --detach /tmp/pin-wt-01d9886 01d98868db455cf8f426a52fc5cdf95054c4392b
git worktree add -q --detach /tmp/pin-wt-0187f87 0187f871fe10395697af843b69d98c0b956c3fd2
git worktree add -q --detach /tmp/pin-wt-d7ac1fd d7ac1fdd53d0e2149770b8b06d71235ba36548f3
```

`git -C` cada um `--is-inside-work-tree` imprimiu `true`.

`P-origem-227`. Comando: `/tmp/pins_teste_proposto.sh /tmp/pin-wt-01d9886 test_counterfactual_dox_contract.py`

rc 4. Stderr vazio. Stdout:

```
PIN test_counterfactual_dox_contract.py (9249ff591787b53394d157348054e9f537849bd75616e8355a28757bc71f4e06) em test_episodic_b2b_open_current_contract.py:41
Inclua a troca desses digests no pre-registro.
```

O antigo também saiu 4, com as mesmas duas linhas. Não houve `CITADO`.

`P-origem-225`. Comando: `/tmp/pins_teste_proposto.sh /tmp/pin-wt-0187f87 test_agent_pr79_composition_contract.py`

rc 4. Stderr vazio. Stdout:

```
PIN test_agent_pr79_composition_contract.py (4ed7fd83d72072325e952b7f171042d18f73525f580ee4c3fab21fdae57607b2) em test_episodic_b2b_open_current_contract.py:19
Inclua a troca desses digests no pre-registro.
```

O antigo também saiu 4, com as mesmas duas linhas. Não houve `CITADO`.

`P-anterior-228`. Comando: `/tmp/pins_teste_proposto.sh /tmp/pin-wt-d7ac1fd test_counterfactual_s2_fallback_veto_key_contract.py`

rc 0. Stderr vazio. Stdout: `OK: sem pins`. O antigo também saiu 0 com essa linha.

`P-anterior-227-prod`. Comando: `/tmp/pins_teste_proposto.sh /tmp/pin-wt-01d9886 core/cognitivo/counterfactual.py`

rc 0. Stderr vazio. Stdout: `OK: sem pins`. O antigo também saiu 0 com essa linha.

`P-incompat-ausente`. Comando: `/tmp/pins_teste_proposto.sh /tmp/pin-wt-01d9886 arquivo_inexistente.py`

rc 3. Stdout vazio. Stderr: `ausente: arquivo_inexistente.py`. O antigo também saiu 3 com essa linha.

Restringir a busca a `test_*.py` não mudou o rc desses cinco. Eles continuam 4, 4, 0, 0 e 3.

### 5.2 Ajuste 1 — DIR fora de git sai 3

`/tmp/pin-fora-git` contém `a.txt` e não é repositório. `git -C /tmp/pin-fora-git rev-parse --is-inside-work-tree` saiu 128, stdout vazio, stderr `fatal: not a git repository (or any of the parent directories): .git`.

Comando novo: `/tmp/pins_teste_proposto.sh /tmp/pin-fora-git a.txt`

rc 3. Stdout vazio. Stderr: `entrada invalida: DIR fora de repositorio git: /tmp/pin-fora-git`

Comando antigo, os mesmos argumentos: rc 0, stdout `OK: sem pins`, stderr vazio. É a falha silenciosa: o `git grep` falha, o stderr é descartado, `locs` fica vazio e o script imprime sucesso.

Ordem, medida à parte. `/tmp/pin-vazio-dir` não é git e não contém `a.txt`. O novo sai 3 com a mensagem de fora de git, não com `ausente`. O antigo sai 3 com `ausente: a.txt`. Os dois saem 3. O caso da tabela `P-incompat-ausente` continua `ausente`, porque o DIR dele é worktree.

### 5.3 Ajuste 2 — citação só em doc não decide o rc

Fixture `/tmp/pin-fx-doc`, `git init`, um commit, arquivo `alvo.txt` cujo SHA-256 é `024818896b9755728fed879b119f86dcd088011b825a94203516e1ad7ce7d080`. Esse hex está em `docs/nota.md`, `docs/nota.txt`, `leia.md` e `outro.py`. Não há `test_*.py`.

Comando novo: `/tmp/pins_teste_proposto.sh /tmp/pin-fx-doc alvo.txt`

rc 0. Stderr vazio. Stdout:

```
CITADO alvo.txt (024818896b9755728fed879b119f86dcd088011b825a94203516e1ad7ce7d080) em docs/nota.md:1
CITADO alvo.txt (024818896b9755728fed879b119f86dcd088011b825a94203516e1ad7ce7d080) em docs/nota.txt:1
CITADO alvo.txt (024818896b9755728fed879b119f86dcd088011b825a94203516e1ad7ce7d080) em leia.md:1
OK: sem pins
```

`outro.py` não aparece. `docs/nota.txt` aparece porque está sob `docs/`. `leia.md` aparece porque é `*.md` na raiz.

Comando antigo, os mesmos argumentos: rc 4, e as quatro linhas (os três docs e `outro.py`) com prefixo `PIN`, mais a frase do digest. É o falso positivo.

Fixture `/tmp/pin-fx`, o mesmo `alvo.txt` e o mesmo hex, mais `nested/test_dentro.py` e `test_pin_contract.py`.

Comando novo: `/tmp/pins_teste_proposto.sh /tmp/pin-fx alvo.txt`

rc 4. Stderr vazio. Stdout:

```
PIN alvo.txt (024818896b9755728fed879b119f86dcd088011b825a94203516e1ad7ce7d080) em nested/test_dentro.py:1
PIN alvo.txt (024818896b9755728fed879b119f86dcd088011b825a94203516e1ad7ce7d080) em test_pin_contract.py:1
CITADO alvo.txt (024818896b9755728fed879b119f86dcd088011b825a94203516e1ad7ce7d080) em docs/nota.md:1
CITADO alvo.txt (024818896b9755728fed879b119f86dcd088011b825a94203516e1ad7ce7d080) em docs/nota.txt:1
CITADO alvo.txt (024818896b9755728fed879b119f86dcd088011b825a94203516e1ad7ce7d080) em leia.md:1
Inclua a troca desses digests no pre-registro.
```

O `test_*.py` aninhado conta como PIN. As linhas `CITADO` não mudam o rc 4. O antigo também saiu 4, com `outro.py` no meio das linhas `PIN`.

### 5.4 Os três arquivos que o GREEN vai editar, e dois testes que ele não pode editar

Comandos com DIR = `/agent/repos/Nexus`, antes deste arquivo existir no índice. `git grep` não vê arquivo não rastreado.

`run_replay.sh`, hash `cd99f44b53848891a057ea714321e38dc8270bfc52bfc5bdb758dbf122ff0eb4`. Novo: rc 0. Antigo: rc 4. Stdout novo:

```
CITADO tools/agente/replay/run_replay.sh (cd99f44b53848891a057ea714321e38dc8270bfc52bfc5bdb758dbf122ff0eb4) em docs/agentes/PREDELEG_BASE_VIVA_UNIFICACAO_PRE_REGISTRO_2026-12-02.md:78
CITADO tools/agente/replay/run_replay.sh (cd99f44b53848891a057ea714321e38dc8270bfc52bfc5bdb758dbf122ff0eb4) em docs/agentes/PREDELEG_BASE_VIVA_UNIFICACAO_PRE_REGISTRO_2026-12-02.md:239
CITADO tools/agente/replay/run_replay.sh (cd99f44b53848891a057ea714321e38dc8270bfc52bfc5bdb758dbf122ff0eb4) em docs/agentes/PREDELEG_BASE_VIVA_UNIFICACAO_PRE_REGISTRO_2026-12-02.md:297
CITADO tools/agente/replay/run_replay.sh (cd99f44b53848891a057ea714321e38dc8270bfc52bfc5bdb758dbf122ff0eb4) em docs/agentes/TIMEOUT_MARGIN_DIGITO_ARABE_PRE_REGISTRO_2026-12-02.md:228
OK: sem pins
```

`casos.tsv`, hash `1383edb3d924a245e68c1b2d584bfe4651f3c909e95cf2a97ecdde0bc31960e6`. Novo: rc 0. Antigo: rc 4. Stdout novo:

```
CITADO tools/agente/replay/casos.tsv (1383edb3d924a245e68c1b2d584bfe4651f3c909e95cf2a97ecdde0bc31960e6) em docs/agentes/PREDELEG_BASE_VIVA_UNIFICACAO_PRE_REGISTRO_2026-12-02.md:89
CITADO tools/agente/replay/casos.tsv (1383edb3d924a245e68c1b2d584bfe4651f3c909e95cf2a97ecdde0bc31960e6) em docs/agentes/PREDELEG_BASE_VIVA_UNIFICACAO_PRE_REGISTRO_2026-12-02.md:239
CITADO tools/agente/replay/casos.tsv (1383edb3d924a245e68c1b2d584bfe4651f3c909e95cf2a97ecdde0bc31960e6) em docs/agentes/PREDELEG_BASE_VIVA_UNIFICACAO_PRE_REGISTRO_2026-12-02.md:297
CITADO tools/agente/replay/casos.tsv (1383edb3d924a245e68c1b2d584bfe4651f3c909e95cf2a97ecdde0bc31960e6) em docs/agentes/TIMEOUT_MARGIN_DIGITO_ARABE_PRE_REGISTRO_2026-12-02.md:153
OK: sem pins
```

`README`, hash `3291a91912fa07855708c792286a8d510ffcd18838b6597248cff44d58aecef3`. Novo: rc 0. Antigo: rc 4. Stdout novo:

```
CITADO tools/agente/README.md (3291a91912fa07855708c792286a8d510ffcd18838b6597248cff44d58aecef3) em docs/agentes/TIMEOUT_MARGIN_DIGITO_ARABE_PRE_REGISTRO_2026-12-02.md:222
OK: sem pins
```

Nenhum dos três tem PIN em `test_*.py`. Editar esses três arquivos na corrida posterior não pede troca de digest no N9. As citações são documentação. Este arquivo repete os três hexadecimais. Depois que ele estiver rastreado, a mesma busca ganha linhas `CITADO` a mais, neste path. O rc permanece 0. Não fixo o número da linha deste arquivo como critério.

`test_agent_replay_contract.py`. Novo: rc 4. Stdout:

```
PIN test_agent_replay_contract.py (9915064907c845052e8d71a2af9c0aa0359d8c4927fa8e30b04fc0f78beb499e) em test_episodic_b2b_open_current_contract.py:21
CITADO test_agent_replay_contract.py (9915064907c845052e8d71a2af9c0aa0359d8c4927fa8e30b04fc0f78beb499e) em docs/agentes/PREDELEG_BASE_VIVA_UNIFICACAO_PRE_REGISTRO_2026-12-02.md:91
CITADO test_agent_replay_contract.py (9915064907c845052e8d71a2af9c0aa0359d8c4927fa8e30b04fc0f78beb499e) em docs/agentes/PREDELEG_BASE_VIVA_UNIFICACAO_PRE_REGISTRO_2026-12-02.md:243
CITADO test_agent_replay_contract.py (9915064907c845052e8d71a2af9c0aa0359d8c4927fa8e30b04fc0f78beb499e) em docs/agentes/PREDELEG_BASE_VIVA_UNIFICACAO_PRE_REGISTRO_2026-12-02.md:297
CITADO test_agent_replay_contract.py (9915064907c845052e8d71a2af9c0aa0359d8c4927fa8e30b04fc0f78beb499e) em docs/agentes/TIMEOUT_MARGIN_DIGITO_ARABE_PRE_REGISTRO_2026-12-02.md:212
Inclua a troca desses digests no pre-registro.
```

`test_timeout_margin_contract.py`. Novo: rc 4. O PIN é `test_episodic_b2b_open_current_contract.py:147`. Há quatro linhas `CITADO` em `docs/agentes/TIMEOUT_MARGIN_DIGITO_ARABE_PRE_REGISTRO_2026-12-02.md` (56, 158, 170, 219). A frase do digest fecha o stdout.

Esses dois testes existentes não podem ser editados. O `CITADO` não autoriza a edição: o PIN no N9 continua rc 4.

### 5.5 RED do runner atual, e os 38 na cópia

Runner atual, sem o braço `pin`. Tabela de uma linha `P-origem-227`:

```sh
bash tools/agente/replay/run_replay.sh /tmp/pin-red-so.tsv
```

rc 1. Stdout: `Executados: 0`. Stderr:

```
FALHOU P-origem-227 tipo desconhecido: pin
FALHOU: nenhum caso de replay executado
```

Tabela com um `gh` que passa e depois a mesma linha `pin`: rc 1. Stdout `PASSOU controle rc=0` e `Executados: 1`. Stderr só `FALHOU P-origem-227 tipo desconhecido: pin`. O caso `pin` não incrementou `Executados`.

Cópia em `/tmp/pin-harness`: árvore `tools/agente` copiada desta base, os dois diffs aplicados, `/tmp/pins_teste_proposto.sh` copiado para `tools/agente/pins_teste.sh` com bit de execução. O runner da cópia foi chamado com cwd neste repositório, para o `git rev-parse --show-toplevel` continuar sendo o Nexus:

```sh
bash /tmp/pin-harness/tools/agente/replay/run_replay.sh /tmp/pin-harness/tools/agente/replay/casos.tsv
```

rc 0. Stderr vazio. `Executados: 38`. 38 linhas `PASSOU`, nenhuma `FALHOU`. As cinco novas:

```
PASSOU P-origem-227 rc=4
PASSOU P-origem-225 rc=4
PASSOU P-anterior-228 rc=0
PASSOU P-anterior-227-prod rc=0
PASSOU P-incompat-ausente rc=3
```

O replay não mostra `PIN` nem `CITADO`: o braço descarta stdout. A cópia não é o commit. A hipótese de que o mesmo rc aparece quando os arquivos estiverem no git fica para a corrida posterior. Os worktrees dessa corrida foram removidos; `git worktree list` voltou a mostrar só este checkout, e `git status --porcelain` ficou vazio.

## 6. Contagem e README

N = 5 linhas de caso. 33 + 5 = 38. O comentário não conta.

Os ajustes não entram em N:

- Fora de git não cabe numa linha cujo primeiro argumento é um SHA: `abre` cria um worktree, e worktree passa no `rev-parse`. Uma linha com caminho absoluto inexistente sairia 3 pelo teste de diretório, que o script antigo já faz, e não distinguiria o ajuste 1.
- Hash só em doc e hash em `test_*.py` precisam do texto `CITADO` e `PIN`. O replay descarta esse texto. Um caso de tabela com rc 0 não separa "sem pin" de "CITADO impresso". O teste novo lê stdout.

Alternativa não escolhida: acrescentar duas linhas `pin` em `61e4cc8` (`casos.tsv` esperado 0, `test_agent_replay_contract.py` esperado 4). A tabela iria a 40, e a frase 33→38 ficaria falsa. O rc 0 dessa linha também não provaria o prefixo `CITADO`.

README, na corrida posterior, três edições e nada mais:

1. Nova linha na tabela, imediatamente depois da linha de `claims_contrato.sh`:

```
| `pins_teste.sh DIR ARQ...` | Antes de editar um arquivo já rastreado: lista onde o SHA-256 atual está fixado | 0 sem pin em `test_*.py`; citações em `*.md` ou sob `docs/` saem com o prefixo `CITADO` e não mudam o rc; 4 há pin em `test_*.py`; 3 entrada inválida |
```

Essa linha desloca o que hoje são as linhas 23 e 37. O alvo não é o número da linha depois da inserção. O alvo são as duas frases.

2. A frase que hoje é a linha 23 passa a ser:

```
O runner deve manter modo Git `100755`: `tools/agente/replay/run_replay.sh` funciona diretamente, sem prefixo `bash`. A regressão de execução direta usa a tabela padrão de 38 casos (11 originais + 6 `tmo` da guarda de timeout + 16 `claim` da guarda de claims + 5 `pin` da guarda de pins) e não altera permissões para mascarar falhas. Os 11 originais são 3 `gh`, 3 `res`, 1 `merge` e 4 `pre`. Os 16 `claim` são 8 do bloco de 2026-11-18 e 8 do bloco de 2026-11-19. Os 5 `pin` são 2 de origem (rc 4), 2 anteriores (rc 0) e 1 incompatível (rc 3).
```

3. Na frase que hoje é a linha 37, `casos.tsv` (33 casos) passa a `casos.tsv` (38 casos). O resto da frase fica.

## 7. Critérios C e N

C, o que a corrida posterior tem de mostrar:

- C1. `P-origem-227` e `P-origem-225` saem 4, com os PIN da seção 5.1.
- C2. `P-anterior-228` e `P-anterior-227-prod` saem 0, stdout `OK: sem pins`.
- C3. `P-incompat-ausente` sai 3, stderr `ausente: arquivo_inexistente.py`, stdout vazio.
- C4. `bash tools/agente/replay/run_replay.sh` no commit GREEN: `Executados: 38`, rc 0, as cinco linhas `PASSOU` da seção 5.5, e as 33 linhas antigas continuam `PASSOU` com o rc que já têm.
- C5. DIR fora de git, com o arquivo presente: rc 3, stderr com `fora de repositorio git`, stdout vazio. O script antigo, no mesmo DIR, sai 0.
- C6. Hash só em `*.md` ou sob `docs/`: rc 0, pelo menos uma linha `CITADO`, a frase `OK: sem pins`, nenhuma linha `PIN`. Um `.py` que não é `test_*.py` não aparece. Hash em `test_*.py`, inclusive em subdiretório: rc 4, linha `PIN`, e se houver doc a linha `CITADO` não muda o rc.
- C7. O README fica como a seção 6. As frases dos 33 casos passam a 38.
- C8. `test_n9_existing_tests_are_not_edited` continua 0. Nenhum digest das 147 chaves muda.
- C9. O `sed` da seção 8, na tabela de 38, faz o replay sair diferente de 0.

N, o que não pode mudar:

- N1. As 33 linhas executáveis atuais de `casos.tsv`, byte a byte. Só se acrescenta o comentário e as cinco linhas da seção 3.3.
- N2. Nenhum `test_*.py` já rastreado. Em particular `test_agent_replay_contract.py` permanece `9915064907c845052e8d71a2af9c0aa0359d8c4927fa8e30b04fc0f78beb499e` e `test_timeout_margin_contract.py` permanece `dff35e6b44aedf32410280ebae2504163135e6719378c121d34d7aec0fc92db1`. O teste novo tem nome novo: `test_pins_teste_contract.py`.
- N3. `tools/targeted_mutation.py` permanece `e31ffbb2a97dc16a72cfe567c8f3a311504de2508303fa76ffdbd059c39a7f3c`.
- N4. `tools/cognitivo_mutation.py` permanece `3cfe529c51b87757ec48870c73be4036f7485892d8f4001765e8a0832b41372b`. Está no claim do `grok-bot`.
- N5. `.github/workflows/nexus-contract-gate.yml` permanece `68a7bbc6c873090984cf69b55fd860253e0e3f224fd036b12f0f3f7191c347bf`. Timeouts lidos: `contract-gate` linha 19, 20 minutos; `python-compatibility` linha 287, 10 minutos; `cognitivo-mutation` linha 320, 20 minutos; `agent-guard-replay` linha 361, 5 minutos; `state-manifest` linha 390, 5 minutos. Pisos lidos: linha 98 `--fail-under=0`; linhas 99–101, 90 para `deferred_task_queue.py`, `vram_defense_guard.py` e `temporal_facts.py`; linha 102, 70 para `vita/nexus_constitutional_bridge_v3.py`; linha 103, 62 para `core/constitutional_brain.py`; linha 104, 90 para `core/cognitivo/*`.
- N6. `CONTINUATION.md` permanece `a02386dbb644c9a50562b31ab1e89791ba0fc485b25ace90982a659da11904af`.
- N7. `docs/agentes/CLAIMS.yaml` permanece `104bbdcd84bd68e3a643bb7f19ee1bb061275536a643dffecbe75106df44654e`. `docs/agentes/REGISTRO_AGENTES.yaml` permanece `2dd2dee92b601ba0235ecc7d86eac826f9ce5f445a224eb19a22c9835f0dc8a3`.
- N8. O shim permanece `aaba777655ea0b3fe50d6bdacbe99ffa0eb21d8db3bfd73ea508975da850be3a`. O canônico `predeleg.sh` permanece `9d23d83c47cd3aee8ca7a81e91f600287039c4faefc1927a493a5fd48f62b617`.
- N9 desta página, não o teste: esta corrida não adiciona a guarda, o braço, as linhas, o README nem o teste.

## 8. Gates previstos e riscos

O job `agent-guard-replay` (linhas 357–383) faz checkout com `fetch-depth: 0`, roda `bash tools/agente/replay/run_replay.sh` e depois:

```sh
sed 's/\t0$/\t9/' tools/agente/replay/casos.tsv > "$RUNNER_TEMP/adulterado.tsv"
if bash tools/agente/replay/run_replay.sh "$RUNNER_TEMP/adulterado.tsv"; then
  echo "replay aceitou expectativas adulteradas" >&2
  exit 1
fi
```

Medido na cópia, não no Actions. `sed` na tabela de 38 alterou 15 linhas. Das cinco novas, só as duas que terminam em tab `0` viraram `9` (`P-anterior-228` e `P-anterior-227-prod`). As de rc 4 e a de rc 3 não mudaram. O replay dessa tabela adulterada saiu 1, `Executados: 38`, 15 `FALHOU`, 23 `PASSOU`. As duas anteriores novas: `FALHOU … rc=0 esperado=9`. As duas origens continuaram `PASSOU rc=4`. A incompatível continuou `PASSOU rc=3`. Stderr vazio. Inferência, a partir do `if` do workflow: esse rc 1 não entra no `then`, então o passo não chama o `exit 1` dele. Não rodei o job hospedado.

Risco que não se realiza nesta tabela: se nenhuma linha terminasse em tab `0`, o `sed` não mudaria nada e o replay adulterado sairia 0. Há 15 linhas assim, incluindo as duas novas. O risco permanece como propriedade do `sed`, não como efeito das cinco linhas.

Pins dos três arquivos que o GREEN edita: seção 5.4. Com a guarda nova, rc 0 e só `CITADO`. Com a antiga, rc 4. Não há pin em `test_*.py`. A corrida posterior não atualiza `EXISTING_TEST_SHA256` por causa desses três arquivos.

O que o GREEN não pode tratar como livre: `test_agent_replay_contract.py` e `test_timeout_margin_contract.py` estão pinados no N9. O teste novo não os edita. `test_timeout_margin_contract.py` lê `casos.tsv` e exige 6 linhas `tmo` (linhas 134–136). Acrescentar linhas `pin` não mexe nessa contagem. `test_agent_replay_contract.py` não conta os 33 casos; os métodos usam tabelas sintéticas. O arquivo, lido inteiro nesta corrida, não assere o texto do braço `case`. Inferência: o braço novo não exige editar esse teste. Não reexecutei a suíte inteira dele.

Checkout raso: o job de testes do contrato não pede `fetch-depth: 0`. A L-014 registra que um teste que precisa de SHA histórico quebra lá. O teste novo não faz `worktree` de `01d9886`, `0187f87` nem `d7ac1fd`. Esses três ficam na tabela, que o job `agent-guard-replay` roda com histórico completo. Os ajustes 1 e 2 são fixtures criados pelo teste, em diretório temporário.

`claims_contrato.sh` no head desta base saiu 0, com o claim ativo e sem contrato de lista vazia. A corrida posterior não acrescenta claim e não edita teste para esse guarda.

## 9. Plano da corrida única posterior

RED, neste runner, já medido na seção 5.5: tipo `pin` sai 1 e não incrementa `Executados`. A corrida posterior repete esse comando antes de editar o runner e anexa a saída. Não grava um teste permanente que espere rc 1 para o tipo `pin`: depois do GREEN esse teste falharia.

GREEN mínimo, no mesmo turno, depois dessa saída:

1. Criar `tools/agente/pins_teste.sh` com os bytes da seção 4, modo `100755`.
2. Aplicar o hunk de uma linha em `run_replay.sh`. Modo continua `100755`.
3. Acrescentar o comentário e as cinco linhas em `casos.tsv`. As 33 linhas atuais ficam.
4. Criar `test_pins_teste_contract.py` na raiz. Ele invoca `tools/agente/pins_teste.sh`. Antes do arquivo existir, o teste falha. Métodos, sobre fixtures que o próprio teste cria:
   - fora de git, arquivo presente: rc 3, stderr contém `fora de repositorio git`, stdout vazio;
   - hash só em `*.md` e sob `docs/`, e também num `.py` que não é `test_*.py`: rc 0, stdout tem `CITADO` e `OK: sem pins`, não tem `PIN`, e o `.py` solto não aparece;
   - hash em `test_*.py` na raiz e em subdiretório, com o mesmo hash também num `.md`: rc 4, linhas `PIN` para os dois testes, linha `CITADO`, frase `Inclua a troca desses digests no pre-registro.`;
   - arquivo ausente dentro de um repositório: rc 3, stderr `ausente:`;
   - sem ARQ: rc 3, stderr `uso: pins_teste.sh DIR ARQ...`.
   O teste não abre SHA histórico.
5. Editar o README como a seção 6.
6. `bash tools/agente/replay/run_replay.sh` imprime `Executados: 38` e sai 0.
7. Repetir o `sed 's/\t0$/\t9/'` e conferir que o replay sai diferente de 0.
8. `python3 -m unittest test_episodic_b2b_open_current_contract.EpisodicB2bOpenCurrentContractTests.test_n9_existing_tests_are_not_edited test_pins_teste_contract.py` sai 0. Não editar as 147 chaves.

Não entra no GREEN: workflow, timeouts, pisos, `CONTINUATION.md`, `CLAIMS.yaml`, `REGISTRO_AGENTES.yaml`, `tools/targeted_mutation.py`, `tools/cognitivo_mutation.py`, shim, `predeleg.sh`, qualquer `test_*.py` já rastreado, mutante novo. A guarda não está no escopo de `tools/targeted_mutation.py`.

## 10. Hipóteses da corrida posterior

- H1. Os cinco rc medidos nos worktrees continuam iguais quando o runner do repositório, e não a cópia em `/tmp`, chama a guarda. O que falsifica: um `FALHOU` nesses ids no replay do commit GREEN. O ensaio da cópia não falsificou H1.
- H2. Um `test_*.py` novo não derruba o N9. O que falsifica: `test_n9_existing_tests_are_not_edited` sair diferente de 0 sem que um arquivo das 147 chaves tenha mudado. O laço só lê essas chaves; o teste passou nesta base.
- H3. O job hospedado trata o replay adulterado como falha do replay e sucesso do passo, como o `if` local sugere. O que falsifica: o passo "Replay must fail when expectations are inverted" falhar no Actions com a tabela de 38. Não rodei o Actions.

## 11. Não verificado

- CI hospedado, Python 3.11, e a suíte `unittest` além do método N9.
- `tools/targeted_mutation.py` e `tools/cognitivo_mutation.py` não foram executados.
- O run `bc-a0b4ebe4` da proposta antiga não foi reaberto.
- `git fetch` de `refs/pull/*/head` não foi feito. A API de PRs abertos devolveu zero.
- Repositório bare não recebeu a guarda; só o `rev-parse`.
- Este arquivo, depois de rastreado, acrescenta linhas `CITADO` aos três hashes da seção 5.4. A lista exata dessas linhas novas não está fixada aqui.

## 12. sha256_corpo

O corpo é toda a sequência de bytes deste arquivo até, e sem incluir, a última linha. A última linha é `sha256_corpo: `, 64 hexadecimais minúsculos, e um `\n`. O valor é o SHA-256 desse corpo, sem normalizar encoding nem newline. O SHA-256 do arquivo inteiro, última linha inclusa, não cabe neste arquivo. Ele vai no relatório da corrida.
sha256_corpo: 86949f731173ffde0b5b497b05e7397ebab07f58aa15ff7796f05a343fadfe26
