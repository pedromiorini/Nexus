# Pré-registro — guarda `claim_saida.sh` no head entregue

Status: publicação autorizada da guarda já medida. Os critérios C1–C4 abaixo são transcrição do anexo gravado em 2026-12-03 23:41 BRT, antes da execução local. Nenhum critério e nenhum caso foram alterados depois do resultado. Este arquivo não edita as instruções, `CONTINUATION.md`, `CLAIMS.yaml`, workflows, timeouts, pisos, `tools/targeted_mutation.py`, `tools/cognitivo_mutation.py` nem `test_*.py`. Não acrescenta a lição L-015.

Base: `a1d9294ad5235193350b408cced9ed260b20f41c` (`origin/main` no início desta corrida; `git rev-parse origin/main` devolveu esse SHA). Branch `cursor/claim-saida-pre-registro-1260`. Agent-Id: `grok-bot`.

Data da reexecução nesta branch: 2026-12-03 23:48 BRT (2026-12-04 02:48 UTC).
Ambiente desta reexecução: Python 3.12.3, PyYAML 6.0.1, bash 5.2.21, git 2.43.0. O CI do contrato usa Python 3.11. A guarda é shell e chama `python3`. Com PyYAML instalado, o caminho executado nos SHAs é `yaml.safe_load`. O subconjunto sem PyYAML não foi executado nesta corrida.

Vocabulário: Fato é o que foi lido ou executado aqui. O anexo de resultado é evidência trazida, conferida por SHA, e a suíte foi reexecutada neste clone. Inferência está marcada. Hipótese é o que esta corrida não mediu.

## 0. O que este commit é

O patch `claim_saida.patch` (SHA-256 `acce784ce245227512aec3f5c3eb87a9e8d974edf3b8ea1f4794292fd333c520`) aplicado com `git apply` sobre `a1d9294`. `git apply --check` saiu 0 e o apply saiu 0. O patch cria `tools/agente/claim_saida.sh`, acrescenta o braço `saida` em `tools/agente/replay/run_replay.sh` (1 linha) e acrescenta as linhas `S-*` em `tools/agente/replay/casos.tsv`. A fixture `tools/agente/replay/fixtures/claim-yaml-invalido` já estava na `main`. Este arquivo é o registro.

`tools/agente/claim_saida.sh`: modo `100755`, SHA-256 `4c313b610b31627487e61dc2d2424aa0d074e12cab2cf2b14be5460360521cbb` (o SHA esperado do patch). `bash -n` saiu 0. Blob git `1b409f03d5e0d2d6ea642f1446ada18556351c9a`.

`tools/agente/replay/run_replay.sh`: continua modo `100755`. SHA-256 `334ab826c28dc1cfa1ec5db4892a6995fd20c64216e9f3b078b143f3141e60e0`. Blob `7961da5179828ae694a0eb8b6d30442643e25576`. A única linha nova é o braço `saida`, no mesmo formato do braço `claim`: caminho absoluto usa o diretório; diretório sob `tools/agente/replay/` usa esse diretório; outro argumento é SHA e abre worktree. O segundo campo é o `AGENTE`.

`tools/agente/replay/casos.tsv`: SHA-256 `851f7a6c14c52c0356cebce601ea3ea329e8f2bad44dd38f1cd4068421aa27e8`. Blob `91d623f467f238d82d4373af2fc78bd9b185fd04`. As 38 linhas executáveis anteriores permanecem. O patch acrescenta 18 linhas executáveis `saida` (6 origem rc 5, 9 anteriores rc 0, 3 incompatíveis: 1 rc 0 e 2 rc 3) e três comentários. Total executável: 56. Nenhuma linha foi acrescentada ou removida depois do `git apply`.

`bash tools/agente/pins_teste.sh . tools/agente/replay/run_replay.sh` e o mesmo comando para `casos.tsv`, antes da edição, saíram 0 com `OK: sem pins`.

## 1. Precedência e tensões

A Constituição prevalece. As instruções lidas são o artefato `8f03762d2a2d128eea955597f1b55210e387c08385bdc5544514ea2f39701b5d`. `sha256sum` de `docs/agentes/INSTRUCOES_AGENTE_NEXUS_v3.md` em `a1d9294` devolveu o mesmo SHA do anexo. `cmp` dos dois saiu 0.

Tensões, sem resolvê-las por edição fora da autorização:

- A regra 7 da Constituição pede registro com data, commit, comando e interpretação. A §11.3 pede uma seção em `CONTINUATION.md`. A autorização desta corrida deixa `CONTINUATION.md` intocado. O registro desta fatia é este arquivo. O mesmo desenho está em `docs/agentes/PINS_TESTE_PRE_REGISTRO_2026-12-02.md` e em `docs/agentes/TIMEOUT_MARGIN_DIGITO_ARABE_PRE_REGISTRO_2026-12-02.md`.
- A §9C.2 pede um claim e a §9C.3 pede que o primeiro commit do PR o acrescente. A autorização desta corrida manda `docs/agentes/CLAIMS.yaml` continuar `claims: []`. Este commit não edita esse arquivo. `git diff --exit-code -- docs/agentes/CLAIMS.yaml` saiu 0. A guarda, no uso autorizado, roda no head entregue: saída 5 significa que o pedido de pronta e de merge já inclui o commit que devolve `claims: []`. Esta corrida não marca pronta e não mescla.
- A §9C.1 pede declaração no registro antes do primeiro PR. `grok-bot` já está em `docs/agentes/REGISTRO_AGENTES.yaml` com aceite da 3.4.2 no artefato acima. Este commit não edita o registro.
- O glob `docs/agentes/**` está no escopo de `grok-bot` e de `axis`. Este arquivo é um path novo. Os blobs já listados do Axis não mudam. Não há aceite novo do Axis. A leitura é a da seção 1 de `docs/agentes/PREDELEG_BASE_VIVA_UNIFICACAO_PRE_REGISTRO_2026-12-02.md`: path novo de pré-registro não reescreve blob alheio.
- `tools/agente/README.md` nesta base diz tabela de 38 casos (linha 24) e `casos.tsv` (38 casos) (linha 38). Depois deste commit a tabela tem 56 linhas executáveis. A frase fica divergente. C1–C4 não incluem essa frase e a autorização não lista o README. Este commit não corrige a frase. Limite declarado, no mesmo desenho do pré-registro da unificação, que também deixou a frase do README divergente.
- O anexo de resultado diz lição 0 nova: reincidência da classe L-015, ainda pendente, e não se deriva lição de lição pendente. `docs/agentes/LICOES_APRENDIDAS.md` não é editado. Não há entrada L-015 neste arquivo nem neste commit.

## 2. PRs abertos

Fato, 2026-12-04. A API de pulls abertos devolveu só a #238 (Dependabot, `requirements-dev.txt`, coverage 7.17.5→7.18.0 e hypothesis 6.170.17→6.170.24). Esse arquivo não entra neste diff. A #238 não foi editada, rebaseada, marcada pronta nem mesclada.

`git show origin/pr/238:docs/agentes/CLAIMS.yaml` ainda tem um claim de `grok-bot` (`expira_em: 2026-12-04T18:00:00+00:00`) sobre `core/cognitivo/predictive_coding.py`, `test_predictive_level_weight_contract.py`, `tools/cognitivo_mutation.py`, `CONTINUATION.md`, `AUDIT_REALITY_REPORT.md` e `audit_reality.json`. A branch da #238 sai de `c96ec7c`, antes do #239. Nenhum desses paths é arquivo deste diff. `tools/cognitivo_mutation.py` não é editado.

`docs/agentes/CLAIMS.yaml` da `main` `a1d9294` está `claims: []` e permanece assim neste branch.

## 3. Critérios congelados

Transcrição byte a byte das quatro linhas de critério do anexo `CRITERIOS.md` (SHA-256 do arquivo `1ae1b70880af1a794a9e11712e63a33e9e4d04c4f6ecbe88c3a88c6d3c9eebfe`). O restante daquele anexo (motivo, proposta, a frase "Não aplicar") permanece dado do anexo. A autorização do Pedro desta corrida é a entrada no repositório como PR rascunho. As instruções não são editadas.

```
- C1 origem: 69de0fb (head #240 entregue) -> 5; também os 5 origens de 2026-12-02 (a8d7a1f eb1441b c96ec7c 61e4cc8 fb5d47c) -> 5.
- C2 anterior bem-sucedido: 4987a47 (head #240 mesclado) -> 0; a1d9294 (main hoje) -> 0; 908aad8 (#239) -> 0; e os 6 de 2026-12-02 (7d0b950 c5d701d 3d32d19 ba86327 c410449 a33d140) -> 0.
- C3 incompatível: d6b9fad (claim do axis, AGENTE=grok-bot) -> 0; diretório ausente -> 3; fixture YAML inválido -> 3.
- C4 suíte do clone a1d9294 (38 atuais + novos) sai 0, sem regressão nos 38.
```

Hipóteses correspondentes, já escritas nesses critérios antes da execução do anexo. O que as falsificaria é um rc diferente do previsto, ou uma das 38 linhas antigas deixando de passar.

- H1. Os heads de origem ainda têm claim de `grok-bot` e a guarda sai 5.
- H2. Os heads anteriores bem-sucedidos não têm claim de `grok-bot` e a guarda sai 0.
- H3. Claim de outro agente, diretório ausente e YAML inválido não são tratados como origem: saem 0, 3 e 3.
- H4. Acrescentar o braço e as linhas novas não muda o rc das 38 linhas já existentes.

## 4. Evidência do anexo (não é a reexecução)

O anexo `RESULTADO.md` (SHA-256 `4d5386e96675e383312d1ae9b1b8c38f027a2a7e6ad79bffe7868788b7f4a734`) e o anexo `teste.out` (SHA-256 `6032658e19ec58f187fe04a271692b156e8c4dfe2b7762798092888eeca4d494`) entraram como evidência. Texto do resultado, sem alteração:

```
# Resultado — claim_saida.sh no head entregue (retro 2026-12-03)
Clone limpo origin/main a1d9294 em /tmp/nexus-retro-2026-12-03 (nada publicado: sem push, sem PR, sem merge).

Rodada pré-registrada (CRITERIOS.md, gravado 23:41 BRT antes da execução): APROVADA
- Suíte do clone: 56 executados, 56 PASSOU, saída 0 (teste.out); sem regressão nos 38 casos da main.
- origem: 69de0fb (#240 entregue), a8d7a1f, eb1441b, c96ec7c, 61e4cc8, fb5d47c -> 5
- anterior bem-sucedido: 4987a47, a1d9294, 908aad8, 7d0b950, c5d701d, 3d32d19, ba86327, c410449, a33d140 -> 0
- incompatível: d6b9fad (claim do axis) -> 0; diretório ausente -> 3; YAML inválido -> 3
- Diffs: casos.tsv.diff, run_replay.sh.diff (script claim_saida.sh igual ao de anterior/).

Ganho esperado: a guarda rodada às 03:48 BRT no head 69de0fb teria saído 5 e o pedido de pronta+merge já incluiria o commit de remoção (economia de 1 rodada de autorização, 1 run de CI e ~6 h). Não aplicado: entrada no repositório e nas instruções só com aprovação do Pedro.
Lição: 0 nova (reincidência da classe L-015, ainda pendente; não se deriva lição de lição pendente).
```

## 5. Reexecução neste clone

Comando: `bash tools/agente/replay/run_replay.sh` no working tree desta branch, depois do `git apply` e antes deste commit. Stderr vazio. Código de saída do script: 0. Stdout com SHA-256 `6032658e19ec58f187fe04a271692b156e8c4dfe2b7762798092888eeca4d494`, igual ao `teste.out` do anexo (`cmp` saiu 0). `Executados: 56`. 56 linhas `PASSOU`. 0 linhas `FALHOU`.

As 38 linhas executáveis anteriores a este patch estão todas em `PASSOU` com o rc da quarta coluna. Nenhuma regressão nessas 38.

Trecho `saida` do stdout:

```
PASSOU S-origem-233-head rc=5
PASSOU S-origem-233-merge rc=5
PASSOU S-origem-main-1202 rc=5
PASSOU S-origem-200-meio rc=5
PASSOU S-anterior-198 rc=0
PASSOU S-anterior-199 rc=0
PASSOU S-anterior-200 rc=0
PASSOU S-anterior-201 rc=0
PASSOU S-anterior-202 rc=0
PASSOU S-anterior-main-a33d140 rc=0
PASSOU S-origem-main-61e4cc8 rc=5
PASSOU S-incompat-outro-agente rc=0
PASSOU S-incompat-ausente rc=3
PASSOU S-incompat-yaml rc=3
PASSOU S-origem-240-head rc=5
PASSOU S-anterior-240-merge-head rc=0
PASSOU S-anterior-main-a1d9294 rc=0
PASSOU S-anterior-239 rc=0
Executados: 56
```

| Critério | Resultado nesta reexecução |
|---|---|
| C1 | PASSOU: `69de0fb`, `a8d7a1f`, `eb1441b`, `c96ec7c`, `61e4cc8`, `fb5d47c` → 5 |
| C2 | PASSOU: `4987a47`, `a1d9294`, `908aad8`, `7d0b950`, `c5d701d`, `3d32d19`, `ba86327`, `c410449`, `a33d140` → 0 |
| C3 | PASSOU: `d6b9fad` com `AGENTE=grok-bot` → 0; `/tmp/nao-existe-claim-1203` → 3; `fixtures/claim-yaml-invalido` → 3 |
| C4 | PASSOU: 56 executados, saída 0; as 38 linhas antigas continuam `PASSOU` |

Contratos já existentes, sem edição: `python3 -m unittest test_agent_replay_contract.py test_timeout_margin_contract.ReplayIntegrationTests test_pins_teste_contract.py` — 25 testes, `OK`, saída 0. `python3 tools/agente/validar_registro.py --expirados aviso` saiu 0, com os dois avisos já esperados de `cursor-grok-4-7` e `cursor-grok-4-7-il` em 3.4.1.

## 6. Guardas antes do commit

Medidas no working tree que já continha o patch e este arquivo, ainda sem commit.

`bash tools/agente/artefatos_drift.sh .` com o `python3` do sistema saiu 3. Stderr: `entrada invalida: bandit nao gerou relatorio`. Causa lida: `python3 -m bandit` devolve `No module named bandit`. Não é divergência de relatório. O script não foi editado.

Repetição com o interpretador do lock, Bandit 1.9.4 de `requirements-ci.lock`, Python 3.12.3 em `/tmp/nexus-ci-claim` (fora do repositório):

```
PY=/tmp/nexus-ci-claim/bin/python bash tools/agente/artefatos_drift.sh .
```

Saída 0. Stdout vazio. Stderr vazio.

`bash tools/agente/claims_contrato.sh .` saiu 0. Stdout: `OK: sem claims ativos`.

`bash tools/agente/claim_saida.sh . grok-bot` saiu 0. Stdout: `OK: nenhum claim de grok-bot (0 claim(s) de outros agentes)`.

`docs/agentes/CLAIMS.yaml` continua `claims: []`.

As três guardas são repetidas no head já commitado, antes do push. Saída 7 da deriva faria `python tools/reality_audit.py`, commit dos relatórios e nova rodada. Saída 3 com Bandit presente, ou saída 8, interrompe sem editar teste e sem push.

## 7. O que não foi verificado

- CI hospedado, actionlint, zizmor e Python 3.11.
- A suíte `python -m unittest discover -p 'test_*.py'` inteira. Os três módulos da seção 5 são os que leem o runner ou a tabela.
- O caminho da guarda sem PyYAML (subconjunto estrito). Nesta corrida o `python3` do sistema tem PyYAML 6.0.1. O venv do lock tem PyYAML 6.0.3 e não foi o interpretador do replay nem de `claim_saida.sh`.
- A frase do README continua em 38 casos, como declarado na seção 1.
