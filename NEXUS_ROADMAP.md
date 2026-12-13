# Nexus — Roadmap técnico orientado por evidência

## Prioridade 0 — manter a fonte de verdade operacional

- Reexecutar testes, auditoria de realidade e Bandit em cada marco relevante.
- Atualizar `CONTINUATION.md` com commit, comando, resultado e limitações.
- Não usar números históricos como números atuais.

## Prioridade 1 — contratos e segurança

- Migrar incrementalmente asserts do bloco demonstrativo para contratos independentes.
- Manter auditoria AST impedindo novos asserts fora do bloco permitido.
- Fazer revisão manual de entradas externas, subprocessos e fronteiras SQLite.
- `RealHierarchicalMemory.retrieve` rejeita `bool`, tipos não inteiros e valores negativos antes de FAISS/SQLite; `limit=0` devolve vazio. Limites positivos altos continuam sem teto; só adicionar um com contrato público explícito.
- `RealToolUse.execute_tool` aplica gate fail-closed às ferramentas com `requires_permission=True` ou listadas em `_permission_required`: sem grant pelo nome da ferramenta na mesma instância de `RealToolUse`, nega antes do cache e do executor. O grant não é vinculado a um principal; `permission_level` valida `read`/`write`/`admin`, mas não aplica hierarquia. Os quatro built-ins padrão mantêm `requires_permission=False`, e não foi localizado chamador de produção de `execute_tool`. Antes de expor ferramenta sensível, definir principal/contexto confiável, origem e escopo dos grants, semântica dos níveis e caminho de invocação em produção.
- `RealToolUse.execute_tool` exige um `dict` na fronteira externa; `format_json` usa serialização estrita (`allow_nan=False`) e converte `NaN`/`±Infinity` em falha estruturada. O snapshot JSON limitado de D-025/PR #33 já está em `main`: parâmetros cacheáveis passam por preflight iterativo limitado (64 KiB, profundidade 64, 4.096 ocorrências, 1.024 itens por contêiner e ciclos) e precisam ser JSON estrito: dict/list nativos, chaves string e escalares JSON finitos. A ordem é snapshot → validação/schema e guards semânticos → cache key → lookup → executor; o mesmo snapshot alimenta essas três fases, e rejeições como o limite de tamanho de `math_calculate` ocorrem antes da serialização. Se o snapshot não for seguro, a cache é bypassada e o executor conserva os parâmetros originais. Tuplas, subclasses e NaN/infinitos não são normalizados silenciosamente. Identidade, aliasing e mutações in-place não são preservados. A cópia não é atômica contra mutações concorrentes de mesmo tamanho na origem; sincronização cabe ao produtor.
- Se `copy.deepcopy` falhar ao preparar resultado para cache, a falha é registrada como `TOOL_CACHE_STORE_UNAVAILABLE` e somente o armazenamento é ignorado; o resultado bem-sucedido do executor é preservado. Isso não limita o custo do executor nem a memória global.
- Se `copy.deepcopy` falhar ao recuperar um cache hit, `TOOL_CACHE_HIT_UNAVAILABLE` remove a entrada defeituosa e a execução segue pelo executor; LRU e contadores de hit só avançam após cópia bem-sucedida. Esse contrato foi mesclado pela PR #32 em `main` no commit `b07254307a23cdaef68f7c2b0d23010ac0827580`.
- A D-023 também se aplica a `RealEpisodicMemory.search_episodes`: tipo inválido e negativo são rejeitados antes de SQL, zero retorna vazio e não há teto novo para positivos altos. Implementação incorporada à `main` pela PR #34, merge commit `51373dc77179e4edd094df14290f91aa9c8d8060`.
- `ToolValidator` resolve schemas built-in conhecidos para classes reais e aceita subclasses verdadeiras; `bool` continua inválido para `int`. `any`/`object` permanecem curingas, schemas desconhecidos mantêm matching legado por nome e a validação não é recursiva. O preflight do cache é independente e pode fazer bypass de subclasses sem bloquear o executor.
- Revisar budgets de ferramentas: `math_calculate` limita tamanho/complexidade e resultados numéricos; cache expurga TTL, limita entradas/payload e isola resultados mutáveis. `ToolDefinition.timeout_seconds` rejeita valores que não sejam inteiros em `[1, 60]` e registra `TOOL_EXECUTION_OVERRUN` quando o executor síncrono termina acima do budget, por retorno ou exceção. O diagnóstico não interrompe o trabalho; cancelamento genérico segue como lacuna arquitetural explícita.

## Prioridade 2 — reduzir risco do núcleo monolítico

- Escolher um componente pequeno por vez.
- Extrair somente após contrato público e teste de regressão.
- Medir efeitos laterais antes e depois; não iniciar uma reescrita ampla.

## Prioridade 3 — observabilidade

- Derivar novas métricas de eventos ou registros reais, nunca de constantes arbitrárias.
- Registrar disponibilidade e qualidade de backends opcionais.
- Separar métrica operacional de alegação cognitiva.
- Manter `benchmarks/` versionado, determinístico e com outputs retidos no CI; comparar números somente entre versões compatíveis do protocolo.
- **POMDP/belief state:** o filtro puro de um passo e o benchmark separado `nexus.pomdp-belief-benchmark.v2` estão implementados. O contrato aplica `b_{t+1}(s') ∝ O(o|s',a) Σ_s T(s'|s,a)b_t(s)`, valida prior/transições/likelihoods, limita o espaço a 128 estados, usa log-sum-exp e rejeita evidência nula. O scorer/CLI falha fechado se algum caso exceder a tolerância ou algum controle inválido for aceito; a seed do workflow é coberta diretamente por teste.
- A trilha de observação parcial do protocolo v1 permanece `unsupported_interface`; o v2 mede somente um modelo explicitamente fornecido e não reivindica aprendizagem, descoberta de estados ou planejamento de política. Referência: [Ross et al. (2011), JMLR](https://www.jmlr.org/papers/volume12/ross11a/ross11a.pdf).

- **Fatos temporais:** `RealKnowledgeGraph` aceita `temporal_store` só por keyword, default `None` (D-030); o grafo continua acumulando arestas. A persistência SQLite opt-in de `TemporalFactStore` está implementada na candidata da branch `feat/temporal-sqlite-ledger-20261206`, ainda não integrada à `main`: eventos encadeados são append-only por gatilhos SQLite, escritas são transacionais, e `refresh()` sincroniza conexões. O modo padrão segue em memória. Evidência local: 9/9 testes SQLite, descoberta temporal 91 testes/1 skip, suíte completa 1.799 testes/9 skips/5 expected failures e `core/temporal_facts.py` com 92% de cobertura. O `expected_head` reside no mesmo banco e não é âncora contra reescrita integral; o catálogo de mutação existente não cobre os novos caminhos. Próximos passos verificáveis: adicionar mutações específicas quando `tools/targeted_mutation.py` estiver fora de conflito/autorizado, avaliar necessidade de âncora externa e registrar alegações documentais como fatos com `source` apontando para o comando que as mediu. Não iniciar arbitragem por confiança sem evidência.
- NetworkX está incluído no lock do CI com hashes para exercitar o caminho `DiGraph`; o fallback continua testável quando a dependência está ausente.

## Prioridade 4 — dependências opcionais

- Documentar comportamento com e sem `psutil` e FAISS/SentenceTransformers.
- Testar fallback e backend real por contratos separados quando houver backend disponível.

## Fora do roadmap verificável

AGI, ASI, consciência, autonomia geral e alegações de inteligência geral não são objetivos demonstrados por este repositório e não devem ser usados como critérios de conclusão.
