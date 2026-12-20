# Nexus — Registro de decisões

## D-001 — Evolução incremental em vez de grande refatoração

- **Decisão:** priorizar patches pequenos e contratos independentes.
- **Contexto:** o núcleo é monolítico e possui alto risco de efeitos laterais.
- **Alternativas:** reescrita ampla ou modularização imediata.
- **Motivo:** mudanças menores são mais reversíveis e auditáveis.
- **Evidência:** suíte de contratos, mutation testing direcionado e CI existente.
- **Reversibilidade:** fácil a moderada.

## D-002 — Fallbacks devem ser explicitamente classificados

- **Decisão:** distinguir backend real, fallback degradado, heurística, simulação, mock e indisponibilidade.
- **Contexto:** dependências opcionais alteram comportamento.
- **Motivo:** impedir que fallback seja apresentado como capacidade completa.
- **Evidência:** contratos multimodais, telemetria GPU e busca SQL.
- **Reversibilidade:** fácil.

## D-003 — Snapshots são transporte, não durabilidade

- **Decisão:** `DeferredTaskQueue` exporta/restaura schema versionado, mas não promete persistência física, locking distribuído ou exactly-once.
- **Motivo:** manter o contrato honesto e a responsabilidade de armazenamento no consumidor.
- **Evidência:** testes de round-trip, validação atômica e documentação do README.
- **Reversibilidade:** moderada.

## D-004 — Auditoria de segurança conservadora

- **Decisão:** preservar findings LOW no relatório e registrar disposições sem suprimi-los automaticamente.
- **Motivo:** triagem contextual não equivale a correção ou clearance.
- **Evidência:** `SECURITY_TRIAGE.md`, Bandit atual e auditor AST B101.
- **Reversibilidade:** fácil.

## D-005 — Métricas observadas substituem constantes de demonstração

- **Decisão:** calcular estatísticas de swarm e memória episódica a partir de decisões e registros SQLite reais.
- **Motivo:** reduzir teatro cognitivo e aumentar observabilidade verificável.
- **Evidência:** `test_swarm_statistics_contract.py` e `test_episodic_memory_statistics_contract.py`.
- **Reversibilidade:** fácil.

## D-006 — Documentação histórica não é fonte de estado atual

- **Decisão:** manter resultados antigos, mas separar estado atual em conhecimento canônico.
- **Motivo:** auditorias históricas registraram 132, 130 e 129 findings; o manifesto CI final anterior registrava 132 LOW; após o hardening do B607, a triagem versionada registra 131 LOW sem `manual_review` residual.
- **Evidência:** comparação entre `NEXUS_AUDIT_FINAL.md`, `SECURITY_TRIAGE.md` e Bandit executado.
- **Reversibilidade:** fácil.

## D-007 — Sinais de atenção opcionais, com fallback explícito

- **Decisão:** `StimulusItem` aceita `contrast` e `motion` opcionais; `BottomUpAttention` usa sinais fornecidos e mantém valores heurísticos somente quando ausentes.
- **Contexto:** contraste e movimento eram constantes sem uma entrada observável.
- **Motivo:** aumentar observabilidade sem quebrar construtores existentes ou inventar um backend perceptual.
- **Evidência:** `test_attention_signal_contract.py` cobre sinais presentes, contexto, limites e fallback.
- **Reversibilidade:** fácil.

## D-008 — Média de sinergia calculada sobre todos os registros

- **Decisão:** `RealIntegrationOrchestrationEngine` calcula `avg_synergy_score` pela média aritmética das integrações registradas.
- **Contexto:** a atualização anterior fazia uma média recursiva sem peso, distorcendo o resultado após mais de uma integração.
- **Motivo:** preservar uma métrica estatística correta sem alterar a API pública.
- **Evidência:** `test_integration_synergy_contract.py` detecta os valores 0.9 e 0.6 e exige média 0.75.
- **Limitação:** os scores individuais continuam heurísticos baseados nos nomes dos módulos; a correção não demonstra sinergia cognitiva.
- **Reversibilidade:** fácil.

## D-009 — Entidades do grafo são identificadas por ID

- **Decisão:** re-adicionar um `entity_id` atualiza a entidade existente, não aumenta `total_entities`, e move o ID entre índices quando o tipo muda.
- **Contexto:** a implementação substituía o índice, mas acumulava a contagem de inserções e deixava o tipo antigo indexado.
- **Motivo:** alinhar estatísticas e índices com a identidade observada no grafo.
- **Evidência:** `test_knowledge_graph_contract.py` cobre duplicata, média de confiança, contagem única e reclassificação.
- **Limitação:** o grafo continua local; isso não define identidade distribuída, consistência concorrente ou conhecimento válido externamente.
- **Reversibilidade:** fácil.

## D-010 — Lista de ações vazia é uma entrada válida no MCTS

- **Decisão:** `available_actions=None` seleciona o espaço de ações padrão; `available_actions=[]` representa deliberadamente um espaço vazio.
- **Contexto:** o planejador usava truthiness e substituía uma lista vazia pelas ações padrão.
- **Motivo:** evitar que uma entrada explícita seja silenciosamente reinterpretada e manter resultados previsíveis para consumidores da API.
- **Evidência:** `test_mcts_action_contract.py` cobre ambos os caminhos e confirma árvore sem filhos para o espaço vazio.
- **Limitação:** isso corrige a semântica de entrada, mas não valida a qualidade dos rollouts ou das recompensas heurísticas do MCTS.
- **Reversibilidade:** fácil.

## D-011 — Consistência do estado atual é um gate de CI

- **Decisão:** documentos canônicos expõem um bloco `NEXUS-CURRENT-STATE`; `tools/state_consistency_audit.py` compara seus claims atuais com o manifesto produzido na mesma execução.
- **Contexto:** histórico legítimo e estado atual coexistem em documentos long-lived, e números de testes/segurança podem evoluir em commits diferentes.
- **Motivo:** falhar de forma determinística em commit, contagem de testes, run de CI ou findings divergentes, sem apagar histórico nem interpretar texto histórico como estado atual.
- **Evidência:** `test_state_consistency_audit.py` cobre sincronização, histórico ignorado, conflitos, marcador ausente e manifesto inválido.
- **Limitação:** o gate não prova a validade semântica dos testes ou das disposições de segurança; ele verifica apenas a consistência dos claims estruturados.
- **Reversibilidade:** fácil.

## D-012 — Manifesto registra execução final e severidade bloqueante

- **Decisão:** `verification.tests` separa `discovered_static`, `executed`, `passed`, `failed` e `skipped`; a suíte completa é executada antes da geração do manifesto. Bandit pode continuar informativo para LOW, mas MEDIUM/HIGH bloqueiam o workflow.
- **Contexto:** inventário AST não é necessariamente a quantidade executada, e `bandit ... || true` não deve transformar uma severidade alta em sucesso silencioso.
- **Motivo:** tornar a proveniência do estado factual e a política de segurança explícitas.
- **Evidência:** `tools/test_summary.py`, `test_state_manifest.py` e o passo `Enforce security severity policy` no workflow.
- **Limitação:** a contagem executada continua dependente do runner unittest; não mede cobertura semântica nem substitui revisão manual.
- **Reversibilidade:** fácil.

## D-013 — Benchmark sintético externo ao núcleo e limitado por interface

- **Decisão:** manter tarefas, métricas e adapters em `benchmarks/`, sem alterar o núcleo legado; versionar o protocolo e executar a seed fixa no CI.
- **Contexto:** o próximo passo de maior valor é testar generalização composicional, intervenções causais, incerteza e observação parcial, com atenção às contribuições teóricas que inspiram cada pergunta.
- **Motivo:** obter resultados reproduzíveis e delimitar cada evidência; quando não existe saída de crença ou distribuição probabilística, registrar a lacuna em vez de fabricar uma nota.
- **Evidência:** `benchmarks/nexus_capability_benchmark.py`, `test_capability_benchmark.py` e `benchmarks/README.md`.
- **Limitação:** benchmark sintético específico às APIs atuais; não valida aprendizagem composicional, descoberta/identificação causal, geração de probabilidades ou teorias cognitivas.
- **Reversibilidade:** fácil.

## D-014 — Calculadora e cache têm budgets de recursos explícitos

- **Decisão:** `math_calculate` aceita apenas expressões numéricas finitas com limites de tamanho, complexidade AST, expoente e magnitude; o cache expurga entradas vencidas, limita entradas/payload estimado e isola resultados mutáveis por cópias profundas.
- **Contexto:** um literal string repetido e potências grandes podiam produzir resultados arbitrariamente grandes; entradas expiradas permaneciam retidas.
- **Motivo:** reduzir consumo controlável de CPU/memória sem alegar isolamento de processo ou execução com timeout.
- **Evidência:** `test_math_calculate_resource_limits.py` e reprodução local antes do patch; 222 testes passaram localmente nesta branch.
- **Limitação:** o payload usa estimativa `sys.getsizeof`; não é limite global do processo. `ToolDefinition.timeout_seconds` continua sem cancelamento genérico.
- **Reversibilidade:** fácil.

## D-015 — Filtro POMDP de um passo com modelo explícito

- **Decisão:** `RealPredictiveCodingSystem.update_belief_state` é uma operação pura que recebe estados, prior, transições e likelihoods; limita o espaço a 128 estados, valida as distribuições e calcula o posterior com log-sum-exp. Evidência realmente nula é rejeitada, sem posterior uniforme.
- **Contexto:** o benchmark v1 exercita `hierarchical_prediction_cycle`, que não expõe distribuição sobre estados ocultos; adicionar uma nova saída ao ciclo legado mudaria seu contrato.
- **Motivo:** tornar mensurável a atualização de crença por modelo fornecido sem atribuir ao Nexus aprendizagem de modelo ou planejamento, e sem alterar o protocolo v1.
- **Evidência:** `test_pomdp_belief_filter_contract.py`, `test_pomdp_benchmark_v2.py` (inclui seed `20261016` e teste de falha injetada), `benchmarks/nexus_pomdp_benchmark_v2.py` e o artefato v2 do workflow. A CLI falha se qualquer posterior ultrapassar `1e-12` ou algum controle inválido for aceito.
- **Limitação:** o filtro não aprende o prior, a matriz de transição ou o modelo de observação; não resolve políticas nem demonstra inferência em ambiente real. A lacuna da interface de observação parcial do v1 permanece.
- **Reversibilidade:** fácil; protocolo e schema v2 são independentes do benchmark v1.

## D-016 — Budget de timeout é validado e observado, não apresentado como cancelamento

- **Decisão:** `ToolDefinition.timeout_seconds` aceita somente inteiros não booleanos em `[1, 60]`, com validação no registro e imediatamente antes da execução. A duração do executor síncrono é medida com `time.monotonic()`; se ele termina acima do budget, por retorno ou exceção, emite `TOOL_EXECUTION_OVERRUN`. O resultado de sucesso é preservado, uma exceção continua sendo falha e o evento marca `execution_completed=true` e `cancelled=false`.
- **Contexto:** a validação anterior rejeitava apenas valores acima de 60; zero, negativos, booleanos, floats e `NaN` eram aceitos, enquanto string podia lançar `TypeError`. O campo não interrompia a execução.
- **Motivo:** fechar a validação dos limites e observar violações sem sugerir que um timeout de espera cancela trabalho já iniciado nem descartar um resultado concluído.
- **Evidência:** seis testes em `test_tool_definition_contract.py` cobrem valores inválidos, limites inclusivos, alteração pós-registro, execução dentro do orçamento e overrun após sucesso ou exceção; `tools/targeted_mutation.py` mata cinco mutantes desse contrato.
- **Base técnica:** `Future.cancel()` falha em cancelar uma chamada já em execução; `Process.terminate()` pode corromper pipes/queues ou deixar locks indisponíveis ([`concurrent.futures`, Python 3.12](https://docs.python.org/3.12/library/concurrent.futures.html), [`multiprocessing`, Python 3.12](https://docs.python.org/3.12/library/multiprocessing.html)).
- **Limitação:** o evento é pós-execução, não uma deadline nem isolamento. Interrupção segura exige um contrato cooperativo ou runner/processo isolado sem recursos compartilhados perigosos.
- **Reversibilidade:** fácil; não altera os protocolos dos benchmarks nem o resultado dos executores built-in.


## D-017 — `execute_tool` exige parâmetros externos do tipo dict

- **Decisão:** `ToolValidator.validate_parameters` aceita somente uma instância de `dict` (incluindo subclasses) como contêiner externo de `params`; outros tipos geram `TOOL_PARAM_TYPE_MISMATCH` com tipo esperado/observado e são convertidos em falha estruturada por `execute_tool` antes da iteração do schema.
- **Contexto:** `execute_tool` anuncia um resultado `ToolExecutionResult`, mas `params=None` fazia a validação de campos obrigatórios levantar `TypeError` antes do tratamento de exceções do executor.
- **Motivo:** preservar a fronteira de falha estruturada para entrada malformada sem alterar o processamento de dicionários válidos nem permitir que a exceção escape ao chamador.
- **Evidência:** `test_tool_parameter_contract.py` cobre contêineres não-dict, dicionário incompleto e execução válida; `tools/targeted_mutation.py` mata um mutante que remove a guarda.
- **Limitação:** não valida recursivamente valores, serialização JSON ou chaves desconhecidas; esses contratos permanecem separados.
- **Reversibilidade:** simples; nenhuma forma válida de parâmetro `dict` muda de comportamento.

## D-018 — `format_json` emite apenas JSON estrito

- **Decisão:** serializar `format_json` com `json.dumps(..., allow_nan=False)`; valores não finitos resultam em falha estruturada, sem conversão silenciosa para texto ou `null`.
- **Contexto:** o padrão permissivo do encoder Python produz os tokens `NaN`, `Infinity` e `-Infinity`, que não pertencem à gramática numérica JSON.
- **Motivo:** a ferramenta anuncia formato/validação JSON, então seu resultado textual deve ser JSON interoperável; entradas finitas mantêm exatamente a formatação anterior.
- **Evidência:** `test_format_json_contract.py` cobre valores finitos, NaN, os dois infinitos e dados não serializáveis; a mutação que restaura `allow_nan=True` é morta.
- **Base normativa:** [documentação Python 3.12 de `json`](https://docs.python.org/3.12/library/json.html) e [RFC 8259, §6](https://www.rfc-editor.org/rfc/rfc8259).
- **Limitação:** a mudança não implementa validação profunda de schema nem resolve questões de interoperabilidade de números finitos fora da faixa de consumidores.
- **Reversibilidade:** fácil; somente entradas que antes geravam tokens inválidos deixam de retornar sucesso.

## D-019 — Falha de serialização da cache key é cache miss, não interrupção

- **Decisão:** construir cache key apenas para ferramentas cacheáveis. Se a serialização de parâmetros falhar com `TypeError`, `ValueError`, `OverflowError` ou `RecursionError`, emitir `TOOL_CACHE_KEY_UNAVAILABLE`, ignorar lookup/store e executar o executor normalmente.
- **Contexto:** a chave era gerada antes do `try` do executor; parâmetros não serializáveis podiam lançar ao chamador, inclusive uma extensão extra que o schema ignorava. A mesma serialização era tentada mesmo com cache desativado.
- **Motivo:** a infraestrutura opcional de cache não deve alterar a semântica do executor nem rejeitar chaves extras que a API legada aceita; entradas não representáveis no cache simplesmente não são cacheadas.
- **Evidência:** `test_tool_cache_key_contract.py` verifica execução válida repetida sem cache e ausência de serialização para ferramenta não cacheável; mutações que removem o bypass e a guarda são mortas.
- **Limitação:** não restringe o custo da serialização de parâmetros muito grandes que são representáveis nem valida recursivamente os valores.
- **Reversibilidade:** fácil; chamadas afetadas só deixam de obter cache hit/store.


## D-020 — Orçamento prévio para geração de cache key

- **Decisão:** antes de `json.dumps`, percorrer iterativamente os parâmetros de ferramentas cacheáveis, estimando o texto JSON no formato padrão mais o prefixo do nome da ferramenta. Limites: 64 KiB, profundidade 64, 4.096 ocorrências/nós e 1.024 itens por contêiner; detectar ciclos. A pré-verificação só percorre tipos Python nativos exatos aceitos pelo encoder padrão (`dict`, `list`, `tuple`, strings, números, booleanos e `None`).
- **Falha/bypass:** excesso, ciclo ou tipo não percorrido em segurança emite `TOOL_CACHE_KEY_UNAVAILABLE`, ignora lookup/store e deixa o executor rodar; não rejeita a chamada nem valida schema recursivamente. `cacheable=False` continua evitando toda a geração da chave.
- **Compatibilidade:** para parâmetros elegíveis, manter `json.dumps(params, sort_keys=True)` e a fórmula SHA-256 existentes, preservando a identidade de chaves pequenas. Subclasses de `dict` continuam aceitas pela fronteira externa e pelo executor, mas bypassam cache; chaves extras continuam ignoradas conforme o contrato legado.
- **Contexto/motivo:** os limites de entrada do validator eram superficiais, e o orçamento de resultado armazenado não protegia o custo proporcional da ordenação/serialização da chave. A documentação Python 3.12 não define limites gerais de tamanho/profundidade do encoder nem limite máximo para fragmentos de `iterencode`; o preflight precisa ocorrer antes dele.
- **Evidência:** `test_tool_cache_key_contract.py` cobre compatibilidade de hash/hit, bypass sem chamar o encoder para bytes, profundidade, nós, cardinalidade de contêiner e ciclos, preservação de execução, subclass de `dict`, valor não serializável e ferramenta não cacheável. Cinco mutantes das guardas/detecção são mortos; validação local: 257/257 testes e mutation 42/42.
- **Limitação:** o budget cobre somente trabalho de formação da cache key; não restringe memória/custo do executor, nem limita a memória total do processo. Os dois checks oficiais da PR #28 passaram antes do merge em `main` no commit `fafcd95e6b40c5d51b34d344f164a9045279d8bb`; as métricas listadas são da validação local daquela branch.
- **Fonte:** [documentação oficial Python 3.12 do módulo `json`](https://docs.python.org/3.12/library/json.html).
- **Reversibilidade:** simples; entradas sobre o budget deixam de obter cache hit/store, mas continuam seguindo a execução normal.


## D-021 — Falha ao copiar resultado para cache não altera o sucesso do executor

- **Decisão:** se `copy.deepcopy` falhar ao preparar o armazenamento de um resultado elegível, emitir `TOOL_CACHE_STORE_UNAVAILABLE`, pular o armazenamento e devolver o `ToolExecutionResult` concluído; contabilizar a execução como sucesso.
- **Contexto:** resultado profundo dentro do limite estimado de bytes podia ultrapassar o limite de recursão do Python. A cópia era feita dentro do bloco amplo de tratamento de `execute_tool`, que convertia a falha da otimização em falha da ferramenta e descartava o resultado já calculado.
- **Motivo:** cache é uma otimização; falha ao copiar uma representação interna não deve alterar a semântica observável da execução original.
- **Evidência:** reprodução local com listas aninhadas de profundidade 600 (38.445 bytes estimados), teste `test_tool_cache_store_contract.py` e mutante que remove o fallback; métricas locais 258/258 testes e mutation 43/43.
- **Limitação:** a captura se restringe à cópia profunda antes do armazenamento; não limita o executor nem o uso global de memória. A intenção de aceitar subclasses em valores tipados aninhados permanece questão separada.
- **Reversibilidade:** fácil; em caso de falha apenas se perde o armazenamento/cache hit desse resultado.

## D-022 — Parâmetros built-in aceitam subclasses reais, com exceção bool/int

- **Decisão:** resolver nomes built-in conhecidos para classes reais e aceitar subclasses verdadeiras no schema do parâmetro. Para `int`, rejeitar `bool` explicitamente. Manter `any` e `object` como curingas e preservar a comparação legada por nome para tipos de schema desconhecidos.
- **Contexto:** `ToolValidator.validate_parameters` comparava `type(value).__name__` exatamente. Isso rejeitava uma subclasse `list` que o executor `list_operations` consegue usar; ao mesmo tempo, a comparação por nome podia confundir uma classe não relacionada chamada `list` com o built-in.
- **Motivo:** alinhar a compatibilidade com a semântica real das classes Python, evitando uma aceitação acidental de booleanos como inteiros e evitando que apenas um nome de classe satisfaça um schema built-in.
- **Evidência:** `test_tool_parameter_contract.py` cobre subclasse de lista de ponta a ponta, subclasse escalar, rejeição de `bool` para `int` e classe de nome falsificado; dois mutantes protegem os limites de subclasse e booleano.
- **Fundamentação:** a documentação oficial Python 3.12 de [`issubclass`](https://docs.python.org/3.12/library/functions.html#isinstance) define compatibilidade por subclasse; a documentação de [`bool`](https://docs.python.org/3.12/library/stdtypes.html#boolean-type-bool) nota que `bool` deriva de `int`, apesar de não ser semanticamente válido para esse parâmetro.
- **Limitações:** só o valor declarado é validado; não há schema recursivo dos membros de listas/dicionários. O preflight de cache tem política independente e pode ignorar o cache para subclasses não nativas, sem impedir a execução. Tipos de schema desconhecidos ainda usam o nome exato legado.
- **Reversibilidade:** fácil; a regra está isolada em `ToolValidator._matches_parameter_type` e pode ser ajustada sem alterar o formato público de `ToolDefinition`.


## D-023 — Limite de memória deve ser inteiro não negativo antes de qualquer backend

- **Decisão:** `RealHierarchicalMemory.retrieve` aceita `int` não booleano; valores negativos geram `ValueError`, tipos inválidos geram `TypeError` e `limit=0` retorna `[]` sem consultar FAISS ou SQLite.
- **Contexto:** SQLite interpreta `LIMIT` negativo como ausência de teto; o caminho FAISS podia rejeitar `k` negativo e cair no fallback SQL, que também retornava sem limite.
- **Motivo:** o parâmetro chamado `limit` não deve ampliar inadvertidamente o resultado para todo o corpus. A validação antes de selecionar backend mantém a mesma fronteira nos modos semântico e fallback.
- **Evidência:** reprodução com quatro registros: `limit=0` devolveu 0, `limit=1` devolveu 1 e `limit=-1` devolveu 4. `test_memory_sql_contract.py` cobre consultas vazias/por palavra, o ramo FAISS simulado, tipos não inteiros/booleanos e zero; dois mutantes protegem os guardrails.
- **Fonte:** [SQLite Language Reference — SELECT, seção LIMIT](https://www.sqlite.org/lang_select.html), que declara que limite negativo não impõe teto.
- **Limitação:** não foi imposto máximo para valores positivos altos, que podem devolver todos os registros existentes se o chamador pedir isso; também não é uma limitação global de memória.
- **Reversibilidade:** simples; callers inválidos recebem erro explícito, `limit=0` permanece válido e os demais limites positivos preservam o fluxo existente.

## D-024 — Falha ao copiar um cache hit deve virar bypass, não falha da ferramenta

- **Decisão:** se `copy.deepcopy(cached_result)` falhar durante um hit, remover a entrada e seu tamanho contabilizado, registrar `TOOL_CACHE_HIT_UNAVAILABLE` com o tipo da exceção e `cache_bypassed=true`, e continuar pelo executor. Só uma cópia concluída atualiza LRU e contadores de cache/sucesso.
- **Contexto:** antes da correção, a cópia ocorria fora do `try` do executor; uma exceção escapava de `execute_tool` e impedia a nova execução, embora o cache seja opcional.
- **Motivo:** uma falha interna da otimização não deve transformar uma chamada executável em exceção nem contar hit não entregue; descartar a entrada evita repetição do caminho defeituoso.
- **Evidência:** `test_tool_cache_hit_contract.py` injeta falha no hit e na tentativa de re-cache; valida execução real, contadores, evento e remoção de bytes/entrada. Dois mutantes protegem fallback e eviction. A documentação oficial de [`copy.deepcopy`, Python 3.12](https://docs.python.org/3.12/library/copy.html) descreve cópia recursiva e limitações envolvendo objetos recursivos; a regressão reproduz a falha de forma determinística por injeção.
- **Validação histórica pré-merge da branch sincronizada:** cache focado 9/9; unittest 271/271 (0 falhas/skips/XPASS); integração 30 aprovados + 1 skip FAISS opcional; cobertura 95/94/76/68%; mutation 55/55, sem sobreviventes/não aplicadas; Bandit 131 LOW, sem MEDIUM/HIGH. Ruff, compileall, actionlint, zizmor, auditorias AST/realidade/gaps e CLIs dos benchmarks de capacidade/POMDP v2 passaram; o POMDP v2 manteve 128/128 casos dentro de `1e-12` e rejeitou 4/4 controles inválidos.
- **Limites:** cobre especificamente a cópia do resultado no cache hit; o fallback de armazenamento é independente. A corrida TOCTOU de parâmetros foi resolvida pelo snapshot registrado em D-025/PR #33; falhas do logger continuam fora do escopo.
- **Reversibilidade:** simples; basta restaurar o caminho de erro anterior, removendo também o evento/eviction, para reverter o comportamento.

## D-025 — Um snapshot JSON limitado alinha a chave e a execução da ferramenta

- **Decisão:** para parâmetros `dict` de ferramentas cacheáveis, construir um snapshot limitado por valor somente de estruturas JSON estritas reconhecidas. O mesmo snapshot é usado para validação do schema, guards semânticos, cache key e executor. A ordem é snapshot → validação/guards → cache key → lookup → executor; por exemplo, o limite de tamanho de `math_calculate` deve rejeitar a entrada antes da serialização da chave.
- **Contexto:** formar a chave a partir de `params` mutável e depois validar/executar o objeto original permite que uma mutação entre essas fases associe resultado a uma chave que descreve outro valor.
- **Motivo:** tornar explícita a semântica por valor e remover a divergência temporal entre a representação cacheada e o valor efetivamente validado/executado, sem deixar que a otimização altere a execução de valores que não podem ser snapshotados com segurança.
- **Fallback:** ciclo, valor não JSON, subclass/container não reconhecido ou exceder os budgets faz bypass da cache e mantém validação/execução com o objeto original. Se a criação da chave falhar depois de um snapshot válido, somente lookup/store são ignorados; validação e execução continuam usando o snapshot.
- **Evidência:** `test_tool_cache_snapshot_contract.py` verifica snapshot idêntico nas três fases, mutação do original depois da preparação da chave, mutação in-place isolada, aliases compartilhados copiados como valores independentes e bypass fora do JSON estrito; `test_tool_cache_key_contract.py` cobre budgets/ciclos em `dict` e `list`. `test_math_calculate_resource_limits.py` protege a rejeição de expressão superdimensionada antes da cache key. Validação local do head original da PR #33 (pré-sincronização da PR #32): suítes focadas 9/9; unittest 269/269; integração 30 aprovações e 1 skip opcional FAISS; cobertura 95/94/76/68%; mutation gate 53/53 mortas, 0 sobreviventes/não aplicadas; Bandit 131 LOW e 0 MEDIUM/HIGH, triagem verificada; Ruff, compileall, actionlint, zizmor, auditorias AST/realidade/gaps e benchmarks de capacidade/POMDP v2 passaram.
- **Limitações:** identidade/aliasing e mutações in-place do objeto original não são preservados. A travessia não sincroniza o produtor: substituição de valor com o mesmo tamanho durante a própria cópia pode produzir um snapshot misto. Depois de construído, esse mesmo snapshot é usado para chave, validação e executor; consumidores que precisem de um instante atomicamente consistente devem sincronizar a origem. O limite de cache não é teto de memória global.
- **Convivência de branches:** a PR #33 foi mesclada primeiro em `main` no commit `62f6af14a2ad1d3659a4a5940e713c588513bf9b`; a PR #32 foi mesclada em seguida no commit `b07254307a23cdaef68f7c2b0d23010ac0827580`. D-024 e D-025 coexistem em `main`.
- **Base técnica:** [documentação oficial Python 3.12 do módulo `json`](https://docs.python.org/3.12/library/json.html).
- **Reversibilidade:** fácil; entradas fora do snapshot limitado apenas deixam de obter cache hit/store e continuam no caminho normal de validação/execução.

## D-026 — `search_episodes` exige limite inteiro não negativo

- **Status:** implementada e incorporada à `main` pela PR #34, merge commit `51373dc77179e4edd094df14290f91aa9c8d8060`.
- **Decisão:** `RealEpisodicMemory.search_episodes` valida `limit` na entrada: aceita `int` não booleano, rejeita tipos inválidos com `TypeError`, negativos com `ValueError` e retorna `[]` para zero antes de lock ou SQL. Limites positivos preservam o comportamento existente; nenhum teto positivo novo é imposto.
- **Contexto:** o método encaminhava o valor diretamente para SQLite. Um `LIMIT` negativo significa ausência de limite e pode retornar todos os episódios do status consultado; `bool` também é subclasse de `int` e era aceito como 0/1.
- **Motivo:** impedir que um parâmetro chamado `limit` amplie inadvertidamente a consulta e alinhar a fronteira episódica ao contrato de `RealHierarchicalMemory.retrieve` (D-023).
- **Evidência:** a reprodução com dois episódios fechados retornou os dois para `limit=-1` e um para `limit=True`. `test_episodic_memory_search_limits_contract.py` cobre os dois caminhos de query, validação antes de SQL, zero sem consulta e limite positivo; três mutantes direcionados protegem tipo, negativo e retorno rápido para zero. Validação completa: unittest 275/275; integração 30 aprovados + 1 skip opcional; cobertura 95/94/76/68%; mutation 58/58 mortas, sem sobreviventes/não aplicadas; Bandit 131 LOW e nenhum MEDIUM/HIGH. Ruff, compileall, actionlint, zizmor, auditorias AST/realidade/gaps e benchmarks oficiais passaram. POMDP v2: 128/128 dentro de `1e-12` (erro máximo `2.7755575615628914e-16`) e 4/4 controles inválidos rejeitados.
- **Fonte:** [SQLite Language Reference — SELECT, seção LIMIT](https://www.sqlite.org/lang_select.html), que especifica que valor negativo não impõe teto.
- **Limitação:** limites positivos altos continuam permitidos e podem selecionar todos os episódios existentes; esta decisão não cria teto de memória nem altera query/status.
- **Reversibilidade:** simples; remover a validação restaura o comportamento anterior, inclusive `LIMIT < 0` sem teto.

## D-027 — Fatos temporais como livro-razão de eventos encadeados (proposta, branch isolada)

- **Status:** proposta em branch `feat/temporal-fact-ledger-2026-10-17`; não mesclada. Mesclar somente com autorização específica.
- **Decisão:** módulo novo `core/temporal_facts.py` (`TemporalFactStore`), somente biblioteca padrão, em vez de estender `RealKnowledgeGraph`. Fatos têm janela de validade `[valid_from, valid_to)` e `recorded_at`; invalidar é anexar um evento `close` a um log encadeado por SHA-256, nunca editar ou apagar. O estado atual é uma projeção do log e `known_at` reconstrói a crença passada.
- **Contexto:** `resolve_conflicts` nunca encontra versões múltiplas porque `add_entity` sobrescreve a entidade; o grafo não tem noção de validade nem de proveniência.
- **Motivo:** separar tempo do fato de tempo de registro permite correção retroativa sem reescrever o passado. Apenas predicados declarados `functional` substituem o valor anterior; os demais acumulam, para não destruir fatos multivalorados.
- **Evidência:** `test_temporal_facts_contract.py` cobre janelas semiabertas, `known_at`, inserção retroativa, retração, corroboração idempotente, round-trip de snapshot, adulteração/remoção/reordenação/truncamento, invariantes aleatórios e regressões para metadados JSON inválidos, watermarks após timestamp inválido e referências `superseded_by` incoerentes. A suíte completa mediu 303 testes aprovados; a integração mediu 30 aprovados e 1 skip opcional; cobertura combinada do módulo: 93% (piso 90%). Mutation testing específico para este módulo não foi medido nesta rodada.
- **Referência:** modelo bi-temporal do Graphiti/Zep (`valid_at`/`invalid_at` e `created_at`/`expired_at`), com a diferença de que aqui a detecção de conflito é determinística, por predicado funcional, e não feita por LLM.
- **Limitações:** o mais recente vence, sem arbitragem por confiança; truncamento final só é detectado com `expected_head` guardado fora do arquivo; consultas com `known_at` reconstroem a projeção (O(eventos)); ainda não há persistência SQLite nem integração com `RealKnowledgeGraph`.
- **Reversibilidade:** simples; o módulo é isolado e nenhum código existente o importa.

## D-028 — Aresta NetworkX acumula os tipos de relação do mesmo par de nós

- **Status:** proposta no mesmo branch.
- **Decisão:** `RealKnowledgeGraph.add_relation` acumula os tipos em `relations` na aresta do `DiGraph` (`relation` continua sendo a última, por compatibilidade); atributos estruturais prevalecem sobre propriedades homônimas do chamador.
- **Contexto:** `DiGraph` guarda uma aresta por par de nós; adicionar `mora_em` e depois `trabalha_em` entre os mesmos nós deixava 1 aresta com o atributo da última, enquanto `relation_index` registrava 2. O caminho de fallback (sem NetworkX) não tinha o problema.
- **Evidência:** `test_knowledge_graph_contract.py` cobre relações múltiplas e propriedades chamadas `relations`; os testes do caminho NetworkX passaram com NetworkX 3.6.1. A dependência está agora no lock de CI com hashes, de modo que o caminho `DiGraph` é exercitado no gate.
- **Limitação:** o grafo ainda não distingue relações repetidas por tempo; isso é escopo de D-027.
- **Reversibilidade:** simples; remover o acúmulo restaura o comportamento anterior.

## D-029 — Contador de testes derivado do manifesto (`tests: CURRENT_TESTS`)

- **Status:** proposta na branch `fix/handoff-counter-decoupling` (hipótese operacional até revisão humana).
- **Decisão:** os blocos `NEXUS-CURRENT-STATE` declaram `tests: CURRENT_TESTS`; `tools/state_consistency_audit.py` resolve a sentinela para `verification.tests.executed` do manifesto da mesma execução, como já fazia com `commit: HEAD` e `ci_run: CURRENT_RUN`. Cada sentinela passa a valer só no próprio campo; números literais continuam exigindo igualdade exata.
- **Contexto:** todo PR que adicionava teste editava `tests: N` em quatro documentos; PRs independentes conflitavam entre si (ex.: #52 × #53), embora cada um estivesse limpo contra `main`.
- **Alternativas excluídas:** tolerância `>=` (aceita contagem desatualizada e deixa de detectar remoção de testes); fonte única em arquivo versionado (desloca o conflito para esse arquivo); fragmentos `handoff/` sozinhos (não removem o contador exigido pelo gate). Fragmentos podem ser adotados depois, de forma independente.
- **Evidência:** `test_state_counter_sentinel_contract.py` (6 testes) falhou com 12 falhas antes da correção e passa depois; suíte completa 309/309 e `state_consistency_audit.py` aprovado localmente em 21/10/2026 (Python 3.13.5; CI hospedado não verificado).
- **Limitação:** o número de testes deixa de ser legível nos documentos; a fonte passa a ser o artefato `nexus-state-manifest` do CI. A garantia do gate (claims atuais coerentes com a execução, execução aprovada) é preservada; ele continua não provando validade semântica dos testes. `bandit_low` continua literal (muda raramente).
- **Reversibilidade:** simples; reverter o commit restaura literais.
## D-029 — Exceção B101 somente para guarda direta do módulo

- **Decisão:** `tools/embedded_assert_audit.py` procura a comparação convencional `__name__ == '__main__'` somente em `ast.Module.body`, preservando o predicado existente e as faixas de linhas do corpo positivo. Guardas em função, função assíncrona, classe ou outro bloco não criam exceções. A busca de todos os `ast.Assert` continua recursiva e independente dos findings Bandit.
- **Contexto:** em `d435083bb4c893a58128cee6cfa00f65bba7fe02`, `ast.walk` aceitava uma guarda dentro de `helper()` como demonstração do módulo, deixando `assert False` sem finding passar com `ok=True`.
- **Evidência:** sete novos métodos de regressão, incluindo nove contextos aninhados com/sem B101 e com/sem demonstração legítima adicional; o mutante `embedded_assert_only_module_level_guards` restaura `ast.walk` e é morto. Comandos, resultados locais e limites estão em `CONTINUATION.md` e `NEXUS_EVIDENCE.md` na rodada de 2026-10-20.
- **Limites:** verificação sintática de localização, não análise de fluxo, segurança dos asserts ou validação do schema/filename do relatório Bandit. Conteúdo dentro da faixa de uma guarda legítima mantém a exceção anterior; `else` fica fora. Não se ampliam as formas de comparação aceitas, nem se altera a triagem separada de escopos de `tools/security_triage.py`.
- **Reversibilidade:** simples; uma troca de iteração, acompanhada das regressões e do mutante. Não muda workflow, núcleo, dependências ou API pública.

## D-031 — Metadados temporais limitados a 128 contêineres JSON

- **Status:** proposta na branch `cursor/temporal-snapshot-hardening-limpa-6995`, base `ccdf7a75f4fb26c0def57a196569da65bb38f06b`. Não mesclada. Substitui a parte própria da draft #214. A #214 descrevia a mesma decisão nas branches `fix/temporal-export-snapshot-recursion-20261121`, `fix/temporal-export-digest-subclass-20261121` (base `70b2dcfa113ba724d714db133b44941d9d293962`) e `fix/temporal-export-container-subclass-20261121` (base `0abc63a7ec414dc815228b96a1a32152cbffe6fe`).
- **Decisão:** `TemporalFactStore.assert_fact` rejeita, antes da transação, metadata com mais de 128 contêineres aninhados `dict`/`list`. `from_snapshot` aplica o mesmo limite aos metadados de eventos `assert` em entrada `dict` ou JSON, antes de aplicar o evento. O scanner conta `dict`/`list` e `tuple` (array em snapshot Python nativo), inclusive subclasses, usando operações-base. Depois de validar a profundidade, `from_snapshot` canonicaliza em `dict`/`list`/`tuple` nativos o metadata que contenha subclasses, antes do digest e da cópia/replay; metadata nativo mantém os mesmos valores e hashes. Profundidade 128 permanece válida; schema do snapshot inalterado.
- **Contexto:** sem o limite de escrita, metadados profundos podiam ser anexados e falhar mais tarde em `export_snapshot` durante `copy.deepcopy`. Depois da guarda de escrita, a restauração ainda aceitava metadata de profundidade 129 tanto em snapshot `dict` quanto JSON; após restaurar, a exportação completava com os mesmos 129 níveis, violando o novo contrato. No fluxo de restore, um teste de integração também reproduziu que o digest era calculado antes da guarda: subclasses profundas de `dict`/`list` executavam métodos sobrescritos e deixavam `RuntimeError` escapar.
- **Motivo:** aplicar a mesma fronteira em ambos os caminhos de entrada e impedir que métodos sobrescritos de containers subclassificados sejam executados durante serialização/cópia. O conteúdo JSON dos containers é preservado; identidade e comportamento customizado de subclasses não são parte do formato do snapshot.
- **Evidência:** revalidação de 2026-11-25 em Python 3.12.3, sobre a `main` que já contém a #219. RED: profundidade 129 aceita na escrita (`ValueError` não levantado, dois subcasos); fronteira de containers com 4 `RuntimeError` e 1 controle nativo aprovado; o contrato de restore falhou na coleta com `ImportError: cannot import name '_check_metadata_depth'`, desvio autorizado em lugar das 8 falhas comportamentais registradas na draft #214. GREEN: 11/11 nos três contratos novos; bateria `test_temporal*.py` 78/78, incluindo `test_temporal_number_finiteness_contract.py`; contratos adjacentes de profundidade/atomicidade 17/17. Suíte `tools/test_summary.py` com `LC_ALL=C`: 1710 executados, 0 falhas, 0 skips, 5 expected failures, `result: passed`, exit 0. Ruff 0.17.1, compilação e `git diff --check` passaram. Mutação direcionada 91/91 mortos; o catálogo não tem mutante de `core/temporal_facts.py`. Bandit 139 LOW, triagem `--check` exit 0. Os números 80/87/92 e 1.678/1.679/1.684 citados na draft #214 não foram reexecutados e não são resultado deste commit.
- **Limitação:** clientes com metadata acima de 128 recebem `ValueError`; metadata subclassificado é restaurado como containers nativos e não mantém identidade/overrides. Ciclos e métodos de objetos-folha customizados não foram ampliados. Sem CI hospedada nem Python 3.11/3.13. A suíte em `LC_ALL=en_US.UTF-8` falhou 1 teste preexistente de `test_timeout_margin_contract.py`; os arquivos desse teste não fazem parte deste diff e o mesmo teste passa com `LC_ALL=C`. Bandit LOW não é clearance de segurança.
- **Reversibilidade:** simples; ajustar `_MAX_METADATA_DEPTH` com os contratos de escrita, restore, atomicidade e round-trip, repetindo a suíte e avaliando a exportação no novo limite.

## D-030 — Integração temporal do grafo é opt-in e nasce desligada

- **Status:** proposta na branch `cursor/temporal-graph-injection-d00c`. Não mesclada.
- **Decisão:** `RealKnowledgeGraph` ganha `temporal_store: Optional[TemporalFactStore] = None`, só por keyword. Com store, `add_relation` chama `assert_fact` antes de criar entidade ou aresta; `source` e `valid_from` também são keyword-only. `relations_as_of` e `current_relations` devolvem a projeção do store e levantam `RuntimeError` se o store é `None`. Outro tipo levanta `TypeError` na construção. Propriedades da relação ficam na aresta e não viram `metadata` do fato. O grafo não apaga a relação antiga.
- **Contexto:** D-027 isolou o livro-razão. D-028 acumula tipos na aresta e ainda não distingue repetição por tempo. O `#38` fez a injeção numa base 256 commits atrás de `351af8f` e conflita em `tools/targeted_mutation.py` e nos documentos de handoff.
- **Alternativa excluída:** flag `NEXUS_*` para ligar o store. Os ambientes existentes são `NEXUS_DEBUG` e `NEXUS_INTEGRATED_SUMMARY`, não um interruptor de subsistema. Também ficou de fora editar `core/temporal_facts.py` para fundir `close`+`assert` numa linha só.
- **Evidência:** `test_temporal_graph_integration_contract.py`. RED no `7500328` (11 testes, 10 erros, 1 falha, exit 1). Depois, o mesmo contrato e o contrato legado do grafo: 16/16. Suíte `LC_ALL=C`: 1360 testes, 5 falhas esperadas, exit 0. Núcleo 69% de ramo; `temporal_facts.py` 94% sem edição. Mutação direcionada 80/80 sem mutante novo destas linhas. Comandos e limites na rodada de 2026-11-05 de `CONTINUATION.md`.
- **Limitação:** sem store, o grafo segue sem janela de validade. Com store, a substituição funcional emite `close` e `assert` (duas linhas) dentro de uma chamada; isso é o rastro, não uma edição silenciosa. Não há SQLite, `known_at` na API do grafo nem arbitragem por confiança. Conflito com a fila aberta do monólito não foi resolvido.
- **Reversibilidade:** simples; remover o parâmetro e os dois métodos restaura o construtor de `351af8f`. Chamadas posicionais e `hierarchical_memory=` continuam válidas.

## D-032 — Persistência SQLite opt-in para `TemporalFactStore`

- **Status:** candidata na branch `feat/temporal-sqlite-ledger-20261206`, baseada em `origin/main=8e6792fefb9baa5e946b15c8597577d574092b1f`; as evidências descritas são locais e não substituem checks hospedados. `db_path=None` preserva o modo em memória.
- **Decisão:** quando `db_path` é informado, persistir eventos em `temporal_fact_events`, com sequência, hashes encadeados e JSON canônico; gatilhos SQLite recusam `UPDATE`/`DELETE` nesses eventos. Escritas usam `BEGIN IMMEDIATE` e atualizam `expected_head` na mesma transação. Reabertura valida schema, configuração dos predicados funcionais e cadeia; `refresh()` reconcilia outras conexões; `close()` e o context manager fecham a conexão.
- **Contexto:** D-027 criou o ledger em memória; a persistência não deve tornar SQLite obrigatório nem mudar o grafo temporal opt-in de D-030.
- **Evidência:** o novo contrato `test_temporal_sqlite_persistence_contract.py` passou 9/9; `python3 -m unittest discover -p 'test_temporal*.py'` passou 91 testes, 1 skip; a suíte completa final passou 1.799 testes, 9 skips e 5 expected failures. Cobertura: total 84%, `core/temporal_facts.py` 92%; os pisos do workflow passaram. A primeira execução completa teve uma falha temporal em `test_mw8_planning_time_p95` (0,107464 s vs. limite 0,10 s) durante execução concorrente do catálogo de mutação; o teste isolado passou e a repetição completa sem concorrência passou. Interferência de carga é hipótese, não causa demonstrada.
- **Limitação:** `expected_head` fica no mesmo arquivo SQLite que os eventos. Isso detecta inconsistência/truncamento quando a âncora persiste, mas não protege contra quem possa reescrever o arquivo inteiro, alterar o estado ou remover gatilhos. O catálogo existente morreu 94/94 mutantes, porém não contém mutações dos novos caminhos SQLite; não se reivindica cobertura de mutação específica. Sem CI hospedado nem execução em Python 3.11/3.13.
- **Reversibilidade:** o modo persistente é opt-in e não adiciona dependência além de `sqlite3`; remover o caminho SQLite preserva clientes no modo padrão em memória, mas não oferece migração para bancos já criados.

## D-033 — Extração do budget cognitivo com fachada preservada

- **Status:** candidata local na branch `feat/cognitive-budget-extraction-20261215`, baseada em `ecf74ed67cda87a9f552dd5c480c71de953c6ed3`; não publicada.
- **Decisão:** definir `ResourceType` e `RealCognitiveBudgetEnforcer` em `core/cognitive_budget.py`, e reexportar pela fachada `core.constitutional_brain` os mesmos objetos. A mudança é uma extração, não uma nova política de orçamento.
- **Contexto e motivo:** separar este componente do núcleo monolítico com um diff pequeno, conservando os usos legados e o comportamento observado; reduzir acoplamento estrutural é uma intenção, não um benefício de desempenho medido.
- **Evidência:** `test_cognitive_budget_extraction_contract.py` cobre identidade dos reexports, import isolado/reflection, pickles novos e legados, limites iniciais, sessão, `request_budget` sem consumo, `consume` e `get_status`. A comparação dos ASTs das classes com a base confirma corpos idênticos.
- **Limites:** `request_budget` consulta, mas não consome; `consume` incrementa mesmo acima do limite configurado; não há persistência. Novos pickles apontam para `core.cognitive_budget`, enquanto o contrato cobre a leitura dos globals legados pela fachada. Estes contratos e métricas de cobertura não demonstram cognição geral, qualidade de orçamento em produção ou ganhos de modularidade medidos.
- **Reversibilidade:** a movimentação de código é pequena; uma reversão deve manter a rota de importação necessária a pickles já gravados pelo módulo extraído.


## D-034 — Extração local do sistema emocional com fachada compatível

- **Status:** extração local na branch `feat/emotion-extraction-20261216`, base `a6d7a8280ef01f3fac9526f93954f0cdcc76527a`; commit de extração `206050291cf2f6eba14f11fd1335b957fe919ba6` e correção local do contrato AST `04ba3b3d09a4404cd8d38b7df6053b1d0398e1c0`. A PR #271 permanece draft no primeiro commit até novo push; sem merge.
- **Decisão:** definir `EmotionType`, `EmotionalState`, `EmotionalTrigger`, `EmotionTransition`, `EmotionRecognizer`, `EmotionPredictor` e `RealEmotionSystem` em `core/emotion_system.py`, reexportando pela fachada `core.constitutional_brain` os mesmos objetos. A extração mantém o comportamento heurístico observado, sem introduzir política emocional nova.
- **Contexto e motivo:** os sete tipos formam um bloco coeso. Na busca do código de produção deste checkout, não foram encontrados consumidores diretos preexistentes fora da fachada; `RealEmpathySystem` permanece no monólito e usa os reexports. O contrato novo `test_emotion_system_extraction_contract.py` é um consumidor de teste externo intencional, pois importa `core.emotion_system` para verificar sua fronteira isolada. `RealEmotionalMemoryWeighting`, em `core/cognitivo/emotional_memory_weighting.py`, não importa o sistema emocional: consome estruturalmente campos do estado.
- **Evidência:** `test_emotion_system_extraction_contract.py` teve RED estrutural na base (10 testes: 8 falhas, 1 erro estrutural e 1 caracterização legada aprovada) e GREEN 10/10 após a extração. Os fingerprints AST canônicos são tuplas estruturais recursivas, excluem `type_params` e normalizam whitespace final em docstrings, não dependendo da formatação de `ast.dump`. O run CI `49709929303` falhou no gate principal e em Python 3.13 nos sete subcasos de hash; Python 3.12, três shards de mutação e replay do Agent passaram. A correção local `04ba3b3d09a4404cd8d38b7df6053b1d0398e1c0` passou `pytest -q test_emotion_system_extraction_contract.py` com 10 testes/30 subtestes em Python 3.12, além de Ruff, compilação e diff check. O fixture histórico de `EmotionalState`/`EmotionType`, seis payloads sintéticos de caminho legado e round-trips novos cobrem os sete símbolos. A suíte completa 2.007 e o conjunto ampliado 78/78 precedem esse ajuste; CI pós-correção pendente.
- **Limites:** ainda não há CI verde após a correção AST nem execução local em Python 3.13; a suíte completa 2.007 e os 78 testes focados não foram repetidos após o ajuste. As classes continuam heurísticas de estado, não medição psicológica validada, diagnóstico ou inferência comprovada de emoção real; a busca de consumidores cobre este checkout, não clientes externos.
- **Reversibilidade:** pequena; para reverter a extração preservando pickles novos, restaurar as definições na fachada e manter `core.emotion_system` como shim de compatibilidade com os mesmos nomes.

- **Atualização posterior do estado remoto (2026-12-16):** a PR #271 foi merged em `main` em `2026-12-16T11:02:10Z`, merge commit `327bb8013aae2fb312880f698bdd78e47f21215f` ([PR #271](https://github.com/pedromiorini/Nexus/pull/271)). O bullet de status acima é mantido como registro histórico do estado observado antes do merge.

## D-035 — Extração local de `CognitiveEmpathizer` com fachada compatível

- **Status:** commit local `e77dc8e623335d4a9f7d83bb1e22811afe278f31` na branch `work/continuation-after-271-20261216`, baseada em `7a0f9200fcd2676f1914db14fc13c6bd1bef29c9`; o commit inicial inclui o claim ativo da §9C. Push e draft PR ainda pendentes.
- **Decisão:** definir `CognitiveEmpathizer` em `core/cognitive_empathizer.py` e reexportar pela fachada `core.constitutional_brain` o mesmo objeto. A mudança move a definição, sem alterar o contrato observado nem o wiring de `RealEmpathySystem`.
- **Contexto:** o módulo requer apenas `typing`, importa sem carregar a fachada e recebe o ToM por injeção. A busca de produção no checkout encontrou `RealEmpathySystem` como consumidor; ele permanece no monólito.
- **Evidência:** `test_cognitive_empathizer_extraction_contract.py` cobre a descoberta pelo inventário da auditoria, identidade/reflection, import isolado, comportamento e pickles legados/novos. A comparação AST coincide com a base após normalizar whitespace final apenas nos docstrings. O contrato mais os três grupos de auditoria passaram 34/34; a suíte completa passou 2.022 testes, 9 skips e 5 expected failures. Ruff, compilação e `git diff --check` passaram.
- **Limites:** a rotina seleciona a primeira chave de crença e compõe strings heurísticas; isso não valida estados mentais reais nem demonstra empatia. Evidência local em Python 3.12; sem CI hospedada, Python 3.11/3.13 ou mutation testing específico.
- **Reversibilidade:** restaurar a definição na fachada preservando `core.cognitive_empathizer` como shim, para manter compatibilidade com novos pickles.


## D-036 — Extração do roteador de atenção com fachada compatível

- **Status atual:** integrada à `main` pela squash merge da PR #275, registrada no commit `38fb4ed09ed0c2dc7d4b53f42c53d9d1e622fac4` (`Extract attention routing module (#275)`); `origin/main` foi confirmada nesse mesmo hash na continuação desta rodada.
- **Histórico da execução local:** a extração foi preparada na branch `feat/real-attention-routing-extraction-20261217` sobre a base `62c7815b6e6139077aeb62b01c578082dad61e2a`; o estado pré-PR está descrito na rodada local de `CONTINUATION.md`.
- **Decisão:** definir `AttentionRequest`, `AttentionRoute`, `AttentionAllocation` e `RealAttentionRoutingSystem` em `core/attention_routing.py`, reexportando os mesmos objetos pela fachada `core.constitutional_brain`. O wiring de `CompleteNexusBrain` foi preservado; a extração move o bloco sem alterar intencionalmente a lógica ou adicionar validação.
- **Contexto:** a inspeção do checkout encontrou `CompleteNexusBrain` como consumidor da classe fora do bloco. O módulo extraído usa bibliotecas padrão e importa sem carregar a fachada, NumPy ou Vita; a fachada mantém o perfil de importação observado na base.
- **Evidência:** os fingerprints AST das quatro classes coincidem com a base. `test_attention_routing_extraction_contract.py` passou 10/10; RED na base registrou 7 falhas estruturais, 1 erro por ausência do módulo e 2 caracterizações legadas aprovadas. A suíte completa local passou 2.032 testes, 9 skips e 5 expected failures; o grupo final de auditoria/estado passou 90/90. Ruff, compileall e `git diff --check` passaram. A auditoria repetida gerou bytes idênticos: SHA-256 de `AUDIT_REALITY_REPORT.md` `b77906bf0fba1f5e09cc29f40c65bfc0cd1086b5acde82c356712ad4453fe9d1` e de `audit_reality.json` `9af740ac4d0cf313ca16fbac198426d68f620c971f32ae03f1ee7e925f124714`.
- **Limites:** evidência local em Python 3.12.3; sem CI hospedada, Python 3.11/3.13, Bandit, coverage, suíte integrada do demo ou mutação direcionada. Pickles foram testados com fixture legado e round-trip novo no mesmo processo, não em subprocesso limpo; o teste do wiring confirma construção e referências, não chama `think()`. O contrato não demonstra capacidade cognitiva geral.
- **Reversibilidade:** restaurar as definições na fachada e manter `core.attention_routing` como caminho compatível com pickles já criados pelo módulo extraído.

## D-037 — Escopos exatos e reautorização por efeito em `RealToolUse`

- **Status:** candidata local e unstaged na branch `work/delegated-authorization-contracts-20261220`, baseada em `7e0b7e6ecc686cd09456a3a2d87051f14bd81d0c`; sem commit ou publicação.
- **Decisão:** representar capacidades como pares exatos e imutáveis `(resource, operation)`; aceitar escopo-filho apenas quando for subconjunto válido do pai. `run_effect_sequence` reautoriza imediatamente antes de cada efeito. `RealToolUse` liga o grant legado ao par exato ferramenta/`permission_level`, mantém o snapshot da chamada e sincroniza a checagem final com o callback local síncrono sob o lock de permissão. No cache, um lock externo abrange gate, callback e avaliação da expressão de retorno de `execute_tool`. Uma revogação concorrente de outra thread bloqueia o gate ou aguarda o efeito/caminho de cache coberto terminar.
- **Contexto:** os grants anteriores eram indexados apenas por nome e não vinculavam o nível; o dispatch e cache não tinham uma fronteira compartilhada de autorização por efeito.
- **Evidência:** RED antes da integração mostrou uma falha de alargamento de nível e ausência do runner no dispatch. Revisões independentes encontraram corridas gate→callback e callback do cache→retorno. Três testes com barreiras usam `RLock` instrumentado para observar a tentativa de aquisição e registrar se outra thread ainda detém o lock no instante da tentativa, sem atraso fixo. Validação final: contrato dedicado 18/18; nove módulos relacionados 66/66; cinco testes de consistência documental 65/65; suíte completa 2.085 testes em 156,324 s, 9 skips e 5 expected failures. Ruff, compilação, Bandit focalizado e `git diff --check` passaram.
- **Limites:** o grant continua sem principal/emissor autenticado, cadeia de delegação, expiração ou identificador independente do nome da ferramenta. Não há criação de grant filho nem sink remoto; o runner genérico não torna check e sink atômicos e um adaptador remoto precisará validar no próprio sink. Os executores integrados atuais são locais e síncronos; CI hospedada, matriz Python e mutação específica não foram executadas.
- **Reversibilidade:** pequena e local; reverter o novo módulo, wiring e contratos restaura o comportamento anterior, sem migrar estado persistido.
