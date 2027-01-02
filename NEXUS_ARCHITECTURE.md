# Nexus — Arquitetura observada

## Visão de camadas

```text
Entradas e contratos
        ↓
CentralRouter / componentes do core
        ↓
Memória, recuperação, episódios, swarm, multimodalidade e planejamento
        ↓
Vita / SQLite / diagnósticos
        ↓
Ferramentas de auditoria e CI
```

## Responsabilidades

| Área | Local | Responsabilidade observada | Limite |
|---|---|---|---|
| Roteamento | `core/constitutional_brain.py` (fachada) + `core/router_policy.py` | registra e direciona requisições; o helper calcula a decisão bloqueante fail-closed | núcleo monolítico e dependente de componentes experimentais; a extração preserva a política observada |
| Roteamento de atenção | `core/attention_routing.py` (reexportado por `core.constitutional_brain`) | fila por prioridade/urgência, destinos por palavras-chave, cálculo do score e alocação igualmente dividida | heurísticas lexicais e score aritmético; `avg_routing_score` é uma média recursiva, não a média global dos scores; não mede atenção validada |
| Introspecção | `core/introspection_engine.py` (reexportado por `core.constitutional_brain`) | tipos de estado, insight e trace; `RealIntrospectionEngine` registra estados/processos, heurísticas de padrões/vieses, recomendações e estatísticas; `CompleteNexusBrain` é o consumidor | regras determinísticas com janelas de até 10 estados/5 traces e limiares fixos; confiança é heurística, não medida cognitiva validada |
| Budget cognitivo | `core/cognitive_budget.py` (reexportado pela fachada) | tipos de recurso, limites/uso em memória, sessão, consulta e incremento | `request_budget` consulta sem consumir; `consume` incrementa sem aplicar o limite; sem persistência |
| Geração de perguntas | `core/question_generator.py` (reexportado pela fachada) | dataclass `Question` e geração por templates de perguntas iniciais e follow-up | escolha usa aleatoriedade pseudoaleatória; `previous_answer` não afeta o follow-up |
| Processamento discursivo | `core/discourse_processor.py` (reexportado por `core.constitutional_brain`) | `DiscourseStructure` e relações entre segmentos | relações por marcadores lexicais e coerência por overlap de tokens; referência a RST não significa parser formal |
| Análise linguística | `core/language_analysis.py` (tipos reexportados por `core.constitutional_brain`; `RealLanguageUnderstandingSystem` permanece no core) | dataclasses `LanguageAnalysis`/`IntentRecognition`, `SemanticParser` e `PragmaticsAnalyzer` | heurísticas lexicais, não parsers formais; contexto não altera implicaturas e `theory_of_mind` é armazenado, mas não usado |
| Emoções | `core/emotion_system.py` (tipos reexportados por `core.constitutional_brain`) | `EmotionType`, estados/gatilhos/transições, reconhecimento e predição | heurísticas lexicais e modelo PAD; não é medição psicológica validada nem diagnóstico |
| Empatia cognitiva | `core/cognitive_empathizer.py` (`CognitiveEmpathizer`, reexportado por `core.constitutional_brain`) | obtém campos do modelo ToM e monta uma representação de perspectiva e respostas textuais | seleciona a primeira crença na ordem de inserção; templates heurísticos, não inferência validada de estados mentais |
| Fila | `core/deferred_task_queue.py` | prioridade, retry, capacidade, snapshots | snapshot não é persistência física nem exactly-once |
| Memória | `core/hierarchical_memory.py` (reexport em `core/constitutional_brain.py`) | armazenamento e fallback SQL parametrizado | busca semântica depende de dependências opcionais |
| Validação de ferramentas | `core/tool_validator.py` (reexport no core) | valida definições, parâmetros, tipos e orçamento de timeout; consulta a política de permissão | filtros por texto são heurísticos; não é sandbox nem substitui o gate no executor |
| Política por capacidade/efeito | `core/authorization_policy.py` (integrada a `RealToolUse`) | compara escopos imutáveis por pares exatos; gate e callback local síncrono compartilham o lock de permissão; no cache, lock externo cobre gate até retorno de `execute_tool` | não autentica principal/emissor, cria grant delegado nem torna atômico o check e um sink externo |
| Recuperação por objetivos | `core/goal_conditioned_retrieval.py` (reexport no core) | filtra e ordena IDs candidatos com prioridades e sinais de relevância ligados a objetivos explícitos | pontuação usa heurísticas simples de palavras-chave e só avalia candidatos fornecidos |
| Clustering de reminiscência | `core/reminiscence_bump.py` (reexport no core) | calcula agrupamentos temporais, faixas etárias e estatísticas a partir de memórias fornecidas | limiares e razões são heurísticos; não validam uma teoria psicológica nem registros autobiográficos reais |
| Episódios | `RealEpisodicMemory` no core | episódios, vínculos e médias SQLite | escopo local, sem garantia distribuída |
| Swarm | `core/cognitivo/swarm_intelligence.py` (reexportado em `core.constitutional_brain`) | votos e médias observadas | usa similaridade e vieses fixos; não demonstra inteligência coletiva geral. `Vote` expõe `reasoning`, enquanto `EthicsGuard` procura `justification`; a divergência permanece fora desta extração |
| Multimodal | `VisionProcessor`/`AudioProcessor` | protocolos opcionais e fallbacks explícitos | sem backend não há inferência visual ou transcrição real |
| Telemetria | `vita/nexus_constitutional_bridge_v3.py` | eventos, transições e diagnósticos | métricas dependem do histórico disponível |
| Segurança | `tools/security_triage.py` + Bandit | inventário conservador | não é clearance de segurança |
| Realidade | `tools/reality_audit.py` | inventário AST e claims documentais | sinaliza riscos, não prova capacidades |

## Compatibilidade das extrações

`core.constitutional_brain` continua reexportando os mesmos objetos para consumidores legados. Isso inclui `VoteType`, `AgentPerspective`, `Vote`, `SwarmDecision`, `SwarmAgent` e `RealSwarmIntelligence`. Classes e métodos mantêm o módulo extraído como proprietário de reflection e dos novos pickles, de modo que `inspect.getmodule()` funcione em import isolado. Pickles pré-extração que apontam para a fachada continuam carregáveis pelos reexports; contratos verificam os dois caminhos.

`Question` e `QuestionGenerator` são definidos em `core.question_generator` e reexportados como os mesmos objetos por `core.constitutional_brain`. Reflection e novos pickles usam o módulo extraído; pickles anteriores que apontam para a fachada continuam carregáveis pelo reexport, conforme contrato.

`ResourceType` e `RealCognitiveBudgetEnforcer` são definidos em `core.cognitive_budget` e reexportados como os mesmos objetos por `core.constitutional_brain`. Reflection e novos pickles usam o módulo extraído; pickles anteriores que apontam para a fachada continuam carregáveis pelos reexports, conforme contrato.

`DiscourseStructure` e `DiscourseProcessor` são definidos em `core.discourse_processor` e reexportados como os mesmos objetos por `core.constitutional_brain`; o consumidor interno continua sendo `RealLanguageUnderstandingSystem`. Reflection e novos pickles usam o módulo extraído; pickles pré-extração que apontam para a fachada continuam carregáveis pelo reexport, conforme contrato.

`LanguageAnalysis`, `IntentRecognition`, `SemanticParser` e `PragmaticsAnalyzer` são definidos em `core.language_analysis` e reexportados como os mesmos objetos por `core.constitutional_brain`. O módulo extraído importa sem carregar a fachada; reflection e novos pickles usam `core.language_analysis`, enquanto pickles antigos pela fachada continuam carregáveis. `RealLanguageUnderstandingSystem` e seu uso de `DiscourseProcessor` permanecem no core; os contratos cobrem identidade, compatibilidade e comportamento heurístico existente.

`EmotionType`, `EmotionalState`, `EmotionalTrigger`, `EmotionTransition`, `EmotionRecognizer`, `EmotionPredictor` e `RealEmotionSystem` são definidos em `core.emotion_system` e reexportados como os mesmos objetos por `core.constitutional_brain`. Reflection e novos pickles usam o módulo extraído; pickles antigos que apontam para a fachada continuam carregáveis pelos reexports, conforme contrato. `RealEmpathySystem` permanece no monólito e usa esses tipos. `RealEmotionalMemoryWeighting` permanece em `core/cognitivo/emotional_memory_weighting.py`: sua integração é estrutural pelos campos de estado emocional, sem import direto do sistema extraído.

`CognitiveEmpathizer` é definido em `core.cognitive_empathizer` e reexportado como o mesmo objeto por `core.constitutional_brain`. O módulo importa sem carregar a fachada; reflexão e novos pickles usam o caminho extraído, enquanto pickles antigos com o caminho da fachada continuam carregáveis. `RealEmpathySystem` permanece no monólito e continua instanciando o reexport; o contrato cobre identidade, comportamento e ambos os caminhos de pickle.

`AttentionRequest`, `AttentionRoute`, `AttentionAllocation` e `RealAttentionRoutingSystem` são definidos em `core.attention_routing` e reexportados como os mesmos objetos por `core.constitutional_brain`. `CompleteNexusBrain` permanece consumidor: quando habilitado, instancia o sistema com as referências existentes; quando desabilitado, mantém `attention_routing` como `None`. Reflection e novos pickles usam o módulo extraído; pickles antigos com caminho da fachada seguem carregáveis pelos reexports, conforme contrato. Import direto do módulo não carrega a fachada nem dependências opcionais; a importação legada da fachada mantém os efeitos de inicialização observados na base.

`CognitiveState`, `IntrospectiveInsight`, `ProcessTrace` e `RealIntrospectionEngine` são definidos em `core.introspection_engine` e reexportados como os mesmos objetos por `core.constitutional_brain`. `CompleteNexusBrain` mantém o wiring habilitado/desabilitado e agrega `get_statistics()` somente quando o mecanismo está ativo. Reflection e novos pickles usam o módulo extraído; pickles antigos com caminho da fachada continuam carregáveis pelos reexports. O import direto não carrega a fachada, NumPy ou Vita; o contrato compara a estrutura AST com a base e fixa as heurísticas e os formatos observados.

`CentralRouter._blocking_decision` mantém a assinatura na fachada e delega somente a decisão a `core.router_policy.blocking_decision`. A fachada injeta a enumeração existente `ModuleType` e o sentinel de classe `_NO_VERDICT`; o helper não os duplica nem converte seus valores. O contrato compara o corpo AST normalizado com a base e cobre prioridade, shapes/mensagens, casos negativos e import isolado.

O inventário de dependências opcionais da auditoria procura marcadores no monólito e nos módulos extraídos descobertos; neste snapshot, lista `psutil` e `FAISS/SentenceTransformers`. Isso é evidência estática de fallback declarado, não confirmação de quais pacotes estão instalados no ambiente.

## Fronteiras de integração

- O `CentralRouter` coordena componentes, mas não transforma seus nomes em capacidades gerais.
- O `ToolValidator` valida definições e parâmetros; os filtros textuais são heurísticos e não executam isolamento de código. `RealToolUse` vincula o grant legado ao par exato ferramenta/`permission_level` e revalida antes do executor built-in e da entrega de cache; identidade do principal, emissão de grant delegado e autorização no sink externo permanecem fora dessa fronteira.
- A recuperação por objetivos calcula relevância sobre candidatos e objetivos já fornecidos; não mede qualidade de recuperação no mundo real.
- O SQLite fornece persistência local para Vita e episódios; concorrência e durabilidade são responsabilidades do consumidor.
- Backends opcionais são injetados por protocolos pequenos e devem manter estado de disponibilidade explícito.
- O CI compila módulos, executa contratos, cobertura, mutation testing, Bandit e auditorias.

## Risco estrutural principal

Na medição local deste candidato sobre a base `38fb4ed`, após a extração, `core/constitutional_brain.py` tem 18.530 linhas, 150 classes e 528 funções; a auditoria lista 39 módulos extraídos, com 12.422 linhas no total. São métricas estruturais da árvore local; não garantem modularidade nem comportamento. A modularização deve continuar incremental, orientada por contratos e precedida por evidência local.
