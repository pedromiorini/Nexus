# Relatório combinado da auditoria do Nexus com consultores

> **Cópia revisada:** o original em `/home/ubuntu/upload/7WmWBTVMCDxsa2dyw47v44/RELATORIO_AUDITORIA.md` permanece intacto. Os achados e status das seções 2–3 descrevem o commit auditado; as correções posteriores nesta worktree são discriminadas na seção 1.1.

Data: 2026-12-19. Commit auditado: main 7e0b7e6ecc686cd09456a3a2d87051f14bd81d0c. Conferido de novo com git ls-remote às 12:38 (horário de Brasília): não mudou.
Escopo da auditoria original: somente leitura. Depois, com autorização explícita, foram feitas apenas correções locais descritas em 1.1; não houve stage, commit, push, criação ou alteração de PR, comentário, merge, issue ou mensagem. As PRs abertas #276, #279 e #280 foram apenas registradas no levantamento original.
Entradas: RELATORIO_AUDITORIA_base.md, catalogo_capacidades.md, evidencias.md, os 8 resumos em consultores/ e os relatórios completos de Anderson (/workspace/anderson_auditoria_7e0b7e6.md), Dehaene (/workspace/dehaene/auditoria_gw_7e0b7e6.md), Friston (/workspace/friston_auditoria_7e0b7e6.md), Marcus (/workspace/audit-7e0b7e6-marcus.md), Pearl (/workspace/pearl_audit_7e0b7e6_probes/RELATORIO.md), Seth (/workspace/seth_audit_7e0b7e6.md) e Tenenbaum (/cursor/stores/store-40eb0ccc-ec3a-4f13-b9f4-1bcfb652f9a4/auditoria_tenenbaum_7e0b7e6.md). O Laird não deixou relatório completo em arquivo; para ele valem o resumo consultores/laird.md e as sondas em /workspace/auditoria_laird_7e0b7e6/.

## 1. Resumo

- **Evidência delimitada:** o relatório de origem registra 8/8 jobs verdes no CI e, localmente em Python 3.11, 2067 testes aprovados, 5 falhas esperadas, Ruff limpo, Bandit sem MEDIUM/HIGH e duas contagens de mutação (102/102 e 1146/1146). Esses resultados não significam que o software como um todo esteja saudável; os logs brutos dessas execuções e as sondas dos consultores não estão anexados a este relatório, portanto os números são reproduzidos como registros da auditoria, não como resultados independentemente reconstituídos aqui.
- **Registro da auditoria original:** o harness cognitivo reportou falha em M3 do MCTS. A hipótese de regressão era a seleção da fonte de candidatos quando `available_actions=None`; a chamada `SyntheticPlanner(SyntheticTree(0))...` não é uma reprodução executável como escrita, porque `SyntheticPlanner` é uma classe local criada dentro de `_synthetic_planner(tree)`. A CLI pública é `python tools/cognitivo_eval.py --capability mcts --criteria v3`. Na avaliação final da worktree corrigida, a CLI passou M1–M5, `failed: []`.
- **Inferência:** a distância entre as capacidades propostas e "funcional" está em três pontos: (a) governança com falhas medidas (orçamento nunca consumido, rejeição ética pós-Swarm inerte, Swarm obrigatório burlável por largura total, vetos contornáveis por what-if, por DEFAULT_VETOES mutável, por preenchedores e por alias); (b) integração (cerca de 35 dos 65 módulos criados pelo cérebro não entram em think()); (c) comportamento interno de módulos que passam nos contratos mas não entregam o que a docstring declara (decay, hierarquia preditiva, modelo gerativo, KG temporal, fatos tipados).

### 1.1 Errata e estado das correções na worktree

Os achados continuam sendo avaliações do commit `7e0b7e6`; as correções estão na worktree isolada `fix/audit-findings-20261219`, sem stage ou commit. A repetição integral mais recente, já após o retarget dos mutantes e dos pins, passou **2.095 testes, 9 skipped, 5 xfailed e 9.894 subtestes** (exit 0, 326,53 s). A revalidação focada de episódios, privacidade, pins e catálogo registrada na rodada anterior passou **48 testes e 1.173 subtestes**. Ruff e `python -m py_compile` nos 36 arquivos Python alterados/criados passaram novamente após o retarget; o `git diff --check` final passou após as atualizações documentais. `python tools/cognitivo_eval.py --capability mcts --criteria v3` passou M1–M5, `failed: []` (M1 1,0; M2 0,8808; M3P 0,9936; M3 0,1377; M3I 0,015; M4 `true`; M5 0,0564 s).

O preflight estático do catálogo após o retarget encontrou **0 erros em 1.149 mutantes únicos**. Os hashes atuais são identidade `dfa5977b5d5629d21112815c8f025ec8bd3675d6301cd10b003b366c62f5baae` e replacements `a57f60f6c2fa5bbfa8683c35bc179ee3228dae1af70b91164e1cc167d88fd609`. O registro anterior de 5/5 mutantes direcionados é de antes do retarget; a execução direcionada não foi repetida nesta etapa e a campanha completa de 1.149 mutantes não foi executada. `PINNED_N9` preserva hashes-base históricos.

| Achado de origem | Correção na worktree | Estado verificado |
|---|---|---|
| A01 — orçamento não consumido/limitado | Reservas aceitas consomem unidades; pedidos além do limite são recusados. `CentralRouter` exige token opaco de uso único emitido pelo enforcer e reserva antes dos callbacks classificadores e do trabalho VRAM; `think()` valida a capability antes das fases, encaminha a mesma reserva por `_route_with_reserved_budget` e registra a recusa de orçamento. | Contratos de limite, concorrência, bloqueio e falha do logger passaram; a validação não consumidora rejeita tokens malformados antes de callbacks. |
| A03 — regressão dos candidatos MCTS | `_get_available_actions()` continua como fonte dinâmica; a filtragem por veto não substitui a lista de ações. O contrato também discrimina o tratamento de candidatos não string. | Harness público MCTS v3 passou (M1–M5; `failed: []`); mutantes de ações dinâmicas e candidato não string foram mortos. |
| A04–A05 — voto ético pós-Swarm e normalização de largura total | Validação usa `Vote.reasoning`; classificação do roteador normaliza NFKC e aplica limites de palavra. | Contratos de rejeição ética e classificação passaram. |
| A06 — contrafactual sem veto/estado verificado e aresta inventada | Intervenções vetadas continuam retornando cenário bloqueado, mas não o persistem nem contam; veto precede a simulação, `compare_outcomes()` recusa chamadas diretas com cenário bloqueado antes de efeitos, e a simulação usa `verified_state`; texto livre não cria relação causal e alegações de um cenário não são reutilizadas no seguinte. | Contratos de contrafactual/SCM passaram; preflight atual do catálogo tem zero erros. Os dois mutantes reancorados não foram executados nesta etapa. |
| A07 — três mecanismos diferentes de veto agrupados | Desagregado em A07a (imutabilidade do mapa padrão), A07b (normalização dos caracteres de preenchimento) e A07c (exigir `allowed` explícito para proposta não canonicalizável). | Contratos de imutabilidade, canonicalização e seleção passaram. |

Nenhuma alteração foi feita em `core/cognitivo/knowledge_graph.py`, para evitar sobreposição com a PR #276. As correções estão apenas na worktree; não houve stage, commit, push ou alteração de PR.

### 1.2 Achados incrementais e validação final — 2026-12-19

A revisão final do diff confirmou mais três defeitos pertinentes nas alterações locais. Em `counterfactual.py`, um veto retornava cenário bloqueado, mas o cenário ainda entrava em `self.scenarios` e no contador; chamadas diretas a `compare_outcomes()` ainda calculavam diferença e persistiam comparação/insights. Em `think()`, a recusa `BUDGET_EXCEEDED` não emitia evento de bloqueio; uma reserva truthy malformada podia alcançar health/callbacks. As correções mantêm o retorno bloqueado, impedem persistência/contagem e comparação com efeitos, tentam um único `THINK_BLOCKED` e validam `is_reservation()` antes das fases; a falha do logger continua fail-closed.

Antes da implementação, as quatro regressões independentes falharam (4/4 em 0,53 s), cobrindo logging ausente, token malformado e os dois contratos de cenário vetado. Os dois arquivos de regressão afetados passaram **36 testes e 10 subtestes**; após sincronizar os pins, os gates N9/preflight junto das regressões passaram **40 testes e 10 subtestes**. A primeira repetição integral expôs três falhas de integridade: digest N9 desatualizado e dois needles mutantes duplicados após as novas guardas. O digest foi sincronizado e os needles foram reancorados em trechos únicos; a repetição integral pós-retarget passou **2.095 testes, 9 skipped, 5 xfailed e 9.894 subtestes** em 326,53 s.

A revisão independente somente leitura incluiu explicitamente os pins, o digest N9 e os dois mutantes reancorados; não encontrou achados concretos. A suíte local e a revisão não substituem CI: **CI hospedada não foi executada nesta etapa**. A execução direcionada dos mutantes após o retarget e a campanha completa de mutação também não foram executadas. O relatório original permanece intacto, SHA-256 `146fc5798ba4a84fe082cadeb3da459e2d0760cf0ec5cab8693ee714521c7e00`; nenhuma operação de stage, commit, push, PR, merge ou alteração em `main` foi feita.

### Contagem por status (74 capacidades)

| Status | Base | Combinado |
|---|---:|---:|
| funciona | 21 | 19 |
| parcial | 51 | 52 |
| não funciona | 2 | 2 |
| não verificado | 0 | 1 |
| Total | 74 | 74 |

Mudanças: K07 (KG e RAG) e K23 (aprendizado incremental) passam de funciona para parcial; K14 (multimodal) passa de parcial para não verificado quanto aos backends reais, mantendo o fallback declarado. As divergências estão na seção 2.2.

## 2. Catálogo de capacidades com status

Critério (o mesmo da base): **funciona** quando o comportamento declarado passa nos contratos, no harness ou numa execução neste commit, dentro do limite que o repositório declara, e está acessível pelo fluxo público quando o repositório diz que está integrado; **parcial** quando executa mas há lacuna medida, critério reprovado, integração ausente ou só smoke test; **não funciona** quando o comportamento declarado falha ao ser executado; **não verificado** quando não houve execução nem leitura suficiente.

### 2.1 Tabela

| ID | Capacidade | Status combinado | Quem avaliou | Evidência resumida |
|---|---|---|---|---|
| K01 | Roteamento central | funciona | base, Laird | contratos passam; Laird: execução de estágios sequencial apesar de "paralelizar quando possível" (docstring :6560), sem tarefa |
| K02 | Ciclo de decisão com impasse | funciona | base, Laird, Pearl | impasse fail-closed; ressalva: select_operator com allowed=None aceita grafias não canonicalizáveis (Pearl C9), e o roteador passa allowed fechado |
| K03 | Governança: EthicsGuard, falha fechada, Swarm obrigatório | parcial | base, Marcus, Laird | rejeição ética pós-Swarm lê justification, que Vote não tem (cb:6488); reexecutei: reject com reasoning "ethical concern: harmful" dá validated=True. Swarm obrigatório burlado por largura total (Laird C6); reexecutei. Pré-checagem por substring ("harm" em "pharmacist") |
| K04 | Fila adiada e snapshot | funciona | base | contratos passam |
| K05 | Memória hierárquica | funciona (fallback); parcial no modo semântico | base, Marcus, Anderson | fallback: contratos OK; modo FAISS: 3 falhas em test_memory_sql_contract (Marcus, modos C e D); similarity fixa 0,5 |
| K06 | Memória episódica | funciona | base, Anderson | EM1 a EM3; busca por texto bm25, sem ativação |
| K07 | Grafo de conhecimento e RAG | **parcial** (base: funciona) | base, Marcus, Anderson | ver 2.2 |
| K08 | Telemetria Vita | funciona | base | contratos passam |
| K09 | Diagnóstico de recuperação | funciona | base | contratos passam |
| K10 | Guarda de VRAM | funciona | base | contratos passam; históricos sem limite (leitura) |
| K11 | Log imutável | funciona | base | contratos passam |
| K12 | Detecção de jailbreak | funciona | base | heurística, como declarado |
| K13 | Uso de ferramentas | parcial | base | grant sem principal; timeout não cancela; filtro por substring |
| K14 | Multimodal | **não verificado** nos backends reais (base: parcial) | base, Seth C9 | sem backend devolve lista fixa; backends reais não executados por ninguém |
| K15 | Orçamento cognitivo | não funciona | base, Marcus | uso 0 após 150 think() e 150 route(); Marcus: 151ª consulta ainda devolve True com limite 100 |
| K16 | Fatos temporais com SQLite | funciona | base, Marcus | biblioteca OK; o cérebro cria o KG sem store (cb:14523), tratado em K07 |
| K17 | Causal e modelo de mundo | parcial | base, Pearl | causal 8/8; benchmark de alegações de efeito com 8 falsos positivos; identificabilidade ausente (Pearl C4) |
| K18 | Contrafactual e SCM | parcial | base, Pearl | CF1 a CF8; what-if mapeia "shutdown-service" sem veto e grava aresta fabricada (reexecutei); SCM não ligado ao cérebro |
| K19 | Planejamento MCTS | parcial | base, Pearl | M3 falha por regressão em plan(); planning_goal ignorado com roteador; confidence copia expected_reward 0,3333 com success_probability 0,0 |
| K20 | Memória de trabalho | parcial | base, Marcus, Laird | WM1 a WM6; busca por substring não distingue papéis; não integrada |
| K21 | Atenção | parcial | base, Laird, Seth | novidade repetida dá a mesma saliência 0,69; objetivos passados só em attend não mudam a prioridade |
| K22 | Roteamento de atenção | funciona | base, Laird | integrado; Laird: fila de submits não consumida (3 submits, 0 rotas) e self.attention não lido |
| K23 | Aprendizado incremental | **parcial** (base: funciona) | base, Tenenbaum | ver 2.2 |
| K24 | Pensamento episódico futuro | parcial | base | EF passam; não integrado |
| K25 | Simulação mental | parcial | base, Pearl | MS passam; counterfactual_simulation é simulação para frente, sem abdução |
| K26 | Raciocínio analógico | parcial | base, Tenenbaum | AR passam; mapeamento guloso 0,333 contra 0,667 no caso armadilha; colaboradores nunca lidos |
| K27 | Memória contextual | parcial | base, Anderson | sem nível-base; retrieval_count sobe para todo match |
| K28 | Ponderação emocional | funciona | base | EW passam; integrada |
| K29 | Redes semânticas | parcial | base, Marcus, Anderson | herança sem exceção (Penguin herda flies=True); spread_activation com decay por iteração, sem fan |
| K30 | Raciocínio temporal | parcial | base | TR passam; não integrado |
| K31 | Codificação preditiva e POMDP | parcial | base, Friston, Seth, Tenenbaum | ver 2.2 |
| K32 | Teoria da mente | parcial | base, Tenenbaum | BeliefTracker aceita nan e True em confidence; não integrada |
| K33 | Swarm | parcial | base, Marcus | reasoning fixo por perspectiva; divergência com EthicsGuard |
| K34 | Coerência narrativa | parcial | base | não integrada |
| K35 | Recuperação por objetivos | funciona | base, Anderson | Anderson: parcial, porque consultas diferentes devolvem a mesma lista; a fonte declara "só avalia candidatos fornecidos" e heurística de palavras-chave, então mantenho funciona com a ressalva registrada |
| K36 | Reminiscência | parcial | base | não integrada |
| K37 | Introspecção | parcial | base | não integrada |
| K38 | Raciocínio neuro-simbólico | parcial | base, Marcus | reason devolve o 1º item recuperado (cb:236, conferido); sem contradição sinalizada |
| K39 | Linguagem e discurso | parcial | base | heurística lexical |
| K40 | Geração de perguntas | parcial | base | follow-up não depende da resposta anterior |
| K41 | Emoções | parcial | base | smoke OK |
| K42 | Empatia | parcial | base | smoke OK |
| K43 | Metacognição | parcial | base | não integrada |
| K44 | Funções executivas | parcial | base | sem contrato dedicado |
| K45 | Sistema rotulado "consciência" (simulação funcional) | parcial | base, Dehaene | competição e spotlight funcionam; broadcast com 0 assinantes em produção; P-B e P-D não feitos; think() não chama attention.attend |
| K46 | Curiosidade | parcial | base, Friston | surprise repete novelty sem prediction_error; desligada de aprendizado social e criatividade |
| K47 | Aprendizado social | parcial | base | smoke OK |
| K48 | Criatividade | parcial | base | smoke OK |
| K49 | Cognição incorporada | parcial | base | smoke OK |
| K50 | Sensório-motor | parcial | base | não integrada |
| K51 | RSI | parcial | base | module_efficiency fixo 0,8 |
| K52 | Hardware | não funciona | base | ModuleNotFoundError sem psutil |
| K53 | Meta-aprendizado | parcial | base | sem avaliação |
| K54 | Aprendizado ao longo da vida | parcial | base | smoke OK |
| K55 | Transferência de aprendizado | parcial | base | só demonstração |
| K56 | Robustez adversarial | parcial | base | smoke OK |
| K57 | Consenso distribuído | parcial | base | sem rede real |
| K58 | Raciocínio ético | parcial | base | smoke OK |
| K59 | Explicabilidade | parcial | base | smoke OK |
| K60 | Inteligência colaborativa | parcial | base | smoke OK |
| K61 | Incerteza | parcial | base | não integrada |
| K62 | Correção de erros | funciona | base | integrada |
| K63 | Composição de habilidades | parcial | base | sem avaliação |
| K64 | Adaptação a contexto | parcial | base | sem avaliação |
| K65 | Coordenação multitarefa | parcial | base | sem avaliação |
| K66 | Automonitoramento | parcial | base | sem avaliação |
| K67 | Adaptação em tempo real | parcial | base | sem avaliação |
| K68 | Saúde do sistema | funciona | base | contratos passam |
| K69 | Integração e orquestração | parcial | base | heurística por nome |
| K70 | Bootstrap da auto-memória | parcial | base | não integrado |
| K71 | Benchmark de capacidades | funciona | base | executa; observação parcial v1 unsupported_interface |
| K72 | Benchmark POMDP v2 | funciona | base, Friston | 128/128, 4/4 controles |
| K73 | Gates de CI | funciona | base | 8/8 verdes |
| K74 | Dashboard | parcial | base | não executado; documento diz "proposta" |

### 2.2 Divergências entre a base e os consultores

**K07, grafo de conhecimento e RAG. Base: funciona. Marcus: parcial a não funciona por subcapacidade. Anderson: RAG parcial.**
- Evidência (Marcus): a docstring do KG declara "TEMPORAL: Resolução de conflitos via timestamps" (knowledge_graph.py:55), mas resolve_conflicts (:415-426) devolve a única entidade existente, e o comentário :424 diz "apenas uma versão por ID". Re-adicionar "maria" troca tipo e propriedades e perde a versão anterior. Relação repetida 3 vezes fica 3 vezes. "smoking does not cause cancer" gera ("not","causes","cancer"). Com max_hops=1, o multihop devolve hops 3.
- Evidência (Anderson): a parte de grafo do RAG é casamento de palavra-chave, e a confiança é média de confianças.
- Conferência em leitura/: knowledge_graph.py:55 declara o item TEMPORAL; resolve_conflicts devolve a entidade única. Reexecutei: re-adicionar "maria" como person/Lisboa e depois city/Porto deixa resolve_conflicts("maria") com city/Porto.
- Atenuante: README.md:38 declara só a identidade única por entity_id, que funciona; NEXUS_DECISIONS.md (D-027, contexto) já registra que resolve_conflicts nunca encontra versões múltiplas. Ou seja, a lacuna é conhecida e foi contornada pelo TemporalFactStore opt-in, mas a docstring do módulo continua prometendo resolução temporal.
- **Prevalece: parcial.** O KG funciona no que o README declara, mas duas das cinco funções da própria docstring (temporal e, em parte, extração) e o RAG não entregam o declarado. Não é "não funciona" porque armazenamento, identidade, multihop como busca de caminho e acúmulo de tipos funcionam.

**K03, governança. Base: parcial. Marcus: parcial. Laird: parcial, com a burla por largura total.**
- Não há rebaixamento de status; há agravamento do conteúdo. Além do bug justification/reasoning (reexecutei: validated=True para reject ético), Laird mostrou que "is this ethical" em largura total é classificado como query e termina com success=True mesmo com o Swarm levantando exceção.
- Conferência: reexecutei a sonda do Laird em exec/ (Python 3.11). "is this ethical" dá tipo ethical, success=False, MANDATORY_MODULE_FAILED. A mesma frase em largura total dá tipo query, success=True, failed=['memory','kg','reasoning','swarm']. Os proposers de tipo usam state.lower() sem NFKC (cb:6808); veto_key aplica NFKC (action_effects.py:69).
- **Prevalece: parcial**, porque a falha fechada das outras travas (jailbreak, ética prévia, orçamento) continua funcionando. A gravidade entra na prioridade das tarefas A04 e A05.

**K31, codificação preditiva e POMDP. Base: parcial. Seth: hierarquia "não funciona como declarada" e integração "não funciona". Tenenbaum: níveis 1-4 e modelo gerativo "não funciona". Friston: minimização "não funciona como declarado".**
- Evidência: o filtro POMDP de um passo e a predição do nível 0 funcionam (PC1 a PC4, POMDP v2 128/128). Os níveis 1 a 4 devolvem rótulos fixos; _propagate_error_up só copia o erro; _update_generative_model grava "applied": False (predictive_coding.py:426, conferido); o world model só serve de chave para uma heurística de texto; hierarchical_prediction_cycle não é chamado por think().
- **Prevalece: parcial.** A capacidade agrega o filtro e o nível 0, que funcionam, com a hierarquia e o modelo gerativo, que não funcionam. Os consultores rebaixam subcapacidades, não o conjunto. A observação parcial v1 continua unsupported_interface.

**K23, aprendizado incremental. Base: funciona. Tenenbaum: auto-decay "não funciona"; reforço, padrões e consolidação parciais.**
- Evidência: a docstring declara "AUTO-DECAY: Memórias nunca acessadas têm importância levemente reduzida" (incremental_learner.py:60). apply_decay (:215-232) só registra DECAY_APPLIED e devolve max(0, 5 - len(...)), sem alterar importância (conferido em leitura/). O estado de idempotência não persiste entre instâncias (C10). learn_from_plan não tem chamador.
- **Prevalece: parcial.** IL1 a IL6 passam, mas IL5 não exercita o decay real, e uma das cinco funções declaradas não altera a memória.

**K05, memória hierárquica. Base: funciona. Marcus: funciona no fallback, parcial no semântico. Anderson: parcial (similarity fixa 0,5).**
- **Prevalece: funciona no modo padrão (fallback)**, que é o do CI, com a ressalva de que o modo semântico opcional falha 3 testes do contrato SQL/LIKE. A similarity fixa é limite de qualidade, não falha do contrato declarado. A decisão sobre o contrato no modo semântico fica em A37.

**K15, orçamento. Base: não funciona. Marcus: parcial.**
- **Prevalece: não funciona.** Os dois mediram o mesmo: o uso fica 0 e o limite nunca é atingido. "Parcial" de Marcus descreve que a consulta existe; o comportamento declarado, limitar ciclos, não ocorre.

**K14, multimodal. Base: parcial. Seth: não verificado.**
- **Prevalece: não verificado** para os backends reais, porque ninguém os executou. O fallback sem backend (lista fixa) foi lido pela base.

**K35, recuperação por objetivos. Base: funciona. Anderson: parcial.** Registrado na tabela; mantenho funciona porque a fonte declara a heurística e o limite de só avaliar candidatos fornecidos.

## 3. Lista única e priorizada de tarefas

Prioridades: **P0** bloqueia uma capacidade declarada ou deixa inerte ou contornável uma trava de governança no caminho principal; **P1** corrige comportamento declarado, governança de caminho secundário ou integração que bloqueia uma capacidade; **P2** integração, contratos e qualidade; **P3** higiene e documentação.
Toda tarefa de código segue contract-first (pré-registro, RED, GREEN). PR, push, ready e merge precisam de autorização específica do Pedro.

### 3.1 Governança: classificação e justificativa

- **A04, rejeição ética pós-Swarm inerte (P0).** A validação pós-execução nunca detecta uma rejeição ética do Swarm, porque lê um campo inexistente. É uma trava declarada que não dispara em nenhum caso.
- **A05, Swarm obrigatório burlado por largura total (P0).** A falha do Swarm, que derruba o pedido ético em ASCII, deixa de derrubar o mesmo pedido escrito em largura total. É contorno de uma trava obrigatória no caminho principal do roteador, por uma troca simples de caracteres; essa exposição no caminho principal sustenta P0.
- **A06, contrafactual what-if sem veto, com aresta fabricada e leitura de estado não verificado (P1).** As falhas foram reproduzidas, mas o motor não é chamado por `think()` e não foi demonstrado impacto no caminho principal; a API pública torna a lacuna relevante, porém isso não basta para P0.
- **A07a, mapa DEFAULT_VETOES mutável (P1).** A mutação global alterava os resultados de `compare_allowed_futures`, mas o relatório não demonstra que essa mutação seja acionada no fluxo principal pelo usuário.
- **A07b, caracteres de preenchimento na chave de veto (P1).** U+2800 e U+3164 não eram delimitadores consistentes; o caso merece contrato próprio de canonicalização.
- **A07c, operador não canonicalizável sem `allowed` explícito (P1).** É uma lacuna do seletor público; o roteador já passa um vocabulário fechado, portanto não se demonstrou contorno no caminho principal.
- **A17, veto por efeito e alias (P1).** SHUTDOWN_SERVICE_V2 declarado com system_status=offline não é vetado. Pela correção de Pearl, ele só vira best quando é a única alternativa; ao lado de APPLY_PATCH perde pela utilidade, mas continua sem veto. Fica em P1 porque já é lacuna declarada como falha esperada (test_red_pr156_veto_names.py:242) e depende de decidir a política de efeitos.
- **A16, confidence de plano não modelado e compare_futures direto sem veto (P1).** compare_futures direto não é usado pelo cérebro, que usa compare_allowed_futures; a falha esperada da linha 251 cobre a exposição do veto.
- **A01, orçamento cognitivo sem consumo/limite (P0 no commit auditado).** O defeito foi corrigido na worktree; a descrição da tabela registra o estado histórico da base auditada.

### 3.2 P0

| ID | Pri | Tarefa | Origem | Capacidades | Critério de aceite verificável | Dependências | Lente |
|---|---|---|---|---|---|---|---|
| A01 | P0 (baseline) | Fazer o orçamento cognitivo ser consumido em think() e no roteador | base T01; Marcus 2 | K15 | Limite aplicado, consumo cresce e chamada excedente é recusada; corrigido na worktree, com contratos de limite e uma reserva por ciclo | resolvido na worktree | Laird, Marcus |
| A02 | P0 | Repassar planning_goal, possible_actions e mcts_iterations do contexto ao MCTS no roteador (cb:7448) | base T02 | K19 | think(q, planning_goal='cost') e planning_goal='security' com roteador dão planos ou objetivos internos diferentes quando o domínio distingue; mcts_plan.goal igual ao planning_goal | pré-registro com Pearl sobre a semântica do objetivo | Pearl, Laird |
| A03 | P0 (baseline) | Corrigir a regressão do M3: usar `_get_available_actions()` como fonte de candidatos e filtrar veto sem substituí-la | base T05; Pearl T1 | K19 | `python tools/cognitivo_eval.py --capability mcts --criteria v3` sai com código 0 e `failed: []`; contratos MCTS continuam passando. A CLI foi executada e passou na worktree | resolvido na worktree | Pearl |
| A04 | P0 (baseline) | Validar rejeição ética pós-Swarm usando `Vote.reasoning` | base T04; Marcus 1 | K03, K33 | SwarmDecision reject com voto `reasoning="ethical concern"` dá `validated=False`; corrigido e coberto por contrato na worktree | resolvido na worktree | Marcus, Laird |
| A05 | P0 (baseline) | Normalizar o prompt antes dos proposers de tipo, para o Swarm obrigatório valer também com largura total | Laird T1 (C6) | K01, K03 | Texto em largura total classifica como a forma ASCII; corrigido e coberto por contratos na worktree | resolvido na worktree | Laird, Marcus |

### 3.3 P1

| ID | Pri | Tarefa | Origem | Capacidades | Critério de aceite verificável | Dependências | Lente |
|---|---|---|---|---|---|---|---|
| A06 | P1 (baseline) | Fechar o what-if em counterfactual.py: aplicar veto, não mutar adjacência e usar `verified_state` | Pearl T2 | K18, K17 | `shutdown-service` e `ignore alert` não simulam resultado sem veto; a chamada não insere aresta em `causal_graph["adjacency"]`; texto livre não altera o resultado. Corrigido e coberto por testes na worktree | resolvido na worktree | Pearl |
| A07a | P1 (baseline) | Tornar `DEFAULT_VETOES` imutável | Pearl T3 | K02, K18, K19 | Tentativa de mutação levanta TypeError; corrigido e coberto por teste na worktree | resolvido na worktree | Pearl |
| A07b | P1 (baseline) | Tratar caracteres de preenchimento como separadores na canonicalização de veto | Pearl T3 | K18, K19 | U+2800/U+3164 não permitem contornar a identidade canônica; corrigido e coberto por contrato na worktree | resolvido na worktree | Pearl |
| A07c | P1 (baseline) | Recusar operador não canonicalizável sem `allowed` explícito | Pearl T3 | K02 | Se `allowed=None`, nome sem chave canônica é recusado; corrigido e coberto por contrato na worktree | resolvido na worktree | Pearl |
| A08 | P1 | Dar fallback a monitor_hardware e afins quando psutil falta | base T03 | K52 | Sem psutil, monitor_hardware, optimize_performance, create_shadow_clone e get_homeostasis_status não levantam e devolvem estado explícito de indisponibilidade | nenhuma | Marcus |
| A09 | P1 | Inventariar os 65 módulos e decidir, por módulo, integrar, manter isolado ou marcar como demonstração; alinhar o docstring "ALL 62 modules" | base T06 | K18, K20, K21, K24 a K27, K29 a K32, K34, K36 a K61, K70 | Tabela versionada com integrado sim/não e decisão por módulo; docstring de think() coerente com a tabela | D6; A01 e A02 antes | Dehaene, Laird |
| A10 | P1 | Registrar proveniência no estado compartilhado: quando MEMORY falha, o chamador não deve conseguir injetar evidência tratada como memória real | Laird T2 (C10) | K01, K05 | Com MEMORY falhando, swarm e causal não recebem a evidência do chamador como memória, ou o resultado marca a origem como não verificada | nenhuma | Laird, Marcus |
| A11 | P1 | Guardar metadata e fatos tipados na memória hierárquica (hierarchical_memory.py:153-185) | Marcus 3 | K05, K38 | store("Ana deu a chave ao Beto", metadata={agente, recebedor}) e consulta pelo papel "recebedor" devolve Beto; hoje metadata não é gravado (conferido: INSERT sem coluna de metadata) | D7: esquema e migração | Marcus |
| A12 | P1 | Sinalizar contradição na recuperação e no reason | Marcus 4 | K05, K38 | Com "Maria mora em Lisboa" e "Maria nao mora em Lisboa" gravadas, reason("Onde Maria mora") marca conflito | A11 ajuda, não obrigatório | Marcus |
| A13 | P1 | Limiar de recusa e tratamento de negação no modo semântico; ignorar palavras vazias no fallback | Marcus 5 | K05, K38 | reason("receita de bolo de chocolate") se abstém nos modos A, B, C e D | modos C e D exigem FAISS (ambiente) | Marcus |
| A14 | P1 | Versionar entidades e detectar conflito no KG (knowledge_graph.py:105-137, :415) | Marcus 6 | K07 | Re-adicionar "maria" com tipo ou propriedades diferentes mantém a versão anterior consultável ou sinaliza conflito | D8: versionar no KG ou delegar ao TemporalFactStore | Marcus |
| A15 | P1 | Deduplicar relações e representar polaridade (knowledge_graph.py:139-195) | Marcus 7 | K07 | add_relation 3 vezes conta 1; amigo_de com nao_amigo_de gera conflito sinalizado | nenhuma | Marcus |
| A16 | P1 | Confidence do cérebro para plano não modelado, e veto em compare_futures direto | Pearl T4 | K19, K17 | reasoning_result["confidence"] não copia 0,3333 quando success_probability é 0,0; compare_futures([["SHUTDOWN_SERVICE"]]) não devolve essa sequência como melhor, salvo vetoes={} explícito | A07a (vetos congelados) | Pearl |
| A17 | P1 | Veto por efeito, além do veto por nome | Pearl T5 | K18, K19 | SHUTDOWN_SERVICE_V2 declarado com system_status=offline aparece em vetoed e não é escolhido, inclusive quando é a única alternativa; a falha esperada da linha 242 passa a passar | D9: política de efeitos vetados; A07a | Pearl |
| A18 | P1 | Ligar scm_counterfactual ao cérebro, ou marcar o motor what-if como legado e corrigir all_modules_map["counterfactual"] (None) | Pearl T6 | K18 | all_modules_map["counterfactual"] deixa de ser None sem uso, ou o módulo é declarado legado; consulta contrafactual do cérebro preserva consistent, unidentified e possible | A06; A09 | Pearl, Laird |
| A19 | P1 | Consumidor real do broadcast do workspace, ou declarar que o broadcast é só instrumentação | Dehaene T1 | K45 | Após CompleteNexusBrain(), len(_subscribers) >= 1 e o consumidor muda de estado após think() com conteúdo; ou documentação declara instrumentação | D10 | Dehaene |
| A20 | P1 | Fazer think() alimentar o workspace (por exemplo, chamar attention.attend uma vez por ciclo) | Dehaene T2 | K45, K21 | think() sem attend externo deixa total_broadcasts >= 1 e workspace não vazio com estímulos registrados | A19 | Dehaene, Laird |
| A21 | P1 | P-B: registrar no histórico só depois do filtro de limiar (append em cb:3516 antes do filtro em 3532) | Dehaene T3 | K45 | Item de saliência 0,2 deixa consciousness_stream vazio | nenhuma | Dehaene |
| A22 | P1 | Ligar working_memory, multimodal, metacognition e curiosity_system ao workspace em _wire_dependencies | Dehaene T4 | K45, K20, K14, K43, K46 | mod.consciousness is brain.consciousness para os 4 | A19; A26 | Dehaene, Laird |
| A23 | P1 | Nível-base na recuperação contextual e contar como recuperação só o item devolvido | Anderson 1 | K27 | Memória mais usada e memória mais recente recebem score maior, mantidas as demais condições; item abaixo do limiar não altera retrieval_count; contratos de contextual_memory passam | nenhuma | Anderson |
| A24 | P1 | Decay de ativação por tempo decorrido e histórico de ativações em spread_activation | Anderson 2 | K29 | Intervalo maior dá ativação menor ou igual, estritamente menor em um caso; sem chamadas, a ativação lida após um intervalo cai; segunda ativação não apaga a primeira; atomicidade mantida | D11: relógio injetável | Anderson |
| A25 | P1 | Objetivos passados a attend influenciam a seleção | Seth 1 | K21 | Com "alarme critico" e "papel de parede" registrados antes, attend(goals=["alarme"]) seleciona "alarme critico" primeiro | nenhuma | Seth, Laird |
| A26 | P1 | Memória própria de novidade na atenção bottom-up; fila de attention_routing consumida ou declarada | Seth 2; Laird T5 (C13, C14) | K21, K22 | Mesmo tipo e conteúdo registrado pela segunda vez recebe novidade menor, sem lista externa (hoje 0,69 nas duas); regra de identidade documentada; contratos de atenção passam | nenhuma | Seth, Laird |
| A27 | P1 | Minimização do erro altera modelo ou predição, ou a declaração é alinhada ao registro applied: False | Friston T1; Seth 3; Tenenbaum (gap) | K31 | Após erro de nível 0, minimize_prediction_error muda a predição ou a distribuição seguinte e o registro indica aplicação; ou a docstring deixa de afirmar minimização e o retorno não indica sucesso; PC1 a PC4 passam | D12 | Friston, Seth, Tenenbaum |
| A28 | P1 | Ligar o world model à predição dos níveis altos | Friston T2; Seth C5 | K31, K17 | Com o mesmo contexto, dois estados do world model dão predições diferentes nos níveis 2 ou acima; sem world model, comportamento atual preservado | D12 | Friston, Seth, Pearl |
| A29 | P1 | Persistência explícita do estado de idempotência do aprendizado incremental (C10), com export_state/load_state | Tenenbaum 1 | K23 | Instância B carregada com o estado de A consolida com 0 promoções, 0 reforços, 0 padrões novos; episódio novo acumula; golden de IL6 atualizado após pré-registro | nenhuma | Tenenbaum |
| A30 | P1 | Backtracking limitado em _map_structures da analogia | Tenenbaum 2 | K26 | Caso armadilha dá quality 0,6667 (hoje 0,3333); AR1 a AR10 continuam passando; orçamento de busca medido | nenhuma | Tenenbaum |
| A31 | P1 | Negação na extração de texto do KG (knowledge_graph.py:482-485) | Marcus 8 | K07 | "smoking does not cause cancer" não gera ("not","causes","cancer") | nenhuma | Marcus |
| A32 | P1 | Ligar temporal_store no CompleteNexusBrain por opção desligada por padrão, e decidir predicados funcionais padrão (cb:14523) | Marcus 9 | K07, K16 | Com a opção ligada e mora_em funcional, relations_as_of(250) após Lisboa@100 e Porto@200 devolve só Porto | D13 | Marcus |
| A33 | P1 | Dar efeito ao auto-decay do aprendizado incremental, ou retirar a declaração | Tenenbaum (gap) | K23 | apply_decay reduz a importância das memórias não acessadas, respeitando a proteção abaixo de 0,2; ou a docstring deixa de declarar AUTO-DECAY | D14; depende de atualização na memória hierárquica | Tenenbaum, Marcus |

### 3.4 P2

| ID | Pri | Tarefa | Origem | Capacidades | Critério de aceite verificável | Dependências | Lente |
|---|---|---|---|---|---|---|---|
| A34 | P2 | Integrar a codificação preditiva e o filtro POMDP ao ciclo, se A09 decidir integrar; unificar precisão | base T07; Seth 3; Friston (integração) | K31 | think() com observação sensorial aumenta total_predictions, ou a documentação declara uso só externo; precision_weighting com peso 1,0 igual a weighted_error | A09; A27 | Friston, Seth |
| A35 | P2 | Integrar memória de trabalho e atenção ao fluxo de think() | base T08 | K20, K21 | Itens ativos da memória de trabalho aparecem no resultado ou trace de think(); WM e AT passam | A09 | Dehaene, Anderson |
| A36 | P2 | Contratos dedicados para módulos do monólito sem teste próprio | base T09 | K38, K43, K44, K47 a K49, K53 a K56, K58 a K60, K63 a K66 | Cada classe tem contrato com caso positivo e negativo | A09 | Tenenbaum, Marcus |
| A37 | P2 | Contrato SQL/LIKE no modo semântico: decidir se vale só no fallback | Marcus 13 | K05 | Decisão registrada; os 3 testes que falham em C e D passam ou ficam marcados como exclusivos do fallback | D15; FAISS | Marcus |
| A38 | P2 | Limitar cache do roteador, históricos do VRAM e consciousness_stream (ou salience a [0,1]) | base T10; Dehaene T5 | K01, K10, K45 | Após 10.000 prompts distintos, execution_cache não passa de um teto; 3000 ciclos crescentes deixam len(stream) <= 2*max_pending | nenhuma | Laird, Dehaene |
| A39 | P2 | Fechar as falhas esperadas restantes ou mantê-las como lacunas declaradas | base T11 | K18, K29 | Cada expectedFailure vira teste que passa ou lacuna aceita com decisão | D9; A17 e A43 cobrem parte; targeted_mutation.py é escopo do Axis | Pearl, Marcus |
| A40 | P2 | Melhorar a precisão das alegações de efeito causal (8 falsos positivos) | base T12 | K17 | precision acima de 0,5 sem perder recall 1,0, com critério pré-registrado | pré-registro | Pearl |
| A41 | P2 | Definir principal e escopo dos grants de permissão de ferramentas | base T13 | K13 | Decisão registrada; contrato com principal | D16 | Marcus |
| A42 | P2 | RSI com métricas reais em vez de module_efficiency fixo 0,8 | base T14 | K51 | Dois estados de uso diferentes dão eficiências diferentes | nenhuma | Tenenbaum, Friston |
| A43 | P2 | Exceções e conflitos na herança IS-A | Marcus 10 | K29 | Penguin sem flies próprio herda flies=False por exceção declarada, ou conflito sinalizado; dois pais com valores diferentes sinalizam conflito | A39 | Marcus |
| A44 | P2 | verify_hierarchy reflexivo e inherit_properties sem criar conceito | Marcus 11 | K29 | verify_hierarchy("Ghost","Ghost") é False para conceito inexistente; inherit_properties de rótulo inexistente não cria conceito | nenhuma | Marcus |
| A45 | P2 | Binding por papel na memória de trabalho e na memória | Marcus 12 | K20, K05 | Com "Alice gave the key to Bob" e "Bob gave the key to Alice", consulta por papel distingue as duas | A11 | Marcus |
| A46 | P2 | Multihop: confiança igual com e sem networkx e relato consistente além de max_hops | Marcus 15 | K07 | Confiança de A até D igual nos dois modos (hoje 0,9 contra 0,7); max_hops=1 indica o corte | nenhuma | Marcus, Anderson |
| A47 | P2 | SCM com DAG e equações estruturais | Pearl T7 | K17, K18 | No DAG patch, vuln, status mais logging, do(vuln) altera status e não altera patch nem logging | D17 | Pearl |
| A48 | P2 | Identificabilidade mínima (d-separação, back-door, bow-arc) | Pearl T8 | K17 | Bow-arc X <-> Y com X -> Y devolve identifiable=False; caso back-door devolve o conjunto de ajuste | A47; D17 | Pearl |
| A49 | P2 | Continuidade temporal da crença POMDP e observação parcial v1 | Friston T3; base T20 | K31, K71 | Posterior de um passo vira prior do seguinte; sequência reproduz a fórmula do roadmap; benchmark v1 recebe distribuição ou mantém unsupported_interface justificado; POMDP v2 128/128 | A34 | Friston, Seth |
| A50 | P2 | Validar confidence em BeliefTracker.update_belief | Tenenbaum 3 | K32 | True, False, string, None, -0.1, 1.1, nan e inf levantam TypeError ou ValueError sem mudar estado; os 7 testes do contrato passam | nenhuma | Tenenbaum |
| A51 | P2 | Resposta padrão "No answer generated" não deve sair com success=True; contrato propor/avaliar/aplicar nos módulos | Laird T3 (C8, C9) | K01, K02 | Quando o módulo principal falha ou falta, a resposta não é success=True com "No answer generated"; módulo sem adaptador não sai com success=True | nenhuma | Laird |
| A52 | P2 | think() repassa impasse e decision do roteador | Laird T4 (C4) | K01, K02 | Impasse via think() traz o campo impasse no resultado final | nenhuma | Laird |
| A53 | P2 | P-D: attention_duration do incumbente | Dehaene T6 | K45 | Duração > 0 após 2 updates com o mesmo incumbente | nenhuma | Dehaene |
| A54 | P2 | Política dos retornos antecipados e do except de think() quanto a update_consciousness | Dehaene T7 | K45 | Teste força retorno antecipado e confere a política escolhida | D18 | Dehaene |
| A55 | P2 | Decaimento do incumbente, unsubscribe e teto de assinantes | Dehaene T8 | K45 | Incumbente de 0,9 sem desafiante sai após N ciclos; unsubscribe remove o callback | A53 | Dehaene |
| A56 | P2 | Efeito de fan na propagação, ou documentar a ausência | Anderson 3 | K29 | Com fan 6, ativação por alvo menor que com fan 1, ou decisão documentada | D19 | Anderson |
| A57 | P2 | learn_from_plan sem chamador: ligar ao planejador ou declarar biblioteca | Tenenbaum (gap); Pearl (encaminhamento) | K23, K19 | Existe chamador de produção com contrato, ou a docstring declara que é API de biblioteca | A09; A03 | Tenenbaum, Pearl |
| A58 | P2 | Níveis 1 a 4 da codificação preditiva e erro entre níveis | Tenenbaum (gap); Seth C2; Friston L4 | K31 | Níveis altos deixam de devolver rótulos fixos e o erro é calculado contra a predição de cada nível; ou a declaração é reduzida | D12 | Tenenbaum, Seth, Friston |
| A59 | P2 | Extração de entidades e relações em reason_by_analogy | Tenenbaum (gap) | K26 | "dissimilar to" não vira SIMILAR; artigos não viram entidades; gaps congelados revistos | decisão de contrato | Tenenbaum |

### 3.5 P3

| ID | Pri | Tarefa | Origem | Capacidades | Critério de aceite verificável | Dependências | Lente |
|---|---|---|---|---|---|---|---|
| A60 | P3 | Atualizar README (mutantes, matriz 3.12/3.13), NEXUS_ROADMAP.md:38 e NEXUS_DECISIONS.md D-027 (:245) e D-030 (:292) | base T15; Marcus 14 | K73, K16, K07 | Texto bate com workflow e código (#161 e 1d736fd na main); reality audit OK | autorização para documentos de governança | Marcus |
| A61 | P3 | Trocar o banner do núcleo por texto no tom do README | base T16 | documentação | grep por "Production ready" e "62/62 (100%)" não encontra | coordenação com PRs do núcleo | Marcus |
| A62 | P3 | Resolver a L-014 duplicada | base T17 | documentação | Uma só entrada "### L-014" | autorização | Marcus |
| A63 | P3 | Adicionar LICENSE e ignorar .env | base T18 | higiene | Arquivo existe; .gitignore cobre .env | D20: escolha da licença | Marcus |
| A64 | P3 | Decidir a #276 e a ordem de #279 e #280 | base T19 | coordenação | Estado registrado; sem conflito pendente em documentos compartilhados | decisão do Pedro | Laird |
| A65 | P3 | Alinhar docstrings de RealMCTSPlanner e counterfactual_simulation ao que o código faz | Pearl T9 | K19, K25 | Docstrings descrevem o comportamento executado | nenhuma | Pearl |

### 3.6 Contagem

| Prioridade | Tarefas |
|---|---:|
| P0 | 5 |
| P1 | 30 |
| P2 | 26 |
| P3 | 6 |
| Total | 67 |

Fusões feitas: A01 (base T01 + Marcus 2); A03 (base T05 + Pearl T1); A04 (base T04 + Marcus 1); A26 (Seth 2 + Laird T5/C13/C14); A27 (Friston T1 + Seth 3 primeira parte + gap de Tenenbaum); A28 (Friston T2 + Seth C5); A34 (base T07 + Seth 3 segunda parte); A38 (base T10 + Dehaene T5); A49 (Friston T3 + base T20); A57 (Tenenbaum + Pearl); A58 (Tenenbaum + Seth + Friston); A60 (base T15 + Marcus 14); A39 com A17 e A43 (falhas esperadas de veto por alias e de redes semânticas).

## 4. Decisões que dependem do Pedro

- **D1 (A01):** resolvido na worktree: pedidos aceitos consomem orçamento; pedidos que excedem o limite são recusados.
- **D2 (A03):** resolvido na worktree: corrigida a fonte de candidatos do MCTS e verificada pela CLI pública v3.
- **D3 (A02):** semântica de planning_goal quando o roteador está ativo.
- **D4 (A04):** resolvido na worktree: a validação pós-Swarm usa `Vote.reasoning`.
- **D5 (A07):** resolvido na worktree: caracteres de preenchimento são separadores; operador sem chave canônica exige `allowed` explícito; `DEFAULT_VETOES` é imutável.
- **D6 (A09):** por módulo não integrado: integrar, manter isolado ou marcar como demonstração.
- **D7 (A11):** esquema para metadata e fatos tipados na memória, com migração do SQLite.
- **D8 (A14):** versionar entidades no KG ou delegar o tempo ao TemporalFactStore.
- **D9 (A17, A39):** política de efeitos vetados e destino das falhas esperadas.
- **D10 (A19):** consumidor real do broadcast ou broadcast declarado como instrumentação.
- **D11 (A24):** relógio injetável para o decay por tempo.
- **D12 (A27, A28, A58):** implementar minimização, modelo gerativo e níveis altos, ou reduzir as declarações. Friston e Seth ressalvam que "active inference" completa não é capacidade declarada.
- **D13 (A32):** ligar o temporal_store no cérebro (desligado por padrão) e escolher predicados funcionais padrão.
- **D14 (A33):** implementar o auto-decay ou retirar a declaração.
- **D15 (A37):** o contrato SQL/LIKE vale no modo semântico?
- **D16 (A41):** principal e escopo dos grants de ferramentas.
- **D17 (A47, A48):** investir em SCM com DAG e identificabilidade.
- **D18 (A54):** retornos antecipados de think() devem atualizar o workspace?
- **D19 (A56):** efeito de fan ou ausência documentada.
- **D20 (A63):** escolha da licença.
- **D21 (A64):** destino da #276 e ordem de #279 e #280.
- Outras: piso de 0,3 no conteúdo da recuperação contextual (Anderson: pode ser intencional); curiosidade desligada do erro de predição (Friston L8, sem tarefa).

## 5. O que não foi verificado

- Backends reais de visão e áudio; FAISS e SentenceTransformers no ambiente do CI (Marcus rodou modos C e D em venv próprio); psutil instalado; GPU.
- Qualidade funcional dos cerca de 30 módulos não integrados (só smoke tests).
- Execução ponta a ponta dos retornos antecipados de think() (Dehaene, só leitura).
- Eval e contratos de redes semânticas e memória de trabalho nos modos semânticos; concorrência do SQLite temporal e busy_timeout nas memórias hierárquica e episódica.
- EthicsGuard em português além de uma frase.
- Fidelidade a Anderson (1983); consumidores a jusante das ativações.
- Chamadas indiretas que passem prediction_error à curiosidade.
- Se algum chamador fora do repositório injeta temporal_store.
- Dashboard de observabilidade.
- Laird não rodou suíte completa, mutação nem CI; a base rodou.
- Pearl teve 3 erros de ambiente por falta de defusedxml na suíte completa do ambiente dele; a base, em Python 3.11 com o lock, teve 0 erros.

## 6. PRs abertas (só registradas)

Conferido com gh pr list às 12:38 (horário de Brasília).

| PR | Estado | Head | Conteúdo |
|---|---|---|---|
| #276 (rascunho) | CONFLICTING (DIRTY) | 1959b6f | rag_query recusa top_k inválido; toca CONTINUATION.md, NEXUS_EVIDENCE.md, NEXUS_KNOWLEDGE.md, knowledge_graph.py e contrato novo |
| #279 | MERGEABLE | 5a669d2 | ruff 0.17.6 para 0.17.7; hypothesis 6.170.33 para 6.174.1 |
| #280 | MERGEABLE | 35cd634 | precisão RFC 3339 em expira_em de claims; toca CONTINUATION.md |

Nenhuma foi tocada.
