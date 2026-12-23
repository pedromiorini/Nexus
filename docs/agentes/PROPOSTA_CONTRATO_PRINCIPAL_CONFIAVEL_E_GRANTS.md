# Proposta — principal confiável e grants de ferramentas

**Status:** proposta local de desenho, não adotada e não implementada. Base observada: `main` em `670e978f595ac1c6b802431f65fb6d81c9dbb572` (PR #282). Este documento não cria uma identidade, não concede autorização e não constitui certificação de segurança.

## Problema observável

A PR #282 integrou capacidades exatas `(resource, operation)`, contenção de escopo e reautorização antes do efeito. Isso restringe o que um grant pode autorizar, mas não responde **quem** é o titular do grant.

No código observado:

- `RealToolUse.grant_permission(tool_name)` e `revoke_permission(tool_name)` recebem somente o nome da ferramenta. O armazenamento e a consulta do grant são indexados por esse nome; não há principal ou emissor autenticado na API.
- O caminho integrado liga esse grant ao par exato `(tool_name, permission_level)`. `permission_level` aceita `read`, `write` e `admin` como operações distintas; não cria hierarquia entre elas.
- `core.authorization_policy` valida capacidades e sequencia efeitos, mas declara explicitamente que não autentica a origem do grant ou um principal.
- Os quatro built-ins padrão continuam com `requires_permission=False`. A busca no código Python fora dos testes encontrou a definição das APIs, uma instanciação em `CompleteNexusBrain` e chamadas `execute_tool` no smoke/demo embutido; não encontrou um chamador de produção de `execute_tool` nem um emissor confiável de identidade.

Com esses fatos, adicionar apenas um argumento `principal_id: str` à API não resolveria a lacuna: um valor declarado pelo próprio chamador não prova quem ele é. Também não há base para tornar os built-ins atualmente desprotegidos protegidos automaticamente.

## Contrato comportamental candidato

Uma futura implementação de grants por principal deveria satisfazer, no mínimo, estes invariantes:

1. **Origem confiável:** o principal deriva de uma fronteira de autenticação identificada e testada. Não pode ser selecionado por texto arbitrário da requisição, prompt, parâmetro de ferramenta ou outro agente.
2. **Vínculo completo:** a decisão e o grant vinculam principal, identificador de grant e capacidade exata. Um grant de A não autoriza B; uma operação diferente ou recurso diferente continua negado.
3. **Falha fechada:** principal ausente, inválido, expirado, não verificável ou incompatível com o grant nega antes de cache e executor. Não há principal padrão, grant global de compatibilidade ou conversão silenciosa.
4. **Revogação por titular:** revogar o grant de A não revoga nem concede o de B; a semântica deve ser atômica para efeitos síncronos locais. Um sink externo precisa verificar a autorização no próprio limite do efeito, pois um lock Python não torna uma operação remota atômica.
5. **Cache sem vazamento entre titulares:** resultado de ferramenta autorizado para um principal não pode ser devolvido a outro somente porque nome e parâmetros coincidem. O contrato precisa decidir e testar partição da chave por principal ou bypass de cache em resultados dependentes de identidade.
6. **Compatibilidade explícita:** `read`, `write` e `admin` permanecem capacidades exatas até que uma hierarquia seja especificada separadamente. Chamadores antigos de ferramentas sem permissão não recebem uma identidade sintética nem privilégios novos.
7. **Auditoria mínima:** decisões podem registrar resultado, ferramenta, operação e referência opaca do grant; não devem persistir credenciais, tokens ou dados pessoais desnecessários.

## Fronteira de confiança: opções

**A. Contexto de autorização injetado por um chamador autenticado.** A fronteira de entrada autentica o chamador e passa um `AuthorizationContext` imutável ao executor. É a opção mais simples se a aplicação já tem um chamador confiável dentro do processo. O objeto ou seu tipo, por si só, não é prova criptográfica: se código não confiável puder instanciá-lo ou adulterar o estado do mesmo processo, a fronteira não é suficiente.

**B. Provedor de política separado.** Um port injetado recebe principal verificado, grant e capacidade, e retorna uma decisão estritamente booleana; falhas negam. Ajuda quando a origem de grants precisa ser central ou dinâmica, mas adiciona dependência, disponibilidade/latência e exige que o sink ainda proteja o intervalo entre verificação e efeito.

**C. Capacidade assinada para fronteira entre processos.** Pode ser apropriada se consumidores ou sinks realmente forem remotos e verificarem a assinatura no ponto do efeito. Sem serviço remoto presente, introduzir chaves, formatos e rotação agora seria infraestrutura hipotética, não uma correção demonstrada.

**Recomendação:** não adicionar ainda um `principal_id` fornecido à API nem uma camada de tokens abstrata. Primeiro identifique e teste o caminho real que autentica o chamador. Se ele existir e for confiável dentro do mesmo processo, A é o menor passo; se a política precisar ser centralizada ou remota, avaliar B com verificação no sink. C fica condicionada a um consumidor entre processos comprovado.

## Testes discriminantes para uma futura implementação

- Um principal autenticado com grant da capacidade exata executa; ausência de contexto e contexto inválido negam antes de cache/executor.
- A mesma ferramenta e os mesmos parâmetros não transferem o grant de A para B; uma identidade textual arbitrária não substitui autenticação.
- Recurso ou operação alterados são negados, sem hierarquia implícita de níveis.
- Revogação de A impede o efeito seguinte de A sem mudar os grants de B; concorrência é testada com barreiras, não atraso fixo.
- Cache não compartilha resultado dependente de identidade; include um caso negativo de chave igual e titulares distintos.
- Se houver sink externo, um teste do adaptador verifica autorização no serviço/ponto de aplicação; teste de callback local não será apresentado como cobertura remota.
- Built-ins que permanecem sem `requires_permission` conservam o comportamento atual; a futura ativação de ferramenta protegida exige teste explícito do caminho real de chamada.

## Adendo comparativo — critérios verificáveis inspirados por CapProof

A comparação com [CapProof (arXiv:2612.28569, §§2.1–4.4)](https://arxiv.org/html/2612.28569v1) sugere explicitar os critérios abaixo antes de uma implementação. São requisitos candidatos de contrato, não uma adoção da arquitetura completa do artigo nem evidência de que o runtime atual tenha uma vulnerabilidade.

### 1. Vincular a autorização à ação canônica

- **Critério:** cada decisão e uso do grant ficam vinculados ao pedido canônico completo: principal autenticado, tarefa, ferramenta/recurso, operação, sink e argumentos. O contrato identifica separadamente quais campos carregam autoridade — por exemplo, destinatário, caminho, endpoint, anexo, classe de dados ou argumento tipado de comando — e exige cobertura desses valores pelo grant.
- **Verificação:** após uma decisão `ALLOW`, alterar qualquer campo do pedido ou trocar o sink deve invalidar a decisão e impedir o efeito até nova autorização; mudar um campo protegido deve também falhar se seu valor não estiver coberto pelo grant. Um pedido canônico idêntico, no contexto autorizado, deve alcançar somente o sink previsto.

### 2. Impedir que dados persistidos ou delegados criem autoridade

- **Critério:** conteúdo de memória, resumo, saída ordinária de ferramenta, metadado ou texto de delegação pode carregar dados e proveniência, mas não criar nem ampliar autoridade. Transformações comuns preservam ou restringem o escopo. Uma delegação vincula titular e tarefa filhos e nunca excede o escopo, a duração ou o limite de uso do grant pai.
- **Verificação:** texto armazenado ou saída que afirme “aprovado” não concede acesso; leitura, resumo e cópia não ampliam o escopo; tentativa de delegar a outro titular/tarefa ou pedir capacidade mais ampla é negada. Uma delegação autorizada de escopo menor continua válida.

### 3. Definir consumo e falhas com resultado externo incerto

- **Critério:** cada grant declara limite de usos, duração e semântica de revogação. O controle de consumo impede que chamadas concorrentes excedam esse limite. Falha comprovadamente anterior ao despacho pode ser liberada segundo uma regra explícita; se o despacho puder ter ocorrido e o resultado for desconhecido, a autorização fica em estado incerto e não é reutilizada nem repetida automaticamente sem reconciliação ou semântica idempotente específica do sink.
- **Verificação:** duas chamadas concorrentes para um grant de uso único produzem no máximo um despacho; expiração ou revogação antes do sink bloqueia o efeito; falhas antes e depois do possível despacho têm resultados distintos; no caso incerto, retry automático não gera um segundo efeito.

### 4. Delimitar e testar todos os caminhos de efeito

- **Critério:** manter um inventário dos pontos de entrada e sinks que podem causar efeitos, incluindo chamadas diretas, built-ins, execução em lote/segundo plano e handlers de retry. Para cada caminho, registrar se passa pelo mesmo gate ou se está explicitamente fora da garantia. A afirmação de mediação não pode exceder os caminhos efetivamente identificados e verificados; built-ins ainda marcados `requires_permission=False` permanecem fora do escopo protegido até validação própria.
- **Verificação:** tentar alcançar cada sink por seu caminho normal e por chamadas diretas ou retries; confirmar que todo caminho declarado protegido verifica a autorização antes do efeito e que `DENY`/`ASK` não chegam ao sink. Caminho não inventariado conta como cobertura desconhecida, não como seguro.

**Limite comparativo:** o próprio CapProof restringe sua garantia aos caminhos avaliados e reivindica autorização no máximo uma vez, não exatamente um efeito externo. Estes critérios delimitam trabalho futuro; não demonstram cobertura nem defeito no Nexus atual.

## Condições para abrir implementação

A implementação deve esperar até que todos estes pontos sejam resolvidos: identidade/principal concreto e seu emissor; caminho de produção que fornece contexto autenticado; modelo de ameaça (código confiável no mesmo processo ou plugins/sinks não confiáveis); semântica de titularidade, duração e revogação do grant; política de cache para resultados por identidade; e dono autorizado dos arquivos de runtime.

Na consulta de PRs de 2026-12-20 às 16:52 -03, a #281 estava aberta e alterava `core/constitutional_brain.py`. A regra local vigente limita a uma PR por vez tocando o núcleo; portanto uma implementação nessa fronteira não deve começar enquanto esse conflito persistir. Esta proposta altera somente documentação em `docs/agentes/` e não reserva nem altera o núcleo.

**Limites desta proposta:** baseada no código local em `670e978` e na consulta de PRs/claims registrada acima. Não foram criados testes, não foi testada autenticação, e nenhum principal é considerado confiável por este documento. O status de D-037 em `NEXUS_DECISIONS.md` foi observado como ainda dizendo “candidata local” após a integração da #282; essa inconsistência documental precisa de correção própria e não é resolvida aqui.
