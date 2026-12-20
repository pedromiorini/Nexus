# Implementação local — escopo de delegação e revogação por efeito

**Status:** implementação local e não publicada na branch `work/delegated-authorization-contracts-20261220`, baseada em `origin/main` `7e0b7e6ecc686cd09456a3a2d87051f14bd81d0c`. As mudanças permanecem unstaged e sem commit; não constituem política de autorização para identidades ou sinks externos.

## Comportamento integrado

`RealToolUse.grant_permission` ainda conserva o índice de compatibilidade por nome, mas agora também armazena um escopo imutável com o par exato `(tool_name, permission_level)` observado no grant. A chamada valida esse escopo antes de avançar e o consulta novamente imediatamente antes do efeito. A checagem final e o callback local síncrono são protegidos pelo mesmo `_permission_lock`: uma revogação concorrente de outra thread ocorre antes do gate e bloqueia o efeito, ou aguarda o callback atual terminar. O efeito já iniciado não é desfeito; a próxima checagem falha fechado. Um resultado de cache é tratado como efeito. Nesse caminho, um lock externo permanece ativo do gate até a avaliação da expressão de retorno em `execute_tool`, fechando também a janela entre o callback do cache e o retorno ao chamador.

O executor integrado usa `run_effect_sequence` com um efeito por chamada built-in. Os executores built-in presentes são funções locais; não há um sink remoto ou operação externa nesse caminho. `permission_level` é vinculado como operação exata, sem hierarquia automática entre `read`, `write` e `admin`.

## Contrato 1 — delegar sem ampliar o escopo do pai

Um direito atômico é o par exato `(resource, operation)`, representado por `Capability`. Um escopo é um `frozenset[Capability]`; não há curingas nem semântica de produto cartesiano entre recursos e operações.

`delegation_scope_is_subset(parent_scope, requested_child_scope)` retorna `True` somente se ambos os escopos forem `frozenset` válidos e cada capacidade solicitada pelo filho existir literalmente no escopo do pai. Escopo igual, subconjunto estrito e escopo-filho vazio são válidos. Recurso novo, operação nova, combinação cruzada não presente no pai, tipo inválido, valor vazio ou coerção implícita são negados. Valores `Capability` com campos malformados podem existir como dados, mas a função retorna `False` sem conversão silenciosa.

Um escopo-pai malformado também é inválido, mesmo quando o filho repete exatamente a mesma capacidade malformada; igualdade de valores não substitui validação.

A comparação de escopos não autentica o grant, emissor ou principal e não cria, por si só, um grant filho. O `RealToolUse` atual não tem identidade de principal, cadeia de delegação, expiração ou fonte autoritativa distribuída; `grant_id` no caminho integrado é o nome legado da ferramenta. Capacidades adicionais — como destinatários ou limites de parâmetros — exigem recursos reais e relações de contenção definidas.

## Contrato 2 — revalidar no ponto de cada efeito

`run_effect_sequence(grant_id, effects, authorize, apply)` recebe efeitos em tupla ordenada. Para cada efeito, chama `authorize(grant_id, effect.capability)` imediatamente antes de `apply(effect)`. Só o valor literal `True` autoriza. Retorno inválido, negação ou exceção do autorizador interrompe a sequência antes daquele efeito e de todos os seguintes. O runner genérico, sozinho, não sincroniza os dois callbacks contra uma revogação concorrente.

A autorização não é um snapshot para a sequência inteira. Se o autorizador revogar o grant durante `apply` de um efeito, esse efeito iniciado pode terminar; o runner faz uma nova checagem antes do próximo efeito, que deve ser bloqueado. Efeitos anteriores não são desfeitos automaticamente. O resultado distingue conclusão integral de parada por negação e informa quantos efeitos terminaram e o índice zero-based do efeito bloqueado. Na integração atual, a trava cobre a checagem e o callback local; uma revogação reentrante no mesmo executor pode remover o grant enquanto a operação atual termina, e chamadas/efeitos seguintes falham fechado.

Se `apply(effect)` lançar uma exceção, o runner a propaga sem iniciar efeitos posteriores e sem tentar repetir o efeito que falhou. O sink pode ter aplicado a mudança antes de perder a resposta; portanto, a operação fica com resultado incerto e não há `EffectSequenceResult` confiável para esse caminho. O chamador deve reconciliar o estado no sink antes de qualquer repetição.

O contrato verifica ordem e rechecagem num harness determinístico. A integração atual chama o runner para um único efeito por despacho e usa executores built-in locais e síncronos. Três testes com barreiras reproduzem corridas no executor e no cache: gate→callback e callback do cache→retorno de `execute_tool`. Um `RLock` instrumentado registra a tentativa de aquisição pela thread revogadora e se outra thread ainda detém o lock naquele instante; os testes não inferem bloqueio por uma espera fixa após um evento anterior à chamada. Isso não prova revogação entre várias operações externas. Em sink remoto, durável ou irreversível, o runner genérico ainda pode ter TOCTOU: o próprio serviço que aplica o efeito precisa validar autorização atomicamente ou documentar a janela. Resultado parcial deve continuar sendo tratado como parcial.

## API implementada e coberta pelos testes

`core.authorization_policy` expõe:

- `Capability(resource: str, operation: str)`;
- `Effect(capability: Capability, payload: object)`;
- `EffectSequenceResult(complete: bool, completed_count: int, blocked_index: int | None)`;
- `delegation_scope_is_subset(parent_scope, requested_child_scope) -> bool`;
- `run_effect_sequence(grant_id, effects, authorize, apply) -> EffectSequenceResult`.

`test_authorization_delegation_effect_revocation_contract.py` cobre a API pura e sua ligação a `RealToolUse`, incluindo o bloqueio de uma capacidade ampliada, revogação durante um efeito, negação de cache após revogação e três corridas concorrentes com barreiras e lock instrumentado. O runner propaga exceções do sink; `execute_tool` as converte em falha estruturada. Como os executores integrados são locais e puros, a incerteza de um sink externo ainda não faz parte do resultado de `ToolExecutionResult` e precisa ser resolvida antes de conectar efeitos remotos.

## Casos discriminantes cobertos

- Delegação igual ou estritamente mais estreita passa; recurso extra, operação extra e par cruzado de recurso/operação falham.
- Escopo vazio do filho passa; escopos mutáveis/malformados — inclusive um pai malformado repetido idêntico pelo filho — e capacidades inválidas falham sem coerção.
- Uma sequência válida chama autorização e efeito na ordem `autorizar(e0) → aplicar(e0) → autorizar(e1) → aplicar(e1)`.
- Grant revogado antes do primeiro efeito não produz efeito.
- Revogação durante o primeiro efeito permite somente esse efeito terminar; a segunda checagem observa a revogação e bloqueia o efeito seguinte, com resultado parcial.
- Retorno de autorização diferente de `True` ou exceção do autorizador falha fechado e não invoca o sink.
- Exceção do sink é propagada, não provoca repetição nem efeito posterior; o estado do efeito que lançou a exceção permanece incerto até reconciliação externa.
- A integração de `RealToolUse` liga o grant ao nível exato no momento de sua concessão e bloqueia aumento posterior de escopo.
- Revogação durante a cópia de um cache hit impede que o resultado seja divulgado; a revogação dentro do executor permite somente a chamada já iniciada terminar.
- Barreiras e `RLock` instrumentado cobrem gate→callback no executor e no cache, e callback do cache→retorno de `execute_tool`; registram tentativa e contenção da thread revogadora sem atraso fixo.

## Limites e próximo passo

Esta implementação local não autentica usuários, bots, emissores ou grants delegados; não fornece criação de grant filho, expiração, persistência, semântica hierárquica dos níveis, proteção contra bypass fora de `RealToolUse` nem revogação atômica em serviços remotos. Nos built-ins locais, o lock cobre o callback síncrono e, no caminho de cache, a expressão de retorno de `execute_tool`; adaptadores remotos não devem herdar essa garantia sem validação atômica no sink. Antes de expor ferramenta sensível ou conectar um sink externo, será necessário definir e validar essas fronteiras no serviço que efetua a operação. Os testes locais não constituem certificação de segurança.
