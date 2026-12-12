# Pré-registro — extração de BeliefTracker e contratos dependentes de posição

- Data: 2026-12-12
- Base: `e0cf622e2f9d74046ce1857ad4fa2daea5f05ef9` (`origin/main`)
- Branch isolada: `feat/belief-tracker-extraction-20261212`
- Escopo autorizado: manter a extração de `MentalState`, `BeliefUpdate` e `BeliefTracker`; ajustar apenas os contratos que falharam por posição absoluta no código; recalcular somente os pins efetivamente referenciados aos arquivos de teste alterados.
- Fora de escopo: outras mudanças de produção, mudança de comportamento, alteração de workflow/lock, novas dependências, outros pins, commit, push, PR, merge ou alteração de `main`.

## Fato observado antes deste ajuste

A suíte na candidata executou 1.855 testes, com 8 falhas, 9 skips e 5 expected failures. A revisão independente atribuiu sete falhas a três números absolutos de linha esperados por `test_router_episodic_memory_bridge_contract.py` (9905, 9370 e 9897) e uma falha ao acesso `source[10436]` em `test_episodic_b2b_open_current_contract.py`. Os mesmos quatro testes passaram na base limpa. O trecho procurado pela segunda asserção está na linha 10299 da candidata. O pin de `test_router_episodic_memory_bridge_contract.py` é consumido por `test_cognitivo_mutation_classifier_contract.py`, `test_episodic_b2b_open_current_contract.py` e documentação histórica.

## Contrato comportamental

- C1: os casos inválidos de prompt/contexto continuam levantando as mesmas classes e mensagens de erro, antes de qualquer chamada à memória.
- C2: cada caso continua demonstrando que a falha ocorre dentro da função-alvo esperada; substituir o número absoluto de linha por um localizador estável e específico de função/trecho, sem enfraquecer o ponto observado.
- C3: a asserção de `test_n8_bridge_kwargs_stay_query_and_limit` continua verificando que o caminho de chamada correto no código fonte passa `query`, `limit` e `include_current_open=True`, sem depender de índice absoluto de linha.
- C4: a extração de produção permanece sem mudança comportamental e com apenas `MentalState`, `BeliefUpdate` e `BeliefTracker` movidos/reexportados.
- C5: somente os digests de testes existentes cujos bytes forem deliberadamente alterados são recalculados; os demais pins e o catálogo de mutantes ficam intactos.

## Resultado que refuta a correção

Reprovar se algum controle válido mudar; se um caso negativo deixar de falhar no ponto esperado ou começar a chamar a memória; se o localizador aceitar código diferente do trecho alvo; se qualquer pin não correspondente aos testes editados mudar; ou se a suíte de regressão continuar falhando por estas posições.

## Verificações planejadas

1. Executar RED dos casos-alvo na candidata original (já observado: 8 falhas na suíte completa; os testes equivalentes passaram na base limpa).
2. Após a alteração, rodar os testes de router/ponte afetados em `pytest` e `unittest`.
3. Rodar `pins_teste.sh` nos arquivos alterados e recalcular apenas os hashes reportados como referências ativas.
4. Rodar o contrato novo de extração sob `pytest` e `unittest`, além de `compileall`, Ruff e `git diff --check`.
5. Rodar novamente a suíte completa e comparar o resultado com os critérios acima.

## Registro da atualização mínima de pins

- Digest de `test_router_episodic_memory_bridge_contract.py`: `95800613c0d845de3012a31415b7f4ecf82b40480abef0405546899eb05e3f85` → `7c041b36506ef68702ce028662f9494e4343e189569ccf7fadce01b1eaa0aa9c`.
- O digest novo foi colocado somente nos pins ativos de `test_cognitivo_mutation_classifier_contract.py` e `test_episodic_b2b_open_current_contract.py`. As citações históricas em `docs/agentes/LICOES_APRENDIDAS.md` e `docs/agentes/PINS_TESTE_PRE_REGISTRO_2026-12-02.md` foram preservadas como evidência do estado de 2026-11-26.
- `test_episodic_b2b_open_current_contract.py` não tinha pin ativo em outro `test_*.py`; seu hash mudou por esta atualização localizada, sem dependência de pin adicional.
- A execução de `bash tools/agente/pins_teste.sh "$PWD" test_router_episodic_memory_bridge_contract.py test_episodic_b2b_open_current_contract.py test_cognitivo_mutation_classifier_contract.py test_belief_tracker_extraction_contract.py` listou apenas os dois pins ativos acima (saída 4, conforme o contrato do script); os outros três arquivos não têm pin ativo em `test_*.py`.
- Comparação de AST com `origin/main`: `MentalState` e `BeliefUpdate` são idênticas; os corpos de `BeliefTracker.update_belief` e `detect_false_belief` diferem apenas por espaços finais em linhas vazias dentro das docstrings. `ast.unparse` confirma texto executável igual; nenhuma alteração de produção foi feita para reproduzir whitespace não semântico.

## Validação final

- Contratos focados passaram em `pytest` e `unittest`: `test_router_episodic_memory_bridge_contract.py` (26 testes; 15 subtestes), `test_episodic_b2b_open_current_contract.py` (13 testes) e `test_belief_tracker_extraction_contract.py` (7 testes; 3 subtestes). Em `unittest`, os resultados foram 26/26, 13/13 e 7/7, sem skips.
- Passaram `python -m compileall -q .`, `python -m ruff check .` e `git diff --check`; também foi conferido whitespace nos arquivos novos, sem problemas.
- A suíte integral (`python -m pytest -q`) terminou com 1.841 aprovados, 9 skips, 5 xfails e 9.519 subtestes aprovados, sem falhas. Não foram observadas regressões atribuíveis à extração nessa execução.
- Nos testes focados por `unittest`, faltavam `psutil` e FAISS/SentenceTransformers; os avisos indicaram uso do fallback por palavras-chave.
- A revisão independente final foi somente leitura e não encontrou achados concretos de compatibilidade, semântica, força dos testes, pinning ou escopo. Não executou testes; a validação dinâmica está registrada acima.
- Estado ao concluir: `HEAD` permaneceu em `e0cf622e2f9d74046ce1857ad4fa2daea5f05ef9`, igual a `origin/main`; sem stage, commit ou publicação. O pin atualizado em `test_cognitivo_mutation_classifier_contract.py` faz parte da alteração mínima autorizada para manter o teste-router protegido.

## Nota de processo desta rodada

Para a próxima extração que altere contratos de teste, executar `pins_teste.sh` depois da mudança e antes da suíte integral: nesta rodada ele confirmou exatamente dois consumidores ativos do digest, evitando mexer nas referências históricas.
