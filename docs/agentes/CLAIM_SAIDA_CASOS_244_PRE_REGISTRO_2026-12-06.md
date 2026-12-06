# Pré-registro — três casos de replay da saída do claim (2026-12-06)

Gravado antes da execução. Base `a190f97d53082c2a26d8aab18f4886a675345926`. Agent-Id: `grok-bot`. Branch `cursor/claim-saida-casos-244-8a2a`.

Critérios congelados. Falha em qualquer um = parar e relatar. Não ajustar critério nem linha depois do resultado.

1. `S-origem-244-head` `saida 9234988 grok-bot` → 5. O SHA `9234988` é o head da PR #244 (`92349884585bc54a3b7bbbab18215618a41918d4`).
2. `S-anterior-main-d967ed4` `saida d967ed4 grok-bot` → 0.
3. `S-incompat-244-outro-agente` `saida 9234988 axis` → 0.
4. `bash tools/agente/replay/run_replay.sh` sai 0 com 59/59 (56 linhas já na `main` mais estas três).

Este arquivo não altera `docs/agentes/INSTRUCOES_AGENTE_NEXUS_v3.md`, `test_*.py`, workflows, timeouts, `tools/targeted_mutation.py` nem `tools/cognitivo_mutation.py`. Não edita as PRs #243, #244 e #245.
