#!/usr/bin/env bash
# Antes de entregar um head como candidato a pronto/merge (§9C.3 v3.4.2):
# o claim do proprio agente tem de ter saido do CLAIMS.yaml no ultimo commit.
# uso: claim_saida.sh DIR AGENTE
# Saidas: 0 ok (nenhum claim de AGENTE) | 5 PARAR (claim de AGENTE ainda no head) | 3 entrada invalida.
set -uo pipefail
dir=${1:-}; ag=${2:-}; PY=${PY:-python3}
[[ -n $ag ]] || { echo "ENTRADA INVALIDA: AGENTE vazio" >&2; exit 3; }
[[ -n $dir && -d $dir && -f $dir/docs/agentes/CLAIMS.yaml ]] || { echo "ENTRADA INVALIDA: $dir sem docs/agentes/CLAIMS.yaml" >&2; exit 3; }
"$PY" - "$dir/docs/agentes/CLAIMS.yaml" "$ag" <<'PYEOF'
import re, sys
path, ag = sys.argv[1], sys.argv[2]
txt = open(path, encoding="utf-8").read()
try:
    import yaml
except ImportError:
    yaml = None
if yaml is not None:
    try:
        d = yaml.safe_load(txt)
    except yaml.YAMLError as e:
        print(f"ENTRADA INVALIDA: YAML: {e}", file=sys.stderr); sys.exit(3)
    if not isinstance(d, dict) or not isinstance(d.get("claims"), list):
        print("ENTRADA INVALIDA: sem lista claims", file=sys.stderr); sys.exit(3)
    agentes = [str(c.get("agente", "")) for c in d["claims"] if isinstance(c, dict)]
else:
    # subconjunto estrito: 'claims: []' ou 'claims:' seguido de itens '- agente: X'
    linhas = [l.split(" #")[0].rstrip() for l in txt.splitlines() if l.strip() and not l.lstrip().startswith("#")]
    cl = [l for l in linhas if re.match(r"^claims:", l)]
    if len(cl) != 1 or not re.fullmatch(r"claims:(\s*\[\])?", cl[0]):
        print("ENTRADA INVALIDA: linha claims fora do subconjunto", file=sys.stderr); sys.exit(3)
    agentes = [m.group(1).strip("\"'") for l in linhas for m in [re.match(r"^\s*-\s*agente:\s*(\S+)\s*$", l)] if m]
    if cl[0].endswith("[]") and agentes:
        print("ENTRADA INVALIDA: claims: [] com itens", file=sys.stderr); sys.exit(3)
meus = [a for a in agentes if a == ag]
if meus:
    print(f"PARAR: {len(meus)} claim(s) de {ag} ainda em CLAIMS.yaml; faça o commit de remoção (§9C.3), push e espere o CI desse head antes de relatar", file=sys.stderr)
    sys.exit(5)
print(f"OK: nenhum claim de {ag} ({len(agentes)} claim(s) de outros agentes)")
PYEOF
