#!/usr/bin/env bash
# Guarda pins_teste: onde o SHA-256 atual de cada arquivo esta fixado no repo.
# uso: pins_teste.sh DIR ARQ...
# saidas: 0 sem pin em test_*.py; 4 ha pin em test_*.py; 3 entrada invalida.
# Citacao em *.md ou sob docs/ imprime CITADO e nao altera o rc.
set -uo pipefail
dir=${1:-}
shift || true
if [[ ! -d $dir || $# -eq 0 ]]; then
  echo "uso: pins_teste.sh DIR ARQ..." >&2
  exit 3
fi
dentro=$(git -C "$dir" rev-parse --is-inside-work-tree 2>/dev/null) || dentro=nao
if [[ $dentro != true ]]; then
  echo "entrada invalida: DIR fora de repositorio git: $dir" >&2
  exit 3
fi
achou=0
for a in "$@"; do
  if [[ ! -f $dir/$a ]]; then
    echo "ausente: $a" >&2
    exit 3
  fi
  h=$(sha256sum -- "$dir/$a" | cut -d' ' -f1)
  pins=$(git -C "$dir" grep -nF -I -- "$h" -- ':(glob)**/test_*.py' ":(exclude)$a" 2>/dev/null | cut -d: -f1,2 || true)
  citados=$(git -C "$dir" grep -nF -I -- "$h" -- ':(glob)**/*.md' ':(glob)docs/**' ":(exclude)$a" ':(exclude,glob)**/test_*.py' 2>/dev/null | cut -d: -f1,2 || true)
  if [[ -n $pins ]]; then
    achou=1
    while IFS= read -r l; do
      [[ -z $l ]] && continue
      echo "PIN $a ($h) em $l"
    done <<< "$pins"
  fi
  if [[ -n $citados ]]; then
    while IFS= read -r l; do
      [[ -z $l ]] && continue
      echo "CITADO $a ($h) em $l"
    done <<< "$citados"
  fi
done
if [[ $achou -eq 1 ]]; then
  echo "Inclua a troca desses digests no pre-registro."
  exit 4
fi
echo "OK: sem pins"
exit 0
