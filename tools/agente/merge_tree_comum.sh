# Biblioteca do merge-tree compartilhada pelos wrappers.
# Sourced. Não escolhe código de saída de guarda e não imprime o texto deles.
# merge_tree_comum <repo> <base> <head> <no_messages 0|1> <capture_stderr 0|1>
# Imprime a saída crua. O status devolvido é o do merge-tree.

_merge_tree_comum_run() {
  cd "$1" && git merge-tree --write-tree --name-only "${@:2}"
}

merge_tree_comum() {
  local repo=$1 base=$2 head=$3 no_messages=$4 capture_stderr=$5
  local -a extra=()
  local out rc
  if [[ $no_messages == 1 ]]; then
    extra=(--no-messages)
  fi
  if [[ $capture_stderr == 1 ]]; then
    out=$(_merge_tree_comum_run "$repo" "${extra[@]}" "$base" "$head" 2>&1) && rc=0 || rc=$?
  else
    out=$(_merge_tree_comum_run "$repo" "${extra[@]}" "$base" "$head") && rc=0 || rc=$?
  fi
  printf '%s' "$out"
  return "$rc"
}
