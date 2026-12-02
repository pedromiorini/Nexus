#!/usr/bin/env bash
# shim de replay: exec do canônico tools/agente/predeleg.sh. Não classifica conflito.
exec "$(cd "$(dirname "$0")/.." && pwd)/predeleg.sh" "$@"
