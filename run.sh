#!/usr/bin/env bash
set -euo pipefail

root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"

for argument in "$@"; do
    case "$argument" in
        --help|-h|--download-only)
            exec "${GWPF_PYTHON:-python3}" "$root/reproduce.py" "$@"
            ;;
    esac
done

if [[ -n "${GWPF_PYTHON:-}" ]]; then
    exec "$GWPF_PYTHON" "$root/reproduce.py" "$@"
fi

python="$root/.venv/bin/python"
if [[ ! -x "$python" ]]; then
    python3 -c 'import sys; sys.exit("GWPF requires Python 3.11 or newer") if sys.version_info < (3, 11) else None'
    python3 -m venv "$root/.venv"
fi

if ! "$python" -c 'import numpy, torch' 2>/dev/null; then
    torch_index="${GWPF_TORCH_INDEX:-}"
    if [[ -z "$torch_index" && "$(uname -s)" == Linux ]]; then
        torch_index="https://download.pytorch.org/whl/cpu"
    fi
    if [[ -n "$torch_index" ]]; then
        "$python" -m pip install 'torch>=2.6,<3' --index-url "$torch_index"
    fi
    "$python" -m pip install -r "$root/requirements.txt"
fi

exec "$python" "$root/reproduce.py" "$@"
