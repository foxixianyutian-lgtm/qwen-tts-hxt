#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

"$ROOT_DIR/scripts/setup.sh"
"$ROOT_DIR/.venv/bin/python" "$ROOT_DIR/launch_webui.py" "$@"
