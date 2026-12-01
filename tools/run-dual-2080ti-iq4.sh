#!/bin/sh
set -eu

if [ "$#" -ne 1 ]; then
    printf 'Usage: %s /path/to/iq4-profile.json\n' "$0" >&2
    exit 2
fi

ROOT=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
PROFILE=$(realpath -- "$1")
PYTHON=${STRATA_PYTHON:-python3}
HOST=${STRATA_HOST:-127.0.0.1}
PORT=${STRATA_PORT:-9931}

cd "$ROOT/terminal"
exec "$PYTHON" strata.py serve --engine strata --profile "$PROFILE" --host "$HOST" --port "$PORT"
