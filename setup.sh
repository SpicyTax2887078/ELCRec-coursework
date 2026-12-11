#!/usr/bin/env bash
# Set up the fixed ReChorus revision and wire in the ported ELCRec model.
# Usage: ./setup.sh [RECHORUS_DIR]
set -euo pipefail

RECHORUS_COMMIT=c164ec4303cc20ddcfbd1b57de366a481811d1e5
REPO_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
RECHORUS_DIR=${1:-"$REPO_DIR/ReChorus"}

if [ ! -d "$RECHORUS_DIR/.git" ]; then
    echo "Cloning ReChorus into $RECHORUS_DIR"
    git clone https://github.com/THUwangcy/ReChorus.git "$RECHORUS_DIR"
fi

echo "Checking out ReChorus $RECHORUS_COMMIT"
git -C "$RECHORUS_DIR" fetch --all --quiet
git -C "$RECHORUS_DIR" checkout "$RECHORUS_COMMIT"

install -m 644 "$REPO_DIR/ELCRec.py" "$RECHORUS_DIR/src/models/sequential/ELCRec.py"
echo "Installed ELCRec.py -> $RECHORUS_DIR/src/models/sequential/ELCRec.py"

mkdir -p "$REPO_DIR/logs/main" "$REPO_DIR/logs/temperature" "$REPO_DIR/checkpoints/temperature"
printf 'Setup complete.\nNext: prepare datasets (see README), then run scripts/run_all.sh\n'
