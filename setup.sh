#!/usr/bin/env bash
# Set up the fixed ReChorus revision and install the official-protocol ELCRec models/runners.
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

# ReChorus add-on files (official-protocol ELCRec model and baselines).
# Framework source files are left untouched.
for f in ELCRecOfficial.py SASRecOfficial.py GRU4RecOfficial.py; do
    install -m 644 "$REPO_DIR/rechorus_addons/models/sequential/$f" \
        "$RECHORUS_DIR/src/models/sequential/$f"
done
for f in ELCRecOfficialRunner.py OfficialBaselineRunner.py; do
    install -m 644 "$REPO_DIR/rechorus_addons/helpers/$f" \
        "$RECHORUS_DIR/src/helpers/$f"
done
echo "Installed ReChorus add-on models and runners into $RECHORUS_DIR/src"

mkdir -p "$REPO_DIR/logs/official" "$REPO_DIR/logs/baseline_official" "$REPO_DIR/logs/ablation_official" "$REPO_DIR/checkpoints"
printf 'Setup complete.\nNext: prepare datasets (see README), then run scripts/run_official.sh\n'
