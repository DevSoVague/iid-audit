#!/usr/bin/env bash
# Federated audit, end to end: two harness rounds (only summaries leave each hospital), then aggregate.
#   bash federated/run_federated.sh [DATA_ROOT]        (PYTHON=... to pick the interpreter, HARNESS=... the harness)
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(cd "$HERE/.." && pwd)"
DATA="${1:-${IID_DATA_ROOT:-$ROOT/data/hospitals}}"
# The audit harness (harness.py) comes from the data source's repository; see README.md, "Data source and credits".
HARNESS="${HARNESS:-$ROOT/harness/harness.py}"
if [ ! -f "$HARNESS" ]; then echo "Harness not found at $HARNESS. Set HARNESS=/path/to/harness.py (see README.md)." >&2; exit 1; fi
PY="${PYTHON:-python}"

rm -f "$HERE/network_constants.json"
echo "== round 1: summaries + embedding sums"
(cd "$HERE" && "$PY" "$HARNESS" --data "$DATA" --audit my_audit:audit --out "$HERE/summaries_round1.json")
"$PY" "$HERE/aggregate.py" "$HERE/summaries_round1.json" --round1
echo "== round 2: summaries + duplicate fingerprints"
(cd "$HERE" && "$PY" "$HARNESS" --data "$DATA" --audit my_audit:audit --out "$HERE/summaries.json")
echo "== aggregate"
"$PY" "$HERE/aggregate.py" "$HERE/summaries.json" --out "$HERE/out"
