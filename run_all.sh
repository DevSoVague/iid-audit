#!/usr/bin/env bash
# Reproduce everything: regenerate the audit notebook, run the federated audit, execute the notebook.
#   bash run_all.sh                 (uses `python` on PATH; set PYTHON=... to choose, IID_DATA_ROOT=... for the data)
# Takes about 3 minutes on a laptop. Outputs: iid_audit.ipynb (executed), audits/*.csv, federated/out/*.csv
set -euo pipefail
cd "$(dirname "$0")"
PY="${PYTHON:-python}"
export IID_DATA_ROOT="${IID_DATA_ROOT:-$PWD/data/hospitals}"
if [ ! -f "$IID_DATA_ROOT/hospital_a/features.parquet" ]; then
  echo "No data at $IID_DATA_ROOT. Download it first (README.md, step 2)." >&2; exit 1
fi

echo "== 1/3 generate iid_audit.ipynb from _scripts/make_audit.py"
"$PY" _scripts/make_audit.py iid_audit.ipynb

echo "== 2/3 federated audit (two harness rounds + aggregate)"
PYTHON="$PY" bash federated/run_federated.sh "$IID_DATA_ROOT"

echo "== 3/3 execute the notebook"
"$PY" -m jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=1800 \
      --ExecutePreprocessor.kernel_name=python3 iid_audit.ipynb
echo "done: iid_audit.ipynb executed; tables in audits/ and federated/out/"
