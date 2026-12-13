#!/usr/bin/env bash
# Full CPU replay of recover_agree after the neural training in README.md.
set -euo pipefail
umask 077
cd "$(dirname "$0")"
export DATA=${DATA:-"$PWD/data"} PRIVATE=${PRIVATE:-"$PWD/private"}
export PYTHONDONTWRITEBYTECODE=1
result=${ANSWER:-answer.csv}
ANSWER="$PRIVATE/round10/fresh.csv" bash reproduce_fresh.sh
bash reproduce_services.sh recover_agree
src="$PRIVATE/round10/ready/recover_agree/answer.csv"
if [[ -e "$result" ]]; then
    cmp "$src" "$result" || { echo "Choose a new ANSWER path to preserve the existing file." >&2; exit 1; }
else
    cp "$src" "$result"
fi
python verify.py --test "$DATA/test.csv" "$result"
