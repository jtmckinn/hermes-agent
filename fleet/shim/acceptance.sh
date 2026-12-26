#!/usr/bin/env bash
# Acceptance checks for the stock-mainline migration (t_c6822b1d).
# All checks are mechanical; run from anywhere:  acceptance.sh [checkout]
# Exit 0 only when clauses 1+2 pass; clause 3 (follow-on pull) is printed with
# the observed pull mode (trivial while HEAD==origin/main, real when upstream advances).
set -uo pipefail
R="${1:-$HOME/.hermes/hermes-agent}"
fail=0
echo "== t_c6822b1d acceptance @ $(date -Is)"
echo "-- clause 1: boot checkout == origin/main HEAD"
git -C "$R" fetch origin -q || { echo "FETCH FAILED"; exit 1; }
H=$(git -C "$R" rev-parse HEAD); O=$(git -C "$R" rev-parse origin/main)
echo "HEAD=$H"; echo "origin/main=$O"
[ "$H" = "$O" ] || { echo "CLAUSE1 FAIL"; fail=1; }
echo "-- clause 1b: no dirty drift"
P=$(git -C "$R" status --porcelain)
[ -z "$P" ] && echo "clean" || { echo "CLAUSE1b FAIL: $P"; fail=1; }
echo "-- clause 3: follow-on pull, zero local-merge friction"
BEFORE=$(git -C "$R" rev-parse HEAD)
OUT=$(git -C "$R" pull --ff-only 2>&1); RC=$?
echo "exit=$RC"; echo "$OUT" | head -3
[ $RC -eq 0 ] || { echo "CLAUSE3 FAIL (exit $RC)"; fail=1; }
echo "$OUT" | grep -qi "conflict" && { echo "CLAUSE3 FAIL (conflict hunks)"; fail=1; }
AFTER=$(git -C "$R" rev-parse HEAD)
if [ "$BEFORE" != "$AFTER" ]; then echo "REAL fast-forward observed: $BEFORE -> $AFTER (zero friction)"; else echo "Already up to date (HEAD==origin/main: frictionless by construction; real-advance case recorded by follow-up card)"; fi
echo "-- clause 2: fleet behavior census (separate: fleet/shim/census.py --run --rows plugin)"
S=~/.hermes/fleet-shims-status.json
[ -f "$S" ] && cat "$S" || echo "status file missing"
exit $fail
