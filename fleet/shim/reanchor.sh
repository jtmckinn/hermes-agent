#!/usr/bin/env bash
# Post-sync re-anchor: after every upstream pull onto the stock checkout.
#   1) merge the new origin/main into fleet/keep-mainline (expect: the one known
#      conflict, or clean), 2) rebuild the bundle against the new stock state,
#      3) reload: nothing to restart — new processes pick the rebuilt bundle up;
#      arm a gateway restart window when core touched live gateway behavior.
# Zero-friction guarantee for the BOOT CHECKOUT is unaffected: the checkout has
# no local commits; all fleet code lives on fleet/keep-mainline + the bundle.
set -euo pipefail
KIT="${FLEET_SHIMS_KIT:-$HOME/.hermes/fleet-shims-kit}"
cd "$KIT"
git fetch origin
git merge origin/main --no-edit || {
  echo "reanchor: conflict(s) needing resolution:"
  git diff --name-only --diff-filter=U
  exit 75
}
python3 fleet/shim/build_bundle.py
echo "reanchor done: bundle rebuilt at $(git rev-parse --short HEAD) on base $(git rev-parse --short origin/main)"
