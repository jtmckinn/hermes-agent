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
# The bundle is only half the seam. The other half is one .pth per interpreter that
# runs Hermes code, and interpreters get replaced under us by tool provisioning
# (tools/python-3.14.7 -> python-3.14.9, 2026-12-26 03:23) without anything
# re-anchoring it: the gateway and every managed worker then ran 142 modules as
# stock bytes while the old installer's --status still reported a green install
# (t_87db23e5). install.py resolves interpreters from the launchers and the live
# unit instead of globbing shapes, verifies by RUNNING each interpreter, and exits
# nonzero when a required one has no working seam — so a re-anchor cannot be green
# on an unanchored gateway. This also refreshes ~/.hermes/fleet-shims/install.py,
# the local snapshot the gateway's ExecStartPre hook re-runs on every start.
python3 fleet/shim/install.py || {
  echo "reanchor: bundle rebuilt but the interpreter seam is NOT anchored (exit $?)" >&2
  exit 76
}
echo "reanchor done: bundle rebuilt at $(git rev-parse --short HEAD) on base $(git rev-parse --short origin/main)"
