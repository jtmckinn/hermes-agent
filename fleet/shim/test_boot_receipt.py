#!/usr/bin/env python3
"""The gateway leaves its own boot receipt (t_c0563918).

fleet-shims-status.json is shared: every Hermes process rewrites it when it
registers plugins, so the gateway's own verdict survives only until the next
worker or cron run (about a minute). Two governed boots lost their identity
proof to readers that arrived later. The receipt is written by the gateway,
inside register(), so no reader has to win a race.

    python3 fleet/shim/test_boot_receipt.py        # needs a systemd user manager

The gateway role is played by a real transient systemd unit, because the
discriminator is what systemd stamps on the unit's main process.
"""
import json
import os
import shutil
import stat
import subprocess
import sys
import tempfile
import unittest
import uuid
from pathlib import Path

HERE = Path(__file__).resolve().parent
# -S: a seamed interpreter's .pth would import the LIVE bootstrap before the fixture's.
PY = [sys.executable, "-S"]
LOADED = "a" * 40
MOVED = "b" * 40

# Runs as the unit's main process, as its child (argv "child"), or outside systemd.
DRIVER = r'''
import importlib.util, json, logging, os, subprocess, sys
from pathlib import Path
plugin, unit, mode = Path(sys.argv[1]), sys.argv[2], sys.argv[3]
logging.basicConfig(level=logging.INFO, stream=sys.stderr)
sys.path.insert(0, str(plugin))
import fleet_shims_bootstrap  # the .pth does this at interpreter start
if mode == "moved":
    m = plugin / "bundle" / "manifest.json"
    m.write_text(m.read_text().replace("a" * 40, "b" * 40))
spec = importlib.util.spec_from_file_location("shim_plugin", plugin / "__init__.py")
mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
mod.GATEWAY_UNIT = unit
mod.register(None)
if mode == "main":
    d = Path(os.environ["HERMES_HOME"]) / "state/fleet/gateway-boot-receipts"
    first = {p.name: (p.read_bytes(), p.stat().st_mtime_ns) for p in d.glob("*")}
    subprocess.run([sys.executable, "-S", __file__, str(plugin), unit, "child"], check=True)
    mod.register(None)  # force-rescan in the same process
    last = {p.name: (p.read_bytes(), p.stat().st_mtime_ns) for p in d.glob("*")}
    Path(os.environ["HERMES_HOME"], "unchanged").write_text(json.dumps(first == last))
'''


class BootReceipt(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="boot-receipt-"))
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
        self.home = self.tmp / "home"
        self.home.mkdir()
        self.plugin = self.tmp / "plugin"
        (self.plugin / "bundle" / "shimroot").mkdir(parents=True)
        shutil.copyfile(HERE / "plugin__init__.py", self.plugin / "__init__.py")
        shutil.copyfile(HERE / "bootstrap.py", self.plugin / "fleet_shims_bootstrap.py")
        checkout = self.tmp / "checkout"
        checkout.mkdir()
        (self.plugin / "bundle" / "manifest.json").write_text(json.dumps({
            "base_commit": "c" * 40, "keep_commit": LOADED, "checkout_root": str(checkout),
            "modules": {"widget": {"shim": "widget.py", "fork_only": True}}}))
        self.driver = self.tmp / "driver.py"
        self.driver.write_text(DRIVER)
        self.receipts = self.home / "state/fleet/gateway-boot-receipts"

    def unit_run(self, mode, unit_name=None):
        unit = "boot-receipt-test-%s.service" % uuid.uuid4().hex[:8]
        return subprocess.run(
            ["systemd-run", "--user", "--wait", "--pipe", "--collect", "--quiet", "--unit=" + unit,
             "--setenv=HERMES_HOME=%s" % self.home, *PY, str(self.driver),
             str(self.plugin), unit_name or unit, mode],
            capture_output=True, text=True, timeout=60)

    def test_gateway_main_process_leaves_one_immutable_receipt_that_survives_other_writers(self):
        run = self.unit_run("main")
        self.assertEqual(run.returncode, 0, run.stderr)
        files = list(self.receipts.glob("*"))
        self.assertEqual(len(files), 1, files)
        got = json.loads(files[0].read_text())
        self.assertEqual(files[0].name, "gateway-written-status.%d.json" % got["written_by_pid"])
        self.assertEqual(got["built_from"], LOADED)
        self.assertRegex(got["invocation_id"], r"^[0-9a-f]{32}$")
        self.assertEqual(stat.S_IMODE(files[0].stat().st_mode), 0o444)
        self.assertEqual((self.home / "unchanged").read_text(), "true")

    def test_receipt_names_the_bundle_loaded_at_boot_when_disk_moved_since(self):
        run = self.unit_run("moved")
        self.assertEqual(run.returncode, 0, run.stderr)
        got = json.loads(next(self.receipts.glob("*")).read_text())
        self.assertEqual(got["built_from"], LOADED)
        status = json.loads((self.home / "fleet-shims-status.json").read_text())
        self.assertEqual(status["built_from"], MOVED)

    def test_another_systemd_unit_leaves_no_receipt(self):
        run = self.unit_run("other", unit_name="hermes-gateway.service")
        self.assertEqual(run.returncode, 0, run.stderr)
        self.assertTrue((self.home / "fleet-shims-status.json").is_file())
        self.assertFalse(self.receipts.exists())

    def test_process_outside_systemd_leaves_no_receipt(self):
        env = {k: v for k, v in os.environ.items() if k != "SYSTEMD_EXEC_PID"}
        env["HERMES_HOME"] = str(self.home)
        subprocess.run([*PY, str(self.driver), str(self.plugin), "x.service", "other"],
                       env=env, check=True, capture_output=True, timeout=60)
        self.assertTrue((self.home / "fleet-shims-status.json").is_file())
        self.assertFalse(self.receipts.exists())

    def test_failed_receipt_write_is_an_error_and_never_breaks_registration(self):
        (self.home / "state").write_text("a file where the directory belongs")
        run = self.unit_run("other")
        self.assertEqual(run.returncode, 0, run.stderr)
        self.assertIn("ERROR:fleet_core_shims:fleet-core-shims: gateway boot receipt NOT written", run.stderr)


if __name__ == "__main__":
    unittest.main(verbosity=2)
