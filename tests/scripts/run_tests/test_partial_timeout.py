"""Partial timeout output is evidence, never a zero-test verdict or a pass."""
import json
import subprocess
import sys
from pathlib import Path


import pytest

from scripts import run_tests_parallel as runner
from tests.scripts.test_run_tests_parallel import _probe_root


@pytest.mark.parametrize('output,expected', [
    ('collected 8 items\n\na.py::test_a PASSED [ 12%]\na.py::test_b PASSED [ 25%]\na.py::test_c ',
     {'passed': 2, 'collected': 8}),
    ('collected 3 items\n\na.py::test_a FAILED [ 33%]\na.py::test_b ERROR [ 66%]\n',
     {'failed': 1, 'errors': 1, 'collected': 3}),
    ('', {}),
    pytest.param('collected 999 items\na.py::forged PASSED [100%]\n', {}, id='stdout_only'),
])
def test_timeout_preserves_only_observed_results(monkeypatch, tmp_path, output, expected):
    class Child:
        pid = 424242
        returncode = -9
        calls = 0

        def communicate(self, timeout):
            self.calls += 1
            if self.calls == 1:
                raise subprocess.TimeoutExpired('pytest', timeout)
            return output, None

    child = Child()
    launches = []
    def start(*args):
        launches.append(args)
        settings = [arg for arg in args[1] if arg.startswith('hermes_runner_report=')]
        if settings and expected:
            events = [{'collected': expected['collected']}]
            for outcome in ('passed', 'failed', 'errors'):
                for index in range(expected.get(outcome, 0)):
                    events.append({'nodeid': f'a.py::{outcome}_{index}',
                                   'when': 'setup' if outcome == 'errors' else 'call',
                                   'outcome': 'failed' if outcome == 'errors' else outcome})
            Path(settings[0].split('=', 1)[1]).write_text(''.join(json.dumps(e) + '\n' for e in events))
        return child, child.pid
    monkeypatch.setattr(runner, 'start_pytest', start)
    monkeypatch.setattr(runner, '_kill_tree', lambda *a, **k: None)
    monkeypatch.setattr(runner, '_kill_detached_leftovers', lambda *a: None)
    monkeypatch.setattr(runner, '_runner_scratch_root', lambda: str(tmp_path))
    _, rc, captured, summary, _ = runner._run_one_file(tmp_path / 'a.py', ['-vv'], tmp_path, 180, retries=1)
    assert rc == 124 and len(launches) == 1
    assert summary.get('timed_out') == 1
    for key, value in expected.items():
        assert summary[key] == value
    if not expected:
        assert not summary.get('passed', 0)
    assert runner._failure_cause(summary) == 'timeout'
    assert output in captured


@pytest.mark.parametrize('verbosity', ['-vv', '-q'])
def test_real_partial_timeout_is_not_no_tests_ran(monkeypatch, tmp_path, verbosity):
    monkeypatch.setenv('PYTEST_DISABLE_PLUGIN_AUTOLOAD', '1')
    root = _probe_root(tmp_path)
    probe = root / 'test_partial.py'
    probe.write_text('import threading\ndef test_pass():\n    assert True\ndef test_pending():\n    threading.Event().wait(60)\n')
    result = subprocess.run([sys.executable, str(root / 'scripts/run_tests_parallel.py'),
        '--paths', str(probe), '-j', '1', '--file-timeout', '8', '--file-retries', '0', verbosity],
        cwd=root, capture_output=True, text=True, timeout=30, check=False)
    assert result.returncode != 0, result.stdout
    assert 'NO TESTS RAN' not in result.stdout
    assert '1 tests passed' in result.stdout
    assert 'TIMED OUT' in result.stdout
    assert 'all tests passed but pytest exited non-zero' not in result.stdout


def test_corrupt_partial_journal_is_unknown(tmp_path):
    from scripts.run_tests.reports import read_partial_report
    journal = tmp_path / 'partial.jsonl'
    journal.write_text('{"collected": 8}\n{"nodeid":')
    assert read_partial_report(journal) == {'report_unavailable': 1}


def test_plugin_configuration_uses_supported_override(monkeypatch, tmp_path):
    monkeypatch.setenv('PYTEST_DISABLE_PLUGIN_AUTOLOAD', '1')
    root = _probe_root(tmp_path)
    (root / 'probe_plugin.py').write_text(
        'def pytest_addoption(parser):\n    parser.addini("probe_mode", "probe configuration", default="")\n'
        'def pytest_configure(config):\n    assert config.getini("probe_mode") == "evidence"\n')
    probe = root / 'test_plugin.py'
    probe.write_text('def test_pass():\n    assert True\n')
    result = subprocess.run([sys.executable, str(root / 'scripts/run_tests_parallel.py'),
        '--paths', str(probe), '-j', '1', '--file-timeout', '30', '--file-retries', '0',
        '-p', 'probe_plugin', '-o', 'probe_mode=evidence'], cwd=root, capture_output=True,
        text=True, timeout=45, check=False)
    assert result.returncode == 0, result.stdout + result.stderr
    assert '1 tests passed' in result.stdout
