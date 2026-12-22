"""Per-process pytest progress: exact hook reports survive a file timeout.

The runner owns the path through pytest's supported -o configuration. Nothing
is inferred from progress dots, printed test output, or missing terminal summaries.

PYTEST_DONT_REWRITE: the fork server imports this module before each child's ``-p`` load,
and it has no asserts to rewrite; without the marker ``-W error`` runs die on the
already-imported PytestAssertRewriteWarning.
"""
import json
from pathlib import Path

_report_path = None


def pytest_addoption(parser):
    parser.addini('hermes_runner_report', 'Runner-owned partial-result journal', default='')


def pytest_configure(config):
    global _report_path
    value = config.getini('hermes_runner_report')
    _report_path = Path(value) if value else None
    if _report_path is not None:
        _report_path.write_text('', encoding='utf-8')


def _record(event):
    if _report_path is not None:
        with _report_path.open('a', encoding='utf-8') as stream:
            stream.write(json.dumps(event) + '\n')


def pytest_collection_finish(session):
    _record({'collected': len(session.items)})


def pytest_runtest_logreport(report):
    _record({'nodeid': report.nodeid, 'when': report.when,
             'outcome': report.outcome, 'wasxfail': bool(getattr(report, 'wasxfail', False))})


def read_partial_report(path):
    """Count observed hook outcomes; missing/corrupt journals remain unknown."""
    try:
        events = [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines()]
        result = {}
        reports = {}
        for event in events:
            if 'collected' in event:
                count = event['collected']
                if not isinstance(count, int) or count < 0:
                    raise ValueError('invalid collection count')
                result['collected'] = count
                continue
            node, phase, outcome = event['nodeid'], event['when'], event['outcome']
            if not isinstance(node, str) or phase not in ('setup', 'call', 'teardown') or outcome not in ('passed', 'failed', 'skipped'):
                raise ValueError('invalid hook report')
            reports[node, phase] = event
        for event in reports.values():
            outcome, phase = event['outcome'], event['when']
            if outcome == 'failed' and phase != 'call':
                key = 'errors'
            elif outcome == 'skipped':
                key = 'xfailed' if event.get('wasxfail') else 'skipped'
            elif phase == 'call':
                key = 'xpassed' if event.get('wasxfail') and outcome == 'passed' else outcome
            else:
                continue
            result[key] = result.get(key, 0) + 1
        return result
    except (OSError, ValueError, TypeError, KeyError):
        return {'report_unavailable': 1}
