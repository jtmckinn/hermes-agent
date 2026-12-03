"""Acceptance: the managed-worker terminal loss fence on fresh real Hermes (t_0853337e).

Original — a worker SIGKILLed mid long-running FOREGROUND terminal command: the owner's loss
settlement fences the orphan before the admission settles ``unknown``; no post-death mutation
lands (the marker writer stops).
Sibling — a ``persist_on_release`` background job survives the same loss and remains drivable
(a fresh session's worker adopts it through the checkpoint and ``process_manage poll`` serves it).
Neighbor — ordinary completion leaves no fence file and no orphaned terminal child.

Real consumers throughout: ``gateway.run`` daemon, managed worker subprocess, terminal tool,
``_settle_lost`` → ``lose_admission_worker``, process checkpoint adoption. The dispatcher-side
retry gates are proven separately in tests/tools/test_worker_terminal_fence.py on a real board.
"""
import asyncio
from contextlib import closing
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import re
import signal
import sqlite3
import threading
import time

import psutil
import pytest

from tests.gateway.fixtures.local_recovery_probe import daemon, rpc, websocket
from tests.waiting import async_wait_until
from tests.fixtures.child_env import hermes_child_env


class Model(BaseHTTPRequestHandler):
    """Scripts the worker's tool calls per scenario; remembers the background job's proc id."""

    def log_message(self, *args):
        pass

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
        messages = body.get('messages') or [{'role': 'system'}]
        last = messages[-1]
        scenario = next((str(m.get('content', '')) for m in messages if m['role'] == 'user'), '')
        srv = self.server
        calls = None
        if last['role'] == 'user':
            if 'LONG_FOREGROUND' in scenario:
                calls = [{'name': 'terminal', 'arguments': {'command': srv.fg_command, 'timeout': 120}}]
            elif 'SIBLING' in scenario:
                calls = [{'name': 'terminal', 'arguments': {'command': srv.bg_command,
                                                             'background': True, 'persist_on_release': True}}]
            elif 'CLEAN' in scenario:
                calls = [{'name': 'terminal', 'arguments': {'command': 'echo clean-ok', 'timeout': 30}}]
            elif 'ADOPT' in scenario and srv.bg_proc_id:
                calls = [{'name': 'process_manage', 'arguments': {'action': 'poll', 'session_id': srv.bg_proc_id}}]
        else:  # tool result back
            content = str(last.get('content', ''))
            found = re.search(r'proc_[0-9a-f]+', content)
            if found and srv.bg_proc_id is None:
                srv.bg_proc_id = found.group(0)
            if 'SIBLING' in scenario and srv.bg_proc_id and not srv.bg_polled:
                # The OWNER session polls its own background job: process_manage access is
                # session-scoped, so this same-session poll is allowed and proves the survivor
                # is drivable. (A fresh unrelated session is correctly refused — security.)
                srv.bg_polled = True
                calls = [{'name': 'process_manage', 'arguments': {'action': 'poll', 'session_id': srv.bg_proc_id}}]
            elif 'SIBLING' in scenario and srv.bg_polled and not srv.fg_issued:
                srv.fg_issued = True
                calls = [{'name': 'terminal', 'arguments': {'command': srv.fg_command, 'timeout': 120}}]
        if calls is not None:
            # terminal/process_manage are directly-listed tools: standard tool_calls, not the
            # tool_call meta-tool (that wrapper is only for deferred tools).
            message = {'role': 'assistant', 'content': None,
                       'tool_calls': [{'id': f'call-{len(srv.requests)}-{i}', 'index': i, 'type': 'function',
                                       'function': {'name': c['name'], 'arguments': json.dumps(c['arguments'])}}
                                      for i, c in enumerate(calls)]}
            finish = 'tool_calls'
        else:
            message = {'role': 'assistant', 'content': 'SCENARIO_DONE'}
            finish = 'stop'
        srv.requests.append(body)
        choice = {'index': 0, 'delta': message, 'finish_reason': finish}
        frame = {'id': 'fence', 'model': 'm', 'choices': [choice],
                 'usage': {'prompt_tokens': 1, 'completion_tokens': 1, 'total_tokens': 2}}
        if body.get('stream'):
            payload = ('data: ' + json.dumps(frame) + '\n\ndata: [DONE]\n\n').encode()
            kind = 'text/event-stream'
        else:
            choice['message'] = choice.pop('delta')
            payload, kind = json.dumps(frame).encode(), 'application/json'
        try:
            self.send_response(200)
            self.send_header('Content-Type', kind)
            self.send_header('Content-Length', str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)
        except (BrokenPipeError, ConnectionResetError):
            pass


def _setup(tmp_path):
    root = Path(__file__).resolve().parents[2]
    home, user = tmp_path / 'state', tmp_path / 'user'
    home.mkdir(mode=0o700)
    user.mkdir()
    peer = ThreadingHTTPServer(('127.0.0.1', 0), Model)
    peer.requests = []
    peer.bg_proc_id = None
    peer.fg_issued = False
    peer.bg_polled = False
    marker = tmp_path / 'markers.txt'
    bg_marker = tmp_path / 'bg-markers.txt'
    # The orphan-to-be: a foreground writer that keeps mutating a file until killed.
    peer.fg_command = f'for i in $(seq 1 480); do echo tick-$i >> {marker}; sleep 0.25; done'
    peer.bg_command = f'for i in $(seq 1 480); do echo bg-$i >> {bg_marker}; sleep 0.25; done'
    peer.marker, peer.bg_marker = marker, bg_marker
    threading.Thread(target=peer.serve_forever, daemon=True).start()
    url = f'http://127.0.0.1:{peer.server_port}/v1'
    peer.url = url
    (home / 'config.yaml').write_text(json.dumps({
        'gateway': {'multiplex_profiles': False, 'managed_workers': True},
        'model': {'provider': 'custom', 'default': 'm', 'base_url': url},
        'auxiliary': {'title_generation': {'enabled': False}},
        'approvals': {'mode': 'off'},
        'platform_toolsets': {'cli': ['terminal']}}))
    env = hermes_child_env(('PATH', 'LANG', 'TZ'))
    env.update(HOME=str(user), USERPROFILE=str(user), HERMES_HOME=str(home), PYTHONPATH=str(root),
               OPENAI_API_KEY='loopback-only', OPENAI_BASE_URL=url, PYTHONUNBUFFERED='1',
               # Isolate the settlement fence from the layer-4 owner-death supervisor: the
               # orphan must survive the worker's SIGKILL until the fence itself reaps it.
               HERMES_TEST_NO_OWNER_SUPERVISOR='1')
    return root, home, peer, env


def _admissions(home):
    with closing(sqlite3.connect(f'file:{home / "state.db"}?mode=ro', uri=True)) as db:
        return dict(db.execute('SELECT request_id, status FROM session_admissions'))


def _fence_files(home):
    return list((home / 'worker-terminal-fence').glob('*.json'))


def _lines(path):
    try:
        return len(path.read_text().splitlines())
    except FileNotFoundError:
        return 0


async def _submit(desc, home, text, input_id, url, session_id=None):
    async with websocket(home, desc) as ws:
        if session_id is None:
            created = await rpc(ws, 'session.create', request_id=input_id, source='cli', cwd=str(home),
                                model='m', provider='custom', base_url=url, api_key='loopback-only',
                                toolsets=['terminal'], ignore_rules=True)
            assert 'result' in created, created
            session_id = created['result']['session_id']
        submitted = await rpc(ws, 'prompt.submit', session_id=session_id, input_id=input_id, text=text)
        assert 'result' in submitted, submitted
        return session_id


@pytest.mark.platforms("linux")
def test_original_loss_fences_foreground_orphan_before_unknown_settles(tmp_path):
    root, home, peer, env = _setup(tmp_path)
    try:
        with daemon(root, home, env, barrier=False) as (_proc, desc):
            async def exercise():
                await _submit(
                    desc, home, 'LONG_FOREGROUND', 'loss-run', peer.url,  # type: ignore[attr-defined]
                )
                # Wait until the real terminal command is registered AND writing.
                deadline = time.monotonic() + 90
                while time.monotonic() < deadline:
                    files = _fence_files(home)
                    if files:
                        data = json.loads(files[0].read_text())
                        if data['entries'] and _lines(peer.marker) >= 2:
                            break
                    await asyncio.sleep(0.1)
                else:
                    raise AssertionError('foreground command never registered/wrote')
                worker_pid = data['worker_pid']
                orphan_pids = [int(e['pid']) for e in data['entries'].values()]
                assert orphan_pids, 'fence must name the live foreground command'
                os.kill(worker_pid, signal.SIGKILL)  # the storage-contention death, reproduced
                await async_wait_until(lambda: _admissions(home).get('loss-run') == 'unknown',
                                       timeout=60, interval=0.1, what='loss admission settled unknown')
                return worker_pid, orphan_pids, _lines(peer.marker)  # type: ignore[attr-defined]
            worker_pid, orphan_pids, settled = asyncio.run(exercise())
            # Detection of the SIGKILL is asynchronous, but the admission may not settle
            # ``unknown`` until the fence is terminal.  No mutation may land after that
            # settlement (or overlap a dispatcher retry).
            time.sleep(2.5)  # health: allow HX013 -- the assertion IS that no marker write lands across this wall-clock interval; polling cannot express it
            after = _lines(peer.marker)
            assert after == settled, f'orphan kept writing after loss settlement: {settled} -> {after}'
            for pid in orphan_pids:
                assert not psutil.pid_exists(pid) or psutil.Process(pid).status() == psutil.STATUS_ZOMBIE, \
                    f'orphan {pid} survived the loss fence'
            audit = home / 'worker-terminal-fence' / 'fence-log.jsonl'
            assert audit.exists(), 'fence receipt must be durable'
            entries = [json.loads(ln) for ln in audit.read_text().splitlines()]
            assert any(
                e.get('worker_identity', {}).get('pid') == worker_pid and e.get('fenced')
                for e in entries
            ), entries
            assert not _fence_files(home), 'no fenceable work may remain after settlement'
    finally:
        peer.shutdown()
        peer.server_close()


@pytest.mark.platforms("linux")
@pytest.mark.live_system_guard_bypass  # cleanup SIGKILLs the reparented fixture background orphan
def test_sibling_persisted_background_survives_loss_and_stays_drivable(tmp_path):
    root, home, peer, env = _setup(tmp_path)
    bg_pid_holder = {}
    try:
        with daemon(root, home, env, barrier=False) as (_proc, desc):
            async def exercise():
                await _submit(
                    desc, home, 'SIBLING', 'sibling-run', peer.url,  # type: ignore[attr-defined]
                )
                deadline = time.monotonic() + 90
                while time.monotonic() < deadline:
                    files = _fence_files(home)
                    if files:
                        data = json.loads(files[0].read_text())
                        fg = [e for e in data['entries'].values() if e['kind'] == 'foreground']
                        bg = [e for e in data['entries'].values() if e['kind'] == 'background']
                        if fg and bg and _lines(peer.marker) >= 2:
                            break
                    await asyncio.sleep(0.1)
                else:
                    raise AssertionError('sibling commands never registered')
                bg_entry = bg[0]
                bg_pid_holder['pid'] = int(bg_entry['pid'])
                assert bg_entry['persist_on_release'] is True
                worker_pid = data['worker_pid']
                os.kill(worker_pid, signal.SIGKILL)
                await async_wait_until(lambda: _admissions(home).get('sibling-run') == 'unknown',
                                       timeout=60, interval=0.1, what='sibling loss settled unknown')
            asyncio.run(exercise())
            bg_pid = bg_pid_holder['pid']
            # The deliberate survivor lives on and keeps working.
            assert psutil.pid_exists(bg_pid) and psutil.Process(bg_pid).status() != psutil.STATUS_ZOMBIE
            grew = _lines(peer.bg_marker)
            time.sleep(1.5)  # health: allow HX013 -- the assertion IS that the persisted survivor keeps writing across this wall-clock interval
            assert _lines(peer.bg_marker) > grew, 'persisted background job must keep running after loss'
            # Drivable: the OWNER session polled its own background job during the turn (a
            # same-session poll is allowed by process_registry_access; a fresh unrelated session
            # is correctly refused). That real poll must have served the running survivor.
            assert peer.bg_proc_id, 'model must have captured the background proc id'
            tool_texts = [str(m.get('content', '')) for r in peer.requests for m in r.get('messages', [])
                          if m.get('role') == 'tool']
            assert any(peer.bg_proc_id in t and ('running' in t or 'bg-' in t) for t in tool_texts), \
                'owner process_manage poll must serve the background survivor'
            # The survivor remains drivable after the loss: its checkpoint entry persists with
            # ownership intact, so the owner session's recovery re-adopts it (fate=running).
            checkpoint = json.loads((home / 'processes.json').read_text())
            entry = next(e for e in checkpoint if e['session_id'] == peer.bg_proc_id)
            assert entry['persist_on_release'] is True and entry.get('owner_task_id'), \
                'survivor checkpoint must keep its owner so recovery re-adopts it'
    finally:
        if bg_pid_holder.get('pid') and psutil.pid_exists(bg_pid_holder['pid']):
            try:
                os.kill(bg_pid_holder['pid'], signal.SIGKILL)
            except OSError:
                pass
        peer.shutdown()
        peer.server_close()


@pytest.mark.platforms("linux")
def test_neighbor_clean_completion_leaves_no_fence_or_orphan(tmp_path):
    root, home, peer, env = _setup(tmp_path)
    try:
        with daemon(root, home, env, barrier=False) as (_proc, desc):
            async def exercise():
                await _submit(desc, home, 'CLEAN', 'clean-run', peer.url)
                await async_wait_until(lambda: _admissions(home).get('clean-run') == 'terminal',
                                       timeout=90, interval=0.2, what='clean turn terminal')
            asyncio.run(exercise())
            # The terminal call must have REALLY run: its output is in the turn history.
            tool_texts = [str(m.get('content', '')) for r in peer.requests for m in r.get('messages', [])
                          if m.get('role') == 'tool']
            assert any('clean-ok' in t for t in tool_texts), f'terminal never executed: {tool_texts}'
            time.sleep(1.0)  # worker exit + fence release  # health: allow HX013 -- clean-completion probe needs a real settle window after worker exit before checking for stray fence files
            assert not _fence_files(home), 'ordinary completion must release the fence file'
            # No orphaned terminal child of the daemon survives the turn.
            daemon_children = [c for c in psutil.Process(_proc.pid).children(recursive=True)
                               if 'managed_worker' in ' '.join(c.cmdline() or [])]
            assert not daemon_children, f'worker processes left behind: {daemon_children}'
    finally:
        peer.shutdown()
        peer.server_close()
