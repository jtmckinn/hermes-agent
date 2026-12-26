"""A ``session.mutate`` compression tags its summary request with the conversation's own key.

The summary runs in a worker thread with no turn around it. A route that declares
``session_affinity_header`` (e.g. a priority gate that classes a compaction by the conversation it
belongs to) must see on that request the same key the conversation's turns carry: when the
session's agent is resident, and when a restarted gateway compresses a rotated segment cold.
"""
import asyncio
from contextlib import closing
from http.server import ThreadingHTTPServer
import io
import json
from pathlib import Path
import sqlite3
import threading

from tests.gateway.fixtures.local_recovery_probe import child_env, daemon, rpc, websocket
from tests.gateway.test_session_mutation_compress import SummaryModel
from tests.waiting import async_wait_until

HEADER = 'X-Hermes-Conversation'
SUMMARY_PROMPT = 'You are a summarization agent creating a context checkpoint.'
TURNS = ('HISTORY_', 'MIDDLE_', 'AFTER_COLD')


class Peer(ThreadingHTTPServer):
    def __init__(self):
        super().__init__(('127.0.0.1', 0), AffinityModel)
        self.requests: list = []
        self.keys: list = []  # (kind, affinity header value) per chat request, in arrival order


class AffinityModel(SummaryModel):
    def do_POST(self):
        raw = self.rfile.read(int(self.headers['Content-Length']))
        messages = json.loads(raw).get('messages') or []
        server = self.server
        if messages and isinstance(server, Peer):
            users = [str(m.get('content', '')) for m in messages if m.get('role') == 'user']
            if any(SUMMARY_PROMPT in str(m.get('content', '')) for m in messages):
                kind = 'summary'
            elif users and any(marker in users[-1] for marker in TURNS):
                kind = 'turn'
            else:
                kind = 'other'
            server.keys.append((kind, self.headers.get(HEADER)))
        self.rfile = io.BytesIO(raw)
        super().do_POST()


def test_compress_summary_carries_the_conversation_affinity_key(tmp_path):
    root = Path(__file__).resolve().parents[2]
    home, user = tmp_path / 'state', tmp_path / 'user'
    home.mkdir(mode=0o700)
    user.mkdir()
    peer = Peer()
    thread = threading.Thread(target=peer.serve_forever, daemon=True)
    thread.start()
    url = f'http://127.0.0.1:{peer.server_port}/v1'
    cfg = {'gateway': {'multiplex_profiles': False, 'managed_workers': False},
        'model': {'provider': 'custom', 'default': 'original', 'base_url': url},
        'providers': {'affinity-fixture': {'base_url': url, 'session_affinity_header': HEADER}},
        'auxiliary': {'title_generation': {'enabled': False},
                      'compression': {'provider': 'custom', 'model': 'summary', 'base_url': url}},
        'platform_toolsets': {'cli': []},
        'compression': {'protect_first_n': 1, 'protect_last_n': 2, 'min_tail_user_messages': 1, 'in_place': False}}
    (home / 'config.yaml').write_text(json.dumps(cfg))
    (home / 'models_dev_cache.json').write_text(json.dumps({'custom': {'id': 'custom', 'models': {
        name: {'id': name, 'name': name, 'limit': {'context': 1000000, 'output': 4000}}
        for name in ('original', 'summary')}}}))
    env = child_env()
    env.update(HOME=str(user), USERPROFILE=str(user), HERMES_HOME=str(home), PYTHONPATH=str(root),
        OPENAI_API_KEY='loopback-only', OPENAI_BASE_URL=url, PYTHONUNBUFFERED='1')

    async def call(ws, method, **params):
        response = await rpc(ws, method, **params)
        assert 'result' in response, response
        return response['result']

    async def turn(ws, sid, text):
        await call(ws, 'prompt.submit', session_id=sid, input_id=text, text=text)
        def terminal():
            with closing(sqlite3.connect(f'file:{home / "state.db"}?mode=ro', uri=True)) as db:
                row = db.execute('SELECT status FROM session_admissions WHERE request_id=?', (text,)).fetchone()
            return row and row[0] == 'terminal'
        await async_wait_until(terminal, timeout=30, what=f'{text} terminal')

    async def compress(ws, sid):  # -> (key of the turn this compression follows, summary keys)
        state = await call(ws, 'session.resume', session_id=sid)
        start = len(peer.keys)
        result = await call(ws, 'session.mutate', session_id=sid, request_id=f'compress-{start}',
            operation='compress', payload={}, expected_revision=state['revision'],
            expected_generation=state['execution_generation'])
        assert result['target_session_id'] != result['previous_target_session_id'], result  # rotated
        preceding = [key for kind, key in peer.keys[:start] if kind == 'turn'][-1]
        return preceding, [key for kind, key in peer.keys[start:] if kind == 'summary']

    async def resident(desc):  # this gateway built (and caches) the session's agent for its turns
        async with websocket(home, desc) as ws:
            sid = (await call(ws, 'session.create', source='cli', request_id='owner', toolsets=[],
                              model='original', provider='custom', base_url=url))['session_id']
            for i in range(4):
                await turn(ws, sid, f'HISTORY_{i}')
            compressed = await compress(ws, sid)
            for i in range(2):
                await turn(ws, sid, f'MIDDLE_{i}')
            return sid, compressed

    async def cold(desc, sid):  # a restarted gateway: no agent exists for the rotated segment it compresses
        async with websocket(home, desc) as ws:
            compressed = await compress(ws, sid)
            await turn(ws, sid, 'AFTER_COLD')
            return compressed

    try:
        with daemon(root, home, env, barrier=False) as (_, desc):
            sid, (resident_turn, resident_summaries) = asyncio.run(resident(desc))
        with daemon(root, home, env, barrier=False) as (_, desc):
            cold_turn, cold_summaries = asyncio.run(cold(desc, sid))
    finally:
        peer.shutdown()
        peer.server_close()
        thread.join(timeout=5)
    print(json.dumps({'keys': peer.keys}))
    turns = [key for kind, key in peer.keys if kind == 'turn']
    # Instrument first: the route declares the header, so all seven turns (across two rotations and a
    # gateway restart) carry a declared conversation key; otherwise the fixture failed, not the compression.
    assert len(turns) == 7 and all(str(key).startswith('gwk_') for key in turns), peer.keys
    # Each summary carries the key of the turn it follows. Compared per compression, not against every
    # turn: a segment's first turn can carry another key, hashed from the row's source before the route
    # stamps it (a separate, pre-existing scope-stability gap this test does not certify).
    assert resident_summaries and set(resident_summaries) == {resident_turn}, peer.keys
    assert cold_summaries and set(cold_summaries) == {cold_turn}, peer.keys
