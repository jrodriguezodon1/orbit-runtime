"""ORB-520: a Hub chat/stream turn sent with ``detach_on_disconnect`` outlives its client, its frames
replay from ``/v1/runs/{id}/events``, and ``POST /api/mcp/reload`` reconciles MCP servers between turns."""
import asyncio
import json
from types import SimpleNamespace

import pytest
from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer

from gateway.platforms import api_server_detach as detach
from tests.fixtures.storage_seed import seed_session
from tests.gateway.test_api_canonical_projection import _turn_runner
from tests.gateway.test_orbit_hub_contract import _holder
from tests.waiting import async_wait_until

KEY = 'request-scope-key-long-enough'
AUTH = {'Authorization': 'Bearer ' + KEY}


def _frames(text):
    blocks = [dict(line.split(': ', 1) for line in block.splitlines() if ': ' in line) for block in text.split('\n\n')]
    return [json.loads(b['data']) for b in blocks if 'data' in b]


async def _detached_turn_after_disconnect(api, owner, body):
    """Open the Hub's stream, read ``run.started``, drop the connection, then let the turn finish."""
    from gateway.run_turn_runner import TurnRunner
    gate, finished = asyncio.Event(), asyncio.Event()

    async def handle(event):
        from gateway.session_results import execution_result
        turn = _turn_runner(owner, SimpleNamespace(session_id=event.source.chat_id))
        agent = SimpleNamespace(reasoning_callback=None, tool_progress_callback=None, status_callback=None,
                                interim_assistant_callback=None)
        TurnRunner._wire_turn_agent_callbacks(_holder(turn, event), agent, {}, None, None, None, False)
        await gate.wait()
        execution_result.get()['result'] = {'final_response': 'ANSWER', 'messages': []}
        finished.set()
        return 'ANSWER'
    owner.runner._handle_message = handle
    owner.adopt_agent = lambda *args: None
    api._api_key = KEY
    seed_session(owner.persistence, 'hub-chat', 'api_server')
    app = web.Application()
    app.router.add_post('/api/sessions/{session_id}/chat/stream', api._handle_session_chat_stream)
    app.router.add_get('/v1/runs/{run_id}', api._handle_get_run)
    app.router.add_get('/v1/runs/{run_id}/events', api._handle_run_events)
    async with TestClient(TestServer(app)) as client:
        response = await client.post('/api/sessions/hub-chat/chat/stream', json=body,
                                     headers={**AUTH, 'Accept': 'text/event-stream'})
        run_id, seen = None, []
        while run_id is None:
            line = (await response.content.readline()).decode()
            if line.startswith('data: ') and '"run_id"' in line:
                seen.append(json.loads(line[6:]))
                run_id = seen[0]['run_id']
        assert seen[0]['seq'] == 1 and seen[0].get('user_message'), seen  # run.started: the first frame, seq 1
        response.close()  # the Hub restarts: its stream drops mid-turn
        await asyncio.sleep(0.2)  # health: allow HX013 -- the server must see the Hub's socket close before the turn writes again
        gate.set()
        await asyncio.wait_for(finished.wait(), 5)
        for _ in range(100):
            if (api._run_statuses.get(run_id) or {}).get('status') not in (None, 'queued', 'running'):
                break
            await asyncio.sleep(0.05)
        status = await (await client.get(f'/v1/runs/{run_id}', headers=AUTH)).json()
        events = None
        if run_id in api._run_streams:
            events = _frames(await (await client.get(f'/v1/runs/{run_id}/events?last_seq=1', headers=AUTH)).text())
            everything = _frames(await (await client.get(f'/v1/runs/{run_id}/events', headers=AUTH)).text())
            # The log replays the same frames with the same seq the chat stream stamped: run.started first.
            assert everything[0]['event'] == 'run.started' and everything[0]['seq'] == 1
            assert [e['seq'] for e in everything] == list(range(1, len(everything) + 1))
    return run_id, status, events


@pytest.mark.asyncio
async def test_detached_turn_finishes_after_its_client_disconnects(api, owner):
    run_id, status, events = await _detached_turn_after_disconnect(
        api, owner, {'message': 'hi', 'detach_on_disconnect': True})
    assert status['status'] == 'completed', status
    assert status.get('output') == 'ANSWER', status
    names = [e['event'] for e in events]
    # The cursor is the chat stream's seq: after seq 1 (run.started) the log replays from message.started.
    assert names[0] == 'message.started' and events[0]['seq'] == 2, events
    assert 'assistant.completed' in names and 'run.completed' in names and names[-1] == 'done', names
    completed = next(e for e in events if e['event'] == 'assistant.completed')
    assert completed['content'] == 'ANSWER' and completed['run_id'] == run_id
    assert run_id not in api.__dict__.get('_detached_run_queues', {})


@pytest.mark.asyncio
async def test_without_the_field_no_event_log_is_kept(api, owner):
    """A stream that did not opt in keeps today's transport: no run event log is created for it."""
    from gateway.platforms.api_server import _SessionEventQueue
    events = _SessionEventQueue('s', 'run_x')
    assert detach.detachable(api, {'message': 'hi'}, events, 'run_x') is events
    assert 'run_x' not in api._run_streams and not isinstance(events.queue, detach._MirrorQueue)
    assert detach.detachable(api, {'detach_on_disconnect': 'yes'}, events, 'run_x') is events


class _Agent:
    def __init__(self):
        self.interrupted = []

    def interrupt(self, message):
        self.interrupted.append(message)


@pytest.mark.asyncio
@pytest.mark.parametrize('opted_in', [True, False])
async def test_disconnect_interrupts_only_a_turn_that_did_not_opt_in(api, opted_in):
    from gateway.platforms.api_server import _SessionEventQueue
    agent, release = _Agent(), asyncio.Event()
    api._active_run_agents['run_d'] = agent
    task = asyncio.create_task(release.wait())
    detach.detachable(api, {'detach_on_disconnect': opted_in}, _SessionEventQueue('s', 'run_d'), 'run_d')
    drained = asyncio.create_task(api._drain_session_stream_task_on_disconnect(
        'run_d', task, interrupt_message='SSE client disconnected', shield_wait=False))
    if opted_in:
        await asyncio.wait_for(drained, 2)  # returns at once, the turn still running
        assert agent.interrupted == [] and not task.done()
    else:
        await async_wait_until(lambda: agent.interrupted, timeout=2)
        assert agent.interrupted == ['SSE client disconnected'] and not drained.done()
    release.set()
    await asyncio.wait_for(drained, 2)
    api._active_run_agents.pop('run_d', None)


async def _reload(api):
    api._api_key = KEY
    app = web.Application()
    for method, path, handler in detach._http_routes(api):
        app.router.add_route(method, path, handler)
    async with TestClient(TestServer(app)) as client:
        unauth = await client.post('/api/mcp/reload')
        response = await client.post('/api/mcp/reload', headers=AUTH)
        return unauth.status, response.status, await response.json()


@pytest.mark.asyncio
async def test_mcp_reload_applies_now_when_idle(api, monkeypatch):
    calls = []
    monkeypatch.setattr(detach, '_reconcile_mcp', lambda runner: calls.append(runner) or {
        'default': {'added': ['linear'], 'removed': [], 'unavailable': []}})
    api.gateway_runner = SimpleNamespace(_running_agent_count=lambda: 0)
    unauth, status, body = await _reload(api)
    assert unauth == 401 and status == 200, body
    assert body == {'status': 'reloaded', 'profiles': {'default': {'added': ['linear'], 'removed': [],
                                                                   'unavailable': []}}}
    assert len(calls) == 1


@pytest.mark.asyncio
async def test_mcp_reload_waits_for_running_turns(api, monkeypatch):
    calls, running = [], [1]
    monkeypatch.setattr(detach, '_reconcile_mcp', lambda runner: calls.append(runner) or {})
    api.gateway_runner = SimpleNamespace(_running_agent_count=lambda: running[0])
    _, status, body = await _reload(api)
    assert status == 202 and body == {'status': 'scheduled', 'running_turns': 1}
    await asyncio.sleep(0.1)  # health: allow HX013 -- asserting the reload does NOT run while a turn is running
    assert calls == []  # never while a turn runs
    running[0] = 0
    await asyncio.wait_for(api.__dict__['_mcp_reload_pending'], 5)
    assert len(calls) == 1


@pytest.mark.asyncio
async def test_capabilities_advertise_detach_and_mcp_reload(api):
    app = web.Application()
    app.router.add_get('/v1/capabilities', api._handle_capabilities)
    async with TestClient(TestServer(app)) as client:
        data = await (await client.get('/v1/capabilities')).json()
    assert data['features']['chat_stream_detach'] is True and data['features']['mcp_reload'] is True
    assert data['endpoints']['mcp_reload'] == {'method': 'POST', 'path': '/api/mcp/reload'}
