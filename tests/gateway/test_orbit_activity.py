"""ORB-520: ``GET /api/status/activity`` says an agent is busy from the moment a message is admitted
until its turn settles, so box sync never restarts it mid-reply."""
import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer

from gateway.config import Platform, PlatformConfig
from gateway.platforms import api_server_activity as activity
from gateway.platforms.base import BasePlatformAdapter
from gateway.platforms.event import MessageEvent, MessageType
from gateway.session import SessionSource
from tests.waiting import async_wait_until

KEY = 'request-scope-key-long-enough'


class _StubAdapter(BasePlatformAdapter):
    async def connect(self, *, is_reconnect: bool = False):
        pass

    async def disconnect(self):
        pass

    async def send(self, chat_id, text, **kwargs):
        return None

    async def get_chat_info(self, chat_id):
        return {}


def _runner(counts=(0, 0, 0, 0, 0), **adapters):
    return SimpleNamespace(adapters=adapters, _drain_work_counts=lambda: counts)


async def _get(api):
    api._api_key = KEY
    app = web.Application()
    for method, path, handler in activity._http_routes(api):
        app.router.add_route(method, path, handler)
    async with TestClient(TestServer(app)) as client:
        unauth = await client.get('/api/status/activity')
        response = await client.get('/api/status/activity', headers={'Authorization': 'Bearer ' + KEY})
        return unauth.status, await response.json()


@pytest.mark.asyncio
async def test_idle_agent_is_not_busy(api):
    api.gateway_runner = _runner()
    unauth, body = await _get(api)
    assert unauth == 401
    assert body == {'busy': False, 'active_agents': 0, 'api_server_runs': 0, 'cron_jobs': 0,
                    'admissions_pending': 0, 'deferred_workers': 0, 'background_delegations': 0}


@pytest.mark.asyncio
@pytest.mark.parametrize('counts, key', [((1, 0, 0, 0, 0), 'active_agents'), ((0, 1, 0, 0, 0), 'cron_jobs'),
                                         ((0, 0, 1, 0, 0), 'api_server_runs'),
                                         ((0, 0, 0, 0, 1), 'background_delegations')])
async def test_drain_work_makes_it_busy(api, counts, key):
    api.gateway_runner = _runner(counts)
    _, body = await _get(api)
    assert body['busy'] is True and body[key] == 1


@pytest.mark.asyncio
async def test_busy_from_admission_until_the_turn_settles(api):
    """The 19:42 case: a message admitted, no model call yet (the drain's agent count still 0)."""
    chat = _StubAdapter(PlatformConfig(enabled=True, token='t'), Platform.TELEGRAM)
    chat._send_with_retry = AsyncMock(return_value=None)
    started, gate = asyncio.Event(), asyncio.Event()

    async def handler(event):
        started.set()
        await gate.wait()  # before the first model call, or a long tool step
        return 'done'
    chat._message_handler = handler
    api.gateway_runner = _runner(telegram=chat)
    await chat.handle_message(MessageEvent(text='hi', message_type=MessageType.TEXT, source=SessionSource(
        platform=Platform.TELEGRAM, chat_id='42', chat_type='dm')))
    await asyncio.wait_for(started.wait(), 2)
    _, body = await _get(api)
    assert body['busy'] is True and body['admissions_pending'] >= 1, body
    gate.set()
    await async_wait_until(lambda: not activity.activity(api)['busy'], timeout=5, what='turn settled')


@pytest.mark.asyncio
async def test_capabilities_advertise_activity_status(api):
    app = web.Application()
    app.router.add_get('/v1/capabilities', api._handle_capabilities)
    async with TestClient(TestServer(app)) as client:
        data = await (await client.get('/v1/capabilities')).json()
    assert data['features']['activity_status'] is True
    assert data['endpoints']['activity_status'] == {'method': 'GET', 'path': '/api/status/activity'}
