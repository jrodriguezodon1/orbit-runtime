"""``GET /api/sessions/{id}/context`` and ``POST /api/sessions/{id}/compress`` (ORB-507): the context meter and
manual compaction for HTTP clients, on the session's live compaction tip."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import patch

import pytest
from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer

from gateway.config import PlatformConfig
from gateway.platforms.api_server import APIServerAdapter
from hermes_constants import get_hermes_home
from persistence_assembly import open_persistence, profile_scope
from tests.fixtures.storage_seed import seed_messages, seed_session

KEY = "test-local-key"
AUTH = {"Authorization": f"Bearer {KEY}"}
_CONFIG = {"model": {"default": "anthropic/claude-sonnet-4", "provider": "openrouter"}}


@pytest.fixture
def session_db(tmp_path, api_store):
    db = open_persistence(profile_scope(home=tmp_path))
    api_store(db)
    yield db
    if callable(close := getattr(db, "close", None)):
        close()


@pytest.fixture
def adapter(session_db):
    adapter = APIServerAdapter(PlatformConfig(enabled=True, extra={"key": KEY}))
    adapter._home_stores[str(get_hermes_home())] = session_db
    yield adapter
    adapter._close_cached_session_dbs()


def _app(adapter):
    app = web.Application()
    for method, path, handler in adapter._http_route_table():
        if path.endswith(("/context", "/compress")):
            app.router.add_route(method, path, handler)
    return app


def _chat(db, session_id, n=4):
    seed_messages(db, session_id, *({"role": "user" if i % 2 == 0 else "assistant",
                                     "content": f"turn {i} " + "x" * 400} for i in range(n)))


def _compacted_chain(db):
    """``p1`` ended by a rotating compaction; the chat continues in ``c1``."""
    seed_session(db, "p1", "api_server", model="anthropic/claude-sonnet-4")
    _chat(db, "p1")
    db.sessions.end("p1", "compression")
    seed_session(db, "c1", "api_server", parent_session_id="p1", model="anthropic/claude-sonnet-4",
                 system_prompt="You are Hermes. " * 50)
    _chat(db, "c1", n=2)


async def _get(adapter, path, **kw):
    async with TestClient(TestServer(_app(adapter))) as client:
        resp = await client.get(path, **kw)
        return resp.status, await resp.json()


async def _post(adapter, path, **kw):
    async with TestClient(TestServer(_app(adapter))) as client:
        resp = await client.post(path, **kw)
        return resp.status, await resp.json()


def test_routes_are_registered_and_advertised(adapter):
    from gateway.platforms.api_server import _CAPABILITY_ENDPOINTS
    paths = {(m, p) for m, p, _h in adapter._http_route_table()}
    assert ("GET", "/api/sessions/{session_id}/context") in paths
    assert ("POST", "/api/sessions/{session_id}/compress") in paths
    advertised = dict(_CAPABILITY_ENDPOINTS)
    assert advertised["session_context"] == ("GET", "/api/sessions/{session_id}/context")
    assert advertised["session_compress"] == ("POST", "/api/sessions/{session_id}/compress")


@pytest.mark.asyncio
async def test_requires_the_api_key(adapter, session_db):
    seed_session(session_db, "s1", "api_server")
    assert (await _get(adapter, "/api/sessions/s1/context"))[0] == 401
    assert (await _post(adapter, "/api/sessions/s1/compress"))[0] == 401


@pytest.mark.asyncio
async def test_unknown_session_is_404(adapter):
    assert (await _get(adapter, "/api/sessions/nope/context", headers=AUTH))[0] == 404
    assert (await _post(adapter, "/api/sessions/nope/compress", headers=AUTH))[0] == 404


@pytest.mark.asyncio
async def test_agentless_read_resolves_the_tip_and_is_estimated(adapter, session_db):
    _compacted_chain(session_db)
    with patch("gateway.run._load_gateway_config", return_value=_CONFIG), \
            patch("gateway.session_tui_reads._idle_lookup", return_value=200_000):
        status, body = await _get(adapter, "/api/sessions/p1/context", headers=AUTH)

    assert status == 200
    assert set(body) == {"session_id", "tip_session_id", "used", "max", "percent", "estimated", "compact_at",
                         "compressions", "categories"}
    assert (body["session_id"], body["tip_session_id"]) == ("p1", "c1")
    assert body["estimated"] is True
    assert body["max"] == 200_000
    assert 0 < body["compact_at"] < 200_000  # the compressor's trigger for this model and window
    conversation = {c["name"]: c["tokens"] for c in body["categories"]}["conversation"]
    assert conversation > 0 and body["used"] >= conversation
    assert body["percent"] == round(body["used"] / 200_000 * 100)


@pytest.mark.asyncio
async def test_live_agent_reading_wins_and_reports_the_compressor_trigger(adapter, session_db):
    _compacted_chain(session_db)
    compressor = SimpleNamespace(threshold_tokens=150_000, compression_count=2, context_length=200_000)
    adapter._active_run_agents["run-1"] = SimpleNamespace(session_id="c1", context_compressor=compressor)
    live = {"categories": [{"id": "system_prompt", "tokens": 9_000}, {"id": "conversation", "tokens": 40_000}],
            "context_used": 52_000, "context_max": 200_000, "context_estimated": False}
    with patch("agent.context_breakdown.compute_session_context_breakdown", return_value=live) as computed:
        status, body = await _get(adapter, "/api/sessions/p1/context", headers=AUTH)

    assert status == 200
    assert computed.call_args.args[0] is adapter._active_run_agents["run-1"]
    assert body == {"session_id": "p1", "tip_session_id": "c1", "used": 52_000, "max": 200_000, "percent": 26,
                    "estimated": False, "compact_at": 150_000, "compressions": 2,
                    "categories": [{"name": "system_prompt", "tokens": 9_000}, {"name": "conversation", "tokens": 40_000}]}


@pytest.mark.asyncio
async def test_compress_is_409_while_a_run_is_active_on_the_session(adapter, session_db):
    _compacted_chain(session_db)
    adapter._active_run_agents["run-1"] = SimpleNamespace(session_id="c1", context_compressor=None)
    with patch("agent.context_breakdown.compute_session_context_breakdown", return_value={}):
        status, body = await _post(adapter, "/api/sessions/p1/compress", headers=AUTH)
    assert status == 409
    assert body["error"]["code"] == "session_busy"


@pytest.mark.asyncio
async def test_compress_runs_the_shared_manual_core_on_the_tip(adapter, session_db):
    from agent.conversation_compression_manual import CompressResult, CompressRequest
    _compacted_chain(session_db)
    built = {}

    def create_agent(**kw):
        built.update(kw)
        return SimpleNamespace(close=lambda: None, session_id=kw["session_id"])

    def compress_now(agent, history, request, **kw):
        built["history"] = history
        return CompressResult("compressed", history, history[:1], 900, 300, CompressRequest(),
                              summary={"noop": False, "aborted": False, "refused_would_grow": False})

    with patch("gateway.run._load_gateway_config", return_value=_CONFIG), \
            patch("gateway.session_tui_reads._idle_lookup", return_value=200_000), \
            patch.object(adapter, "_create_agent", side_effect=create_agent), \
            patch("agent.conversation_compression_manual.compress_now", side_effect=compress_now), \
            patch("agent.conversation_compression.finalize_context_engine_compression_notification") as finalize:
        status, body = await _post(adapter, "/api/sessions/p1/compress", headers=AUTH)

    assert status == 200, body
    assert built["session_id"] == "c1"  # the tip, not the ended parent
    assert len(built["history"]) == 2
    assert finalize.call_args.kwargs == {"committed": True}
    assert set(body) == {"ok", "status", "before", "after", "compressions"}
    assert (body["ok"], body["status"]) == (True, "compressed")
    assert body["before"] > 0 and isinstance(body["after"], int)


@pytest.mark.asyncio
async def test_compress_on_the_owner_refuses_a_running_session(adapter, session_db):
    """With a session authority serving, compaction is the owner's ``session.mutate(compress)``; a running turn
    is refused before any summary is prepared."""
    from gateway.platforms import api_server_session_context as ctx
    seed_session(session_db, "s1", "api_server")
    handle = SimpleNamespace(execution_state="running", revision=1, execution_generation=1)
    authority = SimpleNamespace(_handle=lambda ref: handle, sessions={}, agent=lambda ref: None)
    ref = SimpleNamespace(session_id="s1")
    with patch.object(ctx, "_authority_ref", return_value=(authority, (ref, object()))), \
            patch("gateway.session_mutations.mutate_session") as mutate, \
            patch.object(ctx, "_read_context", return_value=("s1", {"used": 1, "compressions": 0})):
        status, body = await _post(adapter, "/api/sessions/s1/compress", headers=AUTH)
    assert status == 409 and body["error"]["code"] == "session_busy"
    mutate.assert_not_called()
