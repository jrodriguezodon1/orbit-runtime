"""The Orbit Hub's runtime contract (ORB-502): what src/server/runtime/client.ts reads from
POST /api/sessions/{id}/chat/stream under the session authority — event names and the fields
its ``normalize()`` reads — and whether the turn's reasoning reaches the stream."""
import json
from types import SimpleNamespace

import pytest
from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer

from tests.fixtures.storage_seed import seed_session
from tests.gateway.test_api_canonical_projection import _turn_runner


def _holder(turn, event):
    from gateway.run_turn_runner import TurnRunner
    return SimpleNamespace(
        _ctx=SimpleNamespace(
            progress_callback=None, native_tool_start_callback=None, voice_ack_callback=None,
            _voice_ack_guild=[None], voice_turn=False, _native_slack_task_cards=False,
            native_tool_complete_callback=None, _step_callback_sync=None,
            _hooks_ref=SimpleNamespace(loaded_hooks=[]), _status_callback_sync=None, _event_callback_sync=None,
            _status_adapter=None, session_key='', user_config={}, source=event.source,
            mute_notification_reply=False, _thinking_enabled=False, agent_holder=[None], tools_holder=[None],
            process_task_id=None, process_baseline=None, run_generation=0),
        _approval_owner=turn._approval_owner, combined_tool_start_callback=None,
        combined_tool_complete_callback=None,
        _runner=SimpleNamespace(_service_tier=None, _consume_pending_turn_sidecar_notes=lambda key: []),
        _make_bg_review_callbacks=lambda: (lambda message: None, lambda: None),
        _merge_turn_request_overrides=TurnRunner._merge_turn_request_overrides,
        _clarify_callback_sync=None, _notice_callback_sync=None,
        _attach_session_title_callback=lambda agent, ctx: None)


async def _hub_stream(api, owner, produce):
    """The Hub's chat turn: POST /api/sessions/{id}/chat/stream with ``{message}`` -> (event, data) frames."""
    from gateway.run_turn_runner import TurnRunner

    async def handle(event):
        from gateway.session_results import execution_result
        turn = _turn_runner(owner, SimpleNamespace(session_id=event.source.chat_id))
        agent = SimpleNamespace(reasoning_callback=None, tool_progress_callback=None, status_callback=None,
                                interim_assistant_callback=None)
        TurnRunner._wire_turn_agent_callbacks(_holder(turn, event), agent, {}, None, None, None, False)
        produce(agent)
        execution_result.get()['result'] = {'final_response': 'ANSWER', 'messages': []}
        return 'ANSWER'
    owner.runner._handle_message = handle
    owner.adopt_agent = lambda *args: None
    api._api_key = 'request-scope-key-long-enough'
    seed_session(owner.persistence, 'hub-chat', 'api_server')
    app = web.Application()
    app.router.add_post('/api/sessions/{session_id}/chat/stream', api._handle_session_chat_stream)
    async with TestClient(TestServer(app)) as client:
        response = await client.post('/api/sessions/hub-chat/chat/stream', json={'message': 'hi'},
                                     headers={'Authorization': 'Bearer ' + api._api_key,
                                              'Accept': 'text/event-stream'})
        text = await response.text()
    assert response.status == 200, text
    frames = [dict(line.split(': ', 1) for line in block.splitlines() if ': ' in line) for block in text.split('\n\n')]
    return [(f['event'], json.loads(f['data'])) for f in frames if 'event' in f and 'data' in f]


@pytest.mark.asyncio
async def test_hub_turn_events_and_fields(api, owner):
    frames = await _hub_stream(api, owner, lambda agent: None)
    names = [name for name, _ in frames]
    for needed in ('run.started', 'assistant.completed', 'run.completed', 'done'):
        assert needed in names, names
    data = dict(frames)
    assert data['run.started']['run_id'].startswith('run_') and data['run.started']['session_id'] == 'hub-chat'
    completed = data['assistant.completed']
    assert completed['content'] == 'ANSWER' and completed['message_id']
    assert 'usage' in data['run.completed']


@pytest.mark.xfail(strict=True, reason='ORB-502: under the session authority the chat stream registers no reasoning '
                   'observer, and the wired progress callback forwards only tool.started/tool.completed')
@pytest.mark.asyncio
async def test_hub_turn_streams_the_turn_reasoning(api, owner):
    """The Hub shows reasoning from ``tool.progress`` frames named ``_thinking`` (the runtime's post-call
    preview) or ``_reasoning_live`` (hub-live-reasoning). Either must reach the stream."""
    def produce(agent):
        if agent.reasoning_callback:
            agent.reasoning_callback('LIVE-THOUGHT')
        if agent.tool_progress_callback:
            agent.tool_progress_callback('reasoning.available', '_thinking', 'PREVIEW-THOUGHT', None)
    frames = await _hub_stream(api, owner, produce)
    reasoning = [d for name, d in frames if name == 'tool.progress' and d.get('tool_name') in ('_thinking', '_reasoning_live')]
    assert reasoning, [name for name, _ in frames]


# The runtime names Orbit's agent plugins (orbit-hermes docs/agent-plugins: hub-oplogin, hub-gate,
# hub-live-reasoning, hub-helpers, orbit-brand, hub-elicitation) import or patch.
_PLUGIN_IMPORTS = {
    'agent.credential_pool': ['AUTH_TYPE_OAUTH', 'PooledCredential', 'SOURCE_MANUAL_DEVICE_CODE', '_exhausted_until',
                              'get_pool_strategy', 'load_pool'],
    'agent.redact': ['_command_reads_secret_file', 'is_env_dump_command', 'redact_sensitive_text'],
    'agent.secret_scope': ['invalidate_env_file_cache'],
    'agent.transports.codex': ['_reasoning_fields'],
    'gateway.platforms.api_server': ['APIServerAdapter'],
    'hermes_cli.auth': ['_auth_store_lock', '_load_auth_store', '_save_auth_store', '_save_codex_tokens', '_utc_now_z',
                        'mark_provider_active_if_unset'],
    'hermes_cli.auth_codex': ['_codex_base_url', '_codex_exchange_authorization_code', '_codex_request_device_code'],
    'hermes_cli.auth_constants': ['CODEX_OAUTH_CLIENT_ID'],
    'hermes_cli.config': ['load_config', 'save_config'],
    'hermes_cli.kanban_db': ['get_task', 'list_events'],
    'hermes_cli.kanban_db_connect': ['connect'],
    'hermes_cli.profiles': ['get_active_profile_name'],
    'hermes_cli.web_routers._common': ['config_write_scope'],
    'hermes_constants': ['get_default_hermes_root', 'get_hermes_home', 'reset_hermes_home_override',
                         'set_hermes_home_override'],
    'tools.delegate_tool_registry': ['interrupt_subagent', 'list_active_subagents', 'steer_subagent'],
    'tools.mcp_oauth': ['HermesTokenStorage'],
}


@pytest.mark.parametrize('module', sorted(_PLUGIN_IMPORTS))
def test_hub_plugin_runtime_imports_exist(module):
    """Moved modules are served under their old name by hermes_bootstrap's non-strict compat finder
    (tools.delegate_tool_registry, tools.mcp_oauth); the strict test finder refuses them, so resolve here."""
    import importlib
    from hermes_agent.compat.finder import current_name
    from hermes_agent.compat.moves import MOVES
    mod = importlib.import_module(current_name(module, MOVES) or module)
    assert [n for n in _PLUGIN_IMPORTS[module] if not hasattr(mod, n)] == []


def test_hub_plugin_patch_points_exist():
    import importlib
    import inspect
    from gateway.platforms.api_server import APIServerAdapter
    assert 'tool_progress_callback' in inspect.signature(APIServerAdapter._create_agent).parameters  # hub-live-reasoning
    # hub-elicitation: FormOutcome from elicitation_form or elicitation, ElicitationHandler._ask in sampling or elicitation.
    outcome = [m for m in ('tools.mcp.elicitation_form', 'tools.mcp.elicitation')
               if hasattr(_try_import(importlib, m), 'FormOutcome')]
    handler = [m for m in ('tools.mcp.sampling', 'tools.mcp.elicitation')
               if hasattr(getattr(_try_import(importlib, m), 'ElicitationHandler', None), '_ask')]
    assert outcome and handler, (outcome, handler)
    ask = importlib.import_module(handler[0]).ElicitationHandler._ask
    assert list(inspect.signature(ask).parameters)[:3] == ['self', 'message', 'schema']


def test_hub_plugin_hooks_and_context_exist():
    from hermes_cli.plugins import VALID_HOOKS
    from hermes_cli.plugins_context import PluginContext
    assert {'pre_tool_call', 'post_tool_call', 'subagent_start', 'subagent_stop', 'transform_tool_result'} <= VALID_HOOKS
    for name in ('register_hook', 'register_middleware', 'llm', 'on_unload'):  # orbit-brand, hub-helpers, hub-elicitation
        assert hasattr(PluginContext, name), name


def _try_import(importlib, name):
    try:
        return importlib.import_module(name)
    except ImportError:
        return None
