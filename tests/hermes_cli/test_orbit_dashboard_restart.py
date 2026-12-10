"""ORB-515: the dashboard's ``POST /api/gateway/restart`` drains in-flight work instead of cutting it.

The route spawns ``hermes gateway restart --interrupt``. On 1.0 ``--interrupt`` (alias ``--yes``) only
answers the CLI's "live sessions, restart anyway?" question: without it a terminal-less child refuses
and nothing restarts. The restart itself, on the boxes' systemd user unit, is SIGUSR1: restart when
idle. The gateway keeps serving, waits for in-flight turns, then stops within
``agent.restart_drain_timeout``. No SIGTERM, no kill, no ``systemctl restart`` while a turn runs.
"""
from __future__ import annotations

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from hermes_cli import gateway as gw
from tests.gateway.restart_test_helpers import make_restart_runner


def test_dashboard_route_spawns_a_prompt_free_restart(monkeypatch):
    from hermes_cli import web_server
    spawned = []
    monkeypatch.setattr(web_server._gateway_mod, "_gateway_subcommand", lambda profile, verb: ["gateway", verb])
    monkeypatch.setattr(web_server, "_LAST_GATEWAY_RESTART", None)
    monkeypatch.setattr(web_server._gateway_mod, "_ACTION_PROCS", {})
    monkeypatch.setattr(web_server._gateway_mod, "_spawn_hermes_action",
                        lambda argv, name: spawned.append(argv) or SimpleNamespace(pid=7, poll=lambda: None))
    proc, reused = web_server._spawn_gateway_restart(None, interrupt=True)
    # Returns as soon as the child is spawned: the drain runs in that child, never in the request.
    assert proc.pid == 7 and reused is False
    assert spawned == [["gateway", "restart", "--interrupt"]]


def test_restart_with_live_turns_goes_to_the_service_restart_not_a_stop(monkeypatch, capsys):
    """``--interrupt`` passes the live-work question; what runs is the service restart, never a stop/kill."""
    from hermes_cli import gateway_lifecycle_guards as guards
    calls = []
    monkeypatch.setattr(guards, "refusal_lines", lambda *a, **kw: [
        "Refusing to restart the gateway: 1 live session(s) would be interrupted.", "  chat turn x", "", ""])
    monkeypatch.setattr(gw, "_refuse_from_inside_gateway", lambda *a: None)
    monkeypatch.setattr("hermes_cli.gateway_profile_lifecycle.profile_lifecycle", lambda verb, args: False)
    monkeypatch.setattr(gw, "_guard_named_profile_under_multiplexer", lambda force=False: None)
    monkeypatch.setattr(gw, "_dispatch_via_service_manager_if_s6", lambda verb: False)
    monkeypatch.setattr(gw, "_reap_unsupervised_gateway_orphans", lambda: None)
    monkeypatch.setattr(gw, "_installed_service_kind_for", lambda *a: "systemd")
    monkeypatch.setattr(gw, "_service_call", lambda kind, verb, system: calls.append((kind, verb, system)))
    monkeypatch.setattr(gw, "stop_profile_gateway", lambda: calls.append("stop") or True)

    gw._cmd_restart(SimpleNamespace(all=False, system=False, interrupt=True, force=False, detach=False))

    assert calls == [("systemd", "restart", False)]


def test_systemd_restart_of_a_live_gateway_is_sigusr1_not_sigterm(monkeypatch):
    calls = []
    monkeypatch.setattr(gw, "_select_systemd_scope", lambda system=False: False)
    monkeypatch.setattr(gw, "_require_service_installed", lambda action, system=False: None)
    monkeypatch.setattr(gw, "_preflight_user_systemd", lambda **kwargs: None)
    monkeypatch.setattr(gw, "refresh_systemd_unit_if_needed", lambda system=False: None)
    monkeypatch.setattr(gw, "_get_restart_exit_wait_budget", lambda: 2160.0)
    monkeypatch.setattr("gateway.status.get_running_pid", lambda: 654)
    monkeypatch.setattr(gw, "probe_gateway_loop_liveness", lambda pid: "alive")
    monkeypatch.setattr(gw, "_escalate_wedged_gateway", lambda pid: calls.append(("sigterm", pid)))
    monkeypatch.setattr(gw, "terminate_pid", lambda pid, **kw: calls.append(("kill", pid)), raising=False)
    monkeypatch.setattr(gw, "_graceful_restart_via_sigusr1",
                        lambda pid, budget, **_: calls.append(("sigusr1", pid, budget)) or True)
    monkeypatch.setattr(gw.subprocess, "run", lambda cmd, **kw: calls.append(("run", cmd)))
    monkeypatch.setattr(gw, "_wait_for_systemd_service_restart",
                        lambda system=False, previous_pid=None, replacement_observed=None: True)

    gw.systemd_restart()

    assert calls == [("sigusr1", 654, 2160.0)]


@pytest.mark.asyncio
async def test_a_turn_in_flight_survives_the_restart_until_it_settles():
    """The gateway side of SIGUSR1: it keeps serving, stop() waits for the running turn."""
    runner, _adapter = make_restart_runner()
    runner.stop = AsyncMock()
    runner._launch_detached_restart_command = AsyncMock()
    runner._restart_after_turn_timeout = 30.0
    runner._restart_drain_timeout = 300.0
    session_key = "agent:main:telegram:dm:42"
    runner._running_agents[session_key] = MagicMock()

    assert runner.request_restart(detached=False, via_service=True) is True
    assert runner._draining is False  # new turns are still served
    for _ in range(5):
        await asyncio.sleep(0)
    runner.stop.assert_not_awaited()
    assert session_key in runner._running_agents

    del runner._running_agents[session_key]  # the reply settles
    await asyncio.wait_for(runner._restart_task, 5)
    runner.stop.assert_awaited_once_with(restart=True, detached_restart=False, service_restart=True)
    assert runner._restart_drain_timeout == 300.0  # stop() then drains within the configured budget
