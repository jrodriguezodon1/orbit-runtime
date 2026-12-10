"""Orbit's update lock (ORB-502): with HERMES_UPDATE_LOCKED set, no self-update path runs and none says why in
the runtime's own name; unset, every path behaves as before."""
import argparse
import subprocess
from unittest.mock import Mock

import pytest

from hermes_cli.orbit_update_lock import LOCKED_MESSAGE

MESSAGE = "This agent's version is managed by Orbit; it updates when Orbit updates it."


class _Reached(Exception):
    pass


@pytest.fixture
def no_git(monkeypatch):
    """Any subprocess (git fetch/pull/checkout, a spawned updater) fails the test."""
    for name in ("run", "Popen", "check_output", "check_call", "call"):
        monkeypatch.setattr(subprocess, name, Mock(side_effect=AssertionError(f"subprocess.{name} must not run")))


@pytest.fixture
def locked(monkeypatch):
    monkeypatch.setenv("HERMES_UPDATE_LOCKED", "orbit")


@pytest.fixture
def unlocked(monkeypatch):
    monkeypatch.delenv("HERMES_UPDATE_LOCKED", raising=False)


@pytest.fixture
def git_checkout(tmp_path, monkeypatch):
    root = tmp_path / "agent"
    (root / ".git").mkdir(parents=True)
    monkeypatch.setattr("hermes_cli.image_provenance.IMAGE_PROVENANCE_PATH", tmp_path / "absent")
    return root


def test_message_names_only_orbit():
    assert LOCKED_MESSAGE == MESSAGE
    assert "Hermes" not in MESSAGE and "Nous" not in MESSAGE


@pytest.mark.parametrize("value,expected", [("orbit", True), ("1", True), ("", False), ("  ", False)])
def test_lock_is_any_non_empty_value(monkeypatch, value, expected):
    from hermes_cli.orbit_update_lock import update_locked
    monkeypatch.setenv("HERMES_UPDATE_LOCKED", value)
    assert update_locked() is expected


@pytest.mark.parametrize("flags", [{}, {"check": True}, {"gateway": True}, {"branch": "main"}, {"set_channel": "main"},
                                   {"channel": "main"}])
def test_locked_hermes_update_refuses_before_touching_git(locked, no_git, monkeypatch, capsys, flags):
    from hermes_cli import main
    monkeypatch.setattr("hermes_cli.update_owning_install.retarget_to_owning_install",
                        Mock(side_effect=AssertionError("must refuse before retargeting")))
    with pytest.raises(SystemExit) as exit_info:
        main.cmd_update(argparse.Namespace(**flags))
    assert exit_info.value.code == 2
    assert capsys.readouterr().out.strip() == MESSAGE


def test_unlocked_hermes_update_proceeds_as_before(unlocked, monkeypatch):
    from hermes_cli import main
    monkeypatch.setattr("hermes_cli.update_owning_install.retarget_to_owning_install", Mock(side_effect=_Reached))
    with pytest.raises(_Reached):
        main.cmd_update(argparse.Namespace())


def test_locked_admission_refuses_every_mutation_surface(locked, git_checkout):
    from hermes_cli.update_contract import evaluate_update_admission
    refusal = evaluate_update_admission(git_checkout)
    assert (refusal.code, refusal.message, refusal.update_command) == ("orbit-locked", MESSAGE, "")


def test_unlocked_admission_unchanged(unlocked, git_checkout):
    from hermes_cli.update_contract import evaluate_update_admission
    assert evaluate_update_admission(git_checkout) is None


@pytest.mark.parametrize("passive", [False, True])
def test_locked_update_check_is_skipped(locked, no_git, monkeypatch, passive):
    from hermes_cli import source_check
    monkeypatch.setattr(source_check, "_branch_tip", Mock(side_effect=AssertionError("must not probe")))
    status = source_check.check_for_updates(passive=passive, force=True)
    assert status["behind"] is None and status["message"] == MESSAGE


def test_locked_version_line_and_banner_show_no_update(locked, no_git, monkeypatch, capsys):
    """`hermes --version`'s status line and the banner's prefetch both read check_for_updates: no notice."""
    from hermes_cli import _startup_fast, banner, source_check
    monkeypatch.setattr(source_check, "_branch_tip", Mock(side_effect=AssertionError("must not probe")))
    monkeypatch.setattr(_startup_fast, "read_openai_version", lambda: None, raising=False)
    _startup_fast.print_fast_version_info(check_updates=True)
    out = capsys.readouterr().out
    assert "Update available" not in out and "Up to date" not in out
    monkeypatch.setattr(banner, "_skip_background_prefetch", lambda: False)
    monkeypatch.setattr(banner, "_daemon", lambda name, fn: fn())  # run the prefetch inline
    banner._update_check_done.clear()
    banner.prefetch_update_check()
    assert banner.get_update_result(timeout=1) is None


def test_locked_dashboard_check_and_button_refuse(locked, monkeypatch, tmp_path):
    from starlette.testclient import TestClient
    import hermes_cli.web_server as server
    import hermes_cli.web_server_gateway as gateway
    from hermes_cli import source_check

    monkeypatch.setattr(gateway, "_ACTION_LOG_DIR", tmp_path / "logs")
    spawn = Mock(side_effect=AssertionError("no updater process"))
    monkeypatch.setattr(gateway, "_spawn_hermes_action", spawn)
    check = Mock(side_effect=AssertionError("no update check"))
    monkeypatch.setattr(source_check, "check_for_updates", check)
    client = TestClient(server.app)
    client.headers[server._SESSION_HEADER_NAME] = server._SESSION_TOKEN
    status = client.get("/api/hermes/update/check?force=true").json()
    assert (status["message"], status["update_available"], status["can_apply"]) == (MESSAGE, False, False)
    for body in ({}, {"force": True}, {"escalate": True}):
        refused = client.post("/api/hermes/update", json=body).json()
        assert (refused["ok"], refused["message"]) == (False, MESSAGE)
    check.assert_not_called()
    spawn.assert_not_called()


@pytest.mark.asyncio
async def test_locked_gateway_update_slash_refuses(locked, no_git, tmp_path):
    from unittest.mock import patch
    from tests.gateway.test_update_command import _make_event, _make_runner

    fake_root = tmp_path / "project"
    (fake_root / ".git").mkdir(parents=True)
    with patch("gateway.run._hermes_home", tmp_path), \
         patch("gateway.slash_commands.project_root_str", lambda: str(fake_root)):
        assert await _make_runner()._handle_update_command(_make_event()) == MESSAGE
    assert not list(tmp_path.glob(".update_*"))


@pytest.mark.asyncio
async def test_unlocked_gateway_update_slash_unchanged(unlocked, tmp_path):
    from unittest.mock import patch
    from tests.gateway.test_update_command import _make_event, _make_runner

    fake_root = tmp_path / "project"
    fake_root.mkdir()
    with patch("gateway.run._hermes_home", tmp_path), \
         patch("gateway.slash_commands.project_root_str", lambda: str(fake_root)):
        assert "Not a git repository" in await _make_runner()._handle_update_command(_make_event())


def test_locked_cli_update_slash_refuses(locked, capsys):
    from hermes_cli.cli_commands_mixin import CLICommandsMixin
    cli = object.__new__(CLICommandsMixin)
    cli._prompt_text_input_modal = Mock(side_effect=AssertionError("no confirmation prompt"))
    assert CLICommandsMixin._handle_update_command(cli) is False
    assert capsys.readouterr().out.strip() == MESSAGE


def test_locked_channel_switch_refuses(locked, tmp_path):
    from hermes_cli.update_channel import set_install_channel
    with pytest.raises(ValueError, match="^This agent's version is managed by Orbit; it updates when Orbit updates it.$"):
        set_install_channel("main", tmp_path)
