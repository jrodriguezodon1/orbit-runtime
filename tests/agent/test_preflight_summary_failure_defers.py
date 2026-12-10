"""A turn-start preflight pass whose summary call FAILED is a defer, not proof the session is too large (ORB-504).

A summariser failure (network, empty or truncated output, overload, auth, timeout) aborts ``compress()`` and hands the
transcript back unchanged, which preflight used to read as "no progress": an over-window turn then failed closed with
"this session is too large to compress further, start a new session" although nothing had been measured. The abort
now publishes the transient-block signal, so the turn proceeds as-is (a real overflow is handled by the provider
overflow recovery, which bypasses the cooldown and defers again on a failed summary). A summary that SUCCEEDS but cannot
shrink the request still fails closed.
"""

from __future__ import annotations

import os
from pathlib import Path
from unittest.mock import patch

import pytest

from agent.conversation_compression import compression_blocked_transiently
from agent.turn_context import PreflightCompressionTimedOut
from agent.turn_context_compaction import CompactionOutcome, _run_preflight_passes
from tests.fixtures.storage_seed import seed_session
from tests.gateway.fixtures.storage_handles import storage_handle

_WINDOW = 200_000
_REQUEST = 214_208  # the reported turn: ~214k tokens against a 200k window


def _agent(tmp_path: Path):
    db = storage_handle(tmp_path)
    seed_session(db, "ORB504", "test")
    with patch.dict(os.environ, {"OPENROUTER_API_KEY": "test-key"}):
        from run_agent import AIAgent

        agent = AIAgent(
            api_key="test-key", base_url="https://openrouter.ai/api/v1", model="test/model", quiet_mode=True,
            persistence=db, session_id="ORB504", skip_context_files=True, skip_memory=True,
        )
    agent._compression_feasibility_checked = True  # no aux-model probe (network)
    agent.context_compressor.context_length = _WINDOW
    agent.context_compressor.threshold_tokens = 150_000
    return agent


def _aborting(compressor):
    def _compress(msgs, **_kw):
        compressor._last_compress_aborted = True
        compressor._last_summary_error = "summary provider unavailable (network)"
        return msgs

    return _compress


def _unchanged(compressor):
    def _compress(msgs, **_kw):  # the summary ran and committed nothing smaller
        compressor._last_compress_aborted = False  # compress() resets its per-call result state
        return msgs

    return _compress


def _preflight(agent, make_engine):
    messages = [{"role": "user" if i % 2 == 0 else "assistant", "content": f"m{i} " + "x" * 200} for i in range(21)]
    out = CompactionOutcome(
        messages=messages, active_system_prompt="sys", conversation_history=None, current_turn_user_idx=20,
    )
    compressor = agent.context_compressor
    with patch.object(type(compressor), "compress", side_effect=make_engine(compressor)), patch(
        "agent.turn_context._preflight_request_tokens", return_value=_REQUEST
    ):
        _run_preflight_passes(agent, out, compressor, _REQUEST, "sys", "t")
    return out


def test_failed_summary_over_the_window_proceeds_instead_of_failing_closed(tmp_path):
    agent = _agent(tmp_path)
    try:
        out = _preflight(agent, _aborting)
        assert out.blocked is True  # sent as-is this turn; no further passes
        assert compression_blocked_transiently(agent) is True
        assert agent._compression_blocked_transient.startswith("summary_failed")
    finally:
        agent.close()


def test_successful_summary_that_cannot_get_under_the_window_still_fails_closed(tmp_path):
    agent = _agent(tmp_path)
    try:
        with pytest.raises(PreflightCompressionTimedOut, match="Start a new session with /new"):
            _preflight(agent, _unchanged)
        assert compression_blocked_transiently(agent) is False
    finally:
        agent.close()


def test_the_signal_is_per_attempt(tmp_path):
    """The next attempt clears a previous abort's signal, so a later genuine no-progress pass is judged on its own."""
    agent = _agent(tmp_path)
    try:
        _preflight(agent, _aborting)
        assert compression_blocked_transiently(agent) is True
        agent.context_compressor._clear_compression_failure_cooldown()  # the abort armed it; let the next pass run
        with pytest.raises(PreflightCompressionTimedOut):
            _preflight(agent, _unchanged)
    finally:
        agent.close()
