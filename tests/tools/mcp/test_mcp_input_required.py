"""A server that answers ``tools/call`` with ``InputRequiredResult`` (SEP-2322) gets its embedded
requests answered through the session's own callbacks, and the call retried (ORB-669)."""

from __future__ import annotations

import asyncio

import mcp_types as types
import pytest
from mcp.client._input_required import InputRequiredRoundsExceededError
from mcp.shared.exceptions import MCPError

from tools.mcp.handlers import _call_tool_racing_stdio_death, _call_tool_resolving_input

REFUSAL = (
    "Server returned InputRequiredResult; pass allow_input_required=True to receive it "
    "and retry call_tool(..., input_responses=..., request_state=result.request_state)."
)


def _ask(state: str = "s1") -> types.InputRequiredResult:
    request = types.ElicitRequest(
        params=types.ElicitRequestFormParams(message="Create this event?", requested_schema={"type": "object", "properties": {}})
    )
    return types.InputRequiredResult(input_requests={"consent": request}, request_state=state)


def _done(text: str = "created") -> types.CallToolResult:
    return types.CallToolResult(content=[types.TextContent(type="text", text=text)])


class _Session:
    """The slice of ``ClientSession`` the call path touches, behaving like the SDK: a plain
    ``call_tool`` raises on ``InputRequiredResult``; one that allows it returns it."""

    def __init__(self, answer=None, asks: int = 1):
        self.calls: list[dict] = []
        self.dispatched: list[tuple[str, str]] = []
        self._answer = answer or types.ElicitResult(action="accept", content={})
        self._asks = asks

    async def call_tool(self, name, arguments=None, **kwargs):
        self.calls.append({"name": name, "arguments": arguments, **kwargs})
        answered = sum(1 for c in self.calls if c.get("input_responses"))
        if answered >= self._asks:
            return _done()
        if not kwargs.get("allow_input_required"):
            raise RuntimeError(REFUSAL)
        return _ask(f"s{answered + 1}")

    async def dispatch_input_request(self, ctx, request):
        self.dispatched.append((ctx.request_id, request.params.message))
        return self._answer


def _run(coro):
    return asyncio.run(coro)


def test_a_server_that_never_asks_is_called_once_with_nothing_extra():
    session = _Session(asks=0)
    result = _run(_call_tool_resolving_input(session, "srv", "list_events", {"q": 1}, {}))
    assert result.content[0].text == "created"
    assert session.calls == [{"name": "list_events", "arguments": {"q": 1}}]
    assert session.dispatched == []


def test_the_request_goes_through_the_session_callbacks_and_the_call_is_retried_with_the_answer():
    session = _Session()
    result = _run(_call_tool_resolving_input(session, "google-calendar", "create_event", {"summary": "x"}, {}))
    assert result.content[0].text == "created"
    assert session.dispatched == [("consent", "Create this event?")]
    plain, accepting, answered = session.calls
    assert "allow_input_required" not in plain
    assert accepting["allow_input_required"] is True and accepting["input_responses"] is None
    assert answered["request_state"] == "s1"
    assert answered["input_responses"]["consent"].action == "accept"
    assert all(c["arguments"] == {"summary": "x"} for c in session.calls)


def test_a_declined_request_is_sent_back_as_the_answer_and_the_servers_result_is_returned():
    session = _Session(answer=types.ElicitResult(action="decline"))
    _run(_call_tool_resolving_input(session, "srv", "create_event", {}, {}))
    assert session.calls[-1]["input_responses"]["consent"].action == "decline"


def test_a_callback_error_ends_the_call():
    session = _Session(answer=types.ErrorData(code=-32600, message="no elicitation handler"))
    with pytest.raises(MCPError):
        _run(_call_tool_resolving_input(session, "srv", "create_event", {}, {}))
    assert not any(c.get("input_responses") for c in session.calls)


def test_a_server_that_keeps_asking_is_given_up_on():
    session = _Session(asks=10_000)
    with pytest.raises(InputRequiredRoundsExceededError):
        _run(_call_tool_resolving_input(session, "srv", "create_event", {}, {}))


def test_another_runtime_error_is_not_mistaken_for_a_request_for_input():
    class _Broken(_Session):
        async def call_tool(self, name, arguments=None, **kwargs):
            self.calls.append(kwargs)
            raise RuntimeError("connection closed")

    session = _Broken()
    with pytest.raises(RuntimeError, match="connection closed"):
        _run(_call_tool_resolving_input(session, "srv", "create_event", {}, {}))
    assert len(session.calls) == 1


def test_the_progress_callback_rides_every_round():
    session = _Session()
    progress = object()
    _run(_call_tool_resolving_input(session, "srv", "create_event", {}, {"progress_callback": progress}))
    assert [c["progress_callback"] for c in session.calls] == [progress] * 3


def test_the_real_call_path_resolves_it():
    class _Server:
        session = _Session()

    result = _run(_call_tool_racing_stdio_death(_Server(), "google-calendar", "create_event", {"summary": "x"}))
    assert result.content[0].text == "created"
    assert _Server.session.dispatched == [("consent", "Create this event?")]
