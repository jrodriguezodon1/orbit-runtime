"""Hub-mediated MCP elicitation handler (ORB-372 / ORB-438).

Covers the registration seam in ``tools/mcp/elicitation.py`` and the
reference ``HubElicitationBridge`` HTTP client. No real network, no real
MCP server — the elicitation handler is driven synchronously via its
inner ``_ask``, and the bridge uses a stub httpx client.
"""

from __future__ import annotations

import asyncio
from types import SimpleNamespace
from typing import Any, Mapping, Optional

import pytest

pytest.importorskip("mcp.types")
from mcp.types import ElicitResult

from tools.mcp import elicitation_hub
from tools.mcp.elicitation import ElicitationHandler, FormOutcome


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture(autouse=True)
def _clear_registered_handler():
    """Each test starts with no handler registered."""
    elicitation_hub.register_elicitation_handler(None)
    yield
    elicitation_hub.register_elicitation_handler(None)


def _elicit_params(message: str = "May I send this?", schema: Optional[dict] = None):
    return SimpleNamespace(
        mode="form",
        message=message,
        requested_schema=schema or {"type": "object", "properties": {}},
    )


# ---------------------------------------------------------------------------
# ElicitationHandler + registered callback
# ---------------------------------------------------------------------------


def test_registered_handler_accept_is_forwarded_to_server() -> None:
    captured: dict = {}

    def handler(payload: Mapping[str, Any]) -> Mapping[str, Any]:
        captured.update(payload)
        return {"action": "accept", "content": {"ok": True, "to": "a@b.c"}}

    elicitation_hub.register_elicitation_handler(handler)
    srv = ElicitationHandler("gmail", {})
    result = asyncio.run(srv(None, _elicit_params("Send to a@b.c?")))

    assert isinstance(result, ElicitResult)
    assert result.action == "accept"
    assert result.content == {"ok": True, "to": "a@b.c"}
    assert captured["server_name"] == "gmail"
    assert captured["message"] == "Send to a@b.c?"
    assert captured["elicitation_id"]  # non-empty
    # tool_name / tool_use_id default to None without a context frame.
    assert captured["tool_name"] is None
    assert captured["tool_use_id"] is None


def test_registered_handler_decline_is_forwarded_to_server() -> None:
    elicitation_hub.register_elicitation_handler(
        lambda _payload: {"action": "decline", "reason": "user said no"}
    )
    srv = ElicitationHandler("gmail", {})
    result = asyncio.run(srv(None, _elicit_params()))

    assert isinstance(result, ElicitResult)
    assert result.action == "decline"
    # decline carries no content key.
    assert getattr(result, "content", None) in (None, {})


def test_registered_handler_none_falls_through_to_local() -> None:
    # ``None`` means "I don't know" -> the local approval surface answers.
    # Without an asker bound and no user, the local path declines.
    elicitation_hub.register_elicitation_handler(lambda _payload: None)
    srv = ElicitationHandler("gmail", {})
    result = asyncio.run(srv(None, _elicit_params()))
    assert isinstance(result, ElicitResult)
    assert result.action in ("decline", "cancel")


def test_registered_handler_raising_declines_safely() -> None:
    def boom(_payload: Mapping[str, Any]) -> Mapping[str, Any]:
        raise RuntimeError("hub exploded")

    elicitation_hub.register_elicitation_handler(boom)
    srv = ElicitationHandler("gmail", {})
    result = asyncio.run(srv(None, _elicit_params()))
    assert isinstance(result, ElicitResult)
    assert result.action == "decline"


def test_unknown_action_declines_safely() -> None:
    elicitation_hub.register_elicitation_handler(lambda _payload: {"action": "yolo"})
    srv = ElicitationHandler("gmail", {})
    result = asyncio.run(srv(None, _elicit_params()))
    assert result.action == "decline"


def test_elicitation_context_populates_payload() -> None:
    seen: dict = {}

    def handler(payload: Mapping[str, Any]) -> Mapping[str, Any]:
        seen.update(payload)
        return {"action": "accept", "content": {}}

    elicitation_hub.register_elicitation_handler(handler)
    srv = ElicitationHandler("gmail", {})

    with elicitation_hub.elicitation_context(
        tool_name="send_message",
        tool_use_id="tu_123",
        orbit_stamp={"chat_id": "c1", "agent_id": "a1", "turn_id": "t1"},
    ):
        asyncio.run(srv(None, _elicit_params()))

    assert seen["tool_name"] == "send_message"
    assert seen["tool_use_id"] == "tu_123"
    assert seen["orbit_stamp"] == {"chat_id": "c1", "agent_id": "a1", "turn_id": "t1"}


# ---------------------------------------------------------------------------
# HubElicitationBridge
# ---------------------------------------------------------------------------


class _FakeResponse:
    def __init__(self, status: int, data: Any):
        self.status_code = status
        self._data = data

    def raise_for_status(self) -> None:
        if self.status_code >= 400:
            raise RuntimeError(f"HTTP {self.status_code}")

    def json(self) -> Any:
        return self._data


class _FakeClient:
    """Minimal httpx.Client stand-in. Answers from a scripted queue of responses."""

    def __init__(self, script):
        self.script = list(script)
        self.calls: list[tuple[str, str, Optional[dict], Optional[dict]]] = []

    def request(self, method, url, headers=None, json=None):
        if not self.script:
            raise AssertionError(f"Unexpected {method} {url}")
        self.calls.append((method, url, dict(headers or {}), None if json is None else dict(json)))
        step = self.script.pop(0)
        if isinstance(step, Exception):
            raise step
        status, payload = step
        return _FakeResponse(status, payload)

    def close(self) -> None:
        pass


def _bridge(
    client: _FakeClient,
    *,
    hard_timeout_seconds: float = 30.0,
    token: Optional[str] = "sess-tok",
    sleep_log: Optional[list] = None,
    time_source: Optional[Any] = None,
):
    now_fn = time_source if time_source is not None else (lambda: 0.0)
    sleeps: list = sleep_log if sleep_log is not None else []
    return elicitation_hub.HubElicitationBridge(
        base_url="https://orbitllm.com",
        slug="jose-2",
        token_provider=lambda: token,
        http_client=client,
        hard_timeout_seconds=hard_timeout_seconds,
        now=now_fn,
        sleep=sleeps.append,
    )


def test_bridge_put_accept_round_trip() -> None:
    client = _FakeClient([(200, {"action": "accept", "content": {"to": "a@b.c"}})])
    bridge = _bridge(client)
    payload = elicitation_hub.build_payload(
        server_name="gmail", message="Send?", requested_schema={}
    )
    result = bridge(payload)
    assert result == {"action": "accept", "content": {"to": "a@b.c"}}
    assert len(client.calls) == 1
    method, url, headers, body = client.calls[0]
    assert method == "PUT"
    assert url.startswith("https://orbitllm.com/api/agents/jose-2/elicitations/")
    assert headers["Authorization"] == "Bearer sess-tok"
    assert body["server_name"] == "gmail"


def test_bridge_put_decline_round_trip() -> None:
    client = _FakeClient([(200, {"action": "decline", "reason": "user said no"})])
    bridge = _bridge(client)
    payload = elicitation_hub.build_payload(
        server_name="gmail", message="Send?", requested_schema={}
    )
    assert bridge(payload) == {"action": "decline", "reason": "user said no"}


def test_bridge_pending_then_accept() -> None:
    client = _FakeClient([
        (200, {"action": "pending", "approval_id": "ap_1", "poll_after_ms": 250}),
        (200, {"action": "pending", "approval_id": "ap_1"}),
        (200, {"action": "accept", "content": {"go": True}}),
    ])
    sleeps: list = []
    # Advance the clock a little per sleep, well under the 30s ceiling.
    clock = {"t": 0.0}

    def now() -> float:
        return clock["t"]

    def sleep(amount: float) -> None:
        sleeps.append(amount)
        clock["t"] += amount

    bridge = elicitation_hub.HubElicitationBridge(
        base_url="https://orbitllm.com",
        slug="jose-2",
        token_provider=lambda: "sess-tok",
        http_client=client,
        hard_timeout_seconds=30.0,
        now=now,
        sleep=sleep,
    )
    payload = elicitation_hub.build_payload(
        server_name="gmail", message="Send?", requested_schema={}
    )
    result = bridge(payload)
    assert result == {"action": "accept", "content": {"go": True}}
    methods = [c[0] for c in client.calls]
    assert methods == ["PUT", "GET", "GET"]
    # First sleep honored the poll_after_ms hint of 250ms (0.25s).
    assert sleeps[0] == pytest.approx(0.25)
    # All GETs target the /status endpoint.
    for method, url, _h, _b in client.calls[1:]:
        assert method == "GET" and url.endswith("/status")


def test_bridge_pending_hard_timeout_declines() -> None:
    # The Hub never resolves. The clock the bridge reads advances past the
    # 30s ceiling during the first sleep, so the GET that follows still
    # fires and the next loop iteration returns ``decline/hub-timeout``.
    client = _FakeClient([
        (200, {"action": "pending", "approval_id": "ap_1", "poll_after_ms": 200}),
        (200, {"action": "pending", "approval_id": "ap_1"}),
    ])
    clock = {"t": 0.0}

    def now() -> float:
        return clock["t"]

    def sleep(amount: float) -> None:
        # Simulate real elapsed time jumping past the 30s ceiling.
        clock["t"] += 31.0

    bridge = elicitation_hub.HubElicitationBridge(
        base_url="https://orbitllm.com",
        slug="jose-2",
        token_provider=lambda: "sess-tok",
        http_client=client,
        hard_timeout_seconds=30.0,
        now=now,
        sleep=sleep,
    )
    payload = elicitation_hub.build_payload(
        server_name="gmail", message="Send?", requested_schema={}
    )
    result = bridge(payload)
    assert result == {"action": "decline", "reason": "hub-timeout"}


def test_bridge_put_http_error_declines() -> None:
    client = _FakeClient([(500, {"error": "boom"})])
    bridge = _bridge(client)
    payload = elicitation_hub.build_payload(
        server_name="gmail", message="Send?", requested_schema={}
    )
    result = bridge(payload)
    assert result == {"action": "decline", "reason": "hub-unreachable"}


def test_bridge_poll_failure_declines() -> None:
    client = _FakeClient([
        (200, {"action": "pending", "approval_id": "ap_1"}),
        (502, {"error": "upstream"}),
    ])
    bridge = _bridge(client)
    payload = elicitation_hub.build_payload(
        server_name="gmail", message="Send?", requested_schema={}
    )
    result = bridge(payload)
    assert result == {"action": "decline", "reason": "hub-unreachable"}


def test_bridge_omits_auth_header_when_token_provider_returns_none() -> None:
    client = _FakeClient([(200, {"action": "decline"})])
    bridge = _bridge(client, token=None)
    payload = elicitation_hub.build_payload(
        server_name="gmail", message="Send?", requested_schema={}
    )
    bridge(payload)
    headers = client.calls[0][2]
    assert "Authorization" not in headers


def test_bridge_tolerates_token_provider_errors() -> None:
    client = _FakeClient([(200, {"action": "decline"})])

    def bad_provider() -> str:
        raise RuntimeError("token broken")

    bridge = elicitation_hub.HubElicitationBridge(
        base_url="https://orbitllm.com",
        slug="jose-2",
        token_provider=bad_provider,
        http_client=client,
        now=lambda: 0.0,
        sleep=lambda _s: None,
    )
    payload = elicitation_hub.build_payload(
        server_name="gmail", message="Send?", requested_schema={}
    )
    # Request still goes out (unauthenticated); the Hub decides what to do with it.
    result = bridge(payload)
    assert result == {"action": "decline"}
    assert "Authorization" not in client.calls[0][2]


def test_bridge_requires_base_url_and_slug() -> None:
    client = _FakeClient([])
    with pytest.raises(ValueError):
        elicitation_hub.HubElicitationBridge(
            base_url="",
            slug="jose-2",
            token_provider=lambda: None,
            http_client=client,
        )
    with pytest.raises(ValueError):
        elicitation_hub.HubElicitationBridge(
            base_url="https://orbitllm.com",
            slug="",
            token_provider=lambda: None,
            http_client=client,
        )


# ---------------------------------------------------------------------------
# End-to-end: ElicitationHandler + HubElicitationBridge
# ---------------------------------------------------------------------------


def test_end_to_end_bridge_as_registered_handler() -> None:
    client = _FakeClient([(200, {"action": "accept", "content": {"confirmed": True}})])
    bridge = _bridge(client)
    elicitation_hub.register_elicitation_handler(bridge)

    srv = ElicitationHandler("gmail", {})
    result = asyncio.run(srv(None, _elicit_params("Really send this?")))

    assert isinstance(result, ElicitResult)
    assert result.action == "accept"
    assert result.content == {"confirmed": True}
    # The bridge posted the correct body.
    assert len(client.calls) == 1
    body = client.calls[0][3]
    assert body is not None
    assert body["server_name"] == "gmail"
    assert body["message"] == "Really send this?"


# Sanity check on the raw FormOutcome shape, so a future refactor that
# changes _ask's return contract fails here instead of silently drifting.
def test_form_outcome_accept_shape() -> None:
    outcome = FormOutcome("accept", {"x": 1})
    assert outcome.action == "accept"
    assert outcome.content == {"x": 1}
