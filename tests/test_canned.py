"""Example pytest suite — this is what testing an agent with canned looks like."""

import pytest

from canned import NoMatchingResponse, Stub, text, tool_use


def test_drop_in_as_client():
    # Your code under test takes a `client` and calls client.messages.create(...)
    def my_agent(client):
        resp = client.messages.create(
            model="claude-opus-4-8",
            messages=[{"role": "user", "content": "say hi"}],
        )
        return resp.content[0].text

    stub = Stub()
    stub.otherwise().reply(text("hi!"))
    assert my_agent(stub) == "hi!"
    stub.assert_called()


def test_tool_call_flow():
    stub = Stub()
    stub.when_user(contains="lookup").reply(tool_use("db_query", {"id": 7}))
    resp = stub.create(messages=[{"role": "user", "content": "lookup user"}])
    assert resp.stop_reason == "tool_use"
    assert resp.content[0].name == "db_query"
    assert resp.content[0].input.id == 7


def test_script_multi_turn():
    stub = Stub().script(
        tool_use("fetch", {"url": "x"}),
        text("done"),
    )
    assert stub.create(messages=[]).stop_reason == "tool_use"
    assert stub.create(messages=[]).content[0].text == "done"


def test_error_injection():
    stub = Stub()
    stub.when_user(contains="fail").raises(RuntimeError("overloaded_error"))
    with pytest.raises(RuntimeError):
        stub.create(messages=[{"role": "user", "content": "fail now"}])


def test_unmatched_raises():
    stub = Stub()
    stub.when_user(contains="x").reply(text("y"))
    with pytest.raises(NoMatchingResponse):
        stub.create(messages=[{"role": "user", "content": "no match"}])
