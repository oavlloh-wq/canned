"""`python -m canned selftest` — runs offline, needs no API key and no network."""

from __future__ import annotations

import sys

from . import NoMatchingResponse, Stub, text, tool_use


def _check(cond: bool, msg: str) -> None:
    if not cond:
        raise AssertionError(msg)


def _run_agent_demo() -> list[str]:
    """A tiny ReAct-style loop driven entirely by canned, with a fake tool."""
    log: list[str] = []

    def get_weather(city: str) -> str:
        return f"18C and clear in {city}"

    stub = Stub(model="claude-opus-4-8")
    stub.when_user(contains="weather").reply(tool_use("get_weather", {"city": "Paris"}))
    stub.when_user(contains="18C").reply(text("It is 18C and clear in Paris."))
    stub.otherwise().reply(text("I'm not sure."))

    messages = [{"role": "user", "content": "what's the weather in Paris?"}]

    for _ in range(5):  # bounded loop, like a real agent
        resp = stub.messages.create(model="claude-opus-4-8", messages=messages)
        messages.append({"role": "assistant", "content": resp.content})
        block = resp.content[0]
        if resp.stop_reason == "tool_use" and block.type == "tool_use":
            log.append(f"call: {block.name}({block.input.to_dict()})")
            result = get_weather(**block.input.to_dict())
            messages.append(
                {
                    "role": "user",
                    "content": [
                        {"type": "tool_result", "tool_use_id": block.id, "content": result}
                    ],
                }
            )
        else:
            log.append(f"final: {block.text}")
            break
    return log


def selftest() -> int:
    print("canned selftest")
    print("=" * 60)

    # 1. response is shaped like the Messages API, dual dict/attr access
    stub = Stub()
    r = stub.when_user(contains="hi").reply(text("hello"))
    resp = stub.messages.create(messages=[{"role": "user", "content": "hi there"}])
    _check(resp.type == "message", "type should be message")
    _check(resp.role == "assistant", "role should be assistant")
    _check(resp.content[0].text == "hello", "attr access on content")
    _check(resp["content"][0]["type"] == "text", "dict access on content")
    _check(resp.stop_reason == "end_turn", "text -> end_turn")
    _check(resp.usage.input_tokens == 2, "input token estimate")
    print("  [ok] response shape + dual dict/attribute access")

    # 2. tool_use sets stop_reason and carries an id
    stub = Stub()
    stub.when_user(contains="search").reply(tool_use("web_search", {"q": "cats"}))
    resp = stub.messages.create(messages=[{"role": "user", "content": "search cats"}])
    _check(resp.stop_reason == "tool_use", "tool_use -> tool_use stop reason")
    _check(resp.content[0].name == "web_search", "tool name")
    _check(resp.content[0].input.q == "cats", "tool input")
    _check(resp.content[0].id.startswith("toolu_"), "tool_use id generated")
    print("  [ok] tool_use blocks + stop_reason")

    # 3. matcher precedence + regex + fallback
    stub = Stub()
    stub.when_user(matches=r"\d{4}").reply(text("has-digits"))
    stub.when_user(contains="hello", ignore_case=True).reply(text("greeting"))
    stub.otherwise().reply(text("fallback"))
    _check(
        stub.create(messages=[{"role": "user", "content": "code 1234"}]).content[0].text
        == "has-digits",
        "regex matcher",
    )
    _check(
        stub.create(messages=[{"role": "user", "content": "HELLO"}]).content[0].text
        == "greeting",
        "ignore_case contains",
    )
    _check(
        stub.create(messages=[{"role": "user", "content": "xyz"}]).content[0].text
        == "fallback",
        "otherwise fallback",
    )
    print("  [ok] regex / contains / ignore_case / otherwise")

    # 4. no match without fallback raises clearly
    stub = Stub()
    stub.when_user(contains="never").reply(text("x"))
    try:
        stub.create(messages=[{"role": "user", "content": "abc"}])
        _check(False, "should have raised NoMatchingResponse")
    except NoMatchingResponse as e:
        _check("no rule matched" in str(e), "helpful error text")
    print("  [ok] NoMatchingResponse when nothing matches")

    # 5. script mode: ordered responses, ignores request
    stub = Stub()
    stub.script(tool_use("a", {}), text("first"), text("second"))
    _check(stub.create(messages=[]).content[0].name == "a", "script #1")
    _check(stub.create(messages=[]).content[0].text == "first", "script #2")
    _check(stub.create(messages=[]).content[0].text == "second", "script #3")
    try:
        stub.create(messages=[])
        _check(False, "exhausted script should raise")
    except NoMatchingResponse:
        pass
    print("  [ok] script() ordered playback + exhaustion error")

    # 6. simulate an API error
    stub = Stub()
    stub.when_user(contains="boom").raises(RuntimeError("overloaded_error"))
    try:
        stub.create(messages=[{"role": "user", "content": "boom"}])
        _check(False, "should raise injected error")
    except RuntimeError as e:
        _check("overloaded" in str(e), "injected error propagates")
    print("  [ok] raises() injects errors")

    # 7. call recording + assertions
    stub = Stub()
    stub.otherwise().reply(text("ok"))
    stub.create(model="m1", messages=[{"role": "user", "content": "one"}])
    stub.create(model="m2", messages=[{"role": "user", "content": "two"}])
    stub.assert_call_count(2)
    _check(stub.last_request().model == "m2", "last_request")
    _check(stub.call_count == 2, "call_count")
    print("  [ok] call recording + assertions")

    # 8. end-to-end agent loop with a real local tool
    log = _run_agent_demo()
    _check(log == ["call: get_weather({'city': 'Paris'})", "final: It is 18C and clear in Paris."], f"agent loop: {log}")
    print("  [ok] full agent tool-use loop")
    print("       " + " -> ".join(log))

    print("=" * 60)
    print("PASS — all checks green, no API key, no network.")
    return 0


def main(argv: list[str]) -> int:
    if len(argv) >= 1 and argv[0] in ("selftest", "test", "demo"):
        return selftest()
    print("usage: python -m canned selftest")
    return 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
