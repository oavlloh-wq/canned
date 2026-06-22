# canned

[![PyPI](https://img.shields.io/badge/pypi-canned-blue.svg)](https://pypi.org/project/canned/)
[![Python](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)
[![Dependencies](https://img.shields.io/badge/dependencies-0-brightgreen.svg)](pyproject.toml)
[![Tests](https://img.shields.io/badge/selftest-passing-brightgreen.svg)](#run-the-selftest)

**A deterministic, offline test double for the Anthropic Messages API.**

Testing an agent loop usually means one of two bad options: hit the real API
(costs money, needs a key, flaky, non-deterministic) or hand-roll a brittle mock
that mimics the response shape — including `tool_use` blocks, `stop_reason`, and
objects that support `resp.content[0].text`.

`canned` is that mock, done right. Script the responses, drop the stub in where
your code expects an Anthropic client, and assert on what your agent did. **Zero
dependencies. No API key. No network.**

```text
$ python -m canned selftest
canned selftest
============================================================
  [ok] response shape + dual dict/attribute access
  [ok] tool_use blocks + stop_reason
  [ok] regex / contains / ignore_case / otherwise
  [ok] NoMatchingResponse when nothing matches
  [ok] script() ordered playback + exhaustion error
  [ok] raises() injects errors
  [ok] call recording + assertions
  [ok] full agent tool-use loop
       call: get_weather({'city': 'Paris'}) -> final: It is 18C and clear in Paris.
============================================================
PASS — all checks green, no API key, no network.
```

## Why

- **Drop-in client.** A `Stub` exposes `.messages.create(...)`, so you pass it
  straight into code that takes an Anthropic client — no monkeypatching needed.
- **Real response shape.** Returns objects you can read as `resp.content[0].text`
  *and* as `resp["content"][0]["text"]`, with `stop_reason`, `usage`, `id`, etc.
- **Tool calls are first class.** `tool_use(...)` builds a proper tool-call block
  and flips `stop_reason` to `"tool_use"` automatically.
- **Deterministic.** Match on the request, or script ordered replies for
  multi-turn loops. Same input, same output, every run.
- **Tiny.** One file, standard library only.

## Install

```bash
pip install canned
```

Or just vendor the single `canned/` package — it has no dependencies.

## Usage

### Behaviour-driven: match on the request

```python
from canned import Stub, text, tool_use

stub = Stub(model="claude-opus-4-8")
stub.when_user(contains="weather").reply(tool_use("get_weather", {"city": "Paris"}))
stub.when_user(matches=r"\d+C").reply(text("Looks warm."))
stub.otherwise().reply(text("I don't know."))

resp = stub.messages.create(
    model="claude-opus-4-8",
    messages=[{"role": "user", "content": "what's the weather?"}],
)
resp.content[0].type    # "tool_use"
resp.content[0].name    # "get_weather"
resp.content[0].input.city  # "Paris"
resp.stop_reason        # "tool_use"
```

### Scripted: ordered replies for a multi-turn loop

```python
stub = Stub().script(
    tool_use("search", {"q": "python"}),  # call 1 -> tool call
    text("Here's what I found."),         # call 2 -> final answer
)
```

Each `create()` returns the next scripted response, ignoring the request.
Running past the end raises `NoMatchingResponse` so a runaway loop fails loudly.

### Drop it into code under test

```python
def my_agent(client):
    resp = client.messages.create(
        model="claude-opus-4-8",
        messages=[{"role": "user", "content": "say hi"}],
    )
    return resp.content[0].text

stub = Stub()
stub.otherwise().reply(text("hi!"))
assert my_agent(stub) == "hi!"      # no API, no key, no network
```

### Simulate API errors

```python
import anthropic  # or any exception type you handle

stub = Stub()
stub.when_user(contains="boom").raises(RuntimeError("overloaded_error"))
# now you can test your retry / backoff path deterministically
```

### Assert on what happened

```python
stub.assert_called()
stub.assert_call_count(2)
stub.last_request().model          # "claude-opus-4-8"
stub.calls                         # every request, recorded
stub.reset()                       # clear calls + rewind the script
```

## API at a glance

| Thing | What it does |
|---|---|
| `Stub(model=...)` | The test double. Has `.messages.create(**kw)` and `.create(**kw)`. |
| `stub.when_user(contains=, matches=, equals=, ignore_case=)` | Rule matched against the last user message. Returns a rule. |
| `stub.when(predicate, label=)` | Rule matched by an arbitrary function over the raw request. |
| `stub.otherwise()` | Fallback rule when nothing else matches. |
| `rule.reply(*blocks)` | Set the response (strings become text blocks). |
| `rule.raises(exc)` | Make the rule raise instead of replying. |
| `stub.script(*responses)` | Return responses in order, one per call. |
| `text(s)` / `tool_use(name, input, id=)` | Content-block builders. |
| `stub.calls`, `stub.call_count`, `stub.last_request()` | Recorded requests. |
| `stub.assert_called()`, `stub.assert_call_count(n)`, `stub.reset()` | Assertions / cleanup. |

`usage` token counts are a rough word-count estimate — they exist so
usage-based code paths don't crash, not for billing accuracy.

## Run the selftest

```bash
git clone https://github.com/oavlloh-wq/canned
cd canned
python -m canned selftest      # offline, no key, no network
```

There's also an illustrative `pytest` suite in `tests/`.

## License

MIT — see [LICENSE](LICENSE).
