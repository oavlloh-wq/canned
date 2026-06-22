"""canned — a deterministic, offline test double for the Anthropic Messages API.

Test your agent loops (tool calls included) with no API key, no network, and
fully reproducible responses.

    from canned import Stub, text, tool_use

    stub = Stub(model="claude-opus-4-8")
    stub.when_user(contains="weather").reply(tool_use("get_weather", {"city": "Paris"}))
    stub.otherwise().reply(text("I don't know."))

    # `stub` quacks like an Anthropic client: pass it straight into your code.
    resp = stub.messages.create(
        model="claude-opus-4-8",
        messages=[{"role": "user", "content": "what's the weather?"}],
    )
    resp.content[0].type   # -> "tool_use"
    resp.content[0].name   # -> "get_weather"
    resp.stop_reason       # -> "tool_use"
"""

from __future__ import annotations

import itertools
import re
from typing import Any, Callable, Iterable

__version__ = "0.1.0"
__all__ = [
    "Stub",
    "text",
    "tool_use",
    "Box",
    "NoMatchingResponse",
]

_ID_COUNTER = itertools.count(1)


# --------------------------------------------------------------------------- #
# Attribute/dict access wrapper so responses behave like the real SDK objects
# (`resp.content[0].text`) *and* like plain dicts (`resp["content"]`).
# --------------------------------------------------------------------------- #
class Box:
    """A dict that also supports attribute access, recursively."""

    __slots__ = ("_d",)

    def __init__(self, d: dict):
        object.__setattr__(self, "_d", d)

    @staticmethod
    def _wrap(v: Any) -> Any:
        if isinstance(v, Box):
            return v
        if isinstance(v, dict):
            return Box(v)
        if isinstance(v, list):
            return [Box._wrap(x) for x in v]
        return v

    def __getattr__(self, name: str) -> Any:
        d = object.__getattribute__(self, "_d")
        if name in d:
            return Box._wrap(d[name])
        raise AttributeError(name)

    def __getitem__(self, key: str) -> Any:
        return Box._wrap(object.__getattribute__(self, "_d")[key])

    def __contains__(self, key: str) -> bool:
        return key in object.__getattribute__(self, "_d")

    def get(self, key: str, default: Any = None) -> Any:
        d = object.__getattribute__(self, "_d")
        return Box._wrap(d[key]) if key in d else default

    def to_dict(self) -> dict:
        return object.__getattribute__(self, "_d")

    def __iter__(self):
        return iter(object.__getattribute__(self, "_d"))

    def __eq__(self, other: Any) -> bool:
        if isinstance(other, Box):
            return self.to_dict() == other.to_dict()
        if isinstance(other, dict):
            return self.to_dict() == other
        return NotImplemented

    def __repr__(self) -> str:
        return f"Box({object.__getattribute__(self, '_d')!r})"


# --------------------------------------------------------------------------- #
# Content-block builders
# --------------------------------------------------------------------------- #
def text(value: str) -> dict:
    """A `text` content block."""
    return {"type": "text", "text": value}


def tool_use(name: str, input: dict | None = None, *, id: str | None = None) -> dict:
    """A `tool_use` content block (a function/tool call)."""
    return {
        "type": "tool_use",
        "id": id or f"toolu_{next(_ID_COUNTER):08d}",
        "name": name,
        "input": dict(input or {}),
    }


def _coerce_blocks(blocks: Iterable[Any]) -> list[dict]:
    out: list[dict] = []
    for b in blocks:
        if isinstance(b, str):
            out.append(text(b))
        elif isinstance(b, Box):
            out.append(b.to_dict())
        elif isinstance(b, dict):
            out.append(b)
        else:
            raise TypeError(f"unsupported content block: {b!r}")
    return out


# crude token estimate: ~1 token per whitespace-delimited word. Documented as
# approximate — it exists so usage-based assertions don't crash, not for billing.
def _estimate_tokens(s: str) -> int:
    return len(s.split())


def _text_of(messages: list[dict] | None) -> str:
    """Concatenate all text from the last user message."""
    if not messages:
        return ""
    for m in reversed(messages):
        if m.get("role") != "user":
            continue
        c = m.get("content")
        if isinstance(c, str):
            return c
        if isinstance(c, list):
            parts = []
            for block in c:
                if isinstance(block, dict):
                    if block.get("type") == "text":
                        parts.append(block.get("text", ""))
                    elif block.get("type") == "tool_result":
                        rc = block.get("content")
                        if isinstance(rc, str):
                            parts.append(rc)
                        elif isinstance(rc, list):
                            parts.extend(
                                x.get("text", "")
                                for x in rc
                                if isinstance(x, dict) and x.get("type") == "text"
                            )
            return "\n".join(parts)
    return ""


# --------------------------------------------------------------------------- #
# Matchers / rules
# --------------------------------------------------------------------------- #
class NoMatchingResponse(Exception):
    """Raised when no rule matches a request and no fallback is configured."""


class _Rule:
    def __init__(self, predicate: Callable[[dict], bool], label: str):
        self.predicate = predicate
        self.label = label
        self.blocks: list[dict] | None = None
        self._error: Exception | None = None

    def reply(self, *blocks: Any) -> "_Rule":
        """Set the response content for this rule. Strings become text blocks."""
        self.blocks = _coerce_blocks(blocks)
        return self

    def raises(self, exc: Exception) -> "_Rule":
        """Make this rule raise an exception (simulate an API error)."""
        self._error = exc
        return self

    def matches(self, request: dict) -> bool:
        return self.predicate(request)


def _user_predicate(
    contains: str | None,
    matches: str | None,
    equals: str | None,
    flags: int,
) -> Callable[[dict], bool]:
    rx = re.compile(matches, flags) if matches is not None else None
    fold = bool(flags & re.IGNORECASE)

    def pred(request: dict) -> bool:
        body = _text_of(request.get("messages"))
        hay = body.lower() if fold else body
        if contains is not None and (contains.lower() if fold else contains) not in hay:
            return False
        if equals is not None:
            a, b = body.strip(), equals.strip()
            if fold:
                a, b = a.lower(), b.lower()
            if a != b:
                return False
        if rx is not None and not rx.search(body):
            return False
        return True

    return pred


# --------------------------------------------------------------------------- #
# The Stub
# --------------------------------------------------------------------------- #
class _MessagesProxy:
    """Mimics `client.messages` so a Stub can be dropped in as an Anthropic client."""

    def __init__(self, stub: "Stub"):
        self._stub = stub

    def create(self, **kwargs: Any) -> Box:
        return self._stub._create(**kwargs)


class Stub:
    """A deterministic stand-in for an Anthropic Messages client.

    Two ways to drive it:

    * **Rules** — ``when_user(...)``/``when(...)`` match against the request and
      return a fixed response. Good for behaviour-driven tests.
    * **Script** — ``script(resp1, resp2, ...)`` returns responses in order on
      successive calls, ignoring the request. Good for multi-turn agent loops.

    Every call is recorded in ``stub.calls`` for assertions.
    """

    def __init__(self, model: str = "claude-opus-4-8"):
        self.default_model = model
        self._rules: list[_Rule] = []
        self._fallback: _Rule | None = None
        self._script: list[dict | _Rule] | None = None
        self._script_pos = 0
        self.calls: list[Box] = []
        self.messages = _MessagesProxy(self)

    # -- rule builders ----------------------------------------------------- #
    def when_user(
        self,
        *,
        contains: str | None = None,
        matches: str | None = None,
        equals: str | None = None,
        ignore_case: bool = False,
    ) -> _Rule:
        """Match on the text of the last user message."""
        flags = re.IGNORECASE if ignore_case else 0
        rule = _Rule(
            _user_predicate(contains, matches, equals, flags),
            f"when_user(contains={contains!r}, matches={matches!r}, equals={equals!r})",
        )
        self._rules.append(rule)
        return rule

    def when(self, predicate: Callable[[dict], bool], *, label: str = "when(<fn>)") -> _Rule:
        """Match on an arbitrary predicate over the raw request dict."""
        rule = _Rule(predicate, label)
        self._rules.append(rule)
        return rule

    def otherwise(self) -> _Rule:
        """Fallback rule used when nothing else matches."""
        self._fallback = _Rule(lambda req: True, "otherwise()")
        return self._fallback

    def script(self, *responses: Any) -> "Stub":
        """Queue responses to return in order, one per call, ignoring the request.

        Each item may be a content block (``text(...)``/``tool_use(...)``), a
        string, a list of blocks, or a ``_Rule`` (e.g. ``Stub().reply_only(...)``).
        """
        self._script = list(responses)
        self._script_pos = 0
        return self

    # -- core -------------------------------------------------------------- #
    def _build_response(self, blocks: list[dict], model: str, in_tokens: int) -> Box:
        out_tokens = sum(
            _estimate_tokens(b.get("text", "")) + (3 if b.get("type") == "tool_use" else 0)
            for b in blocks
        )
        has_tool = any(b.get("type") == "tool_use" for b in blocks)
        return Box(
            {
                "id": f"msg_{next(_ID_COUNTER):08d}",
                "type": "message",
                "role": "assistant",
                "model": model,
                "content": blocks,
                "stop_reason": "tool_use" if has_tool else "end_turn",
                "stop_sequence": None,
                "usage": {
                    "input_tokens": in_tokens,
                    "output_tokens": max(out_tokens, 1),
                },
            }
        )

    def _resolve_script_item(self, item: Any) -> list[dict]:
        if isinstance(item, _Rule):
            if item.blocks is None:
                raise ValueError("scripted rule has no reply()")
            return item.blocks
        if isinstance(item, list):
            return _coerce_blocks(item)
        return _coerce_blocks([item])

    def _create(self, **kwargs: Any) -> Box:
        request = dict(kwargs)
        model = request.get("model", self.default_model)
        in_tokens = _estimate_tokens(_text_of(request.get("messages")))
        self.calls.append(Box(request))

        # Script mode wins if configured.
        if self._script is not None:
            if self._script_pos >= len(self._script):
                raise NoMatchingResponse(
                    f"script exhausted after {len(self._script)} response(s); "
                    f"call #{self._script_pos + 1} has no scripted reply"
                )
            item = self._script[self._script_pos]
            self._script_pos += 1
            if isinstance(item, _Rule) and item._error is not None:
                raise item._error
            return self._build_response(self._resolve_script_item(item), model, in_tokens)

        # Rule matching.
        for rule in self._rules:
            if rule.matches(request):
                if rule._error is not None:
                    raise rule._error
                if rule.blocks is None:
                    raise ValueError(f"rule {rule.label} matched but has no reply()")
                return self._build_response(rule.blocks, model, in_tokens)

        if self._fallback is not None:
            if self._fallback._error is not None:
                raise self._fallback._error
            if self._fallback.blocks is None:
                raise ValueError("otherwise() has no reply()")
            return self._build_response(self._fallback.blocks, model, in_tokens)

        raise NoMatchingResponse(
            "no rule matched this request and no otherwise() fallback was set. "
            f"last user text: {_text_of(request.get('messages'))!r}"
        )

    # convenience alias so `stub.create(...)` works too
    def create(self, **kwargs: Any) -> Box:
        return self._create(**kwargs)

    # -- assertion helpers ------------------------------------------------- #
    @property
    def call_count(self) -> int:
        return len(self.calls)

    def last_request(self) -> Box:
        if not self.calls:
            raise AssertionError("no calls were made")
        return self.calls[-1]

    def assert_called(self) -> None:
        if not self.calls:
            raise AssertionError("expected at least one call, got none")

    def assert_call_count(self, n: int) -> None:
        if len(self.calls) != n:
            raise AssertionError(f"expected {n} call(s), got {len(self.calls)}")

    def reset(self) -> None:
        """Clear recorded calls and rewind the script."""
        self.calls.clear()
        self._script_pos = 0
