"""LiteLLM guardrail: mask what goes to the model, restore what comes back.

    guardrails:
      - guardrail_name: personal-data-mask
        litellm_params:
          guardrail: ach_masker.litellm_guardrail.Guardrail
          mode: [pre_call, post_call]
          default_on: true
          templates: [es, common]

`teams` on the entry that masks limits it to callers whose key belongs to one of
those LiteLLM team ids; without it, every caller is masked.

Or as two entries with one mode each, `pre_call` with the templates and `post_call`
without: every entry in a LiteLLM process shares the tokens of a request.

A request with something masked gets a note at the end of its system prompt that
tells the model what the tokens are.

Thinking blocks are signed by the model, so they pass untouched in both directions.
"""

import json
import time
from collections.abc import Callable

from litellm.integrations.custom_guardrail import CustomGuardrail
from litellm.types.guardrails import GuardrailEventHooks
from litellm.types.utils import ModelResponse, ModelResponseStream

from .engine import SESSIONS, Restorer, Session
from .templates import load

_DELTA_FIELDS = {"text_delta": "text", "input_json_delta": "partial_json"}
_TEXT_PARTS = {"input_text", "output_text", "text"}
_RESPONSES = ("responses", "aresponses")


def _json_escaped(value: str) -> str:
    return json.dumps(value)[1:-1]


def _dumps(event: dict) -> bytes:
    return json.dumps(event, ensure_ascii=False, separators=(",", ":")).encode()


def _deep(node, rewrite: Callable[[str], str]):
    if isinstance(node, str):
        return rewrite(node)
    if isinstance(node, list):
        return [_deep(item, rewrite) for item in node]
    if isinstance(node, dict):
        return {key: _deep(value, rewrite) for key, value in node.items()}
    return node


def _content(node, rewrite: Callable[[str], str]):
    """A message content with its text, tool inputs and tool results rewritten."""
    if isinstance(node, str):
        return rewrite(node)
    if isinstance(node, list):
        return [_content(item, rewrite) for item in node]
    if isinstance(node, dict):
        kind = node.get("type")
        if kind == "text":
            return {**node, "text": rewrite(node["text"])}
        if kind == "tool_result":
            return {**node, "content": _content(node.get("content"), rewrite)}
        if kind == "tool_use":
            return {**node, "input": _deep(node.get("input"), rewrite)}
    return node


def _with_note(prompt, note: str):
    """A system prompt, a string or a list of text parts, with the note at its end."""
    if isinstance(prompt, list):
        return [*prompt, {"type": "text", "text": note}]
    return f"{prompt}\n\n{note}" if prompt else note


def _tell_model(data: dict, call_type: str, note: str) -> None:
    """Ends the system prompt with the note, in the field the route keeps it in."""
    messages = data.get("messages") or []
    if call_type in _RESPONSES:
        data["instructions"] = _with_note(data.get("instructions"), note)
    elif call_type == "anthropic_messages":
        data["system"] = _with_note(data.get("system"), note)
    elif messages and messages[0].get("role") in ("system", "developer"):
        messages[0]["content"] = _with_note(messages[0].get("content"), note)
    else:
        data["messages"] = [{"role": "system", "content": note}, *messages]


def _get(node, key: str):
    return node.get(key) if isinstance(node, dict) else getattr(node, key, None)


def _set(node, key: str, value) -> None:
    if isinstance(node, dict):
        node[key] = value
    else:
        setattr(node, key, value)


def _rewrite(node, key: str, rewrite: Callable[[str], str]) -> None:
    if isinstance(value := _get(node, key), str):
        _set(node, key, rewrite(value))


def _rewrite_item(item, plain: Callable[[str], str], in_json: Callable[[str], str]) -> None:
    """Rewrites in place the text, tool call and tool result of a Responses API item.

    Reasoning items and media parts stay as they are.
    """
    for key in ("content", "output", "input"):
        _rewrite(item, key, plain)
        parts = _get(item, key)
        for part in parts if isinstance(parts, list) else []:
            if _get(part, "type") in _TEXT_PARTS:
                _rewrite(part, "text", plain)
    _rewrite(item, "arguments", in_json)


def _restore_responses_event(event, session: Session, restorers: dict[object, Restorer]) -> None:
    kind = str(getattr(_get(event, "type"), "value", _get(event, "type")))
    in_json = lambda text: session.restore(text, _json_escaped)  # noqa: E731
    if kind.endswith(".delta"):
        # ponytail: a token the answer ends in the middle of is dropped from the deltas;
        # the `done` events that follow carry the whole text.
        key = kind, _get(event, "output_index"), _get(event, "content_index")
        escape = _json_escaped if "arguments" in kind else str
        restorer = restorers.setdefault(key, session.restorer(escape))
        _rewrite(event, "delta", restorer.feed)
        return
    _rewrite(event, "text", session.restore)
    _rewrite(event, "input", session.restore)
    _rewrite(event, "arguments", in_json)
    if _get(_get(event, "part"), "type") in _TEXT_PARTS:
        _rewrite(_get(event, "part"), "text", session.restore)
    output = _get(_get(event, "response"), "output")
    for item in [_get(event, "item"), *(output if isinstance(output, list) else [])]:
        if item is not None:
            _rewrite_item(item, session.restore, in_json)


class _AnthropicStream:
    """Restores an Anthropic SSE byte stream, whatever way the bytes are cut."""

    def __init__(self, session: Session) -> None:
        self._session = session
        self._blocks: dict[int, tuple[str, Restorer]] = {}
        self._pending = b""

    def feed(self, chunk: bytes) -> bytes:
        *events, self._pending = (self._pending + chunk).split(b"\n\n")
        return b"".join(self._event(event) + b"\n\n" for event in events)

    def end(self) -> bytes:
        return self._pending

    def _event(self, raw: bytes) -> bytes:
        head, _, payload = raw.partition(b"data:")
        try:
            event = json.loads(payload)
        except ValueError:
            return raw
        if not isinstance(event, dict):
            return raw
        index = event.get("index")
        if event.get("type") == "content_block_delta":
            delta = event["delta"]
            field = _DELTA_FIELDS.get(delta["type"])
            if field is None:
                return raw
            if index not in self._blocks:
                escape = _json_escaped if field == "partial_json" else str
                self._blocks[index] = delta["type"], self._session.restorer(escape)
            delta[field] = self._blocks[index][1].feed(delta[field])
            return head + b"data: " + _dumps(event)
        if event.get("type") == "content_block_stop" and index in self._blocks:
            kind, restorer = self._blocks.pop(index)
            if held := restorer.flush():
                delta = {"type": kind, _DELTA_FIELDS[kind]: held}
                last = {"type": "content_block_delta", "index": index, "delta": delta}
                return b"event: content_block_delta\ndata: " + _dumps(last) + b"\n\n" + raw
        return raw


def _restore_openai_chunk(
    chunk: ModelResponseStream, session: Session, restorers: dict[object, Restorer]
) -> None:
    for choice in chunk.choices:
        delta = choice.delta
        if delta.content is not None or choice.finish_reason:
            restorer = restorers.setdefault(choice.index, session.restorer())
            text = restorer.feed(delta.content or "")
            if choice.finish_reason:
                text += restorer.flush()
            if text or delta.content is not None:
                delta.content = text
        for call in delta.tool_calls or []:
            if call.function and call.function.arguments:
                restorer = restorers.setdefault(
                    (choice.index, call.index), session.restorer(_json_escaped)
                )
                call.function.arguments = restorer.feed(call.function.arguments)


class Guardrail(CustomGuardrail):
    def __init__(self, templates: list[str] = (), teams: list[str] = (), **kwargs) -> None:
        modes = kwargs.get("event_hook") or []
        if "pre_call" in ([modes] if isinstance(modes, str) else modes) and not templates:
            raise ValueError("ach-masker: an entry with mode pre_call needs `templates`")
        super().__init__(**kwargs)
        self._detectors = load(templates)
        self._teams = frozenset(teams)

    async def async_pre_call_hook(self, user_api_key_dict, cache, data, call_type):
        if self._teams and user_api_key_dict.team_id not in self._teams:
            return data
        start = time.time()
        session = Session(self._detectors)
        if "system" in data:
            data["system"] = _content(data["system"], session.mask)
        for message in data.get("messages") or []:
            if "content" in message:
                message["content"] = _content(message["content"], session.mask)
            for call in message.get("tool_calls") or []:
                # ponytail: masks the JSON text as it is; parse it if a value ever needs escapes.
                call["function"]["arguments"] = session.mask(call["function"]["arguments"])
        if call_type in _RESPONSES:
            _rewrite(data, "instructions", session.mask)
            _rewrite(data, "input", session.mask)
            items = data.get("input")
            for item in items if isinstance(items, list) else []:
                _rewrite_item(item, session.mask, session.mask)
        if session.originals:
            SESSIONS[data["litellm_call_id"]] = session
            _tell_model(data, call_type, session.note())
        end = time.time()
        # What LiteLLM logs of this run: how many values of each type, never the values.
        self.add_standard_logging_guardrail_information_to_request_data(
            guardrail_json_response=dict(session.counts),
            request_data=data,
            guardrail_status="success",
            start_time=start,
            end_time=end,
            duration=end - start,
            masked_entity_count=dict(session.counts),
            event_type=GuardrailEventHooks.pre_call,
        )
        return data

    async def async_post_call_failure_hook(self, request_data, *args, **kwargs):
        SESSIONS.pop(request_data.get("litellm_call_id"), None)

    async def async_post_call_success_hook(self, data, user_api_key_dict, response):
        session = SESSIONS.pop(data.get("litellm_call_id"), None)
        if session is None:
            return response
        if isinstance(response, ModelResponse):
            for choice in response.choices:
                message = choice.message
                if message.content:
                    message.content = session.restore(message.content)
                for call in message.tool_calls or []:
                    call.function.arguments = session.restore(
                        call.function.arguments, _json_escaped
                    )
        elif isinstance(response, dict) and "content" in response:
            response["content"] = _content(response["content"], session.restore)
        else:
            output = _get(response, "output")
            for item in output if isinstance(output, list) else []:
                _rewrite_item(item, session.restore, lambda t: session.restore(t, _json_escaped))
        return response

    async def async_post_call_streaming_iterator_hook(
        self, user_api_key_dict, response, request_data
    ):
        session = SESSIONS.pop(request_data.get("litellm_call_id"), None)
        if session is None:
            async for chunk in response:
                yield chunk
            return
        anthropic = _AnthropicStream(session)
        restorers: dict[object, Restorer] = {}
        async for chunk in response:
            if isinstance(chunk, bytes):
                if restored := anthropic.feed(chunk):
                    yield restored
                continue
            if isinstance(chunk, ModelResponseStream):
                _restore_openai_chunk(chunk, session, restorers)
            else:
                _restore_responses_event(chunk, session, restorers)
            yield chunk
        if rest := anthropic.end():
            yield rest
