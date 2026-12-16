"""A real LiteLLM proxy with the guardrail, in front of a fake model that answers with the tokens it got."""

import json
import os
import shutil
import socket
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import httpx
import pytest

import ach_masker
from ach_masker.engine import SESSIONS, TOKEN

DNI, IBAN, PHONE = "12345678Z", "ES91 2100 0418 4502 0005 1332", "+34 612 345 678"
PROMPT = f"Redacta la carta para {PHONE}, DNI {DNI}, cuenta {IBAN}."
SYSTEM = f"Firma siempre como {PHONE}."
RECEIVED: list[str] = []
KEY = "sk-test"  # a fixture value: the proxy only talks to the fake model


def pieces(text: str, size: int = 5) -> list[str]:
    return [text[i : i + size] for i in range(0, len(text), size)]


class FakeModel(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_POST(self):
        raw = self.rfile.read(int(self.headers["content-length"])).decode()
        RECEIVED.append(raw)
        body = json.loads(raw)
        text = "Carta para " + ", ".join(sorted(set(TOKEN.findall(raw)))) + ". Fin"
        tool = {"path": "carta.txt", "content": text}
        anthropic = self.path.endswith("/messages")
        if self.path.endswith("/responses"):
            events = self.responses_events(text, tool)
            if body.get("stream"):
                self.reply("text/event-stream", "".join(events).encode())
            else:
                self.reply("application/json", json.dumps(self.responses_body(text, tool)).encode())
        elif body.get("stream"):
            events = self.anthropic_events(text, tool) if anthropic else self.openai_events(text, tool)
            self.reply("text/event-stream", "".join(events).encode())
        elif anthropic:
            self.reply(
                "application/json",
                json.dumps(
                    {
                        "id": "msg_1",
                        "type": "message",
                        "role": "assistant",
                        "model": "claude-fake",
                        "content": [
                            {"type": "text", "text": text},
                            {"type": "tool_use", "id": "toolu_1", "name": "write", "input": tool},
                        ],
                        "stop_reason": "tool_use",
                        "stop_sequence": None,
                        "usage": {"input_tokens": 1, "output_tokens": 1},
                    }
                ).encode(),
            )
        else:
            call = {
                "id": "call_1",
                "type": "function",
                "function": {"name": "write", "arguments": json.dumps(tool)},
            }
            self.reply(
                "application/json",
                json.dumps(
                    {
                        "id": "c1",
                        "object": "chat.completion",
                        "created": 0,
                        "model": "gpt-fake",
                        "choices": [
                            {
                                "index": 0,
                                "message": {"role": "assistant", "content": text, "tool_calls": [call]},
                                "finish_reason": "tool_calls",
                            }
                        ],
                        "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
                    }
                ).encode(),
            )

    def reply(self, content_type: str, body: bytes):
        self.send_response(200)
        self.send_header("content-type", content_type)
        self.send_header("content-length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    @staticmethod
    def anthropic_events(text: str, tool: dict) -> list[str]:
        def event(kind: str, **fields) -> str:
            return f"event: {kind}\ndata: {json.dumps({'type': kind, **fields})}\n\n"

        message = {
            "id": "msg_1",
            "type": "message",
            "role": "assistant",
            "model": "claude-fake",
            "content": [],
            "stop_reason": None,
            "stop_sequence": None,
            "usage": {"input_tokens": 1, "output_tokens": 1},
        }
        tool_block = {"type": "tool_use", "id": "toolu_1", "name": "write", "input": {}}
        return [
            event("message_start", message=message),
            event("content_block_start", index=0, content_block={"type": "text", "text": ""}),
            *(
                event("content_block_delta", index=0, delta={"type": "text_delta", "text": p})
                for p in pieces(text)
            ),
            event("content_block_stop", index=0),
            event("content_block_start", index=1, content_block=tool_block),
            *(
                event("content_block_delta", index=1, delta={"type": "input_json_delta", "partial_json": p})
                for p in pieces(json.dumps(tool))
            ),
            event("content_block_stop", index=1),
            event("message_delta", delta={"stop_reason": "tool_use", "stop_sequence": None}, usage={"output_tokens": 1}),
            event("message_stop"),
        ]

    @staticmethod
    def responses_body(text: str, tool: dict) -> dict:
        message = {
            "type": "message",
            "id": "msg_1",
            "status": "completed",
            "role": "assistant",
            "content": [{"type": "output_text", "text": text, "annotations": []}],
        }
        call = {
            "type": "function_call",
            "id": "fc_1",
            "call_id": "call_1",
            "name": "write",
            "arguments": json.dumps(tool),
            "status": "completed",
        }
        return {
            "id": "resp_1",
            "object": "response",
            "created_at": 0,
            "status": "completed",
            "model": "gpt-fake",
            "output": [message, call],
            "parallel_tool_calls": True,
            "tool_choice": "auto",
            "tools": [],
            "usage": {"input_tokens": 1, "output_tokens": 1, "total_tokens": 2},
        }

    @classmethod
    def responses_events(cls, text: str, tool: dict) -> list[str]:
        numbers = iter(range(10_000))

        def event(kind: str, **fields) -> str:
            body = {"type": kind, "sequence_number": next(numbers), **fields}
            return f"event: {kind}\ndata: {json.dumps(body)}\n\n"

        done = cls.responses_body(text, tool)
        message, call = done["output"]
        part = message["content"][0]
        at = {"item_id": "msg_1", "output_index": 0, "content_index": 0}
        return [
            event("response.created", response={**done, "status": "in_progress", "output": []}),
            event("response.output_item.added", output_index=0, item={**message, "content": []}),
            event("response.content_part.added", **at, part={**part, "text": ""}),
            *(event("response.output_text.delta", **at, delta=p) for p in pieces(text)),
            event("response.output_text.done", **at, text=text),
            event("response.content_part.done", **at, part=part),
            event("response.output_item.done", output_index=0, item=message),
            event("response.output_item.added", output_index=1, item={**call, "arguments": ""}),
            *(
                event("response.function_call_arguments.delta", item_id="fc_1", output_index=1, delta=p)
                for p in pieces(call["arguments"])
            ),
            event("response.function_call_arguments.done", item_id="fc_1", output_index=1, arguments=call["arguments"]),
            event("response.output_item.done", output_index=1, item=call),
            event("response.completed", response=done),
        ]

    @staticmethod
    def openai_events(text: str, tool: dict) -> list[str]:
        def chunk(delta: dict, finish: str | None = None) -> str:
            body = {
                "id": "c1",
                "object": "chat.completion.chunk",
                "created": 0,
                "model": "gpt-fake",
                "choices": [{"index": 0, "delta": delta, "finish_reason": finish}],
            }
            return f"data: {json.dumps(body)}\n\n"

        def arguments(part: str) -> dict:
            return {"tool_calls": [{"index": 0, "function": {"arguments": part}}]}

        first_call = {"index": 0, "id": "call_1", "type": "function", "function": {"name": "write", "arguments": ""}}
        return [
            chunk({"role": "assistant", "content": ""}),
            *(chunk({"content": p}) for p in pieces(text)),
            chunk({"tool_calls": [first_call]}),
            *(chunk(arguments(p)) for p in pieces(json.dumps(tool))),
            chunk({}, "tool_calls"),
            "data: [DONE]\n\n",
        ]


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


LOGGED: list[Path] = []
LOGGER = """
import json
from pathlib import Path
from litellm.integrations.custom_logger import CustomLogger

class Logged(CustomLogger):
    async def async_log_success_event(self, kwargs, response_obj, start_time, end_time):
        runs = (kwargs.get("standard_logging_object") or {}).get("guardrail_information")
        with Path(__file__).with_name("logged.jsonl").open("a") as f:
            f.write(json.dumps({"call": kwargs["litellm_call_id"], "runs": runs}, default=str) + "\\n")

instance = Logged()
"""
ONE_ENTRY = """
  - guardrail_name: personal-data-mask
    litellm_params:
      guardrail: ach_masker.litellm_guardrail.Guardrail
      mode: [pre_call, post_call]
      default_on: true
      templates: [es, common]
"""
ONE_MODE_PER_ENTRY = """
  - guardrail_name: personal-data-mask
    litellm_params:
      guardrail: ach_masker.litellm_guardrail.Guardrail
      mode: pre_call
      default_on: true
      templates: [es, common]
  - guardrail_name: personal-data-restore
    litellm_params:
      guardrail: ach_masker.litellm_guardrail.Guardrail
      mode: post_call
      default_on: true
"""


@pytest.fixture(
    scope="module",
    params=[(ONE_ENTRY, False), (ONE_MODE_PER_ENTRY, False), (ONE_MODE_PER_ENTRY, True)],
    ids=["one-entry", "one-mode-per-entry", "package-beside-config"],
)
def proxy(request, tmp_path_factory):
    entries, beside_config = request.param
    model = ThreadingHTTPServer(("127.0.0.1", 0), FakeModel)
    threading.Thread(target=model.serve_forever, daemon=True).start()
    upstream = f"http://127.0.0.1:{model.server_port}"
    config = tmp_path_factory.mktemp("litellm") / "config.yaml"
    config.write_text(
        f"""
model_list:
  - model_name: claude-fake
    litellm_params: {{model: anthropic/claude-fake, api_key: fake, api_base: {upstream}}}
  - model_name: gpt-fake
    litellm_params: {{model: openai/gpt-fake, api_key: fake, api_base: {upstream}/v1}}
litellm_settings:
  callbacks: [logged.instance]
guardrails:{entries}"""
    )
    config.with_name("logged.py").write_text(LOGGER)
    LOGGED[:] = [config.with_name("logged.jsonl")]
    env = {
        **os.environ,
        "LITELLM_MASTER_KEY": KEY,
        "LITELLM_DANGEROUSLY_PERMIT_WEAK_OR_UNSET_MASTER_KEY": "true",
    }
    if beside_config:
        # LiteLLM runs a module it finds beside config.yaml once per guardrail entry.
        shutil.copytree(Path(ach_masker.__file__).parent, config.with_name("ach_masker"))
        env["PYTHONPATH"] = str(config.parent)
    port = free_port()
    log = config.with_name("litellm.log").open("w")
    litellm = Path(sys.executable).with_name("litellm")
    process = subprocess.Popen(
        [litellm, "--config", config, "--port", str(port)],
        stdout=log,
        stderr=subprocess.STDOUT,
        env=env,
    )
    url = f"http://127.0.0.1:{port}"
    try:
        for _ in range(120):
            try:
                if httpx.get(f"{url}/health/liveliness", timeout=2).status_code == 200:
                    break
            except httpx.HTTPError:
                pass
            if process.poll() is not None:
                break
            time.sleep(1)
        else:
            pytest.fail(f"LiteLLM did not start; see {log.name}")
        if process.poll() is not None:
            pytest.fail(f"LiteLLM exited; see {log.name}")
        yield url
    finally:
        process.terminate()
        process.wait(timeout=30)
        model.shutdown()


def ask(url: str, route: str, stream: bool) -> tuple[str, str]:
    """The text and the tool input the client reads."""
    messages = [{"role": "user", "content": PROMPT}]
    if route == "/v1/messages":
        body = {"model": "claude-fake", "max_tokens": 100, "system": SYSTEM, "messages": messages}
    elif route == "/v1/responses":
        body = {"model": "gpt-fake", "instructions": SYSTEM, "input": messages}
    else:
        body = {"model": "gpt-fake", "messages": [{"role": "system", "content": SYSTEM}, *messages]}
    RECEIVED.clear()
    response = httpx.post(
        url + route,
        json={**body, "stream": stream},
        headers={"authorization": f"Bearer {KEY}", "anthropic-version": "2023-06-01"},
        timeout=60,
    )
    assert response.status_code == 200, response.text
    assert not TOKEN.search(response.text)
    if not stream:
        answer = response.json()
        if route == "/v1/responses":
            message, call = answer["output"]
            return message["content"][0]["text"], call["arguments"]
        if route == "/v1/messages":
            text, tool = answer["content"]
            return text["text"], json.dumps(tool["input"])
        message = answer["choices"][0]["message"]
        return message["content"], message["tool_calls"][0]["function"]["arguments"]
    text = tool = ""
    for line in response.text.splitlines():
        if not line.startswith("data: {"):
            continue
        event = json.loads(line[6:])
        if route == "/v1/responses":
            if event["type"] == "response.output_text.delta":
                text += event["delta"]
            elif event["type"] == "response.function_call_arguments.delta":
                tool += event["delta"]
            elif event["type"] == "response.completed":
                message, call = event["response"]["output"]
                assert (message["content"][0]["text"], call["arguments"]) == (text, tool)
        elif route == "/v1/messages":
            delta = event.get("delta", {})
            text += delta.get("text", "")
            tool += delta.get("partial_json", "")
        else:
            for choice in event["choices"]:
                text += choice["delta"].get("content") or ""
                for call in choice["delta"].get("tool_calls") or []:
                    tool += call["function"].get("arguments") or ""
    return text, tool


@pytest.mark.parametrize("stream", [False, True], ids=["whole", "stream"])
@pytest.mark.parametrize("route", ["/v1/messages", "/v1/chat/completions", "/v1/responses"])
def test_model_gets_tokens_and_client_gets_values(proxy, route, stream):
    text, tool = ask(proxy, route, stream)

    body = json.loads(*RECEIVED)
    if route == "/v1/messages":
        system = body.pop("system")
    elif route == "/v1/responses":
        system = body.pop("instructions")
    else:
        system = body["messages"].pop(0)["content"]
    assert system == SYSTEM

    sent = json.dumps(body)
    for value in (DNI, IBAN, PHONE):
        assert value not in sent
    assert set(TOKEN.findall(sent)) == {"<PHONE_1>", "<DNI_1>", "<IBAN_1>"}
    assert sent.count("stand for real personal data") == 1

    expected = f"Carta para {DNI}, {IBAN}, {PHONE}. Fin"
    assert text == expected
    assert json.loads(tool) == {"path": "carta.txt", "content": expected}


def test_anthropic_stream_restores_whatever_way_the_bytes_are_cut():
    from ach_masker import Session, load
    from ach_masker.litellm_guardrail import _AnthropicStream

    session = Session(load(["es", "common"]))
    session.mask(PROMPT)
    text = "Carta para <DNI_1> y <PHONE_1>. Fin <IBA"
    raw = "".join(FakeModel.anthropic_events(text, {"content": text})).encode()

    def read(stream_bytes: bytes) -> tuple[str, str]:
        deltas = [json.loads(line[6:]).get("delta", {}) for line in stream_bytes.decode().splitlines() if line.startswith("data: {")]
        return "".join(d.get("text", "") for d in deltas), "".join(d.get("partial_json", "") for d in deltas)

    restored = f"Carta para {DNI} y {PHONE}. Fin <IBA"
    for size in (1, 7, 64, len(raw)):
        stream = _AnthropicStream(session)
        out = b"".join(stream.feed(raw[i : i + size]) for i in range(0, len(raw), size)) + stream.end()
        got_text, got_tool = read(out)
        assert got_text == restored
        assert json.loads(got_tool) == {"content": restored}


def test_hooks_leave_thinking_alone_and_forget_the_request():
    import asyncio

    from ach_masker.litellm_guardrail import Guardrail

    guardrail = Guardrail(templates=["es", "common"], guardrail_name="mask", event_hook="pre_call")
    thinking = {"type": "thinking", "thinking": f"el DNI {DNI}", "signature": "sig"}
    data = {
        "litellm_call_id": "call-1",
        "messages": [
            {"role": "assistant", "content": [thinking, {"type": "text", "text": f"DNI {DNI}"}]},
            {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "t1", "content": PHONE}]},
        ],
    }

    async def run() -> list:
        await guardrail.async_pre_call_hook(None, None, data, "anthropic_messages")

        async def upstream():
            yield b'event: content_block_delta\ndata: {"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"<DNI_1>"}}\n\n'

        return [c async for c in guardrail.async_post_call_streaming_iterator_hook(None, upstream(), data)]

    (chunk,) = asyncio.run(run())
    assistant, user = data["messages"]
    assert assistant["content"] == [thinking, {"type": "text", "text": "DNI <DNI_1>"}]
    assert user["content"][0]["content"] == "<PHONE_1>"
    assert DNI.encode() in chunk
    assert SESSIONS == {}


def call(kind: str, **fields) -> dict:
    return {"type": kind, "call_id": "t1", **fields}


def anthropic(*messages, **data):
    return "anthropic_messages", {**data, "messages": list(messages)}


def chat(*messages):
    return "acompletion", {"messages": list(messages)}


def responses(*items, **data):
    return "aresponses", {**data, "input": list(items)}


def user(content) -> dict:
    return {"role": "user", "content": content}


def assistant(content, **fields) -> dict:
    return {"role": "assistant", "content": content, **fields}


CHAT_CALL = {"id": "t1", "type": "function", "function": {"name": "send", "arguments": json.dumps({"to": PHONE})}}
TOOL_USE = {"type": "tool_use", "id": "t1", "name": "send", "input": {"to": PHONE}}
TOOL_RESULT = {"type": "tool_result", "tool_use_id": "t1", "content": "sent"}
MORE = [assistant("Hecho."), user(f"Ahora el DNI {DNI}"), assistant("Hecho."), user("Gracias")]


@pytest.mark.parametrize(
    ("conversation", "told_in"),
    [
        (anthropic(user("hola"), *MORE, system=PHONE), 2),
        (anthropic(user("hola"), *MORE, system=[{"type": "text", "text": PHONE}]), 2),
        (anthropic(user("hola"), assistant("Hola"), user(PHONE), *MORE, system="Gestor"), 2),
        (anthropic(user("hola"), assistant([TOOL_USE]), user([TOOL_RESULT]), *MORE), 2),
        (anthropic(user("hola"), assistant(PHONE), user("Usalo"), *MORE), 2),
        (chat({"role": "system", "content": PHONE}, user("hola"), *MORE), 3),
        (chat(user("hola"), {"role": "developer", "content": PHONE}, *MORE), 3),
        (chat({"role": "system", "content": "Gestor"}, user(PHONE), *MORE), 1),
        (
            chat(
                user("hola"),
                assistant(None, tool_calls=[CHAT_CALL]),
                {"role": "tool", "tool_call_id": "t1", "content": "sent"},
                *MORE,
            ),
            2,
        ),
        (responses(user("hola"), *MORE, instructions=PHONE), 2),
        (responses({"role": "developer", "content": PHONE}, user("hola"), *MORE), 3),
        (responses(user("hola"), assistant("Hola"), user(PHONE), *MORE, instructions="Gestor"), 2),
        (
            responses(
                user("hola"),
                call("function_call", name="send", arguments=json.dumps({"to": PHONE})),
                call("function_call_output", output="sent"),
                *MORE,
            ),
            2,
        ),
        (
            responses(
                user("hola"),
                call("custom_tool_call", name="read", input="x"),
                call("custom_tool_call_output", output=[{"type": "input_text", "text": PHONE}]),
                *MORE,
            ),
            2,
        ),
    ],
)
def test_the_note_comes_once_and_changes_no_system_prompt_nor_what_was_already_sent(conversation, told_in):
    import asyncio
    from copy import deepcopy

    from ach_masker.litellm_guardrail import Guardrail

    guardrail = Guardrail(templates=["es", "common"], guardrail_name="mask", event_hook="pre_call")
    call_type, whole = conversation
    turns = "input" if call_type == "aresponses" else "messages"

    def sent(count: int, as_parts: bool) -> dict:
        data = deepcopy({**whole, turns: whole[turns][:count], "litellm_call_id": "call-1"})
        for turn in data[turns] if as_parts else []:
            if turn.get("role") == "user" and isinstance(turn["content"], str):
                kind = "input_text" if turns == "input" else "text"
                turn["content"] = [{"type": kind, "text": turn["content"]}]
        asyncio.run(guardrail.async_pre_call_hook(None, None, data, call_type))
        SESSIONS.pop("call-1", None)
        return data

    def has_note(turn) -> bool:
        return "stand for real personal data" in json.dumps(turn)

    for as_parts in (False, True):
        requests = [sent(count, as_parts) for count in range(1, len(whole[turns]) + 1)]
        for earlier, later in zip(requests, requests[1:]):
            assert later[turns][: len(earlier[turns])] == earlier[turns]
        last = requests[-1]
        assert json.dumps(last).count("stand for real personal data") == 1
        assert has_note(last[turns][told_in])
        for key in ("system", "instructions"):
            assert last.get(key) == whole.get(key)
        for turn, original in zip(last[turns], whole[turns]):
            if turn.get("role") in ("system", "developer"):
                assert turn == original

    # The message with the note is the same whether the client sends it as a string or as parts.
    count = told_in + 1
    assert sent(count, False)[turns][told_in] == sent(count, True)[turns][told_in]


def test_a_responses_input_that_is_one_string_gets_the_note_like_a_message():
    import asyncio

    from ach_masker.litellm_guardrail import Guardrail

    guardrail = Guardrail(templates=["es"], guardrail_name="mask", event_hook="pre_call")
    as_string = {"litellm_call_id": "call-1", "input": PHONE}
    as_item = {"litellm_call_id": "call-1", "input": [user(PHONE)]}
    for data in (as_string, as_item):
        asyncio.run(guardrail.async_pre_call_hook(None, None, data, "aresponses"))
        SESSIONS.pop("call-1")
    assert as_string["input"] == as_item["input"]
    assert [part["type"] for part in as_string["input"][0]["content"]] == ["input_text", "input_text"]


@pytest.mark.parametrize("call_type", ["anthropic_messages", "acompletion", "aresponses"])
def test_a_request_with_nothing_masked_goes_as_it_came(call_type):
    import asyncio

    from ach_masker.litellm_guardrail import Guardrail

    guardrail = Guardrail(templates=["es"], guardrail_name="mask", event_hook="pre_call")
    turns = "input" if call_type == "aresponses" else "messages"
    data = {"litellm_call_id": "call-1", turns: [user("hola")]}
    asyncio.run(guardrail.async_pre_call_hook(None, None, data, call_type))
    assert data[turns] == [user("hola")]
    assert not {"system", "instructions"} & data.keys()


def test_requests_to_an_excluded_model_go_as_they_came():
    import asyncio

    from ach_masker.litellm_guardrail import Guardrail

    guardrail = Guardrail(
        templates=["es"], exclude_models=["agent.*"], guardrail_name="mask", event_hook="pre_call"
    )

    def sent(model: str) -> list:
        data = {"litellm_call_id": "call-1", "model": model, "messages": [user(f"DNI {DNI}")]}
        asyncio.run(guardrail.async_pre_call_hook(None, None, data, "acompletion"))
        SESSIONS.pop("call-1", None)
        return data["messages"]

    assert sent("agent.codex") == [user(f"DNI {DNI}")]
    assert DNI not in json.dumps(sent("gpt-fake"))
    assert DNI not in json.dumps(sent("an-agent.x"))
