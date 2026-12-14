"""Adapt a Chat Completions endpoint to the harness action protocol."""

import json
from contextlib import contextmanager
from dataclasses import asdict
from http.client import HTTPConnection, HTTPSConnection, HTTPException, HTTPResponse
import math
import io
import select
import ssl
from time import monotonic
from urllib.parse import urlsplit

from arcloom import current_control
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from arcloom.contracts import Action, Context, Decision, ModelFailure, Observation, Reply, ToolCall

ACTION_INSTRUCTIONS = """Return one JSON object and no other text.
To call a tool, return {"kind":"tool","name":"tool_name","arguments":{}}.
To finish, return {"kind":"reply","text":"...","status":"completed"}.
Use status "needs_input" to ask for required information, or "failed" if the task cannot be completed.
Available tools and previous observations are in the task payload."""


class ChatModel:
    def __init__(self, base_url: str, model: str, api_key: str = "", timeout: float = 30, *,
                 stream=False, json_mode=False, thinking=None, native=False, cache_key=None,
                 interruptible=False, first_timeout=None, idle_timeout=None, images=False) -> None:
        for duration in (timeout, first_timeout, idle_timeout):
            if duration is not None and (type(duration) not in (float, int) or not math.isfinite(duration)
                                         or duration <= 0):
                raise ValueError("Timeout must be positive")
        self.capabilities = frozenset({"chat", *(["image_input"] if images else []), *(["native_tools"] if native else []),
                                       *(["stream"] if stream else []), *(["json"] if json_mode else [])})
        self.images = images
        self.native = native
        self.cache_key = cache_key
        self.interruptible = interruptible
        self.first_timeout = first_timeout or timeout
        self.idle_timeout = idle_timeout or timeout
        if type(stream) is not bool or type(json_mode) is not bool or thinking not in (None, "enabled", "disabled"):
            raise ValueError("Invalid response options")
        self.stream = stream
        self.json_mode = json_mode
        self.thinking = thinking
        self.endpoint = base_url.rstrip("/") + "/chat/completions"
        self.name = model
        self.api_key = api_key
        self.timeout = timeout

    def render_request(self, context: Context) -> str:
        """Render the exact JSON request counted by policies and sent by decide."""
        payload = {
            "request": context.task.request,
            "tools": [
                {
                    "name": tool.name,
                    "description": tool.description,
                    "arguments": [
                        {
                            "name": argument.name,
                            "type": argument.type.__name__,
                            "required": argument.required,
                            "description": argument.description,
                        }
                        for argument in tool.arguments
                    ],
                }
                for tool in context.tools
            ],
            "history": [
                {
                    "kind": "observation" if isinstance(entry, Observation) else "feedback",
                    **asdict(entry),
                }
                for entry in context.history
            ],
        }
        references = dict(context.references)
        media = references.pop("arcloom_images", ())
        if media and (not self.images or not isinstance(media, (tuple, list)) or len(media) > 4):
            raise ValueError("Unsupported image input")
        if references:
            payload["references"] = references
        body = {
            "model": self.name,
            "messages": [
                {"role": "system", "content": ACTION_INSTRUCTIONS + "\n\n" + context.task.instructions},
                *[asdict(message) for message in context.messages],
                {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
            ],
        }
        if context.max_output_tokens is not None:
            if type(context.max_output_tokens) is not int or context.max_output_tokens < 1:
                raise ValueError("Expected a positive output limit")
            body["max_tokens"] = context.max_output_tokens
        if media:
            import base64
            blocks = [{"type": "text", "text": body["messages"][-1]["content"]}]
            for uri in media:
                if (not isinstance(uri, str) or len(uri) > 4_000_000
                        or not uri.startswith(("data:image/png;base64,", "data:image/jpeg;base64,"))):
                    raise ValueError("Expected a bounded inline PNG or JPEG")
                if not base64.b64decode(uri.split(",", 1)[1], validate=True):
                    raise ValueError("Empty image")
                blocks.append({"type": "image_url", "image_url": {"url": uri}})
            body["messages"][-1]["content"] = blocks
        if self.cache_key:
            body["prompt_cache_key"] = self.cache_key
        if self.native:
            body["messages"][0]["content"] = context.task.instructions or "Use the available evidence to answer."
            if context.tools:
                body["tools"] = [_native_spec(tool) for tool in context.tools]
        if self.json_mode:
            body["response_format"] = {"type": "json_object"}
        if self.thinking:
            body["thinking"] = {"type": self.thinking}
        if self.stream:
            body["stream"] = True
            body["stream_options"] = {"include_usage": True}
        return json.dumps(body)

    def decide(self, context: Context) -> Decision:
        return self.decide_stream(context, lambda text: None)

    def decide_stream(self, context, on_delta):
        """Emit private content fragments, then parse a single validated action."""
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        request = Request(self.endpoint, data=self.render_request(context).encode("utf-8"), headers=headers)
        try:
            control = current_control()
            timeout = control.remaining(self.timeout) if control else self.timeout
            if control:
                control.check()
            channel = _direct(request, self, control) if self.interruptible else urlopen(request, timeout=timeout)
            with channel as response:
                answer = read_stream(response, on_delta) if self.stream else json.load(response)
        except HTTPError as error:
            raise ModelFailure(f"http_{error.code}") from error
        except TimeoutError as error:
            raise ModelFailure("request_timeout") from error
        except (HTTPException, OSError) as error:
            raise ModelFailure("transport_error") from error
        except ValueError as error:
            raise ModelFailure("invalid_response") from error

        try:
            choice = answer["choices"][0]
            if choice.get("finish_reason") in ("length", "content_filter"):
                raise ModelFailure("incomplete_response")
            message = choice["message"]
            calls = message.get("tool_calls")
            if self.native and calls:
                if len(calls) != 1:
                    raise ModelFailure("multiple_tool_calls")
                fn = calls[0]["function"]
                action = parse_action({"kind": "tool", "name": fn["name"], "arguments": json.loads(fn["arguments"])})
            elif self.native and not self.json_mode:
                if not isinstance(message["content"], str) or not message["content"].strip():
                    raise ValueError()
                action = Reply(message["content"])
            else:
                action = parse_action(json.loads(message["content"]))
        except (AttributeError, KeyError, IndexError, TypeError, ValueError) as error:
            raise ModelFailure("invalid_action") from error
        usage = answer.get("usage")
        if not isinstance(usage, dict):
            return Decision(action)
        details = usage.get("prompt_tokens_details")
        cached = usage.get("prompt_cache_hit_tokens")
        if cached is None and isinstance(details, dict):
            cached = details.get("cached_tokens")
        return Decision(action, usage.get("prompt_tokens"), usage.get("completion_tokens"),
                        cached if type(cached) is int and cached >= 0 else None)


def read_stream(response, on_delta):
    parts = []
    usage = None
    function_name, arguments, finish = "", [], None
    for line in response:
        if not line.startswith(b"data:"):
            continue
        payload = line[5:].strip()
        if payload == b"[DONE]":
            message = {"content": "".join(parts)}
            if function_name or arguments:
                message["tool_calls"] = [{"function": {"name": function_name, "arguments": "".join(arguments)}}]
            return {"choices": [{"message": message, "finish_reason": finish}], "usage": usage}
        try:
            frame = json.loads(payload)
            if isinstance(frame.get("usage"), dict):
                usage = frame["usage"]
            choices = frame["choices"]
            if not choices:
                continue
            if len(choices) != 1:
                raise ModelFailure("multiple_choices")
            choice = choices[0]
            finish = choice.get("finish_reason") or finish
            delta = choice["delta"]
            for chunk in delta.get("tool_calls", []):
                if chunk.get("index", 0) != 0:
                    raise ModelFailure("multiple_tool_calls")
                fn = chunk.get("function", {})
                function_name += fn.get("name") or ""
                args = fn.get("arguments")
                if args is not None:
                    if not isinstance(args, str):
                        raise ValueError()
                    arguments.append(args)
            text = delta.get("content")
            if text is not None and not isinstance(text, str):
                raise ValueError()
        except (KeyError, IndexError, TypeError, AttributeError, ValueError) as error:
            raise ModelFailure("invalid_stream") from error
        if text:
            parts.append(text)
            on_delta(text)
    raise ModelFailure("incomplete_stream")


def parse_action(output: dict) -> Action:
    if output["kind"] == "tool":
        if isinstance(output.get("name"), str) and isinstance(output.get("arguments"), dict):
            return ToolCall(output["name"], output["arguments"])
    elif output["kind"] == "reply":
        status = output.get("status", "completed")
        if isinstance(output.get("text"), str) and status in ("completed", "needs_input", "failed"):
            return Reply(output["text"], status)
    raise ValueError("Invalid model action")


def _native_spec(spec):
    types = {str: "string", int: "integer", float: "number", bool: "boolean", dict: "object", list: "array"}
    props = {arg.name: {"type": types[arg.type], "description": arg.description} for arg in spec.arguments}
    return {"type": "function", "function": {"name": spec.name, "description": spec.description,
            "parameters": {"type": "object", "properties": props, "additionalProperties": False,
                           "required": [arg.name for arg in spec.arguments if arg.required]}}}


class _Reader(io.RawIOBase):
    """Poll the transport without leaving a blocking read in another thread."""

    def __init__(self, sock, model, control):
        self.sock = sock
        self.sock.setblocking(False)
        self.control = control
        self.idle_timeout = model.idle_timeout
        self.first = True
        self.until = monotonic() + model.first_timeout

    def readable(self):
        return True

    def makefile(self, mode):
        return io.BufferedReader(self)

    def readinto(self, buf):
        while True:
            if self.control:
                self.control.check()
            left = self.until - monotonic()
            if left <= 0:
                raise ModelFailure("first_byte_timeout" if self.first else "idle_timeout")
            try:
                count = self.sock.recv_into(buf)
            except (BlockingIOError, ssl.SSLWantReadError):
                select.select([self.sock], [], [], min(0.05, left))
            except ssl.SSLWantWriteError:
                select.select([], [self.sock], [], min(0.05, left))
            else:
                self.first = False
                self.until = monotonic() + self.idle_timeout
                return count


@contextmanager
def _direct(request, model, control):
    """Opt-in direct transport. Poll the connected socket without following redirects."""
    url = urlsplit(request.full_url)
    if url.scheme not in ("https", "http") or not url.hostname or url.query or url.fragment:
        raise ModelFailure("invalid_endpoint")
    conn_type = HTTPSConnection if url.scheme == "https" else HTTPConnection
    timeout = control.remaining(model.timeout) if control else model.timeout
    conn = conn_type(url.hostname, url.port, timeout=timeout)
    try:
        conn.connect()
        if control:
            control.check()
            conn.sock.settimeout(control.remaining(model.timeout))
        conn.request("POST", url.path or "/", body=request.data, headers=dict(request.header_items()))
        reader = _Reader(conn.sock, model, control)
        with HTTPResponse(reader, method="POST") as response:
            response.begin()
            if response.status >= 300:
                raise ModelFailure(f"http_{response.status}")
            yield response
    finally:
        conn.close()
