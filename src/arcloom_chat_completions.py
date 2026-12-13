"""Adapt a Chat Completions endpoint to the harness action protocol."""

import json
from dataclasses import asdict
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from arcloom.contracts import Action, Context, Decision, ModelFailure, Observation, Reply, ToolCall

ACTION_INSTRUCTIONS = """Return one JSON object and no other text.
To call a tool, return {"kind":"tool","name":"tool_name","arguments":{}}.
To finish, return {"kind":"reply","text":"...","status":"completed"}.
Use status "needs_input" to ask for required information, or "failed" if the task cannot be completed.
Available tools and previous observations are in the task payload."""


class ChatModel:
    def __init__(self, base_url: str, model: str, api_key: str = "", timeout: float = 30) -> None:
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
        if context.references:
            payload["references"] = dict(context.references)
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
        return json.dumps(body)

    def decide(self, context: Context) -> Decision:
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        request = Request(self.endpoint, data=self.render_request(context).encode("utf-8"), headers=headers)
        try:
            with urlopen(request, timeout=self.timeout) as response:
                answer = json.load(response)
        except HTTPError as error:
            raise ModelFailure(f"http_{error.code}") from error
        except TimeoutError as error:
            raise ModelFailure("request_timeout") from error
        except OSError as error:
            raise ModelFailure("transport_error") from error
        except ValueError as error:
            raise ModelFailure("invalid_response") from error

        try:
            output = json.loads(answer["choices"][0]["message"]["content"])
            action = parse_action(output)
        except (KeyError, IndexError, TypeError, ValueError) as error:
            raise ModelFailure("invalid_action") from error
        usage = answer.get("usage")
        if not isinstance(usage, dict):
            return Decision(action)
        return Decision(action, usage.get("prompt_tokens"), usage.get("completion_tokens"))


def parse_action(output: dict) -> Action:
    if output["kind"] == "tool":
        if isinstance(output.get("name"), str) and isinstance(output.get("arguments"), dict):
            return ToolCall(output["name"], output["arguments"])
    elif output["kind"] == "reply":
        status = output.get("status", "completed")
        if isinstance(output.get("text"), str) and status in ("completed", "needs_input", "failed"):
            return Reply(output["text"], status)
    raise ValueError("Invalid model action")
