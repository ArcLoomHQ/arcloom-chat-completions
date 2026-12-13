import io
import json
import unittest
from unittest.mock import patch

from arcloom import Harness
from arcloom.contracts import Argument, Context, Decision, Message, Task, ToolCall, ToolSpec
from arcloom_chat_completions import ChatModel


SHIP_TASK = Task("shipping", "Where is ORD-1001?")
SPEC = ToolSpec("track_order", "Look up a shipment", (Argument("order_id", str, "Order ID"),))


class ChatModelTests(unittest.TestCase):
    def test_render_includes_output_limit_and_matches_wire_bytes(self):
        context = Context(SHIP_TASK, (), (SPEC,), (Message("user", "旧消息"),),
                          {"summary": "先前的结论"}, max_output_tokens=256)
        model = ChatModel("https://example.test/v1", "demo", api_key="hidden-key")
        expected = model.render_request(context)
        self.assertNotIn("hidden-key", expected)
        self.assertEqual(json.loads(expected)["max_tokens"], 256)
        self.assertNotIn("max_tokens", json.loads(model.render_request(Context(SHIP_TASK, (), ()))))
        fixture = {"choices": [{"message": {"content": '{"kind":"reply","text":"ok"}'}}]}
        with patch("arcloom_chat_completions.urlopen", return_value=io.BytesIO(json.dumps(fixture).encode())) as sender:
            model.decide(context)
        self.assertEqual(sender.call_args.args[0].data, expected.encode("utf-8"))

    def test_previous_turns_keep_roles_and_references_are_data(self):
        previous = (Message("user", "draft"), Message("assistant", "revision"))
        context = Context(SHIP_TASK, (), (), previous, {"summary": "earlier text"})
        response = {"choices": [{"message": {"content": '{"kind":"reply","text":"done"}'}}]}
        with patch("arcloom_chat_completions.urlopen", return_value=io.BytesIO(json.dumps(response).encode())) as opener:
            ChatModel("https://example.test/v1", "example").decide(context)
        messages = json.loads(opener.call_args.args[0].data)["messages"]
        self.assertEqual([m["role"] for m in messages], ["system", "user", "assistant", "user"])
        self.assertEqual([m["content"] for m in messages[1:3]], ["draft", "revision"])
        self.assertNotIn("earlier text", messages[0]["content"])
        self.assertEqual(json.loads(messages[-1]["content"])["references"], {"summary": "earlier text"})

    def test_external_model_adapter_sends_tool_contract_and_parses_an_action(self):
        response = {
            "choices": [{"message": {"content": '{"kind":"tool","name":"track_order","arguments":{"order_id":"ORD-1001"}}'}}],
            "usage": {"prompt_tokens": 23, "completion_tokens": 17},
        }
        with patch("arcloom_chat_completions.urlopen", return_value=io.BytesIO(json.dumps(response).encode())) as opener:
            decision = ChatModel("https://example.test/v1", "a-model").decide(
                Context(SHIP_TASK, (), (SPEC,)),
            )
        request = opener.call_args.args[0]
        self.assertEqual(request.full_url, "https://example.test/v1/chat/completions")
        payload = json.loads(json.loads(request.data)["messages"][1]["content"])
        self.assertEqual(payload["tools"][0]["arguments"][0]["name"], "order_id")
        self.assertEqual(decision, Decision(ToolCall("track_order", {"order_id": "ORD-1001"}), 23, 17))

    def test_invalid_model_action_becomes_a_traced_failure(self):
        response = {"choices": [{"message": {"content": "not JSON"}}]}
        events = []
        with patch("arcloom_chat_completions.urlopen", return_value=io.BytesIO(json.dumps(response).encode())):
            result = Harness(ChatModel("https://example.test/v1", "a-model"), (), trace=events.append).run(SHIP_TASK)
        self.assertEqual(result.status, "model_error")
        self.assertEqual(events[-2].details["code"], "invalid_action")
        self.assertEqual(events[-1].details["status"], "model_error")
