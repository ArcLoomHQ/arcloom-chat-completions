import io
import json
import unittest
from unittest.mock import patch

from arcloom.contracts import Context, ModelFailure, Task
from arcloom_chat_completions import ChatModel


class StreamTests(unittest.TestCase):
    def test_fragments_and_usage(self):
        model = ChatModel("https://test.invalid", "demo", stream=True, json_mode=True)
        parts = ['{"kind":"reply",', '"text":"ok"}']
        frames = [{"choices": [{"delta": {"content": part}}]} for part in parts]
        frames.append({"choices": [], "usage": {"prompt_tokens": 4, "completion_tokens": 1}})
        body = "".join("data: " + json.dumps(frame) + "\n\n" for frame in frames) + "data: [DONE]\n"
        seen = []
        view = Context(Task("id", "test"), (), ())
        with patch("arcloom_chat_completions.urlopen", return_value=io.BytesIO(body.encode())) as send:
            decision = model.decide_stream(view, seen.append)
        self.assertEqual((seen, decision.action.text, decision.input_tokens), (parts, "ok", 4))
        self.assertEqual(send.call_args.args[0].data, model.render_request(view).encode())

    def test_malformed_or_disconnected_stream_is_not_an_action(self):
        for data in (b"data: {}\n", b"data: bad\n", b""):
            with patch("arcloom_chat_completions.urlopen", return_value=io.BytesIO(data)):
                with self.assertRaises(ModelFailure):
                    ChatModel("https://test.invalid", "demo", stream=True).decide(Context(Task("id", "test"), (), ()))
