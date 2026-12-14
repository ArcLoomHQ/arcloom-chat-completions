import io
import json
import unittest
from unittest.mock import patch

from arcloom.contracts import Task, Context
from arcloom_chat_completions import ChatModel


class Attachments(unittest.TestCase):
    def test_images_are_explicit_and_not_duplicated(self):
        view = Context(Task("id","test"), (), (), references={"arcloom_images":["data:image/png;base64,aW1n"]})
        with self.assertRaises(ValueError):
            ChatModel("https://test.invalid", "m").render_request(view)
        body = ChatModel("https://test.invalid", "m", images=True).render_request(view)
        self.assertEqual(body.count("data:image/png"), 1)
        self.assertEqual(json.loads(body)["messages"][-1]["content"][1]["type"], "image_url")

    def test_cached_tokens_are_part_of_input(self):
        content = json.dumps({"kind":"reply","text":"ok"})
        body = {"choices":[{"message":{"content":content}}],
                "usage":{"prompt_tokens":25, "completion_tokens":2, "prompt_cache_hit_tokens":18}}
        with patch("arcloom_chat_completions.urlopen", return_value=io.BytesIO(json.dumps(body).encode())):
            model = ChatModel("https://test.invalid","m")
            output = model.decide(Context(Task("id","test"),(),()))
        self.assertEqual((output.input_tokens, output.cached_input_tokens), (25, 18))
