import io
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from threading import Event, Thread
import unittest
from unittest.mock import patch

from arcloom import Profile, RunControl
from arcloom.contracts import Context, Task, ToolSpec, Argument
from arcloom_chat_completions import ChatModel


class DirectTests(unittest.TestCase):
    def test_native_frames_are_assembled_before_action(self):
        chunks = [{"name": "lookup", "arguments": '{"id":'}, {"arguments": '3}'}]
        body = "".join("data: " + json.dumps({"choices": [{"delta": {"tool_calls": [
            {"index": 0, "function": item}]}}]}) + "\n" for item in chunks) + "data: [DONE]\n"
        model = ChatModel("https://test.invalid", "demo", native=True, stream=True)
        view = Context(Task("q", "go"), (), (ToolSpec("lookup", "", (Argument("id", int, "id"),)),))
        self.assertIn("tools", json.loads(model.render_request(view)))
        with patch("arcloom_chat_completions.urlopen", return_value=io.BytesIO(body.encode())):
            action = model.decide(view).action
        self.assertEqual((action.name, action.arguments), ("lookup", {"id": 3}))

    def test_abort_waiting_for_headers(self):
        started, release = Event(), Event()

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                self.rfile.read(int(self.headers["Content-Length"]))
                started.set()
                release.wait(8)

        server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        Thread(target=server.serve_forever, daemon=True).start()
        try:
            model = ChatModel(f"http://127.0.0.1:{server.server_port}", "fixture", interruptible=True)
            control, result = RunControl(), []
            host = Profile("demo", model).build()
            worker = Thread(target=lambda: result.append(host.run(Task("id", "ask"), control=control)))
            worker.start()
            self.assertTrue(started.wait(3))
            control.cancel()
            worker.join(2)
            self.assertFalse(worker.is_alive())
            self.assertEqual(result[0].status, "cancelled")
        finally:
            release.set()
            server.shutdown()
            server.server_close()
