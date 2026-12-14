import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from unittest import TestCase
from unittest.mock import patch
import io

from arcloom import Profile, RunControl
from arcloom.contracts import Task
from arcloom_chat_completions import ChatModel


class Deadlines(TestCase):
    def test_stall_after_headers_and_budget(self):
        entered, finish = threading.Event(), threading.Event()

        class Serve(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_POST(self):
                self.rfile.read(int(self.headers["Content-Length"]))
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()
                self.wfile.write(b": pulse\n\n")
                self.wfile.flush()
                entered.set()
                finish.wait(5)

        server = ThreadingHTTPServer(("127.0.0.1",0), Serve)
        runner = threading.Thread(target=server.serve_forever, daemon=True)
        runner.start()
        try:
            for mode in ("cancel", "deadline", "idle"):
                entered.clear()
                control = RunControl(timeout=.5 if mode=="deadline" else 4)
                events, results = [], []
                model = ChatModel(f"http://127.0.0.1:{server.server_port}", "test",
                                  interruptible=True, stream=True, idle_timeout=.2 if mode=="idle" else 5)
                host = Profile("p", model).build(events.append)
                thread = threading.Thread(target=lambda: results.append(host.run(Task("q","go"), control=control)))
                thread.start()
                self.assertTrue(entered.wait(2))
                if mode == "cancel":
                    control.cancel()
                thread.join(2)
                self.assertFalse(thread.is_alive())
                self.assertEqual(results[0].status, {"cancel":"cancelled","deadline":"timeout",
                                                     "idle":"model_error"}[mode])
                if mode=="idle":
                    self.assertIn("idle_timeout", [e.details.get("code") for e in events])
        finally:
            finish.set()
            server.shutdown()
            server.server_close()
            runner.join(3)

    def test_pass_remaining_time_to_default_transport(self):
        control = RunControl(timeout=2)
        with patch("arcloom_chat_completions.urlopen",return_value=io.BytesIO(b"{}")) as send:
            host = Profile("p", ChatModel("https://example.invalid","test",timeout=30)).build()
            host.run(Task("q","go"), control=control)
        self.assertLessEqual(send.call_args.kwargs["timeout"],2)
