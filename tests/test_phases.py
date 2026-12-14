import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from unittest import TestCase

from arcloom import Profile
from arcloom.contracts import Task
from arcloom_chat_completions import ChatModel


class Timing(TestCase):
    def test_id_and_phase_times_match_local_service(self):
        seen = []

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_POST(self):
                self.rfile.read(int(self.headers["Content-Length"]))
                seen.append(self.headers.get("X-Request-ID"))
                self.send_response(200)
                self.end_headers()
                body = {"choices": [{"message": {"content": "ok"}}]}
                self.wfile.write(json.dumps(body).encode())

        with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            try:
                for flag in (True, True, False):
                    model = ChatModel(f"http://127.0.0.1:{server.server_port}", "local", native=True,
                                      interruptible=True, correlate=flag)
                    events = []
                    result = Profile("check", model).build(events.append).run(Task("t", "hi"))
                    self.assertEqual(result.answer, "ok")
                    row = next(e.details for e in events if e.kind == "model_decided")
                    self.assertEqual(row.get("request_id"), seen[-1])
                    if flag:
                        for name in ("connect_ms", "first_byte_ms", "transfer_ms"):
                            self.assertGreaterEqual(row[name], 0)
            finally:
                server.shutdown()
                thread.join(3)
        self.assertNotEqual(seen[0], seen[1])
        self.assertIsNone(seen[-1])
