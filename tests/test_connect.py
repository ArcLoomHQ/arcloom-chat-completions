import socket
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from unittest import TestCase
from unittest.mock import patch

from arcloom import Profile, RunControl
from arcloom.contracts import Task
from arcloom_chat_completions import ChatModel


class ConnectTests(TestCase):
    def test_cancel_during_name_resolution_never_sends_late_request(self):
        started, release, done = threading.Event(), threading.Event(), threading.Event()
        def resolve(*args, **kwargs):
            started.set()
            release.wait(5)
            done.set()
            return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("127.0.0.1",1))]
        model = ChatModel("https://example.invalid","fixture",interruptible=True)
        control, results = RunControl(), []
        def invoke():
            results.append(Profile("test",model).build().run(Task("t","hi"),control=control))
        with patch("arcloom_chat_completions.socket.getaddrinfo", side_effect=resolve), patch(
                "arcloom_chat_completions.socket.socket") as create:
            worker = threading.Thread(target=invoke)
            worker.start()
            try:
                self.assertTrue(started.wait(2))
                control.cancel()
                worker.join(1)
                self.assertFalse(worker.is_alive())
                self.assertEqual(results[0].status, "cancelled")
            finally:
                release.set()
                done.wait(2)
            create.assert_not_called()

    def test_first_byte_uses_its_own_timeout(self):
        gate = threading.Event()
        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                self.rfile.read(int(self.headers["Content-Length"]))
                gate.wait(4)
        server = ThreadingHTTPServer(("127.0.0.1",0),Handler)
        thread = threading.Thread(target=server.serve_forever,daemon=True)
        thread.start()
        try:
            events = []
            model = ChatModel(f"http://127.0.0.1:{server.server_port}","wait",
                              interruptible=True,first_timeout=0.1)
            result = Profile("local",model).build(events.append).run(Task("id","test"))
            self.assertEqual(result.status,"model_error")
            self.assertTrue(any(e.details.get("code")=="first_byte_timeout" for e in events))
        finally:
            gate.set()
            server.shutdown()
            server.server_close()
            thread.join()
