import io
import json
from unittest import TestCase
from unittest.mock import patch
from arcloom import Profile
from arcloom.contracts import Argument, Task, Tool, ToolSpec
from arcloom_chat_completions import ChatModel


def stream(frames):
    body = "".join("data: " + json.dumps({"choices":[{"delta":f}]}) + "\n" for f in frames)
    return io.BytesIO((body+"data: [DONE]\n").encode())


class Pairing(TestCase):
    def test_interleaved_native_requests_and_responses(self):
        start = [{"index": n, "id": key, "function":{"name":"get","arguments":'{"n":'}}
                 for n,key in enumerate(["a","b"])]
        close = [{"index": n, "function":{"arguments": str(n) + "}"}} for n in (1,0)]
        replies = [stream([{"tool_calls":start},{"tool_calls":close}]), stream([{"content":"done"}])]
        tool = Tool(ToolSpec("get","",(Argument("n",int,""),)),"1",lambda args,inv: args)
        model = ChatModel("https://test.invalid","native",stream=True,native=True)
        with patch("arcloom_chat_completions.urlopen", side_effect=replies) as post:
            result = Profile("test",model,(tool,)).build().run(Task("id","read"))
        self.assertEqual((result.answer,result.steps,result.tool_calls), ("done",2,2))
        messages = json.loads(post.call_args.args[0].data)["messages"]
        rows = [(m["tool_call_id"],json.loads(m["content"])) for m in messages if m["role"]=="tool"]
        self.assertEqual(rows,[("a",{"n":0}),("b",{"n":1})])

    def test_incomplete_group_never_executes(self):
        call = {"index":1,"id":"x","function":{"name":"get","arguments":"{}"}}
        model = ChatModel("https://test.invalid","native",stream=True,native=True)
        with patch("arcloom_chat_completions.urlopen",return_value=stream([{"tool_calls":[call]}])):
            result = Profile("test",model).build().run(Task("id","read"))
        self.assertEqual((result.status,result.tool_calls), ("model_error",0))
