# arcloom-chat-completions

`ChatModel(base_url, model, api_key)` 将上下文发送给兼容 Chat Completions 的端点，解析消息正文中的 JSON 动作。测试使用固定 HTTP 响应，凭据由调用方提供。

## 安装和验证

`render_request(context)` 生成与实际发送相同的 JSON 字符串，含动作指令、工具说明、历史和用户请求。当 `context.max_output_tokens` 有值时将它传入 `max_tokens`。可在调用前用自己的计数器预算该字符串，再用返回的 `usage` 校验估算偏差。

历史对话从 `Context.messages` 按原来的用户与助手角色插入当前请求之前。`Context.references` 中的资料作为当前用户负载的 JSON 字段传入。空历史和空资料沿用单轮请求格式。

Python 3.9+。在当前仓库根目录运行。下列命令假设依赖仓库已按原名检出到同级目录。

```shell
python -m pip install ../arcloom .
python -m unittest discover -s tests -v
```

[ArcLoom 核心](https://github.com/ArcLoomHQ/arcloom)

## 流式响应

构造器可选 `stream=True`，通过 `decide_stream(context, on_delta)` 读取 Chat Completions 的单行 SSE 数据帧。回调只接收 content 片段，禁止直接执行。收到 [DONE] 后才解析完整 JSON 动作并读取用量，中途断开返回模型错误。`json_mode=True` 请求 JSON 对象，`thinking="disabled"` 仅给支持该字段的端点。默认配置保持原有请求格式。超时仍由 timeout 限制。
