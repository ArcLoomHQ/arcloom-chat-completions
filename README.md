# arcloom-chat-completions

在 ArcLoom 动作和兼容 Chat Completions 的请求之间转换，支持普通响应和流式 JSON。

**Python 3.9+** · [版本 0.1.7](pyproject.toml) · [源码](src/) · [ArcLoom 内核](https://github.com/ArcLoomHQ/arcloom) · [Apache-2.0](LICENSE)

## 安装

在 [ArcLoomHQ](https://github.com/ArcLoomHQ) 下检出以下依赖仓库，与本仓库放在同一级目录。安装命令包含下方示例和测试所需的本地组件。

[arcloom](https://github.com/ArcLoomHQ/arcloom)

激活虚拟环境，在本仓库根目录执行。

```shell
python -m pip install ../arcloom .
```

## 快速开始

离线检查请求体，不向服务发送数据。将以下代码保存到临时目录下的 `demo.py`，用当前环境执行 `python demo.py`。

```python
import json
from arcloom.contracts import Context, Task
from arcloom_chat_completions import ChatModel

model = ChatModel("https://example.invalid/v1", "demo", stream=True)
body = json.loads(model.render_request(Context(Task("q", "test"), (), ())))
print(body["model"], body["stream"], body["messages"][-1]["role"])
```

预期输出

```text
demo True user
```

## 使用说明

直连模式额外支持连接期取消。名称解析在受限后台线程运行，取消后迟到的解析结果不会打开连接。TCP 与 TLS 协商在非阻塞套接字上检查期限。操作系统执行中的 DNS 查询本身仍可能稍后结束。原生工具响应可包含多个调用，分段到达时按 index 拼装并核对 ID，默认 ToolLoop 将每次观察与调用匹配后再请求模型。

### 计量与图像输入

服务返回的命中数通过 `Decision.cached_input_tokens` 暴露，属于输入用量的子集。`images=True` 时支持从 Context.references 的 arcloom_images 传入已授权、有限大小的内嵌 PNG 或 JPEG 数据 URI，默认不启用。这里只验证协议封装，图像理解能力按远端模型另验。

### 传输边界

`interruptible=True` 使用直连传输，在连接建立后轮询取消信号，支持 first_timeout、idle_timeout 和总期限。此路径不使用系统 HTTP 代理，不跟随重定向。同步发送和服务端计算仍需各自限制。`native=True` 支持具名原生工具动作，参数片段在结束后统一解码。cache_key 是可选的服务端请求参数，实际缓存命中以服务端记录为准。

`ChatModel(base_url, model, api_key)` 将上下文发送给兼容 Chat Completions 的端点，解析消息正文中的 JSON 动作。测试使用固定 HTTP 响应，凭据由调用方提供。

`render_request(context)` 生成与实际发送相同的 JSON 字符串，含动作指令、工具说明、历史和用户请求。当 `context.max_output_tokens` 有值时将它传入 `max_tokens`。可在调用前用自己的计数器预算该字符串，再用返回的 `usage` 校验估算偏差。

历史对话从 `Context.messages` 按原来的用户与助手角色插入当前请求之前。`Context.references` 中的资料作为当前用户负载的 JSON 字段传入。空历史和空资料沿用单轮请求格式。

[ArcLoom 核心](https://github.com/ArcLoomHQ/arcloom)

### 流式响应

构造器可选 `stream=True`，通过 `decide_stream(context, on_delta)` 读取 Chat Completions 的单行 SSE 数据帧。回调只接收 content 片段，禁止直接执行。收到 [DONE] 后才解析完整 JSON 动作并读取用量，中途断开返回模型错误。`json_mode=True` 请求 JSON 对象，`thinking="disabled"` 仅给支持该字段的端点。默认配置保持原有请求格式。超时仍由 timeout 限制。

经服务端允许后可对直连模型显式设置 `interruptible=True, correlate=True`。每次物理请求新建随机 `X-Request-ID`，模型事件记录同一编号和 `connect_ms`、`first_byte_ms`、`transfer_ms`。首字节等待从本机发完请求算起，不能据此拆分供应商内部排队与推理耗时。缺少某段证据时省略。

## 测试与验证

在仓库根目录运行[测试用例](tests/)。

```shell
python -m unittest discover -s tests -v
```

上面的快速示例和回归测试不需要远程模型凭据。提交问题时请附上 Python 版本、最小输入和预期结果，并删去本地凭据与用户数据。

## 许可证

本项目采用 [Apache License 2.0](LICENSE)，SPDX 标识为 `Apache-2.0`。
