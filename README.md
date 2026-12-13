# arcloom-chat-completions

`ChatModel(base_url, model, api_key)` 将上下文发送给兼容 Chat Completions 的端点，解析消息正文中的 JSON 动作。测试使用固定 HTTP 响应，凭据由调用方提供。

## 安装和验证

Python 3.9+。在当前仓库根目录运行。下列命令假设依赖仓库已按原名检出到同级目录。

```shell
python -m pip install ../arcloom .
python -m unittest discover -s tests -v
```

[ArcLoom 核心](https://github.com/LittleBlacky/arcloom)
