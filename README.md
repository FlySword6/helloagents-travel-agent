# 5 分钟智能旅行助手

这是根据 Hello Agents 第一章 1.3、1.4 搭建的第一个 Python Agent 项目。它保留教程里的核心思想：

- 用 `Thought -> Action -> Observation` 循环让智能体一步步解决任务。
- 将外部能力封装成工具，例如 `get_weather` 和 `get_attraction`。
- 让 LLM 自主选择工具，而不是写死固定 Workflow。
- 使用最大循环次数避免智能体无限循环。

项目默认使用 DeepSeek API 驱动智能体；同时保留 `mock` 模式，方便没有 API Key 时离线理解完整流程。

## 快速运行

```powershell
cd D:\codexcode\HelloAgents\5minutesagents
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
Copy-Item .env.example .env
```

然后编辑 `.env`，至少填入：

```text
DEEPSEEK_API_KEY=你的 DeepSeek API Key
DEEPSEEK_BASE_URL=https://api.deepseek.com
DEEPSEEK_MODEL=deepseek-v4-flash
DEEPSEEK_THINKING=disabled
```

运行真实 DeepSeek 版本：

```powershell
python -m travel_agent
```

你会看到类似教程的多轮执行：

```text
Thought: 先查询北京今天的天气。
Action: get_weather(city="北京")
Observation: ...
Thought: 根据天气搜索或推荐适合的景点。
Action: get_attraction(city="北京", weather="Sunny")
Observation: ...
Action: Finish[...]
```

## 使用真实模型

本项目已经把 DeepSeek 作为默认真实模型。DeepSeek API 兼容 OpenAI SDK，默认配置为：

- `base_url`: `https://api.deepseek.com`
- `model`: `deepseek-v4-flash`
- `thinking`: `disabled`

如果你想用更强的模型：

```powershell
python -m travel_agent --model deepseek-v4-pro
```

如果你想临时回到无 API 的教学演示：

```powershell
python -m travel_agent --mock
```

如果你想接其他 OpenAI 兼容服务，仍可使用：

```powershell
python -m travel_agent --llm openai-compatible
```

## 常用命令

```powershell
# 自定义问题
python -m travel_agent --prompt "帮我查一下上海今天的天气，并推荐一个适合的景点。"

# 使用真实天气，但景点推荐在没有 Tavily Key 时会使用本地兜底推荐
python -m travel_agent --live-weather

# 运行单元测试
python -m unittest discover -s tests
```
