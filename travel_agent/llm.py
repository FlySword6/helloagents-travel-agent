from __future__ import annotations

from dataclasses import dataclass
from typing import Any
from typing import Protocol


class LLMClient(Protocol):
    def generate(self, prompt: str, system_prompt: str) -> str:
        """Return one Thought-Action pair."""


@dataclass
class OpenAICompatibleClient:
    model: str
    api_key: str
    base_url: str | None = None
    provider_name: str = "OpenAI-compatible"
    temperature: float = 0
    extra_body: dict[str, Any] | None = None
    reasoning_effort: str | None = None

    def __post_init__(self) -> None:
        try:
            from openai import OpenAI
        except ImportError as exc:
            raise RuntimeError("请先运行 pip install -r requirements.txt 安装 openai。") from exc

        kwargs = {"api_key": self.api_key}
        if self.base_url:
            kwargs["base_url"] = self.base_url
        self.client = OpenAI(**kwargs)

    def generate(self, prompt: str, system_prompt: str) -> str:
        print(f"正在调用 {self.provider_name} 大语言模型...")
        request: dict[str, Any] = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": prompt},
            ],
            "stream": False,
            "temperature": self.temperature,
        }
        if self.extra_body:
            request["extra_body"] = self.extra_body
        if self.reasoning_effort:
            request["reasoning_effort"] = self.reasoning_effort

        response = self.client.chat.completions.create(**request)
        answer = response.choices[0].message.content or ""
        print(f"{self.provider_name} 大语言模型响应成功。")
        return answer


class ScriptedTravelLLM:
    """A tiny deterministic LLM replacement for running the first agent locally."""

    def generate(self, prompt: str, system_prompt: str) -> str:
        if "Observation:" not in prompt:
            city = _guess_city(prompt)
            return (
                f"Thought: 首先需要获取{city}今天的天气情况，之后再根据天气推荐景点。\n"
                f'Action: get_weather(city="{city}")'
            )

        if "get_attraction" not in prompt:
            city = _guess_city(prompt)
            weather = _guess_weather(prompt)
            return (
                "Thought: 现在已经知道天气情况，接下来根据天气推荐合适的旅游景点。\n"
                f'Action: get_attraction(city="{city}", weather="{weather}")'
            )

        attraction = _last_observation(prompt)
        return (
            "Thought: 已经获得天气和景点推荐信息，可以综合成最终答复。\n"
            f"Action: Finish[{attraction}祝你旅途愉快！]"
        )


def _guess_city(prompt: str) -> str:
    for city in ["北京", "上海", "广州", "深圳", "杭州", "成都", "西安", "南京"]:
        if city in prompt:
            return city
    return "北京"


def _guess_weather(prompt: str) -> str:
    for line in reversed(prompt.splitlines()):
        if "当前天气:" in line:
            return line.split("当前天气:", 1)[1].split("，", 1)[0].strip()
    return "Sunny"


def _last_observation(prompt: str) -> str:
    for line in reversed(prompt.splitlines()):
        if line.startswith("Observation:"):
            return line.removeprefix("Observation:").strip()
    return "已完成信息收集。"
