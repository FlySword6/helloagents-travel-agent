from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

from .agent import Agent
from .llm import OpenAICompatibleClient, ScriptedTravelLLM
from .tools import build_tools

DEFAULT_PROMPT = "你好，请帮我查询一下今天北京的天气，然后根据天气推荐一个合适的旅游景点。"
DEEPSEEK_BASE_URL = "https://api.deepseek.com"
DEEPSEEK_MODEL = "deepseek-v4-flash"


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")

    parser = argparse.ArgumentParser(description="Run the 5-minute travel agent.")
    parser.add_argument("--prompt", default=DEFAULT_PROMPT, help="用户请求")
    parser.add_argument(
        "--llm",
        choices=["deepseek", "mock", "openai-compatible"],
        default="deepseek",
        help="选择 DeepSeek、脚本化 mock LLM 或其他 OpenAI 兼容服务",
    )
    parser.add_argument(
        "--mock",
        action="store_true",
        help="等同于 --llm mock，方便初次运行",
    )
    parser.add_argument(
        "--live-weather",
        action="store_true",
        help="使用 wttr.in 查询实时天气；默认使用示例天气，便于稳定学习",
    )
    parser.add_argument("--max-steps", type=int, default=5, help="最大行动循环次数")
    parser.add_argument(
        "--model",
        default=None,
        help=f"模型 ID；DeepSeek 默认使用 {DEEPSEEK_MODEL}",
    )
    parser.add_argument(
        "--deepseek-thinking",
        choices=["disabled", "enabled"],
        default=None,
        help="DeepSeek thinking 模式；本教程默认 disabled，便于稳定输出 Thought/Action",
    )
    args = parser.parse_args(argv)

    load_dotenv_file(Path(".env"))

    llm_name = "mock" if args.mock else args.llm
    llm = build_llm(llm_name, args)
    agent = Agent(
        llm=llm,
        tools=build_tools(live_weather=args.live_weather),
        max_steps=args.max_steps,
    )

    print(f"用户输入: {args.prompt}")
    print("=" * 40)
    result = agent.run(args.prompt)

    for step in result.steps:
        print(f"--- 循环 {step.index} ---\n")
        print(f"模型输出:\n{step.llm_output}\n")
        if step.observation is not None:
            print(f"Observation: {step.observation}")
            print("=" * 40)

    if result.final_answer:
        print(f"任务完成，最终答案: {result.final_answer}")
        return 0

    print(f"任务未在 {args.max_steps} 轮内完成，请检查模型输出或提高 --max-steps。")
    return 1


def build_llm(llm_name: str, args: argparse.Namespace):
    if llm_name == "mock":
        return ScriptedTravelLLM()

    if llm_name == "deepseek":
        api_key = os.environ.get("DEEPSEEK_API_KEY") or os.environ.get("LLM_API_KEY")
        base_url = (
            os.environ.get("DEEPSEEK_BASE_URL")
            or os.environ.get("LLM_BASE_URL")
            or DEEPSEEK_BASE_URL
        )
        model = args.model or os.environ.get("DEEPSEEK_MODEL") or DEEPSEEK_MODEL
        thinking = (
            args.deepseek_thinking
            or os.environ.get("DEEPSEEK_THINKING")
            or "disabled"
        )
        if not api_key:
            raise SystemExit(
                "使用 DeepSeek 前，请在 .env 中配置 DEEPSEEK_API_KEY。"
            )

        extra_body = {"thinking": {"type": thinking}}
        reasoning_effort = "high" if thinking == "enabled" else None
        return OpenAICompatibleClient(
            model=model,
            api_key=api_key,
            base_url=base_url,
            provider_name="DeepSeek",
            extra_body=extra_body,
            reasoning_effort=reasoning_effort,
        )

    api_key = os.environ.get("LLM_API_KEY") or os.environ.get("OPENAI_API_KEY")
    base_url = os.environ.get("LLM_BASE_URL") or os.environ.get("OPENAI_BASE_URL")
    model = args.model or os.environ.get("LLM_MODEL") or os.environ.get("OPENAI_MODEL")
    if not api_key or not model:
        raise SystemExit(
            "使用真实 LLM 前，请在 .env 中配置 LLM_API_KEY 和 LLM_MODEL。"
        )
    return OpenAICompatibleClient(model=model, api_key=api_key, base_url=base_url)


def load_dotenv_file(path: Path) -> None:
    if not path.exists():
        return

    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        os.environ.setdefault(key, value)
