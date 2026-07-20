from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

from .actions import (
    ActionParseError,
    Finish,
    ToolCall,
    extract_action_line,
    extract_thought_action,
    parse_action,
)
from .llm import LLMClient
from .prompts import AGENT_SYSTEM_PROMPT

Tool = Callable[..., str]


@dataclass
class AgentStep:
    index: int
    llm_output: str
    observation: str | None = None


@dataclass
class AgentResult:
    final_answer: str | None
    steps: list[AgentStep]
    prompt_history: list[str]


class Agent:
    def __init__(
        self,
        llm: LLMClient,
        tools: dict[str, Tool],
        *,
        system_prompt: str = AGENT_SYSTEM_PROMPT,
        max_steps: int = 5,
    ) -> None:
        self.llm = llm
        self.tools = tools
        self.system_prompt = system_prompt
        self.max_steps = max_steps

    def run(self, user_prompt: str) -> AgentResult:
        prompt_history = [f"用户请求: {user_prompt}"]
        steps: list[AgentStep] = []

        for index in range(1, self.max_steps + 1):
            full_prompt = "\n".join(prompt_history)
            llm_output = extract_thought_action(
                self.llm.generate(full_prompt, self.system_prompt)
            )
            prompt_history.append(llm_output)
            step = AgentStep(index=index, llm_output=llm_output)
            steps.append(step)

            try:
                action_text = extract_action_line(llm_output)
                action = parse_action(action_text)
            except ActionParseError as exc:
                observation = f"错误: {exc}"
                step.observation = observation
                prompt_history.append(f"Observation: {observation}")
                continue

            if isinstance(action, Finish):
                return AgentResult(
                    final_answer=action.answer,
                    steps=steps,
                    prompt_history=prompt_history,
                )

            observation = self._execute_tool(action)
            step.observation = observation
            prompt_history.append(f"Observation: {observation}")

        return AgentResult(
            final_answer=None,
            steps=steps,
            prompt_history=prompt_history,
        )

    def _execute_tool(self, call: ToolCall) -> str:
        tool = self.tools.get(call.name)
        if tool is None:
            return f"错误: 未定义的工具 '{call.name}'"

        try:
            return tool(**call.kwargs)
        except TypeError as exc:
            return f"错误: 工具 '{call.name}' 参数不匹配 - {exc}"
        except Exception as exc:
            return f"错误: 工具 '{call.name}' 执行失败 - {exc}"
