from __future__ import annotations

import ast
import re
from dataclasses import dataclass


@dataclass(frozen=True)
class ToolCall:
    name: str
    kwargs: dict[str, str]


@dataclass(frozen=True)
class Finish:
    answer: str


Action = ToolCall | Finish


class ActionParseError(ValueError):
    """Raised when an LLM action cannot be parsed safely."""


def extract_thought_action(text: str) -> str:
    """Keep the first Thought-Action pair if the model returns extra text."""
    match = re.search(
        r"(Thought:.*?Action:.*?)(?=\n\s*(?:Thought:|Action:|Observation:)|\Z)",
        text,
        re.DOTALL,
    )
    return match.group(1).strip() if match else text.strip()


def extract_action_line(text: str) -> str:
    match = re.search(r"^Action:\s*(.*)$", text, re.MULTILINE | re.DOTALL)
    if not match:
        raise ActionParseError(
            "未能解析到 Action 字段。请确保回复遵循 'Thought: ... Action: ...'。"
        )
    return match.group(1).strip()


def parse_action(action: str) -> Action:
    finish_match = re.fullmatch(r"Finish\[(.*)\]", action, re.DOTALL)
    if finish_match:
        return Finish(answer=finish_match.group(1).strip())

    try:
        tree = ast.parse(action, mode="eval")
    except SyntaxError as exc:
        raise ActionParseError(f"Action 语法错误: {action}") from exc

    if not isinstance(tree.body, ast.Call) or not isinstance(tree.body.func, ast.Name):
        raise ActionParseError(f"Action 必须是工具调用或 Finish: {action}")

    kwargs: dict[str, str] = {}
    for keyword in tree.body.keywords:
        if keyword.arg is None:
            raise ActionParseError("工具调用不支持 **kwargs。")
        if not isinstance(keyword.value, ast.Constant) or not isinstance(
            keyword.value.value, str
        ):
            raise ActionParseError("工具参数目前只支持字符串字面量。")
        kwargs[keyword.arg] = keyword.value.value

    if tree.body.args:
        raise ActionParseError("工具调用请使用命名参数，例如 city=\"北京\"。")

    return ToolCall(name=tree.body.func.id, kwargs=kwargs)
