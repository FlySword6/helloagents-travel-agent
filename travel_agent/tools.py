from __future__ import annotations

import os
from urllib.parse import quote

PLACEHOLDER_API_KEYS = {
    "your_tavily_api_key_here",
    "your_api_key_here",
    "your-api-key-here",
    "your api key here",
}


def get_weather(city: str, *, live: bool = False) -> str:
    """Query weather from wttr.in, with a deterministic fallback for learning."""
    if not live:
        return f"{city}当前天气:Sunny，气温26摄氏度"

    try:
        import requests

        url = f"https://wttr.in/{quote(city)}"
        response = requests.get(url, params={"format": "j1"}, timeout=10)
        response.raise_for_status()
        data = response.json()
        current_condition = data["current_condition"][0]
        weather_desc = current_condition["weatherDesc"][0]["value"]
        temp_c = current_condition["temp_C"]
        return f"{city}当前天气:{weather_desc}，气温{temp_c}摄氏度"
    except Exception as exc:
        return f"错误: 查询天气失败，已回退到示例天气。原因: {exc}"


def get_attraction(city: str, weather: str) -> str:
    """Recommend attractions via Tavily when configured, otherwise use local fallback."""
    api_key = _get_real_api_key("TAVILY_API_KEY")
    if api_key:
        try:
            from tavily import TavilyClient

            tavily = TavilyClient(api_key=api_key)
            query = f"'{city}' 在'{weather}'天气下最值得去的旅游景点推荐及理由"
            response = tavily.search(
                query=query,
                search_depth="basic",
                include_answer=True,
            )
            if response.get("answer"):
                return response["answer"]

            formatted_results = [
                f"- {result['title']}: {result['content']}"
                for result in response.get("results", [])
            ]
            if formatted_results:
                return "根据搜索，为您找到以下信息:\n" + "\n".join(formatted_results)
        except ImportError:
            return _fallback_attraction(city, weather)
        except Exception as exc:
            return f"{_fallback_attraction(city, weather)}\n（Tavily 搜索暂不可用，已使用本地兜底推荐。原因: {exc}）"

    return _fallback_attraction(city, weather)


def _get_real_api_key(name: str) -> str | None:
    value = os.environ.get(name, "").strip()
    if not value:
        return None

    normalized = value.lower()
    if normalized in PLACEHOLDER_API_KEYS:
        return None
    if normalized.startswith("your_") or normalized.startswith("your "):
        return None
    if value.startswith("你的") or value.startswith("请填写"):
        return None

    return value


def _fallback_attraction(city: str, weather: str) -> str:
    normalized = weather.lower()
    if any(word in normalized for word in ["rain", "雨", "snow", "雪"]):
        return (
            f"{city}当前天气不太适合长时间户外活动，推荐优先考虑博物馆、美术馆、"
            "历史展馆等室内景点；如果在北京，可以考虑国家博物馆或首都博物馆。"
        )

    return (
        f"{city}在晴朗或温和天气下适合户外游览。若在北京，推荐颐和园，"
        "可以欣赏湖景和皇家园林；也可以考虑天坛公园，路线轻松且文化氛围浓。"
    )


def build_tools(*, live_weather: bool = False) -> dict[str, object]:
    return {
        "get_weather": lambda city: get_weather(city, live=live_weather),
        "get_attraction": get_attraction,
    }
