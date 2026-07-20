import unittest

from travel_agent.agent import Agent
from travel_agent.llm import ScriptedTravelLLM
from travel_agent.tools import build_tools


class AgentTests(unittest.TestCase):
    def test_mock_agent_finishes_travel_task(self):
        agent = Agent(
            llm=ScriptedTravelLLM(),
            tools=build_tools(live_weather=False),
            max_steps=5,
        )

        result = agent.run("你好，请帮我查询一下今天北京的天气，然后推荐一个景点。")

        self.assertIsNotNone(result.final_answer)
        self.assertLessEqual(len(result.steps), 5)
        self.assertIn("北京", result.final_answer)


if __name__ == "__main__":
    unittest.main()
