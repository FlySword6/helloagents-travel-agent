import unittest

from travel_agent.actions import Finish, ToolCall, parse_action


class ActionParserTests(unittest.TestCase):
    def test_parse_tool_call(self):
        action = parse_action('get_weather(city="北京")')

        self.assertEqual(action, ToolCall(name="get_weather", kwargs={"city": "北京"}))

    def test_parse_finish(self):
        action = parse_action("Finish[今天适合去颐和园。]")

        self.assertEqual(action, Finish(answer="今天适合去颐和园。"))


if __name__ == "__main__":
    unittest.main()
