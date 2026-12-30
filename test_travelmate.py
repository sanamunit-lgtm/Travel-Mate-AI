"""Offline tests: all network responses are mocked, no keys are required."""
import json
import unittest
from types import SimpleNamespace
from unittest.mock import patch, Mock

import httpx
from travel_tools import TurnTools, make_itinerary, geocode
import agent
import app

CITY = {"name": "Islamabad", "admin1": "Islamabad", "country": "Pakistan",
        "country_code": "PK", "latitude": 33.72148, "longitude": 73.04329}
WEATHER = {"timezone": "Asia/Karachi", "current": {"time": "2026-12-30T09:00",
           "temperature_2m": 12.5, "weather_code": 2, "wind_speed_10m": 6},
           "daily": {"time": ["2026-12-30", "2026-12-31"], "weather_code": [2, 61],
                     "temperature_2m_max": [19, 17], "temperature_2m_min": [8, 7],
                     "precipitation_probability_max": [10, 80]}}
SEARCH = {"results": [{"title": "Example attraction", "url": "https://example.org/travel",
                       "content": "Example travel evidence used only in offline tests."}]}


def response(data):
    result = Mock()
    result.json.return_value = data
    return result


def fake_get(url, **kwargs):
    if "geocoding" in url:
        return response({"results": [CITY]})
    return response(WEATHER)


class TravelTests(unittest.TestCase):
    def test_budget_and_revision(self):
        p = make_itinerary(destination="Islamabad", days=3, budget=25000, currency="PKR",
                           interests="history,nature", hours_per_day=6, travelers=1)
        self.assertEqual(len(p["schedule"]), 3)
        self.assertEqual(sum(x["amount"] for x in p["allocations"]), 25000)
        q = make_itinerary(p, days=2, budget=20000)
        self.assertEqual(q["destination"], "Islamabad")
        self.assertEqual(q["interests"], "history,nature")
        self.assertEqual(q["days"], 2)
        self.assertEqual(q["budget"], 20000)
        self.assertEqual(sum(x["amount"] for x in q["allocations"]), 20000)
        with self.assertRaises(ValueError):
            make_itinerary(destination="Murree", days=-1)
        with self.assertRaises(ValueError):
            make_itinerary(destination="Murree", days=2, budget=float("nan"), currency="PKR")

    @patch("travel_tools.requests.get", side_effect=fake_get)
    @patch("travel_tools.requests.post", return_value=response(SEARCH))
    def test_tavily_and_weather(self, post, get):
        tools = TurnTools("test-key")
        text = tools.destination_search("Islamabad attractions", "Islamabad", "PK")
        self.assertIn("https://example.org", text)
        self.assertEqual(post.call_args.kwargs["headers"]["Authorization"], "Bearer test-key")
        self.assertEqual(len(tools.markers), 1)
        result = json.loads(tools.weather_checker("Islamabad", "PK", 2))
        self.assertEqual(result["temperature"], 12.5)
        self.assertEqual(len(result["forecast"]), 2)
        self.assertEqual(len(tools.markers), 1)
        outside = json.loads(tools.weather_checker("Islamabad", "PK", 3, "2027-03-01"))
        self.assertFalse(outside["forecast"])
        self.assertIn("outside", outside["note"])
        self.assertEqual([x["status"] for x in tools.logs], ["Success"]*3)

    @patch("travel_tools.requests.get", return_value=response({"results": []}))
    @patch("travel_tools.requests.post", return_value=response({"results": []}))
    def test_missing_coordinates_and_sources(self, post, get):
        t = TurnTools("test")
        self.assertIn("No exact", t.weather_checker("Missing"))
        self.assertFalse(t.markers)
        self.assertIn("results", t.destination_search("missing"))
        self.assertEqual(t.sources, [])

    def test_chat_memory_and_reset(self):
        state = {}
        app.init_chat(state)
        for text in ("I want to visit Murree.", "Budget 20,000 PKR.", "I prefer nature."):
            app.commit_turn(state, text, {"role":"assistant", "content":"Okay", "success":True})
        context = agent.compact_context(state["messages"], None)
        for text in ("Murree", "20,000 PKR", "nature"):
            self.assertIn(text, context)
        original = state["chat_id"]
        state["last_plan"] = {"destination":"Murree"}
        app.reset_chat(state)
        self.assertNotEqual(original, state["chat_id"])
        self.assertEqual(state["messages"], [])
        self.assertIsNone(state["last_plan"])

    def test_provider_construction(self):
        # Eager client constructors run, but no network call is made.
        for provider, model in agent.PROVIDERS.items():
            llm = agent.build_llm(provider, model, "test-key-not-real")
            self.assertTrue(llm)

    @patch("travel_tools.requests.get", side_effect=fake_get)
    @patch("travel_tools.requests.post", return_value=response(SEARCH))
    def test_crewai_real_tool_loop_mocked_http(self, post, get):
        calls = []
        commands = [
            ("destination_search", {"query":"Islamabad attractions", "destination":"Islamabad", "country_code":"PK"}),
            ("weather_checker", {"destination":"Islamabad","country_code":"PK","forecast_days":2,"start_date":""}),
            ("itinerary_generator", {"destination":"Islamabad","days":3,"budget":25000,"currency":"PKR","interests":"nature","hours_per_day":7,"activities":"Park","travelers":1,"start_date":"","lodging":""}),
        ]
        def send(client, request, *args, **kwargs):
            self.assertEqual(request.url.host, "api.groq.com")
            payload = json.loads(request.content)
            self.assertEqual(payload["model"], agent.GROQ_PRIMARY)
            self.assertFalse(any("name" in m for m in payload["messages"]))
            self.assertNotIn("tavily-secret", json.dumps(payload))
            calls.append(payload)
            i = len(calls)-1
            if i < len(commands):
                target, args = commands[i]
                names = [t["function"]["name"] for t in payload["tools"]]
                self.assertIn(target, names)
                message = {"role":"assistant","content":None,"tool_calls":[{"id":f"call_{i}","type":"function",
                            "function":{"name":target,"arguments":json.dumps(args)}}]}
                reason = "tool_calls"
            else:
                message = {"role":"assistant","content":"Here is a three-day plan [1]."}
                reason = "stop"
            return httpx.Response(200, request=request, json={
                "id": f"chatcmpl-{i}", "object":"chat.completion", "created":1,
                "model":payload["model"], "choices":[{"index":0,"message":message,"finish_reason":reason}],
                "usage":{"prompt_tokens":100,"completion_tokens":20,"total_tokens":120}})
        with patch.object(httpx.Client,"send",send):
            answer = agent.respond("Plan Islamabad for 3 days, weather and sights", [], None,
                                   "Groq · GPT-OSS", agent.GROQ_PRIMARY, "test-key", "tavily-secret")
        self.assertTrue(answer["success"], answer["content"])
        self.assertEqual(len(calls),4)
        self.assertEqual(len(answer["logs"]),3)
        self.assertEqual(answer["plan"]["days"],3)
        self.assertEqual(len(answer["weather"]),1)
        self.assertEqual(len(answer["sources"]),1)

    @patch.object(agent,"run_single_agent",side_effect=[RuntimeError("429 rate_limit_exceeded"),"Ready"])
    def test_fallback(self, run):
        result=agent.respond("Hello",[],None,"Groq · GPT-OSS",agent.GROQ_PRIMARY,"test","test")
        self.assertTrue(result["success"])
        self.assertEqual(result["model"],agent.GROQ_FALLBACK)
        self.assertEqual(run.call_count,2)

    def test_streamlit_start_and_new_chat(self):
        from streamlit.testing.v1 import AppTest
        at = AppTest.from_file("app.py", default_timeout=30).run()
        self.assertFalse(at.exception)
        self.assertTrue(any("New chat" in b.label for b in at.button))
        old = at.session_state["chat_id"]
        next(b for b in at.button if "New chat" in b.label).click().run()
        self.assertFalse(at.exception)
        self.assertNotEqual(old, at.session_state["chat_id"])


if __name__ == "__main__":
    unittest.main()
