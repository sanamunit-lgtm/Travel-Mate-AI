# TravelMate AI — Your Intelligent Travel Planning Agent

**Browser-only deployment · Python 3.12 · December 2026**

TravelMate AI is a conversational travel planning app. One CrewAI agent chooses
three real tools: Tavily destination search, Open-Meteo weather, and a local Python
itinerary generator. Folium displays geocoded destination city centres. User
preferences and the latest itinerary are remembered in Streamlit session state.
No database, local Python installation, VS Code, terminal, or .env file is needed.

## 1. Choose your AI provider

The project brief mentions ChatGPT, Gemini and a required Groq key. To support
all three without mixing providers or requiring multiple paid keys, the app
lets you select ONE provider for each turn.

| Provider in sidebar | Default model | Key |
| --- | --- | --- |
| Groq · GPT-OSS (default) | openai/gpt-oss-120b | Groq |
| OpenAI · ChatGPT API | gpt-6-luna | OpenAI |
| Google · Gemini | gemini-3.6-flash | Gemini |

Groq uses OpenAI's open-weight GPT-OSS, not the proprietary ChatGPT API. If a
Groq model-specific limit or eligible temporary error occurs, the agent can
attempt openai/gpt-oss-20b once. Model switching does not restore an exhausted
organization-wide quota. Each provider has its own access rules and charges or
free-tier limits. Model IDs are editable in the sidebar as availability changes.
Gemini and OpenAI are optional alternatives, not extra agents; their own key
replaces the Groq key for that turn. Every mode requires a Tavily key.

## 2. Get your API keys (in your web browser)

1. Groq (default): visit https://console.groq.com/keys, sign in, create a key.
   Check account limits at https://console.groq.com/settings/limits.
2. Tavily: visit https://app.tavily.com/, sign in, create or copy your API key.
3. Optional OpenAI: https://platform.openai.com/api-keys (API billing separate).
4. Optional Gemini: https://aistudio.google.com/apikey (check model access).
5. Open-Meteo: no key required for eligible non-commercial free use. Commercial
   usage or high traffic requires checking Open-Meteo terms and appropriate
   commercial service arrangements. See https://open-meteo.com/en/pricing.

Do not paste actual keys into source code, README, GitHub or chat messages.
Use the app's password fields. The application keeps keys in session widget
state, uses them only for the respective API and does not save them in files,
database or environment variables. No default shared key is embedded.

## 3. Deploy to GitHub and Streamlit Cloud (no terminal)

1. Download TravelMate_AI.zip and extract it on your computer.
2. Visit https://github.com and sign in. Click New repository.
3. Name it travelmate-ai. Choose public or private and create the repository.
4. In the GitHub repository, click Add file > Upload files (or the upload
   existing files link if the repository is empty).
5. Select ALL SIX extracted files directly, not the ZIP or a containing folder:
   app.py, agent.py, travel_tools.py, requirements.txt, README.md,
   test_travelmate.py. Commit changes to main.
6. Visit https://share.streamlit.io and sign in using GitHub. Click Create app,
   then choose to deploy an existing app.
7. Choose Repository: your-username/travelmate-ai, Branch: main,
   Main file path: app.py.
8. Click Advanced settings and select Python 3.12. Save settings. No Secrets
   configuration is needed because API keys are entered per browser session.
9. Click Deploy. Allow time for CrewAI and the dependencies to install.
10. In your deployed application, enter the Groq key and Tavily key in the
    sidebar. Or select Gemini/OpenAI and enter that provider's key plus Tavily.
11. Share your Streamlit app URL with users. Each user supplies their own keys.

If deployment fails, open the app's Manage app / Logs panel. Verify Python
3.12 and that requirements.txt and app.py are at the root of the repository.
Never post logs containing credentials publicly.

## 4. Try these conversation steps

- I want to visit Murree, Pakistan.
- My total budget is 20,000 PKR.
- I prefer natural places.
- Create a two-day itinerary.
- Change the trip to three days and my budget to 30,000 PKR.
- What is the next three days' weather in Murree?
- Show the current weather in Lahore, Pakistan.

The app preserves previous turns within the Streamlit session. New Chat or
Clear current chat removes all current messages and the previous itinerary.
Session keys remain available; close the session or clear the fields to remove
them. Separate browser sessions have independent state. Long-term memory is
disabled.

## 5. File guide

| File | Purpose |
| --- | --- |
| app.py | Streamlit chat, settings, short-term memory, cards, map |
| agent.py | TravelPlannerAgent, LLM providers, conversation context, fallback |
| travel_tools.py | Three tools, actual HTTPS requests, geocoding, budget calculations |
| requirements.txt | Pinned Python 3.12 dependencies |
| README.md | This browser-only deployment and usage guide |
| test_travelmate.py | Offline automated tests for developers; not needed to run in Cloud |

## 6. What is real, and what is estimated?

- The agent calls registered CrewAI tools through real model function calls.
  Tool outputs and action logs are collected from actual Python executions.
  The app does not use fabricated runtime search/weather data.
- Tavily Search uses its HTTPS API with Bearer authentication. Search snippets
  are external evidence, not independently verified facts. Open the sources
  to check opening hours, safety, travel laws and current availability.
- Weather uses Open-Meteo geocoding and forecast endpoints. Forecast times are
  location-local; data is in Celsius, km/h and percent. Up to 16 days are
  requested when necessary, but only dates actually returned are shown.
  Dates outside the forecast window produce a clear note and current weather.
- The map only uses coordinates returned from Open-Meteo/GeoNames. Pins are
  city centres, not precise attraction coordinates or routed trips. Ambiguous
  or unavailable geocoding is handled explicitly. The underlying map uses
  OpenStreetMap tiles and displays attribution.
- Itineraries are illustrative suggestions. The local tool constructs time
  blocks from duration, interests and available time, preserving unchanged
  fields when revising a previous plan. Budget breakdowns allocate the user's
  stated total, not verified travel prices. No bookings, exchange rates,
  verified availability or route travel times are generated.
- The app is a prototype with bounded tool calls and model outputs, not a
  production travel booking system or an unlimited public AI service. Search
  and weather may fail or throttle, and AI output can be imperfect.
- Per-turn prompt context is bounded. It includes recent messages, earlier
  user preferences and the last plan parameters; very long chats may lose
  older details. No persistent database or cross-session memory.

## 7. Verification

The project was installed and tested with Python 3.12, and the dependency
resolver reported no broken requirements. Offline tests cover real CrewAI
tool execution using mocked LLM HTTP responses and mocked Tavily/weather
responses, budget calculation/revision, map coordinate handling, provider
construction, fallback, conversation state, and Streamlit app startup/reset.
Mock data exists only in test_travelmate.py, never in runtime tools.
Paid/keyed live end-to-end calls still require your API keys; verify real
results once deployed. Provider model availability may change.

## Official integration references

- CrewAI LLMs: https://docs.crewai.com/v1.15.55/en/concepts/llms
- CrewAI custom tools: https://docs.crewai.com/en/learn/create-custom-tools
- Groq: https://console.groq.com/docs/openai
- Groq tool calling: https://console.groq.com/docs/tool-use/overview
- OpenAI: https://developers.openai.com/api/docs/models/gpt-6-luna
- Gemini: https://docs.cloud.google.com/gemini/platform/models/gemini/3-6-flash
- Tavily: https://docs.tavily.com/documentation/api-reference/endpoint/search
- Open-Meteo forecast: https://open-meteo.com/en/docs
- Open-Meteo geocoding: https://open-meteo.com/en/docs/geocoding-api
- Open-Meteo pricing: https://open-meteo.com/en/pricing
- Folium: https://python-visualization.github.io/folium/latest/
- Streamlit-Folium: https://pypi.org/project/streamlit-folium/0.28.1/
- Streamlit deploy: https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/deploy
