"""TravelMate AI — Streamlit chat interface. No database or stored credentials."""
import html
from uuid import uuid4

import streamlit as st
from agent import PROVIDERS, respond
import folium
from streamlit_folium import st_folium

CSS = """
<style>
.stApp { background: var(--background-color); }
.block-container { max-width: 1050px; padding-top: 2rem; padding-bottom: 2rem; }
[data-testid="stSidebar"] {border-right: 1px solid rgba(125,145,160,.22);}
[data-testid="stChatMessage"] {border-radius: 16px; border:1px solid rgba(125,145,160,.20); padding:1.1rem; margin-bottom: .9rem;}
[data-testid="stMetric"] {border:1px solid rgba(125,145,160,.25); border-radius:14px; padding: .8rem;}
.tm-hero {padding: 2.2rem 1.6rem; border-radius: 22px; background: linear-gradient(125deg,#073D47,#126B70 58%,#0B455A); color:white; margin: .5rem 0 1.4rem;}
.tm-hero h1 {font-size: clamp(1.65rem, 4vw, 2.65rem); line-height:1.15; color: white; margin:0 0 .6rem;}
.tm-hero p {color:#D8F3F1; margin:0; font-size:1.03rem;}
.stButton > button {border-radius:12px; font-weight:600; min-height:2.6rem;}
[data-testid="stChatInput"] {border-radius:18px;}
</style>
"""

PROMPTS = [
    ("🌿 Nature escape", "Plan a two-day trip to Murree, Pakistan. Budget 20,000 PKR for one traveler; I prefer nature."),
    ("🏛 Culture & history", "Create a three-day itinerary for Islamabad, Pakistan, with a total budget of 25,000 PKR and historical places."),
    ("☀ Weather check", "What is the current weather and next three days' forecast in Lahore, Pakistan?"),
    ("🍽 Discover a city", "Suggest tourist attractions and restaurants in Istanbul, Türkiye, with reliable sources."),
]


def init_chat(state):
    if "messages" not in state:
        state["messages"] = []
    if "last_plan" not in state:
        state["last_plan"] = None
    if "chat_id" not in state:
        state["chat_id"] = uuid4().hex
    if "llm_status" not in state:
        state["llm_status"] = "Not tested"
    if "search_status" not in state:
        state["search_status"] = "Not tested"
    if "weather_status" not in state:
        state["weather_status"] = "Not requested"


def reset_chat(state):
    # Keys and model settings remain session-scoped; all conversation data is gone.
    state["messages"] = []
    state["last_plan"] = None
    state["chat_id"] = uuid4().hex
    state["llm_status"] = "Not tested"
    state["search_status"] = "Not tested"
    state["weather_status"] = "Not requested"


def commit_turn(state, prompt, answer):
    state["messages"].append({"role": "user", "content": prompt})
    state["messages"].append(answer)
    if answer.get("plan"):
        state["last_plan"] = answer["plan"]
    state["llm_status"] = "Responded" if answer.get("success") else "Last request failed"
    for log in answer.get("logs", []):
        if log["tool"] == "Destination search":
            state["search_status"] = log["status"]
        elif log["tool"] == "Weather checker":
            state["weather_status"] = log["status"]


def fmt_number(value, suffix=""):
    return "—" if value is None else f"{value:,.1f}{suffix}"


def render_map(markers, key):
    if not markers:
        return
    st.markdown("#### Destination map")
    st.caption("Verified geocoder city-centre markers, not exact attraction locations or a routed journey.")
    m = folium.Map(location=[markers[0]["lat"], markers[0]["lon"]], zoom_start=11,
                   tiles="OpenStreetMap", control_scale=True)
    bounds = []
    for place in markers:
        coords = [place["lat"], place["lon"]]
        bounds.append(coords)
        name = html.escape(place["name"])
        display = html.escape(", ".join(x for x in (place["region"], place["country"]) if x))
        folium.Marker(coords, tooltip=name,
                      popup=folium.Popup(f"<b>{name}</b><br>{display}<br>City centre", max_width=240),
                      icon=folium.Icon(color="darkblue", icon="info-sign")).add_to(m)
    if len(bounds) > 1:
        m.fit_bounds(bounds, padding=(25,25))
    # Empty returned objects means dragging/zooming does not trigger chat calls.
    st_folium(m, key=key, height=360, use_container_width=True, returned_objects=[])
    st.caption("Coordinates: Open-Meteo geocoding / GeoNames. Map: © OpenStreetMap contributors.")


def render_plan(plan):
    st.markdown("#### Your travel plan")
    a, b, c = st.columns(3)
    a.metric("Destination", plan["destination"])
    b.metric("Duration", f"{plan['days']} days")
    c.metric("Total group budget", f"{plan['currency']} {plan['budget']:,.2f}" if plan["budget"] is not None else "Not provided")
    st.caption(f"{plan['travelers']} traveler(s) · {plan['hours_per_day']} hours/day · {plan['interests']}" + (f" · Starts {plan['start_date']}" if plan.get("start_date") else ""))
    for day in plan["schedule"]:
        with st.container(border=True):
            st.markdown(f"**Day {day['day']}**")
            for slot in day["slots"]:
                st.write(f"{slot['time']}  ·  {slot['activity']}")
    if plan["allocations"]:
        st.markdown("#### Estimated budget allocation")
        st.caption("Illustrative distribution of your stated total, not verified prices.")
        for item in plan["allocations"]:
            st.write(f"{item['category']} — {plan['currency']} {item['amount']:,.2f}")
            st.progress(item["share"]/100)
    st.info(plan["note"])


def render_weather(weather):
    for w in weather:
        with st.container(border=True):
            st.markdown("#### Weather · " + w["place"]["name"])
            st.caption(f"Local model time: {w['time']} · {w['timezone']}")
            a,b,c = st.columns(3)
            a.metric("Temperature", fmt_number(w["temperature"], " °C"))
            b.metric("Conditions", w["condition"])
            c.metric("Wind", fmt_number(w["wind"], " km/h"))
            st.write(w["suggestion"])
            if w["forecast"]:
                for day in w["forecast"]:
                    with st.container(border=True):
                        st.write(f"**{day['date']}** · {day['condition']}")
                        st.caption(f"Low {fmt_number(day['low'], ' °C')} / High {fmt_number(day['high'], ' °C')} · Rain chance {fmt_number(day['rain_probability'], '%')}")
            st.caption(w["note"])
            st.markdown("Source: [Open-Meteo](https://open-meteo.com/) · CC BY 4.0")


def render_answer(message, index, chat_id):
    st.markdown(message["content"])
    if message.get("model"):
        st.caption("Model: " + message["model"])
    if message.get("plan"):
        render_plan(message["plan"])
    if message.get("weather"):
        render_weather(message["weather"])
    if message.get("markers"):
        render_map(message["markers"], f"map_{chat_id}_{index}")
    if message.get("sources"):
        with st.expander(f"Sources & destination discoveries ({len(message['sources'])})", expanded=True):
            st.caption("Tavily retrieved these actual results. Open the original pages to verify details.")
            for source in message["sources"]:
                st.write(f"[{source['id']}] {source['title']}")
                st.caption(source["snippet"])
                st.link_button("Open source", source["url"])
    if message.get("logs"):
        with st.expander("Tool activity"):
            for log in message["logs"]:
                st.write(f"**{log['tool']} · {log['status']}** — {log['detail']}")


def main():
    st.set_page_config(page_title="TravelMate AI | Travel planning", page_icon="🧭", layout="wide")
    st.markdown(CSS, unsafe_allow_html=True)
    init_chat(st.session_state)
    with st.sidebar:
        st.title("🧭 TravelMate AI")
        st.caption("Your intelligent travel planning agent")
        if st.button("＋ New chat", type="primary", use_container_width=True):
            reset_chat(st.session_state)
            st.rerun()
        if st.button("Clear current chat", use_container_width=True):
            reset_chat(st.session_state)
            st.rerun()
        st.divider()
        st.markdown("**Memory**")
        st.success("Short-term memory active")
        st.caption(f"{len(st.session_state.messages)//2} conversation turns · session only")
        st.caption("Long-term memory disabled")
        st.divider()
        st.subheader("Connection settings")
        provider = st.selectbox("AI provider", list(PROVIDERS), key="provider")
        default_model = PROVIDERS[provider]
        model = st.text_input("Model ID", value=default_model, key="model_" + provider).strip()
        label = {"Groq · GPT-OSS":"Groq API key", "OpenAI · ChatGPT API":"OpenAI API key",
                 "Google · Gemini":"Gemini API key"}[provider]
        ai_key = st.text_input(label, type="password", key="key_" + provider).strip()
        tavily = st.text_input("Tavily API key", type="password", key="tavily_key").strip()
        fallback = st.toggle("Groq automatic fallback", value=True) if provider == "Groq · GPT-OSS" else False
        st.caption("Model key: " + ("provided (not live-verified)" if ai_key else "missing"))
        st.caption("Tavily key: " + ("provided (not live-verified)" if tavily else "missing"))
        st.caption("Last model request: " + st.session_state.llm_status)
        st.caption("Last Tavily search: " + st.session_state.search_status)
        st.caption("Open-Meteo: no key required · " + st.session_state.weather_status)
        st.markdown("[Groq key](https://console.groq.com/keys) · [Tavily key](https://app.tavily.com/)  \n[OpenAI key](https://platform.openai.com/api-keys) · [Gemini key](https://aistudio.google.com/apikey)")
        st.caption("Keys stay in this session and are sent only to their respective API. Don't enter confidential information.")

    ready = bool(ai_key and tavily and model)
    st.markdown("### TravelMate AI")
    if not ready:
        st.warning("Add your AI provider key and Tavily key in the sidebar to start chatting.")
    suggested = None
    if not st.session_state.messages:
        st.markdown('<div class="tm-hero"><h1>Where would you like to go?</h1><p>Discover destinations, check the weather, and build a trip around your interests and budget.</p></div>', unsafe_allow_html=True)
        st.markdown("**Start with a travel idea**")
        for i in range(0, len(PROMPTS), 2):
            columns = st.columns(2)
            for col, (title, prompt) in zip(columns, PROMPTS[i:i+2]):
                with col:
                    with st.container(border=True):
                        st.markdown(f"**{title}**")
                        st.caption(prompt)
                        if st.button("Use this prompt", key="prompt_"+str(i)+title, disabled=not ready, use_container_width=True):
                            suggested = prompt
    for index, message in enumerate(st.session_state.messages):
        with st.chat_message(message["role"], avatar="🧭" if message["role"] == "assistant" else None):
            if message["role"] == "assistant":
                render_answer(message, index, st.session_state.chat_id)
            else:
                st.markdown(message["content"])
    entered = st.chat_input("Ask about a destination, a forecast, or your next itinerary…",
                            disabled=not ready, max_chars=2500)
    prompt = (entered or suggested or "").strip()
    if prompt and ready:
        # Capture history before appending latest turn. No model request on normal rerun.
        history = list(st.session_state.messages)
        with st.chat_message("user"):
            st.markdown(prompt)
        with st.chat_message("assistant", avatar="🧭"):
            with st.spinner("TravelMate is planning your trip…"):
                answer = respond(prompt, history, st.session_state.last_plan, provider, model,
                                 ai_key, tavily, fallback)
        commit_turn(st.session_state, prompt, answer)
        st.rerun()


if __name__ == "__main__":
    main()
