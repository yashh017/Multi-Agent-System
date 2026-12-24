"""Streamlit Web UI for the 5-Agent xAI Grok Multi-Agent System."""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any

import streamlit as st

# Ensure local package imports work regardless of the working directory.
PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from agents.intermediator import MultiAgentSystem
from agents.remote_facts_research import RemoteAgentError
from core.config import (
    AVAILABLE_MODELS,
    DEFAULT_XAI_BASE_URL,
    GROQ_BASE_URL,
    GROQ_MODELS,
    Settings,
    is_groq_key,
)
from core.llm_client import GrokClientError
from core.registry import INTERMEDIATOR_META, SPECIALIST_METADATA
from core.schemas import AgentId, OrchestrationResult
from tools.code_review_tools import CodeReviewToolset
from tools.hospitality_tools import HospitalityToolset
from tools.incident_tools import IncidentToolset
from tools.research_tools import ResearchToolset

st.set_page_config(
    page_title="5-Agent AI Hub (Grok / xAI)",
    page_icon="🧭",
    layout="wide",
    initial_sidebar_state="expanded",
)

CUSTOM_CSS = """
<style>
    .hub-header {
        padding: 1rem 1.25rem;
        border-radius: 12px;
        border: 1px solid rgba(99, 102, 241, 0.25);
        background: linear-gradient(135deg, rgba(99, 102, 241, 0.12), rgba(14, 165, 233, 0.08));
        margin-bottom: 1rem;
    }
    .hub-header h1 {
        margin: 0 0 0.25rem 0;
        font-size: 1.65rem;
    }
    .hub-header p {
        margin: 0;
        opacity: 0.85;
        font-size: 0.95rem;
    }
    .route-badge {
        display: inline-flex;
        align-items: center;
        gap: 0.4rem;
        padding: 0.25rem 0.65rem;
        border-radius: 999px;
        font-size: 0.82rem;
        font-weight: 600;
        margin-bottom: 0.45rem;
        color: #ffffff;
    }
    .agent-card {
        border-radius: 10px;
        padding: 0.65rem 0.8rem;
        margin-bottom: 0.5rem;
        border: 1px solid rgba(148, 163, 184, 0.28);
        background: rgba(148, 163, 184, 0.06);
        font-size: 0.85rem;
    }
    .agent-card.active {
        border-width: 2px;
        background: rgba(99, 102, 241, 0.12);
    }
    .flow-grid {
        display: grid;
        grid-template-columns: repeat(4, minmax(0, 1fr));
        gap: 0.75rem;
        margin-top: 0.75rem;
    }
    .flow-node {
        border-radius: 12px;
        padding: 0.9rem;
        border: 1px solid rgba(148, 163, 184, 0.35);
        background: rgba(148, 163, 184, 0.07);
    }
    .flow-router {
        border-radius: 12px;
        padding: 1rem;
        text-align: center;
        border: 2px solid #6366F1;
        background: rgba(99, 102, 241, 0.12);
        max-width: 480px;
        margin: 0 auto 0.5rem auto;
    }
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


def _init_session_state() -> None:
    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "last_agent_id" not in st.session_state:
        st.session_state.last_agent_id = None
    if "pending_prompt" not in st.session_state:
        st.session_state.pending_prompt = None
    if "research_tools" not in st.session_state:
        st.session_state.research_tools = ResearchToolset()
    if "hospitality_tools" not in st.session_state:
        st.session_state.hospitality_tools = HospitalityToolset()
    if "code_review_tools" not in st.session_state:
        st.session_state.code_review_tools = CodeReviewToolset()
    if "incident_tools" not in st.session_state:
        st.session_state.incident_tools = IncidentToolset()


def _build_system(api_key: str, model: str, base_url: str) -> MultiAgentSystem:
    settings = Settings.from_env(
        api_key_override=api_key,
        model_override=model,
        base_url_override=base_url,
    )
    return MultiAgentSystem(
        settings=settings,
        research_tools=st.session_state.research_tools,
        hospitality_tools=st.session_state.hospitality_tools,
        code_review_tools=st.session_state.code_review_tools,
        incident_tools=st.session_state.incident_tools,
    )


def _history_for_context() -> list[dict[str, str]]:
    return [
        {"role": msg["role"], "content": msg["content"]}
        for msg in st.session_state.messages[-8:]
    ]


def _render_result_metadata(result: OrchestrationResult) -> None:
    routing = result.routing
    meta = SPECIALIST_METADATA[routing.selected_agent]
    confidence_pct = int(round(routing.confidence * 100))

    if result.clarification_only:
        st.markdown(
            f'<div class="route-badge" style="background:{INTERMEDIATOR_META.color};">'
            f"{INTERMEDIATOR_META.icon} {INTERMEDIATOR_META.name} &bull; Needs Clarification</div>",
            unsafe_allow_html=True,
        )
    else:
        display_name = result.response.agent_name if result.response else meta.name
        mode_tag = ""
        if result.facts_mode == "check":
            mode_tag = " &bull; Fact Check"
        elif result.facts_mode == "research":
            mode_tag = " &bull; Research"
        badge_color = "#D97706" if result.fallback_used else meta.color
        badge_icon = "⚠️" if result.fallback_used else meta.icon
        fallback_tag = " &bull; Fallback" if result.fallback_used else ""
        st.markdown(
            f'<div class="route-badge" style="background:{badge_color};">'
            f"{INTERMEDIATOR_META.icon} &rarr; {badge_icon} {display_name}"
            f"{mode_tag}{fallback_tag} &bull; {confidence_pct}% confidence</div>",
            unsafe_allow_html=True,
        )
        if result.fallback_used and result.fallback_reason:
            st.caption(
                f"Primary specialist unavailable — answered via fallback. See trace for details."
            )

    with st.expander("🧭 Routing & Execution Trace", expanded=False):
        if result.fallback_used and result.fallback_reason:
            st.warning(f"**Fallback Reason:** {result.fallback_reason}")
        c1, c2, c3 = st.columns(3)
        c1.metric("Router Latency", f"{result.routing_latency_ms:.0f} ms")
        specialist_ms = result.response.latency_ms if result.response else 0.0
        c2.metric("Specialist Latency", f"{specialist_ms:.0f} ms")
        tool_count = len(result.response.tool_calls) if result.response else 0
        c3.metric("Tool Calls", str(tool_count))

        st.markdown(f"**Intent:** {routing.extracted_intent}")
        if result.facts_mode:
            mode_label = "Fact Check (`check`)" if result.facts_mode == "check" else "Research (`research`)"
            st.markdown(f"**Selected Mode:** {mode_label}")
        st.markdown(f"**Rationale:** {routing.rationale}")
        if routing.key_entities:
            st.markdown("**Entities:** " + ", ".join(f"`{e}`" for e in routing.key_entities))

        if result.response and result.response.tool_calls:
            st.divider()
            st.markdown("**Tool Invocations**")
            for idx, call in enumerate(result.response.tool_calls, start=1):
                status = "❌ Error" if call.error else "✅ OK"
                st.markdown(
                    f"`#{idx}` **{call.tool_name}** — {status} ({call.duration_ms:.1f} ms)"
                )
                st.json(
                    {
                        "arguments": call.arguments,
                        "result" if not call.error else "error": (
                            call.result if not call.error else call.error
                        ),
                    },
                    expanded=False,
                )


def _render_sidebar() -> tuple[str, str, str]:
    with st.sidebar:
        st.markdown("## ⚙️ Configuration")
        default_key = os.getenv("XAI_API_KEY", "")
        api_key = st.text_input(
            "API Key (xAI or Groq)",
            value=default_key,
            type="password",
            help="Loaded from XAI_API_KEY env/.env if set. Never saved to disk by the UI.",
        )
        groq = is_groq_key(api_key)
        models = GROQ_MODELS if groq else AVAILABLE_MODELS
        default_model = os.getenv("GROK_MODEL", models[0])
        model_index = models.index(default_model) if default_model in models else 0
        model = st.selectbox("Model", models, index=model_index)
        default_base_url = os.getenv("XAI_BASE_URL", DEFAULT_XAI_BASE_URL)
        if groq and "api.x.ai" in default_base_url:
            default_base_url = GROQ_BASE_URL
        with st.expander("Advanced Endpoint", expanded=False):
            base_url = st.text_input(
                "API Base URL",
                value=default_base_url,
                help="OpenAI-compatible endpoint, chosen from the key type.",
            )

        if api_key.strip():
            st.success("API key configured — ready to route queries.")
        else:
            st.warning("Enter an xAI or Groq API key to send live queries.")

        env_settings = Settings.from_env()
        if env_settings.has_remote_facts_agent:
            st.info("Facts & Research Agent: **Remote API connected**")
        else:
            st.caption("Facts & Research Agent: Local built-in (set `FACTS_AGENT_API_URL` & `FACTS_AGENT_API_KEY` in `.env` to use remote).")

        st.divider()
        st.markdown("## 🧩 The 5 Agents")
        st.markdown(
            f'<div class="agent-card" style="border-color:{INTERMEDIATOR_META.color};">'
            f"<strong>{INTERMEDIATOR_META.icon} {INTERMEDIATOR_META.name}</strong><br/>"
            f"<span>{INTERMEDIATOR_META.short_description}</span></div>",
            unsafe_allow_html=True,
        )
        for agent_id, meta in SPECIALIST_METADATA.items():
            is_active = st.session_state.last_agent_id == agent_id.value
            active_cls = " active" if is_active else ""
            border_style = f"border-color:{meta.color};" if is_active else ""
            tag = " &nbsp;• <em>Last used</em>" if is_active else ""
            st.markdown(
                f'<div class="agent-card{active_cls}" style="{border_style}">'
                f"<strong>{meta.icon} {meta.name}</strong>{tag}<br/>"
                f"<span>{meta.short_description}</span></div>",
                unsafe_allow_html=True,
            )

        st.divider()
        st.markdown("## ⚡ Try Sample Queries")
        for agent_id, meta in SPECIALIST_METADATA.items():
            if st.button(
                f"{meta.icon} {meta.name}",
                key=f"sample_{agent_id.value}",
                use_container_width=True,
            ):
                st.session_state.pending_prompt = meta.sample_prompt

        st.divider()
        col_a, col_b = st.columns(2)
        if col_a.button("Clear Chat", use_container_width=True):
            st.session_state.messages = []
            st.session_state.last_agent_id = None
            st.rerun()
        if col_b.button("Reset Demo Data", use_container_width=True):
            st.session_state.hospitality_tools.reset()
            st.session_state.incident_tools.reset()
            st.toast("Demo bookings and incident tickets reset.")

    return api_key, model, base_url


def _finalize_result(result: OrchestrationResult) -> None:
    """Render and persist an orchestration result into chat history."""
    _render_result_metadata(result)
    if result.clarification_only:
        answer = result.routing.clarification_question
        st.session_state.last_agent_id = None
    else:
        assert result.response is not None
        answer = result.response.answer
        st.session_state.last_agent_id = result.response.agent_id.value

    st.markdown(answer)
    st.session_state.messages.append(
        {
            "role": "assistant",
            "content": answer,
            "result": result.model_dump(mode="json"),
        }
    )


def _render_chat_tab(api_key: str, model: str, base_url: str) -> None:
    if not st.session_state.messages:
        st.info(
            "Ask any question below—the **Intermediator Agent** will analyze your intent, "
            "route it to the single best specialist agent, and automatically choose **Fact Check** "
            "vs **Research** for Facts & Research queries."
        )

    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            stored_result: dict[str, Any] | None = message.get("result")
            if stored_result is not None:
                _render_result_metadata(OrchestrationResult.model_validate(stored_result))
            st.markdown(message["content"])

    typed_prompt = st.chat_input(
        "Ask about facts/research, hotels & dining, code review, or an incident..."
    )
    prompt = typed_prompt or st.session_state.pending_prompt
    st.session_state.pending_prompt = None

    if not prompt:
        return

    with st.chat_message("user"):
        st.markdown(prompt)

    history = _history_for_context()
    st.session_state.messages.append({"role": "user", "content": prompt})

    with st.chat_message("assistant"):
        try:
            system = _build_system(api_key=api_key, model=model, base_url=base_url)
            with st.spinner("Intermediator analyzing query and delegating to specialist..."):
                result = system.ask(prompt, history=history)
        except GrokClientError as exc:
            error_msg = f"⚠️ **Configuration Error:** {exc}"
            st.error(error_msg)
            st.session_state.messages.append({"role": "assistant", "content": error_msg})
            return
        except RemoteAgentError as exc:
            error_msg = f"⚠️ **Remote Agent Error:** {exc}"
            st.error(error_msg)
            st.session_state.messages.append({"role": "assistant", "content": error_msg})
            return
        except Exception as exc:
            error_msg = f"⚠️ **Runtime Error:** `{type(exc).__name__}`: {exc}"
            st.error(error_msg)
            st.session_state.messages.append({"role": "assistant", "content": error_msg})
            return

        _finalize_result(result)


def _render_live_state_tab() -> None:
    st.markdown("### Live Stateful Tool Data")
    st.caption(
        "Bookings and incident tickets created during this chat session appear here in real time."
    )

    col1, col2 = st.columns(2)
    with col1:
        st.markdown("#### 🏨 Hospitality Reservations")
        reservations = list(st.session_state.hospitality_tools.reservations.values())
        if reservations:
            st.dataframe(reservations, use_container_width=True, hide_index=True)
        else:
            st.info("No reservations created yet. Ask the Hospitality Agent to book a room!")

    with col2:
        st.markdown("#### 🚨 Incident Tickets")
        incidents = list(st.session_state.incident_tools.incidents.values())
        if incidents:
            display_rows = [
                {
                    "incident_id": inc["incident_id"],
                    "severity": inc["severity"],
                    "status": inc["status"],
                    "service": inc["service"],
                    "title": inc["title"],
                    "updates": len(inc["timeline"]),
                }
                for inc in incidents
            ]
            st.dataframe(display_rows, use_container_width=True, hide_index=True)
        else:
            st.info("No incident tickets opened yet. Report an outage or paste error logs!")

    st.divider()
    b1, b2, b3 = st.columns(3)
    with b1:
        with st.expander("🔎 Curated Knowledge Base Topics"):
            for entry in st.session_state.research_tools._kb:
                st.markdown(f"- **{entry['topic']}** ({entry['category']})")
    with b2:
        with st.expander("🏨 Mock Hotels Catalog"):
            for hotel in st.session_state.hospitality_tools.hotels:
                min_rate = min(r["price_per_night"] for r in hotel["rooms"].values())
                st.markdown(
                    f"- **{hotel['name']}** (`{hotel['id']}`) — {hotel['city']}, "
                    f"⭐ {hotel['rating']}, from ${min_rate}/night"
                )
    with b3:
        with st.expander("🚨 Incident Runbooks"):
            for rb in st.session_state.incident_tools._runbooks:
                st.markdown(f"- **{rb['title']}** (`{rb['id']}`)")


def _render_architecture_tab() -> None:
    st.markdown("### How Routing Works")
    st.markdown(
        f"""
        <div class="flow-router">
            <strong>{INTERMEDIATOR_META.icon} {INTERMEDIATOR_META.name}</strong><br/>
            <span>Receives user query &rarr; analyzes intent &amp; entities via Grok structured JSON output &rarr;
            routes to <strong>exactly one</strong> specialist agent.</span>
        </div>
        <div style="text-align:center; font-size:1.25rem; opacity:0.7;">&#x2193; &nbsp; &#x2193; &nbsp; &#x2193; &nbsp; &#x2193;</div>
        """,
        unsafe_allow_html=True,
    )

    cards_html = []
    for meta in SPECIALIST_METADATA.values():
        caps = "".join(f"<li>{cap}</li>" for cap in meta.capabilities)
        cards_html.append(
            f'<div class="flow-node" style="border-top: 4px solid {meta.color};">'
            f"<strong>{meta.icon} {meta.name}</strong>"
            f'<p style="font-size:0.84rem; opacity:0.85; margin:0.35rem 0;">{meta.short_description}</p>'
            f'<ul style="font-size:0.8rem; padding-left:1.1rem; margin:0;">{caps}</ul>'
            f"</div>"
        )
    st.markdown(
        f'<div class="flow-grid">{"".join(cards_html)}</div>',
        unsafe_allow_html=True,
    )


def main() -> None:
    _init_session_state()
    api_key, model, base_url = _render_sidebar()

    provider = "Groq API" if is_groq_key(api_key) else "xAI Grok API"
    st.markdown(
        f"""
        <div class="hub-header">
            <h1>🧭 5-Agent AI Hub</h1>
            <p>Powered by {provider} &mdash; one Intermediator Agent
            analyzes every query and routes it to Facts &amp; Research, Hospitality, Code Review,
            or Incident Response.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    tab_chat, tab_state, tab_arch = st.tabs(
        ["💬 Chat", "📊 Live State", "🗺️ Architecture"]
    )
    with tab_chat:
        _render_chat_tab(api_key=api_key, model=model, base_url=base_url)
    with tab_state:
        _render_live_state_tab()
    with tab_arch:
        _render_architecture_tab()


if __name__ == "__main__":
    main()
