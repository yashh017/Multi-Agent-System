# Multi-Agent System (xAI Grok / Groq + Streamlit)

A standalone Python multi-agent hub powered by OpenAI-compatible LLM APIs (**xAI Grok** or **Groq**) and **Streamlit**, with optional integration for an external **Facts & Research** HTTP agent and automatic **3-tier fallback handling**.

Every user query enters through a single **Intermediator Agent**, which uses strict JSON schema structured outputs (`response_format` → `RoutingDecision`) to:

1. Extract intent, entities, and confidence.
2. Route the query to **exactly one** of the four specialist agents (or ask a clarifying question when genuinely ambiguous).
3. For `facts_research` queries, **automatically decide the mode**:
   - `check` — verifying a specific factual claim, true/false check, myth-busting, or concrete date/figure.
   - `research` — open-ended analysis, comparisons, explanations, or evidence-synthesis questions.

---

## Architecture

```mermaid
flowchart TD
    User["User Query (Streamlit Chat)"] --> Router["🧭 Intermediator Agent<br/>(Intent, Entities, Confidence & facts_mode)"]
    Router -->|"clarify (low confidence)"| Clarify["Ask Follow-Up Question"]
    Router -->|"facts_research<br/>(mode: check | research)"| RemoteFacts["🌐 Remote Facts & Research API<br/>(when configured in .env)"]
    RemoteFacts -.->|"Tier 1 fallback"| LocalFacts["🔎 Local Facts & Research Agent"]
    Router -->|"facts_research (default)"| LocalFacts
    Router -->|"hospitality"| Hospitality["🏨 Hospitality Agent"]
    Router -->|"code_review"| CodeReview["🛠️ Code Review Agent"]
    Router -->|"incident_response"| Incident["🚨 Incident Response Agent"]

    LocalFacts -.->|"Tier 2 fallback"| DirectLLM["🛡️ Intermediator Direct LLM"]
    Hospitality -.->|"Tier 2 fallback"| DirectLLM
    CodeReview -.->|"Tier 2 fallback"| DirectLLM
    Incident -.->|"Tier 2 fallback"| DirectLLM
    DirectLLM -.->|"Tier 3 fallback"| Offline["🧰 Offline Read-Only Local Tools"]
```

### The 5 Agents

| Agent                       | Role                                                                                                                          | Tools / Integration                                                                                                                                             |
| :-------------------------- | :---------------------------------------------------------------------------------------------------------------------------- | :-------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **Intermediator Agent**     | Front-door analyzer, router, `facts_mode` classifier (`check` vs `research`), clarification handler, and fallback coordinator | Strict JSON schema routing (`RoutingDecision`) with recent conversation context                                                                                 |
| **Facts & Research Agent**  | Fact verification, research synthesis, citations, and quantitative checks                                                     | **Remote HTTP API** (when configured) or local tools: `search_knowledge_base`, `lookup_fact_sheet`, `verify_claim`, `calculate_expression` (safe AST math)      |
| **Hospitality Agent**       | Hotel searches, availability, bookings, cancellations, and dining recommendations                                             | `search_hotels`, `check_room_availability`, `create_reservation`, `lookup_reservation`, `cancel_reservation`, `recommend_dining` (stateful mock store)          |
| **Code Review Agent**       | Bug detection, security scans, complexity metrics, style feedback, and refactoring                                            | `analyze_python_syntax_and_ast`, `scan_security_issues`, `calculate_code_metrics`, `check_style_patterns` (real static analysis, no `exec`/`eval`)              |
| **Incident Response Agent** | Outage triage, log parsing, runbook lookup, and ticket tracking                                                               | `classify_severity`, `search_runbooks`, `parse_error_logs`, `create_incident_ticket`, `list_active_incidents`, `update_incident_status` (stateful mock tracker) |

---

## Key Features

### 1. Automatic Fact-Check vs. Research Routing

When the Intermediator routes a query to `facts_research`, it also sets `facts_mode` in the same structured routing call:

- **`check` (Fact Check):** _"Verify whether the James Webb Space Telescope orbits the Earth."_
- **`research` (Research):** _"Does homework improve school results?"_

The selected mode is displayed as a badge on the assistant message (`• Fact Check` / `• Research`) and recorded under **Routing & Execution Trace**.

### 2. Optional Remote Facts & Research Agent

You can plug in an external Facts & Research API via `.env` without modifying code. When configured, `MultiAgentSystem` routes `facts_research` queries to `RemoteFactsResearchAgent` (`agents/remote_facts_research.py`).

- **Expected request format (`POST`, JSON):**
  ```json
  {
    "question": "Does homework improve school results?",
    "mode": "research"
  }
  ```
- **Supported response formats:** Reads `answer` (or `response`, `output`, `content`, `message`, `text`, `result`, nested `data`, or OpenAI `choices[0].message.content`). When present, `verdict` is rendered as a badge and `sources` are formatted as clickable citation links. Search metadata (`search`, `sources`, `verdict`, `ms`) is captured in the tool trace.
- **Auth header:** Defaults to `Authorization: Bearer <key>`. For raw headers like `X-API-Key: <key>`, set `FACTS_AGENT_AUTH_HEADER=X-API-Key` and leave `FACTS_AGENT_AUTH_PREFIX=` blank.
- **Default timeout:** `130` seconds (configurable via `FACTS_AGENT_TIMEOUT`, clamped between `1` and `300` seconds).
- If either `FACTS_AGENT_API_URL` or `FACTS_AGENT_API_KEY` is blank or still a `your_...` placeholder, the app automatically uses the built-in local `FactsResearchAgent`.

### 3. Automatic 3-Tier Fallback

If any of the 4 specialist agents stops accepting requests, errors out, times out, returns an empty answer, or is unregistered, the Intermediator degrades gracefully instead of crashing:

1. **Tier 1 (Remote Facts & Research only):** Falls back to the built-in local `FactsResearchAgent` (preserving the selected `facts_mode`).
2. **Tier 2 (All 4 specialists):** Answers the query directly using the Intermediator's primary LLM (`Intermediator Fallback (<Agent>)`).
3. **Tier 3 (Offline local tools):** If the backup LLM is also unreachable, runs safe read-only local tools (`Offline Local Fallback (<Agent>)`):
   - `facts_research` → `search_knowledge_base`
   - `hospitality` → `search_hotels`
   - `code_review` → `scan_security_issues` + `analyze_python_syntax_and_ast`
   - `incident_response` → `classify_severity` + `search_runbooks`

When any fallback triggers, the UI shows an amber **`⚠️ ... • Fallback`** badge and records the exact failure reason inside **Routing & Execution Trace**.

### 4. xAI Grok & Groq Auto-Detection

- Put an **xAI** key in `XAI_API_KEY` → uses `https://api.x.ai/v1` and Grok models (`grok-4.3`, `grok-4.5`, `grok-4.6`, `grok-4.7`).
- Put a **Groq** key (`gsk_...`) in `XAI_API_KEY` → automatically switches to `https://api.groq.com/openai/v1` and Groq models (`openai/gpt-oss-120b`, `openai/gpt-oss-20b`).
- `core/llm_client.py` sets `Accept-Encoding: gzip, deflate` on the OpenAI client to avoid Brotli decompression errors with older `brotlicffi` builds (such as Anaconda's `1.1.0.0`).

---

## Quick Start

### 1. Install dependencies

```powershell
cd multi_agent_system
pip install -r requirements.txt
```

### 2. Configure `.env`

Create a `.env` file in `multi_agent_system/` (already gitignored):

```env
# Required: xAI Grok API key OR Groq API key (gsk_...)
XAI_API_KEY=your_api_key_here
XAI_BASE_URL=https://api.x.ai/v1
GROK_MODEL=grok-4.3
MAX_TOOL_ROUNDS=6

# Optional: External Facts & Research Agent API
# Leave blank to use the built-in local Facts & Research Agent.
FACTS_AGENT_API_URL=
FACTS_AGENT_API_KEY=
FACTS_AGENT_AUTH_HEADER=Authorization
FACTS_AGENT_AUTH_PREFIX=Bearer
FACTS_AGENT_TIMEOUT=130
```

> You can also enter or override your primary API key in the Streamlit sidebar at runtime.

### 3. Run the Streamlit app

```powershell
streamlit run app.py
```

If `streamlit` is installed in your Anaconda environment rather than the default `PATH` Python:

```powershell
C:\ProgramData\anaconda3\python.exe -m streamlit run app.py
```

The UI opens at `http://localhost:8501` with three tabs:

- **💬 Chat:** Main chat interface with routing badges, fallback indicators, and expandable **Routing & Execution Trace**.
- **📊 Live State:** Real-time view of demo hotel reservations, incident tickets, knowledge base topics, hotels catalog, and runbooks.
- **🗺️ Architecture:** Visual overview of all 5 agents and their capabilities.

### 4. Run automated tests

All tests run offline (no API key or network required):

```powershell
pytest -v
```

_(Or `C:\ProgramData\anaconda3\python.exe -m pytest -v` on Anaconda.)_

Currently **31 tests** cover tool unit logic, JSON tool schema generation, strict router schema validation, Groq/xAI config switching, remote agent payload/auth/error handling, automatic `facts_mode` selection, and all 3 fallback tiers.

---

## Example Queries

- **Facts & Research (`check`):** _"When was the James Webb Space Telescope launched, and verify whether it orbits the Earth?"_
- **Facts & Research (`research`):** _"Does homework improve school results?"_
- **Hospitality:** _"Find me a hotel in Tokyo under $250/night with at least a 4.5 rating and recommend a ramen spot."_
- **Code Review:** _"Review this Python snippet for SQL injection, command injection, and complexity issues."_
- **Incident Response:** _"Our payments API is down for 12,000 users with 503 DBPoolTimeout logs. Classify severity, pull the runbook, and open an incident ticket."_

---

## Project Layout

```text
multi_agent_system/
├── app.py                        # Streamlit web UI (Chat, Live State, Architecture)
├── requirements.txt              # Project dependencies
├── .env                          # Local API keys & optional remote agent settings (gitignored)
├── .gitignore                    # Ignores .env, caches, and build artifacts
├── README.md                     # Project documentation
├── agents/
│   ├── base.py                   # Tool schema builder & explicit tool-calling loop
│   ├── intermediator.py          # IntermediatorAgent, auto facts_mode, 3-tier fallback & MultiAgentSystem
│   ├── facts_research.py         # Local Facts & Research specialist
│   ├── remote_facts_research.py  # HTTP adapter for external Facts & Research API
│   ├── hospitality.py            # Hospitality specialist
│   ├── code_review.py            # Code Review specialist
│   └── incident_response.py      # Incident Response specialist
├── core/
│   ├── config.py                 # Env loading, xAI/Groq auto-switching & remote agent settings
│   ├── llm_client.py             # OpenAI-compatible client wrapper (gzip/deflate header fix)
│   ├── registry.py               # Agent metadata, colors, capabilities & sample prompts
│   └── schemas.py                # Pydantic schemas (RoutingDecision, AgentResponse, OrchestrationResult)
├── tools/
│   ├── research_tools.py         # Local KB search, fact sheets, claim check & safe AST math
│   ├── hospitality_tools.py      # Mock hotel/dining search & stateful reservations
│   ├── code_review_tools.py      # Python AST, security pattern, metrics & style checks
│   └── incident_tools.py         # SEV matrix, runbooks, log parser & incident tracker
├── data/
│   ├── knowledge_base.json       # Curated factual entries
│   ├── hotels.json               # Sample hotels & dining data
│   └── runbooks.json             # Operational & security runbooks
└── tests/
    ├── test_tools.py             # Unit tests for all 4 local toolsets
    └── test_orchestrator.py      # Routing, remote adapter, facts_mode & fallback tests
```

---

## Troubleshooting

- **`No module named streamlit` / `pytest`:** Run commands using the Python environment where dependencies are installed (e.g. `C:\ProgramData\anaconda3\python.exe -m streamlit run app.py`).
- **Changes to `.env` not taking effect:** `python-dotenv` loads `.env` at startup — restart Streamlit after editing `.env`.
- **`Remote Facts & Research agent returned HTTP 400`:** Ensure the external endpoint accepts `{"question": "...", "mode": "check" | "research"}` and check `FACTS_AGENT_AUTH_HEADER` / `FACTS_AGENT_AUTH_PREFIX`.
- **Fallback badge appears on a response:** Open **Routing & Execution Trace** to inspect the exact `Fallback Reason` from the failed specialist.
- **Demo data reset:** Click **Reset Demo Data** in the sidebar to clear session reservations and incident tickets.
