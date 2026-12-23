# 5-Agent Multi-Agent System (xAI Grok API + Streamlit)

A standalone Python multi-agent hub powered by the **xAI Grok API** (via the OpenAI-compatible `openai` Python SDK pointing at `https://api.x.ai/v1`) and **Streamlit**.

Every user query enters through a single **Intermediator Agent**, which analyzes intent and entities with Grok strict JSON schema structured outputs (`response_format` → `RoutingDecision`) and routes the query to **exactly one** specialist agent equipped with real local tools and realistic mock operational data.

## Architecture

```mermaid
flowchart TD
    User["User Query (Streamlit Chat)"] --> Intermediator["🧭 Intermediator Agent<br/>(Intent, Entities & Confidence Router)"]
    Intermediator -->|"facts_research"| Research["🔎 Facts & Research Agent"]
    Intermediator -->|"hospitality"| Hospitality["🏨 Hospitality Agent"]
    Intermediator -->|"code_review"| CodeReview["🛠️ Code Review Agent"]
    Intermediator -->|"incident_response"| Incident["🚨 Incident Response Agent"]
```

### The 5 Agents

| Agent | Role | Built-in Tools |
| :--- | :--- | :--- |
| **Intermediator Agent** | Front-door query analyzer & router (also requests clarification on vague prompts) | Structured JSON routing (`RoutingDecision`) with context awareness |
| **Facts & Research Agent** | Factual Q&A, research synthesis, claim verification, quantitative checks | `search_knowledge_base`, `lookup_fact_sheet`, `verify_claim`, `calculate_expression` (safe AST math) |
| **Hospitality Agent** | Hotel searches, availability, bookings, cancellations, and dining concierge | `search_hotels`, `check_room_availability`, `create_reservation`, `lookup_reservation`, `cancel_reservation`, `recommend_dining` (stateful mock store) |
| **Code Review Agent** | Code bugs, security scans, complexity metrics, style feedback, refactoring | `analyze_python_syntax_and_ast`, `scan_security_issues`, `calculate_code_metrics`, `check_style_patterns` (real static analysis, no `exec`/`eval`) |
| **Incident Response Agent** | Outage triage, log parsing, runbook lookup, ticket tracking | `classify_severity`, `search_runbooks`, `parse_error_logs`, `create_incident_ticket`, `list_active_incidents`, `update_incident_status` (stateful mock tracker) |

## Quick Start

1. **Install dependencies**
   ```bash
   cd multi_agent_system
   pip install -r requirements.txt
   ```

2. **Configure your xAI Grok API key**
   - Copy `.env.example` to `.env` and set `XAI_API_KEY`, **or**
   - Enter your key directly in the Streamlit sidebar at runtime.

   ```bash
   copy .env.example .env
   ```

   A **Groq** key (`gsk_...`, a different company from xAI) also works in `XAI_API_KEY`. The app then uses `https://api.groq.com/openai/v1` and `openai/gpt-oss-120b`.

   Optional environment variables:
   - `XAI_BASE_URL` (default: `https://api.x.ai/v1`)
   - `GROK_MODEL` (default: `grok-4.3`; UI supports `grok-4.3`, `grok-4.5`, `grok-4.6`, `grok-4.7`)
   - `MAX_TOOL_ROUNDS` (default: `6`)

3. **Run the Streamlit web app**
   ```bash
   streamlit run app.py
   ```

4. **Run automated tests** (no API key required)
   ```bash
   pytest -v
   ```

## Example Queries

- **Facts & Research:** *"When was the James Webb Space Telescope launched, and verify whether it orbits the Earth?"*
- **Hospitality:** *"Find me a hotel in Tokyo under $250/night with at least a 4.5 rating and recommend a ramen spot."*
- **Code Review:** *"Review this Python snippet for SQL injection, command injection, and complexity issues."*
- **Incident Response:** *"Our payments API is down for 12,000 users with 503 DBPoolTimeout logs. Classify severity, pull the runbook, and open an incident ticket."*

## Project Layout

```text
multi_agent_system/
├── app.py                   # Streamlit web UI (Chat, Live State, Architecture)
├── requirements.txt         # Project dependencies
├── .env.example             # Environment variable template (XAI_API_KEY, GROK_MODEL)
├── agents/
│   ├── base.py              # Tool schema builder & explicit Grok tool-calling loop
│   ├── intermediator.py     # IntermediatorAgent & MultiAgentSystem facade
│   ├── facts_research.py    # Facts & Research specialist
│   ├── hospitality.py       # Hospitality specialist
│   ├── code_review.py       # Code Review specialist
│   └── incident_response.py # Incident Response specialist
├── core/
│   ├── config.py            # Runtime settings, base URL & Grok model list
│   ├── llm_client.py        # OpenAI-compatible xAI Grok client wrapper
│   ├── registry.py          # Agent metadata, colors, capabilities, sample prompts
│   └── schemas.py           # Pydantic schemas for routing & traces
├── tools/
│   ├── research_tools.py    # Local KB search & safe AST calculator
│   ├── hospitality_tools.py # Mock hotel/dining search & stateful reservations
│   ├── code_review_tools.py # Real Python AST, security, metrics & style checks
│   └── incident_tools.py    # SEV matrix, runbooks, log parser & incident tracker
├── data/
│   ├── knowledge_base.json  # Curated factual entries
│   ├── hotels.json          # Sample hotels & dining data
│   └── runbooks.json        # Operational & security runbooks
└── tests/
    ├── test_tools.py        # Tool unit tests
    └── test_orchestrator.py # Routing, schema, clarification & tool-loop tests
```
