# Version 0.3 — Native LLM-Driven ReAct Tool Calling & Reasoning Trace

**Phase:** Phase 3 of 8

## Summary of Improvements over v0.2
Upgrades the AI Inventory Assistant from a single-pass intent router into an **iterative multi-hop LangGraph ReAct agent** (`reason_step` ↔ `act_step`) with structured JSON tool-calling, explicit typed LangChain `StructuredTool` schemas, persistent ReAct reasoning traces, and strict RBAC enforcement at every hop.

## New & Upgraded Features
- **Iterative LangGraph ReAct Loop (`backend/app/assistant.py`)**
  - Replaced single-shot tool planning with a cyclic LangGraph graph: `guardrail_in` → `reason_step` ⇄ `act_step` (up to `MAX_REACT_HOPS = 3`) → `synthesize` → `guardrail_out`.
  - When the local `Qwen/Qwen2.5-0.5B-Instruct` LLM is ready, `reason_step` emits structured JSON `{thought, action, args}` decisions; deterministic ReAct planning seamlessly handles remaining intents or LLM-off/warm-up states.
  - Added typed wrapper functions in `langchain_tools()` (`_stock`, `_forecast`, `_policy`, `_costs`, `_proposals`, `_what_if`) and `_sanitize_args()` validation for safe branch/product/uplift bounds.
  - Enforces server-side RBAC inside both `reason_step` and `act_step`, blocking unauthorized tool calls even if proposed by the LLM.
- **ReAct Trace Persistence & API (`backend/app/db.py`, `backend/app/assistant.py`)**
  - Added `trace_json` column to `chat_messages` so full multi-hop reasoning traces persist across turns.
  - `POST /assistant/chat` and `GET /assistant/history` now return `react_trace` (`[{hop, mode, thought, action, args, observation}]`) and `engine: "langgraph-react"`.
- **Interactive UI Reasoning Trace (`frontend/api-mode.js`)**
  - Each assistant reply now includes a collapsible **ReAct Reasoning Trace** showing each hop's mode (`llm-react` or `deterministic-react`), `Thought`, `Action(args)`, and `Observation`.
- **Verification (`backend/tests/test_genai_ml.py`)**
  - Added `test_native_llm_react_loop_and_rbac` covering multi-hop LLM JSON ReAct cycles and RBAC blocking inside LLM tool selection (`27 passed` total).
