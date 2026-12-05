# RBAC Governance and AI Guardrails

## Role permissions and branch isolation
- **Operations Manager**: full visibility across all four branches (Bengaluru, Chennai, Hyderabad, Delhi), agent execution, proposal approval/rejection, cost audit, and audit logs.
- **Branch Staff**: restricted strictly to their assigned branch (e.g., Delhi for Ravi). Cannot view other branches' stock, costs, or company-wide audit logs, and cannot run the agent or approve proposals.
- **Finance**: read-only access across all branches for dashboards, forecasts, cost savings, and audit logs. Cannot modify stock, log events, or approve orders.

## AI safety and grounding
All assistant tool calls are filtered through a server-side permission allow-list. User inputs and retrieved policy chunks are screened for prompt-injection patterns. Every numeric quantity in LLM-generated rationales is verified against deterministic planner facts; ungrounded responses are rejected and regenerated or replaced with deterministic explanations.
