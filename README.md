# Clarion AI — Fraud Detection System
**Client:** Chleo's Clothing Co. | **Built by:** Clarion AI | **March 2026**

## What This Is
A real-time AI fraud detection system for e-commerce. Every transaction is scored in <200ms. Suspicious transactions are investigated by an autonomous AI agent and logged for EU AI Act compliance.

## Structure
- `data/raw/` — original transaction dataset (23,634 orders, 5.17% fraud rate)
- `data/processed/` — cleaned CSVs used for dashboard and analysis
- `research/` — sector research, opportunity mapping, use case proposals
- `dashboard/` — Tableau dashboard + HTML charts
- `n8n/` — automation workflow (deployed to n8n Cloud) + documentation
- `agent/` — LangChain fraud investigation agent (5 tools, GPT-4o-mini)
- `langsmith/` — evaluation dataset + LangSmith tracing setup
- `cost_estimation/` — ROI model, cost breakdown, implementation timeline

## Results
- 20/20 accuracy on eval dataset (100% fraud catch rate, 0 false positives)
- 38× ROI in conservative scenario
- Payback period: 47 days from Phase 1 launch

## Setup
```bash
pip install -r requirements.txt
cp .env .env.local  # add your API keys
python agent/agent.py
```
