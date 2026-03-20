"""
Clarion AI — Fraud Investigation Agent
=======================================
A tool-calling agent that investigates transactions step by step.
Unlike the simple scoring chain (req6), this agent DECIDES which tools
to call, in what order, based on what it finds — just like a human analyst.

Tools available to the agent:
  1. get_transaction        — fetch transaction details by ID
  2. get_account_history    — check customer's past fraud flags
  3. calculate_risk_score   — run the 6-signal scoring model
  4. check_fraud_patterns   — match against known fraud signatures
  5. submit_decision        — final BLOCK / HOLD / APPROVE with reasoning

Run: python3 clarion_agent.py
"""

import os
import csv
import json
from pathlib import Path
from dotenv import load_dotenv

# ── Keys ──────────────────────────────────────────────────────────────────────
env_path = Path(__file__).parent.parent / "Langsmith" / ".env"
load_dotenv(env_path)

os.environ["LANGSMITH_TRACING"]  = "true"
os.environ["LANGSMITH_ENDPOINT"] = "https://eu.api.smith.langchain.com"
os.environ["LANGSMITH_PROJECT"]  = "clarion-ai-fraud-detection"

# ── Imports ───────────────────────────────────────────────────────────────────
from langchain_core.tools import tool
from langchain_core.messages import HumanMessage, AIMessage, ToolMessage, SystemMessage
from langchain_openai import ChatOpenAI
from langsmith import traceable

BASE     = Path(__file__).parent
EVAL_CSV = BASE / "clarion_ai_eval_dataset.csv"

# ── Load eval dataset into memory (simulates a transaction database) ──────────
def _load_transactions() -> dict:
    db = {}
    with open(EVAL_CSV, newline="") as f:
        for row in csv.DictReader(f):
            db[row["transaction_id"]] = row
    return db

TRANSACTION_DB = _load_transactions()

# Simulated account history (fraud flags per customer)
ACCOUNT_HISTORY = {
    "TXN001": {"previous_fraud_flags": 2, "chargebacks": 1, "account_status": "watchlist"},
    "TXN003": {"previous_fraud_flags": 0, "chargebacks": 0, "account_status": "new"},
    "TXN006": {"previous_fraud_flags": 1, "chargebacks": 0, "account_status": "watchlist"},
    "TXN008": {"previous_fraud_flags": 0, "chargebacks": 0, "account_status": "new"},
    "TXN010": {"previous_fraud_flags": 3, "chargebacks": 2, "account_status": "high_risk"},
}

# Known fraud signatures (pattern library)
FRAUD_PATTERNS = [
    {"id": "P001", "name": "Midnight new-account bulk order",
     "signals": ["account_age_days < 30", "transaction_hour < 6", "quantity >= 3"],
     "confidence": 0.92},
    {"id": "P002", "name": "High-value bank transfer mismatch",
     "signals": ["payment = bank_transfer", "shipping != billing", "amount > 400"],
     "confidence": 0.88},
    {"id": "P003", "name": "New account high-value purchase",
     "signals": ["account_age_days < 30", "amount > 500"],
     "confidence": 0.78},
]

# ── Tool definitions ──────────────────────────────────────────────────────────

@tool
def get_transaction(transaction_id: str) -> str:
    """
    Fetch full transaction details from the Clarion AI database by transaction ID.
    Returns product category, amount, payment method, account age, hour, device,
    shipping/billing match, and quantity.
    """
    tx = TRANSACTION_DB.get(transaction_id)
    if not tx:
        return f"Transaction {transaction_id} not found in database."
    return json.dumps({
        "transaction_id":          tx["transaction_id"],
        "product_category":        tx["product_category"],
        "transaction_amount":      float(tx["transaction_amount"]),
        "payment_method":          tx["payment_method"],
        "account_age_days":        int(tx["account_age_days"]),
        "transaction_hour":        int(tx["transaction_hour"]),
        "device_used":             tx["device_used"],
        "shipping_matches_billing": tx["shipping_matches_billing"],
        "quantity":                int(tx["quantity"]),
    }, indent=2)


@tool
def get_account_history(transaction_id: str) -> str:
    """
    Look up the account history for the customer who placed this transaction.
    Returns previous fraud flags, chargebacks, and account status.
    Use this to check if the customer is a repeat offender.
    """
    history = ACCOUNT_HISTORY.get(transaction_id, {
        "previous_fraud_flags": 0,
        "chargebacks": 0,
        "account_status": "clean"
    })
    return json.dumps(history, indent=2)


@tool
def calculate_risk_score(
    account_age_days: int,
    transaction_amount: float,
    transaction_hour: int,
    payment_method: str,
    shipping_matches_billing: str,
    quantity: int
) -> str:
    """
    Run the Clarion AI 6-signal risk scoring model on a transaction.
    Returns a risk score (0-100), list of triggered risk flags, and a verdict
    (LEGITIMATE / SUSPICIOUS / FRAUDULENT).
    """
    flags = []
    score = 0

    if account_age_days < 30:
        score += 35; flags.append("New account (<30 days) — 23% base fraud rate")
    if transaction_amount > 400:
        score += 20; flags.append(f"High-value order (€{transaction_amount}) — fraudulent orders avg €562")
    if 0 <= transaction_hour <= 5:
        score += 20; flags.append(f"Night-time transaction ({transaction_hour}:00) — peak fraud window")
    if payment_method.lower() == "bank_transfer":
        score += 15; flags.append("Bank transfer — highest-risk payment method (5.56% fraud rate)")
    if shipping_matches_billing.lower() == "no":
        score += 15; flags.append("Shipping ≠ billing address — strong fraud signal")
    if quantity >= 3:
        score += 10; flags.append(f"High quantity ({quantity} items) — bulk fraud pattern")

    verdict = "FRAUDULENT" if score >= 70 else "SUSPICIOUS" if score >= 40 else "LEGITIMATE"

    return json.dumps({
        "risk_score": score,
        "verdict": verdict,
        "risk_flags": flags,
        "flags_triggered": len(flags)
    }, indent=2)


@tool
def check_fraud_patterns(
    account_age_days: int,
    transaction_amount: float,
    transaction_hour: int,
    payment_method: str,
    shipping_matches_billing: str,
    quantity: int
) -> str:
    """
    Match this transaction against Clarion AI's known fraud pattern library.
    Returns any matching patterns with their confidence scores.
    Use this after calculate_risk_score to get deeper pattern-level evidence.
    """
    matched = []
    for pattern in FRAUD_PATTERNS:
        match = False
        if pattern["id"] == "P001":
            match = (account_age_days < 30 and transaction_hour < 6 and quantity >= 3)
        elif pattern["id"] == "P002":
            match = (payment_method.lower() == "bank_transfer"
                     and shipping_matches_billing.lower() == "no"
                     and transaction_amount > 400)
        elif pattern["id"] == "P003":
            match = (account_age_days < 30 and transaction_amount > 500)

        if match:
            matched.append({
                "pattern_id":   pattern["id"],
                "pattern_name": pattern["name"],
                "confidence":   pattern["confidence"],
                "signals":      pattern["signals"]
            })

    if not matched:
        return json.dumps({"matched_patterns": 0, "patterns": [], "assessment": "No known fraud patterns matched."})

    return json.dumps({
        "matched_patterns": len(matched),
        "patterns": matched,
        "highest_confidence": max(p["confidence"] for p in matched)
    }, indent=2)


@tool
def submit_decision(
    transaction_id: str,
    decision: str,
    risk_score: int,
    confidence: str,
    reasoning: str,
    recommended_action: str
) -> str:
    """
    Submit the final fraud investigation decision for a transaction.
    decision must be: BLOCK, HOLD_FOR_REVIEW, or APPROVE.
    confidence must be: HIGH, MEDIUM, or LOW.
    reasoning should summarise all evidence considered.
    recommended_action is the specific step Chleo should take.
    Call this tool LAST after gathering all evidence.
    """
    result = {
        "transaction_id":     transaction_id,
        "decision":           decision.upper(),
        "risk_score":         risk_score,
        "confidence":         confidence.upper(),
        "reasoning":          reasoning,
        "recommended_action": recommended_action,
        "eu_ai_act_compliant": True,
        "audit_logged":        True
    }
    return json.dumps(result, indent=2)


# ── Agent ─────────────────────────────────────────────────────────────────────
TOOLS = [get_transaction, get_account_history, calculate_risk_score,
         check_fraud_patterns, submit_decision]

SYSTEM_PROMPT = """You are Clarion AI — an expert fraud investigation agent for Chleo's Clothing Co.

Your job is to thoroughly investigate transactions flagged for review. You have access to tools
that let you look up transaction data, check account history, calculate risk scores, match fraud
patterns, and submit your final decision.

Investigation process:
1. Always start by fetching the transaction details with get_transaction
2. Check the account history with get_account_history
3. Run the risk score calculator with calculate_risk_score
4. Check for matching fraud patterns with check_fraud_patterns
5. Weigh all evidence and submit your final decision with submit_decision

Be thorough. Consider all the evidence before deciding. Your decisions must be explainable
because they are logged for EU AI Act compliance. A human analyst (Chleo) may review your work."""

llm   = ChatOpenAI(model="gpt-4o-mini", temperature=0)
model = llm.bind_tools(TOOLS)

tools_by_name = {t.name: t for t in TOOLS}


@traceable(name="clarion-agent-investigation")
def investigate(transaction_id: str) -> dict:
    """Run the full Clarion AI fraud investigation agent on a transaction."""
    messages = [
        SystemMessage(content=SYSTEM_PROMPT),
        HumanMessage(content=f"Please investigate transaction {transaction_id} and give me your verdict.")
    ]

    print(f"\n{'═'*60}")
    print(f"  INVESTIGATING: {transaction_id}")
    print(f"{'═'*60}")

    final_decision = None
    step = 0

    while True:
        step += 1
        response = model.invoke(messages)
        messages.append(response)

        # No more tool calls — agent is done
        if not response.tool_calls:
            break

        # Process each tool call
        for tool_call in response.tool_calls:
            tool_name = tool_call["name"]
            tool_args = tool_call["args"]
            tool_fn   = tools_by_name[tool_name]

            print(f"\n  Step {step} → {tool_name}")
            if tool_name not in ("get_transaction", "get_account_history"):
                # Print key args for scoring/pattern tools
                for k, v in tool_args.items():
                    if k not in ("reasoning", "recommended_action"):
                        print(f"           {k}: {v}")

            result     = tool_fn.invoke(tool_args)
            result_data = json.loads(result) if isinstance(result, str) else result

            # Capture the final decision
            if tool_name == "submit_decision":
                final_decision = result_data
                print(f"\n  ┌─ DECISION ───────────────────────────────────────")
                print(f"  │  Verdict:    {result_data['decision']}")
                print(f"  │  Risk Score: {result_data['risk_score']}/100")
                print(f"  │  Confidence: {result_data['confidence']}")
                print(f"  │  Reasoning:  {result_data['reasoning'][:80]}...")
                print(f"  │  Action:     {result_data['recommended_action']}")
                print(f"  └──────────────────────────────────────────────────")

            messages.append(ToolMessage(
                content=result,
                tool_call_id=tool_call["id"]
            ))

        # Safety: stop after 10 steps
        if step >= 10:
            break

    return final_decision or {"error": "Agent did not submit a decision"}


# ── Run investigations ────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("\nCLARION AI — FRAUD INVESTIGATION AGENT")
    print("Traces: https://eu.smith.langchain.com → clarion-ai-fraud-detection\n")

    # Investigate a mix: one clear fraud, one on the edge, one legitimate
    test_cases = [
        ("TXN010", "Known high-risk account, €623, bank transfer, 4am"),
        ("TXN012", "Established account, €55, legitimate-looking"),
        ("TXN015", "New account, €445, bank transfer, 1am"),
    ]

    results = []
    for txn_id, description in test_cases:
        print(f"\nCase: {description}")
        result = investigate(txn_id)
        results.append(result)

    print(f"\n\n{'═'*60}")
    print("  SUMMARY")
    print(f"{'═'*60}")
    for r in results:
        if r and "decision" in r:
            print(f"  {r['transaction_id']:<10} {r['decision']:<18} Score: {r['risk_score']}/100  Confidence: {r['confidence']}")

    print(f"\n  All investigations logged to LangSmith.")
    print(f"  View full reasoning traces at: https://eu.smith.langchain.com\n")
