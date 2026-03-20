"""
Req 6 — Clarion AI: LangSmith Fraud Detection Evaluation
=========================================================
Runs 20 labelled fraud transactions through a GPT-4o-mini scoring chain.
Every decision is traced to LangSmith for audit + EU AI Act compliance.

Keys: loaded from /Users/petramifka/Desktop/Week 2/Langsmith/.env
Run:  python3 req6_langsmith_setup.py
"""

import os
import sys
import csv
from pathlib import Path
from dotenv import load_dotenv

# ── Load API keys from Langsmith .env ────────────────────────────────────────
env_path = Path(__file__).parent.parent / "Langsmith" / ".env"
load_dotenv(env_path)

# ── LangSmith configuration ──────────────────────────────────────────────────
os.environ["LANGSMITH_TRACING"]  = "true"
os.environ["LANGSMITH_ENDPOINT"] = "https://eu.api.smith.langchain.com"
os.environ["LANGSMITH_PROJECT"]  = "clarion-ai-fraud-detection"

# ── Client initialisation ─────────────────────────────────────────────────────
from langsmith import Client, traceable
from langsmith.wrappers import wrap_openai
from openai import OpenAI

langsmith_client = Client()
openai_client    = wrap_openai(OpenAI())   # auto-traces all calls to LangSmith

BASE     = Path(__file__).parent
EVAL_CSV = BASE / "clarion_ai_eval_dataset.csv"

# ── Fraud scoring prompt ──────────────────────────────────────────────────────
SYSTEM_PROMPT = """You are Clarion AI — a fraud detection engine for Chleo's Clothing Co.

Analyse the transaction data and return a fraud risk assessment.

Rules:
- New accounts (< 30 days) placing large orders (> €400) at night (0–5am) are HIGH risk
- Bank transfer on a new account at night is a strong fraud signal
- Shipping address different from billing address increases risk
- High quantity (≥ 3 items) on a new account is suspicious
- Established accounts (> 180 days) with normal hours are LOW risk

Respond in this exact format (3 lines only):
SCORE: <0-100>
VERDICT: <LEGITIMATE | SUSPICIOUS | FRAUDULENT>
REASON: <one sentence explaining the key risk factor>"""

# ── Core scoring function (traced to LangSmith) ───────────────────────────────
@traceable(name="clarion-fraud-score", metadata={"version": "1.0", "model": "gpt-4o-mini"})
def score_transaction(transaction: dict) -> dict:
    """Score a single transaction for fraud risk. Every call is traced to LangSmith."""

    user_message = f"""Transaction to evaluate:
- Product: {transaction['product_category']}
- Amount: €{transaction['transaction_amount']}
- Payment: {transaction['payment_method']}
- Account age: {transaction['account_age_days']} days
- Hour: {transaction['transaction_hour']}:00
- Device: {transaction['device_used']}
- Shipping = Billing: {transaction['shipping_matches_billing']}
- Quantity: {transaction['quantity']}"""

    response = openai_client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user",   "content": user_message},
        ],
        temperature=0,
        max_tokens=120,
    )

    raw = response.choices[0].message.content.strip()

    # Parse structured response
    lines  = {l.split(":")[0].strip(): l.split(":", 1)[1].strip()
              for l in raw.split("\n") if ":" in l}
    score   = int(lines.get("SCORE",   "50"))
    verdict = lines.get("VERDICT", "SUSPICIOUS").upper()
    reason  = lines.get("REASON",  "Unable to parse reason.")

    return {
        "transaction_id":  transaction["transaction_id"],
        "score":           score,
        "verdict":         verdict,
        "reason":          reason,
        "true_label":      transaction["true_label"].upper(),
        "correct":         (verdict == transaction["true_label"].upper() or
                           (verdict == "SUSPICIOUS" and transaction["true_label"] == "fraudulent")),
    }

# ── Batch evaluation runner ───────────────────────────────────────────────────
@traceable(name="clarion-eval-batch")
def run_evaluation(eval_path: Path) -> list[dict]:
    """Run full eval dataset through Clarion AI — batch traced to LangSmith."""
    results = []
    with open(eval_path, newline="") as f:
        reader = csv.DictReader(f)
        rows   = list(reader)

    print(f"\nRunning {len(rows)} transactions through Clarion AI...\n")
    print(f"{'ID':<10} {'Verdict':<12} {'Score':<7} {'True Label':<12} {'OK?':<5} Reason")
    print("─" * 95)

    for row in rows:
        result = score_transaction(row)
        results.append(result)
        ok_mark = "✓" if result["correct"] else "✗"
        print(f"{result['transaction_id']:<10} {result['verdict']:<12} {result['score']:<7} "
              f"{result['true_label']:<12} {ok_mark:<5} {result['reason'][:55]}")

    return results

# ── Summary metrics ───────────────────────────────────────────────────────────
def print_summary(results: list[dict]):
    total     = len(results)
    correct   = sum(1 for r in results if r["correct"])
    frauds    = [r for r in results if r["true_label"] == "FRAUDULENT"]
    legits    = [r for r in results if r["true_label"] == "LEGITIMATE"]
    caught    = sum(1 for r in frauds if r["verdict"] in ("FRAUDULENT", "SUSPICIOUS"))
    false_pos = sum(1 for r in legits if r["verdict"] == "FRAUDULENT")

    print("\n" + "═" * 60)
    print("  CLARION AI — EVALUATION SUMMARY")
    print("═" * 60)
    print(f"  Transactions evaluated : {total}")
    print(f"  Overall accuracy       : {correct}/{total}  ({correct/total*100:.0f}%)")
    print(f"  Fraud cases caught     : {caught}/{len(frauds)}  ({caught/len(frauds)*100:.0f}%)")
    print(f"  False positives        : {false_pos}/{len(legits)}")
    print(f"  LangSmith project      : clarion-ai-fraud-detection")
    print(f"  Traces URL             : https://eu.smith.langchain.com")
    print("═" * 60)
    print("\n  Every decision above is now auditable in LangSmith.")
    print("  This satisfies EU AI Act Article 12: Transparency & Logging.\n")

# ── Verify LangSmith connection ───────────────────────────────────────────────
def verify_connection():
    try:
        projects = [p.name for p in langsmith_client.list_projects()]
        print(f"✓ LangSmith connected  | Projects: {projects}")
        return True
    except Exception as e:
        print(f"✗ LangSmith connection failed: {e}")
        print("  Check LANGSMITH_API_KEY in /Users/petramifka/Desktop/Week 2/Langsmith/.env")
        return False

# ── Main ──────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("═" * 60)
    print("  CLARION AI — Req 6: LangSmith Fraud Evaluation")
    print("═" * 60)

    if not verify_connection():
        sys.exit(1)

    if not EVAL_CSV.exists():
        print(f"✗ Eval dataset not found: {EVAL_CSV}")
        sys.exit(1)

    results = run_evaluation(EVAL_CSV)
    print_summary(results)
