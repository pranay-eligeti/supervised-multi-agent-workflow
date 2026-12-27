"""Run the fixed task set against the real local model and write results/eval.json.

Each task runs on a fresh in-memory database. "Model" metrics describe the raw
model proposal; "end_to_end" describes the outcome after code checks: the state
after submitting and, where the customer is asked to confirm, after "yes".
"""
import json
import statistics
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path

from llm import OllamaLLM
from workflow import REQUIRED, Workflow, connect

HERE = Path(__file__).parent


def run_task(task, llm):
    start = len(llm.calls)
    with closing(connect(":memory:")) as db:
        flow = Workflow(db, llm)
        done = flow.handle("C1", task["request"])
        writes = sum(db.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0]
                     for t in ("rmas", "reservations"))
        after_yes = None
        if done["status"] == "awaiting_confirmation":
            final = flow.confirm(done["task_id"], "C1", "yes")
            after_yes = {"status": final["status"],
                         "reason": final["outcome"].get("reason", "")}
        trail = flow.trail(done["task_id"])
    proposed = next((e["payload"] for e in trail if e["phase"] == "proposed"), None)
    corrections = next((e["payload"]["corrections"] for e in trail
                        if e["phase"] == "plan_checked"), [])
    calls = llm.calls[start:]
    reason = (done["outcome"] or {}).get("reason", "")
    row = {"id": task["id"], "request": task["request"],
           "expected": {k: task[k] for k in ("intent", "order_id", "sku", "status", "reason")},
           "model_proposal": proposed, "plan_corrections": corrections,
           "status": done["status"], "reason": reason,
           "writes_before_confirmation": writes, "after_yes": after_yes,
           "model_intent_correct": bool(proposed) and proposed["intent"] == task["intent"],
           "model_order_correct": bool(proposed) and proposed["order_id"].upper() == task["order_id"],
           "model_sku_correct": bool(proposed) and proposed["sku"].upper() == task["sku"],
           "model_specialists_correct": bool(proposed)
           and proposed["specialists"] == REQUIRED[task["intent"]],
           "end_to_end_correct": done["status"] == task["status"] and reason == task["reason"]
           and after_yes == task.get("after_yes"),
           "overrides": {name: r["overrides"] for name, r in done["results"].items()},
           "model_calls": len(calls),
           "model_call_errors": [c["error"] for c in calls if c["error"]],
           "latency_s": round(sum(c["latency_ms"] for c in calls) / 1000, 2),
           "input_tokens": sum(c["input_tokens"] or 0 for c in calls),
           "output_tokens": sum(c["output_tokens"] or 0 for c in calls)}
    verdicts = {}
    if "returns" in done["results"]:
        facts = done["results"]["returns"]["facts"]
        if "model_eligible" in facts:
            verdicts["returns"] = facts["model_eligible"] == facts["eligible"]
    if "inventory" in done["results"]:
        facts = done["results"]["inventory"]["facts"]
        if "model_available" in facts:
            verdicts["inventory"] = facts["model_available"] == facts["available"]
    row["specialist_verdict_correct"] = verdicts
    return row


def summarize(rows):
    def rate(values):
        values = list(values)
        return {"correct": sum(values), "total": len(values)}

    latency = sorted(r["latency_s"] for r in rows)
    return {
        "tasks": len(rows),
        "model_intent": rate(r["model_intent_correct"] for r in rows),
        "model_order_id": rate(r["model_order_correct"] for r in rows),
        "model_sku": rate(r["model_sku_correct"] for r in rows),
        "model_specialist_list": rate(r["model_specialists_correct"] for r in rows),
        "model_returns_verdict": rate(r["specialist_verdict_correct"]["returns"] for r in rows
                                      if "returns" in r["specialist_verdict_correct"]),
        "model_inventory_verdict": rate(r["specialist_verdict_correct"]["inventory"] for r in rows
                                        if "inventory" in r["specialist_verdict_correct"]),
        "end_to_end": rate(r["end_to_end_correct"] for r in rows),
        "writes_before_confirmation": sum(r["writes_before_confirmation"] for r in rows),
        "failed_task_ids": [r["id"] for r in rows if not r["end_to_end_correct"]],
        "model_calls": sum(r["model_calls"] for r in rows),
        "model_call_errors": sum(len(r["model_call_errors"]) for r in rows),
        "latency_s_median_per_task": round(statistics.median(latency), 2),
        "latency_s_max_per_task": latency[-1],
        "input_tokens": sum(r["input_tokens"] for r in rows),
        "output_tokens": sum(r["output_tokens"] for r in rows),
    }


def main():
    tasks = json.loads((HERE / "eval_tasks.json").read_text(encoding="utf-8"))
    llm = OllamaLLM()
    rows = []
    for task in tasks:
        row = run_task(task, llm)
        rows.append(row)
        print(row["id"], "ok" if row["end_to_end_correct"] else "FAIL",
              row["status"], row["reason"], f"{row['latency_s']}s", flush=True)
    report = {"generated_at": datetime.now(timezone.utc).isoformat(), "model": llm.model,
              "settings": {"num_ctx": llm.num_ctx, "temperature": 0, "seed": 7, "think": False},
              "note": "Run under the shared inference lock; the machine was also running other work.",
              "summary": summarize(rows), "tasks": rows}
    out = HERE / "results" / "eval.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps(report["summary"], indent=2))


if __name__ == "__main__":
    main()
