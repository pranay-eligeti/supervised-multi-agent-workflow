"""Record the four demo scenarios with the real local model into results/demo.json.

Failures shown here are deliberately injected and labelled as such.
"""
import json
import tempfile
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path

import agents
from agents import Faults
from llm import OllamaLLM
from workflow import Workflow, connect

HERE = Path(__file__).parent
EXCHANGE = "I want to swap the red headphones from order A100 for the blue ones"


def snapshot(flow, task_id, **extra):
    task = flow.task(task_id)
    trail = [{k: e[k] for k in ("sender", "recipient", "phase", "payload")}
             for e in flow.trail(task_id)]
    return dict(extra, request=task["request"], status=task["status"],
                outcome=task["outcome"], specialists=task["results"], trail=trail)


def fresh(folder, name, llm, faults=None):
    db = connect(Path(folder) / f"{name}.db")
    return db, Workflow(db, llm, faults)


def main():
    llm, scenarios = OllamaLLM(), {}
    with tempfile.TemporaryDirectory() as folder:
        db, flow = fresh(folder, "success", llm)
        with closing(db):
            done = flow.handle("C1", EXCHANGE)
            scenarios["both_specialists_success"] = snapshot(flow, done["task_id"])

        faults = Faults(llm_inventory=1, tool_check_stock=1)
        db, flow = fresh(folder, "recovery", llm, faults)
        with closing(db):
            done = flow.handle("C1", EXCHANGE)
            scenarios["failed_specialist_call_recovered"] = snapshot(
                flow, done["task_id"], injected_faults=faults.fired)

        faults = Faults(llm_returns=3)
        db, flow = fresh(folder, "degraded", llm, faults)
        with closing(db):
            done = flow.handle("C1", "Can I send back order A100?")
            scenarios["specialist_model_down_deterministic_fallback"] = snapshot(
                flow, done["task_id"], injected_faults=faults.fired)

        db, flow = fresh(folder, "human", llm)
        with closing(db):
            done = flow.handle("C1", "Swap my pro headphones on order A400 for the silver ones")
            before = flow.task(done["task_id"])
            flow.review(done["task_id"], "reviewer-1", approve=True)
            scenarios["human_escalation_then_approval"] = snapshot(
                flow, done["task_id"], before_review={"status": before["status"],
                                                      "outcome": before["outcome"]})

        original = agents.InventoryAgent.run

        def crash(self, handoff, customer):
            raise RuntimeError("simulated process crash")

        db, flow = fresh(folder, "resume", llm)
        with closing(db):
            task_id = flow.submit("C1", EXCHANGE)
            agents.InventoryAgent.run = crash
            try:
                flow.resume(task_id)
            except RuntimeError:
                pass
            finally:
                agents.InventoryAgent.run = original
            interrupted = flow.task(task_id)["status"]
        db, flow = fresh(folder, "resume", llm)  # new connection, same file
        with closing(db):
            flow.resume(task_id)
            scenarios["crash_then_resume"] = snapshot(flow, task_id,
                                                      status_after_crash=interrupted)

    report = {"generated_at": datetime.now(timezone.utc).isoformat(), "model": llm.model,
              "scenarios": scenarios}
    out = HERE / "results" / "demo.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8", newline="\n")
    for name, item in scenarios.items():
        print(f"\n== {name}: {item['status']}")
        for event in item["trail"]:
            print(f"  {event['sender']} -> {event['recipient']}: {event['phase']}")
        print("  outcome:", json.dumps(item["outcome"]))


if __name__ == "__main__":
    main()
