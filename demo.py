"""Record the demo scenarios with the real local model into results/demo.json.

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


def writes(flow):
    return sum(flow.db.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0]
               for t in ("rmas", "reservations"))


def ask_then_yes(flow, text):
    """Submit, note that nothing was written, then answer yes as the customer."""
    done = flow.handle("C1", text)
    before = {"status": done["status"], "reply": done["outcome"]["reply"], "writes": writes(flow)}
    if done["status"] == "awaiting_confirmation":
        done = flow.confirm(done["task_id"], "C1", "yes")
    return done, before


def fresh(folder, name, llm, faults=None):
    db = connect(Path(folder) / f"{name}.db")
    return db, Workflow(db, llm, faults)


def main():
    llm, scenarios = OllamaLLM(), {}
    with tempfile.TemporaryDirectory() as folder:
        db, flow = fresh(folder, "success", llm)
        with closing(db):
            done, before = ask_then_yes(flow, EXCHANGE)
            scenarios["both_specialists_success"] = snapshot(flow, done["task_id"],
                                                             before_confirmation=before)

        db, flow = fresh(folder, "question", llm)
        with closing(db):
            done = flow.handle("C1", "Is order A100 still returnable?")
            before = {"status": done["status"], "reply": done["outcome"]["reply"],
                      "writes": writes(flow)}
            if done["status"] == "awaiting_confirmation":
                flow.confirm(done["task_id"], "C1", "no")
            scenarios["question_is_not_a_return"] = snapshot(
                flow, done["task_id"], before_confirmation=before, writes_at_end=writes(flow))

        faults = Faults(llm_inventory=1, tool_check_stock=1)
        db, flow = fresh(folder, "recovery", llm, faults)
        with closing(db):
            done, before = ask_then_yes(flow, EXCHANGE)
            scenarios["failed_specialist_call_recovered"] = snapshot(
                flow, done["task_id"], injected_faults=faults.fired, before_confirmation=before)

        faults = Faults(llm_returns=3)
        db, flow = fresh(folder, "degraded", llm, faults)
        with closing(db):
            done, before = ask_then_yes(flow, "I want to send back order A100")
            scenarios["specialist_model_down_deterministic_fallback"] = snapshot(
                flow, done["task_id"], injected_faults=faults.fired, before_confirmation=before)

        db, flow = fresh(folder, "human", llm)
        with closing(db):
            done, confirmation = ask_then_yes(
                flow, "Swap my pro headphones on order A400 for the silver ones")
            before = flow.task(done["task_id"])
            flow.review(done["task_id"], "reviewer-1", approve=True)
            scenarios["human_escalation_then_approval"] = snapshot(
                flow, done["task_id"], before_confirmation=confirmation,
                before_review={"status": before["status"], "outcome": before["outcome"]})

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
            pending = {"status": flow.task(task_id)["status"], "writes": writes(flow)}
        db, flow = fresh(folder, "resume", llm)  # the pending question is persisted
        with closing(db):
            if flow.task(task_id)["status"] == "awaiting_confirmation":
                flow.confirm(task_id, "C1", "yes")
            scenarios["crash_then_resume"] = snapshot(
                flow, task_id, status_after_crash=interrupted, before_confirmation=pending)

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
