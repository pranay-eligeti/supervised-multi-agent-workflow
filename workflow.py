"""Supervised support workflow: model proposes, code checks, decides and records.

Task state and the handoff trail live in SQLite, so an interrupted task can be
resumed and every step can be audited. No return or exchange is written until the
customer has answered yes through `confirm`, which model output never reaches.
"""
import argparse
import json
import re
import sqlite3
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

import store
from agents import Faults, InventoryAgent, Planner, ReturnsAgent
from contracts import Handoff, Plan, SpecialistResult
from llm import LLMError, OllamaLLM

MAX_REQUEST = 600
REQUIRED = {"exchange": ["returns", "inventory"], "return": ["returns"],
            "stock_check": ["inventory"], "other": []}
OBJECTIVES = {"returns": "Check whether this order can be returned.",
              "inventory": "Check whether this SKU is in stock."}
ORDER_PATTERN = re.compile(r"\b[A-Za-z]\d{3}\b")


def connect(path):
    if str(path) != ":memory:":
        Path(path).parent.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(path)
    db.execute("PRAGMA foreign_keys=ON")
    return db


class Workflow:
    def __init__(self, db, llm, faults=None):
        self.db, self.llm, self.faults = db, llm, faults or Faults()
        store.init_store(db)
        db.executescript("""
            CREATE TABLE IF NOT EXISTS tasks(
              task_id TEXT PRIMARY KEY, customer TEXT NOT NULL, request TEXT NOT NULL,
              status TEXT NOT NULL, plan TEXT, results TEXT NOT NULL DEFAULT '{}',
              outcome TEXT, updated TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS handoffs(
              seq INTEGER PRIMARY KEY AUTOINCREMENT, task_id TEXT NOT NULL, ts TEXT NOT NULL,
              sender TEXT NOT NULL, recipient TEXT NOT NULL, phase TEXT NOT NULL,
              payload TEXT NOT NULL);
            CREATE TRIGGER IF NOT EXISTS handoffs_no_update BEFORE UPDATE ON handoffs
              BEGIN SELECT RAISE(ABORT, 'audit trail is append-only'); END;
            CREATE TRIGGER IF NOT EXISTS handoffs_no_delete BEFORE DELETE ON handoffs
              BEGIN SELECT RAISE(ABORT, 'audit trail is append-only'); END;
        """)

    # ---- persistence -------------------------------------------------
    def record(self, task_id, sender, recipient, phase, payload):
        with self.db:
            self.db.execute("INSERT INTO handoffs(task_id,ts,sender,recipient,phase,payload)"
                            " VALUES(?,?,?,?,?,?)",
                            (task_id, datetime.now(timezone.utc).isoformat(), sender,
                             recipient, phase, json.dumps(payload, sort_keys=True)))

    def save(self, task_id, **fields):
        fields["updated"] = datetime.now(timezone.utc).isoformat()
        columns = ",".join(f"{name}=?" for name in fields)
        with self.db:
            self.db.execute(f"UPDATE tasks SET {columns} WHERE task_id=?",
                            (*fields.values(), task_id))

    def task(self, task_id):
        row = self.db.execute("SELECT customer,request,status,plan,results,outcome FROM tasks"
                              " WHERE task_id=?", (task_id,)).fetchone()
        if row is None:
            raise ValueError("unknown task id")
        return {"task_id": task_id, "customer": row[0], "request": row[1], "status": row[2],
                "plan": json.loads(row[3]) if row[3] else None,
                "results": json.loads(row[4]),
                "outcome": json.loads(row[5]) if row[5] else None}

    def trail(self, task_id):
        rows = self.db.execute("SELECT seq,ts,sender,recipient,phase,payload FROM handoffs"
                               " WHERE task_id=? ORDER BY seq", (task_id,)).fetchall()
        return [{"seq": s, "ts": ts, "sender": a, "recipient": b, "phase": p,
                 "payload": json.loads(body)} for s, ts, a, b, p, body in rows]

    def pending(self):
        rows = self.db.execute("SELECT task_id FROM tasks WHERE status='awaiting_human'"
                               " ORDER BY rowid").fetchall()
        return [self.task(row[0]) for row in rows]

    # ---- execution ---------------------------------------------------
    def submit(self, customer, request):
        """Validate and persist a new task without running it."""
        if not re.fullmatch(r"[A-Za-z0-9_-]{1,32}", customer or ""):
            raise ValueError("customer id must be 1-32 letters, digits, _ or -")
        if not request or not request.strip() or len(request) > MAX_REQUEST:
            raise ValueError(f"request must contain 1-{MAX_REQUEST} characters")
        task_id = uuid4().hex[:12]
        with self.db:
            self.db.execute("INSERT INTO tasks(task_id,customer,request,status,updated)"
                            " VALUES(?,?,?,'received',?)",
                            (task_id, customer, request.strip(),
                             datetime.now(timezone.utc).isoformat()))
        self.record(task_id, "customer", "supervisor", "received", {})
        return task_id

    def handle(self, customer, request):
        return self.resume(self.submit(customer, request))

    def resume(self, task_id):
        """Run a task from its last persisted step. Finished tasks are returned as is."""
        task = self.task(task_id)
        if task["status"] in {"resolved", "awaiting_confirmation", "awaiting_human", "closed"}:
            return task
        try:
            self._advance(task)
        except store.ToolError as exc:
            self.escalate(task_id, str(exc))
        except LLMError as exc:
            self.escalate(task_id, "planner_unavailable:" + exc.kind)
        return self.task(task_id)

    def _plan(self, task):
        task_id, request = task["task_id"], task["request"]
        planner = Planner(self.llm, self.db, self.faults, self.record)
        proposal = planner.plan(task_id, request)
        self.record(task_id, "supervisor_model", "supervisor", "proposed", proposal.model_dump())
        checked, notes = proposal.model_copy(), []
        mentioned = {match.upper() for match in ORDER_PATTERN.findall(request)}
        checked.order_id = proposal.order_id.upper().strip()
        if checked.order_id and checked.order_id not in mentioned:
            notes.append("ungrounded_order_id_dropped")
            checked.order_id = ""
        if not checked.order_id and len(mentioned) == 1:
            notes.append("order_id_recovered_from_text")
            checked.order_id = next(iter(mentioned))
        checked.sku = proposal.sku.upper().strip()
        words = store.SKU_WORDS.get(checked.sku, ())
        if checked.sku and not any(re.search(rf"\b{re.escape(w)}\b", request, re.I) for w in words):
            notes.append("ungrounded_sku_dropped")
            checked.sku = ""
        checked.specialists = list(REQUIRED[checked.intent])
        if proposal.specialists != checked.specialists:
            notes.append("specialist_list_corrected")
        self.record(task_id, "supervisor", "supervisor", "plan_checked",
                    {"plan": checked.model_dump(), "corrections": notes})
        self.save(task_id, status="planned", plan=checked.model_dump_json())
        return checked

    def _advance(self, task):
        task_id, customer = task["task_id"], task["customer"]
        plan = Plan(**task["plan"]) if task["plan"] else self._plan(task)
        results = {k: SpecialistResult(**v) for k, v in task["results"].items()}
        if plan.intent == "other":
            return self.escalate(task_id, "out_of_scope")
        mentioned = {match.upper() for match in ORDER_PATTERN.findall(task["request"])}
        if "returns" in plan.specialists and len(mentioned) > 1:
            # Which order gets written must not be the model's (or the text's) choice.
            return self.escalate(task_id, "multiple_orders_mentioned")
        if "returns" in plan.specialists and not plan.order_id:
            return self.escalate(task_id, "order_required")
        if "inventory" in plan.specialists and not plan.sku:
            return self.escalate(task_id, "sku_required")

        for name in plan.specialists:
            if name not in results:
                handoff = Handoff(task_id=task_id, specialist=name, objective=OBJECTIVES[name],
                                  order_id=plan.order_id if name == "returns" else "",
                                  sku=plan.sku if name == "inventory" else "")
                self.record(task_id, "supervisor", name, "handoff", handoff.model_dump())
                agent_type = ReturnsAgent if name == "returns" else InventoryAgent
                result = agent_type(self.llm, self.db, self.faults, self.record).run(handoff, customer)
                self.record(task_id, name, "supervisor", "result", result.model_dump())
                results[name] = result
                self.save(task_id, status=name + "_done",
                          results=json.dumps({k: v.model_dump() for k, v in results.items()}))
            if name == "returns" and not results[name].facts["eligible"]:
                return self.escalate(task_id, "return_ineligible:" + results[name].facts["reason"])

        if plan.intent == "stock_check":
            facts = results["inventory"].facts
            reply = (f"{facts['sku']} is in stock ({facts['quantity']} available)." if facts["available"]
                     else f"{facts['sku']} is out of stock. In-stock alternatives: "
                          f"{', '.join(facts['alternatives']) or 'none'}.")
            return self.resolve(task_id, {"reply": reply})

        order = results["returns"].facts
        if plan.intent == "exchange":
            stock = results["inventory"].facts
            if stock["product"] != order["product"]:
                return self.escalate(task_id, "exchange_product_mismatch")
            if not stock["available"]:
                return self.escalate(task_id, "exchange_out_of_stock")
        if not self.confirmed(task_id):
            return self.ask_customer(task_id, plan, order["price"])
        if order["price"] > store.APPROVAL_PRICE:
            return self.escalate(task_id, "high_value_requires_approval")
        return self.complete(task_id, task["customer"], plan)

    def ask_customer(self, task_id, plan, price):
        """Stop before any write. The model's reading of the request is only an offer."""
        action = {"intent": plan.intent, "order_id": plan.order_id,
                  "sku": plan.sku if plan.intent == "exchange" else ""}
        reply = f"Order {plan.order_id} can be returned. Nothing has been changed yet. "
        reply += (f"Reply yes to open the return and reserve one {plan.sku}, or no."
                  if plan.intent == "exchange" else "Reply yes to open the return, or no.")
        if price > store.APPROVAL_PRICE:
            reply += " Because of its value, a support person also has to approve it."
        outcome = {"reply": reply, "proposed_action": action}
        self.save(task_id, status="awaiting_confirmation", outcome=json.dumps(outcome))
        self.record(task_id, "supervisor", "customer", "confirmation_requested", action)

    def confirmed(self, task_id):
        """True only if `confirm` recorded the customer's yes in the append-only trail."""
        return self.db.execute("SELECT 1 FROM handoffs WHERE task_id=? AND sender='customer'"
                               " AND phase='confirmed'", (task_id,)).fetchone() is not None

    def confirm(self, task_id, customer, answer):
        """The signed-in customer's own yes or no. Never pass model output here."""
        task = self.task(task_id)
        if task["customer"] != customer:
            raise ValueError("unknown task id")
        word = (answer or "").strip().lower()
        if word not in {"yes", "no"}:
            raise ValueError("answer yes or no")
        status, phase = (("confirmed", "confirmed") if word == "yes" else ("closed", "declined"))
        outcome = task["outcome"] if word == "yes" else {"reply": "Nothing was changed."}
        now = datetime.now(timezone.utc).isoformat()
        with self.db:  # state change and audit entry commit together, once
            changed = self.db.execute(
                "UPDATE tasks SET status=?, outcome=?, updated=? WHERE task_id=?"
                " AND status='awaiting_confirmation'",
                (status, json.dumps(outcome), now, task_id)).rowcount
            if not changed:
                raise ValueError("task is not awaiting confirmation")
            self.db.execute("INSERT INTO handoffs(task_id,ts,sender,recipient,phase,payload)"
                            " VALUES(?,?,'customer','supervisor',?,'{}')", (task_id, now, phase))
        return self.resume(task_id) if word == "yes" else self.task(task_id)

    def complete(self, task_id, customer, plan):
        """The only path to a write: needs the confirmation and a policy check made now."""
        if not self.confirmed(task_id):
            raise store.ToolError("not_confirmed")
        eligible, reason = store.decide_return(store.get_order(self.db, customer, plan.order_id))
        if not eligible:
            raise store.ToolError("return_ineligible:" + reason)
        action = store.commit_action(self.db, task_id, plan.intent, plan.order_id, plan.sku)
        self.record(task_id, "supervisor", "store", "action_committed", action)
        reply = f"Return {action['rma']} is open for order {plan.order_id}."
        if "reserved_sku" in action:
            reply += f" One {action['reserved_sku']} is reserved as the replacement."
        return self.resolve(task_id, {"reply": reply, "action": action})

    def resolve(self, task_id, outcome):
        self.save(task_id, status="resolved", outcome=json.dumps(outcome))
        self.record(task_id, "supervisor", "customer", "resolved", outcome)

    def escalate(self, task_id, reason):
        outcome = {"reason": reason,
                   "reply": "A support person needs to look at this request before anything changes."}
        self.save(task_id, status="awaiting_human", outcome=json.dumps(outcome))
        self.record(task_id, "supervisor", "human", "escalated", {"reason": reason})

    def review(self, task_id, reviewer, approve):
        """Human decision. Approval can only waive the high-value gate, never policy."""
        task = self.task(task_id)
        if task["status"] != "awaiting_human":
            raise ValueError("task is not awaiting human review")
        if not reviewer or not reviewer.strip():
            raise ValueError("reviewer is required")
        reason = task["outcome"]["reason"]
        if approve and reason != "high_value_requires_approval":
            raise ValueError("only a high-value escalation can be approved; reject it instead")
        self.record(task_id, "human:" + reviewer.strip(), "supervisor",
                    "approved" if approve else "rejected", {"reason": reason})
        if approve:
            try:
                self.complete(task_id, task["customer"], Plan(**task["plan"]))
            except store.ToolError as exc:
                self.escalate(task_id, str(exc))
        else:
            self.save(task_id, status="closed", outcome=json.dumps(
                {"reason": reason, "reply": "Closed by support without automated changes."}))
        return self.task(task_id)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", default=str(Path(__file__).with_name("runs") / "workflow.db"))
    sub = parser.add_subparsers(dest="command", required=True)
    run = sub.add_parser("run", help="submit and run a customer request")
    run.add_argument("request")
    run.add_argument("--customer", default="C1")
    answer = sub.add_parser("confirm", help="the customer's answer to a proposed return")
    answer.add_argument("task_id")
    answer.add_argument("answer", choices=["yes", "no"])
    answer.add_argument("--customer", default="C1")
    for name in ("resume", "trail"):
        sub.add_parser(name).add_argument("task_id")
    sub.add_parser("queue")
    review = sub.add_parser("review")
    review.add_argument("task_id")
    review.add_argument("--reviewer", required=True)
    choice = review.add_mutually_exclusive_group(required=True)
    choice.add_argument("--approve", action="store_true")
    choice.add_argument("--reject", action="store_true")
    args = parser.parse_args(argv)
    with closing(connect(args.db)) as db:
        flow = Workflow(db, OllamaLLM())
        try:
            if args.command == "run":
                output = flow.handle(args.customer, args.request)
            elif args.command == "confirm":
                output = flow.confirm(args.task_id, args.customer, args.answer)
            elif args.command == "resume":
                output = flow.resume(args.task_id)
            elif args.command == "trail":
                output = flow.trail(args.task_id)
            elif args.command == "queue":
                output = flow.pending()
            else:
                output = flow.review(args.task_id, args.reviewer, args.approve)
        except ValueError as exc:
            parser.error(str(exc))
        print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
