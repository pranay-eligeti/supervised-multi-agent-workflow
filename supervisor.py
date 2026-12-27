"""Deterministic support supervisor with two tool-using specialists."""
import argparse
import json
import sqlite3
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

from local_model import complete

# Handwritten synthetic fixtures, NOT external APIs or employer data.
ORDERS = {"A100": {"age_days": 12, "final_sale": False},
          "A200": {"age_days": 45, "final_sale": False},
          "A300": {"age_days": 3, "final_sale": True}}
STOCK = {"BLUE": 4, "RED": 0}
RETURN_WINDOW_DAYS = 30


class ToolError(Exception):
    pass


def lookup_order(order):
    if order not in ORDERS:
        raise ToolError("order_not_found")
    return ORDERS[order]


def lookup_stock(sku):
    if sku not in STOCK:
        raise ToolError("sku_not_found")
    return STOCK[sku]


def return_eligible(record):
    return record["age_days"] <= RETURN_WINDOW_DAYS and not record["final_sale"]


def returns_specialist(order):
    record = lookup_order(order)
    return {"eligible": return_eligible(record),
            "age_days": record["age_days"], "final_sale": record["final_sale"]}


def inventory_specialist(sku):
    return {"available": lookup_stock(sku) > 0, "sku": sku}


class Supervisor:
    def __init__(self, db):
        self.db = db
        db.executescript("""
            CREATE TABLE IF NOT EXISTS audit (
              seq INTEGER PRIMARY KEY, scope TEXT NOT NULL, run TEXT NOT NULL,
              sender TEXT NOT NULL, recipient TEXT NOT NULL,
              phase TEXT NOT NULL, detail TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS memory (
              scope TEXT PRIMARY KEY, last_order TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS human_queue (
              run TEXT PRIMARY KEY, scope TEXT NOT NULL, reason TEXT NOT NULL,
              status TEXT NOT NULL DEFAULT 'pending', task TEXT NOT NULL);
        """)

    def event(self, scope, run, sender, recipient, phase, detail):
        with self.db:
            self.db.execute("INSERT INTO audit(scope,run,sender,recipient,phase,detail)"
                            " VALUES(?,?,?,?,?,?)", (scope, run, sender, recipient, phase, detail))

    def handoff(self, scope, run, specialist, tool_call, argument):
        self.event(scope, run, "supervisor", specialist, "started", "delegated")
        try:
            result = tool_call(argument)
        except Exception as exc:
            # Do not persist unexpected exception text (could contain sensitive data).
            reason = str(exc) if isinstance(exc, ToolError) else type(exc).__name__
            self.event(scope, run, specialist, "supervisor", "failed", reason)
            raise ToolError(reason) from exc
        self.event(scope, run, specialist, "supervisor", "completed", "tool_result")
        return result

    def escalate(self, scope, run, reason, task):
        self.event(scope, run, "supervisor", "human", "started", reason)
        try:
            with self.db:
                self.db.execute("INSERT INTO human_queue(run,scope,reason,task) VALUES(?,?,?,?)",
                                (run, scope, reason, json.dumps(task, sort_keys=True)))
        except sqlite3.Error:
            self.event(scope, run, "supervisor", "human", "failed", "queue_write_failed")
            raise
        self.event(scope, run, "supervisor", "human", "queued", reason)
        return {"status": "human_review", "reason": reason, "run": run}

    def last_order(self, scope):
        row = self.db.execute("SELECT last_order FROM memory WHERE scope=?", (scope,)).fetchone()
        return row[0] if row else None

    def audit(self, scope, run=None, include_run=False):
        sql = "SELECT sender,recipient,phase,detail" + (",run" if include_run else "") + " FROM audit WHERE scope=?"
        args = (scope,)
        if run is not None:
            sql += " AND run=?"
            args += (run,)
        return self.db.execute(sql + " ORDER BY seq", args).fetchall()

    def queue(self, scope):
        return self.db.execute("SELECT run,reason,status,task FROM human_queue WHERE scope=? ORDER BY rowid",
                               (scope,)).fetchall()

    def run(self, scope, kind, order=None, sku=None, model=None):
        if not scope.strip():
            raise ValueError("scope must not be empty")
        run = uuid4().hex
        result = {"run": run, "status": "resolved"}
        try:
            if kind not in {"exchange", "return", "stock"}:
                raise ToolError("unsupported_request")
            if kind in {"exchange", "return"}:
                if order == "last":
                    order = self.last_order(scope)
                    self.event(scope, run, "supervisor", "supervisor", "memory",
                               "hit" if order else "miss")
                if not order:
                    raise ToolError("order_required")
                result["returns"] = self.handoff(scope, run, "returns", returns_specialist, order)
                if not result["returns"]["eligible"]:
                    raise ToolError("return_ineligible_requires_review")
            if kind in {"exchange", "stock"}:
                if not sku:
                    raise ToolError("sku_required")
                result["inventory"] = self.handoff(scope, run, "inventory", inventory_specialist, sku)
                if kind == "exchange" and not result["inventory"]["available"]:
                    raise ToolError("exchange_out_of_stock")
        except ToolError as exc:
            return self.escalate(scope, run, str(exc), {
                "kind": kind if kind in {"exchange", "return", "stock"} else "unsupported",
                "order": order if order in ORDERS else None,
                "sku": sku if sku in STOCK else None})
        if kind in {"return", "exchange"}:
            with self.db:
                self.db.execute("INSERT INTO memory(scope,last_order) VALUES(?,?)"
                                " ON CONFLICT(scope) DO UPDATE SET last_order=excluded.last_order",
                                (scope, order))
        # The optional real model can only provide a non-authoritative note.
        if model is not None:
            self.event(scope, run, "supervisor", "local_model", "started", "optional_summary")
            try:
                result["model_note"] = model([
                    {"role": "system", "content": "Summarize these synthetic tool signals. Do not invent actions or approvals."},
                    {"role": "user", "content": json.dumps({k: v for k, v in result.items() if k != "run"})}])
            except Exception as exc:
                self.event(scope, run, "local_model", "supervisor", "failed", type(exc).__name__)
                result["model_warning"] = "Optional model unavailable; tool decision unchanged."
            else:
                self.event(scope, run, "local_model", "supervisor", "completed", "note_only")
        return result


def show(supervisor, scope, result):
    print(json.dumps({k: v for k, v in result.items() if k != "run"}, sort_keys=True))
    for sender, recipient, phase, detail in supervisor.audit(scope, result["run"]):
        print(f"  {sender} -> {recipient}: {phase} ({detail})")


def demo():
    with TemporaryDirectory(dir=Path(__file__).parent, prefix="demo-") as temp:
        db_path = Path(temp) / "support.db"
        with closing(sqlite3.connect(db_path)) as db:
            s = Supervisor(db)
            print("Exchange: both specialists")
            show(s, "alice", s.run("alice", "exchange", "A100", "BLUE"))
            print("Failure: unknown SKU")
            show(s, "alice", s.run("alice", "exchange", "A100", "MISSING"))
            print("Policy escalation")
            show(s, "alice", s.run("alice", "return", "A200"))
        with closing(sqlite3.connect(db_path)) as db:
            s = Supervisor(db)
            print("Reopened DB: same-scope memory")
            show(s, "alice", s.run("alice", "return", "last"))
            print("Other scope: memory miss")
            show(s, "bob", s.run("bob", "return", "last"))
            print("Pending human queue: alice =", len(s.queue("alice")),
                  "| bob =", len(s.queue("bob")))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", default=str(Path(__file__).with_name("support.db")))
    parser.add_argument("--scope", default="demo")
    parser.add_argument("--endpoint", help="Optional numeric-loopback OpenAI-compatible endpoint")
    parser.add_argument("--model", default="local-model")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("demo")
    request = sub.add_parser("request")
    request.add_argument("kind", help="exchange, return, stock, or unsupported")
    request.add_argument("--order", help="Synthetic order ID or 'last'")
    request.add_argument("--sku")
    audit = sub.add_parser("audit")
    audit.add_argument("--run", help="Filter events to a specific run ID")
    sub.add_parser("queue")
    if (args := parser.parse_args()).command == "demo":
        demo()
        return
    if not args.scope.strip():
        parser.error("scope must not be empty")
    model = (lambda messages: complete(args.endpoint, args.model, messages)) if args.endpoint else None
    with closing(sqlite3.connect(args.db)) as db:
        s = Supervisor(db)
        if args.command == "request":
            result = s.run(args.scope, args.kind, args.order, args.sku, model)
            show(s, args.scope, result)
            print("Run:", result["run"])
        elif args.command == "audit":
            print(json.dumps(s.audit(args.scope, args.run, include_run=True), indent=2))
        else:
            print(json.dumps(s.queue(args.scope), indent=2))


if __name__ == "__main__":
    main()
