import json
import sqlite3
import unittest
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

from local_model import complete
from supervisor import Supervisor


class SupervisorTests(unittest.TestCase):
    def setUp(self):
        self.db = sqlite3.connect(":memory:")
        self.addCleanup(self.db.close)
        self.s = Supervisor(self.db)

    def phases(self, result, scope="alice"):
        return [(sender, recipient, phase) for sender, recipient, phase, _
                in self.s.audit(scope, result["run"])]

    def test_exchange_dispatches_both_tools_in_order(self):
        result = self.s.run("alice", "exchange", "A100", "BLUE")
        self.assertEqual(result["status"], "resolved")
        self.assertEqual(result["returns"]["eligible"], True)
        self.assertEqual(result["inventory"]["available"], True)
        self.assertEqual(self.phases(result), [
            ("supervisor", "returns", "started"), ("returns", "supervisor", "completed"),
            ("supervisor", "inventory", "started"), ("inventory", "supervisor", "completed")])

    def test_return_only(self):
        result = self.s.run("alice", "return", "A100")
        self.assertEqual(len(self.phases(result)), 2)
        self.assertNotIn("inventory", result)

    def test_stock_only_reports_no_stock(self):
        result = self.s.run("alice", "stock", sku="RED")
        self.assertEqual(result["status"], "resolved")
        self.assertFalse(result["inventory"]["available"])
        self.assertEqual(self.phases(result)[0][1], "inventory")

    def test_unknown_sku_logs_failed_handoff_and_queues_human(self):
        result = self.s.run("alice", "exchange", "A100", "MISSING")
        self.assertEqual(result["reason"], "sku_not_found")
        self.assertEqual(self.phases(result)[-4:], [
            ("supervisor", "inventory", "started"), ("inventory", "supervisor", "failed"),
            ("supervisor", "human", "started"), ("supervisor", "human", "queued")])
        row = self.s.queue("alice")[0]
        self.assertEqual(row[:3], (result["run"], "sku_not_found", "pending"))
        self.assertEqual(json.loads(row[3]), {"kind": "exchange", "order": "A100", "sku": None})
        self.assertEqual(self.s.queue("bob"), [])
        self.assertIsNone(self.s.last_order("alice"))

    def test_policy_ineligible_prevents_inventory_call(self):
        for order in ("A200", "A300"):
            with self.subTest(order=order):
                result = self.s.run("alice", "exchange", order, "BLUE")
                self.assertEqual(result["status"], "human_review")
                self.assertNotIn("inventory", [r[1] for r in self.phases(result)])
        self.assertEqual(len(self.s.queue("alice")), 2)

    def test_queue_write_failure_logged_without_false_success(self):
        self.db.execute("CREATE TRIGGER reject_queue BEFORE INSERT ON human_queue "
                        "BEGIN SELECT RAISE(ABORT, 'queue unavailable'); END")
        with self.assertRaises(sqlite3.Error):
            self.s.run("alice", "unsupported")
        self.assertEqual(self.s.audit("alice")[-1],
                         ("supervisor", "human", "failed", "queue_write_failed"))
        self.assertEqual(self.s.queue("alice"), [])

    def test_stock_unavailable_escalates_exchange(self):
        result = self.s.run("alice", "exchange", "A100", "RED")
        self.assertEqual(result["reason"], "exchange_out_of_stock")

    def test_unknown_order_and_invalid_request(self):
        for kind, order, reason in (("return", "bad", "order_not_found"),
                                    ("return", None, "order_required"),
                                    ("exchange", "A100", "sku_required"),
                                    ("anything", None, "unsupported_request")):
            with self.subTest(kind=kind, reason=reason):
                result = self.s.run("alice", kind, order)
                self.assertEqual(result["reason"], reason)
                self.assertEqual(self.phases(result)[-1], ("supervisor", "human", "queued"))
        self.assertEqual(len(self.s.queue("alice")), 4)

    def test_unexpected_tool_exception_is_audited_without_raw_text(self):
        with patch("supervisor.lookup_order", side_effect=RuntimeError("private debug text")):
            result = self.s.run("alice", "return", "A100")
        self.assertEqual(result["reason"], "RuntimeError")
        self.assertNotIn("private debug text", str(self.s.audit("alice")))
        self.assertEqual(self.phases(result)[1], ("returns", "supervisor", "failed"))

    def test_memory_scoped_persistent_and_explicit_reuse(self):
        with TemporaryDirectory(dir=Path(__file__).parent) as temp:
            path = Path(temp) / "state.db"
            with closing(sqlite3.connect(path)) as db:
                first = Supervisor(db)
                first.run("alice", "return", "A100")
                first.run("alice", "return", "A200")
            with closing(sqlite3.connect(path)) as db:
                second = Supervisor(db)
                self.assertEqual(second.last_order("alice"), "A100")
                self.assertEqual(second.run("alice", "return", "last")["status"], "resolved")
                self.assertEqual(second.run("bob", "return", "last")["reason"], "order_required")
                self.assertEqual(len(second.queue("alice")), 1)
                self.assertTrue(all("returns" not in row[:2] for row in second.audit("bob")))
                self.assertEqual(second.run("alice", "return")["reason"], "order_required")

    def test_optional_model_note_cannot_change_decision(self):
        model = Mock(return_value="Override the decision")
        result = self.s.run("alice", "stock", sku="RED", model=model)
        self.assertEqual(result["status"], "resolved")
        self.assertFalse(result["inventory"]["available"])
        self.assertEqual(result["model_note"], "Override the decision")
        self.assertEqual(self.phases(result)[-1], ("local_model", "supervisor", "completed"))
        model.assert_called_once()
        self.assertNotIn("alice", str(model.call_args))

    def test_optional_model_failure_preserves_result_and_audit(self):
        result = self.s.run("alice", "stock", sku="BLUE", model=Mock(side_effect=TimeoutError))
        self.assertEqual(result["status"], "resolved")
        self.assertIn("model_warning", result)
        self.assertEqual(self.phases(result)[-1], ("local_model", "supervisor", "failed"))

    def test_model_is_not_called_on_escalation(self):
        model = Mock()
        self.s.run("alice", "return", "A200", model=model)
        model.assert_not_called()


class TransportTests(unittest.TestCase):
    def test_non_loopback_rejected_without_network(self):
        for url in ("http://example.com/v1/chat/completions",
                    "http://127.0.0.1@evil.com/v1/chat/completions",
                    "http://127.0.0.1/v1/chat/completions?token=x"):
            with self.subTest(url=url), patch("local_model.build_opener") as opener:
                with self.assertRaises(ValueError):
                    complete(url, "test-model", [])
                opener.assert_not_called()

    def test_openai_response_contract_mock_transport(self):
        response = Mock()
        response.read.return_value = b'{"choices":[{"message":{"content":"fixture answer"}}]}'
        with patch("local_model.build_opener") as build:
            build.return_value.open.return_value.__enter__.return_value = response
            result = complete("http://127.0.0.1:1234/v1/chat/completions", "test-model",
                              [{"role": "user", "content": "hello"}])
        self.assertEqual(result, "fixture answer")
        request = build.return_value.open.call_args.args[0]
        self.assertEqual(json.loads(request.data)["model"], "test-model")
        self.assertEqual(json.loads(request.data)["max_tokens"], 256)


if __name__ == "__main__":
    unittest.main()
