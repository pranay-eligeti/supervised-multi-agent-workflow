"""Test fixture: a scripted stand-in for the local model. Not used in production."""
from contracts import (InventoryReport, InventoryStep, Plan, ReturnsReport, ReturnsStep)
from llm import LLMError


class FakeLLM:
    model = "fake"

    def __init__(self, plan=None, fail=(), lie=False):
        self.plan = plan or Plan(intent="exchange", order_id="A100", sku="BLUE",
                                 specialists=["returns", "inventory"])
        self.fail, self.lie, self.calls, self.prompts = set(fail), lie, [], []

    def generate(self, system, user, schema, num_predict=300, request_id=None):
        self.prompts.append((schema.__name__, user))
        self.calls.append(schema.__name__)
        if schema.__name__ in self.fail:
            raise LLMError("timeout")
        if schema is Plan:
            return self.plan
        if schema is ReturnsStep:
            done = sum(name == "ReturnsStep" for name in self.calls)
            action = ["get_order", "get_return_policy", "report"][(done - 1) % 3]
            return ReturnsStep(action=action, argument=self.plan.order_id)
        if schema is InventoryStep:
            done = sum(name == "InventoryStep" for name in self.calls)
            return InventoryStep(action=["check_stock", "report"][(done - 1) % 2], argument=self.plan.sku)
        if schema is ReturnsReport:
            return ReturnsReport(order_id=self.plan.order_id, working="fixture",
                                 eligible=True, reason="within_window")
        if schema is InventoryReport:
            return InventoryReport(sku=self.plan.sku, available=True,
                                   quantity=99 if self.lie else 4,
                                   alternative_sku="IMAGINARY" if self.lie else "")
        raise AssertionError(schema)
