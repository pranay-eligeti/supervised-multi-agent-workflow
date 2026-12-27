"""Schema-validated messages exchanged between the supervisor and specialists."""
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

Specialist = Literal["returns", "inventory"]
Intent = Literal["exchange", "return", "stock_check", "other"]


class Contract(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Plan(Contract):
    """Supervisor model proposal. Untrusted until code has checked it."""
    intent: Intent
    order_id: str = Field(description="Order id copied from the request, or empty string")
    sku: str = Field(description="Requested replacement or stock SKU, or empty string")
    specialists: list[Specialist]


class Handoff(Contract):
    """Supervisor to specialist. Built by code from a checked plan."""
    task_id: str
    specialist: Specialist
    objective: str
    order_id: str = ""
    sku: str = ""


class ReturnsStep(Contract):
    action: Literal["get_order", "get_return_policy", "report"]
    argument: str


class InventoryStep(Contract):
    action: Literal["check_stock", "list_variants", "report"]
    argument: str


class ReturnsReport(Contract):
    order_id: str
    # A short written step before the verdict; without it the 4B model guesses.
    working: str
    eligible: bool
    reason: Literal["within_window", "outside_window", "final_sale", "not_found"]


class InventoryReport(Contract):
    sku: str
    available: bool
    quantity: int
    alternative_sku: str = Field(description="Empty string unless quantity is 0")


class SpecialistResult(Contract):
    """Specialist to supervisor. `facts` come from tools and code, not the model."""
    specialist: Specialist
    status: Literal["ok", "degraded", "failed"]
    facts: dict
    tool_calls: list[str]
    overrides: list[str]
    error: str = ""
