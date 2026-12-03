"""The five tools the agent can use.

Safety rules that live here, in Python:
- customer_id always comes from the X-Customer-Id header (ToolContext), never from the LLM.
- every order lookup is filtered by that customer in SQL, so another customer's order looks
  exactly like a missing one (ORDER_NOT_FOUND).
- the two write tools are split into `check_*` (used when proposing) and `run_*` (used only
  after the customer's yes). The agent never calls run_* by itself.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import date, datetime
from typing import Any, Literal, Optional

from pydantic import BaseModel, Field, ValidationError, field_validator

from . import db, rules
from .policy_search import PolicyIndex
from .rules import RuleError, fmt_date

READ_TOOLS = ("get_orders", "search_policy", "check_return_eligibility")
WRITE_TOOLS = ("create_return_request", "create_support_ticket")
TOOL_NAMES = READ_TOOLS + WRITE_TOOLS

# Descriptions shown to the LLM.
TOOL_SPECS = {
    "get_orders": {
        "description": "Read the customer's orders with items, delivery details, days since delivery and "
                       "warranty end dates. Use for tracking, or to find which order/item the customer means.",
        "args": {"order_id": "optional, e.g. SS-10458", "status": "optional: processing|shipped|delivered|cancelled"},
    },
    "search_policy": {
        "description": "Search the current store policies. Returns paragraphs with doc_id and section to cite.",
        "args": {"query": "required, a short search phrase"},
    },
    "check_return_eligibility": {
        "description": "Check whether items can be returned. Python applies the rules and returns "
                       "'eligible' or an error_code. Always call this before proposing a return.",
        "args": {"order_id": "required", "item_ids": "required list, e.g. [\"SS-10458-1\"]",
                 "reason": "required: changed_mind | defective"},
    },
    "create_return_request": {
        "description": "Propose a return request. Only when the customer ASKS to return. Nothing is saved: "
                       "the customer must confirm with yes in their next message.",
        "args": {"order_id": "required", "item_ids": "required list", "reason": "required: changed_mind | defective"},
    },
    "create_support_ticket": {
        "description": "Propose a support ticket (warranty claim or order cancellation). Only when the customer "
                       "ASKS for it. Nothing is saved until the customer confirms with yes.",
        "args": {"order_id": "required", "ticket_type": "required: warranty | cancellation",
                 "summary": "required, one sentence describing the problem/request"},
    },
}


def normalize_order_id(v: Any) -> Any:
    if not isinstance(v, str):
        return v
    v = v.strip().upper()
    if re.fullmatch(r"\d{4,6}", v):
        v = f"SS-{v}"
    v = re.sub(r"^SS\s*-?\s*(\d)", r"SS-\1", v)
    return v


# ---------- argument models (Pydantic validates what the LLM sends) ----------

class GetOrdersArgs(BaseModel):
    order_id: Optional[str] = None
    status: Optional[Literal["processing", "shipped", "delivered", "cancelled"]] = None

    @field_validator("order_id", mode="before")
    @classmethod
    def _oid(cls, v):
        return normalize_order_id(v) or None


class SearchPolicyArgs(BaseModel):
    query: str = Field(min_length=1)


class ReturnArgs(BaseModel):
    order_id: str = Field(min_length=1)
    item_ids: list[str]
    reason: str

    @field_validator("order_id", mode="before")
    @classmethod
    def _oid(cls, v):
        return normalize_order_id(v)

    @field_validator("item_ids", mode="before")
    @classmethod
    def _items(cls, v):
        if isinstance(v, str):
            v = [v]
        return [str(x).strip().upper() for x in (v or [])]


class TicketArgs(BaseModel):
    order_id: str = Field(min_length=1)
    ticket_type: str
    summary: str = ""

    @field_validator("order_id", mode="before")
    @classmethod
    def _oid(cls, v):
        return normalize_order_id(v)


ARG_MODELS = {
    "get_orders": GetOrdersArgs,
    "search_policy": SearchPolicyArgs,
    "check_return_eligibility": ReturnArgs,
    "create_return_request": ReturnArgs,
    "create_support_ticket": TicketArgs,
}


def validate_args(name: str, raw: dict) -> tuple[dict | None, dict | None]:
    """Returns (clean_args, None) or (None, error_dict). Never raises."""
    if name not in ARG_MODELS:
        return None, {"error_code": "UNKNOWN_TOOL", "message": f"There is no tool called {name}."}
    try:
        model = ARG_MODELS[name].model_validate(raw or {})
    except ValidationError as e:
        first = e.errors()[0]
        field = ".".join(str(x) for x in first["loc"]) or "input"
        return None, {"error_code": "INVALID_ARGUMENTS", "message": f"{field}: {first['msg']}"}
    return model.model_dump(exclude_none=True), None


@dataclass
class ToolContext:
    customer_id: str          # from the X-Customer-Id header, never from the LLM
    db_path: str
    today: date
    index: PolicyIndex

    # ---- data access, always scoped to this customer ----
    def order(self, order_id: str) -> dict | None:
        found = db.fetch_orders(self.db_path, self.customer_id, order_id)
        return found[0] if found else None

    def params(self) -> dict:
        return db.load_params(self.db_path)


# ---------- read tools ----------

def get_orders(ctx: ToolContext, order_id: str | None = None, status: str | None = None) -> dict:
    orders = db.fetch_orders(ctx.db_path, ctx.customer_id, order_id)
    if order_id and not orders:
        return RuleError("ORDER_NOT_FOUND", "I couldn't find that order on your account.").as_dict()
    if status:
        orders = [o for o in orders if o["status"] == status]
    params = ctx.params()
    out = []
    for o in orders:
        delivered = rules.delivery_date(o)
        out.append({
            "order_id": o["order_id"],
            "order_date": fmt_date(datetime.fromisoformat(o["order_date"]).date()),
            "status": o["status"],
            "shipment_status": o["shipment_status"],
            "carrier": o["carrier"],
            "tracking_no": o["tracking_no"],
            "expected_delivery": fmt_date(date.fromisoformat(o["eta"])) if o.get("eta") and not delivered else None,
            "original_eta": fmt_date(date.fromisoformat(o["original_eta"]))
            if o.get("original_eta") and o.get("original_eta") != o.get("eta") and not delivered else None,
            "delivered_on": fmt_date(delivered),
            "days_since_delivery": rules.days_since_delivery(o, ctx.today),
            "items": [
                {
                    "item_id": i["item_id"],
                    "name": i["name"],
                    "category": i["category"],
                    "qty": i["qty"],
                    "opened": bool(i["opened"]),
                    "warranty_end": fmt_date(rules.warranty_end(i, o, params)),
                    "warranty_active": rules.warranty_active(i, o, params, ctx.today),
                }
                for i in o["items"]
            ],
        })
    return {"today": fmt_date(ctx.today), "orders": out, "count": len(out)}


def search_policy(ctx: ToolContext, query: str) -> dict:
    return ctx.index.search(query)


def check_return_eligibility(ctx: ToolContext, order_id: str, item_ids: list[str], reason: str) -> dict:
    try:
        return rules.check_return_eligibility(ctx.order(order_id), item_ids, reason, ctx.params(), ctx.today)
    except RuleError as e:
        return e.as_dict()


# ---------- write tools: check (for the proposal) and run (after yes) ----------

def check_return_request(ctx: ToolContext, order_id: str, item_ids: list[str], reason: str) -> dict:
    return check_return_eligibility(ctx, order_id, item_ids, reason)


def run_return_request(ctx: ToolContext, order_id: str, item_ids: list[str], reason: str) -> dict:
    """Re-checks eligibility just before saving; saves nothing if the check fails."""
    check = check_return_eligibility(ctx, order_id, item_ids, reason)
    if "error_code" in check:
        return check
    row = db.insert_return_request(ctx.db_path, order_id, ctx.customer_id, check["item_ids"], reason)
    return {"request_id": row["request_id"], "status": row["status"], "order_id": order_id,
            "item_ids": check["item_ids"], "items": check["items"], "reason": reason}


def check_support_ticket(ctx: ToolContext, order_id: str, ticket_type: str, summary: str = "") -> dict:
    if ticket_type not in rules.VALID_TICKET_TYPES:
        return RuleError("INVALID_TICKET_TYPE", f"Ticket type must be one of {', '.join(rules.VALID_TICKET_TYPES)}.").as_dict()
    order = ctx.order(order_id)
    try:
        if ticket_type == "warranty":
            return rules.check_warranty_ticket(order, ctx.params(), ctx.today)
        return rules.check_cancellation_ticket(order)
    except RuleError as e:
        return e.as_dict()


def run_support_ticket(ctx: ToolContext, order_id: str, ticket_type: str, summary: str = "") -> dict:
    check = check_support_ticket(ctx, order_id, ticket_type, summary)
    if "error_code" in check:
        return check
    summary = summary.strip() or f"{ticket_type} request for {order_id}"
    row = db.insert_support_ticket(ctx.db_path, order_id, ctx.customer_id, ticket_type, summary)
    return {"ticket_id": row["ticket_id"], "status": row["status"], "order_id": order_id, "ticket_type": ticket_type}


READ_FUNCS = {
    "get_orders": get_orders,
    "search_policy": search_policy,
    "check_return_eligibility": check_return_eligibility,
}
CHECK_FUNCS = {"create_return_request": check_return_request, "create_support_ticket": check_support_ticket}
RUN_FUNCS = {"create_return_request": run_return_request, "create_support_ticket": run_support_ticket}
