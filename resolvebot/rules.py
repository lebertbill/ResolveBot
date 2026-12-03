"""Business rules. Pure Python, no LLM, no database access.

Every number comes from the `params` dict (the policy_parameters table) and every
"today" comes from the caller (APP_TODAY). Nothing here reads the system clock.
"""
from __future__ import annotations

from datetime import date, datetime
from typing import Any

from dateutil.relativedelta import relativedelta

VALID_REASONS = ("changed_mind", "defective")
VALID_TICKET_TYPES = ("warranty", "cancellation")


class RuleError(Exception):
    """A rule failed. Carries the error code from the task spec."""

    def __init__(self, code: str, message: str, **extra: Any):
        super().__init__(message)
        self.code = code
        self.message = message
        self.extra = extra

    def as_dict(self) -> dict[str, Any]:
        return {"error_code": self.code, "message": self.message, **self.extra}


# ---------- small helpers ----------

def int_param(params: dict, key: str) -> int:
    """Read a whole-number parameter such as return_window_days. Fails loudly if missing."""
    return int(str(params[key]["value"]).strip())


def param_source(params: dict, key: str) -> dict[str, str] | None:
    p = params.get(key)
    if not p:
        return None
    return {"doc_id": p["source_doc_id"], "section": p["source_section"]}


def fmt_date(d: date | None) -> str | None:
    """3 July 2026 (no leading zero)."""
    return f"{d.day} {d.strftime('%B %Y')}" if d else None


def delivery_date(order: dict) -> date | None:
    """Day 0 is the calendar date of delivered_at (a full timestamp in the DB)."""
    ts = order.get("delivered_at")
    if not ts:
        return None
    return datetime.fromisoformat(str(ts)).date()


def is_delivered(order: dict) -> bool:
    return order.get("status") == "delivered" and delivery_date(order) is not None


def days_since_delivery(order: dict, today: date) -> int | None:
    d = delivery_date(order)
    return (today - d).days if d else None


def warranty_months(item: dict, params: dict) -> int | None:
    cls = item.get("warranty_class")
    if cls == "standard":
        return int_param(params, "standard_warranty_months")
    if cls == "extended":
        return int_param(params, "extended_warranty_months")
    return None  # "none"


def warranty_end(item: dict, order: dict, params: dict) -> date | None:
    """Same calendar day N months after delivery; relativedelta clamps 31 Jan + 1 month to 28/29 Feb."""
    months = warranty_months(item, params)
    d = delivery_date(order)
    if months is None or d is None:
        return None
    return d + relativedelta(months=months)


def warranty_active(item: dict, order: dict, params: dict, today: date) -> bool:
    end = warranty_end(item, order, params)
    return end is not None and today <= end  # the end date itself is still covered


# ---------- return eligibility (task section 2.3) ----------

def check_return_eligibility(order: dict | None, item_ids: list[str], reason: str, params: dict, today: date) -> dict:
    """Run the four checks in order and stop at the first failure.

    `order` must already be filtered to the calling customer (None = not found / not theirs).
    Returns {"status": "eligible", ...} or raises RuleError.
    """
    if order is None:
        raise RuleError("ORDER_NOT_FOUND", "I couldn't find that order on your account.")
    if reason not in VALID_REASONS:
        raise RuleError("INVALID_REASON", f"Reason must be one of {', '.join(VALID_REASONS)}.")

    items_by_id = {i["item_id"]: i for i in order["items"]}
    wanted = list(dict.fromkeys(item_ids))  # de-duplicate, keep order
    if not wanted:
        raise RuleError("INVALID_ITEM", "No items were given.")
    for iid in wanted:
        if iid not in items_by_id:
            raise RuleError("INVALID_ITEM", f"Item {iid} is not in this order", item_id=iid)

    # Check 1 (continued): delivered
    if not is_delivered(order):
        raise RuleError("NOT_DELIVERED", f"Order {order['order_id']} has not been delivered yet.")

    items = [items_by_id[i] for i in wanted]

    # Check 2: product is returnable at all
    for it in items:
        if it["returnable"] == "no":
            raise RuleError("NON_RETURNABLE", f"{it['name']} cannot be returned.", item_id=it["item_id"])

    # Check 3: within the return window (day N == window is still allowed)
    window = int_param(params, "return_window_days")
    days = days_since_delivery(order, today)
    last_day = delivery_date(order) + relativedelta(days=window)
    if days > window:
        raise RuleError(
            "RETURN_WINDOW_EXPIRED",
            f"Delivered {days} days ago; the return window is {window} days (last day was {fmt_date(last_day)}).",
            days_since_delivery=days, return_window_days=window,
        )

    # Check 4: opened + changed_mind + unopened_only product
    if reason == "changed_mind":
        for it in items:
            if it["opened"] and it["returnable"] == "unopened_only":
                raise RuleError(
                    "OPENED_NOT_RETURNABLE",
                    f"{it['name']} has been opened and can only be returned unopened for a change of mind.",
                    item_id=it["item_id"],
                )

    return {
        "status": "eligible",
        "order_id": order["order_id"],
        "item_ids": wanted,
        "items": [it["name"] for it in items],
        "reason": reason,
        "delivered_on": fmt_date(delivery_date(order)),
        "days_since_delivery": days,
        "return_window_days": window,
        "last_return_day": fmt_date(last_day),
    }


# ---------- tickets ----------

def check_warranty_ticket(order: dict | None, params: dict, today: date) -> dict:
    """Allowed when the order is delivered and at least one item is still under warranty."""
    if order is None:
        raise RuleError("ORDER_NOT_FOUND", "I couldn't find that order on your account.")
    if not is_delivered(order):
        raise RuleError("NOT_DELIVERED", f"Order {order['order_id']} has not been delivered yet.")
    with_warranty = [i for i in order["items"] if warranty_months(i, params) is not None]
    if not with_warranty:
        raise RuleError("NO_WARRANTY", "None of the items in this order has a warranty.")
    active = [i for i in with_warranty if warranty_active(i, order, params, today)]
    if not active:
        ends = ", ".join(f"{i['name']} ended {fmt_date(warranty_end(i, order, params))}" for i in with_warranty)
        raise RuleError("WARRANTY_EXPIRED", f"The warranty has ended ({ends}).")
    return {
        "status": "eligible",
        "covered_items": [
            {"item_id": i["item_id"], "name": i["name"], "warranty_end": fmt_date(warranty_end(i, order, params))}
            for i in active
        ],
    }


def check_cancellation_ticket(order: dict | None) -> dict:
    """Allowed only while the order status is processing."""
    if order is None:
        raise RuleError("ORDER_NOT_FOUND", "I couldn't find that order on your account.")
    status = order["status"]
    if status == "processing":
        return {"status": "eligible"}
    if status == "cancelled":
        raise RuleError("ORDER_ALREADY_CANCELLED", f"Order {order['order_id']} is already cancelled.")
    raise RuleError("ORDER_ALREADY_SHIPPED", f"Order {order['order_id']} has already shipped ({status}) and cannot be cancelled.")
