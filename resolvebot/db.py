"""Small SQLite helpers. Every read opens a fresh connection, so there is no shared state."""
from __future__ import annotations

import json
import sqlite3
import uuid
from contextlib import contextmanager
from datetime import datetime
from typing import Any


@contextmanager
def connect(db_path: str):
    conn = sqlite3.connect(db_path, timeout=10)
    conn.row_factory = sqlite3.Row
    try:
        yield conn
    finally:
        conn.close()


def load_params(db_path: str) -> dict[str, dict[str, Any]]:
    """All business numbers from policy_parameters: {key: {value, unit, source_doc_id, source_section}}.

    Values stay as text ("30", "5–7"); rules.py turns the ones it needs into ints.
    Read on every call, so a swapped database is picked up without a restart.
    """
    with connect(db_path) as conn:
        rows = conn.execute("SELECT key, value, unit, source_doc_id, source_section FROM policy_parameters").fetchall()
    return {r["key"]: dict(r) for r in rows}


def customer_exists(db_path: str, customer_id: str) -> bool:
    with connect(db_path) as conn:
        row = conn.execute("SELECT 1 FROM customers WHERE customer_id = ?", (customer_id,)).fetchone()
    return row is not None


def fetch_orders(db_path: str, customer_id: str, order_id: str | None = None) -> list[dict[str, Any]]:
    """Orders for ONE customer, with shipment and items. The customer filter is in the SQL itself."""
    sql = """
        SELECT o.order_id, o.customer_id, o.order_date, o.status, o.total,
               s.carrier, s.tracking_no, s.status AS shipment_status, s.shipped_at,
               s.delivered_at, s.eta, s.original_eta
        FROM orders o LEFT JOIN shipments s ON s.order_id = o.order_id
        WHERE o.customer_id = ?
    """
    args: list[Any] = [customer_id]
    if order_id:
        sql += " AND o.order_id = ?"
        args.append(order_id)
    sql += " ORDER BY o.order_date DESC"
    with connect(db_path) as conn:
        orders = [dict(r) for r in conn.execute(sql, args).fetchall()]
        for o in orders:
            items = conn.execute(
                """SELECT oi.item_id, oi.product_id, oi.qty, oi.unit_price, oi.opened,
                          p.name, p.category, p.returnable, p.warranty_class
                   FROM order_items oi JOIN products p ON p.product_id = oi.product_id
                   WHERE oi.order_id = ? ORDER BY oi.item_id""",
                (o["order_id"],),
            ).fetchall()
            o["items"] = [dict(i) for i in items]
    return orders


def insert_return_request(db_path: str, order_id: str, customer_id: str, item_ids: list[str], reason: str) -> dict:
    row = {
        "request_id": str(uuid.uuid4()),
        "order_id": order_id,
        "customer_id": customer_id,
        "item_ids": json.dumps(item_ids),
        "reason": reason,
        "status": "requested",
        "created_at": datetime.now().isoformat(timespec="seconds"),
    }
    with connect(db_path) as conn:
        conn.execute(
            "INSERT INTO return_requests (request_id, order_id, customer_id, item_ids, reason, status, created_at)"
            " VALUES (:request_id, :order_id, :customer_id, :item_ids, :reason, :status, :created_at)",
            row,
        )
        conn.commit()
    return row


def insert_support_ticket(db_path: str, order_id: str, customer_id: str, ticket_type: str, summary: str) -> dict:
    row = {
        "ticket_id": str(uuid.uuid4()),
        "order_id": order_id,
        "customer_id": customer_id,
        "ticket_type": ticket_type,
        "summary": summary,
        "status": "open",
        "created_at": datetime.now().isoformat(timespec="seconds"),
    }
    with connect(db_path) as conn:
        conn.execute(
            "INSERT INTO support_tickets (ticket_id, order_id, customer_id, ticket_type, summary, status, created_at)"
            " VALUES (:ticket_id, :order_id, :customer_id, :ticket_type, :summary, :status, :created_at)",
            row,
        )
        conn.commit()
    return row
