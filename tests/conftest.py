"""Test fixtures: a small synthetic data folder with DIFFERENT numbers from the real one
(return window 14 days, warranties 6 / 18 months, today 31 March 2026), so the tests prove
nothing is hard-coded. No real data/ folder or LLM is needed."""
from __future__ import annotations

import json
import sqlite3
import sys
from datetime import date
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

TODAY = date(2026, 3, 31)

SCHEMA = """
CREATE TABLE customers (customer_id TEXT PRIMARY KEY, full_name TEXT NOT NULL, email TEXT NOT NULL, city TEXT NOT NULL,
  plus_member INTEGER NOT NULL, created_at TEXT NOT NULL);
CREATE TABLE products (product_id TEXT PRIMARY KEY, name TEXT NOT NULL, brand TEXT NOT NULL, category TEXT NOT NULL,
  price REAL NOT NULL, returnable TEXT NOT NULL, warranty_class TEXT NOT NULL);
CREATE TABLE orders (order_id TEXT PRIMARY KEY, customer_id TEXT NOT NULL, order_date TEXT NOT NULL, status TEXT NOT NULL,
  subtotal REAL NOT NULL, discount REAL NOT NULL, shipping_fee REAL NOT NULL, total REAL NOT NULL, payment_method TEXT NOT NULL);
CREATE TABLE order_items (item_id TEXT PRIMARY KEY, order_id TEXT NOT NULL, product_id TEXT NOT NULL, qty INTEGER NOT NULL,
  unit_price REAL NOT NULL, opened INTEGER NOT NULL, defect_reported INTEGER NOT NULL);
CREATE TABLE shipments (order_id TEXT PRIMARY KEY, carrier TEXT NOT NULL, tracking_no TEXT NOT NULL, status TEXT NOT NULL,
  shipped_at TEXT, delivered_at TEXT, eta TEXT, original_eta TEXT);
CREATE TABLE policy_parameters (key TEXT PRIMARY KEY, value TEXT NOT NULL, unit TEXT NOT NULL,
  source_doc_id TEXT NOT NULL, source_section TEXT NOT NULL);
CREATE TABLE support_tickets (ticket_id TEXT PRIMARY KEY, order_id TEXT NOT NULL, customer_id TEXT NOT NULL,
  ticket_type TEXT NOT NULL, summary TEXT NOT NULL, status TEXT NOT NULL, created_at TEXT NOT NULL);
CREATE TABLE return_requests (request_id TEXT PRIMARY KEY, order_id TEXT NOT NULL, customer_id TEXT NOT NULL,
  item_ids TEXT NOT NULL, reason TEXT NOT NULL, status TEXT NOT NULL, created_at TEXT NOT NULL);
"""

PARAMS = [
    ("return_window_days", "14", "days", "returns_policy", "§2.1"),
    ("standard_warranty_months", "6", "months", "warranty_policy", "§2.1"),
    ("extended_warranty_months", "18", "months", "warranty_policy", "§2.2"),
    ("refund_processing_business_days", "4–9", "business_days", "refunds_policy", "§2.1"),
]

PRODUCTS = [
    ("P1", "Test Speaker", "smart_home", "yes", "standard"),
    ("P2", "Test Earbuds", "in_ear", "unopened_only", "standard"),
    ("P3", "Test Gift Card", "gift_card", "no", "none"),
    ("P4", "Test Laptop", "laptop", "yes", "extended"),
]

# order_id, customer, status, delivered_at, items [(item_suffix, product, opened)]
ORDERS = [
    ("SS-20001", "C1", "delivered", "2026-03-17T23:59:00", [(1, "P1", 1), (2, "P2", 1), (3, "P3", 0), (4, "P2", 0)]),  # day 14
    ("SS-20002", "C1", "delivered", "2026-03-16T08:00:00", [(1, "P1", 0)]),                                            # day 15
    ("SS-20003", "C1", "processing", None, [(1, "P1", 0)]),
    ("SS-20004", "C1", "shipped", None, [(1, "P1", 0)]),
    ("SS-20005", "C1", "delivered", "2025-08-31T10:00:00", [(1, "P1", 1), (2, "P4", 1)]),  # speaker warranty ends 28 Feb 2026
    ("SS-20006", "C1", "delivered", "2025-08-31T10:00:00", [(1, "P1", 1)]),                # warranty expired only
    ("SS-20007", "C1", "delivered", "2026-03-30T10:00:00", [(1, "P3", 0)]),                # no warranty at all
    ("SS-20009", "C2", "delivered", "2026-03-30T10:00:00", [(1, "P1", 0)]),                # someone else's order
]

POLICIES = """# Returns Policy

**Document ID:** returns_policy · **Status:** Current

## §2 Return window

### §2.1 Standard return window

You can return most items within 14 days of the delivery date.

# Returns Policy (old)

**Document ID:** returns_policy_old · **Status:** Superseded

## §2 Return window

### §2.1 Return window

You could return items within 3 days of the delivery date.

# Warranty Policy

**Document ID:** warranty_policy · **Status:** Current

## §2 Warranty periods

### §2.1 Standard warranty

Most products have a standard warranty of 6 months from the delivery date.

# Shipping Update

**Document ID:** shipping_update · **Status:** Current

## §1 Change

### §1.1 New shipping fee

From 1 May 2026, standard shipping will cost more.

# FAQ

**Document ID:** faq_general · **Status:** Current

## §1 Returns

### §1.1 How long to return

You have about a week to return items.
"""

MANIFEST = [
    {"doc_id": "returns_policy", "title": "Returns Policy", "doc_type": "policy", "effective_date": "2025-04-01", "status": "current"},
    {"doc_id": "returns_policy_old", "title": "Returns Policy (old)", "doc_type": "policy", "effective_date": "2024-01-01", "status": "superseded"},
    {"doc_id": "warranty_policy", "title": "Warranty Policy", "doc_type": "policy", "effective_date": "2025-06-01", "status": "current"},
    {"doc_id": "shipping_update", "title": "Shipping Update", "doc_type": "policy", "effective_date": "2026-05-01", "status": "current"},
    {"doc_id": "faq_general", "title": "FAQ", "doc_type": "faq", "effective_date": "2025-01-15", "status": "current"},
]


def build_data(folder: Path) -> dict[str, str]:
    db_path = folder / "shopsphere.db"
    conn = sqlite3.connect(db_path)
    conn.executescript(SCHEMA)
    conn.executemany("INSERT INTO customers VALUES (?,?,?,?,0,'2025-01-01')",
                     [("C1", "Alice", "a@example.com", "Pune"), ("C2", "Bob", "b@example.com", "Goa")])
    conn.executemany("INSERT INTO products VALUES (?,?, 'Brand', ?, 100.0, ?, ?)", PRODUCTS)
    conn.executemany("INSERT INTO policy_parameters VALUES (?,?,?,?,?)", PARAMS)
    for oid, cust, status, delivered, items in ORDERS:
        conn.execute("INSERT INTO orders VALUES (?,?, '2025-08-01T10:00:00', ?, 100, 0, 0, 100, 'upi')", (oid, cust, status))
        if status != "processing":
            conn.execute("INSERT INTO shipments VALUES (?, 'Carrier', 'TRK', ?, '2025-08-01T10:00:00', ?, '2026-04-02', '2026-04-02')",
                         (oid, "delivered" if delivered else "in_transit", delivered))
        for n, pid, opened in items:
            conn.execute("INSERT INTO order_items VALUES (?,?,?,1,100.0,?,0)", (f"{oid}-{n}", oid, pid, opened))
    conn.commit()
    conn.close()
    (folder / "policies.md").write_text(POLICIES, encoding="utf-8")
    (folder / "manifest.json").write_text(json.dumps(MANIFEST), encoding="utf-8")
    return {"db": str(db_path), "policies": str(folder / "policies.md"), "manifest": str(folder / "manifest.json")}


@pytest.fixture
def data(tmp_path):
    return build_data(tmp_path)


@pytest.fixture
def settings(data):
    from resolvebot.config import Settings
    return Settings(policies_path=data["policies"], manifest_path=data["manifest"], db_path=data["db"], app_today=TODAY)


def count_rows(db_path: str, table: str) -> int:
    conn = sqlite3.connect(db_path)
    n = conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
    conn.close()
    return n


@pytest.fixture
def make_client(settings):
    """make_client([step, step, ...]) -> TestClient whose LLM replays those JSON steps."""
    from fastapi.testclient import TestClient
    from resolvebot.api import create_app
    from resolvebot.llm import ScriptedLLM

    def _make(steps):
        return TestClient(create_app(settings, llm=ScriptedLLM(steps)))
    return _make
