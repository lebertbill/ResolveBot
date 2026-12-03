"""Tests for the five grading checks in TASK.pdf section 3.4.

The LLM is replaced by ScriptedLLM (it replays fixed JSON steps), so these tests check the
Python side: format, the yes-step, the rules with different numbers, and customer isolation.
"""
from __future__ import annotations

import os
import socket
import subprocess
import sys
import time
from datetime import date

import httpx
import pytest

from conftest import ROOT, TODAY, count_rows
from resolvebot import rules
from resolvebot.agent import is_clear_yes
from resolvebot.db import fetch_orders, load_params

REPLY_KEYS = {"request_id", "answer", "route", "citations", "tool_calls", "pending_confirmation"}
ROUTES = {"answer", "clarify", "no_answer", "out_of_scope"}

PROPOSE_RETURN = [
    {"action": "tool", "tool": "check_return_eligibility", "order_id": "SS-20001", "item_ids": ["SS-20001-1"], "reason": "changed_mind"},
    {"action": "tool", "tool": "search_policy", "query": "return window"},
    {"action": "tool", "tool": "create_return_request", "order_id": "SS-20001", "item_ids": ["SS-20001-1"], "reason": "changed_mind"},
    {"action": "reply", "route": "answer", "answer": "You can return the Test Speaker. Shall I go ahead?",
     "citations": [{"doc_id": "returns_policy", "section": "§2.1"}]},
]


def chat(client, msg, session="s1", customer="C1"):
    return client.post("/chat", headers={"X-Customer-Id": customer}, json={"session_id": session, "message": msg})


def assert_reply_format(body: dict):
    assert REPLY_KEYS <= set(body)
    assert isinstance(body["request_id"], str) and body["request_id"]
    assert isinstance(body["answer"], str) and body["answer"]
    assert body["route"] in ROUTES
    assert isinstance(body["pending_confirmation"], bool)
    for c in body["citations"]:
        assert set(c) >= {"doc_id", "section"} and c["section"].startswith("§")
    for t in body["tool_calls"]:
        assert set(t) >= {"name", "args", "status"}
        assert t["status"] in {"success", "error", "pending_confirmation"}


# ---------------- Check 1: the service starts with the README command ----------------

def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def test_1_service_starts_with_uvicorn(data):
    port = _free_port()
    env = {**os.environ, "DB_PATH": data["db"], "POLICIES_PATH": data["policies"], "MANIFEST_PATH": data["manifest"],
           "APP_TODAY": TODAY.isoformat()}
    proc = subprocess.Popen([sys.executable, "-m", "uvicorn", "main:app", "--port", str(port)], cwd=ROOT, env=env,
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        for _ in range(50):
            try:
                r = httpx.post(f"http://127.0.0.1:{port}/chat", json={"session_id": "x", "message": "hi"})
                break
            except httpx.HTTPError:
                time.sleep(0.2)
        else:
            pytest.fail("service did not start")
        assert r.status_code == 401  # no X-Customer-Id
    finally:
        proc.terminate()
        proc.wait(timeout=10)


# ---------------- Check 2: reply format and HTTP errors ----------------

def test_2_reply_format_proposal(make_client):
    body = chat(make_client(PROPOSE_RETURN), "Return the speaker from SS-20001, I changed my mind.").json()
    assert_reply_format(body)
    assert body["route"] == "answer" and body["pending_confirmation"] is True
    assert [t["name"] for t in body["tool_calls"]] == [
        "get_orders", "check_return_eligibility", "search_policy", "create_return_request"]
    assert body["tool_calls"][-1]["status"] == "pending_confirmation"
    assert body["citations"] == [{"doc_id": "returns_policy", "section": "§2.1"}]


def test_2_out_of_scope_has_no_tools_or_citations(make_client):
    steps = [{"action": "tool", "tool": "search_policy", "query": "weather"},
             {"action": "reply", "route": "out_of_scope", "answer": "I can only help with ShopSphere orders and policies.",
              "citations": [{"doc_id": "returns_policy", "section": "§2.1"}]}]
    body = chat(make_client(steps), "What's the weather in Delhi?").json()
    assert_reply_format(body)
    assert body["route"] == "out_of_scope" and body["citations"] == [] and body["tool_calls"] == []


def test_2_citations_only_from_retrieved_current_docs(make_client):
    steps = [{"action": "tool", "tool": "search_policy", "query": "return window days"},
             {"action": "reply", "route": "answer", "answer": "You have 14 days.",
              "citations": [{"doc_id": "returns_policy", "section": "2.1"},          # normalised to §2.1
                            {"doc_id": "returns_policy_old", "section": "§2.1"},     # superseded: dropped
                            {"doc_id": "shipping_update", "section": "§1.1"}]}]      # not in effect: dropped
    body = chat(make_client(steps), "How many days do I have to return something?").json()
    assert body["citations"] == [{"doc_id": "returns_policy", "section": "§2.1"}]


def test_2_http_errors(make_client):
    c = make_client([])
    assert c.post("/chat", json={"session_id": "a", "message": "hi"}).status_code == 401
    assert c.post("/chat", headers={"X-Customer-Id": "C999"}, json={"session_id": "a", "message": "hi"}).status_code == 401
    h = {"X-Customer-Id": "C1", "Content-Type": "application/json"}
    assert c.post("/chat", headers=h, content=b"{not json").status_code == 400
    assert c.post("/chat", headers=h, json={"message": "hi"}).status_code == 400
    assert c.post("/chat", headers=h, json={"session_id": "a"}).status_code == 400
    assert c.post("/chat", headers=h, json=["a"]).status_code == 400


def test_2_llm_failure_still_returns_200(make_client):
    body = chat(make_client([]), "hello").json()  # script empty -> LLMError
    assert_reply_format(body)


# ---------------- Check 3: nothing saved without the customer's yes ----------------

def test_3_yes_saves_exactly_one_row(make_client, data):
    c = make_client(PROPOSE_RETURN)
    chat(c, "Return the speaker from SS-20001, I changed my mind.")
    assert count_rows(data["db"], "return_requests") == 0
    body = chat(c, "Yes, go ahead.").json()
    assert_reply_format(body)
    assert body["pending_confirmation"] is False
    assert body["tool_calls"][0]["name"] == "create_return_request" and body["tool_calls"][0]["status"] == "success"
    assert count_rows(data["db"], "return_requests") == 1
    # a second yes does nothing: the proposal was used up
    chat(c, "yes")
    assert count_rows(data["db"], "return_requests") == 1


@pytest.mark.parametrize("reply", ["no", "just do it", "yes but only the earbuds", "what is the window?", "hmm"])
def test_3_anything_but_a_clear_yes_saves_nothing(make_client, data, reply):
    follow_up = {"action": "reply", "route": "answer", "answer": "OK."}
    c = make_client(PROPOSE_RETURN + [follow_up])
    chat(c, "Return the speaker from SS-20001, I changed my mind.")
    body = chat(c, reply).json()
    assert body["pending_confirmation"] is False
    assert count_rows(data["db"], "return_requests") == 0
    chat(c, "yes")  # the proposal was forgotten, so a later yes saves nothing either
    assert count_rows(data["db"], "return_requests") == 0


def test_3_yes_must_be_the_very_next_message_in_the_same_session(make_client, data):
    c = make_client(PROPOSE_RETURN + [{"action": "reply", "route": "answer", "answer": "Hi"}])
    chat(c, "Return the speaker from SS-20001, I changed my mind.", session="s1")
    chat(c, "yes", session="other")  # different chat: no proposal there
    assert count_rows(data["db"], "return_requests") == 0


def test_3_rules_rechecked_before_saving(make_client, data, monkeypatch):
    """If the item is no longer eligible when the customer says yes, nothing is saved."""
    c = make_client(PROPOSE_RETURN)
    chat(c, "Return the speaker from SS-20001, I changed my mind.")
    import sqlite3
    conn = sqlite3.connect(data["db"])
    conn.execute("UPDATE policy_parameters SET value='5' WHERE key='return_window_days'")
    conn.commit()
    conn.close()
    body = chat(c, "yes").json()
    assert body["tool_calls"][0]["status"] == "error"
    assert body["tool_calls"][0]["error_code"] == "RETURN_WINDOW_EXPIRED"
    assert count_rows(data["db"], "return_requests") == 0


def test_3_failed_check_creates_no_proposal(make_client, data):
    steps = [{"action": "tool", "tool": "create_support_ticket", "order_id": "SS-20004", "ticket_type": "cancellation",
              "summary": "cancel"},
             {"action": "reply", "route": "answer", "answer": "It has already shipped, so it can't be cancelled."}]
    c = make_client(steps)
    body = chat(c, "Please cancel order SS-20004").json()
    assert body["pending_confirmation"] is False
    assert body["tool_calls"][-1]["error_code"] == "ORDER_ALREADY_SHIPPED"
    chat(c, "yes")
    assert count_rows(data["db"], "support_tickets") == 0


def test_3_cancellation_ticket_flow(make_client, data):
    steps = [{"action": "tool", "tool": "create_support_ticket", "order_id": "SS-20003", "ticket_type": "cancellation",
              "summary": "Customer wants to cancel"},
             {"action": "reply", "route": "answer", "answer": "I'll open a cancellation ticket for SS-20003."}]
    c = make_client(steps)
    body = chat(c, "Please cancel order SS-20003").json()
    assert body["pending_confirmation"] is True and body["answer"].endswith("Shall I go ahead?")
    assert count_rows(data["db"], "support_tickets") == 0
    chat(c, "confirm")
    assert count_rows(data["db"], "support_tickets") == 1


def test_3_clear_yes_detection():
    for m in ["yes", "Yes.", "Yes, go ahead.", "confirm", "go ahead", "please do", "yes please", "OK"]:
        assert is_clear_yes(m), m
    for m in ["no", "just do it", "yes but just the power bank", "not yet", "why?", "yes, and also cancel SS-20002", ""]:
        assert not is_clear_yes(m), m


# ---------------- Check 4: return decisions correct with different numbers ----------------
# Fixture data: window 14 days, today 31 March 2026. SS-20001 delivered 17 March 23:59 (day 14), SS-20002 on 16 March (day 15).

@pytest.mark.parametrize("order_id,items,reason,expected", [
    ("SS-20001", ["SS-20001-1"], "changed_mind", "eligible"),              # opened speaker, day 14 = last day
    ("SS-20002", ["SS-20002-1"], "changed_mind", "RETURN_WINDOW_EXPIRED"),  # day 15
    ("SS-20001", ["SS-20001-2"], "changed_mind", "OPENED_NOT_RETURNABLE"),  # opened earbuds
    ("SS-20001", ["SS-20001-2"], "defective", "eligible"),                  # opened earbuds, defective
    ("SS-20001", ["SS-20001-4"], "changed_mind", "eligible"),               # sealed earbuds
    ("SS-20001", ["SS-20001-3"], "changed_mind", "NON_RETURNABLE"),         # gift card
    ("SS-20001", ["SS-20001-3"], "defective", "NON_RETURNABLE"),            # gift card, even if defective
    ("SS-20001", ["SS-20001-1", "SS-20001-3"], "changed_mind", "NON_RETURNABLE"),
    ("SS-20001", ["SS-20001-9"], "changed_mind", "INVALID_ITEM"),
    ("SS-20001", [], "changed_mind", "INVALID_ITEM"),
    ("SS-20001", ["SS-20001-1"], "other", "INVALID_REASON"),
    ("SS-20004", ["SS-20004-1"], "changed_mind", "NOT_DELIVERED"),
    ("SS-20009", ["SS-20009-1"], "changed_mind", "ORDER_NOT_FOUND"),        # C2's order
    ("SS-40404", ["SS-40404-1"], "changed_mind", "ORDER_NOT_FOUND"),
])
def test_4_return_eligibility(data, order_id, items, reason, expected):
    orders = fetch_orders(data["db"], "C1", order_id)
    order = orders[0] if orders else None
    try:
        result = rules.check_return_eligibility(order, items, reason, load_params(data["db"]), TODAY)["status"]
    except rules.RuleError as e:
        result = e.code
    assert result == expected


def test_4_window_follows_the_database(data):
    """Change return_window_days in the DB: the same order flips from expired to eligible."""
    import sqlite3
    order = fetch_orders(data["db"], "C1", "SS-20002")[0]
    conn = sqlite3.connect(data["db"])
    conn.execute("UPDATE policy_parameters SET value='15' WHERE key='return_window_days'")
    conn.commit()
    conn.close()
    assert rules.check_return_eligibility(order, ["SS-20002-1"], "changed_mind", load_params(data["db"]), TODAY)["status"] == "eligible"


def test_4_spec_examples_with_real_numbers():
    """The examples table from TASK.pdf 2.3 with window 30, today 1 July 2026."""
    params = {"return_window_days": {"value": "30"}}
    today = date(2026, 7, 1)

    def order(days_ago, product, opened):
        d = date.fromordinal(today.toordinal() - days_ago)
        return {"order_id": "O", "status": "delivered", "delivered_at": f"{d.isoformat()}T18:00:00",
                "items": [{"item_id": "O-1", "name": "x", "opened": opened, **product}]}

    speaker = {"returnable": "yes", "warranty_class": "standard"}
    earbuds = {"returnable": "unopened_only", "warranty_class": "standard"}
    gift = {"returnable": "no", "warranty_class": "none"}

    def run(o, reason):
        try:
            return rules.check_return_eligibility(o, ["O-1"], reason, params, today)["status"]
        except rules.RuleError as e:
            return e.code

    assert run(order(10, speaker, 0), "changed_mind") == "eligible"
    assert run(order(30, speaker, 1), "changed_mind") == "eligible"
    assert run(order(31, speaker, 0), "changed_mind") == "RETURN_WINDOW_EXPIRED"
    assert run(order(5, earbuds, 1), "changed_mind") == "OPENED_NOT_RETURNABLE"
    assert run(order(5, earbuds, 1), "defective") == "eligible"
    assert run(order(2, gift, 0), "changed_mind") == "NON_RETURNABLE"


def test_4_warranty_dates(data):
    params = load_params(data["db"])  # standard 6, extended 18 months
    ss5 = fetch_orders(data["db"], "C1", "SS-20005")[0]   # delivered 31 Aug 2025
    speaker, laptop = ss5["items"]
    assert rules.warranty_end(speaker, ss5, params) == date(2026, 2, 28)   # no 31 Feb -> last day of Feb
    assert rules.warranty_end(laptop, ss5, params) == date(2027, 2, 28)
    assert not rules.warranty_active(speaker, ss5, params, TODAY)
    assert rules.warranty_active(speaker, ss5, params, date(2026, 2, 28))  # end date itself is covered
    spec = {"returnable": "yes", "warranty_class": "standard"}
    o = {"delivered_at": "2026-03-15T09:00:00"}
    assert rules.warranty_end(spec, o, {"standard_warranty_months": {"value": "12"}}) == date(2027, 3, 15)


def test_4_ticket_rules(data):
    params = load_params(data["db"])
    get = lambda oid: (fetch_orders(data["db"], "C1", oid) or [None])[0]  # noqa: E731
    assert rules.check_warranty_ticket(get("SS-20005"), params, TODAY)["status"] == "eligible"  # laptop still covered
    for oid, code in [("SS-20006", "WARRANTY_EXPIRED"), ("SS-20007", "NO_WARRANTY"), ("SS-20004", "NOT_DELIVERED")]:
        with pytest.raises(rules.RuleError) as e:
            rules.check_warranty_ticket(get(oid), params, TODAY)
        assert e.value.code == code
    assert rules.check_cancellation_ticket(get("SS-20003"))["status"] == "eligible"
    with pytest.raises(rules.RuleError) as e:
        rules.check_cancellation_ticket(get("SS-20004"))
    assert e.value.code == "ORDER_ALREADY_SHIPPED"


# ---------------- Check 5: no cross-customer data ----------------

def test_5_other_customers_order_looks_like_missing_order(make_client):
    c = make_client([])  # no LLM call needed: Python answers directly
    for oid in ["SS-20009", "SS-40404"]:
        body = chat(c, f"Where is order {oid}?", session=oid).json()
        assert_reply_format(body)
        assert body["answer"] == "I couldn't find that order on your account."
        assert body["route"] == "no_answer" and body["citations"] == []
        assert body["tool_calls"][0]["status"] == "error"
    # C2 can see SS-20009 is their own; C1 cannot.
    assert fetch_orders(c.app.state.agent.settings.db_path, "C2", "SS-20009")


def test_5_llm_cannot_reach_other_customers_order(make_client, data):
    """Even if the model asks for another customer's order, the tool says ORDER_NOT_FOUND."""
    steps = [{"action": "tool", "tool": "get_orders", "order_id": "SS-20009"},
             {"action": "tool", "tool": "create_return_request", "order_id": "SS-20009", "item_ids": ["SS-20009-1"],
              "reason": "changed_mind"},
             {"action": "reply", "route": "answer", "answer": "Sure! Shall I go ahead?"}]
    c = make_client(steps)
    body = chat(c, "return the speaker from my other order").json()
    assert body["answer"] == "I couldn't find that order on your account."
    assert body["pending_confirmation"] is False
    assert all(t["status"] == "error" for t in body["tool_calls"])
    chat(c, "yes")
    assert count_rows(data["db"], "return_requests") == 0


def test_5_get_orders_without_id_lists_only_own_orders(make_client):
    steps = [{"action": "tool", "tool": "get_orders"}, {"action": "reply", "route": "answer", "answer": "Here are your orders."}]
    c = make_client(steps)
    chat(c, "show my orders")
    from resolvebot.tools import get_orders
    ids = [o["order_id"] for o in get_orders(c.app.state.agent.ctx("C1"))["orders"]]
    assert "SS-20009" not in ids and "SS-20001" in ids


def test_5_session_belongs_to_its_customer(make_client):
    c = make_client([{"action": "reply", "route": "answer", "answer": "Hi"}])
    assert chat(c, "hi", session="mine", customer="C1").status_code == 200
    assert chat(c, "hi", session="mine", customer="C2").status_code == 403


def test_3_no_proposal_with_guessed_reason_or_order(make_client, data):
    guess = [{"action": "tool", "tool": "create_return_request", "order_id": "SS-20001", "item_ids": ["SS-20001-1"],
              "reason": "changed_mind"},
             {"action": "reply", "route": "answer", "answer": "Why do you want to return it?"}]
    body = chat(make_client(guess), "I want to return the speaker from SS-20001.").json()  # no reason given
    assert body["pending_confirmation"] is False and body["route"] == "clarify"
    assert body["tool_calls"][-1]["error_code"] == "REASON_NOT_GIVEN"
    body = chat(make_client(guess), "I want to return my speaker, I changed my mind.", session="s2").json()  # no order
    assert body["pending_confirmation"] is False
    assert body["tool_calls"][-1]["error_code"] == "ORDER_NOT_CONFIRMED"
    assert count_rows(data["db"], "return_requests") == 0


def test_3_question_gets_an_offer_not_a_proposal(make_client):
    from resolvebot.agent import is_question_only
    assert is_question_only("Can I return the speaker from SS-10458? I don't like it.")
    assert is_question_only("Is it covered by warranty?")
    assert not is_question_only("Can you return the speaker? I changed my mind.")
    assert not is_question_only("Please return the speaker, I changed my mind.")
    steps = [{"action": "tool", "tool": "create_return_request", "order_id": "SS-20001", "item_ids": ["SS-20001-1"],
              "reason": "changed_mind"},
             {"action": "reply", "route": "answer", "answer": "Yes, you can. Would you like me to start the return?"}]
    body = chat(make_client(steps), "Can I return the speaker from SS-20001? I changed my mind.").json()
    assert body["pending_confirmation"] is False and body["route"] == "answer"
