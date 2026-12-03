"""The conversation loop: one call to `Agent.handle()` per customer message.

Flow for a message:
1. If the session has a waiting proposal and the message is a clear yes -> Python runs the
   write tool (after re-checking the rules) and replies from a template. No LLM involved.
   Any other message forgets the proposal and continues normally.
2. Otherwise: tool loop. The LLM returns one JSON step at a time (call a tool, or reply).
   Read tools run straight away. A write tool is only *checked* and stored as the session's
   pending proposal; it is never executed here.
3. Python post-processes the reply: route, citations and tool_calls follow fixed rules.
"""
from __future__ import annotations

import json
import re
import time
import uuid
from typing import Any, Literal, Optional, Union

from pydantic import BaseModel, Field, RootModel

from . import tools as T
from .llm import LLMError
from .prompts import WRITER_PROMPT, system_prompt
from .rules import fmt_date
from .sessions import Session

Route = Literal["answer", "clarify", "no_answer", "out_of_scope"]
NOT_FOUND_ANSWER = "I couldn't find that order on your account."
CONFIRM_QUESTION = "Shall I go ahead?"


# ---------- what the LLM must return (validated by Pydantic) ----------

class Citation(BaseModel):
    doc_id: str
    section: str


class AgentStep(BaseModel):
    """One step of the loop. A flat shape is easier for small local models than nested unions."""
    action: Literal["tool", "reply"]
    tool: Optional[Literal["get_orders", "search_policy", "check_return_eligibility",
                           "create_return_request", "create_support_ticket"]] = None
    order_id: Optional[str] = None
    status: Optional[str] = None
    query: Optional[str] = None
    item_ids: Optional[list[str]] = None
    reason: Optional[str] = None
    ticket_type: Optional[str] = None
    summary: Optional[str] = None
    route: Optional[Route] = None
    answer: Optional[str] = None
    citations: list[Citation] = Field(default_factory=list)

    def tool_args(self) -> dict:
        keys = ("order_id", "status", "query", "item_ids", "reason", "ticket_type", "summary")
        return {k: getattr(self, k) for k in keys if getattr(self, k) not in (None, "", [])}


# Typed variant of the same step, used for router models (e.g. Jev). Each tool has its own shape with
# required arguments, so the JSON schema itself stops "search_policy with no query".
class _GetOrders(BaseModel):
    action: Literal["tool"]
    tool: Literal["get_orders"]
    order_id: Optional[str] = None
    status: Optional[Literal["processing", "shipped", "delivered", "cancelled"]] = None


class _SearchPolicy(BaseModel):
    action: Literal["tool"]
    tool: Literal["search_policy"]
    query: str


class _ReturnCall(BaseModel):
    action: Literal["tool"]
    tool: Literal["check_return_eligibility", "create_return_request"]
    order_id: str
    item_ids: list[str]
    reason: Literal["changed_mind", "defective"]


class _Ticket(BaseModel):
    action: Literal["tool"]
    tool: Literal["create_support_ticket"]
    order_id: str
    ticket_type: Literal["warranty", "cancellation"]
    summary: str


class _Reply(BaseModel):
    action: Literal["reply"]
    route: Route
    answer: str
    citations: list[Citation] = Field(default_factory=list)


class TypedStep(RootModel[Union[_GetOrders, _SearchPolicy, _ReturnCall, _Ticket, _Reply]]):
    def to_step(self) -> "AgentStep":
        return AgentStep.model_validate(self.root.model_dump())


class WriterOut(BaseModel):
    answer: str


# ---------- "clear yes" detection (deterministic, no LLM) ----------

YES_PHRASES = [
    "go ahead", "please do", "please proceed", "sounds good", "yes please", "confirm", "confirmed",
    "proceed", "yes", "yeah", "yep", "yup", "yea", "sure", "ok", "okay", "y", "absolutely", "of course",
]
FILLER = {"please", "thanks", "thank", "you", "and", "it", "that", "then", "now", "sir", "great", "perfect"}


def is_clear_yes(message: str) -> bool:
    """True only for short, unconditional confirmations: "yes", "Yes, go ahead.", "confirm", "please do".

    Anything with extra content ("yes but only the power bank", "no", "just do it", "why?") is not a yes.
    """
    text = re.sub(r"[^a-z' ]", " ", message.lower())
    text = re.sub(r"\s+", " ", text).strip()
    if not text or len(text) > 60:
        return False
    found_yes = False
    while text:
        for p in sorted(YES_PHRASES, key=len, reverse=True):
            if text == p or text.startswith(p + " "):
                found_yes = True
                text = text[len(p):].strip()
                break
        else:
            word, _, rest = text.partition(" ")
            if word in FILLER:
                text = rest
                continue
            return False
    return found_yes


# ---------- the agent ----------

class Agent:
    def __init__(self, settings, index, llm, router_llm=None):
        self.settings = settings
        self.index = index
        self.llm = llm                    # writes answers (and routes, if no router_llm)
        self.router = router_llm or llm   # picks tools and fills arguments

    def ctx(self, customer_id: str) -> T.ToolContext:
        return T.ToolContext(customer_id, self.settings.db_path, self.settings.app_today, self.index)

    def handle(self, session: Session, message: str) -> dict:
        request_id = uuid.uuid4().hex[:12]
        ctx = self.ctx(session.customer_id)

        # Step 1: answer to a waiting proposal?
        pending = session.pending
        session.pending = None  # only the very next message can confirm it
        if pending and is_clear_yes(message):
            reply = self._execute_pending(ctx, pending)
        else:
            try:
                reply = self._tool_loop(ctx, session, message)
            except LLMError:
                reply = _reply("Sorry, I'm having trouble answering right now. Please try again in a moment.",
                               "no_answer", [], [], False)

        if reply["pending_confirmation"]:
            session.pending = reply.pop("_pending")
        reply.pop("_pending", None)
        session.add_turn(message, reply["answer"])
        return {"request_id": request_id, **reply}

    # ---- confirmed write: Python only ----
    def _execute_pending(self, ctx: T.ToolContext, pending: dict) -> dict:
        name, args = pending["name"], pending["args"]
        result = T.RUN_FUNCS[name](ctx, **args)
        if "error_code" in result:
            call = {"name": name, "args": args, "status": "error", "error_code": result["error_code"]}
            answer = f"I couldn't complete that after all: {result['message']} Nothing was saved."
            if result["error_code"] == "ORDER_NOT_FOUND":
                return _reply(NOT_FOUND_ANSWER, "no_answer", [], [call], False)
            return _reply(answer, "answer", [], [call], False)
        call = {"name": name, "args": args, "status": "success", "result": result}
        if name == "create_return_request":
            reason = "change of mind" if args["reason"] == "changed_mind" else "defective item"
            answer = (f"Done! Your return request for {_join(result['items'])} from order {args['order_id']} "
                      f"(reason: {reason}) has been created. Request ID: {result['request_id']}. "
                      f"We'll be in touch about the pickup.")
        else:
            answer = (f"Done! I've opened a {args['ticket_type']} ticket for order {args['order_id']}. "
                      f"Ticket ID: {result['ticket_id']}. Our team will contact you.")
        return _reply(answer, "answer", [], [call], False)

    # ---- the LLM tool loop ----
    def _tool_loop(self, ctx: T.ToolContext, session: Session, message: str) -> dict:
        s = self.settings
        deadline = time.monotonic() + s.reply_budget_s
        messages = [{"role": "system", "content": system_prompt(fmt_date(s.app_today), s.app_today.year)}]
        messages += session.history_messages()
        messages.append({"role": "user", "content": message})

        calls: list[dict] = []          # what goes into tool_calls
        results: list[tuple[str, dict, dict]] = []  # (name, args, result) for post-processing
        pending: dict | None = None
        seen: dict[str, dict] = {}
        nudged = False

        # Python pre-step: look up every order ID written in the message, so the model starts from
        # real data instead of guessing. An unknown / other customer's order ends the turn right here.
        for oid in mentioned_order_ids(message)[:3]:
            args = {"order_id": oid}
            result = T.get_orders(ctx, **args)
            calls.append(_call("get_orders", args, result))
            results.append(("get_orders", args, result))
            seen[f"get_orders:{json.dumps(args, sort_keys=True)}"] = result
            messages.append({"role": "assistant", "content": json.dumps({"action": "tool", "tool": "get_orders", **args})})
            messages.append({"role": "user", "content": f"TOOL RESULT get_orders: {json.dumps(result, ensure_ascii=False)}"})
        if results and all(r.get("error_code") == "ORDER_NOT_FOUND" for _, _, r in results):
            return _reply(NOT_FOUND_ANSWER, "no_answer", [], calls, False)

        while True:
            remaining = deadline - time.monotonic()
            if remaining < 2:
                return self._finish(ctx, "Sorry, that took too long. Could you ask again, one thing at a time?",
                                    "clarify", [], calls, results, pending)
            try:
                if self.router is not self.llm:
                    step = self.router.complete_json(messages, TypedStep, timeout=remaining).to_step()
                else:
                    step = self.router.complete_json(messages, AgentStep, timeout=remaining)
            except LLMError:
                if any(r.get("error_code") == "ORDER_NOT_FOUND" for _, _, r in results):
                    return _reply(NOT_FOUND_ANSWER, "no_answer", [], calls, False)
                return _reply("Sorry, I'm having trouble answering right now. Please try again in a moment.",
                              "no_answer", [], calls, False)
            messages.append({"role": "assistant", "content": step.model_dump_json(exclude_none=True)})

            if step.action == "reply" or not step.tool:
                answer, route, cites = step.answer, step.route or "answer", step.citations
                # "Policies don't cover it" is only allowed after actually searching them (asked once).
                searched = any(c["name"] == "search_policy" for c in calls)
                not_found = any(r.get("error_code") == "ORDER_NOT_FOUND" for _, _, r in results)
                if route == "no_answer" and not searched and not not_found and not nudged:
                    nudged = True
                    messages.append({"role": "user", "content": "Before saying the policies don't cover it, "
                                     "call search_policy with a short query for the customer's question."})
                    continue
                # With a separate router, the main model rewrites the answer, unless time is short
                # (the reply must arrive within 30 s): then the router's own answer is used.
                time_left = deadline - time.monotonic()
                if not answer or (self.router is not self.llm and time_left > 8):
                    answer = self._write_answer(messages, route, pending, deadline)
                return self._finish(ctx, answer, route, cites, calls, results, pending)

            name, raw_args = step.tool, step.tool_args()
            args, err = T.validate_args(name, raw_args)
            repeat = not err and f"{name}:{json.dumps(args, sort_keys=True)}" in seen
            if len(calls) >= s.max_tool_calls or repeat:
                # Tool budget used up, or the model is going round in circles: write the reply from
                # what we already have instead of calling more tools.
                return self._wrap_up(ctx, messages, calls, results, pending, deadline)

            if err:
                calls.append({"name": name, "args": raw_args, "status": "error", "error_code": err["error_code"]})
                result = err
            else:
                key = f"{name}:{json.dumps(args, sort_keys=True)}"
                if name in T.WRITE_TOOLS:
                    result = proposal_guard(name, args, session, message) or T.CHECK_FUNCS[name](ctx, **args)
                    if "error_code" in result:
                        calls.append({"name": name, "args": args, "status": "error", "error_code": result["error_code"]})
                    else:
                        # Proposal only. Replaces any earlier proposal in this message: one at a time.
                        calls = [c for c in calls if c.get("status") != "pending_confirmation"]
                        calls.append({"name": name, "args": args, "status": "pending_confirmation"})
                        pending = {"name": name, "args": args}
                        result = {"status": "pending_confirmation", "details": result,
                                  "note": "NOT saved. Describe exactly what will be done and ask 'Shall I go ahead?'"}
                else:
                    result = T.READ_FUNCS[name](ctx, **args)
                    seen[key] = result
                    calls.append(_call(name, args, result))
            results.append((name, args or raw_args, result))
            messages.append({"role": "user", "content": f"TOOL RESULT {name}: {json.dumps(result, ensure_ascii=False)}"})

    def _wrap_up(self, ctx, messages, calls, results, pending, deadline) -> dict:
        messages = messages + [{"role": "user", "content": "No more tools. Reply to the customer now using the "
                                                           "tool results above."}]
        try:
            answer = self._write_answer(messages, "answer", pending, deadline)
            return self._finish(ctx, answer, "answer", [], calls, results, pending)
        except LLMError:
            return self._finish(ctx, "Sorry, I couldn't finish that in one go. Could you ask one thing at a time?",
                                "clarify", [], calls, results, pending)

    def _write_answer(self, messages: list[dict], route: str, pending: dict | None, deadline: float) -> str:
        """Used when a separate router model picked the tools: the main model writes the answer."""
        extra = f" A proposal is waiting: end with '{CONFIRM_QUESTION}'" if pending else ""
        convo = [m for m in messages if m["role"] != "system"]
        msgs = [{"role": "system", "content": WRITER_PROMPT.format(route=route, pending=extra)}] + convo
        return self.llm.complete_json(msgs, WriterOut, timeout=max(deadline - time.monotonic(), 2)).answer

    # ---- Python rules for the final reply ----
    def _finish(self, ctx, answer, route, cites, calls, results, pending) -> dict:
        answer = (answer or "").strip() or "Sorry, I couldn't work that out. Could you rephrase?"

        if pending:
            if CONFIRM_QUESTION.lower() not in answer.lower():
                answer = answer.rstrip() + " " + CONFIRM_QUESTION
            citations = self._citations(cites, results)
            return _reply(answer, "answer", citations, calls, True, pending)

        # The model tried to propose with a guessed order or reason: this is a clarify turn.
        if any(c.get("error_code") in ("ORDER_NOT_CONFIRMED", "REASON_NOT_GIVEN") for c in calls) and route == "answer":
            route = "clarify"

        # Order not found / not theirs: same fixed reply every time, so nothing leaks.
        if any(r.get("error_code") == "ORDER_NOT_FOUND" for _, _, r in results) and route != "out_of_scope":
            return _reply(NOT_FOUND_ANSWER, "no_answer", [], calls, False)

        if route == "out_of_scope":
            return _reply(answer, "out_of_scope", [], [], False)
        if route == "no_answer":
            return _reply(answer, "no_answer", [], calls, False)
        return _reply(answer, route, self._citations(cites, results), calls, False)

    def _citations(self, cites: list[Citation], results) -> list[dict]:
        """Keep only sections that search_policy actually returned this turn and that are in effect."""
        retrieved: list[tuple[str, str]] = []
        for name, _, r in results:
            if name == "search_policy":
                retrieved += [(x["doc_id"], x["section"]) for x in r.get("results", [])]
        allowed = set(retrieved) & self.index.citable
        out: list[dict] = []
        for c in cites:
            sec = c.section.strip()
            sec = sec if sec.startswith("§") else "§" + sec
            key = (c.doc_id.strip(), sec)
            if key in allowed and {"doc_id": key[0], "section": key[1]} not in out:
                out.append({"doc_id": key[0], "section": key[1]})
        return out


def mentioned_order_ids(message: str) -> list[str]:
    """SS-10458, ss10458, "SS 10458" -> SS-10458 (in order, no duplicates)."""
    found = [f"SS-{m}" for m in re.findall(r"\bSS[\s-]?(\d{4,6})\b", message, flags=re.I)]
    return list(dict.fromkeys(found))


# Words that show the customer actually gave a reason (we never let the model guess one).
REASON_WORDS = {
    "changed_mind": ["changed my mind", "change of mind", "changed_mind", "don't want", "dont want", "do not want",
                     "don't need", "dont need", "no longer need", "don't like", "dont like", "not needed",
                     "unwanted", "mind", "prefer", "not happy", "didn't like", "doesn't suit", "doesn't fit"],
    "defective": ["defect", "broken", "faulty", "fault", "stopped", "not working", "doesn't work", "does not work",
                  "won't", "wont", "damaged", "wrong item", "wrong", "cracked", "dead", "not charging", "issue",
                  "problem", "malfunction"],
}


def is_question_only(message: str) -> bool:
    """'Can I return it?' / 'Is it covered?' ask about the rules; 'Can you return it?' or 'please ...' ask for action."""
    m = message.lower().strip()
    if "please" in m or re.search(r"\b(can|could|would|will) you\b", m):
        return False
    return bool(re.match(r"^(can|could|may|am|is|are|do|does|would) (i|it|this|that|they|my|the)\b", m)) and "?" in m


def proposal_guard(name: str, args: dict, session: Session, message: str) -> dict | None:
    """Python checks before a proposal: the customer must have named the order (or seen it listed by
    us) and, for returns, given a reason. Otherwise the model is told to ask instead of guessing."""
    if is_question_only(message):
        return {"error_code": "QUESTION_ONLY",
                "message": "The customer only asked a question. Answer it and offer to do it "
                           "(e.g. 'Would you like me to ...?'). Do not propose yet."}
    said = " ".join([u for u, _ in session.turns] + [message]).lower()
    shown = said + " " + " ".join(a for _, a in session.turns).lower()
    if args["order_id"].lower() not in shown:
        return {"error_code": "ORDER_NOT_CONFIRMED",
                "message": "The customer has not named this order. List the matching orders and ask which one "
                           "(route clarify). Do not propose yet."}
    if name == "create_return_request" and not any(w in said for w in REASON_WORDS.get(args["reason"], [])):
        return {"error_code": "REASON_NOT_GIVEN",
                "message": "The customer has not said why they are returning it. Ask whether they changed "
                           "their mind or the item is faulty/damaged/wrong (route clarify). Do not propose yet."}
    return None


def _call(name: str, args: dict, result: dict) -> dict:
    """One tool_calls entry. Errors also carry their error_code."""
    entry = {"name": name, "args": args, "status": _status(result)}
    if "error_code" in result:
        entry["error_code"] = result["error_code"]
    return entry


def _status(result: dict) -> str:
    return "error" if "error_code" in result else "success"


def _join(items: list[str]) -> str:
    return items[0] if len(items) == 1 else ", ".join(items[:-1]) + " and " + items[-1]


def _reply(answer, route, citations, tool_calls, pending_confirmation, pending=None) -> dict:
    out = {
        "answer": answer,
        "route": route,
        "citations": citations,
        "tool_calls": tool_calls,
        "pending_confirmation": pending_confirmation,
    }
    if pending:
        out["_pending"] = pending
    return out
