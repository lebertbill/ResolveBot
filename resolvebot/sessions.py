"""In-memory chat sessions, keyed by session_id. Each session belongs to one customer."""
from __future__ import annotations

import json
import threading
from dataclasses import dataclass, field

MAX_HISTORY_TURNS = 8


@dataclass
class Session:
    session_id: str
    customer_id: str
    turns: list[tuple[str, str]] = field(default_factory=list)   # (customer message, assistant answer)
    pending: dict | None = None                                  # {"name": tool, "args": {...}} or None
    lock: threading.Lock = field(default_factory=threading.Lock)

    def add_turn(self, user: str, assistant: str) -> None:
        self.turns.append((user, assistant))
        self.turns = self.turns[-MAX_HISTORY_TURNS:]

    def history_messages(self) -> list[dict]:
        msgs = []
        for u, a in self.turns:
            msgs.append({"role": "user", "content": u})
            msgs.append({"role": "assistant", "content": json.dumps({"action": "reply", "answer": a})})
        return msgs


class SessionStore:
    def __init__(self):
        self._sessions: dict[str, Session] = {}
        self._lock = threading.Lock()

    def get_or_create(self, session_id: str, customer_id: str) -> Session | None:
        """Returns None when the session exists but belongs to another customer (-> HTTP 403)."""
        with self._lock:
            s = self._sessions.get(session_id)
            if s is None:
                s = self._sessions[session_id] = Session(session_id, customer_id)
            return s if s.customer_id == customer_id else None
