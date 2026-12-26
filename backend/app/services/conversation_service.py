"""Bounded session memory and context-aware follow-up query rewriting."""

from __future__ import annotations

import re
import threading
import uuid
from collections import OrderedDict, deque
from dataclasses import dataclass
from typing import Deque, List, Optional

_FOLLOWUP_PATTERNS = re.compile(
    r"\b(?:what about|how about|and for|what if|and if|how long does that|"
    r"is that|is it|does it|do they|can i|can they|them|those|these|that|"
    r"its|same|above|previous|else|senior citizen|senior citizens|after 24|"
    r"before 24|metal|luxe|neo|physical|digital)\b",
    re.IGNORECASE,
)

_STANDALONE_TOPIC_RE = re.compile(
    r"\b(?:fixed deposit|fd|upi|credit card|savings account|personal loan|kyc|"
    r"video kyc|digital gold|mutual fund|sip|tds|15g|15h|atm|imps|neft|rtgs|"
    r"ovd|dormant|fraud|crypto|home loan|foreclosure)\b",
    re.IGNORECASE,
)


@dataclass
class ConversationTurn:
    """Single message turn inside a customer session."""

    role: str  # "user" | "assistant"
    content: str


class ConversationService:
    """Thread-safe LRU-bounded in-memory session store with follow-up query resolution."""

    def __init__(self, max_turns: int = 6, max_sessions: int = 500) -> None:
        self.max_turns = max_turns
        self.max_sessions = max(1, max_sessions)
        self._lock = threading.Lock()
        # Each turn pair is 2 messages (user + assistant); OrderedDict bounds total sessions via LRU
        self._sessions: "OrderedDict[str, Deque[ConversationTurn]]" = OrderedDict()

    def _get_or_create_deque(self, cid: str) -> Deque[ConversationTurn]:
        if cid in self._sessions:
            self._sessions.move_to_end(cid)
            return self._sessions[cid]
        while len(self._sessions) >= self.max_sessions:
            self._sessions.popitem(last=False)
        buf: Deque[ConversationTurn] = deque(maxlen=self.max_turns * 2)
        self._sessions[cid] = buf
        return buf

    def ensure_session(self, conversation_id: Optional[str]) -> str:
        """Return validated conversation ID or generate a new session ID."""
        cid = (conversation_id or "").strip() or f"session_{uuid.uuid4().hex[:10]}"
        with self._lock:
            self._get_or_create_deque(cid)
        return cid

    def get_history(self, conversation_id: str) -> List[ConversationTurn]:
        """Return bounded conversation history for a session."""
        with self._lock:
            if conversation_id not in self._sessions:
                return []
            self._sessions.move_to_end(conversation_id)
            return list(self._sessions[conversation_id])

    def add_exchange(self, conversation_id: str, user_message: str, assistant_message: str) -> None:
        """Record a completed user/assistant exchange."""
        with self._lock:
            buf = self._get_or_create_deque(conversation_id)
            buf.append(ConversationTurn(role="user", content=user_message))
            buf.append(ConversationTurn(role="assistant", content=assistant_message))

    def clear_session(self, conversation_id: str) -> bool:
        """Clear history for a conversation ID; returns True if session existed."""
        with self._lock:
            existed = conversation_id in self._sessions
            self._sessions.pop(conversation_id, None)
            return existed

    def rewrite_query(self, conversation_id: str, current_question: str) -> str:
        """Expand ambiguous follow-up queries with prior user context for accurate retrieval."""
        history = self.get_history(conversation_id)
        if not history:
            return current_question

        cleaned = current_question.strip()
        word_count = len(cleaned.split())
        has_followup_cue = bool(_FOLLOWUP_PATTERNS.search(cleaned))
        has_standalone_topic = bool(_STANDALONE_TOPIC_RE.search(cleaned))

        # Rewrite when question is short/referential or lacks an explicit financial product anchor
        if (word_count <= 7 and not has_standalone_topic) or (has_followup_cue and not has_standalone_topic):
            recent_user_turns = [t.content for t in history if t.role == "user"]
            if recent_user_turns:
                # Walk backward to locate the latest standalone topical anchor rather than chaining follow-up-only turns
                anchor = next(
                    (turn for turn in reversed(recent_user_turns) if _STANDALONE_TOPIC_RE.search(turn)),
                    recent_user_turns[-1],
                )
                return f"{anchor} — Follow-up: {cleaned}"

        return cleaned

    def format_history_for_prompt(self, conversation_id: str) -> str:
        """Format recent turns cleanly as untrusted conversation context for the LLM."""
        history = self.get_history(conversation_id)
        if not history:
            return ""
        lines = []
        for turn in history[-(self.max_turns * 2) :]:
            speaker = "Customer" if turn.role == "user" else "Assistant"
            lines.append(f"{speaker}: {turn.content}")
        return "\n".join(lines)
