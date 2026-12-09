"""Short-lived conversations, in memory only: one per guest token, keyed by `sub`."""

import time
from collections.abc import Callable
from dataclasses import dataclass, field
from uuid import UUID, uuid4

from fastapi import HTTPException

from jazzbot import traces
from jazzbot.llm.gateway import Message

IDLE_SECONDS = 3600
MAX_USER_MESSAGES = 10
MAX_CONVERSATIONS = 20


# eq=False: two conversations are the same only if they are the same object.
@dataclass(eq=False)
class Conversation:
    sub: str
    last_used: float
    id: UUID = field(default_factory=uuid4)
    messages: list[Message] = field(default_factory=list)


def _not_found() -> HTTPException:
    # The same for an unknown, expired, deleted or other guest's conversation.
    return HTTPException(status_code=404, detail="Conversation not found")


class Conversations:
    """No lock: only `async def` routes use it, so all calls run in the event loop's
    thread, and no method awaits, so none can be interrupted by another request."""

    def __init__(self, clock: Callable[[], float] = time.monotonic) -> None:
        self._clock = clock
        self._saved: dict[str, Conversation] = {}
        # The conversation whose send waits for the LLM. The object itself marks that
        # send: after a delete, the same guest's next send is another object.
        self._sending: dict[str, Conversation] = {}

    def get(self, sub: str) -> Conversation:
        self._drop_expired()
        conversation = self._saved.get(sub)
        if conversation is None:
            raise _not_found()
        conversation.last_used = self._clock()
        return conversation

    def delete(self, sub: str) -> None:
        self._sending.pop(sub, None)  # its reply will not be saved
        conversation = self._saved.pop(sub, None)
        if conversation is not None:
            self._trace("conversation.deleted", conversation)

    def begin(self, sub: str, conversation_id: UUID | None) -> Conversation:
        """Start a send, in a new conversation when there is no id; end() ends it."""
        if sub in self._sending:
            raise HTTPException(status_code=409, detail="Reply in progress")
        self._drop_expired()
        if conversation_id is None:
            self.delete(sub)
            conversation = Conversation(sub, self._clock())
        else:
            saved = self._saved.get(sub)
            if saved is None or saved.id != conversation_id:
                raise _not_found()
            # Each question is stored with its reply.
            if len(saved.messages) // 2 >= MAX_USER_MESSAGES:
                raise HTTPException(status_code=403, detail="Message limit reached")
            conversation = saved
            conversation.last_used = self._clock()
        self._sending[sub] = conversation
        return conversation

    def save(self, conversation: Conversation, question: Message, reply: str) -> None:
        """Store a question and its reply, or raise a 404 if deleted meanwhile."""
        sub = conversation.sub
        if self._sending.get(sub) is not conversation:
            raise _not_found()
        conversation.messages += [question, {"role": "assistant", "content": reply}]
        conversation.last_used = self._clock()
        if sub in self._saved:
            return
        self._saved[sub] = conversation
        self._trace("conversation.created", conversation)
        if len(self._saved) > MAX_CONVERSATIONS:
            self.delete(min(self._saved.values(), key=lambda c: c.last_used).sub)

    def end(self, conversation: Conversation) -> None:
        """Let the guest send again, unless a newer send took over after a delete."""
        if self._sending.get(conversation.sub) is conversation:
            del self._sending[conversation.sub]

    def _drop_expired(self) -> None:
        limit = self._clock() - IDLE_SECONDS
        expired = [c.sub for c in self._saved.values() if c.last_used <= limit]
        for sub in expired:
            self.delete(sub)

    def _trace(self, event: str, conversation: Conversation) -> None:
        # Never the messages: these events are logged whatever the LLM profile.
        traces.emit(event, sub=conversation.sub, conversation_id=str(conversation.id))
