"""POST /v1/chat: one agent run over the history the client re-sends each call."""

from typing import Annotated, Literal

from fastapi import APIRouter, Depends, HTTPException, Request
from pydantic import AfterValidator, BaseModel, Field, model_validator

from jazzbot.agent import Agent, AgentStepLimit
from jazzbot.auth import require_token
from jazzbot.llm import LLMError

# Caps bounding the demo's cost, checked by validation (422) before any LLM call.
MAX_MESSAGES = 10
MAX_USER_WORDS = 100
# Assistant messages come from the client and can be forged: capped too, higher.
MAX_ASSISTANT_WORDS = 500
# Char cap = this × word cap, so a long word without spaces is still caught.
CHARS_PER_WORD = 10
STEP_LIMIT_REPLY = "I couldn't reach a conclusion. Try asking a simpler question."

router = APIRouter()


def _capped(words: int) -> AfterValidator:
    def check(content: str) -> str:
        # Characters first, so split() never runs on an oversized string.
        if len(content) > words * CHARS_PER_WORD:
            raise ValueError(f"more than {words * CHARS_PER_WORD} characters")
        if len(content.split()) > words:
            raise ValueError(f"more than {words} words")
        return content

    return AfterValidator(check)


class UserMessage(BaseModel):
    role: Literal["user"]
    content: Annotated[str, _capped(MAX_USER_WORDS)]


class AssistantMessage(BaseModel):
    role: Literal["assistant"]
    content: Annotated[str, _capped(MAX_ASSISTANT_WORDS)]


# The role picks the model: any other role (system, tool, ...) is a 422.
ChatMessage = Annotated[UserMessage | AssistantMessage, Field(discriminator="role")]


class ChatRequest(BaseModel):
    messages: list[ChatMessage] = Field(min_length=1, max_length=MAX_MESSAGES)

    @model_validator(mode="after")
    def _ends_with_user(self) -> ChatRequest:
        if self.messages[-1].role != "user":
            raise ValueError("the last message must be a user message")
        return self


class ChatResponse(BaseModel):
    reply: str


def get_agent(request: Request) -> Agent:
    agent: Agent = request.app.state.agent
    return agent


# In the decorator: chat needs a valid token, not yet its `sub`.
@router.post("/chat", dependencies=[Depends(require_token)])
async def chat(
    body: ChatRequest, agent: Annotated[Agent, Depends(get_agent)]
) -> ChatResponse:
    try:
        reply = await agent.run([message.model_dump() for message in body.messages])
    except AgentStepLimit:
        # The model did not conclude, the server did not fail: a fixed reply, 200.
        return ChatResponse(reply=STEP_LIMIT_REPLY)
    except LLMError:
        # Fixed body: the endpoint is public, and the error type is already traced.
        raise HTTPException(status_code=503, detail="LLM unavailable") from None
    return ChatResponse(reply=reply)
