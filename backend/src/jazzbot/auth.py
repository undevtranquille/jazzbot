"""POST /v1/auth/token: a short-lived guest token, and the check chat requires."""

import secrets
from datetime import UTC, datetime, timedelta
from typing import Annotated, Literal
from uuid import uuid4

import jwt
from fastapi import APIRouter, Depends, HTTPException
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from pydantic import BaseModel

TOKEN_SECONDS = 3600
ALGORITHM = "HS256"
# Drawn when the process starts and kept in memory only: a restart invalidates every
# token. It works with a single worker, since another one would draw another key.
_KEY = secrets.token_bytes(32)

router = APIRouter()
# auto_error off: require_token raises one same 401 for every failure.
_bearer = HTTPBearer(auto_error=False)


class TokenResponse(BaseModel):
    access_token: str
    token_type: Literal["bearer"] = "bearer"
    expires_in: int = TOKEN_SECONDS


def create_token() -> str:
    now = datetime.now(UTC)
    claims = {
        "sub": str(uuid4()),
        "iat": now,
        "exp": now + timedelta(seconds=TOKEN_SECONDS),
    }
    return jwt.encode(claims, _KEY, algorithm=ALGORITHM)


def require_token(
    credentials: Annotated[HTTPAuthorizationCredentials | None, Depends(_bearer)],
) -> str:
    """Return the token's `sub`, or raise a 401."""
    unauthorized = HTTPException(
        status_code=401,
        detail="Not authenticated",
        headers={"WWW-Authenticate": "Bearer"},
    )
    if credentials is None:
        raise unauthorized
    try:
        claims = jwt.decode(
            credentials.credentials,
            _KEY,
            # Fixed here: the token's own header must not choose how it is checked.
            algorithms=[ALGORITHM],
            options={"require": ["sub", "iat", "exp"]},
        )
    except jwt.InvalidTokenError:
        raise unauthorized from None
    sub: str = claims["sub"]
    return sub


@router.post("/auth/token")
def issue_token() -> TokenResponse:
    return TokenResponse(access_token=create_token())
