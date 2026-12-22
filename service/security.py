from datetime import datetime, timedelta, timezone
import jwt
from fastapi import Depends, HTTPException, Request
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from pwdlib import PasswordHash
from sqlalchemy import select
from sqlalchemy.orm import Session
from .db import User

passwords = PasswordHash.recommended()
bearer = HTTPBearer(auto_error=False)


def session(request: Request):
    with request.app.state.sessions() as db:
        yield db


def current_user(
    request: Request, credentials: HTTPAuthorizationCredentials | None = Depends(bearer), db: Session = Depends(session)
) -> User:
    error = HTTPException(401, "Invalid or missing bearer token", headers={"WWW-Authenticate": "Bearer"})
    if credentials is None:
        raise error
    try:
        data = jwt.decode(
            credentials.credentials,
            request.app.state.settings.jwt_secret.get_secret_value(),
            algorithms=["HS256"],
            options={"require": ["exp", "sub", "iat"]},
        )
        user = db.get(User, int(data["sub"]))
    except (jwt.PyJWTError, ValueError, TypeError):
        raise error from None
    if user is None:
        raise error
    return user


def administrator(user: User = Depends(current_user)) -> User:
    if user.role != "admin":
        raise HTTPException(403, "Administrator role required")
    return user


def issue_token(request: Request, user: User) -> str:
    now = datetime.now(timezone.utc)
    return jwt.encode(
        {"sub": str(user.id), "iat": now, "exp": now + timedelta(minutes=request.app.state.settings.token_minutes)},
        request.app.state.settings.jwt_secret.get_secret_value(),
        algorithm="HS256",
    )


def find_user(db: Session, username: str) -> User | None:
    return db.scalar(select(User).where(User.username == username))
