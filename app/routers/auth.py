"""
Auth Router
===========
Provides register/login endpoints and returns bearer tokens.
"""

from __future__ import annotations

import sqlite3
from datetime import datetime, timezone
from uuid import uuid4

from fastapi import APIRouter, HTTPException, status

from app.core.auth_tokens import hash_password, issue_token, verify_password
from app.core.config import settings
from app.db.database import db_create_user, db_get_user_by_email
from app.schemas.models import AuthResponse, AuthUser, LoginRequest, RegisterRequest

router = APIRouter()


def _auth_response(user: dict) -> AuthResponse:
    token = issue_token(user_id=user["id"], email=user["email"])
    return AuthResponse(
        token=token,
        expires_in_seconds=settings.AUTH_TOKEN_TTL_MINUTES * 60,
        user=AuthUser(
            id=user["id"],
            full_name=user["full_name"],
            email=user["email"],
        ),
    )


@router.post(
    "/register",
    response_model=AuthResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Create account and issue token",
)
async def register(payload: RegisterRequest) -> AuthResponse:
    user = {
        "id": str(uuid4()),
        "full_name": payload.full_name.strip(),
        "email": payload.email.strip().lower(),
        "password_hash": hash_password(payload.password),
    }
    try:
        db_create_user(
            user_id=user["id"],
            full_name=user["full_name"],
            email=user["email"],
            password_hash=user["password_hash"],
            created_at=datetime.now(timezone.utc),
        )
    except sqlite3.IntegrityError:
        raise HTTPException(status_code=409, detail="Email is already registered.")
    return _auth_response(user)


@router.post(
    "/login",
    response_model=AuthResponse,
    status_code=status.HTTP_200_OK,
    summary="Authenticate user and issue token",
)
async def login(payload: LoginRequest) -> AuthResponse:
    user = db_get_user_by_email(payload.email)
    if not user or not verify_password(payload.password, user["password_hash"]):
        raise HTTPException(status_code=401, detail="Invalid email or password.")
    return _auth_response(user)
