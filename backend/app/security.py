"""Authentication (JWT), role-based access control, branch scoping, and login rate limiting."""
from collections import defaultdict
import datetime as dt
import hashlib
import hmac
import os
import time

import jwt
from fastapi import Depends, Header, HTTPException

from . import config
from .db import User, audit, get_db

# Same matrix as the frontend "Roles and access" page.
PERMS = {
    "manager": {"dash", "fc", "event", "stock", "recv", "run", "approve", "cost", "audit", "chat"},
    "staff":   {"dash", "fc", "event", "stock", "recv", "chat"},
    "finance": {"dash", "fc", "cost", "audit", "chat"},
}
ALL_PERMS = set().union(*PERMS.values())

_LOGIN_FAILS: dict[str, list[float]] = defaultdict(list)


def validate_production_config():
    """Fail fast if production mode is started with insecure development defaults."""
    if config.ENVIRONMENT.lower() != "production":
        return
    weak_secrets = {"", "dev-only-change-me", "dev-only-change-me-at-least-32-bytes-key", "change-me-to-a-long-random-string-of-32+chars"}
    if config.JWT_SECRET in weak_secrets or len(config.JWT_SECRET) < 32:
        raise RuntimeError("Production requires a strong JWT_SECRET of at least 32 characters.")
    if "*" in config.CORS_ORIGINS:
        raise RuntimeError("Production forbids wildcard '*' in CORS_ORIGINS.")


def check_login_rate_limit(key: str):
    now_ts = time.monotonic()
    cutoff = now_ts - config.LOGIN_WINDOW_SEC
    recent = [t for t in _LOGIN_FAILS[key] if t >= cutoff]
    _LOGIN_FAILS[key] = recent
    if len(recent) >= config.LOGIN_MAX_ATTEMPTS:
        raise HTTPException(429, "Too many failed login attempts. Try again later.")


def record_failed_login(key: str):
    _LOGIN_FAILS[key].append(time.monotonic())


def clear_login_rate_limit(key: str | None = None):
    if key is None:
        _LOGIN_FAILS.clear()
    else:
        _LOGIN_FAILS.pop(key, None)


def hash_password(pw: str) -> str:
    salt = os.urandom(16)
    return salt.hex() + "$" + hashlib.pbkdf2_hmac("sha256", pw.encode(), salt, 120_000).hex()


def verify_password(pw: str, stored: str) -> bool:
    salt, digest = stored.split("$")
    test = hashlib.pbkdf2_hmac("sha256", pw.encode(), bytes.fromhex(salt), 120_000).hex()
    return hmac.compare_digest(test, digest)


def make_token(user: User) -> str:
    now_dt = dt.datetime.now(dt.timezone.utc)
    exp = now_dt + dt.timedelta(minutes=config.JWT_MINUTES)
    return jwt.encode(
        {"sub": user.username, "role": user.role, "iss": "stocksense", "iat": now_dt, "exp": exp},
        config.JWT_SECRET,
        "HS256",
    )


def current_user(authorization: str = Header(None), db=Depends(get_db)) -> User:
    if not authorization or not authorization.lower().startswith("bearer "):
        raise HTTPException(401, "Missing bearer token")
    try:
        claims = jwt.decode(
            authorization[7:],
            config.JWT_SECRET,
            algorithms=["HS256"],
            issuer="stocksense",
        )
    except jwt.PyJWTError:
        raise HTTPException(401, "Invalid or expired token")
    user = db.query(User).filter_by(username=claims["sub"]).first()
    if not user:
        raise HTTPException(401, "Unknown user")
    return user


def require(perm: str):
    """Dependency factory: 403 and an audit entry when the role lacks the permission."""
    def dep(user: User = Depends(current_user), db=Depends(get_db)) -> User:
        if perm not in PERMS[user.role]:
            audit(db, user, f"blocked: {perm}", f"{user.role} attempted an action that needs '{perm}'", False)
            raise HTTPException(403, f"{user.role} role cannot perform '{perm}'")
        return user
    return dep


def in_scope(user: User, *branches: str) -> bool:
    return user.role != "staff" or user.branch in branches


def check_scope(db, user: User, branch: str):
    if not in_scope(user, branch):
        audit(db, user, "blocked: branch scope", f"{user.username} tried to access {branch}", False)
        raise HTTPException(403, f"Your access is limited to {user.branch}")
