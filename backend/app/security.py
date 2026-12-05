"""Authentication (JWT) and role-based access control with branch scoping."""
import datetime as dt
import hashlib
import hmac
import os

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


def hash_password(pw: str) -> str:
    salt = os.urandom(16)
    return salt.hex() + "$" + hashlib.pbkdf2_hmac("sha256", pw.encode(), salt, 120_000).hex()


def verify_password(pw: str, stored: str) -> bool:
    salt, digest = stored.split("$")
    test = hashlib.pbkdf2_hmac("sha256", pw.encode(), bytes.fromhex(salt), 120_000).hex()
    return hmac.compare_digest(test, digest)


def make_token(user: User) -> str:
    exp = dt.datetime.now(dt.timezone.utc) + dt.timedelta(minutes=config.JWT_MINUTES)
    return jwt.encode({"sub": user.username, "role": user.role, "exp": exp}, config.JWT_SECRET, "HS256")


def current_user(authorization: str = Header(None), db=Depends(get_db)) -> User:
    if not authorization or not authorization.lower().startswith("bearer "):
        raise HTTPException(401, "Missing bearer token")
    try:
        claims = jwt.decode(authorization[7:], config.JWT_SECRET, algorithms=["HS256"])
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
