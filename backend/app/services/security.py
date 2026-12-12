from datetime import datetime, timedelta, timezone

import jwt
from jwt.exceptions import InvalidTokenError
from pwdlib import PasswordHash

from app.config import get_required_setting, get_setting


password_hasher = PasswordHash.recommended()


def hash_password(password: str) -> str:
    return password_hasher.hash(password)


def verify_password(password: str, hashed_password: str) -> bool:
    return password_hasher.verify(password, hashed_password)


def create_access_token(user_id: int) -> str:
    secret = get_required_setting("JWT_SECRET_KEY")
    algorithm = get_setting("JWT_ALGORITHM", "HS256")
    expires_minutes = int(
        get_setting("ACCESS_TOKEN_EXPIRE_MINUTES", "30")
    )

    now = datetime.now(timezone.utc)

    payload = {
        "sub": str(user_id),
        "iat": now,
        "exp": now + timedelta(minutes=expires_minutes),
    }

    return jwt.encode(payload, secret, algorithm=algorithm)


def decode_access_token(token: str) -> dict | None:
    secret = get_required_setting("JWT_SECRET_KEY")
    algorithm = get_setting("JWT_ALGORITHM", "HS256")

    try:
        payload = jwt.decode(
            token,
            secret,
            algorithms=[algorithm],
        )

        if not payload.get("sub"):
            return None

        return payload

    except InvalidTokenError:
        return None
