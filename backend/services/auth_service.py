"""User registration and authentication service using salted PBKDF2-SHA256 hashing."""

from __future__ import annotations

import hashlib
import hmac
import json
import re
import secrets
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

from backend.config import DATA_DIR

USERS_FILE = DATA_DIR / "users.json"
_EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")


def _hash_password(password: str, salt: Optional[str] = None) -> Tuple[str, str]:
    salt_hex = salt or secrets.token_hex(16)
    digest = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt_hex.encode("utf-8"), 120_000).hex()
    return salt_hex, digest


def _load_users() -> Dict[str, Dict[str, Any]]:
    if not USERS_FILE.exists():
        salt, digest = _hash_password("neurawatt123")
        default_users = {
            "demo@neurawatt.in": {
                "full_name": "Ankita Dutta (Demo)",
                "email": "demo@neurawatt.in",
                "household_name": "Bhubaneswar Smart Home #01",
                "district": "Khordha",
                "salt": salt,
                "password_hash": digest,
                "created_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            }
        }
        _save_users(default_users)
        return default_users
    try:
        with USERS_FILE.open("r", encoding="utf-8") as fh:
            data = json.load(fh)
        return data if isinstance(data, dict) else {}
    except (OSError, json.JSONDecodeError):
        return {}


def _save_users(users: Dict[str, Dict[str, Any]]) -> None:
    USERS_FILE.parent.mkdir(parents=True, exist_ok=True)
    with USERS_FILE.open("w", encoding="utf-8") as fh:
        json.dump(users, fh, indent=2, ensure_ascii=False)


def register_user(
    full_name: str,
    email: str,
    password: str,
    household_name: str = "My Smart Home",
    district: str = "Khordha",
) -> Tuple[bool, str, Optional[Dict[str, Any]]]:
    """Validate and register a new user account."""
    clean_name = (full_name or "").strip()
    clean_email = (email or "").strip().lower()
    clean_household = (household_name or "My Smart Home").strip()

    if len(clean_name) < 2:
        return False, "Full name must be at least 2 characters.", None
    if not _EMAIL_RE.match(clean_email):
        return False, "Please enter a valid email address.", None
    if not password or len(password) < 6:
        return False, "Password must be at least 6 characters.", None

    users = _load_users()
    if clean_email in users:
        return False, "An account with this email already exists.", None

    salt, digest = _hash_password(password)
    user_record = {
        "full_name": clean_name,
        "email": clean_email,
        "household_name": clean_household,
        "district": (district or "Khordha").strip(),
        "salt": salt,
        "password_hash": digest,
        "created_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    }
    users[clean_email] = user_record
    _save_users(users)
    public_user = {k: v for k, v in user_record.items() if k not in ("salt", "password_hash")}
    return True, "Registration successful.", public_user


def authenticate_user(email: str, password: str) -> Tuple[bool, str, Optional[Dict[str, Any]]]:
    """Verify email and password against stored user records."""
    clean_email = (email or "").strip().lower()
    if not clean_email or not password:
        return False, "Email and password are required.", None

    users = _load_users()
    record = users.get(clean_email)
    if not record:
        return False, "Invalid email or password.", None

    _, candidate_hash = _hash_password(password, salt=record["salt"])
    if not hmac.compare_digest(candidate_hash, record["password_hash"]):
        return False, "Invalid email or password.", None

    public_user = {k: v for k, v in record.items() if k not in ("salt", "password_hash")}
    return True, "Login successful.", public_user
