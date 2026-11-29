"""Local password lock & session token guard using Python stdlib scrypt (zero cloud/external deps)."""

from __future__ import annotations

import hashlib
import hmac
import json
import secrets
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def _scrypt_hash(password: str, salt: bytes) -> bytes:
    return hashlib.scrypt(
        password.encode("utf-8"),
        salt=salt,
        n=16384,
        r=8,
        p=1,
        dklen=32,
    )


class LocalSecurityManager:
    """Manages optional local app password lock stored beside index.db."""

    def __init__(self, data_dir: Path) -> None:
        self.data_dir = Path(data_dir)
        self.lock_file = self.data_dir / "app_lock.json"
        self._lock = threading.Lock()
        self._active_tokens: set[str] = set()

    def _read_config(self) -> dict[str, Any] | None:
        if not self.lock_file.is_file():
            return None
        try:
            raw = json.loads(self.lock_file.read_text(encoding="utf-8"))
            if isinstance(raw, dict) and raw.get("salt_hex") and raw.get("hash_hex"):
                return raw
        except Exception:
            return None
        return None

    def is_password_enabled(self) -> bool:
        with self._lock:
            return self._read_config() is not None

    def is_token_valid(self, token: str | None) -> bool:
        if not self.is_password_enabled():
            return True
        if not token:
            return False
        with self._lock:
            return any(hmac.compare_digest(token, t) for t in self._active_tokens)

    def get_status(self, token: str | None = None) -> dict[str, Any]:
        enabled = self.is_password_enabled()
        unlocked = True if not enabled else self.is_token_valid(token)
        return {
            "password_enabled": enabled,
            "locked": enabled and not unlocked,
            "unlocked": unlocked,
        }

    def _verify_password_locked(self, password: str, cfg: dict[str, Any]) -> bool:
        try:
            salt = bytes.fromhex(str(cfg["salt_hex"]))
            expected = bytes.fromhex(str(cfg["hash_hex"]))
            derived = _scrypt_hash(password, salt)
            return hmac.compare_digest(derived, expected)
        except Exception:
            return False

    def set_password(self, new_password: str, current_password: str | None = None) -> str:
        clean_new = (new_password or "").strip()
        if len(clean_new) < 4:
            raise ValueError("Password must be at least 4 characters long.")

        with self._lock:
            existing = self._read_config()
            if existing is not None:
                if not current_password or not self._verify_password_locked(current_password, existing):
                    raise PermissionError("Current password is incorrect.")

            salt = secrets.token_bytes(16)
            digest = _scrypt_hash(clean_new, salt)
            self.data_dir.mkdir(parents=True, exist_ok=True)
            self.lock_file.write_text(
                json.dumps(
                    {
                        "kdf": "scrypt",
                        "n": 16384,
                        "r": 8,
                        "p": 1,
                        "salt_hex": salt.hex(),
                        "hash_hex": digest.hex(),
                        "updated_at": datetime.now(timezone.utc).replace(microsecond=0).isoformat(),
                    },
                    indent=2,
                ),
                encoding="utf-8",
            )
            token = secrets.token_urlsafe(32)
            self._active_tokens = {token}
            return token

    def unlock(self, password: str) -> str:
        with self._lock:
            cfg = self._read_config()
            if cfg is None:
                return ""
            if not self._verify_password_locked(password or "", cfg):
                raise PermissionError("Incorrect password.")
            token = secrets.token_urlsafe(32)
            self._active_tokens.add(token)
            return token

    def lock(self) -> None:
        with self._lock:
            self._active_tokens.clear()

    def disable(self, current_password: str) -> None:
        with self._lock:
            cfg = self._read_config()
            if cfg is None:
                return
            if not self._verify_password_locked(current_password or "", cfg):
                raise PermissionError("Current password is incorrect.")
            try:
                self.lock_file.unlink()
            except OSError:
                pass
            self._active_tokens.clear()
