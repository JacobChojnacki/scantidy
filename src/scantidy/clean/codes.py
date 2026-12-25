"""Turn patients and IDs into codes that are always the same here and mean nothing elsewhere."""

from __future__ import annotations

import hashlib
import hmac
import os
import re
import secrets

from base64 import b32encode
from datetime import timedelta

from scantidy.read.cache import cache_folder


class Coder:
    """Turns IDs into codes that are always the same on this computer and mean nothing elsewhere."""

    def __init__(self, secret: bytes) -> None:
        self.secret = secret

    @classmethod
    def for_project(cls, project: str) -> Coder:
        name = re.sub(r"[^\w-]+", "_", project)
        path = cache_folder() / f"{name}.key"
        try:
            with open(path, "xb") as stream:
                os.chmod(path, 0o600)
                stream.write(secrets.token_bytes(32))
        except FileExistsError:
            pass
        secret = path.read_bytes()
        if len(secret) != 32:
            raise ValueError(f"The key file is damaged: {path}")
        return cls(secret)

    def digest(self, kind: str, value: str) -> bytes:
        return hmac.new(self.secret, f"{kind}:{value}".encode(), hashlib.sha256).digest()

    def patient(self, patient_id: str) -> str:
        return "P-" + b32encode(self.digest("patient", patient_id.strip().casefold()))[:8].decode()

    def uid(self, uid: str) -> str:
        return f"2.25.{int.from_bytes(self.digest('uid', uid)[:16], 'big')}"

    def shift(self, patient_id: str) -> timedelta:
        """Days to move this patient's dates back: 1 to 10 years, the same for every date."""
        return timedelta(days=365 + int.from_bytes(self.digest("shift", patient_id.strip().casefold())[:4], "big") % 3285)
