"""API keys and body-size limit."""

import hashlib
import hmac
import re
import secrets
import sys
from collections.abc import Mapping

from starlette.responses import JSONResponse
from starlette.types import ASGIApp, Message, Receive, Scope, Send


def hash_key(api_key: str) -> str:
    # Plain SHA-256 is enough because keys are 256-bit random values, not passwords.
    return hashlib.sha256(api_key.encode()).hexdigest()


def find_user(key_hashes: Mapping[str, str], api_key: str) -> str | None:
    """Return the key's owner. Checks every entry so timing reveals nothing."""
    digest = hash_key(api_key)
    match = None
    for user, expected in key_hashes.items():
        if hmac.compare_digest(digest, expected):
            match = user
    return match


class BodyLimit:
    """Rejects bodies over the limit, chunked ones included."""

    def __init__(self, app: ASGIApp, max_bytes: int) -> None:
        self._app = app
        self._max_bytes = max_bytes

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self._app(scope, receive, send)
            return
        body = bytearray()
        more = True
        while more:
            message = await receive()
            if message["type"] == "http.disconnect":
                return
            body += message.get("body", b"")
            more = message.get("more_body", False)
            if len(body) > self._max_bytes:
                response = JSONResponse({"detail": "Request body too large"}, status_code=413)
                await response(scope, receive, send)
                return
        replayed = False

        async def replay() -> Message:
            nonlocal replayed
            if replayed:
                return await receive()
            replayed = True
            return {"type": "http.request", "body": bytes(body), "more_body": False}

        await self._app(scope, replay, send)


def main() -> None:
    """Create an API key: ``python -m local_llm.security alice``."""
    if len(sys.argv) != 2 or not re.fullmatch(r"[a-z0-9_-]{1,64}", sys.argv[1]):
        sys.exit("usage: python -m local_llm.security USER   (a-z, 0-9, '_' and '-')")
    api_key = secrets.token_urlsafe(32)
    print(f"API key (shown once): {api_key}")
    print(f'LLM_API_KEY_HASHES={{"{sys.argv[1]}": "{hash_key(api_key)}"}}')


if __name__ == "__main__":
    main()
