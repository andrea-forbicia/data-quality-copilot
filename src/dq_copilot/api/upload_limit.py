"""Refuse a request body larger than a limit, before it is stored (D40).

Starlette reads the whole multipart body, and writes the uploaded files to
temporary files, before the endpoint runs: a check in the endpoint would come
after a huge file has already filled the disk. This ASGI middleware sits in
front of the app and answers 413 as early as it can:

- at once, when the ``Content-Length`` header announces too many bytes;
- otherwise while the body arrives (no header, or a header that lies): once the
  bytes received pass the limit, the next read raises ``HTTPException(413)``.
  FastAPI lets an ``HTTPException`` raised while it reads the body through, so
  the client gets the usual ``{"detail": ...}`` answer.
"""

import json

from fastapi import HTTPException, status
from starlette.types import ASGIApp, Message, Receive, Scope, Send


def too_large_detail(max_bytes: int) -> str:
    return f"request body too large: the limit is {max_bytes / 1_000_000:g} MB"


class UploadLimitMiddleware:
    """Answer 413 to an HTTP request whose body is larger than ``max_bytes``."""

    def __init__(self, app: ASGIApp, max_bytes: int) -> None:
        if max_bytes < 1:
            raise ValueError(f"max_bytes must be at least 1, not {max_bytes}")
        self.app = app
        self.max_bytes = max_bytes

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        declared = _content_length(scope)
        if declared is not None and declared > self.max_bytes:
            await self._refuse(send)
            return

        received = 0
        started = False

        async def limited_receive() -> Message:
            nonlocal received
            message = await receive()
            if message["type"] == "http.request":
                received += len(message.get("body", b""))
                if received > self.max_bytes:
                    raise HTTPException(
                        status.HTTP_413_CONTENT_TOO_LARGE,
                        too_large_detail(self.max_bytes),
                    )
            return message

        async def tracked_send(message: Message) -> None:
            nonlocal started
            if message["type"] == "http.response.start":
                started = True
            await send(message)

        try:
            await self.app(scope, limited_receive, tracked_send)
        except HTTPException as error:
            # Raised outside FastAPI's body parsing (by a route that reads the
            # body itself): answer here, if no response has started yet.
            if error.status_code != status.HTTP_413_CONTENT_TOO_LARGE or started:
                raise
            await self._refuse(send)

    async def _refuse(self, send: Send) -> None:
        body = json.dumps({"detail": too_large_detail(self.max_bytes)}).encode()
        await send(
            {
                "type": "http.response.start",
                "status": status.HTTP_413_CONTENT_TOO_LARGE,
                "headers": [
                    (b"content-type", b"application/json"),
                    (b"content-length", str(len(body)).encode()),
                    # The rest of the body is not read: the client must not
                    # reuse the connection.
                    (b"connection", b"close"),
                ],
            }
        )
        await send({"type": "http.response.body", "body": body})


def _content_length(scope: Scope) -> int | None:
    """The ``Content-Length`` header as a number, or None if absent or invalid."""
    headers: list[tuple[bytes, bytes]] = scope.get("headers", [])
    for name, value in headers:
        if name.lower() == b"content-length":
            text = value.decode("latin-1").strip()
            return int(text) if text.isdigit() else None
    return None
