"""Tests for the body size limit, with and without a Content-Length header."""

import asyncio
from collections.abc import Iterator

import pytest
from fastapi import FastAPI, HTTPException, Request, UploadFile
from fastapi.testclient import TestClient
from starlette.types import Message, Receive, Scope, Send

from dq_copilot.api.upload_limit import UploadLimitMiddleware

LIMIT = 100


def make_client() -> tuple[TestClient, list[str]]:
    """An app with the limit; ``reached`` records the endpoints that ran."""
    app = FastAPI()
    reached: list[str] = []

    @app.post("/raw")
    async def raw(request: Request) -> dict:
        reached.append("raw")
        return {"bytes": len(await request.body())}

    @app.post("/upload")
    def upload(file: UploadFile) -> dict:
        reached.append("upload")
        return {"bytes": len(file.file.read())}

    app.add_middleware(UploadLimitMiddleware, max_bytes=LIMIT)
    return TestClient(app), reached


def chunks(total: int, size: int = 30) -> Iterator[bytes]:
    """A body sent in chunks: httpx sends no Content-Length for it."""
    while total > 0:
        yield b"x" * min(size, total)
        total -= size


def test_a_body_within_the_limit_passes() -> None:
    client, reached = make_client()

    response = client.post("/raw", content=b"x" * LIMIT)

    assert response.status_code == 200
    assert response.json() == {"bytes": LIMIT}


def test_a_declared_length_over_the_limit_is_refused_before_the_app() -> None:
    client, reached = make_client()

    response = client.post("/raw", content=b"x" * (LIMIT + 1))

    assert response.status_code == 413
    assert response.headers["connection"] == "close"
    assert reached == []


def test_a_streamed_body_over_the_limit_is_refused_while_it_arrives() -> None:
    client, reached = make_client()

    response = client.post("/raw", content=chunks(LIMIT * 3))

    assert response.status_code == 413
    assert response.json()["detail"].startswith("request body too large")


def test_a_streamed_body_within_the_limit_passes() -> None:
    client, _ = make_client()

    response = client.post("/raw", content=chunks(LIMIT - 10))

    assert response.status_code == 200
    assert response.json() == {"bytes": LIMIT - 10}


def test_a_streamed_upload_over_the_limit_never_reaches_the_endpoint() -> None:
    client, reached = make_client()
    boundary = "b0undary"
    head = (
        f'--{boundary}\r\nContent-Disposition: form-data; name="file"; '
        'filename="big.csv"\r\nContent-Type: text/csv\r\n\r\n'
    ).encode()

    def body() -> Iterator[bytes]:
        yield head
        yield from chunks(LIMIT * 5)
        yield f"\r\n--{boundary}--\r\n".encode()

    response = client.post(
        "/upload",
        content=body(),
        headers={"content-type": f"multipart/form-data; boundary={boundary}"},
    )

    assert response.status_code == 413
    assert reached == []


def test_the_limit_must_be_positive() -> None:
    with pytest.raises(ValueError, match="at least 1"):
        UploadLimitMiddleware(FastAPI(), max_bytes=0)


# The middleware called as a plain ASGI app, for the paths FastAPI never takes.


def call(
    app: object, scope: Scope, messages: list[Message], max_bytes: int = LIMIT
) -> list[Message]:
    """Run the middleware around ``app`` on one request; return what it sent."""
    sent: list[Message] = []
    queue = list(messages)

    async def receive() -> Message:
        return queue.pop(0)

    async def send(message: Message) -> None:
        sent.append(message)

    asyncio.run(UploadLimitMiddleware(app, max_bytes)(scope, receive, send))
    return sent


HTTP = {"type": "http", "method": "POST", "path": "/", "headers": []}


async def read_body(scope: Scope, receive: Receive, send: Send) -> None:
    """A raw ASGI app that reads the whole body itself, with no FastAPI around it."""
    while (await receive()).get("more_body", False):
        pass
    await send({"type": "http.response.start", "status": 200, "headers": []})
    await send({"type": "http.response.body", "body": b"ok"})


def test_a_scope_that_is_not_http_passes_through() -> None:
    seen: list[str] = []

    async def app(scope: Scope, receive: Receive, send: Send) -> None:
        seen.append(scope["type"])

    call(app, {"type": "lifespan"}, [])

    assert seen == ["lifespan"]


def test_a_disconnect_message_is_not_counted() -> None:
    received: list[Message] = []

    async def app(scope: Scope, receive: Receive, send: Send) -> None:
        received.append(await receive())

    call(app, HTTP, [{"type": "http.disconnect"}])

    assert received == [{"type": "http.disconnect"}]


def test_a_raw_app_that_reads_too_much_gets_413_from_the_middleware() -> None:
    body = {"type": "http.request", "body": b"x" * 60, "more_body": True}

    sent = call(read_body, HTTP, [body, body])

    assert sent[0]["status"] == 413
    assert (b"connection", b"close") in sent[0]["headers"]


def test_a_413_after_the_response_started_is_raised_again() -> None:
    async def app(scope: Scope, receive: Receive, send: Send) -> None:
        await send({"type": "http.response.start", "status": 200, "headers": []})
        await receive()

    body = {"type": "http.request", "body": b"x" * (LIMIT + 1)}

    with pytest.raises(HTTPException) as error:
        call(app, HTTP, [body])

    assert error.value.status_code == 413


def test_another_http_exception_is_raised_again() -> None:
    async def app(scope: Scope, receive: Receive, send: Send) -> None:
        raise HTTPException(404)

    with pytest.raises(HTTPException) as error:
        call(app, HTTP, [])

    assert error.value.status_code == 404
