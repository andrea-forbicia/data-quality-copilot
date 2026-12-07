"""Tests for the body size limit, with and without a Content-Length header."""

from collections.abc import Iterator

import pytest
from fastapi import FastAPI, Request, UploadFile
from fastapi.testclient import TestClient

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
