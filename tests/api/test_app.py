"""Tests for the HTTP API, with ``TestClient`` and a fake Ollama: no LLM call."""

import io
import json
from pathlib import Path

import httpx
import ollama
import polars as pl
import pytest
from fastapi.testclient import TestClient

from dq_copilot.api.app import create_app
from dq_copilot.llm.call_log import read_call_log
from dq_copilot.llm.client import OllamaClient
from dq_copilot.settings import Settings

PROMPTS = Path(__file__).parents[2] / "prompts"
CSV = b"age,country\n30,Italy\n41,NA\n-5,France\n"
RULES = {
    "rules": [
        {"rule": "range", "column": "age", "min": 0, "max": 120},
        {"rule": "not_null", "column": "country"},
    ]
}
EXPLANATIONS = {
    "explanations": [
        {
            "rule_id": 1,
            "explanation": "An age cannot be negative.",
            "likely_cause": "A typing error.",
            "suggestion": "Correct the value at the source.",
        },
        {
            "rule_id": 2,
            "explanation": "The country is missing.",
            "likely_cause": "An optional field in the form.",
            "suggestion": "Make the field required.",
        },
    ]
}


class FakeOllama:
    """Answers with ``answer`` when a schema is sent; explores without tools.

    With ``error``, every call raises it instead, as the ``ollama`` client does.
    """

    def __init__(self, answer: dict, error: Exception | None = None) -> None:
        self.answer = answer
        self.error = error
        self.calls: list[dict] = []

    def list(self) -> ollama.ListResponse:
        return ollama.ListResponse(models=[])

    def chat(self, **kwargs: object) -> ollama.ChatResponse:
        self.calls.append(kwargs)
        if self.error is not None:
            raise self.error
        # The explore phase of the tools mode sends no schema: end it at once.
        content = json.dumps(self.answer) if kwargs["format"] else "Done exploring."
        return ollama.ChatResponse(
            model="fake",
            done=True,
            done_reason="stop",
            prompt_eval_count=100,
            eval_count=10,
            message=ollama.Message(role="assistant", content=content),
        )


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    return Settings(
        model="qwen4:35b-iq2s",
        prompts_dir=PROMPTS,
        llm_log_path=tmp_path / "calls.jsonl",
        _env_file=None,
    )


def client_for(settings: Settings, fake: FakeOllama) -> TestClient:
    app = create_app(settings, lambda s: OllamaClient(s, client=fake))
    return TestClient(app)


def dataset(name: str = "people.csv", content: bytes = CSV) -> dict:
    return {"file": (name, io.BytesIO(content), "text/csv")}


def rule_file(rules: dict = RULES) -> dict:
    return {"rules": ("rules.json", io.BytesIO(json.dumps(rules).encode()), "")}


def test_health(settings: Settings) -> None:
    response = client_for(settings, FakeOllama(RULES)).get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_profile_of_a_csv_with_null_markers(settings: Settings) -> None:
    client = client_for(settings, FakeOllama(RULES))

    response = client.post("/profile", files=dataset(), data={"null_values": "NA"})

    assert response.status_code == 200
    profile = response.json()
    assert profile["row_count"] == 3
    country = next(c for c in profile["columns"] if c["name"] == "country")
    assert country["null_count"] == 1


def test_profile_of_a_parquet_file(settings: Settings) -> None:
    buffer = io.BytesIO()
    pl.DataFrame({"id": [1, 2]}).write_parquet(buffer)
    client = client_for(settings, FakeOllama(RULES))

    response = client.post("/profile", files=dataset("ids.parquet", buffer.getvalue()))

    assert response.status_code == 200
    assert response.json()["row_count"] == 2


def test_suggest_rules_with_the_profile_only(settings: Settings) -> None:
    fake = FakeOllama(RULES)
    client = client_for(settings, fake)

    response = client.post(
        "/suggest-rules",
        files=dataset(),
        data={"null_values": "NA", "mode": "profile"},
    )

    assert response.status_code == 200
    body = response.json()
    assert body["dataset"] == "people.csv"
    assert (body["mode"], body["model"]) == ("profile", settings.model)
    assert body["prompt_id"] == f"propose_rules/{settings.rules_prompt_version}"
    assert [r["rule"] for r in body["rules"]["rules"]] == ["range", "not_null"]
    assert body["rejected"] == []
    # One call, without tools, and logged.
    assert len(fake.calls) == 1 and fake.calls[0]["tools"] is None
    (record,) = read_call_log(settings.llm_log_path)
    assert record.outcome == "valid"


def test_suggest_rules_with_tools_by_default(settings: Settings) -> None:
    fake = FakeOllama(RULES)
    client = client_for(settings, fake)

    response = client.post("/suggest-rules", files=dataset())

    assert response.status_code == 200
    body = response.json()
    assert body["mode"] == "tools"
    assert body["prompt_id"] == f"propose_rules_agent/{settings.agent_prompt_version}"
    # The explore call offers the tools, then the answer call.
    assert fake.calls[0]["tools"] and len(fake.calls) == 2


def test_suggest_rules_refuses_an_unknown_mode(settings: Settings) -> None:
    fake = FakeOllama(RULES)
    client = client_for(settings, fake)

    response = client.post("/suggest-rules", files=dataset(), data={"mode": "magic"})

    assert response.status_code == 422
    assert fake.calls == []


def test_check_runs_the_rules(settings: Settings) -> None:
    fake = FakeOllama(EXPLANATIONS)
    client = client_for(settings, fake)

    response = client.post(
        "/check", files={**dataset(), **rule_file()}, data={"null_values": "NA"}
    )

    assert response.status_code == 200
    report = response.json()
    assert report["dataset"] == "people.csv"
    assert report["summary"] == {"rules": 2, "passed": 0, "failed": 2, "errors": 0}
    assert report["explanations"] is None
    assert fake.calls == []


def test_check_with_explanations(settings: Settings) -> None:
    fake = FakeOllama(EXPLANATIONS)
    client = client_for(settings, fake)

    response = client.post(
        "/check",
        files={**dataset(), **rule_file()},
        data={"null_values": "NA", "explain": "true"},
    )

    assert response.status_code == 200
    explanations = response.json()["explanations"]
    assert [e["rule_id"] for e in explanations] == [1, 2]
    assert len(fake.calls) == 1


def test_without_a_model_only_the_llm_endpoints_fail(tmp_path: Path) -> None:
    settings = Settings(
        model="",  # not chosen yet (D69)
        prompts_dir=PROMPTS,
        llm_log_path=tmp_path / "calls.jsonl",
        _env_file=None,
    )
    client = client_for(settings, FakeOllama(RULES))

    assert client.post("/profile", files=dataset()).status_code == 200
    response = client.post("/suggest-rules", files=dataset())
    assert response.status_code == 502
    assert "no model chosen" in response.json()["detail"]


# Errors (step 5.2)


def test_a_body_over_the_limit_gets_413(tmp_path: Path) -> None:
    settings = Settings(
        prompts_dir=PROMPTS,
        llm_log_path=tmp_path / "calls.jsonl",
        max_upload_mb=0.001,  # 1,000 bytes
        _env_file=None,
    )
    client = client_for(settings, FakeOllama(RULES))
    big = b"age\n" + b"1\n" * 1000

    response = client.post("/profile", files=dataset(content=big))

    assert response.status_code == 413
    assert response.json() == {
        "detail": "request body too large: the limit is 0.001 MB"
    }
    # A small file still passes.
    assert client.post("/profile", files=dataset()).status_code == 200


@pytest.mark.parametrize("name", ["people.txt", "people", "people.xlsx"])
def test_an_unsupported_file_type_gets_415(settings: Settings, name: str) -> None:
    client = client_for(settings, FakeOllama(RULES))

    response = client.post("/profile", files=dataset(name))

    assert response.status_code == 415
    assert "expected .csv or .parquet" in response.json()["detail"]


@pytest.mark.parametrize(
    ("name", "content"),
    [
        ("broken.parquet", b"this is not parquet"),
        ("empty.csv", b""),
    ],
)
def test_a_file_that_cannot_be_read_gets_422(
    settings: Settings, name: str, content: bytes
) -> None:
    client = client_for(settings, FakeOllama(RULES))

    response = client.post("/profile", files=dataset(name, content))

    assert response.status_code == 422
    assert response.json()["detail"].startswith(f"{name}: ")


def test_an_invalid_rule_file_gets_422_with_the_location(settings: Settings) -> None:
    client = client_for(settings, FakeOllama(RULES))
    rules = {"rules": [{"rule": "range", "column": "age", "min": 10, "max": 1}]}

    response = client.post("/check", files={**dataset(), **rule_file(rules)})

    assert response.status_code == 422
    (error,) = response.json()["detail"]
    assert error["loc"][:4] == ["body", "rules", "rules", 0]
    assert error["ctx"] == {"error": "min must not be greater than max"}


def test_a_rule_file_that_is_not_json_gets_422(settings: Settings) -> None:
    client = client_for(settings, FakeOllama(RULES))
    files = {**dataset(), "rules": ("rules.json", io.BytesIO(b"{not json"), "")}

    response = client.post("/check", files=files)

    assert response.status_code == 422
    assert response.json()["detail"][0]["type"] == "json_invalid"


@pytest.mark.parametrize(
    ("error", "code"),
    [
        (ConnectionError("Failed to connect to Ollama"), 503),
        (httpx.ConnectError("connection refused"), 503),
        (httpx.ReadTimeout("timed out"), 504),
        (ollama.ResponseError("model not found", status_code=404), 502),
    ],
)
def test_an_llm_failure_in_suggest_rules_gets_5xx(
    settings: Settings, error: Exception, code: int
) -> None:
    client = client_for(settings, FakeOllama(RULES, error=error))

    response = client.post("/suggest-rules", files=dataset())

    assert response.status_code == code
    assert response.json()["detail"].startswith("LLM call failed: ")


def test_an_llm_failure_in_check_keeps_the_rule_results(settings: Settings) -> None:
    fake = FakeOllama(EXPLANATIONS, error=ConnectionError("Failed to connect"))
    client = client_for(settings, fake)

    response = client.post(
        "/check",
        files={**dataset(), **rule_file()},
        data={"null_values": "NA", "explain": "true"},
    )

    assert response.status_code == 200
    report = response.json()
    assert report["summary"]["failed"] == 2
    assert report["explanations"] == []
    assert "Failed to connect" in report["explanation_error"]


# Behaviours not covered by the tests above (step 5.4)


def test_the_openapi_schema_lists_the_four_endpoints(settings: Settings) -> None:
    client = client_for(settings, FakeOllama(RULES))

    paths = client.get("/openapi.json").json()["paths"]

    assert set(paths) == {"/health", "/profile", "/suggest-rules", "/check"}
    assert set(paths["/check"]) == {"post"}


@pytest.mark.parametrize(
    ("path", "files", "missing"),
    [
        ("/profile", {}, "file"),
        ("/suggest-rules", {}, "file"),
        ("/check", rule_file(), "file"),
        ("/check", dataset(), "rules"),
    ],
)
def test_a_missing_upload_gets_422(
    settings: Settings, path: str, files: dict, missing: str
) -> None:
    fake = FakeOllama(RULES)
    client = client_for(settings, fake)

    # A placeholder form field, so the request is still multipart.
    response = client.post(path, files=files or None, data={"null_values": "NA"})

    assert response.status_code == 422
    (error,) = response.json()["detail"]
    assert (error["type"], error["loc"]) == ("missing", ["body", missing])
    assert fake.calls == []


def test_an_upper_case_extension_is_accepted(settings: Settings) -> None:
    client = client_for(settings, FakeOllama(RULES))

    response = client.post("/profile", files=dataset("PEOPLE.CSV"))

    assert response.status_code == 200
    assert response.json()["row_count"] == 3


def test_a_csv_with_only_the_header_is_profiled(settings: Settings) -> None:
    client = client_for(settings, FakeOllama(RULES))

    response = client.post("/profile", files=dataset(content=b"age,country\n"))

    assert response.status_code == 200
    profile = response.json()
    assert profile["row_count"] == 0
    assert [c["name"] for c in profile["columns"]] == ["age", "country"]


def test_a_parquet_file_with_no_columns_gets_422(settings: Settings) -> None:
    buffer = io.BytesIO()
    pl.DataFrame().write_parquet(buffer)
    client = client_for(settings, FakeOllama(RULES))

    response = client.post("/profile", files=dataset("none.parquet", buffer.getvalue()))

    assert response.status_code == 422
    assert response.json() == {"detail": "none.parquet: the file has no columns"}


def test_null_values_can_be_repeated(settings: Settings) -> None:
    client = client_for(settings, FakeOllama(RULES))
    content = b"age,country\n30,Italy\n41,NA\n-5,n/a\n"

    response = client.post(
        "/profile",
        files=dataset(content=content),
        data={"null_values": ["NA", "n/a"]},
    )

    assert response.status_code == 200
    country = next(c for c in response.json()["columns"] if c["name"] == "country")
    assert country["null_count"] == 2


def test_suggest_rules_does_not_call_the_llm_for_an_unsupported_file(
    settings: Settings,
) -> None:
    fake = FakeOllama(RULES)
    client = client_for(settings, fake)

    response = client.post("/suggest-rules", files=dataset("people.txt"))

    assert response.status_code == 415
    assert fake.calls == []


def test_suggest_rules_reports_the_rules_it_rejected(settings: Settings) -> None:
    # The fake repeats the same answer, so the invalid rule survives every retry.
    answer = {
        "rules": [
            {"rule": "range", "column": "age", "min": 0, "max": 120},
            {"rule": "not_null", "column": "height"},
        ]
    }
    fake = FakeOllama(answer)
    client = client_for(settings, fake)

    response = client.post("/suggest-rules", files=dataset(), data={"mode": "profile"})

    assert response.status_code == 200
    body = response.json()
    assert [r["column"] for r in body["rules"]["rules"]] == ["age"]
    (rejected,) = body["rejected"]
    assert rejected.startswith("rules[1]") and "height" in rejected
    assert len(fake.calls) == settings.max_attempts


def test_check_with_explain_and_no_failed_rule_does_not_call_the_llm(
    settings: Settings,
) -> None:
    fake = FakeOllama(EXPLANATIONS)
    client = client_for(settings, fake)
    rules = {"rules": [{"rule": "not_null", "column": "age"}]}

    response = client.post(
        "/check", files={**dataset(), **rule_file(rules)}, data={"explain": "true"}
    )

    assert response.status_code == 200
    report = response.json()
    assert report["summary"] == {"rules": 1, "passed": 1, "failed": 0, "errors": 0}
    assert report["explanations"] == []
    assert fake.calls == []


def test_check_reports_a_rule_on_a_missing_column_as_an_error(
    settings: Settings,
) -> None:
    client = client_for(settings, FakeOllama(EXPLANATIONS))
    rules = {
        "rules": [
            {"rule": "not_null", "column": "height"},
            {"rule": "not_null", "column": "age"},
        ]
    }

    response = client.post("/check", files={**dataset(), **rule_file(rules)})

    assert response.status_code == 200
    report = response.json()
    assert report["summary"] == {"rules": 2, "passed": 1, "failed": 0, "errors": 1}
    assert [r["outcome"] for r in report["results"]] == ["error", "passed"]
    assert "height" in report["results"][0]["message"]


def test_a_rule_with_a_missing_field_gets_422_with_the_location(
    settings: Settings,
) -> None:
    client = client_for(settings, FakeOllama(RULES))
    rules = {"rules": [{"rule": "not_null"}]}

    response = client.post("/check", files={**dataset(), **rule_file(rules)})

    assert response.status_code == 422
    (error,) = response.json()["detail"]
    assert error["type"] == "missing"
    assert error["loc"][:4] == ["body", "rules", "rules", 0]
    assert error["loc"][-1] == "column"


def test_check_a_parquet_file_with_a_binary_column(settings: Settings) -> None:
    buffer = io.BytesIO()
    pl.DataFrame({"id": [1, 1], "blob": [b"\xff", b"\x00"]}).write_parquet(buffer)
    rules = {"rules": [{"rule": "unique", "column": "id"}]}
    client = client_for(settings, FakeOllama({}))

    response = client.post(
        "/check",
        files={**dataset("d.parquet", buffer.getvalue()), **rule_file(rules)},
    )

    assert response.status_code == 200
    example = response.json()["results"][0]["examples"][0]
    assert example["values"]["blob"] == "<binary, 1 bytes>"


@pytest.mark.parametrize("encoding", ["utf-8", "utf-8-sig"])
def test_a_utf_8_rule_file_is_read_with_or_without_a_mark(
    settings: Settings, encoding: str
) -> None:
    client = client_for(settings, FakeOllama({}))
    content = json.dumps(RULES).encode(encoding)

    response = client.post(
        "/check", files={**dataset(), "rules": ("rules.json", content, "")}
    )

    assert response.status_code == 200


def test_a_rule_file_in_another_encoding_gets_422(settings: Settings) -> None:
    client = client_for(settings, FakeOllama({}))
    content = json.dumps(RULES).encode("utf-16")

    response = client.post(
        "/check", files={**dataset(), "rules": ("rules.json", content, "")}
    )

    assert response.status_code == 422
    assert response.json()["detail"] == "rules.json: not UTF-8 text"


def test_a_nan_bound_gets_422(settings: Settings) -> None:
    client = client_for(settings, FakeOllama({}))
    rules = {"rules": [{"rule": "range", "column": "age", "min": float("nan")}]}

    response = client.post("/check", files={**dataset(), **rule_file(rules)})

    assert response.status_code == 422
    assert "NaN" in [error["input"] for error in response.json()["detail"]]


def test_a_parquet_file_that_makes_polars_panic_gets_422(
    settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    def panic(*args: object) -> pl.DataFrame:
        raise pl.exceptions.PanicException("assertion failed")

    monkeypatch.setattr("dq_copilot.api.app.read_dataset", panic)
    client = client_for(settings, FakeOllama({}))

    response = client.post("/profile", files=dataset("d.parquet", b"corrupted"))

    assert response.status_code == 422


def test_the_app_creates_the_call_log_at_start_up(settings: Settings) -> None:
    with client_for(settings, FakeOllama({})):
        assert settings.llm_log_path.exists()


def test_the_app_does_not_start_if_the_call_log_cannot_be_written(
    settings: Settings, tmp_path: Path
) -> None:
    # A folder where the file should be: not writable for any user, root included.
    (tmp_path / "calls.jsonl").mkdir()

    with (
        pytest.raises(RuntimeError, match="call log cannot be written"),
        client_for(settings, FakeOllama({})),
    ):
        pass


def test_a_parquet_file_with_too_many_cells_gets_413_without_reading_it(
    settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    def fail(*args: object) -> pl.DataFrame:
        raise AssertionError("the data was read")

    monkeypatch.setattr("dq_copilot.api.app.read_dataset", fail)
    buffer = io.BytesIO()
    pl.DataFrame({"a": range(6), "b": range(6)}).write_parquet(buffer)
    small = settings.model_copy(update={"max_cells": 11})
    client = client_for(small, FakeOllama({}))

    response = client.post("/profile", files=dataset("d.parquet", buffer.getvalue()))

    assert response.status_code == 413
    detail = "d.parquet: the table has 12 cells, the limit is 11"
    assert response.json()["detail"] == detail


def test_a_parquet_file_at_the_cell_limit_is_read(settings: Settings) -> None:
    buffer = io.BytesIO()
    pl.DataFrame({"a": range(6), "b": range(6)}).write_parquet(buffer)
    exact = settings.model_copy(update={"max_cells": 12})
    client = client_for(exact, FakeOllama({}))

    response = client.post("/profile", files=dataset("d.parquet", buffer.getvalue()))

    assert response.status_code == 200
