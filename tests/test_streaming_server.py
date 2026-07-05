"""Tests for the FastAPI streaming server (mock-based)."""
import json
import pytest
from unittest.mock import AsyncMock, patch, MagicMock


@pytest.fixture
def mock_model():
    model = MagicMock()
    model.parameters.return_value = [MagicMock()]
    model.parameters.return_value[0].device = "cpu"

    tok_ids = MagicMock()
    tok_ids.shape = [1, 5]

    logits = MagicMock()
    logits.shape = [1, 1, 100]
    logits.__getitem__ = MagicMock(return_value=MagicMock())

    model.return_value = MagicMock(logits=logits)
    return model


@pytest.mark.asyncio
async def test_health_endpoint():
    from cmelt.server_fastapi import app
    from fastapi.testclient import TestClient

    with patch("cmelt.server_fastapi._global_model", MagicMock()):
        with TestClient(app) as client:
            resp = client.get("/health")
            assert resp.status_code == 200
            data = resp.json()
            assert data["status"] == "ok"
            assert data["model_loaded"] is True


@pytest.mark.asyncio
async def test_health_endpoint_no_model():
    from cmelt.server_fastapi import app
    from fastapi.testclient import TestClient

    with patch("cmelt.server_fastapi._global_model", None):
        with TestClient(app) as client:
            resp = client.get("/health")
            assert resp.status_code == 200
            data = resp.json()
            assert data["model_loaded"] is False


def _mock_gen_result(text="Hello world", tokens=3, elapsed=0.5):
    return {
        "text": text,
        "tokens_generated": tokens,
        "elapsed_s": elapsed,
        "tokens_per_sec": round(tokens / elapsed, 2) if elapsed > 0 else 0.0,
    }


@pytest.mark.asyncio
async def test_generate_no_auth_configured():
    from cmelt.server_fastapi import app
    from fastapi.testclient import TestClient

    with (
        patch("cmelt.server_fastapi._global_model", MagicMock()),
        patch("cmelt.server_fastapi._global_tokenizer", MagicMock()),
        patch("cmelt.server_fastapi._global_api_key", None),
        patch("cmelt.server_fastapi.nonstream_generate", return_value=_mock_gen_result()),
        patch("cmelt.server_fastapi._global_stats", {
            "requests_served": 0,
            "total_generated_tokens": 0,
            "total_generation_time": 0.0,
        }),
    ):
        with TestClient(app) as client:
            resp = client.post("/generate", json={"prompt": "Hello"})
            assert resp.status_code == 200


@pytest.mark.asyncio
async def test_generate_with_valid_api_key():
    from cmelt.server_fastapi import app
    from fastapi.testclient import TestClient

    with (
        patch("cmelt.server_fastapi._global_model", MagicMock()),
        patch("cmelt.server_fastapi._global_tokenizer", MagicMock()),
        patch("cmelt.server_fastapi._global_api_key", "test-key"),
        patch("cmelt.server_fastapi.nonstream_generate", return_value=_mock_gen_result()),
        patch("cmelt.server_fastapi._global_stats", {
            "requests_served": 0,
            "total_generated_tokens": 0,
            "total_generation_time": 0.0,
        }),
    ):
        with TestClient(app) as client:
            resp = client.post(
                "/generate",
                json={"prompt": "Hello"},
                headers={"Authorization": "Bearer test-key"},
            )
            assert resp.status_code == 200

            resp_no_auth = client.post("/generate", json={"prompt": "Hello"})
            assert resp_no_auth.status_code == 401


@pytest.mark.asyncio
async def test_generate_invalid_prompt():
    from cmelt.server_fastapi import app
    from fastapi.testclient import TestClient

    with (
        patch("cmelt.server_fastapi._global_model", MagicMock()),
        patch("cmelt.server_fastapi._global_tokenizer", MagicMock()),
        patch("cmelt.server_fastapi._global_api_key", None),
    ):
        with TestClient(app) as client:
            resp = client.post("/generate", json={"prompt": ""})
            assert resp.status_code == 422

            resp = client.post("/generate", json={})
            assert resp.status_code == 422


@pytest.mark.asyncio
async def test_batch_generate():
    from cmelt.server_fastapi import app
    from fastapi.testclient import TestClient

    mock_results = [
        {"text": "A", "tokens_generated": 1, "elapsed_s": 0.3},
        {"text": "B", "tokens_generated": 2, "elapsed_s": 0.3},
    ]

    with (
        patch("cmelt.server_fastapi._global_model", MagicMock()),
        patch("cmelt.server_fastapi._global_tokenizer", MagicMock()),
        patch("cmelt.server_fastapi._global_api_key", None),
        patch(
            "cmelt.server_fastapi.static_batch_generate",
            return_value=mock_results,
        ),
        patch("cmelt.server_fastapi._global_stats", {
            "requests_served": 0,
            "total_generated_tokens": 0,
            "total_generation_time": 0.0,
        }),
    ):
        with TestClient(app) as client:
            resp = client.post(
                "/batch_generate",
                json={"prompts": ["Hello", "World"]},
            )
            assert resp.status_code == 200
            data = resp.json()
            assert len(data["results"]) == 2
            assert data["batch_size"] == 2


@pytest.mark.asyncio
async def test_streaming_sse_format():
    from cmelt.server_fastapi import app
    from fastapi.testclient import TestClient

    async def mock_sse(request, params):
        yield f"data: {json.dumps({'type': 'token', 'text': 'Hello', 'index': 1})}\n\n"
        yield f"data: {json.dumps({'type': 'token', 'text': ' world', 'index': 2})}\n\n"
        yield f"data: {json.dumps({'type': 'done', 'tokens_generated': 2})}\n\n"

    with (
        patch("cmelt.server_fastapi._global_model", MagicMock()),
        patch("cmelt.server_fastapi._global_tokenizer", MagicMock()),
        patch("cmelt.server_fastapi._global_api_key", None),
        patch("cmelt.server_fastapi.sse_generator", mock_sse),
    ):
        with TestClient(app) as client:
            resp = client.post(
                "/generate_stream",
                json={"prompt": "Hello"},
            )
            assert resp.status_code == 200
            assert resp.headers["content-type"].startswith("text/event-stream")

            lines = resp.text.strip().split("\n\n")
            events = []
            for line in lines:
                if line.startswith("data: "):
                    events.append(json.loads(line[6:]))

            assert len(events) == 3
            assert events[0]["type"] == "token"
            assert events[1]["type"] == "token"
            assert events[2]["type"] == "done"
            assert events[2]["tokens_generated"] == 2


@pytest.mark.asyncio
async def test_stats_endpoint():
    from cmelt.server_fastapi import app
    from fastapi.testclient import TestClient

    with (
        patch("cmelt.server_fastapi._global_model", MagicMock()),
        patch("cmelt.server_fastapi._global_tokenizer", MagicMock()),
        patch("cmelt.server_fastapi._global_api_key", None),
        patch("cmelt.server_fastapi._global_server_start", 1000.0),
        patch("cmelt.server_fastapi._global_queue", MagicMock()),
        patch("cmelt.server_fastapi._global_stats", {
            "requests_served": 5,
            "total_generated_tokens": 100,
            "total_generation_time": 10.0,
        }),
    ):
        with TestClient(app) as client:
            resp = client.get("/stats")
            assert resp.status_code == 200
            data = resp.json()
            assert data["requests_served"] == 5
            assert data["total_generated_tokens"] == 100
            assert data["avg_tokens_per_sec"] == 10.0


@pytest.mark.asyncio
async def test_generate_missing_prompt():
    from cmelt.server_fastapi import app
    from fastapi.testclient import TestClient

    with (
        patch("cmelt.server_fastapi._global_model", MagicMock()),
        patch("cmelt.server_fastapi._global_tokenizer", MagicMock()),
        patch("cmelt.server_fastapi._global_api_key", None),
    ):
        with TestClient(app) as client:
            resp = client.post("/generate", json={"max_new_tokens": 50})
            assert resp.status_code == 422


@pytest.mark.asyncio
async def test_health_returns_model_loaded():
    from cmelt.server_fastapi import app
    from fastapi.testclient import TestClient

    with patch("cmelt.server_fastapi._global_model", None):
        with TestClient(app) as client:
            resp = client.get("/health")
            assert resp.json()["model_loaded"] is False

    with patch("cmelt.server_fastapi._global_model", MagicMock()):
        with TestClient(app) as client:
            resp = client.get("/health")
            assert resp.json()["model_loaded"] is True
