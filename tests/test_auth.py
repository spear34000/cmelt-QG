"""Tests for the FastAPI server authentication."""
import os
import pytest
from unittest.mock import patch

from cmelt.server_fastapi import verify_api_key


def test_no_auth_when_key_none():
    with patch("cmelt.server_fastapi._global_api_key", None):
        assert verify_api_key() is True
        assert verify_api_key("Bearer some_key") is True


def test_auth_with_valid_key():
    with patch("cmelt.server_fastapi._global_api_key", "my-secret-key"):
        assert verify_api_key("my-secret-key") is True
        assert verify_api_key("Bearer my-secret-key") is True


def test_auth_with_invalid_key():
    with patch("cmelt.server_fastapi._global_api_key", "my-secret-key"):
        assert verify_api_key("wrong-key") is False
        assert verify_api_key("Bearer wrong-key") is False
        assert verify_api_key(None) is False
        assert verify_api_key("") is False


def test_auth_env_var(monkeypatch):
    monkeypatch.setenv("CMELT_API_KEY", "env-secret")
    with patch("cmelt.server_fastapi._global_api_key", "env-secret"):
        assert verify_api_key("Bearer env-secret") is True


def test_streaming_endpoint_requires_auth():
    from cmelt.server_fastapi import app
    for route in app.routes:
        if hasattr(route, "dependencies") and route.path in ("/stats", "/generate", "/generate_stream", "/batch_generate"):
            assert len(route.dependencies) > 0, f"{route.path} should require auth"
