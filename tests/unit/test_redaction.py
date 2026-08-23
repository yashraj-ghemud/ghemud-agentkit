"""Redaction tests — telemetry must never carry secrets (req 5)."""

from __future__ import annotations

from ghemud_agentkit.schema.redaction import (
    is_secret_field_name,
    redact_mapping,
    redact_text,
    redact_value,
)


def test_secret_field_name_heuristics() -> None:
    for name in (
        "password",
        "api_key",
        "apiKey",
        "access_token",
        "refresh-token",
        "secret",
        "authorization",
        "credentials",
        "private_key",
        "client_secret",
        "cookie",
    ):
        assert is_secret_field_name(name), name


def test_benign_field_names_pass_through() -> None:
    for name in ("user", "path", "count", "token_type", "token_count", "key_id", "query"):
        assert not is_secret_field_name(name), name


def test_redact_mapping_masks_secret_keys() -> None:
    redacted = redact_mapping(
        {
            "username": "alice",
            "password": "hunter2",
            "nested": {"api_key": "sk-12345678901234567890", "note": "hi"},
        }
    )
    assert redacted["username"] == "alice"
    assert redacted["password"].startswith("[redacted:")
    assert "hunter2" not in str(redacted)
    assert redacted["nested"]["api_key"].startswith("[redacted:")
    assert redacted["nested"]["note"] == "hi"


def test_redact_mapping_respects_explicit_secret_fields() -> None:
    redacted = redact_mapping({"magic_word": "open-sesame"}, secret_fields={"magic_word"})
    assert redacted["magic_word"].startswith("[redacted:")


def test_stable_digests_enable_correlation() -> None:
    first = redact_mapping({"api_key": "sk-abc"})
    second = redact_mapping({"api_key": "sk-abc"})
    other = redact_mapping({"api_key": "sk-xyz"})
    assert first["api_key"] == second["api_key"]
    assert first["api_key"] != other["api_key"]


def test_redact_text_masks_bearer_tokens() -> None:
    text = "Authorization: Bearer abcdefghijklmnopqrstuvwxyz123456 then more"
    redacted = redact_text(text)
    assert "abcdefghijklmnopqrstuvwxyz123456" not in redacted
    assert "Bearer" in redacted  # non-secret prose survives


def test_redact_text_masks_private_keys() -> None:
    text = "-----BEGIN RSA PRIVATE KEY-----\nMIIE...\n-----END RSA PRIVATE KEY-----"
    redacted = redact_text(text)
    assert "MIIE" not in redacted
    assert redacted.startswith("[redacted") or "PRIVATE KEY" not in redacted


def test_redact_text_truncates_huge_strings() -> None:
    redacted = redact_text("x" * 10_000, max_length=100)
    assert len(redacted) <= 101  # 100 chars + ellipsis


def test_redact_value_handles_lists_and_scalars() -> None:
    assert redact_value(42) == 42
    assert redact_value(None) is None
    assert redact_value(["a", "b"]) == ["a", "b"]
    assert redact_value({"password": "x"})["password"].startswith("[redacted:")


def test_deeply_nested_redaction() -> None:
    value = {"a": {"b": {"c": {"password": "deep-secret"}}}}
    redacted = redact_value(value)
    assert "deep-secret" not in str(redacted)
