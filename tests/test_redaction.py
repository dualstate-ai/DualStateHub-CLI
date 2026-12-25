"""Tests for credential redaction in configs, metrics archives, and logs."""

from __future__ import annotations

import csv
import io
import json
from typing import Any

import pytest

from dualstate_hub._redaction import REDACTED, _is_secret_key, redact_secrets, redact_text
from dualstate_hub.checkpoint import build_upload_manifest
from dualstate_hub.training._archive import build_metrics_files


def test_redaction_preserves_official_token_parameters() -> None:
    payload = {
        # TrainingArguments and model config parameters that mention tokens.
        "max_new_tokens": 128,
        "eos_token": "</s>",
        "bos_token": "<s>",
        "pad_token": "<pad>",
        "image_token_id": 32000,
        "image_token_index": 32000,
        "audio_token_index": 7,
        "video_token_index": 8,
        "boi_token_index": 1,
        "eoi_token_index": 2,
        "eoa_token_index": 3,
        "image_token_offset": 0,
        "audio_token_offset": 0,
        "image_token_embed_dim": 128,
        "max_token_length": 512,
        "max_atoms_per_token": 4,
        "token_dropout": False,
        "use_mask_token": True,
        "use_cls_token": False,
        "vision_use_cls_token": True,
        "token_classification_bias": 0.1,
        "disable_per_token_loss": False,
        "moe_eval_capacity_token_fraction": 0.25,
        "moe_token_dropout": 0.1,
        "img_max_token_num": 1024,
        "tokens_per_second": 125.5,
        "additional_special_tokens": ["<x>"],
        "suppress_tokens": [1, 2],
        "decoder_start_token_id": 0,
        "forced_eos_token_id": 2,
        "visual_indicator_token_ids": [1, 2],
        "tokenizer_class": "LlamaTokenizer",
        "tokenizer_name": "meta-llama/Llama-3.1-8B",
        "tokenize_function": "default",
        "include_num_input_tokens_seen": True,
        "average_tokens_across_devices": False,
        "input_tokens": 12,
        "output_tokens": 8,
        "prompt_tokens": 10,
        "completion_tokens": 4,
        # Non-secret key parameters.
        "key_bias": 0.0,
        "key_dim": 64,
        "share_att_key": True,
        "num_key_value_heads": 8,
        "keypoint_threshold": 0.5,
        "passages_path": "/data/passages",
        "hub_model_id": "alice/model",
        "hub_private_repo": True,
    }
    redacted = redact_secrets(payload)
    assert redacted == payload


@pytest.mark.parametrize(
    "key",
    [
        "hub_token",
        "hubToken",
        "HF_TOKEN",
        "hf_token",
        "huggingface_hub_token",
        "access_token",
        "access_tokens",
        "auth_token",
        "auth_tokens",
        "use_auth_token",
        "api_tokens",
        "refresh_token",
        "session_token",
        "bearer_token",
        "oauth_token",
        "wandb_api_key",
        "openai_api_key",
        "aws_secret_access_key",
        "secretAccessKey",
        "accessKeyId",
        "apiKey",
        "x-api-key",
        "push_to_hub_token",
        "github_token",
        "token",
        "tokens",
        "my_token",
        "token_value",
        "tokenSecret",
        "authorization",
        "password",
        "passwd",
        "passphrase",
        "credential",
        "credentials",
        "creds",
        "private_key",
        "client_secret",
        "signing_key",
        "encryption_key",
        "master_key",
        "ssh_key",
        "webhook_secret",
        "database_url",
        "postgres_dsn",
        "connection_string",
    ],
)
def test_redaction_masks_credential_key_names(key: str) -> None:
    assert redact_secrets({key: "not-a-real-secret"})[key] == REDACTED


def test_redaction_masks_credential_values_under_arbitrary_keys() -> None:
    secrets = {
        "hf": "hf_" + "abcdefghijklmnopqrstuvwxyzabcdefgh",
        "hf_org": "api_org_" + "abcdefghijklmnopqrstuvwxyzabcdefgh",
        "dshub": "dshub_abcdefghijklmnop",
        "openai": "sk-proj-" + "abcdefghijklmnopqrstuvwxyz1234567890",
        "github": "ghp" + "_abcdefghijklmnopqrstuvwxyz1234567890",
        "github_pat": "github_pat_" + "abcdefghijklmnopqrstuvwxyz0123456789",
        "gitlab": "glpat-" + "abcdefghijklmnopqrstuvwxyz",
        "aws": "AKIA" + "IOSFODNN7EXAMPLE",
        "gcp": "AIza" + "SyA1234567890abcdefghijklmnopqrstuv",
        "slack": "xoxb-" + "123456789012-123456789012-abcdefghijklmnop",
        "jwt": "eyJ" + "hbGciOiJIUzI1NiJ9.eyJzdWIiOiIxMjM0NTY3ODkwIn0.abcdefghijklmnop",
        "bearer": "Bearer abc123.def456-ghi789",
        "url_query": "https://example.com/path?api_key=abc123456&x=1",
        "url_userinfo": "https://user:password@example.com/path",
        "pem": "-----BEGIN RSA PRIVATE KEY-----\nMIIEowIBAAKCAQEA\n-----END RSA PRIVATE KEY-----",
        "entropy": "aB3dE5fG7hI9jK1lM3nO5pQ7rS9tU1vW3xY5zA7bC9dE",
    }
    payload = {f"note_{name}": value for name, value in secrets.items()}
    redacted = redact_secrets(payload)
    assert all(value == REDACTED for value in redacted.values())


def test_redaction_keeps_non_secret_values() -> None:
    payload: dict[str, Any] = {
        "model_type": "llama",
        "tokenizer_class": "LlamaTokenizer",
        "bos_token": "<s>",
        "eos_token": "</s>",
        "revision": "a1b2c3d4e5f6a7b8c9d0e1f2a3b4c5d6e7f8a9b0",
        "sha256": "a" * 64,
        "uuid": "123e4567-e89b-12d3-a456-426614174000",
        "path": "/models/meta-llama/Llama-3.1-8B-Instruct",
        "version": "4.44.2",
        "url": "https://huggingface.co/docs/transformers/index",
        "note": "this is a normal sentence mentioning tokens and keys",
    }
    assert redact_secrets(payload) == payload


def test_redact_text_scrubs_secret_shapes_and_keeps_context() -> None:
    text = (
        "step=10 loss=0.5 token hf_" + "abcdefghijklmnopqrstuvwxyzabcdefgh "
        "url=https://x.test/?access_token=abcdef123456 done\n"
        "Authorization: Bearer abc123.def456-ghi789\n"
        "-----BEGIN RSA PRIVATE KEY-----\nMIIEowIBAAKCAQEA\n-----END RSA PRIVATE KEY-----\n"
    )
    redacted = redact_text(text)
    assert "hf_" + "abcdefghijklmnopqrstuvwxyzabcdefgh" not in redacted
    assert "abcdef123456" not in redacted
    assert "abc123.def456-ghi789" not in redacted
    assert "MIIEowIBAAKCAQEA" not in redacted
    assert "step=10 loss=0.5 token " in redacted
    assert redacted.count(REDACTED) >= 4


def test_build_metrics_files_redacts_archive_contents() -> None:
    rows = [
        {
            "step": 1,
            "loss": 1.0,
            "tokens_per_second": 125.5,
            "hub_token": "not-a-real-token",
            "note": "hf_" + "abcdefghijklmnopqrstuvwxyzabcdefgh",
        }
    ]
    files = build_metrics_files(
        rows,
        config={
            "training_args": {
                "hub_token": "not-a-real-token",
                "api_key": "not-a-real-key",
                "max_new_tokens": 128,
                "image_token_index": 32000,
            }
        },
        final={"loss": 1.0, "hub_token": "not-a-real-token"},
        log_text="loaded hf_" + "abcdefghijklmnopqrstuvwxyzabcdefgh\nloss=1.0\n",
    )
    history = files["history.csv"][1].decode()
    rows_read = list(csv.DictReader(io.StringIO(history)))
    assert rows_read[0]["tokens_per_second"] == "125.5"
    assert rows_read[0]["hub_token"] == REDACTED
    assert rows_read[0]["note"] == REDACTED
    assert "not-a-real" not in history
    assert "hf_" + "abcdefghijklmnopqrstuvwxyzabcdefgh" not in history

    summary = json.loads(files["summary.json"][1])
    assert summary["last"]["loss"] == 1.0
    assert summary["last"]["hub_token"] == REDACTED
    assert summary["final"]["hub_token"] == REDACTED

    config = json.loads(files["config.json"][1])
    args = config["training_args"]
    assert args["hub_token"] == REDACTED
    assert args["api_key"] == REDACTED
    assert args["max_new_tokens"] == 128
    assert args["image_token_index"] == 32000

    log = files["train.log"][1].decode()
    assert "hf_" + "abcdefghijklmnopqrstuvwxyzabcdefgh" not in log
    assert "loss=1.0" in log


def test_redaction_preserves_ml_token_metrics() -> None:
    metrics: dict[str, Any] = {
        "loss": 1.23,
        "mean_token_accuracy": 0.69,
        "eval_mean_token_accuracy": 0.71,
        "train/mean_token_accuracy": 0.65,
        "token_accuracy": 0.7,
        "token_entropy": 0.4,
        "token_healing": True,
        "kl_token_penalty": 0.01,
        "token_level_rewards": 0.5,
        "token_level_scores": 0.5,
        "generated_tokens": 128,
        "cached_tokens": 32,
        "reasoning_tokens": 64,
        "thinking_tokens": 16,
        "masked_tokens": 8,
        "effective_tokens": 120,
        "valid_tokens": 100,
        "context_tokens": 40,
        "target_tokens": 6,
        "source_tokens": 6,
        "system_tokens": 5,
        "user_tokens": 10,
        "assistant_tokens": 12,
    }
    assert redact_secrets(metrics) == metrics
    files = build_metrics_files(
        [{"step": 1, **metrics}],
        config={"token_healing": True},
        final=metrics,
    )
    rows = list(csv.DictReader(io.StringIO(files["history.csv"][1].decode())))
    assert float(rows[0]["mean_token_accuracy"]) == 0.69
    assert float(rows[0]["user_tokens"]) == 10
    summary = json.loads(files["summary.json"][1])
    assert summary["last"]["mean_token_accuracy"] == 0.69
    assert summary["min"]["mean_token_accuracy"] == 0.69
    assert summary["max"]["mean_token_accuracy"] == 0.69
    assert summary["final"]["mean_token_accuracy"] == 0.69
    config = json.loads(files["config.json"][1])
    assert config["token_healing"] is True
    manifest = build_upload_manifest("upload-000001", [], metrics=metrics)
    assert manifest.metrics["mean_token_accuracy"] == 0.69
    assert manifest.metrics["generated_tokens"] == 128


def test_redaction_scrubs_containers_bytes_objects_and_keys() -> None:
    from pathlib import Path
    from types import SimpleNamespace

    files = build_metrics_files(
        [],
        config={
            "tags": frozenset({"hf_" + "abcdefghijklmnopqrstuvwxyzabcdefgh"}),
            "raw_bytes": b"hf_" + b"abcdefghijklmnopqrstuvwxyzabcdefgh",
            "path_obj": Path("/tmp/hf_" + "abcdefghijklmnopqrstuvwxyzabcdefgh"),
            "ns_obj": SimpleNamespace(hub_token="hf_" + "abcdefghijklmnopqrstuvwxyzabcdefgh"),
            "url_key": {"https://admin:hunter2@db.example.com/prod": 1},
        },
    )
    config_text = files["config.json"][1].decode()
    assert "hf_" + "abcdefghijklmnopqrstuvwxyzabcdefgh" not in config_text
    assert "hunter2" not in config_text
    assert "<REDACTED>" in config_text
    # A non-secret object still serializes without a stringifiable leak.
    assert redact_secrets(Path("/models/Llama-3-8B")) == Path("/models/Llama-3-8B")


def test_redaction_keeps_realistic_model_ids_and_paths() -> None:
    payload = {
        "model_id": "HuggingFaceTB/SmolLM2-135M-Instruct",
        "output_dir": "/home/ubuntu/experiments/Llama-3-8B-SFT-2026-12-25/checkpoint-1000",
        "gcp_resource": "projects/my-gcp-project-123/locations/us-central1/models/987654321",
        "b64_config": (
            "eyJsZWFybmluZ19yYXRlIjogMC4wMDAxLCAiYmF0Y2hfc2l6ZSI6IDMyLCAiZXBvY2hzIjogM30="
        ),
        "staging_dir": "/tmp/dshub_train_upload_abc12345",
        "repo_id": "alice/dshub_experiment_1",
        "sklearn_name": "sk-learn-random-forest-classifier-v2",
        "hf_flag": "hf_transfer_enabled_for_fast_download",
    }
    assert redact_secrets(payload) == payload


def test_redaction_scrubs_provider_tokens_and_headers() -> None:
    samples = {
        "discord": (
            "https://discord.com/api/webhooks/"
            + "123456789012345678/"
            + "abcdefghijklmnopqrstuvwxyz1234567890"
        ),
        "gcp_oauth": "ya29." + "a0AfH6SMBx1234567890abcdefghijklmnopqrstuvwxyz",
        "stripe": "sk_live_" + "51H1234567890abcdefghij",
        "slack_app": "xapp-" + "1-A0123456789-abcdefghijklmnop",
        "slack_rotated": "xoxe.xoxp-" + "1-abcdefghijklmnop",
        "gitlab_runner": "glrt-" + "abcdefghijklmnopqrstuvwx",
        "pgp": "-----BEGIN PGP PRIVATE KEY BLOCK-----\nMIIEowIBAAKCAQEA\n"
        "-----END PGP PRIVATE KEY BLOCK-----",
        "jwe": "eyJ"
        + "hbGciOiJSU0EtT0FFUCJ9.eyJrZXkiOiJ2YWx1ZSJ9.iv1234567890abcd."
        + "ciphertext1234567890.tag1234567890abcd",
        "aws": "AKIA" + "1234567890123456",
        "bearer_alpha": "Bearer abcdefghijklmnopqrstuvwxyzABCDEF",
        "wandb_v1": "wandb_v1_" + "AbCdEfGhIjKlMnOpQrStUvWxYz0123456789",
        "quoted_entropy": '"aB3dE5fG7hI9jK1lM3nO5pQ7rS9tU1vW3xY5zA7bC9dE"',
    }
    redacted = redact_secrets({f"note_{name}": value for name, value in samples.items()})
    assert all(value == REDACTED for value in redacted.values())
    for value in samples.values():
        if value == samples["quoted_entropy"]:
            continue
        if value.startswith("xoxe."):
            assert "xoxp-" + "1-abcdefghijklmnop" not in redact_text(value)
            continue
        assert value not in redact_text(value)


@pytest.mark.parametrize(
    "key",
    [
        "id_token",
        "oidc_id_token",
        "google_id_token",
        "firebase_id_token",
        "OAuth2IdToken",
        "end_user_token",
        "accesstoken",
        "authtoken",
        "hubtoken",
        "hftoken",
        "apitoken",
        "refreshtoken",
        "accesskey",
        "privatekey",
        "sshkey",
        "tlskey",
        "signingkey",
        "Cookie",
        "Set-Cookie",
        "auth_header",
        "basic_auth",
        "redis_url",
        "postgres_url",
        "mongodb_uri",
        "mysql_url",
        "broker_url",
        "wandb_key",
        "kaggle_key",
        "azure_storage_key",
        "service_account_key",
        "deploy_key",
        "db_pwd",
        "db_pass",
    ],
)
def test_redaction_masks_additional_credential_key_names(key: str) -> None:
    assert _is_secret_key(key) is True


def test_redaction_key_normalization_and_dsn_boundary() -> None:
    assert _is_secret_key("dsname") is False
    assert _is_secret_key("postgres_dsn") is True
    assert _is_secret_key("pässword") is True
    assert _is_secret_key("ａｐｉ_ｋｅｙ") is True


def test_redact_text_scrubs_log_credentials_and_preserves_context() -> None:
    text = "\n".join(
        [
            "step=10 loss=0.5",
            "WANDB_API_KEY=0123456789abcdef0123456789abcdef01234567",
            "AWS_SECRET_ACCESS_KEY=wJalr" + "XUtnFEMI/K7MDENG/bPxRfiCYEXAMPLEKEY",
            "Authorization: Basic dXNlcjpwYXNzd29yZA==",
            "X-API-Key: my-super-secret-api-key-12345",
            "hub_token='my-secret-token-value'",
            "redis://:s3cr3tpass@redis.internal:6379/0",
            "postgres://admin:p@ssword@db.internal:5432/app",
            "https://bucket.s3.amazonaws.com/k?X-Amz-Security-Token=IQoJb3JpZ2luX2VjEC4"
            "&X-Amz-Signature=deadbeef12345678",
            "https://storage.googleapis.com/b/o?X-Goog-Signature=deadbeef0123456789abcdef",
            "https://gitlab.example.com/api?private_token=mysecret123",
            "https://auth.example.com/token?client_secret=mysecret123",
            "mean_token_accuracy=0.69 tokens_per_second=125.5",
        ]
    )
    redacted = redact_text(text)
    for leaked in (
        "0123456789abcdef0123456789abcdef01234567",
        "wJalrXUtnFEMI",
        "dXNlcjpwYXNzd29yZA==",
        "my-super-secret-api-key-12345",
        "my-secret-token-value",
        "s3cr3tpass",
        "p@ssword",
        "IQoJb3JpZ2luX2VjEC4",
        "deadbeef12345678",
        "deadbeef0123456789abcdef",
        "mysecret123",
    ):
        assert leaked not in redacted
    assert "step=10 loss=0.5" in redacted
    assert "mean_token_accuracy=0.69 tokens_per_second=125.5" in redacted
    assert "redis.internal:6379/0" in redacted
    assert "db.internal:5432/app" in redacted


def test_redact_text_handles_unclosed_pem_and_json_query_punctuation() -> None:
    log = "-----BEGIN RSA PRIVATE KEY-----\nMIIEowIBAAKCAQEA\nstep=10 loss=0.5\n"
    redacted = redact_text(log)
    assert "MIIEowIBAAKCAQEA" not in redacted
    assert "step=10 loss=0.5" in redacted

    line = 'request={"url": "https://api.example.com?api_key=secret123456", "ok": true}'
    scrubbed = redact_text(line)
    assert "secret123456" not in scrubbed
    assert '"ok": true}' in scrubbed


def test_redaction_preserves_omni_role_token_ids() -> None:
    payload = {
        "assistant_token_id": 77091,
        "system_token_id": 8948,
        "user_token_id": 872,
        "target_token_id": 32000,
        "source_token_id": 32001,
        "context_token_length": 4096,
        "user_tokens": 10,
        "assistant_tokens": 12,
    }
    assert redact_secrets(payload) == payload
    assert redact_secrets({"user_token": "not-a-real-token"}) == {"user_token": REDACTED}
    assert redact_secrets({"end_user_token": "not-a-real-token"}) == {"end_user_token": REDACTED}


def test_redaction_catches_slash_base64_secrets_and_secret_json() -> None:
    secrets = {
        "aws_secret": "wJalr" + "XUtnFEMI/K7MDENG/bPxRfiCYEXAMPLEKEY",
        "azure_key": (
            "aB3/dE5+fG7/hI9jK1lM3nO5pQ7rS9tU1vW3xY5zA7bC9dE1fG3hI5jK7lM9nO1pQ3rS5tU7vW9x"
            "Y1zA3bC5dE=="
        ),
        "openssl_b64": "K7gNU3sdo+OL0wNhqoVWhr3g6s1xYv72ol/pe/Unols=",
        "b64_secret_json": (
            "eyJodWJfdG9rZW4iOiAiaGZfYWJjZGVmZ2hpamtsbW5vcHFyc3R1dnd4eXphYmNkZWZnaCJ9"
        ),
    }
    redacted = redact_secrets(secrets)
    assert all(value == REDACTED for value in redacted.values())


def test_redact_text_quoted_passphrases_and_bearer_prose() -> None:
    assert redact_text('hub_token="my super secret token"') == 'hub_token="<REDACTED>"'
    assert redact_text("password='my super secret'") == "password='<REDACTED>'"
    assert (
        redact_text("Bearer authentication is enabled for registry requests")
        == "Bearer authentication is enabled for registry requests"
    )
    assert redact_text("This endpoint uses bearer credentials") == (
        "This endpoint uses bearer credentials"
    )
    assert "abc123.def456-ghi789" not in redact_text("Authorization: Bearer abc123.def456-ghi789")
    assert "abcdefghijklmnopqrstuvwxyzABCDEF" not in redact_text(
        "Bearer abcdefghijklmnopqrstuvwxyzABCDEF"
    )


def test_redact_secrets_keeps_prose_with_colons_but_masks_log_assignments() -> None:
    assert redact_secrets({"error": "Invalid credentials: check your login"}) == {
        "error": "Invalid credentials: check your login"
    }
    assert redact_secrets({"note": "Prompt: hello. Token: world"}) == {
        "note": "Prompt: hello. Token: world"
    }
    assert redact_secrets({"note": "failed hub_token=abc123def456"}) == {"note": REDACTED}
    assert redact_secrets({"note": "hub_token: abc123def456"}) == {"note": REDACTED}
    assert redact_secrets({"note": '{"hub_token": "abc123def456"}'}) == {"note": REDACTED}


def test_redact_text_scrubs_unclosed_encrypted_pem_headers() -> None:
    log = (
        "-----BEGIN RSA PRIVATE KEY-----\n"
        "Proc-Type: 4,ENCRYPTED\n"
        "DEK-Info: AES-128-CBC,1234\n\n"
        "MIIEowIBAAKCAQEA\n"
        "step=10 loss=0.5\n"
    )
    redacted = redact_text(log)
    assert "Proc-Type" not in redacted
    assert "DEK-Info" not in redacted
    assert "MIIEowIBAAKCAQEA" not in redacted
    assert "step=10 loss=0.5" in redacted


def test_redact_text_dshub_and_sk_token_charsets() -> None:
    redacted_underscore = redact_text("using dshub_abc12345_def67890 here")
    assert "abc12345" not in redacted_underscore
    assert "def67890" not in redacted_underscore
    redacted_hyphen = redact_text("using dshub_abc12345-def67890 here")
    assert "abc12345" not in redacted_hyphen
    assert "def67890" not in redacted_hyphen
    redacted_sk = redact_text("key sk-proj-" + "abcdefghijklmnopqrst-" + " end")
    assert "abcdefghijklmnopqrst" not in redacted_sk
    assert "key <REDACTED> end" == redacted_sk
    assert redact_text("dir /tmp/dshub_train_upload_abc12345") == (
        "dir /tmp/dshub_train_upload_abc12345"
    )
    assert redact_text("repo alice/dshub_experiment_1") == "repo alice/dshub_experiment_1"
