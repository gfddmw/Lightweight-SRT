# -*- coding: utf-8 -*-
import importlib
import json
import sys
import types
from pathlib import Path

import pytest


BACKEND_DIR = Path(__file__).resolve().parents[1] / "android" / "aliyun_backend"


class _FakeOTSClientError(Exception):
    pass


class _FakeRow:
    def __init__(self, primary_key, attribute_columns):
        self.primary_key = primary_key
        self.attribute_columns = attribute_columns


class _FakeCondition:
    def __init__(self, expectation):
        self.expectation = expectation


class _FakeStore:
    def __init__(self):
        self.rows = {}


class _FakeOTSClient:
    store = _FakeStore()

    def __init__(self, *args, **kwargs):
        pass

    def put_row(self, table, row, condition):
        pk = dict(row.primary_key)["username"]
        if condition and condition.expectation == "EXPECT_NOT_EXIST" and pk in self.store.rows:
            raise _FakeOTSClientError("Condition check failed")
        self.store.rows[pk] = {k: v for k, v in row.attribute_columns}

    def get_row(self, table, primary_key, columns_to_get=None):
        pk = dict(primary_key)["username"]
        attrs = self.store.rows.get(pk)
        if attrs is None:
            return None, None, None
        cols = [(k, v) for k, v in attrs.items() if columns_to_get is None or k in columns_to_get]
        return None, _FakeRow(primary_key, cols), None

    def get_range(self, index_name, direction, start_pk, end_pk, columns_to_get=None, limit=1):
        target_email = dict(start_pk)["email"]
        matched = []
        for username, attrs in self.store.rows.items():
            if attrs.get("email") == target_email:
                cols = [(k, v) for k, v in attrs.items() if columns_to_get is None or k in columns_to_get]
                matched.append(_FakeRow([("email", target_email), ("username", username)], cols))
                if len(matched) >= limit:
                    break
        return None, None, matched, None

    def update_row(self, table, row, condition):
        pk = dict(row.primary_key)["username"]
        if condition and condition.expectation == "EXPECT_EXIST" and pk not in self.store.rows:
            raise _FakeOTSClientError("Condition check failed")
        updates = row.attribute_columns.get("PUT", [])
        self.store.rows.setdefault(pk, {})
        for k, v in updates:
            self.store.rows[pk][k] = v


class _FakeContext:
    class credentials:
        access_key_id = "ak"
        access_key_secret = "sk"
        security_token = "sts"


@pytest.fixture
def backend_modules(monkeypatch):
    monkeypatch.setenv("JWT_SECRET", "unit-test-secret-key-at-least-32-chars-long")
    monkeypatch.delenv("ALLOW_LEGACY_PLAINTEXT_MIGRATION", raising=False)
    _FakeOTSClient.store = _FakeStore()

    fake_tablestore = types.ModuleType("tablestore")
    fake_tablestore.OTSClient = _FakeOTSClient
    fake_tablestore.OTSClientError = _FakeOTSClientError
    fake_tablestore.Row = _FakeRow
    fake_tablestore.Condition = _FakeCondition
    fake_tablestore.Direction = types.SimpleNamespace(FORWARD="FORWARD")
    fake_tablestore.INF_MIN = "INF_MIN"
    fake_tablestore.INF_MAX = "INF_MAX"
    fake_tablestore.RowExistenceExpectation = types.SimpleNamespace(
        EXPECT_NOT_EXIST="EXPECT_NOT_EXIST",
        EXPECT_EXIST="EXPECT_EXIST",
    )
    monkeypatch.setitem(sys.modules, "tablestore", fake_tablestore)
    monkeypatch.syspath_prepend(str(BACKEND_DIR))

    mods = {}
    for name in ("auth_security", "register", "login", "get_profile", "update_profile"):
        if name in sys.modules:
            mods[name] = importlib.reload(sys.modules[name])
        else:
            mods[name] = importlib.import_module(name)
    return mods


def test_register_hashes_password_and_issues_signed_jwt(backend_modules):
    register = backend_modules["register"]
    auth_security = backend_modules["auth_security"]

    resp = register.handler(
        {"body": json.dumps({"username": "alice", "password": "StrongPassword123", "email": "Alice@Example.com"})},
        _FakeContext(),
    )
    assert resp["statusCode"] == 200
    data = json.loads(resp["body"])
    assert not data["access_token"].startswith("mock_")
    claims = auth_security.verify_jwt(data["access_token"], expected_type="access")
    assert claims["sub"] == "alice"

    stored = _FakeOTSClient.store.rows["alice"]
    assert stored["password"].startswith("pbkdf2_sha256$")
    assert stored["password"] != "StrongPassword123"
    assert stored["created_at"] != "2026-04-15"
    assert stored["email"] == "alice@example.com"

    # Duplicate email must be rejected
    dup_resp = register.handler(
        {"body": json.dumps({"username": "bob", "password": "StrongPassword123", "email": "alice@example.com"})},
        _FakeContext(),
    )
    assert dup_resp["statusCode"] == 409


def test_login_prevents_plaintext_and_user_enumeration(backend_modules):
    register = backend_modules["register"]
    login = backend_modules["login"]

    register.handler(
        {"body": json.dumps({"username": "alice", "password": "StrongPassword123", "email": "alice@example.com"})},
        _FakeContext(),
    )

    ok_resp = login.handler(
        {"body": json.dumps({"username": "alice@example.com", "password": "StrongPassword123"})},
        _FakeContext(),
    )
    assert ok_resp["statusCode"] == 200

    wrong_pwd = login.handler(
        {"body": json.dumps({"username": "alice", "password": "WrongPassword999"})},
        _FakeContext(),
    )
    missing_user = login.handler(
        {"body": json.dumps({"username": "nonexistent", "password": "WrongPassword999"})},
        _FakeContext(),
    )
    assert wrong_pwd["statusCode"] == 401
    assert missing_user["statusCode"] == 401
    assert wrong_pwd["body"] == missing_user["body"]


def test_profile_endpoints_block_unauthenticated_and_idor_access(backend_modules):
    register = backend_modules["register"]
    get_profile = backend_modules["get_profile"]
    update_profile = backend_modules["update_profile"]

    reg_resp = register.handler(
        {"body": json.dumps({"username": "alice", "password": "StrongPassword123", "email": "alice@example.com"})},
        _FakeContext(),
    )
    alice_token = json.loads(reg_resp["body"])["access_token"]

    # Missing token -> 401
    assert get_profile.handler({"queryParameters": {"username": "alice"}}, _FakeContext())["statusCode"] == 401
    assert update_profile.handler({"body": json.dumps({"username": "alice", "nickname": "hack"})}, _FakeContext())["statusCode"] == 401

    # Forged/mock token -> 401
    assert get_profile.handler(
        {"headers": {"Authorization": "Bearer mock_access_token_alice"}, "queryParameters": {"username": "alice"}},
        _FakeContext(),
    )["statusCode"] == 401

    # Cross-user IDOR attempt -> 403
    assert get_profile.handler(
        {"headers": {"Authorization": f"Bearer {alice_token}"}, "queryParameters": {"username": "bob"}},
        _FakeContext(),
    )["statusCode"] == 403
    assert update_profile.handler(
        {"headers": {"Authorization": f"Bearer {alice_token}"}, "body": json.dumps({"username": "bob", "nickname": "pwn"})},
        _FakeContext(),
    )["statusCode"] == 403

    # Non-HTTPS avatar URL -> 400
    assert update_profile.handler(
        {"headers": {"Authorization": f"Bearer {alice_token}"}, "body": json.dumps({"avatarUrl": "http://evil.com/a.jpg"})},
        _FakeContext(),
    )["statusCode"] == 400

    # Valid authenticated update + read -> 200
    upd_ok = update_profile.handler(
        {
            "headers": {"Authorization": f"Bearer {alice_token}"},
            "body": json.dumps({"nickname": "Alice N.", "description": "CSL learner", "avatarUrl": "https://srt-app.oss-cn-beijing.aliyuncs.com/avatars/1.jpg"}),
        },
        _FakeContext(),
    )
    assert upd_ok["statusCode"] == 200

    get_ok = get_profile.handler(
        {"headers": {"Authorization": f"Bearer {alice_token}"}, "queryParameters": {"username": "alice"}},
        _FakeContext(),
    )
    assert get_ok["statusCode"] == 200
    profile = json.loads(get_ok["body"])["profile"]
    assert profile["nickname"] == "Alice N."
    assert profile["description"] == "CSL learner"
    assert profile["avatarUrl"] == "https://srt-app.oss-cn-beijing.aliyuncs.com/avatars/1.jpg"
