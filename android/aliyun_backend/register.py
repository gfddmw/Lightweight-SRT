# -*- coding: utf-8 -*-
from datetime import datetime, timezone
import logging
import os
from tablestore import (
    Condition,
    Direction,
    INF_MAX,
    INF_MIN,
    OTSClient,
    OTSClientError,
    Row,
    RowExistenceExpectation,
)

from auth_security import (
    build_json_response,
    hash_password,
    issue_jwt,
    parse_event_payload,
    parse_json_body,
    validate_email,
    validate_username,
)

OTS_ENDPOINT = os.environ.get("OTS_ENDPOINT", "https://srt.cn-hangzhou.ots.aliyuncs.com")
OTS_INSTANCE = os.environ.get("OTS_INSTANCE", "srt")
MAIN_TABLE = os.environ.get("OTS_MAIN_TABLE", "user_profiles")
INDEX_NAME = os.environ.get("OTS_EMAIL_INDEX", "email")


def handler(event, context):
    logger = logging.getLogger()
    try:
        payload = parse_event_payload(event)
        body = parse_json_body(payload)

        username = validate_username(body.get("username"))
        raw_password = str(body.get("password") or "")
        email = validate_email(body.get("email")) if body.get("email") else ""
        password_hash = hash_password(raw_password)

        creds = context.credentials
        client = OTSClient(
            OTS_ENDPOINT,
            creds.access_key_id,
            creds.access_key_secret,
            OTS_INSTANCE,
            sts_token=creds.security_token,
        )

        # Prevent duplicate email bindings across accounts when email is provided.
        if email:
            _, _, existing_email_rows, _ = client.get_range(
                INDEX_NAME,
                Direction.FORWARD,
                [("email", email), ("username", INF_MIN)],
                [("email", email), ("username", INF_MAX)],
                limit=1,
            )
            if existing_email_rows:
                return build_json_response(409, {"error": "该邮箱已被注册"})

        primary_key = [("username", username)]
        created_at = datetime.now(timezone.utc).isoformat()
        attribute_columns = [
            ("password", password_hash),
            ("email", email),
            ("nickname", username),
            ("created_at", created_at),
        ]

        client.put_row(
            MAIN_TABLE,
            Row(primary_key, attribute_columns),
            Condition(RowExistenceExpectation.EXPECT_NOT_EXIST),
        )

        auth_data = {
            "user": {
                "id": 0,
                "username": username,
                "email": email,
                "password": "",
            },
            "access_token": issue_jwt(username, token_type="access"),
            "refresh_token": issue_jwt(username, token_type="refresh"),
        }
        return build_json_response(200, auth_data)

    except ValueError as exc:
        return build_json_response(400, {"error": str(exc)})
    except OTSClientError as exc:
        if "Condition check failed" in str(exc):
            return build_json_response(409, {"error": "用户名已存在"})
        logger.exception("Tablestore write failed during registration")
        return build_json_response(500, {"error": "数据库写入失败"})
    except Exception:
        logger.exception("Register handler failed")
        return build_json_response(500, {"error": "Internal Server Error"})
